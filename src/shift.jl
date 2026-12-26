# Context shift: dropping the positions `keep:keep+discard-1` of a sequence and moving the
# later ones down by `discard`. A key is stored rotated by its position, so each moved key is
# rotated by `-discard` positions (NEOX pairs, the same angles `attn_heads!` uses); values
# are moved as stored. A key in a block format is dequantized, rotated and quantized again,
# as ggml's K-shift does for quantized caches, so a shifted block key differs from the key
# `attn_heads!` would store at the new position by the quantization error of one more round.
#
# A shifted key is also multiplied by the layer's attention factor (`rope_mscale`) once more: ggml's
# K-shift is a rope with the layer's `attn_factor`, which scales the cosines and sines, so a key
# rotated at store time and again at shift time carries the factor twice.
#
# A cache that holds every position shifts in place. A sliding-window ring, which no longer
# holds the positions it overwrote, and a recurrent state, which summarizes the discarded
# positions, do not: `shift_context!` throws for them.

# Rows of one chunk of moved positions are staged in a buffer of about this many cache
# elements (bytes for block formats): a destination row may be another row's source.
const SHIFT_STAGE_ELEMS = 2^22

# Row `r` (0-based) of `src` (`HD` values), its first `ROT` values rotated by `-delta`
# positions, to row `drow0 + r` of `dst`.
@kernel function shift_keys_kernel!(
        dst, src, dfmt, sfmt, factors, base, mscale, delta, drow0, ::Val{HD}, ::Val{ROT}, ::Val{WG}
    ) where {HD, ROT, WG}
    li = @index(Local, Linear)
    r = @index(Group, Linear) - 1
    hv = @localmem Float32 (HD,)
    for d in li:WG:HD
        hv[d] = cache_value(src, sfmt, r * HD + d)
    end
    @synchronize
    half = ROT ÷ 2
    for i in (li - 1):WG:(half - 1)
        θ = -Float32(delta) * base^(-2.0f0 * i / ROT) / factor(factors, i)
        sn, c = sincos(θ)
        a = hv[i + 1]
        b = hv[i + half + 1]
        hv[i + 1] = (a * c - b * sn) * mscale
        hv[i + half + 1] = (a * sn + b * c) * mscale
    end
    @synchronize
    store_cache_row!(dst, dfmt, drow0 + r, hv, li, Val(HD), Val(WG))
end

@inline function store_cache_row!(dst, ::Nothing, row, hv, li, ::Val{HD}, ::Val{WG}) where {HD, WG}
    for d in li:WG:HD
        dst[row * HD + d] = hv[d]
    end
    return nothing
end

@inline function store_cache_row!(dst, fmt::KVBlockFormat, row, hv, li, ::Val{HD}, ::Val{WG}) where {HD, WG}
    nb = HD ÷ block_elems(fmt)
    for b in (li - 1):WG:(nb - 1)
        quantize_cache_block!(dst, (row * nb + b) * block_bytes(fmt), fmt, hv, b * block_elems(fmt))
    end
    return nothing
end

# Units of a cache's data array in one `hd`-value row: values, or bytes for block formats.
row_units(::AbstractVector, hd) = hd
row_units(c::BlockRows, hd) = kv_row_bytes(c.fmt, hd)

"""
    shift_cache!(c::KVCache, s::AttentionSpec, factors, keep, discard, len; stage = SHIFT_STAGE_ELEMS)

Drops positions `keep:keep+discard-1` from the cache of an attention layer with spec `s`
that holds positions `0:len-1`, and moves positions `keep+discard:len-1` down by `discard`:
values as stored, keys rotated by `-discard` positions (`factors` are the layer's rotary
frequency factors). Rows move through a staging buffer of about `stage` cache elements.
Throws `ArgumentError` for a sliding-window ring (a cache with fewer
slots than `len`).
"""
function shift_cache!(c::KVCache, s::AttentionSpec, factors, keep::Integer, discard::Integer, len::Integer; stage::Integer = SHIFT_STAGE_ELEMS)
    0 <= keep && 0 < discard && keep + discard <= len ||
        throw(ArgumentError(lazy"cannot drop $discard positions after $keep of $len"))
    c.nslots >= len || throw(ArgumentError(lazy"a ring of $(c.nslots) slots does not hold the $len positions to shift"))
    hd, nkv = s.hd, s.nkv
    ku, vu = row_units(c.k, hd) * nkv, row_units(c.v, hd) * nkv # data units of one position
    kdata, vdata = cache_data(c.k), cache_data(c.v)
    slots = max(1, stage ÷ max(ku, vu))
    kstage, vstage = similar(kdata, slots * ku), similar(vdata, slots * vu)
    backend = get_backend(kdata)
    wg = 64
    try
        for a in (keep + discard):slots:(len - 1)
            m = min(slots, len - a)
            copyto!(kstage, 1, kdata, a * ku + 1, m * ku)
            copyto!(vstage, 1, vdata, a * vu + 1, m * vu)
            if iszero(s.rot)
                copyto!(kdata, (a - discard) * ku + 1, kstage, 1, m * ku)
            else
                check_workgroup_memory("shift_keys_kernel!", 4 * hd, backend)
                shift_keys_kernel!(backend, wg)(
                    kdata, kstage, cache_block_format(c.k), cache_block_format(c.k), factors, Float32(s.rope_base), s.rope_mscale, discard,
                    (a - discard) * nkv, Val(hd), Val(s.rot), Val(wg); ndrange = wg * m * nkv,
                )
            end
            copyto!(vdata, (a - discard) * vu + 1, vstage, 1, m * vu)
            KernelAbstractions.synchronize(backend)
        end
    finally
        KernelAbstractions.unsafe_free!(kstage)
        KernelAbstractions.unsafe_free!(vstage)
    end
    return c
end

# What `shift_context!` does for one block and its state.
shift_block!(::Any, ::Nothing, keep, discard, len) = nothing
shift_block!(a::Attention, c::KVCache, keep, discard, len) = shift_cache!(c, spec(a), a.factors, keep, discard, len)
shift_block!(b, c, keep, discard, len) =
    throw(ArgumentError(lazy"a $(nameof(typeof(b))) block's state cannot be shifted: it summarizes the discarded positions"))
function shift_block!(p::Parallel, cs::Tuple, keep, discard, len)
    shift_block!(p.a, first(cs), keep, discard, len)
    shift_block!(p.b, last(cs), keep, discard, len)
    return nothing
end

"""
    shift_context!(st::ModelState, m::Model, keep, discard, len) -> st

Drops positions `keep:keep+discard-1` from the sequence `st` holds at positions `0:len-1`
and moves the later ones down by `discard`, so that the next token runs at position
`len - discard`. Every layer's keys and values are moved (keys re-rotated), as llama.cpp's
`seq_rm` and `seq_add` do. The later positions keep keys and values computed while the
dropped ones were in context, so the result differs from running the remaining tokens again
from position 0 unless the model has one layer.

Throws `ArgumentError`, before changing anything, for a state with a recurrent mixer or a
sliding-window ring ([`shift_refusal`](@ref)).
"""
function shift_context!(st::ModelState, m::Model, keep::Integer, discard::Integer, len::Integer)
    reason = shift_refusal(st, m)
    isnothing(reason) || throw(ArgumentError(reason))
    len <= st.nctx || throw(ArgumentError(lazy"the sequence of $len positions exceeds the state's $(st.nctx)"))
    for i in 1:nlayers(m)
        with_layer(m, st.states, i) do layer, ls
            for (s, c) in zip(layer, ls)
                shift_block!(s.block, c, keep, discard, len)
            end
        end
    end
    # The staging buffers are freed large device temporaries; later uploads must not follow them unsettled.
    settle_frees!(get_backend(st.x))
    return st
end

"""
    shift_refusal(st::ModelState, m::Model) -> Union{Nothing, String}

Why `shift_context!` cannot shift `st`, or `nothing` when it can: some block's state is not a
cache that holds every position.
"""
function shift_refusal(st::ModelState, m::Model)
    for i in 1:nlayers(m)
        reason = with_layer(m, st.states, i) do layer, ls
            for (s, c) in zip(layer, ls)
                r = shift_refusal(s.block, c, st.nctx)
                isnothing(r) || return r
            end
            return nothing
        end
        isnothing(reason) || return reason
    end
    return nothing
end

shift_refusal(::Any, ::Nothing, nctx) = nothing
shift_refusal(::Attention, c::KVCache, nctx) =
    c.nslots == nctx ? nothing : "a sliding-window layer keeps a ring of $(c.nslots) of the context's $nctx positions, which cannot be shifted"
shift_refusal(b, c, nctx) = "a $(nameof(typeof(b))) layer's state summarizes the positions to discard and cannot be shifted"
function shift_refusal(p::Parallel, cs::Tuple, nctx)
    r = shift_refusal(p.a, first(cs), nctx)
    return isnothing(r) ? shift_refusal(p.b, last(cs), nctx) : r
end
