# Static hyper-connections: the residual is `S` streams of `n` values (stream `s` at
# `x[s * n .+ (1:n)]`), and every read, write and the output head's read have a fixed small
# weight per layer rather than weights computed from the streams (`HCMix` in
# src/hyperconn.jl is the dynamic variant). A layer's order is the graph of llama.cpp's
# `nemochonk`: attention read, the optional MoE read from the same streams, the mixer, the
# attention write, then the FFN read of the updated streams, the FFN and its write.

# One workgroup per token: token `t`'s streams are `x[t * S * N .+ (1:S * N)]`, its output `y[t * N .+ (1:N)]`.
@kernel function hc_read_kernel!(y, x, w, norm, eps, ::Val{N}, ::Val{S}, ::Val{WG}, ::Val{W}, backend) where {N, S, WG, W}
    li = @index(Local, Linear)
    t = @index(Group, Linear) - 1
    xo = t * S * N
    yo = t * N
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    acc = 0.0f0
    for i in li:WG:N
        v = 0.0f0
        for k in 1:S
            v = muladd(w[k], x[xo + (k - 1) * N + i], v)
        end
        acc = muladd(v, v, acc)
    end
    scale = 1.0f0 / sqrt(group_sum!(buf, part, li, acc, Val(WG), Val(W), backend) / N + eps)
    for i in li:WG:N
        v = 0.0f0
        for k in 1:S
            v = muladd(w[k], x[xo + (k - 1) * N + i], v)
        end
        y[yo + i] = v * scale * norm[i]
    end
end

# One work item per value `j` of a token: it reads every stream's value before writing any, so
# the update is in place.
@kernel function hc_write_kernel!(x, mix, w, u, ::Val{N}, ::Val{S}) where {N, S}
    g = @index(Global, Linear) - 1
    t, j = divrem(g, N)
    xo = t * S * N + j + 1
    old = ntuple(k -> x[xo + (k - 1) * N], Val(S))
    uj = u[g + 1]
    for i in 1:S
        v = w[i] * uj
        for k in 1:S
            v = muladd(Float32(mix[k, i]), old[k], v)
        end
        x[xo + (i - 1) * N] = v
    end
end

"""
    HCRead(w, norm, eps)

A read of the residual streams: `read!(y, r, streams, n)` sets
`y = rmsnorm(Σ_k w[k] * streams[k]) .* norm`, where `streams[k]` is stream `k`'s `n` values and
the mean square gets `eps` added. `w` has one weight per stream and `norm` `n` values. With
`tokens = T`, `streams` holds `T` tokens' streams one after another and `y` receives `T` columns of `n`.
"""
struct HCRead{W, V}
    w::W
    norm::V
    eps::Float32
    function HCRead(w::W, norm::V, eps) where {W <: AbstractVector{Float32}, V}
        isempty(w) && throw(ArgumentError("an HCRead needs at least one stream weight"))
        return new{W, V}(w, norm, Float32(eps))
    end
end

nstreams(r::HCRead) = length(r.w)

function Base.read!(y::AbstractVector{Float32}, r::HCRead, streams::AbstractVector{Float32}, n::Integer; tokens::Integer = 1)
    S = nstreams(r)
    length(streams) == S * n * tokens || throw(DimensionMismatch(lazy"streams have $(length(streams)) values; $tokens tokens of $S streams of $n need $(S * n * tokens)"))
    length(y) == n * tokens && length(r.norm) == n || throw(DimensionMismatch(lazy"y has $(length(y)) values and the norm $(length(r.norm)); $tokens tokens of $n are needed"))
    backend = get_backend(streams)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, 256)
    hc_read_kernel!(backend, wg)(y, streams, r.w, r.norm, r.eps, Val(Int(n)), Val(S), Val(wg), Val(W), backend; ndrange = wg * tokens)
    return y
end

"""
    HCWrite(mix, w)

A write into the residual streams: `write!(streams, h, u, n)` sets, in place,
`streams'[i] = Σ_k mix[k, i] * streams[k] + w[i] * u` for the sublayer output `u` (`n` values).
`mix` is `S × S` and `w` has `S` values. With `tokens = T`, `streams` and `u` hold `T` tokens'
values one after another.

The GGUF tensor `hc_*_mix` has dims `[3, 3]` with `k` the fast index, and llama.cpp applies it
with `mul_mat(mix, streams)`, which gives `out[i] = Σ_k mix_data[k + 3 (i - 1)] * streams[k]`.
Read as a column-major Julia matrix the data is therefore `mix[k, i]` directly: no transpose.
(The released file's 72 mixes are all diagonal, so its bytes do not distinguish the two
orientations; the graph's semantics decide.) `mix` may be `Float16`, as stored.
"""
struct HCWrite{M, W}
    mix::M
    w::W
    function HCWrite(mix::M, w::W) where {M <: AbstractMatrix, W <: AbstractVector{Float32}}
        size(mix) == (length(w), length(w)) || throw(DimensionMismatch(lazy"mix is $(size(mix)); $(length(w)) stream weights need a $(length(w))×$(length(w)) matrix"))
        return new{M, W}(mix, w)
    end
end

nstreams(h::HCWrite) = length(h.w)

function write!(streams::AbstractVector{Float32}, h::HCWrite, u::AbstractVector{Float32}, n::Integer; tokens::Integer = 1)
    S = nstreams(h)
    length(streams) == S * n * tokens || throw(DimensionMismatch(lazy"streams have $(length(streams)) values; $tokens tokens of $S streams of $n need $(S * n * tokens)"))
    length(u) == n * tokens || throw(DimensionMismatch(lazy"u has $(length(u)) values; $tokens tokens of $n are needed"))
    hc_write_kernel!(get_backend(streams), 256)(streams, h.mix, h.w, u, Val(Int(n)), Val(S); ndrange = n * tokens)
    return streams
end

"""
    HCHead(read)

The read of the streams that precedes the output projection (`OutputHead.pre` of a model with
static hyper-connections): `read` is an [`HCRead`](@ref) whose `norm` is the output norm.
"""
struct HCHead{R <: HCRead}
    read::R
end

Base.read!(y, h::HCHead, streams, n; kwargs...) = read!(y, h.read, streams, n; kwargs...)

"""
    NCBlock(mixer, ffn; attn_read, moe_read = nothing, attn_write, ffn_read = nothing, ffn_write = nothing)

One layer of a model with static hyper-connections. [`layer!`](@ref) runs it on the streams
`x` in the graph's order: the attention read gives the mixer's input; a `moe_read`, from the
same streams, gives the FFN's `shortcut` input; the mixer writes its output `u` and
`attn_write` joins it to the streams; then an FFN, if the layer has one (`ffn`, `ffn_read` and
`ffn_write` are all given or all `nothing`), reads the updated streams and its output is
written back the same way. `shortcut` is `nothing` without a `moe_read`.

The mixer is a [`HouseholderDeltaNet`](@ref) or an [`IndexedAttention`](@ref) and the FFN a
[`ReluSqFFN`](@ref) or a [`LatentMoE`](@ref) (which needs the `moe_read`); a model runs those
(`forward!`, `prefill!`). For [`layer!`](@ref) alone, either may instead be a callable
`mixer(u, h)` or `ffn(u, h, shortcut)`.
"""
struct NCBlock{M, F, AR, MR, AW, FR, FW}
    mixer::M
    ffn::F
    attn_read::AR
    moe_read::MR
    attn_write::AW
    ffn_read::FR
    ffn_write::FW
    function NCBlock(mixer::M, ffn::F; attn_read::AR, moe_read::MR = nothing, attn_write::AW, ffn_read::FR = nothing, ffn_write::FW = nothing) where {M, F, AR <: HCRead, MR <: Union{Nothing, HCRead}, AW <: HCWrite, FR <: Union{Nothing, HCRead}, FW <: Union{Nothing, HCWrite}}
        has = (!isnothing(ffn), !isnothing(ffn_read), !isnothing(ffn_write))
        allequal(has) || throw(ArgumentError("ffn, ffn_read and ffn_write must be all given or all nothing"))
        isnothing(moe_read) || has[1] || throw(ArgumentError("a moe_read feeds the FFN: the layer needs one"))
        return new{M, F, AR, MR, AW, FR, FW}(mixer, ffn, attn_read, moe_read, attn_write, ffn_read, ffn_write)
    end
end

"""
    layer!(b::NCBlock, x, h, u, shortcut, n; mix! = b.mixer, ffn! = b.ffn)

Runs `b` on the streams `x` (in place). `h`, `u` and `shortcut` are scratch of `n` values;
`shortcut` is unused without a `moe_read`. `mix!(u, h)` and `ffn!(u, h, shortcut)` run the mixer
and the FFN.
"""
function layer!(b::NCBlock, x, h, u, shortcut, n; mix! = b.mixer, ffn! = b.ffn)
    read!(h, b.attn_read, x, n)
    isnothing(b.moe_read) || read!(shortcut, b.moe_read, x, n)
    mix!(u, h)
    write!(x, b.attn_write, u, n)
    isnothing(b.ffn) && return x
    read!(h, b.ffn_read, x, n)
    ffn!(u, h, isnothing(b.moe_read) ? nothing : shortcut)
    write!(x, b.ffn_write, u, n)
    return x
end

# --- The forward pass ------------------------------------------------------------------------
# A layer is one `Sublayer(NCBlock(...), (), nothing, 1.0f0)`: the block updates the streams
# (`st.x`) itself in its middle, so the residual step only forms the next input, which is the
# output head's `HCHead` read (into `st.h`) or nothing.

head(::NCBlock) = nothing
tail_weight(::NCBlock) = nothing
middle_name(::NCBlock) = "nc_layer"
residual_name(::NCBlock) = "l_out"
grid_keys(b::NCBlock) = grid_keys(b.mixer)

nc_width(b::NCBlock) = length(b.attn_read.norm)

# What a mixer or an FFN of a layer contributes: its state, the scratch it needs for `tokens`
# positions of a state of `nctx` positions (`buffers`, as every block names them) and the
# launches that run it. The methods for the model's blocks are in src/nano_blocks.jl; a
# callable has none.
nc_state(mixer, nctx, cache, to_device, chunk) = nothing
nc_buffers(block, state, tokens) = (;)
nc_mixer!(u, mixer, state, h, st, m, pos) = mixer(u, h)
nc_ffn!(u, ffn, h, shortcut, st, m) = ffn(u, h, shortcut)

state_for(b::NCBlock, nctx::Int, cache, to_device, chunk::Int = 1) = nc_state(b.mixer, nctx, cache, to_device, chunk)

function buffers(b::NCBlock, state)
    n = nc_width(b)
    own = isnothing(b.moe_read) ? (y = 1, nc_h = n, nc_u = n) : (y = 1, nc_h = n, nc_u = n, nc_shortcut = n)
    return merge_buffers(merge_buffers(own, nc_buffers(b.mixer, state, 1)), nc_buffers(b.ffn, nothing, 1))
end

function middle!(b::NCBlock, state, st, m, pos)
    n = nc_width(b)
    n == m.nembd && nstreams(b.attn_read) == m.streams ||
        throw(DimensionMismatch(lazy"the block has $(nstreams(b.attn_read)) streams of $n values; the model has $(m.streams) of $(m.nembd)"))
    shortcut = isnothing(b.moe_read) ? nothing : view(st.buf.nc_shortcut, 1:n)
    layer!(
        b, st.x, view(st.buf.nc_h, 1:n), view(st.buf.nc_u, 1:n), shortcut, n;
        mix! = (u, h) -> nc_mixer!(u, b.mixer, state, h, st, m, pos),
        ffn! = (u, h, shortcut) -> nc_ffn!(u, b.ffn, h, shortcut, st, m),
    )
    return nothing
end

first_input!(::ModelState, ::Model, ::Sublayer{<:NCBlock}) = nothing

residual!(::ModelState, ::Model, ::Sublayer{<:NCBlock}, nxt::Sublayer{<:NCBlock}, a) = nothing
function residual!(st::ModelState, m::Model, ::Sublayer{<:NCBlock}, nxt::OutputHead, a)
    read!(view(st.h, 1:(m.nembd)), nxt.pre, st.x, m.nembd)
    return nothing
end
