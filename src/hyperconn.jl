# Hyper-connections: the residual is `streams` copies of the hidden vector (`st.x`, stream `s`
# at `x[s * n .+ (1:n)]`), and a sublayer reads a gated mean of them instead of a normalized
# hidden vector, as llama.cpp's `qwen4exp` graph (`build_hc_mix`, `build_hc_combine`) does.
#
# A sublayer's input (`hc_pre!`): the streams, each normalized on its own and scaled by the
# stream's weight, give `xn`; a low-rank map `down` takes `xn` to `rank` values and `ninject`
# injection logits (both scaled by `1 / streams`); `up (silu rank-values)` gives a gate per
# value of `xn`; the block's input is the mean over the streams of `xn .* sigmoid(gate)`. Its
# output `o` joins every stream (`hc_combine!`): `x[s] += o * 2 sigmoid(inject[s])`.
#
# `HCBlock` wraps a block so that the forward pass runs these steps in its junction:
# `residual!` combines the finished sublayer's output and computes the next sublayer's input
# (or the output head's: its `OutputHead.pre` is an `HCMix` without injection logits).
#
# A layer with a per-layer token embedding (`PLEBlock`) adds, before its sublayer's input is
# formed, a gated value of the token's hashed n-gram embedding and a dilated causal
# convolution of it to every stream. The rows of the embedding table stay in host memory;
# `before_step!` gathers them for the token and its predecessors, and the convolution's
# history is part of the sequence state (`HCAux`).

@kernel function hc_norm_kernel!(y, x, w, eps, ::Val{N}, ::Val{WG}, ::Val{W}, backend) where {N, WG, W}
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    base = (gi - 1) * N
    acc = 0.0f0
    for i in li:WG:N
        v = x[base + i]
        acc = muladd(v, v, acc)
    end
    scale = 1.0f0 / sqrt(group_sum!(buf, part, li, acc, Val(WG), Val(W), backend) / N + eps)
    for i in li:WG:N
        y[base + i] = x[base + i] * scale * w[base + i]
    end
end

# Each consecutive group of `n` values of `x` normalized on its own and scaled by the
# matching `n` values of `w` (a weight per group, unlike `rmsnorm!`'s one). `y` may be `x`.
function hc_norm!(y::AbstractVector{Float32}, x::AbstractVector{Float32}, w::AbstractVector{Float32}, eps::Real, n::Integer)
    n > 0 && iszero(length(x) % n) || throw(ArgumentError(lazy"length(x) = $(length(x)) is not a multiple of n = $n"))
    length(y) == length(x) == length(w) || throw(DimensionMismatch(lazy"y, x and w have $(length(y)), $(length(x)) and $(length(w)) values"))
    backend = get_backend(x)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, 256)
    hc_norm_kernel!(backend, wg)(y, x, w, Float32(eps), Val(Int(n)), Val(wg), Val(W), backend; ndrange = wg * (length(x) ÷ n))
    return y
end

# `lo[1:rank]` becomes `silu(lo * inv)` and `inj` the `ninject` values after them, times `inv`.
@kernel function hc_low_kernel!(lo, inj, rank, inv)
    i = @index(Global, Linear)
    v = lo[i] * inv
    if i <= rank
        lo[i] = silu(v)
    else
        inj[i - rank] = v
    end
end

# h[i] = mean over the streams of xn[s, i] * sigmoid(gate[s, i]).
@kernel function hc_mix_kernel!(h, xn, gate, ::Val{S}, n) where {S}
    i = @index(Global, Linear)
    acc = 0.0f0
    for s in 0:(S - 1)
        acc += xn[s * n + i] * sigmoid(gate[s * n + i])
    end
    h[i] = acc / S
end

# x[s, i] += o[i] * 2 sigmoid(inj[s]).
@kernel function hc_combine_kernel!(x, o, inj, n)
    j = @index(Global, Linear)
    s, i = divrem(j - 1, n)
    x[j] += o[i + 1] * (2.0f0 * sigmoid(inj[s + 1]))
end

"""
    HCMix(norm, down, up, streams, n, ninject)

The weights that form a sublayer's input from the residual streams: `norm` (`streams * n`
values, the norm weight of each stream), `down` (`rank + ninject` rows on the `streams * n`
values of the normalized streams: the low-rank map, then the injection logits) and `up`
(`streams * n` rows on the `rank` values).
"""
struct HCMix{V, D <: QWeight, U <: QWeight}
    norm::V
    down::D
    up::U
    streams::Int
    n::Int
    ninject::Int
    function HCMix(norm::V, down::D, up::U, streams::Integer, n::Integer, ninject::Integer) where {V, D <: QWeight, U <: QWeight}
        length(norm) == streams * n || throw(DimensionMismatch(lazy"the norm has $(length(norm)) values; $streams streams of $n need $(streams * n)"))
        down.K == streams * n || throw(DimensionMismatch(lazy"down takes $(down.K) values, the streams give $(streams * n)"))
        up.M == streams * n && up.K == down.M - ninject ||
            throw(DimensionMismatch(lazy"up is $(up.M)×$(up.K); the streams need $(streams * n) rows of $(down.M - ninject) values"))
        return new{V, D, U}(norm, down, up, Int(streams), Int(n), Int(ninject))
    end
end

hc_rank(mix::HCMix) = mix.down.M - mix.ninject

function hc_buffers(mix::HCMix)
    C = mix.streams * mix.n
    return (hc_xn = C, hc_lo = mix.down.M, hc_gate = C, hc_inj = max(mix.ninject, 1))
end

# `st.h[1:n]` becomes the block input formed from the streams `st.x`; `buf.hc_inj` the
# injection logits of the sublayer's output.
function hc_pre!(st, m, mix::HCMix)
    buf = st.buf
    S, n = mix.streams, mix.n
    C = S * n
    rank = hc_rank(mix)
    xn = view(buf.hc_xn, 1:C)
    lo = view(buf.hc_lo, 1:(rank + mix.ninject))
    hc_norm!(xn, view(st.x, 1:C), mix.norm, m.eps, n)
    matvec!(lo, mix.down, xn, m.ids0)
    inj = view(buf.hc_inj, 1:max(mix.ninject, 1))
    hc_low_kernel!(get_backend(lo), 64)(lo, inj, rank, 1.0f0 / S; ndrange = rank + mix.ninject)
    gate = view(buf.hc_gate, 1:C)
    matvec!(gate, mix.up, view(lo, 1:rank), m.ids0)
    hc_mix_kernel!(get_backend(gate), 256)(view(st.h, 1:n), xn, gate, Val(S), n; ndrange = n)
    return nothing
end

# The sublayer output `st.o[1:n]` joins every stream.
function hc_combine!(st, mix::HCMix)
    hc_combine_kernel!(get_backend(st.x), 256)(st.x, st.o, st.buf.hc_inj, mix.n; ndrange = mix.streams * mix.n)
    return nothing
end

"""
    PLEBlock(key, value, norm_key, norm_query, norm_conv, conv, streams, n, kernel, dilation)

A layer's use of the per-layer token embedding `emb` (`buf.ple_emb`): per stream a gate from
the dot product of the normalized `key emb` and the normalized stream, a value `value emb`
shared by the streams, and a dilated causal depthwise convolution (`kernel` taps `dilation`
positions apart, channel `c`'s taps at `conv[kernel * (c - 1) .+ (1:kernel)]`) of the gated
value; the gated value and the SiLU of the convolution are added to every stream.
"""
struct PLEBlock{K <: QWeight, V <: QWeight, N}
    key::K
    value::V
    norm_key::N
    norm_query::N
    norm_conv::N
    conv::N
    streams::Int
    n::Int
    kernel::Int
    dilation::Int
end

# The positions of history the convolution reads.
ple_history(p::PLEBlock) = (p.kernel - 1) * p.dilation

function ple_buffers(p::PLEBlock)
    C = p.streams * p.n
    return (ple_emb = p.key.K, ple_key = C, ple_q = C, ple_val = p.n, ple_gated = C, ple_nrm = C)
end

@kernel function ple_gate_kernel!(gated, key, query, value, ::Val{N}, ::Val{WG}, ::Val{W}, backend) where {N, WG, W}
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    base = (gi - 1) * N
    acc = 0.0f0
    for i in li:WG:N
        acc = muladd(key[base + i], query[base + i], acc)
    end
    s = group_sum!(buf, part, li, acc, Val(WG), Val(W), backend) / sqrt(Float32(N))
    g = sigmoid(sign(s) * sqrt(max(abs(s), 1.0f-6)))
    for i in li:WG:N
        gated[base + i] = value[i] * g
    end
end

# Channel `c`: out = sum_k w[k] * padded[k * dilation], padded = the `H = (kernel - 1) * dilation`
# values of history then the current one; the history then drops its oldest value and keeps the
# current one; `x[c] += gated[c] + silu(out)`.
@kernel function ple_conv_kernel!(x, gated, nrm, hist, w, ::Val{K}, ::Val{D}) where {K, D}
    c = @index(Global, Linear)
    H = (K - 1) * D
    cur = nrm[c]
    hb = (c - 1) * H
    acc = 0.0f0
    for k in 0:(K - 1)
        p = k * D
        v = p < H ? hist[hb + p + 1] : cur
        acc = muladd(w[(c - 1) * K + k + 1], v, acc)
    end
    for j in 1:(H - 1)
        hist[hb + j] = hist[hb + j + 1]
    end
    hist[hb + H] = cur
    x[c] += gated[c] + silu(acc)
end

# The per-layer embedding step before a sublayer's input: adds to `st.x`.
function ple_apply!(st, m, p::PLEBlock)
    buf, aux = st.buf, st.aux
    n = p.n
    C = p.streams * n
    key = view(buf.ple_key, 1:C)
    q = view(buf.ple_q, 1:C)
    val = view(buf.ple_val, 1:n)
    gated = view(buf.ple_gated, 1:C)
    nrm = view(buf.ple_nrm, 1:C)
    emb = view(buf.ple_emb, 1:p.key.K)
    matvec!(key, p.key, emb, m.ids0)
    matvec!(val, p.value, emb, m.ids0)
    hc_norm!(key, key, p.norm_key, m.eps, n)
    hc_norm!(q, view(st.x, 1:C), p.norm_query, m.eps, n)
    backend = get_backend(key)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, 256)
    ple_gate_kernel!(backend, wg)(gated, key, q, val, Val(n), Val(wg), Val(W), backend; ndrange = wg * p.streams)
    hc_norm!(nrm, gated, p.norm_conv, m.eps, n)
    ple_conv_kernel!(backend, 256)(view(st.x, 1:C), gated, nrm, aux.hist, p.conv, Val(p.kernel), Val(p.dilation); ndrange = C)
    return nothing
end

"""
    HCBlock(inner, mix, ple)

`inner`, a block, as a hyper-connected sublayer: its input is formed by `mix` (an [`HCMix`](@ref))
from the residual streams, its output joins them, and `ple` (a [`PLEBlock`](@ref) or `nothing`)
first adds the layer's per-layer embedding to the streams.
"""
struct HCBlock{B, M <: HCMix, P}
    inner::B
    mix::M
    ple::P
end

head(h::HCBlock) = head(h.inner)
tail_weight(h::HCBlock) = tail_weight(h.inner)
middle_name(h::HCBlock) = middle_name(h.inner)
residual_name(h::HCBlock) = residual_name(h.inner)
grid_keys(h::HCBlock) = grid_keys(h.inner)
state_for(h::HCBlock, nctx::Int, cache, to_device, chunk::Int = 1) = state_for(h.inner, nctx, cache, to_device, chunk)
middle!(h::HCBlock, state, st, m, pos) = middle!(h.inner, state, st, m, pos)
buffers(h::HCBlock, state) = merge_buffers(merge_buffers(buffers(h.inner, state), hc_buffers(h.mix)), ple_buffers(h.ple))
ple_buffers(::Nothing) = NamedTuple()

hc_mix_of(s::Sublayer{<:HCBlock}) = s.block.mix
hc_mix_of(o::OutputHead) = o.pre
ple_of(s::Sublayer{<:HCBlock}) = s.block.ple
ple_of(::OutputHead) = nothing

# The next sublayer's input (or the output head's) from the streams, after its layer's
# per-layer embedding.
function hc_input!(st, m, nxt)
    ple = ple_of(nxt)
    isnothing(ple) || ple_apply!(st, m, ple)
    return hc_pre!(st, m, hc_mix_of(nxt))
end

first_input!(st::ModelState, m::Model, s::Sublayer{<:HCBlock}) = hc_input!(st, m, s)

residual!(st::ModelState, m::Model, s::Sublayer{<:HCBlock}, nxt, a) = hc_residual!(st, m, s, nxt, a)
residual!(st::ModelState, m::Model, s::Sublayer{<:HCBlock}, nxt, a::BranchSum) = hc_residual!(st, m, s, nxt, a)

function hc_residual!(st::ModelState, m::Model, s::Sublayer, nxt, a)
    a isa BranchSum && norm_add!(view(st.o, 1:(s.block.mix.n)), a.a, a.wa, a.b, a.wb, m.eps; gate = a.g)
    hc_combine!(st, s.block.mix)
    return hc_input!(st, m, nxt)
end

# --- The sequence state outside the blocks ---------------------------------------------------

"""
    HCAux(hist, tokens, emb)

The sequence state of a model with per-layer token embeddings that is not any block's: the
convolution's history (`hist`, `ple_history` values per channel, oldest first, on the device)
and the token at each position (on the host, `-1` where none was run), whose predecessors
the n-gram hash reads; `emb` is the host scratch of a step's embedding.
"""
struct HCAux{C}
    hist::C
    tokens::Vector{Int32}
    emb::Vector{Float32}
end

free_arrays!(a::HCAux) = free_arrays!(a.hist)
clear_recurrent!(a::HCAux) = (fill!(a.hist, 0); fill!(a.tokens, -1); nothing)
saved_state(a::HCAux, nctx) = HCAux(copy(a.hist), a.tokens, a.emb)
transfer_state!(dst::HCAux, src::HCAux) = (copyto!(dst.hist, src.hist); nothing)

# --- Host-side inputs ------------------------------------------------------------------------

"""
    HCHost(table, fmt, multipliers, offsets, vocab; dim, heads_per_ngram, ngram, eos, max_context, hist_len, channels)

What a step of a model with per-layer token embeddings and a limited context reads on the host:
`table`, the bytes of the embedding rows in format `fmt` (`dim` values each; it stays in host
memory), and the hash constants. The embedding of a token at a position gathers, for `n` in
`2:ngram` and `g` in `1:heads_per_ngram`, the row
`(t[0] * m[0] ^ ... ^ t[-(n - 1)] * m[n - 1]) % vocab[h] + offset[h]` of head `h`
(multiplication and `^`, xor, on 64-bit unsigned integers); a predecessor that is missing or `eos`
(and every one before it) reads as `eos`. `max_context` is the most positions a state may run.
"""
struct HCHost{T, F}
    table::T
    fmt::F
    multipliers::Vector{UInt64}
    offsets::Vector{Int}
    vocab::Vector{UInt64}
    dim::Int
    heads_per_ngram::Int
    ngram::Int
    eos::Int
    max_context::Int
    hist_len::Int
    channels::Int
end

function HCHost(table, fmt, multipliers, offsets, vocab; dim, heads_per_ngram, ngram, eos, max_context, hist_len, channels)
    heads = (ngram - 1) * heads_per_ngram
    ngram in 2:3 || throw(ArgumentError(lazy"$ngram-gram hashes are not implemented: the context window holds the token and two predecessors"))
    length(multipliers) >= ngram || throw(ArgumentError(lazy"$(length(multipliers)) hash multipliers for $ngram-grams"))
    length(offsets) >= heads && length(vocab) >= heads || throw(ArgumentError(lazy"$heads heads need that many offsets and vocabulary sizes"))
    nrows = length(table) ÷ (dim ÷ block_elems(fmt) * block_bytes(fmt))
    for h in 1:heads
        offsets[h] + vocab[h] <= nrows || throw(ArgumentError(lazy"head $h reads rows up to $(offsets[h] + vocab[h]) of a table of $nrows"))
    end
    return HCHost{typeof(table), typeof(fmt)}(
        table, fmt, UInt64.(multipliers), Int.(offsets), UInt64.(vocab), Int(dim), Int(heads_per_ngram), Int(ngram), Int(eos),
        Int(max_context), Int(hist_len), Int(channels),
    )
end

ple_heads(h::HCHost) = (h.ngram - 1) * h.heads_per_ngram

function check_state!(h::HCHost, nctx)
    nctx <= h.max_context ||
        throw(ArgumentError(lazy"nctx = $nctx is past $(h.max_context) positions: the model's attention selects blocks of the context beyond that, and the dense attention this model has is exact only up to it"))
    return nothing
end

make_aux(h::HCHost, m, to_device, nctx) = HCAux(to_device(zeros(Float32, h.hist_len * h.channels)), fill(Int32(-1), nctx), zeros(Float32, ple_heads(h) * h.dim))

# The values of row `r` (0-based) of the table into `out`.
function ple_row!(out, h::HCHost{<:Any, IQ4_NLFormat}, r)
    nb = h.dim ÷ 32
    base = r * nb * 18
    for b in 0:(nb - 1)
        o = base + b * 18
        d = Float32(reinterpret(Float16, UInt16(h.table[o + 1]) | (UInt16(h.table[o + 2]) << 8)))
        for j in 0:15
            q = h.table[o + 3 + j]
            out[b * 32 + j + 1] = d * IQ4NL_VALUES[(q & 0x0f) + 1]
            out[b * 32 + j + 17] = d * IQ4NL_VALUES[(q >> 4) + 1]
        end
    end
    return out
end
ple_row!(out, h::HCHost, r) = throw(ArgumentError(lazy"the per-layer embedding table is stored as $(typeof(h.fmt)), which has no host decoder"))

# The table rows (0-based) read for `token` after `prev1` and `prev2` (-1: none), in head order.
function ple_rows(h::HCHost, token::Integer, prev1::Integer, prev2::Integer)
    t1 = Int(prev1)
    cut = t1 < 0 || t1 == h.eos
    t1 = cut ? h.eos : t1
    t2 = Int(prev2)
    cut = cut || t2 < 0 || t2 == h.eos
    t2 = cut ? h.eos : t2
    toks = (Int(token), t1, t2)
    rows = Vector{Int}(undef, ple_heads(h))
    for n in 2:h.ngram
        mixed = UInt64(toks[1]) * h.multipliers[1]
        for j in 2:n
            mixed ⊻= UInt64(toks[j]) * h.multipliers[j]
        end
        for g in 1:h.heads_per_ngram
            k = (n - 2) * h.heads_per_ngram + g
            rows[k] = Int(mixed % h.vocab[k]) + h.offsets[k]
        end
    end
    return rows
end

function before_step!(h::HCHost, st, m, pos, token)
    pos < h.max_context ||
        throw(ArgumentError(lazy"position $pos is past the model's $(h.max_context) positions: its attention selects blocks of the context beyond that, and the dense attention this model has is exact only up to it"))
    aux = st.aux
    tok = isnothing(token) ? Int(only(Array(st.row))) : Int(token)
    aux.tokens[pos + 1] = tok
    p1 = pos >= 1 ? aux.tokens[pos] : -1
    p2 = pos >= 2 ? aux.tokens[pos - 1] : -1
    rows = ple_rows(h, tok, p1, p2)
    for (k, r) in pairs(rows)
        ple_row!(view(aux.emb, ((k - 1) * h.dim + 1):(k * h.dim)), h, r)
    end
    copyto!(view(st.buf.ple_emb, eachindex(aux.emb)), aux.emb)
    return nothing
end
