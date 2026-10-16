# Element-wise and per-row operations of a transformer layer, as KernelAbstractions
# kernels. Shapes that fix a kernel's loop structure are type parameters (`Val`), so each
# model's sizes compile to their own kernel.

# --- Dequantizing whole rows (embedding lookup) ---------------------------------------

# The value of quant `q` of sub-group `(sc, mn)` in a block with super-scales `(d, dmin)`:
# the per-element form of `combine`/`accum` in `quant/generic.jl`, evaluated in the same
# order as ggml's `dequantize_row_*`.
@inline dequant_value(::AffineMin, d, dmin, sc, mn, q) = (d * sc) * Float32(q) - dmin * mn
@inline dequant_value(rule::Union{Offset, Signed8, Plain}, d, dmin, sc, mn, q) = (d * sc) * elem_value(rule, q)

# Writes the values of chunk `j` of the block at `base` to `out[obase + 1 + ...]`: sub-group
# `s`'s values from `obase + s * sstride` on. The default `sstride` puts them at the
# positions `chunk_parts` reads activations from; `sstride = words_per_subgroup(fmt) *
# elems_per_word(fmt)` packs the chunk's values together.
@inline function chunk_values!(fmt::AbstractQuantFormat, out, w, base, j, obase, sstride = subgroup_xstride(fmt))
    rule = value_rule(fmt)
    nsg = nsubgroups(fmt)
    nwp = words_per_subgroup(fmt)
    epw = elems_per_word(fmt)
    d, dmin = superscale(fmt, w, base)
    scmn = ntuple(i -> decode_sub(fmt, w, base, j, i - 1), Val(nsg))
    words = load_words(fmt, w, base, j)
    for s in 0:(nsg - 1)
        sc, mn = scmn[s + 1]
        o = obase + s * sstride
        for wi in 0:(nwp - 1)
            word = group_word(fmt, words, s, wi)
            for b in 0:(epw - 1)
                out[o + wi * epw + b + 1] = dequant_value(rule, d, dmin, sc, mn, gather_byte(fmt, word, s, b))
            end
        end
    end
    return nothing
end

@kernel function dequant_rows_kernel!(out, w, rows, fmt, ::Val{K}) where {K}
    g = @index(Global, Linear) - 1
    nsb = K ÷ block_elems(fmt)
    L = nsb * chunks_per_block(fmt)
    i, lane = divrem(g, L)
    if i < length(rows)
        sb, j = divrem(lane, chunks_per_block(fmt))
        base = (Int(rows[i + 1]) * nsb + sb) * block_stride(fmt)
        chunk_values!(fmt, out, w, base, j, i * K + sb * block_elems(fmt) + chunk_xoffset(fmt, j))
    end
end

"""
    dequant_rows!(fmt, out, w, rows, K) -> out

Writes row `rows[i]` (0-based) of the `fmt` weight matrix `w`, whose rows hold `K` values,
dequantized, to `out[(i - 1) * K + 1 : i * K]`, for every `i`: an embedding lookup. Each
row's values come out in the same order and rounding as ggml's `dequantize_row_*`. Throws
`ArgumentError` when a row index is outside `w` or `out` is too short.
"""
function dequant_rows!(fmt::AbstractQuantFormat, out::DenseVector{Float32}, w::DenseVector, rows::DenseVector{<:Integer}, K::Integer)
    nsb, rem = divrem(K, block_elems(fmt))
    K > 0 && iszero(rem) || throw(ArgumentError(lazy"K = $K is not a positive multiple of $(block_elems(fmt))"))
    nrows = sizeof(w) ÷ (nsb * block_bytes(fmt))
    length(out) >= length(rows) * K || throw(ArgumentError(lazy"out has $(length(out)) values but $(length(rows)) rows of $K need $(length(rows) * K)"))
    rh = Array(rows)
    all(r -> 0 <= r < nrows, rh) || throw(ArgumentError(lazy"row indices must be in 0:$(nrows - 1), got extrema $(extrema(rh))"))
    return launch_dequant_rows!(fmt, out, w, rows, K)
end

# `dequant_rows!` without the host-side check of `rows`, for row ids the caller knows are in
# range without reading them back (a token chosen on the device among the rows of `w`).
function launch_dequant_rows!(fmt::AbstractQuantFormat, out, w, rows, K::Integer)
    n = length(rows) * (K ÷ block_elems(fmt)) * chunks_per_block(fmt)
    dequant_rows_kernel!(get_backend(out), 64)(out, w, rows, fmt, Val(Int(K)); ndrange = n)
    return out
end

# --- RMSNorm --------------------------------------------------------------------------

# With `gate`, each output is also multiplied by `act(gate[...])` at the same index.
@kernel function rmsnorm_kernel!(y, x, weight, gate, act, eps, ::Val{N}, ::Val{WG}, ::Val{W}, backend) where {N, WG, W}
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
        y[base + i] = gated(scaled(x[base + i] * scale, weight, i), gate, act, base + i)
    end
end

@inline scaled(v, ::Nothing, i) = v
@inline scaled(v, w, i) = v * w[i]
@inline gated(v, ::Nothing, act, i) = v
@inline gated(v, g, act, i) = v * act(g[i])

"""
    NoNorm()

The weight of a sublayer's output norm meaning "no norm": the output is added to the
residual as it is (a pre-norm-only layer).
"""
struct NoNorm end
@inline scaled(v, ::NoNorm, i) = v

"""
    rmsnorm!(y, x, weight, eps, n; gate = nothing, act = identity) -> y

Root-mean-square normalization of each consecutive group of `n` values of `x` (a full
hidden vector, or one attention head): `y = x / sqrt(mean(x^2) + eps) .* weight`, or
without the weight when `isnothing(weight)`; with `gate`, also `.* act.(gate)`. `y` may be
`x`.
"""
function rmsnorm!(y::DenseVector{Float32}, x::DenseVector{Float32}, weight, eps::Real, n::Integer; gate = nothing, act = identity)
    n > 0 && iszero(length(x) % n) || throw(ArgumentError(lazy"length(x) = $(length(x)) is not a multiple of n = $n"))
    length(y) == length(x) || throw(DimensionMismatch(lazy"y has $(length(y)) values, x $(length(x))"))
    isnothing(weight) || length(weight) == n || throw(DimensionMismatch(lazy"weight has $(length(weight)) values, n = $n"))
    isnothing(gate) || length(gate) == length(x) || throw(DimensionMismatch(lazy"gate has $(length(gate)) values, x $(length(x))"))
    backend = get_backend(x)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, 256)
    rmsnorm_kernel!(backend, wg)(y, x, weight, gate, act, Float32(eps), Val(Int(n)), Val(wg), Val(W), backend; ndrange = wg * (length(x) ÷ n))
    return y
end

# `a[li + (k - 1) * WG]` for `k` in `1:NE`, 0 past `N`: one lane's share of a vector, loaded
# together so their latencies overlap. `nothing` (no weight) stays `nothing`.
@inline lane_values(a, li, ::Val{WG}, ::Val{N}, ::Val{NE}) where {WG, N, NE} =
    ntuple(k -> (i = li + (k - 1) * WG; i <= N ? a[i] : 0.0f0), Val(NE))
# The same for the vector starting after `a[c]`.
@inline lane_values(a, c, li, ::Val{WG}, ::Val{N}, ::Val{NE}) where {WG, N, NE} =
    ntuple(k -> (i = li + (k - 1) * WG; i <= N ? a[c + i] : 0.0f0), Val(NE))
@inline lane_values(::Nothing, li, ::Val, ::Val, ::Val) = nothing
@inline lane_values(::NoNorm, li, ::Val, ::Val, ::Val) = nothing
# 1 / rms of the vector whose lane sums of squares are `ss`; 1 when the norm is `NoNorm`.
@inline inv_rms(w, buf, part, li, ss, N, eps, vwg, vw, backend) = 1.0f0 / sqrt(group_sum!(buf, part, li, ss, vwg, vw, backend) / N + eps)
@inline inv_rms(::NoNorm, buf, part, li, ss, N, eps, vwg, vw, backend) = 1.0f0
@inline lane_values_each(ws::Tuple, li, vwg, vn, vne) = map(w -> lane_values(w, li, vwg, vn, vne), ws)
@inline sumsq(t) = sum(abs2, t)
@inline residual_values(xv, ov, s1, w1v, scale) = ntuple(k -> (xv[k] + scaled(ov[k] * s1, w1v, k)) * scale, Val(length(xv)))

# Workgroup `t + 1` takes column `t` (values `t * N .+ (1:N)` of `x` and `o`) and normalizes it
# twice: the residual's input `o`, then the sum. Each lane loads its `NE` values of every
# input first, so the kernel waits on memory once. `w2s` is a tuple of weights: the `j`-th
# normalized copy of column `t` goes to `h[(j * T + t) * N .+ (1:N)]`, `T` columns in all.
@kernel function residual_norm_kernel!(x, h, o, w1, w2s, scale, eps, ::Val{N}, ::Val{WG}, ::Val{W}, ::Val{NE}, backend) where {N, WG, W, NE}
    li = @index(Local, Linear)
    t = @index(Group, Linear) - 1
    T = length(x) ÷ N
    c = t * N
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    ov = lane_values(o, c, li, Val(WG), Val(N), Val(NE))
    xv = lane_values(x, c, li, Val(WG), Val(N), Val(NE))
    w1v = lane_values(w1, li, Val(WG), Val(N), Val(NE))
    w2vs = lane_values_each(w2s, li, Val(WG), Val(N), Val(NE))
    s1 = inv_rms(w1, buf, part, li, sumsq(ov), N, eps, Val(WG), Val(W), backend)
    xn = residual_values(xv, ov, s1, w1v, scale)
    s2 = 1.0f0 / sqrt(group_sum!(buf, part, li, sumsq(xn), Val(WG), Val(W), backend) / N + eps)
    for k in 1:NE
        i = li + (k - 1) * WG
        if i <= N
            x[c + i] = xn[k]
            store_scaled!(h, xn[k] * s2, w2vs, k, i, N, t, T, 0)
        end
    end
end

# h[(j * T + t) * N + i] = scaled(v, ws[j + 1], k) for each weight in the tuple `ws`, unrolled.
@inline store_scaled!(h, v, ::Tuple{}, k, i, N, t, T, j) = nothing
@inline function store_scaled!(h, v, ws::Tuple, k, i, N, t, T, j)
    h[(j * T + t) * N + i] = scaled(v, first(ws), k)
    return store_scaled!(h, v, Base.tail(ws), k, i, N, t, T, j + 1)
end

"""
    residual_norm!(x, h, o, w1, w2, scale, eps; n = length(x)) -> x

The residual step between two sublayers, in one launch: `x .= (x .+ rmsnorm(o) .* w1) .* scale`,
then `h .= rmsnorm(x) .* w2` (the next sublayer's input). Either weight may be `nothing`.
With a tuple of weights `w2`, `h` holds one normalized copy per weight, one after another.
With `n < length(x)`, `x` and `o` hold `T = length(x) ÷ n` columns of `n` values, each
normalized on its own, and `h` holds the copies one after another, each `T` columns long.
"""
function residual_norm!(x::DenseVector{Float32}, h::DenseVector{Float32}, o::DenseVector{Float32}, w1, w2, scale::Real, eps::Real; n::Integer = length(x))
    w2s = w2 isa Tuple ? w2 : (w2,)
    T, rem = divrem(length(x), n)
    n > 0 && iszero(rem) || throw(ArgumentError(lazy"length(x) = $(length(x)) is not a multiple of n = $n"))
    length(o) == length(x) || throw(DimensionMismatch(lazy"x and o must have equal lengths, got $(length(x)) and $(length(o))"))
    length(h) >= length(x) * length(w2s) || throw(DimensionMismatch(lazy"h has $(length(h)) values, $(length(w2s)) normalized copies of $(length(x)) need $(length(x) * length(w2s))"))
    for w in (w1, w2s...)
        w isa NoNorm && continue
        isnothing(w) || length(w) == n || throw(DimensionMismatch(lazy"weight has $(length(w)) values, x $n"))
    end
    backend = get_backend(x)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, RESIDUAL_NORM_WG)
    residual_norm_kernel!(backend, wg)(x, h, o, w1, w2s, Float32(scale), Float32(eps), Val(Int(n)), Val(wg), Val(W), Val(cld(n, wg)), backend; ndrange = wg * T)
    return x
end

@kernel function norm_add_kernel!(o, a, wa, b, wb, eps, ::Val{N}, ::Val{WG}, ::Val{W}, ::Val{NE}, backend) where {N, WG, W, NE}
    li = @index(Local, Linear)
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    av = lane_values(a, li, Val(WG), Val(N), Val(NE))
    bv = lane_values(b, li, Val(WG), Val(N), Val(NE))
    wav = lane_values(wa, li, Val(WG), Val(N), Val(NE))
    wbv = lane_values(wb, li, Val(WG), Val(N), Val(NE))
    sa = 1.0f0 / sqrt(group_sum!(buf, part, li, sumsq(av), Val(WG), Val(W), backend) / N + eps)
    sb = 1.0f0 / sqrt(group_sum!(buf, part, li, sumsq(bv), Val(WG), Val(W), backend) / N + eps)
    for k in 1:NE
        i = li + (k - 1) * WG
        if i <= N
            o[i] = scaled(av[k] * sa, wav, k) + scaled(bv[k] * sb, wbv, k)
        end
    end
end

"""
    norm_add!(o, a, wa, b, wb, eps) -> o

`o .= rmsnorm(a) .* wa .+ rmsnorm(b) .* wb`, in one launch: two branches of a sublayer,
each normalized, summed. Either weight may be `nothing`.
"""
function norm_add!(o::DenseVector{Float32}, a::DenseVector{Float32}, wa, b::DenseVector{Float32}, wb, eps::Real)
    n = length(o)
    length(a) == length(b) == n || throw(DimensionMismatch(lazy"o, a and b must have equal lengths, got $n, $(length(a)), $(length(b))"))
    for w in (wa, wb)
        isnothing(w) || length(w) == n || throw(DimensionMismatch(lazy"weight has $(length(w)) values, o $n"))
    end
    backend = get_backend(o)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, RESIDUAL_NORM_WG)
    norm_add_kernel!(backend, wg)(o, a, wa, b, wb, Float32(eps), Val(n), Val(wg), Val(W), Val(cld(n, wg)), backend; ndrange = wg)
    return o
end

# --- Expert routing -----------------------------------------------------------------------

# One workgroup, one logit per lane. `K` rounds of a workgroup argmax (ties to the lower
# index), each removing its winner; then lane 1 turns the winners into weights.
@kernel function route_topk_kernel!(ids, rw, logits, escale, ::Val{E}, ::Val{K}, ::Val{WG}) where {E, K, WG}
    li = @index(Local, Linear)
    vals = @localmem Float32 (WG,)
    idxs = @localmem Int32 (WG,)
    selv = @localmem Float32 (K,)
    seli = @localmem Int32 (K,)
    v = li <= E ? logits[li] : -Inf32
    for t in 1:K
        vals[li] = v
        idxs[li] = li % Int32
        @synchronize
        s = WG ÷ 2
        while s >= 1
            if li <= s
                v2 = vals[li + s]
                i2 = idxs[li + s]
                if v2 > vals[li] || (v2 == vals[li] && i2 < idxs[li])
                    vals[li] = v2
                    idxs[li] = i2
                end
            end
            @synchronize
            s ÷= 2
        end
        win = idxs[1]
        if li == 1
            selv[t] = vals[1]
            seli[t] = win
        end
        @synchronize
        li == win && (v = -Inf32)
    end
    if li == 1
        m = selv[1]
        total = 0.0f0
        for t in 1:K
            total += exp(selv[t] - m)
        end
        for t in 1:K
            e = seli[t]
            ids[t] = e - one(Int32)
            rw[t] = exp(selv[t] - m) / total * expert_scale(escale, e)
        end
    end
end

@inline expert_scale(::Nothing, e) = 1.0f0
@inline expert_scale(s, e) = s[e]

"""
    route_topk!(ids, rw, logits, escale) -> ids

Expert routing on the device: the `k = length(ids)` largest of `logits` (0-based expert
ids into `ids`, largest first), and their softmax weights renormalized over those `k`
(`exp(lᵢ - max) / Σ exp(lⱼ - max)`), each times `escale[id + 1]` (unless `escale` is
`nothing`) into `rw`. At most 1024 experts.
"""
function route_topk!(ids::DenseVector{Int32}, rw::DenseVector{Float32}, logits::DenseVector{Float32}, escale)
    E = length(logits)
    k = length(ids)
    1 <= k <= E || throw(ArgumentError(lazy"cannot select $k of $E experts"))
    E <= 1024 || throw(ArgumentError(lazy"$E experts; route_topk! takes at most 1024"))
    length(rw) == k || throw(DimensionMismatch(lazy"rw has $(length(rw)) values for $k experts"))
    isnothing(escale) || length(escale) == E || throw(DimensionMismatch(lazy"escale has $(length(escale)) values for $E experts"))
    backend = get_backend(logits)
    wg = max(nextpow(2, E), default_reduction_width(backend))
    route_topk_kernel!(backend, wg)(ids, rw, logits, escale, Val(E), Val(k), Val(wg); ndrange = wg)
    return ids
end

@kernel function glu_split_kernel!(out, gu, act, ::Val{F}) where {F}
    g = @index(Global, Linear) - 1
    if g < length(out)
        s, j = divrem(g, F)
        out[g + 1] = act(gu[2F * s + j + 1], gu[2F * s + F + j + 1])
    end
end

"""
    glu_split!(out, gu, F, act) -> out

For each slot `s`, `out[s*F .+ (1:F)] .= act.(g, u)` where `g` and `u` are the first and
second halves of `gu[s*2F .+ (1:2F)]` (a fused gate/up projection's output).
"""
function glu_split!(out::DenseVector{Float32}, gu::DenseVector{Float32}, F::Integer, act)
    F > 0 && iszero(length(out) % F) || throw(ArgumentError(lazy"length(out) = $(length(out)) is not a multiple of F = $F"))
    length(gu) >= 2 * length(out) || throw(DimensionMismatch(lazy"gu has $(length(gu)) values, $(length(out) ÷ F) slots need $(2 * length(out))"))
    glu_split_kernel!(get_backend(out), 256)(out, gu, act, Val(Int(F)); ndrange = length(out))
    return out
end

# --- Rotary position embedding (NEOX layout) -------------------------------------------

@kernel function rope_neox_kernel!(x, positions, base, factors, ::Val{HD}, ::Val{NH}) where {HD, NH}
    g = @index(Global, Linear) - 1
    half = HD ÷ 2
    t, r = divrem(g, NH * half)
    h, i = divrem(r, half)
    if t < length(positions)
        θ = Float32(positions[t + 1]) * base^(-2.0f0 * i / HD) / factor(factors, i)
        s, c = sincos(θ)
        o = (t * NH + h) * HD
        a = x[o + i + 1]
        b = x[o + i + half + 1]
        x[o + i + 1] = a * c - b * s
        x[o + i + half + 1] = a * s + b * c
    end
end

@inline factor(::Nothing, i) = 1.0f0
@inline factor(f, i) = f[i + 1]

"""
    rope_neox!(x, positions, base, factors, hd, nh) -> x

Rotates, in place, each `hd`-value head of `x` (`nh` heads per position, positions in
`positions`, 0-based) by NEOX rotary embedding: value `i` pairs with `i + hd/2`, at angle
`position * base^(-2i/hd) / factors[i + 1]`, or with no factor when `isnothing(factors)`.
"""
function rope_neox!(x::DenseVector{Float32}, positions::DenseVector{<:Integer}, base::Real, factors, hd::Integer, nh::Integer)
    iseven(hd) || throw(ArgumentError(lazy"head size $hd is odd"))
    length(x) == hd * nh * length(positions) ||
        throw(DimensionMismatch(lazy"x has $(length(x)) values, not hd * nh * positions = $(hd * nh * length(positions))"))
    isnothing(factors) || length(factors) == hd ÷ 2 || throw(DimensionMismatch(lazy"factors has $(length(factors)) values, not hd/2 = $(hd ÷ 2)"))
    backend = get_backend(x)
    rope_neox_kernel!(backend, 256)(x, positions, Float32(base), factors, Val(Int(hd)), Val(Int(nh)); ndrange = length(positions) * nh * (hd ÷ 2))
    return x
end

# --- Attention heads of one position: norm, rotation, cache write ------------------------

# The head `src[soff .+ (1:HD)]`, RMS-normalized (times `w`) when `normalize`, its first
# `ROT` values rotated when `rotate` (NEOX pairs `i`, `i + ROT/2`, angle
# `pos * base^(-2i/ROT) / factors[i]`; the rest pass through), times `scale`, written to
# `dst[doff .+ (1:HD)]`; `dst` may be `src`. `hv` holds the head meanwhile.
@inline function norm_rope_head!(
        dst, doff, src, soff, w, normalize, rotate, scale, factors, pos, base, eps, hv, buf, part, li, ::Val{HD}, ::Val{ROT}, ::Val{WG}, ::Val{W}, backend
    ) where {HD, ROT, WG, W}
    acc = 0.0f0
    for d in li:WG:HD
        a = src[soff + d]
        hv[d] = a
        acc = muladd(a, a, acc)
    end
    s = 1.0f0 / sqrt(group_sum!(buf, part, li, acc, Val(WG), Val(W), backend) / HD + eps)
    normalize || (s = 1.0f0)
    if rotate
        half = ROT ÷ 2
        for i in (li - 1):WG:(half - 1)
            θ = Float32(pos) * base^(-2.0f0 * i / ROT) / factor(factors, i)
            sn, c = sincos(θ)
            a = scaled(hv[i + 1] * s, w, i + 1)
            b = scaled(hv[i + half + 1] * s, w, i + half + 1)
            dst[doff + i + 1] = (a * c - b * sn) * scale
            dst[doff + i + half + 1] = (a * sn + b * c) * scale
        end
        for d in (ROT + li):WG:HD
            dst[doff + d] = scaled(hv[d] * s, w, d) * scale
        end
    else
        for d in li:WG:HD
            dst[doff + d] = scaled(hv[d] * s, w, d) * scale
        end
    end
    return nothing
end

# Workgroup `t * (NH + 2NKV) + g + 1` takes token `t` (position `positions[t + 1]`, its q, k
# and v from `qo`, `ko`, `vo` plus `t * S` in `q`, `k`, `v`) and its query head g (in place),
# key head g - NH (to `kcache`) or value head g - NH - NKV (to `vcache`), at the position's
# slot of the `NS`-slot caches. Only the last `NS` positions are written, so that no two of
# them share a slot.
@kernel function attn_heads_kernel!(
        q, k, v, kcache, vcache, qw, kw, factors, positions, base, eps, qscale, qo, ko, vo, S, ::Val{VNORM},
        ::Val{HD}, ::Val{ROT}, ::Val{NH}, ::Val{NKV}, ::Val{NS}, ::Val{WG}, ::Val{W}, backend
    ) where {VNORM, HD, ROT, NH, NKV, NS, WG, W}
    li = @index(Local, Linear)
    t, g = divrem(@index(Group, Linear) - 1, NH + 2NKV)
    hv = @localmem Float32 (HD,)
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    pos = Int(positions[t + 1])
    cached = pos + NS > Int(positions[end])
    if g < NH
        norm_rope_head!(q, qo + t * S + g * HD, q, qo + t * S + g * HD, qw, true, true, qscale, factors, pos, base, eps, hv, buf, part, li, Val(HD), Val(ROT), Val(WG), Val(W), backend)
    elseif g < NH + NKV
        kh = g - NH
        cached && norm_rope_head!(kcache, ((pos % NS) * NKV + kh) * HD, k, ko + t * S + kh * HD, kw, true, true, 1.0f0, factors, pos, base, eps, hv, buf, part, li, Val(HD), Val(ROT), Val(WG), Val(W), backend)
    else
        vh = g - NH - NKV
        cached && norm_rope_head!(vcache, ((pos % NS) * NKV + vh) * HD, v, vo + t * S + vh * HD, nothing, VNORM, false, 1.0f0, factors, pos, base, eps, hv, buf, part, li, Val(HD), Val(ROT), Val(WG), Val(W), backend)
    end
end

"""
    attn_heads!(q, k, v, kcache, vcache, qw, kw, factors, positions, base, eps, hd, nh, nkv;
                rot = hd, vnorm = true, qscale = 1) -> q

Prepares one position's attention inputs in one launch. Each head of `q` (`nh` of `hd`) is
RMS-normalized times `qw`, its first `rot` values rotated (NEOX pairs `i`, `i + rot/2`,
angle `pos * base^(-2i/rot) / factors[i+1]`; the rest pass through), and multiplied by
`qscale`, in place. Each head of `k` (`nkv`) is normalized times `kw`, rotated, and
written to `kcache` at position `positions[1]`'s slot. Each head of `v` is normalized
without a weight (unless `vnorm` is false) and written to `vcache`. `v` may be `k`: it is
read unnormalized. The caches are `hd × nkv × ns`, slot slowest, of any float type (values
are rounded to it); position `p` is in slot `p % ns`.
"""
function attn_heads!(
        q::DenseVector{Float32}, k::DenseVector{Float32}, v::DenseVector{Float32}, kcache::DenseVector{<:AbstractFloat}, vcache::DenseVector{<:AbstractFloat},
        qw, kw, factors, positions::DenseVector{<:Integer}, base::Real, eps::Real, hd::Integer, nh::Integer, nkv::Integer;
        rot::Integer = hd, vnorm::Bool = true, qscale::Real = 1
    )
    iseven(hd) || throw(ArgumentError(lazy"head size $hd is odd"))
    iseven(rot) && 0 < rot <= hd || throw(ArgumentError(lazy"rotated size $rot must be even and in 2:$hd"))
    length(q) == hd * nh || throw(DimensionMismatch(lazy"q has $(length(q)) values, not hd * nh = $(hd * nh)"))
    length(k) == length(v) == hd * nkv || throw(DimensionMismatch(lazy"k and v need hd * nkv = $(hd * nkv) values"))
    length(kcache) == length(vcache) && length(kcache) >= hd * nkv && iszero(length(kcache) % (hd * nkv)) ||
        throw(DimensionMismatch(lazy"caches must be equal positive multiples of hd * nkv = $(hd * nkv)"))
    length(qw) == length(kw) == hd || throw(DimensionMismatch(lazy"q and k norm weights need hd = $hd values"))
    isnothing(factors) || length(factors) == rot ÷ 2 || throw(DimensionMismatch(lazy"factors has $(length(factors)) values, not rot/2 = $(rot ÷ 2)"))
    length(positions) == 1 || throw(DimensionMismatch(lazy"positions must hold one position, got $(length(positions))"))
    launch_attn_heads!(q, k, v, 0, 0, 0, 0, kcache, vcache, qw, kw, factors, positions, base, eps, hd, nh, nkv, rot, vnorm, qscale)
    return q
end

"""
    attn_heads!(y, R, qo, ko, vo, kcache, vcache, qw, kw, factors, positions, base, eps, hd, nh, nkv;
                rot = hd, vnorm = true, qscale = 1) -> y

The same for `T = length(positions)` tokens at once: `y` holds `T` columns of `R` values,
token `t`'s queries, keys and values starting after `y[t * R + qo]`, `y[t * R + ko]` and
`y[t * R + vo]` (`vo == ko` when the values are the keys). Every token's keys and values go
to the caches, except where a later token of the chunk takes the same slot.
"""
function attn_heads!(
        y::DenseVector{Float32}, R::Integer, qo::Integer, ko::Integer, vo::Integer, kcache::DenseVector{<:AbstractFloat}, vcache::DenseVector{<:AbstractFloat},
        qw, kw, factors, positions::DenseVector{<:Integer}, base::Real, eps::Real, hd::Integer, nh::Integer, nkv::Integer;
        rot::Integer = hd, vnorm::Bool = true, qscale::Real = 1
    )
    T = length(positions)
    iseven(hd) || throw(ArgumentError(lazy"head size $hd is odd"))
    iseven(rot) && 0 < rot <= hd || throw(ArgumentError(lazy"rotated size $rot must be even and in 2:$hd"))
    length(y) == T * R || throw(DimensionMismatch(lazy"y has $(length(y)) values, not $T columns of R = $R"))
    max(qo + hd * nh, ko + hd * nkv, vo + hd * nkv) <= R || throw(DimensionMismatch(lazy"the heads do not fit in a column of R = $R values"))
    length(kcache) == length(vcache) && length(kcache) >= hd * nkv && iszero(length(kcache) % (hd * nkv)) ||
        throw(DimensionMismatch(lazy"caches must be equal positive multiples of hd * nkv = $(hd * nkv)"))
    length(qw) == length(kw) == hd || throw(DimensionMismatch(lazy"q and k norm weights need hd = $hd values"))
    isnothing(factors) || length(factors) == rot ÷ 2 || throw(DimensionMismatch(lazy"factors has $(length(factors)) values, not rot/2 = $(rot ÷ 2)"))
    iszero(T) && return y
    launch_attn_heads!(y, y, y, qo, ko, vo, R, kcache, vcache, qw, kw, factors, positions, base, eps, hd, nh, nkv, rot, vnorm, qscale)
    return y
end

function launch_attn_heads!(q, k, v, qo, ko, vo, S, kcache, vcache, qw, kw, factors, positions, base, eps, hd, nh, nkv, rot, vnorm, qscale)
    backend = get_backend(q)
    W = default_reduction_width(backend)
    wg = 256
    attn_heads_kernel!(backend, wg)(
        q, k, v, kcache, vcache, qw, kw, factors, positions, Float32(base), Float32(eps), Float32(qscale), Int(qo), Int(ko), Int(vo), Int(S), Val(vnorm),
        Val(Int(hd)), Val(Int(rot)), Val(Int(nh)), Val(Int(nkv)), Val(length(kcache) ÷ (Int(hd) * Int(nkv))), Val(wg), Val(W), backend; ndrange = wg * (nh + 2nkv) * length(positions)
    )
    return nothing
end

# --- Greedy token choice ----------------------------------------------------------------

# The larger of two (value, index) candidates; the lower index on equal values.
@inline better(a, i, b, j) = b > a || (b == a && j < i)

# Each workgroup writes the best of its `WG`-strided share of `x` to `bestv[g]`, `besti[g]`.
@kernel function argmax_kernel!(bestv, besti, x, ::Val{WG}) where {WG}
    li = @index(Local, Linear)
    g = @index(Group, Linear)
    gl = @index(Global, Linear)
    bv = @localmem Float32 (WG,)
    bi = @localmem Int32 (WG,)
    v = -Inf32
    idx = Int32(typemax(Int32))
    for i in gl:@ndrange()[1]:length(x)
        a = x[i]
        if better(v, idx, a, Int32(i - 1))
            v = a
            idx = Int32(i - 1)
        end
    end
    bv[li] = v
    bi[li] = idx
    @synchronize
    o = WG ÷ 2
    while o >= 1
        if li <= o && better(bv[li], bi[li], bv[li + o], bi[li + o])
            bv[li] = bv[li + o]
            bi[li] = bi[li + o]
        end
        @synchronize
        o ÷= 2
    end
    if isone(li)
        bestv[g] = bv[1]
        besti[g] = bi[1]
    end
end

@kernel function argmax_final_kernel!(out, bestv, besti, ::Val{NG}) where {NG}
    li = @index(Local, Linear)
    bv = @localmem Float32 (NG,)
    bi = @localmem Int32 (NG,)
    bv[li] = bestv[li]
    bi[li] = besti[li]
    @synchronize
    o = NG ÷ 2
    while o >= 1
        if li <= o && better(bv[li], bi[li], bv[li + o], bi[li + o])
            bv[li] = bv[li + o]
            bi[li] = bi[li + o]
        end
        @synchronize
        o ÷= 2
    end
    if isone(li)
        out[1] = bi[1]
    end
end

"""
    greedy!(out, logits, bestv, besti) -> out

Writes the 0-based index of the largest of `logits` (the first, on ties) to `out[1]`, on the
device: the next token of greedy decoding, without copying the logits to the host.
`bestv` (`Float32`) and `besti` (`Int32`) are scratch of `GREEDY_GROUPS` values each.
"""
function greedy!(out::DenseVector{<:Integer}, logits::DenseVector{Float32}, bestv::DenseVector{Float32}, besti::DenseVector{Int32})
    isempty(logits) && throw(ArgumentError("no logits"))
    length(bestv) >= GREEDY_GROUPS && length(besti) >= GREEDY_GROUPS ||
        throw(DimensionMismatch(lazy"bestv and besti need $GREEDY_GROUPS values each"))
    backend = get_backend(logits)
    wg = 256
    argmax_kernel!(backend, wg)(bestv, besti, logits, Val(wg); ndrange = wg * GREEDY_GROUPS)
    argmax_final_kernel!(backend, GREEDY_GROUPS)(out, bestv, besti, Val(GREEDY_GROUPS); ndrange = GREEDY_GROUPS)
    return out
end

const GREEDY_GROUPS = 64

# --- Attention of one query position over a KV cache ------------------------------------

# Sum of `v` over a workgroup of `WG` lanes, every lane receiving it: `tree_reduce!` within
# each `W`-lane wavefront (`buf`, `WG` entries, is its scratch on backends without
# shuffles), then the `WG ÷ W` wavefront sums through `part`. Every lane must call it.
@inline function group_sum!(buf, part, li, v, ::Val{WG}, ::Val{W}, backend) where {WG, W}
    wave, lane = divrem(li - 1, W)
    s = tree_reduce!(buf, li, lane, W, v, backend)
    if iszero(lane)
        part[wave + 1] = s
    end
    @synchronize
    t = 0.0f0
    for i in 1:(WG ÷ W)
        t += part[i]
    end
    @synchronize
    return t
end

# Threads of `residual_norm!`'s single workgroup.
const RESIDUAL_NORM_WG = 1024

@inline function group_max!(buf, li, v, ::Val{WG}) where {WG}
    buf[li] = v
    @synchronize
    o = WG ÷ 2
    while o >= 1
        if li <= o
            buf[li] = max(buf[li], buf[li + o])
        end
        @synchronize
        o ÷= 2
    end
    s = buf[1]
    @synchronize
    return s
end

# `a[i0 + (i - 1) * stride]` for `i` in `1:N` (zeros for `a === nothing`), and the same
# stride's `acc .+ p .* a[...]`.
@inline strided_load(a, i0, stride, ::Val{N}) where {N} = ntuple(i -> a[i0 + (i - 1) * stride], Val(N))
@inline strided_load(::Nothing, i0, stride, ::Val{N}) where {N} = ntuple(_ -> 0.0f0, Val(N))
@inline strided_muladd(p, a, i0, stride, acc::NTuple{N}) where {N} = ntuple(i -> muladd(p, a[i0 + (i - 1) * stride], acc[i]), Val(N))

# Attention over at most `C` positions: one workgroup per query head; each wavefront (`W`
# lanes) takes every `WG ÷ W`-th position. For a score, lane `l` multiplies values
# `l, l + W, ...` of the query (held in registers) and the cached key, and the wavefront sums
# them. Scores go to `scores[h * C .+ (1:C)]` and become softmax weights there. For the output, each wavefront sums
# its positions' weighted values, and `vsum` (`WG ÷ W` rows of `HD`) adds the wavefronts.
# Every lane runs the same number of score iterations (a position past `last` is computed
# from position `last` and discarded), because `tree_reduce!` may synchronize the group.
@kernel function attention_head_kernel!(out, q, kcache, vcache, scores, lastp, window, ::Val{HD}, ::Val{NH}, ::Val{NKV}, ::Val{NS}, ::Val{C}, ::Val{WG}, ::Val{W}, ::Val{NV}, ::Val{VS}, backend) where {HD, NH, NKV, NS, C, WG, W, NV, VS}
    last = last_position(lastp)
    first = first_position(last, window)
    li = @index(Local, Linear)
    h = @index(Group, Linear) - 1
    kvh = h ÷ (NH ÷ NKV)
    NW = WG ÷ W
    wave, lane = divrem(li - 1, W)
    red = @localmem Float32 (WG,)
    buf = @localmem Float32 (WG,)
    vsum = @localmem Float32 (VS,)
    qv = strided_load(q, h * HD + lane + 1, W, Val(NV))
    sbase = h * C - first
    m = -Inf32
    for u0 in first:NW:last
        u = u0 + wave
        kb = ((min(u, last) % NS) * NKV + kvh) * HD
        s = 0.0f0
        for i in 1:NV
            s = muladd(qv[i], kcache[kb + lane + (i - 1) * W + 1], s)
        end
        s = tree_reduce!(red, li, lane, W, s, backend)
        if iszero(lane) && u <= last
            scores[sbase + u + 1] = s
            m = max(m, s)
        end
    end
    m = group_max!(buf, li, m, Val(WG))
    z = 0.0f0
    for u in (first + li - 1):WG:last
        p = exp(scores[sbase + u + 1] - m)
        scores[sbase + u + 1] = p
        z += p
    end
    z = group_sum!(buf, vsum, li, z, Val(WG), Val(W), backend)
    acc = strided_load(nothing, 0, W, Val(NV))
    for u in (first + wave):NW:last
        p = scores[sbase + u + 1]
        vb = ((u % NS) * NKV + kvh) * HD + lane + 1
        acc = strided_muladd(p, vcache, vb, W, acc)
    end
    for i in 1:NV
        vsum[wave * HD + lane + (i - 1) * W + 1] = acc[i]
    end
    @synchronize
    for d in li:WG:HD
        t = 0.0f0
        for wv in 0:(NW - 1)
            t += vsum[wv * HD + d]
        end
        out[h * HD + d] = t / z
    end
end


# Attention over more than `C` positions, in chunks of `C`.
# Workgroup (kvh, c) handles positions `c0 = first + c * C` to `c1 = min(c0 + C - 1, last)`
# for the `G = NH ÷ NKV` query heads that read key/value head `kvh`, so each cached key and
# value is read once. Keys: each wavefront (`W` lanes) takes every `WG ÷ W`-th position;
# lane `l` holds values `l, l + W, ...` of the key and multiplies them with the queries
# (in `qs`), and the wavefront sums them into `sc`. Thread `g < G` then turns head `g`'s
# scores into weights `exp(score - m)` with their sum `z`. Values: each thread sums the
# weighted values of its dimensions over the chunk. `(acc, m, z)` per head go
# to `part` for `attention_combine_kernel!`.
@kernel function attention_chunk_kernel!(
        part, q, kcache, vcache, lastp, window, nchunks,
        ::Val{HD}, ::Val{NH}, ::Val{NKV}, ::Val{NS}, ::Val{C}, ::Val{WG}, ::Val{W}, ::Val{NV}, ::Val{QS}, ::Val{SC}, backend
    ) where {HD, NH, NKV, NS, C, WG, W, NV, QS, SC}
    li = @index(Local, Linear)
    gk, gc = @index(Group, NTuple)
    kvh = gk - 1
    c = gc - 1
    if kvh < NKV
        G = NH ÷ NKV
        NW = WG ÷ W
        wave, lane = divrem(li - 1, W)
        qs = @localmem Float32 (QS,)
        sc = @localmem Float32 (SC,)
        mz = @localmem Float32 (2 * NH,)
        red = @localmem Float32 (WG,)
        last = last_position(lastp)
        c0 = first_position(last, window) + c * C
        c1 = min(c0 + C - 1, last)
        for i in li:WG:(G * HD)
            qs[i] = q[kvh * G * HD + i]
        end
        @synchronize
        for ub in 0:NW:(c1 - c0)
            u = c0 + ub + wave
            kv = strided_load(kcache, ((min(u, c1) % NS) * NKV + kvh) * HD + lane + 1, W, Val(NV))
            for g in 0:(G - 1)
                s = 0.0f0
                for i in 1:NV
                    s = muladd(qs[g * HD + lane + (i - 1) * W + 1], kv[i], s)
                end
                s = tree_reduce!(red, li, lane, W, s, backend)
                if iszero(lane) && u <= c1
                    sc[g * C + ub + wave + 1] = s
                end
            end
        end
        @synchronize
        if li <= G
            g = li - 1
            m = -Inf32
            for u in 0:(c1 - c0)
                m = max(m, sc[g * C + u + 1])
            end
            z = 0.0f0
            for u in 0:(c1 - c0)
                p = exp(sc[g * C + u + 1] - m)
                sc[g * C + u + 1] = p
                z += p
            end
            mz[2g + 1] = m
            mz[2g + 2] = z
        end
        @synchronize
        for d in li:WG:HD
            acc = value_sums(sc, vcache, c0, c1, NKV, NS, kvh, HD, d, C, Val(G))
            for g in 0:(G - 1)
                part[(c * NH + kvh * G + g) * HD + d] = acc[g + 1]
            end
        end
        if li <= G
            h = kvh * G + li - 1
            moff = nchunks * NH * HD
            part[moff + 2 * (c * NH + h) + 1] = mz[2li - 1]
            part[moff + 2 * (c * NH + h) + 2] = mz[2li]
        end
    end
end

# For dimension `d`, the weighted value sums over positions `c0:c1` of the `G` heads, whose
# weights are `sc[g * C .+ (1:npos)]`.
# The values of `VSTEP` positions are loaded together, so their latencies overlap; the sums
# still run over the positions in order.
@inline function value_sums(sc, vcache, c0, c1, NKV, NS, kvh, HD, d, C, ::Val{G}) where {G}
    acc = ntuple(_ -> 0.0f0, Val(G))
    n = c1 - c0 + 1
    for u0 in 0:VSTEP:(n - 1)
        vs = ntuple(k -> vcache[(((c0 + min(u0 + k - 1, n - 1)) % NS) * NKV + kvh) * HD + d], Val(VSTEP))
        for k in 1:VSTEP
            u = u0 + k - 1
            if u < n
                acc = let acc = acc, v = vs[k]
                    ntuple(g -> muladd(sc[(g - 1) * C + u + 1], v, acc[g]), Val(G))
                end
            end
        end
    end
    return acc
end

const VSTEP = 8

# Multiply-accumulate of 16×16 tiles across one 32-lane wavefront: `D = A * B + C`, A and B
# in `Float16`, C and D in `Float32`. Lane `l` (0-based) holds 8 values of each: of A, row
# `l % 16` and columns `8 * (l ÷ 16) .+ (0:7)`; of B, C and D, column `l % 16` and rows
# `8 * (l ÷ 16) .+ (0:7)`. A backend with such an instruction says so through `has_mma_tile`
# and defines `mma_tile`; every lane of the wavefront must call it.
has_mma_tile(::KernelAbstractions.Backend) = false
function mma_tile end

# Values of `mma_tile`'s input type that sum to `x` (for `|x| < 65504`): `x` itself for
# `Float16`; for wider floats, its `Float16` rounding and the rounded remainder, together
# 22 significant bits.
@inline mma_parts(x::Float16) = (x,)
@inline function mma_parts(x::AbstractFloat)
    hi = Float16(x)
    return (hi, Float16(x - hi))
end

# A lane's 8 values as tiles of parts: tile `j` holds part `j` of each value.
@inline function tile_parts(x::NTuple{8})
    ps = map(mma_parts, x)
    return ntuple(j -> map(p -> p[j], ps), Val(length(first(ps))))
end

# `C + A * B` from the parts of A and B. Products of parts `i` and `j` with
# `i + j > max(NA, NB) + 1` lie below the precision of the parts and are left out.
@inline function mma_parts_sum(as::NTuple{NA}, bs::NTuple{NB}, c, backend) where {NA, NB}
    for i in 1:NA, j in 1:NB
        if i + j <= max(NA, NB) + 1
            c = mma_tile(as[i], bs[j], c, backend)
        end
    end
    return c
end

@inline load8(a, i0) = ntuple(k -> a[i0 + k], Val(8))
# `a[i0 .+ (1:8)]` as one unchecked vector load: `i0` must be a multiple of 8 with
# `i0 + 8 <= length(a)`, and `a` 16-byte aligned.
@inline function vload8(a, i0)
    p = reinterpret(Core.LLVMPtr{NTuple{8, VecElement{eltype(a)}}, 1}, pointer(a))
    return map(v -> v.value, unsafe_load(p, i0 ÷ 8 + 1, Val(16)))
end
@inline keep8(x, keep) = map(v -> ifelse(keep, v, zero(v)), x)
@inline zero8() = ntuple(_ -> 0.0f0, Val(8))
# `a[i0 + k]` for `k <= n` when `keep`, otherwise zero.
@inline masked8(a, i0, keep, n) = ntuple(k -> ifelse(keep & (k <= n), a[i0 + k], 0.0f0), Val(8))
# Value `d` (0-based) of key/value head `kvh` at positions `p0 .+ (0:7)`, clamped to `p1`.
@inline values8(v, p0, p1, NS, NKV, kvh, HD, d) = ntuple(k -> v[((min(p0 + k - 1, p1) % NS) * NKV + kvh) * HD + d + 1], Val(8))

# Attention over more than `C` positions with `mma_tile`, for 32-lane wavefronts and at most
# 16 query heads per key/value head. Workgroups and the `part` output are those of
# `attention_chunk_kernel!`. Scores: the `G` queries (rows of A, padded to 16) times the keys
# of 16 positions (columns of B), summed over tiles of 16 dimensions; each of the `C ÷ 16`
# position tiles takes `NDS` wavefronts, which split the dimensions and add their sums
# through `sp`. Values: each wavefront takes tiles of 16 dimensions and multiplies the
# weights (`G` rows) by the values of each position tile. Every input enters the tile
# multiplies as its `mma_parts`.
@kernel function attention_mma_kernel!(
        part, q, kcache, vcache, lastp, window, nchunks,
        ::Val{HD}, ::Val{NH}, ::Val{NKV}, ::Val{NS}, ::Val{C}, ::Val{WG}, ::Val{SP}, ::Val{SC}, backend
    ) where {HD, NH, NKV, NS, C, WG, SP, SC}
    li = @index(Local, Linear)
    gk, gc = @index(Group, NTuple)
    kvh = gk - 1
    c = gc - 1
    if kvh < NKV
        G = NH ÷ NKV
        NW = WG ÷ 32
        NPT = C ÷ 16
        NDS = NW ÷ NPT
        TPS = HD ÷ 16 ÷ NDS
        wave, lane = divrem(li - 1, 32)
        r = lane % 16
        half = lane ÷ 16
        sp = @localmem Float32 (SP,)
        sc = @localmem Float32 (SC,)
        mz = @localmem Float32 (2 * NH,)
        last = last_position(lastp)
        c0 = first_position(last, window) + c * C
        c1 = min(c0 + C - 1, last)
        pt = wave % NPT
        ds = wave ÷ NPT
        kb = ((min(c0 + pt * 16 + r, c1) % NS) * NKV + kvh) * HD + 8 * half
        qb = (kvh * G + min(r, G - 1)) * HD + 8 * half
        s = zero8()
        for i in 0:(TPS - 1)
            d0 = (ds * TPS + i) * 16
            s = mma_parts_sum(tile_parts(keep8(vload8(q, qb + d0), r < G)), tile_parts(vload8(kcache, kb + d0)), s, backend)
        end
        for k in 1:8
            g = 8 * half + k - 1
            if g < G
                sp[(ds * G + g) * C + pt * 16 + r + 1] = s[k]
            end
        end
        @synchronize
        for i in li:WG:(G * C)
            t = 0.0f0
            for d in 0:(NDS - 1)
                t += sp[d * G * C + i]
            end
            sc[i] = t
        end
        @synchronize
        if li <= G
            g = li - 1
            m = -Inf32
            for u in 0:(c1 - c0)
                m = max(m, sc[g * C + u + 1])
            end
            z = 0.0f0
            for u in 0:(c1 - c0)
                p = exp(sc[g * C + u + 1] - m)
                sc[g * C + u + 1] = p
                z += p
            end
            mz[2g + 1] = m
            mz[2g + 2] = z
        end
        @synchronize
        nv = c1 - c0 + 1
        for j in 0:(cld(HD ÷ 16, NW) - 1)
            dt = wave + j * NW
            if dt < HD ÷ 16
                o = zero8()
                for p in 0:(NPT - 1)
                    u0 = p * 16 + 8 * half
                    w = masked8(sc, min(r, G - 1) * C + u0, r < G, nv - u0)
                    o = mma_parts_sum(tile_parts(w), tile_parts(values8(vcache, c0 + u0, c1, NS, NKV, kvh, HD, dt * 16 + r)), o, backend)
                end
                for k in 1:8
                    g = 8 * half + k - 1
                    if g < G
                        part[(c * NH + kvh * G + g) * HD + dt * 16 + r + 1] = o[k]
                    end
                end
            end
        end
        if li <= G
            h = kvh * G + li - 1
            moff = nchunks * NH * HD
            part[moff + 2 * (c * NH + h) + 1] = mz[2li - 1]
            part[moff + 2 * (c * NH + h) + 2] = mz[2li]
        end
    end
end

# Rescales each chunk's sums by `exp(m_c - M)` (`M` the largest `m_c`) and divides by the
# rescaled total weight. A workgroup takes `DP` values of one query head: its lanes find
# `M` and the total weight together, then each of its `WG ÷ DP` lane groups sums every
# `WG ÷ DP`-th chunk of its values, the groups' sums added through workgroup memory. Chunk
# loops are `while` loops with lanes striding, so no lane waits on a long serial chain of
# loads.
@kernel function attention_combine_kernel!(out, part, nchunks, ::Val{HD}, ::Val{NH}, ::Val{WG}, ::Val{DP}, ::Val{W}, backend) where {HD, NH, WG, DP, W}
    li = @index(Local, Linear)
    h, blk = divrem(@index(Group, Linear) - 1, HD ÷ DP)
    CG = WG ÷ DP
    cg, dl = divrem(li - 1, DP)
    d = blk * DP + dl + 1
    buf = @localmem Float32 (WG,)
    wsum = @localmem Float32 (32,)
    moff = nchunks * NH * HD
    mloc = -Inf32
    c = li - 1
    while c < nchunks
        mloc = max(mloc, part[moff + 2 * (c * NH + h) + 1])
        c += WG
    end
    M = group_max!(buf, li, mloc, Val(WG))
    zloc = 0.0f0
    c = li - 1
    while c < nchunks
        zloc += exp(part[moff + 2 * (c * NH + h) + 1] - M) * part[moff + 2 * (c * NH + h) + 2]
        c += WG
    end
    Z = group_sum!(buf, wsum, li, zloc, Val(WG), Val(W), backend)
    acc = 0.0f0
    c = cg
    while c < nchunks
        acc = muladd(exp(part[moff + 2 * (c * NH + h) + 1] - M), part[(c * NH + h) * HD + d], acc)
        c += CG
    end
    buf[li] = acc
    @synchronize
    if iszero(cg)
        s = 0.0f0
        for g in 0:(CG - 1)
            s += buf[g * DP + dl + 1]
        end
        out[h * HD + d] = s / Z
    end
end

# Head values per workgroup of `attention_combine_kernel!`.
combine_values(hd) = iszero(hd % 64) ? 64 : 32

# Positions per workgroup of `attention!`.
const ATTN_CHUNK = 64

# The positions the attention kernels attend, `first_position(last, window):last`: `last`
# is given, or read from a device array (its first entry) so that one recorded launch
# serves every position; `window` 0 attends every earlier position.
@inline last_position(p::Integer) = Int(p)
@inline last_position(p::AbstractVector) = Int(p[1])
@inline first_position(last, window) = iszero(window) ? 0 : max(0, last - window + 1)

"""
    attention_chunks(last, window) -> Int

The number of `ATTN_CHUNK`-position chunks `attention!` splits positions
`first_position(last, window):last` into, which sets its launch grids.
"""
attention_chunks(last::Integer, window::Integer) = cld(last - first_position(last, window) + 1, ATTN_CHUNK)

# The kernels' position arguments for `first:last`: the host values, or the device array
# `last_from` (holding `last` when the kernels run) and `window`.
position_args(::Nothing, first, last, window) = (Int(last), iszero(first) ? 0 : Int(last - first + 1))
function position_args(last_from::AbstractVector, first, last, window)
    first == first_position(last, window) ||
        throw(ArgumentError(lazy"positions $first:$last are not the window of $window positions ending at $last"))
    return (last_from, Int(window))
end

"""
    attention_scratch_length(ns, nh, hd) -> Int

The scratch `attention!` needs for caches of `ns` slots and `nh` query heads of `hd`.
"""
attention_scratch_length(ns::Integer, nh::Integer, hd::Integer) = max(cld(ns, ATTN_CHUNK) * nh * (hd + 2), nh * ATTN_CHUNK)

"""
    attention!(out, q, kcache, vcache, scratch, first, last, hd, nh, nkv, ns; last_from = nothing, window = 0) -> out

Scaled-by-one dot-product attention of the query `q` (`nh` heads of `hd`) over cache
positions `first:last` (0-based) of `kcache` and `vcache` (each `hd × nkv × ns`, slot slowest,
of any float type, read as `Float32`; position `p` is in slot `p % ns`, so the span may
be at most `ns` positions), query head `h` reading key/value head
`h ÷ (nh ÷ nkv)`. Writes the `nh` heads of
`hd` to `out`. `scratch` needs `attention_scratch_length(ns, nh, hd)` values. `hd` must be
a multiple of the device's reduction width (32 on AMD RDNA).

With `last_from`, a device array, the kernels read the last position from its first entry
when they run and attend the `window` positions ending there (every earlier position for
`window` 0); `first:last` must be that span for the current position, as it sets the grid,
which stays valid for every position with the same `attention_chunks(last, window)`.
"""
function attention!(
        out::DenseVector{Float32}, q::DenseVector{Float32}, kcache::DenseVector{<:AbstractFloat}, vcache::DenseVector{<:AbstractFloat},
        scratch::DenseVector{Float32}, first::Integer, last::Integer, hd::Integer, nh::Integer, nkv::Integer, ns::Integer;
        last_from = nothing, window::Integer = 0,
    )
    iszero(nh % nkv) || throw(ArgumentError(lazy"$nh query heads are not a multiple of $nkv key/value heads"))
    0 <= first <= last && last - first < ns || throw(ArgumentError(lazy"positions $first:$last do not fit a cache of $ns slots"))
    length(q) == length(out) == hd * nh || throw(DimensionMismatch(lazy"q and out need hd * nh = $(hd * nh) values"))
    length(kcache) == length(vcache) == hd * nkv * ns || throw(DimensionMismatch(lazy"caches need hd * nkv * ns = $(hd * nkv * ns) values"))
    length(scratch) >= attention_scratch_length(ns, nh, hd) ||
        throw(DimensionMismatch(lazy"scratch needs attention_scratch_length(ns, nh, hd) = $(attention_scratch_length(ns, nh, hd)) values"))
    backend = get_backend(q)
    W = default_reduction_width(backend)
    iszero(hd % W) || throw(ArgumentError(lazy"head size $hd is not a multiple of the reduction width $W"))
    wg = 256
    G = nh ÷ nkv
    nchunks = cld(last - first + 1, ATTN_CHUNK)
    lastp, win = position_args(last_from, first, last, window)
    # The chunk kernels' workgroups past key/value head `nkv` do nothing; one such column is
    # added when the grid would otherwise sit on the dispatch-size penalty of `padded_groups`.
    gx = padded_groups(nkv * nchunks, wg) == nkv * nchunks ? Int(nkv) : nkv + 1
    if isone(nchunks)
        attention_head_kernel!(backend, wg)(
            out, q, kcache, vcache, scratch, lastp, win, Val(Int(hd)), Val(Int(nh)), Val(Int(nkv)), Val(Int(ns)), Val(ATTN_CHUNK),
            Val(wg), Val(W), Val(Int(hd) ÷ W), Val(wg ÷ W * Int(hd)), backend; ndrange = wg * nh
        )
    elseif has_mma_tile(backend) && W == 32 && G <= 16 && all(a -> iszero(UInt(pointer(a)) % 16), (q, kcache))
        NDS = wg ÷ 32 ÷ (ATTN_CHUNK ÷ 16)
        attention_mma_kernel!(backend, (wg, 1))(
            scratch, q, kcache, vcache, lastp, win, nchunks,
            Val(Int(hd)), Val(Int(nh)), Val(Int(nkv)), Val(Int(ns)), Val(ATTN_CHUNK), Val(wg), Val(NDS * G * ATTN_CHUNK), Val(G * ATTN_CHUNK), backend;
            ndrange = (wg * gx, nchunks)
        )
        DP = combine_values(Int(hd))
        attention_combine_kernel!(backend, wg)(out, scratch, nchunks, Val(Int(hd)), Val(Int(nh)), Val(wg), Val(DP), Val(W), backend; ndrange = wg * nh * (Int(hd) ÷ DP))
    else
        attention_chunk_kernel!(backend, (wg, 1))(
            scratch, q, kcache, vcache, lastp, win, nchunks,
            Val(Int(hd)), Val(Int(nh)), Val(Int(nkv)), Val(Int(ns)), Val(ATTN_CHUNK), Val(wg), Val(W), Val(Int(hd) ÷ W), Val(G * Int(hd)), Val(G * ATTN_CHUNK), backend;
            ndrange = (wg * gx, nchunks)
        )
        DP = combine_values(Int(hd))
        attention_combine_kernel!(backend, wg)(out, scratch, nchunks, Val(Int(hd)), Val(Int(nh)), Val(wg), Val(DP), Val(W), backend; ndrange = wg * nh * (Int(hd) ÷ DP))
    end
    return out
end

# --- Attention of a chunk of positions ------------------------------------------------------

# The keys a chunk attention workgroup reads per step: 16 per wavefront.
const CHUNK_KEYS = 64

# Query row `gr` (0-based) of a key/value head: token `gr ÷ G`, query head `kvh * G + gr % G`.
@inline chunk_row(gr, G, kvh) = (gr ÷ G, kvh * G + gr % G)

# A lane's 8 values of query row `gr` (the token clamped to `T - 1`), dimensions `d .+ (1:8)`.
@inline function chunk_query8(y, R, qo, gr, G, kvh, T, HD, d)
    t, h = chunk_row(gr, G, kvh)
    return load8(y, min(t, T - 1) * R + qo + h * HD + d)
end

# Scores of 16 keys (rows) against 16 query rows (columns): `mma_tile` over the head's
# dimensions, every input as its `mma_parts`.
@inline function chunk_scores(y, R, qo, kcache, kb, kvh, gr, G, T, ::Val{HD}, ::Val{NKV}, ::Val{NS}, half, backend) where {HD, NKV, NS}
    s = zero8()
    kbase = ((kb % NS) * NKV + kvh) * HD + 8 * half
    for d0 in 0:16:(HD - 1)
        s = mma_parts_sum(tile_parts(vload8(kcache, kbase + d0)), tile_parts(chunk_query8(y, R, qo, gr, G, kvh, T, HD, d0 + 8 * half)), s, backend)
    end
    return s
end

# One block's weights times values, for dimension tile `dt`: 4 slices of 16 keys, from a
# zero sum. `pw` holds the weights, key-major, 16 query rows per key.
@inline function chunk_values_tile(pw, vcache, kb, kmax, kvh, dt, r, half, ::Val{HD}, ::Val{NKV}, ::Val{NS}, backend) where {HD, NKV, NS}
    o = zero8()
    for ks in 0:3
        k0 = ks * 16 + 8 * half
        p = ntuple(k -> pw[(k0 + k - 1) * 16 + r + 1], Val(8))
        o = mma_parts_sum(tile_parts(values8(vcache, kb + k0, kmax, NS, NKV, kvh, HD, dt * 16 + r)), tile_parts(p), o, backend)
    end
    return o
end

# Workgroup (kvh + 1, g + 1): key/value head `kvh`, query rows `16g .+ (0:15)` (see
# `chunk_row`); token `t` is at position `p0 + t` and attends `first_position(p0 + t,
# window):(p0 + t)`, all in the caches. Keys go in blocks of `CHUNK_KEYS`, one 16-key tile per
# wavefront: scores into `sc`, masked, then an online softmax per query row (lanes 1:16) that
# rescales the running output by `exp(m_old - m_new)`; the wavefronts then split the head's
# dimension tiles for the weights times values.
# The running output tiles of a wavefront (dimension tiles `wave`, `wave + 4`, ...), rescaled
# by `a` and plus this block's weights times values.
@inline function chunk_output_update(o::NTuple{NO}, a, sc, vcache, kb, kmax, kvh, wave, r, half, ::Val{HD}, ::Val{NKV}, ::Val{NS}, backend) where {NO, HD, NKV, NS}
    return ntuple(Val(NO)) do j
        dt = wave + 4 * (j - 1)
        dt < HD ÷ 16 ? map((u, v) -> u * a + v, o[j], chunk_values_tile(sc, vcache, kb, kmax, kvh, dt, r, half, Val(HD), Val(NKV), Val(NS), backend)) : o[j]
    end
end

@kernel function chunk_attention_kernel!(
        out, y, R, qo, kcache, vcache, p0, window, ::Val{HD}, ::Val{NH}, ::Val{NKV}, ::Val{NS}, backend
    ) where {HD, NH, NKV, NS}
    li = @index(Local, Linear)
    gk, gq = @index(Group, NTuple)
    kvh = gk - 1
    G = NH ÷ NKV
    T = length(out) ÷ (NH * HD)
    NDT = HD ÷ 16
    NO = cld(NDT, 4)
    wave, lane = divrem(li - 1, 32)
    r = lane % 16
    half = lane ÷ 16
    sc = @localmem Float32 (CHUNK_KEYS * 16,)
    mza = @localmem Float32 (48,)
    row0 = (gq - 1) * 16
    t_lo = row0 ÷ G
    t_hi = min(T - 1, (row0 + 15) ÷ G)
    kmin = first_position(p0 + t_lo, window)
    kmax = p0 + t_hi
    # This lane's query row (column `r` of the score tiles) and the keys it may attend.
    tr, _ = chunk_row(row0 + r, G, kvh)
    plast = p0 + min(tr, T - 1)
    pfirst = first_position(plast, window)
    if li <= 16
        mza[li] = -Inf32
        mza[16 + li] = 0.0f0
    end
    o = ntuple(_ -> zero8(), Val(NO))
    kb = kmin
    while kb <= kmax
        k0 = kb + 16 * wave
        s = chunk_scores(y, R, qo, kcache, min(k0 + r, kmax), kvh, row0 + r, G, T, Val(HD), Val(NKV), Val(NS), half, backend)
        for k in 1:8
            kp = k0 + 8 * half + k - 1
            sc[(16 * wave + 8 * half + k - 1) * 16 + r + 1] = pfirst <= kp <= min(plast, kmax) ? s[k] : -Inf32
        end
        @synchronize
        if li <= 16
            m_old = mza[li]
            m = m_old
            for j in 0:(CHUNK_KEYS - 1)
                m = max(m, sc[j * 16 + li])
            end
            a = m == -Inf32 ? 1.0f0 : exp(m_old - m)
            z = 0.0f0
            for j in 0:(CHUNK_KEYS - 1)
                p = m == -Inf32 ? 0.0f0 : exp(sc[j * 16 + li] - m)
                sc[j * 16 + li] = p
                z += p
            end
            mza[li] = m
            mza[16 + li] = mza[16 + li] * a + z
            mza[32 + li] = a
        end
        @synchronize
        o = chunk_output_update(o, mza[32 + r + 1], sc, vcache, kb, kmax, kvh, wave, r, half, Val(HD), Val(NKV), Val(NS), backend)
        @synchronize
        kb += CHUNK_KEYS
    end
    if tr < T
        _, h = chunk_row(row0 + r, G, kvh)
        zi = 1.0f0 / mza[16 + r + 1]
        for j in 1:NO
            dt = wave + 4 * (j - 1)
            if dt < NDT
                for k in 1:8
                    out[tr * NH * HD + h * HD + dt * 16 + 8 * half + k] = o[j][k] * zi
                end
            end
        end
    end
end

"""
    chunk_attention!(out, y, R, qo, kcache, vcache, p0, hd, nh, nkv; window = 0) -> out

Attention for `T` consecutive positions `p0 .+ (0:T-1)` at once, `T = length(out) ÷ (hd *
nh)`: token `t`'s queries are `nh` heads of `hd` values after `y[t * R + qo]` (normalized,
rotated and scaled, as `attn_heads!` leaves them), and it attends `first_position(p0 + t,
window):(p0 + t)` in the caches (`hd × nkv × ns`, position `p` in slot `p % ns`), which
must already hold every one of those positions: a sliding ring of `ns` slots holds them for
`T <= ns - window + 1`. `out[t * hd * nh .+ (1:hd*nh)]` gets token `t`'s heads. Needs a
backend with `mma_tile` and 32-lane wavefronts, and `hd` a multiple of 16.
"""
function chunk_attention!(
        out::DenseVector{Float32}, y::DenseVector{Float32}, R::Integer, qo::Integer, kcache::DenseVector{<:AbstractFloat}, vcache::DenseVector{<:AbstractFloat},
        p0::Integer, hd::Integer, nh::Integer, nkv::Integer; window::Integer = 0,
    )
    T, rem = divrem(length(out), hd * nh)
    iszero(rem) || throw(DimensionMismatch(lazy"out has $(length(out)) values, not a whole number of tokens of hd * nh = $(hd * nh)"))
    length(y) >= (T - 1) * R + qo + hd * nh || throw(DimensionMismatch(lazy"y has $(length(y)) values, too few for $T tokens of R = $R"))
    iszero(hd % 16) || throw(ArgumentError(lazy"head size $hd is not a multiple of 16"))
    iszero(nh % nkv) || throw(ArgumentError(lazy"$nh query heads do not divide into $nkv key/value heads"))
    ns, crem = divrem(length(kcache), hd * nkv)
    length(vcache) == length(kcache) && ns > 0 && iszero(crem) || throw(DimensionMismatch(lazy"caches must be equal positive multiples of hd * nkv = $(hd * nkv)"))
    p0 >= 0 || throw(ArgumentError(lazy"p0 = $p0 is negative"))
    reach = iszero(window) ? p0 + T : min(p0 + T, window + T - 1)
    reach <= ns || throw(ArgumentError(lazy"a ring of $ns slots cannot hold the $reach positions $T tokens from $p0 attend (window $window)"))
    backend = get_backend(out)
    has_mma_tile(backend) && default_reduction_width(backend) == 32 ||
        throw(ArgumentError(lazy"chunk_attention! needs mma_tile and 32-lane wavefronts, which $backend does not provide"))
    iszero(T) && return out
    G = nh ÷ nkv
    chunk_attention_kernel!(backend, (128, 1))(
        out, y, Int(R), Int(qo), kcache, vcache, Int(p0), Int(window), Val(Int(hd)), Val(Int(nh)), Val(Int(nkv)), Val(ns), backend;
        ndrange = (128 * nkv, cld(T * G, 16)),
    )
    return out
end

# --- Recurrent mixers: causal convolution and the gated delta rule -------------------------

@inline sigmoid(x) = 1.0f0 / (1.0f0 + exp(-x))
@inline silu(x) = x * sigmoid(x)
@inline silu_glu(g, u) = silu(g) * u
# As ggml's softplus: log(1 + exp(x)), x itself above 20.
@inline softplus(x) = x > 20.0f0 ? x : log1p(exp(x))

# One thread per channel: its `KW - 1` previous inputs (oldest first), then the current.
@kernel function conv_step_kernel!(y, x, state, w, act, ::Val{C}, ::Val{KW}) where {C, KW}
    c = @index(Global, Linear)
    if c <= C
        acc = 0.0f0
        for j in 1:(KW - 1)
            acc = muladd(state[(j - 1) * C + c], w[(c - 1) * KW + j], acc)
        end
        xc = x[c]
        acc = muladd(xc, w[c * KW], acc)
        for j in 1:(KW - 2)
            state[(j - 1) * C + c] = state[j * C + c]
        end
        state[(KW - 2) * C + c] = xc
        y[c] = act(acc)
    end
end

"""
    conv_step!(y, x, state, w, kw, act) -> y

One position of a depthwise causal convolution of width `kw` over `C = length(x)` channels:
`y[c] = act(sum(w[c, j] * input[j] for j in 1:kw))`, the inputs being the `kw - 1`
previous ones in `state` (`(kw - 1) × C`, oldest first) and `x`; `state` then drops the
oldest and keeps `x`. `w` holds each channel's `kw` taps contiguously, oldest first.
"""
function conv_step!(y::DenseVector{Float32}, x::DenseVector{Float32}, state::DenseVector{Float32}, w::DenseVector{Float32}, kw::Integer, act)
    C = length(x)
    kw >= 2 || throw(ArgumentError(lazy"convolution width $kw must be at least 2"))
    length(y) == C && length(state) == (kw - 1) * C && length(w) == kw * C ||
        throw(DimensionMismatch(lazy"$C channels need y of $C, state of $((kw - 1) * C) and w of $(kw * C), got $(length(y)), $(length(state)), $(length(w))"))
    conv_step_kernel!(get_backend(x), 256)(y, x, state, w, act, Val(C), Val(Int(kw)); ndrange = C)
    return y
end

@kernel function l2norm_kernel!(y, x, eps, ::Val{N}, ::Val{WG}, ::Val{W}, backend) where {N, WG, W}
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    base = (gi - 1) * N
    acc = 0.0f0
    for i in li:WG:N
        acc = muladd(x[base + i], x[base + i], acc)
    end
    s = 1.0f0 / max(sqrt(group_sum!(buf, part, li, acc, Val(WG), Val(W), backend)), eps)
    for i in li:WG:N
        y[base + i] = x[base + i] * s
    end
end

"""
    l2norm!(y, x, eps, n) -> y

Each consecutive group of `n` values of `x` divided by `max(norm, eps)` (as ggml's
`l2_norm`). `y` may be `x`.
"""
function l2norm!(y::DenseVector{Float32}, x::DenseVector{Float32}, eps::Real, n::Integer)
    n > 0 && iszero(length(x) % n) || throw(ArgumentError(lazy"length(x) = $(length(x)) is not a multiple of n = $n"))
    length(y) == length(x) || throw(DimensionMismatch(lazy"y has $(length(y)) values, x $(length(x))"))
    backend = get_backend(x)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, 256)
    l2norm_kernel!(backend, wg)(y, x, Float32(eps), Val(Int(n)), Val(wg), Val(W), backend; ndrange = wg * (length(x) ÷ n))
    return y
end

# Workgroup: value head `h`, value columns `jb*JB .+ (1:JB)`; lane `(ic, jl)` takes column
# `jl` and the `R = DK ÷ IC` key rows of chunk `ic`, held in registers between the two
# passes, so the state is read once and written once. Adjacent lanes take adjacent columns
# (the state is key-major), so each row's loads are contiguous. The partial sums over the
# key rows meet in `red`. The head reads key head `h % NK`.
@inline load_rows(state, sb, i0, decay, ::Val{DV}, ::Val{R}) where {DV, R} = ntuple(r -> state[sb + (i0 + r - 1) * DV] * decay, Val(R))
@inline dot_rows(s::NTuple{R}, x, i0) where {R} = sum(ntuple(r -> s[r] * x[i0 + r], Val(R)))
@inline update_rows(s::NTuple{R}, kh, i0, d) where {R} = ntuple(r -> muladd(kh[i0 + r], d, s[r]), Val(R))
@inline store_rows!(state, sb, i0, s::NTuple{R}, ::Val{DV}) where {R, DV} = (ntuple(r -> (state[sb + (i0 + r - 1) * DV] = s[r]; nothing), Val(R)); nothing)

@kernel function delta_step_kernel!(
        o, state, q, k, v, alpha, beta, dt_bias, a, ::Val{NK}, ::Val{NV}, ::Val{DK}, ::Val{DV}, ::Val{JB}, ::Val{IC}
    ) where {NK, NV, DK, DV, JB, IC}
    li = @index(Local, Linear)
    g = @index(Group, Linear) - 1
    qh = @localmem Float32 (DK,)
    kh = @localmem Float32 (DK,)
    red = @localmem Float32 (JB * IC,)
    h, jb = divrem(g, DV ÷ JB)
    ic, jl = divrem(li - 1, JB)
    j = jb * JB + jl + 1
    kb = (h % NK) * DK
    for i in li:(JB * IC):DK
        qh[i] = q[kb + i]
        kh[i] = k[kb + i]
    end
    @synchronize
    decay = exp(softplus(alpha[h + 1] + dt_bias[h + 1]) * a[h + 1])
    b = sigmoid(beta[h + 1])
    R = DK ÷ IC
    i0 = ic * R
    sb = h * DK * DV + j
    s = load_rows(state, sb, i0, decay, Val(DV), Val(DK ÷ IC))
    red[li] = dot_rows(s, kh, i0)
    @synchronize
    sk = 0.0f0
    for c in 0:(IC - 1)
        sk += red[c * JB + jl + 1]
    end
    d = (v[h * DV + j] - sk) * b
    s2 = update_rows(s, kh, i0, d)
    store_rows!(state, sb, i0, s2, Val(DV))
    @synchronize
    red[li] = dot_rows(s2, qh, i0)
    @synchronize
    if iszero(ic)
        acc = 0.0f0
        for c in 0:(IC - 1)
            acc += red[c * JB + jl + 1]
        end
        o[h * DV + j] = acc / sqrt(Float32(DK))
    end
end

"""
    delta_step!(o, state, q, k, v, alpha, beta, dt_bias, a, nk, nv, dk, dv) -> o

One position of the gated delta rule, per value head `h` (`nv` of them, size `dv`; key
head `h % nk`, size `dk`): with decay `exp(softplus(alpha[h] + dt_bias[h]) * a[h])` and
`β = sigmoid(beta[h])`, the head's state `S` (`dk × dv`) becomes
`decay·S + k (β (v − (decay·S)ᵀ k))ᵀ` and the output is `Sᵀ q / sqrt(dk)`. `q` and `k`
are taken as given (normalized by the caller). `state` holds the heads one after another,
each key-major (`S[i, j]` at `(i - 1) * dv + j`).
"""
function delta_step!(
        o::DenseVector{Float32}, state::DenseVector{Float32}, q::DenseVector{Float32}, k::DenseVector{Float32}, v::DenseVector{Float32},
        alpha::DenseVector{Float32}, beta::DenseVector{Float32}, dt_bias::DenseVector{Float32}, a::DenseVector{Float32},
        nk::Integer, nv::Integer, dk::Integer, dv::Integer
    )
    iszero(nv % nk) || throw(ArgumentError(lazy"$nv value heads do not share $nk key heads evenly"))
    length(q) == length(k) == nk * dk || throw(DimensionMismatch(lazy"q and k need $nk × $dk values"))
    length(v) == length(o) == nv * dv || throw(DimensionMismatch(lazy"v and o need $nv × $dv values"))
    length(state) == nv * dk * dv || throw(DimensionMismatch(lazy"state needs $nv × $dk × $dv values, has $(length(state))"))
    length(alpha) == length(beta) == length(dt_bias) == length(a) == nv || throw(DimensionMismatch(lazy"alpha, beta, dt_bias and a need $nv values"))
    # 32 value columns by 8 key chunks per workgroup where the sizes allow.
    jb = gcd(dv, 32)
    ic = gcd(dk, 256 ÷ jb)
    backend = get_backend(o)
    delta_step_kernel!(backend, jb * ic)(
        o, state, q, k, v, alpha, beta, dt_bias, a, Val(Int(nk)), Val(Int(nv)), Val(Int(dk)), Val(Int(dv)), Val(jb), Val(ic);
        ndrange = jb * ic * nv * (dv ÷ jb)
    )
    return o
end
