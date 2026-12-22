# Element-wise and per-row operations of a transformer layer, as KernelAbstractions
# kernels. Shapes that fix a kernel's loop structure are type parameters (`Val`), so each
# model's sizes compile to their own kernel.

# --- Dequantizing whole rows (embedding lookup) ---------------------------------------

# The value of quant `q` of sub-group `(sc, mn)` in a block with super-scales `(d, dmin)`:
# the per-element form of `combine`/`accum` in `quant/generic.jl`, evaluated in the same
# order as ggml's `dequantize_row_*`.
@inline dequant_value(::AffineMin, d, dmin, sc, mn, q) = (d * sc) * Float32(q) - dmin * mn
@inline dequant_value(rule::FMARule, d, dmin, sc, mn, q) = (d * sc) * elem_value(rule, q)
@inline dequant_value(::ScaledOffset, d, o, sc, mn, q) = elem_value(ScaledOffset(), q, o) * (d * sc)

# Writes the values of chunk `j` of the block at `base` to `out[obase + 1 + ...]`: sub-group
# `s`'s values from `obase + s * sstride` on. The default `sstride` puts them at the
# positions `chunk_parts` reads activations from; `sstride = words_per_subgroup(fmt) *
# elems_per_word(fmt)` packs the chunk's values together.
@inline chunk_values!(fmt::AbstractQuantFormat, out, w, base, j, obase, sstride = subgroup_xstride(fmt)) =
    chunk_store!(fmt, out, chunk_load(fmt, w, base, j), obase, sstride)

# Everything `chunk_values!` reads from the weights for chunk `j` of the block at `base`: the
# super-scales, each sub-group's scale and minimum, and the quant words.
@inline chunk_load(fmt::AbstractQuantFormat, w, base, j) =
    (superscale(fmt, w, base), ntuple(i -> decode_sub(fmt, w, base, j, i - 1), Val(nsubgroups(fmt))), load_words(fmt, w, base, j))

# The values of a chunk loaded by `chunk_load`, written as `chunk_values!` writes them.
@inline function chunk_store!(fmt::AbstractQuantFormat, out, (dd, scmn, words), obase, sstride = subgroup_xstride(fmt))
    rule = value_rule(fmt)
    nsg = nsubgroups(fmt)
    nwp = words_per_subgroup(fmt)
    epw = elems_per_word(fmt)
    d, dmin = dd
    # Unrolled, so that the loaded words are indexed by constants and stay in registers: NVPTX leaves these loops
    # rolled and keeps the words in local memory.
    KernelAbstractions.Extras.@unroll for s in 0:(nsg - 1)
        sc, mn = scmn[s + 1]
        o = obase + s * sstride
        KernelAbstractions.Extras.@unroll for wi in 0:(nwp - 1)
            word = group_word(fmt, words, s, wi)
            KernelAbstractions.Extras.@unroll for b in 0:(epw - 1)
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
function dequant_rows!(fmt::AbstractQuantFormat, out::DenseVec{Float32}, w::DenseVec, rows::DenseVec{<:Integer}, K::Integer)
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
@kernel function rmsnorm_kernel!(y, x, weight, gate, gcols, act, eps, ::Val{N}, ::Val{WG}, ::Val{W}, backend) where {N, WG, W}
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
        y[base + i] = gated(scaled(x[base + i] * scale, weight, i), gate, act, gate_index(gcols, gi - 1, i, N))
    end
end

@inline scaled(v, ::Nothing, i) = v
@inline scaled(v, w, i) = v * w[i]
@inline gated(v, ::Nothing, act, i) = v
@inline gated(v, g, act, i) = v * act(g[i])
# Where group `g`'s value `i` of the gate is: right after the group's values, or with
# `(ld, off, G)`, in column `g ÷ G` of `ld` values, after `off` and `g % G` groups.
@inline gate_index(::Nothing, g, i, N) = g * N + i
@inline gate_index((ld, off, G), g, i, N) = (g ÷ G) * ld + off + (g % G) * N + i

"""
    NoNorm()

The weight of a sublayer's output norm meaning "no norm": the output is added to the
residual as it is (a pre-norm-only layer).
"""
struct NoNorm end
@inline scaled(v, ::NoNorm, i) = v

"""
    rmsnorm!(y, x, weight, eps, n; gate = nothing, act = identity, gate_cols = nothing) -> y

Root-mean-square normalization of each consecutive group of `n` values of `x` (a full
hidden vector, or one attention head): `y = x / sqrt(mean(x^2) + eps) .* weight`, or
without the weight when `isnothing(weight)`; with `gate`, also `.* act.(gate)`. `y` may be
`x`. With `gate_cols = (ld, off, G)`, the gate of the groups is not laid out like `x` but in
columns of `ld` values, `G` groups per column, the first after `off`.
"""
function rmsnorm!(y::DenseVec{Float32}, x::DenseVec{Float32}, weight, eps::Real, n::Integer; gate = nothing, act = identity, gate_cols = nothing)
    n > 0 && iszero(length(x) % n) || throw(ArgumentError(lazy"length(x) = $(length(x)) is not a multiple of n = $n"))
    length(y) == length(x) || throw(DimensionMismatch(lazy"y has $(length(y)) values, x $(length(x))"))
    isnothing(weight) || length(weight) == n || throw(DimensionMismatch(lazy"weight has $(length(weight)) values, n = $n"))
    ngroups = length(x) ÷ n
    if isnothing(gate_cols)
        isnothing(gate) || length(gate) == length(x) || throw(DimensionMismatch(lazy"gate has $(length(gate)) values, x $(length(x))"))
    else
        ld, off, G = gate_cols
        !isnothing(gate) && G > 0 && iszero(ngroups % G) && off + G * n <= ld && length(gate) >= (ngroups ÷ G - 1) * ld + off + G * n ||
            throw(DimensionMismatch(lazy"a gate in columns of $ld values from $off, $G groups of $n each, does not fit $ngroups groups and $(length(gate)) values"))
        gate_cols = (Int(ld), Int(off), Int(G))
    end
    backend = get_backend(x)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, 256)
    check_workgroup_memory("rmsnorm_kernel!", 4 * (wg + 32), backend)
    rmsnorm_kernel!(backend, wg)(y, x, weight, gate, gate_cols, act, Float32(eps), Val(Int(n)), Val(wg), Val(W), backend; ndrange = wg * (length(x) ÷ n))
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

# One lane's share of the sublayer output entering the residual step: `o`'s values, or with
# `o = (a, wa, b, wb, g)`, those of `rmsnorm(a) .* wa .* sigmoid(g[t + 1]) .+ rmsnorm(b) .* wb`
# for column `t`, formed as `norm_add_kernel!` forms them.
@inline sublayer_values(o, c, li, buf, part, N, eps, vwg, vn, vne, vw, backend) = lane_values(o, c, li, vwg, vn, vne)
@inline function sublayer_values((a, wa, b, wb, g)::Tuple, c, li, buf, part, N, eps, vwg, vn, ::Val{NE}, vw, backend) where {NE}
    av = lane_values(a, c, li, vwg, vn, Val(NE))
    bv = lane_values(b, c, li, vwg, vn, Val(NE))
    wav = lane_values(wa, li, vwg, vn, Val(NE))
    wbv = lane_values(wb, li, vwg, vn, Val(NE))
    sa = gate_factor(g, c ÷ N) * inv_rms(wa, buf, part, li, sumsq(av), N, eps, vwg, vw, backend)
    sb = inv_rms(wb, buf, part, li, sumsq(bv), N, eps, vwg, vw, backend)
    return ntuple(k -> scaled(av[k] * sa, wav, k) + scaled(bv[k] * sb, wbv, k), Val(NE))
end

# The first branch's factor in column `t`: `sigmoid` of its gate logit, or 1 without a gate.
@inline gate_factor(::Nothing, t) = 1.0f0
@inline gate_factor(g, t) = sigmoid(g[t + 1])

# Workgroup `t + 1` takes column `t` (values `t * N .+ (1:N)` of `x` and `o`) and normalizes it
# twice: the residual's input `o`, then the sum. Each lane loads its `NE` values of every
# input first, so the kernel waits on memory once. `w2s` is a tuple of weights: the `j`-th
# normalized copy of column `t` goes to `h[(j * T + t) * N .+ (1:N)]`, `T` columns in all.
@kernel function residual_norm_kernel!(x, h, o, w1, w2s, scale, post_eps, eps, ::Val{N}, ::Val{WG}, ::Val{W}, ::Val{NE}, backend) where {N, WG, W, NE}
    li = @index(Local, Linear)
    t = @index(Group, Linear) - 1
    T = length(x) ÷ N
    c = t * N
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    ov = sublayer_values(o, c, li, buf, part, N, eps, Val(WG), Val(N), Val(NE), Val(W), backend)
    xv = lane_values(x, c, li, Val(WG), Val(N), Val(NE))
    w1v = lane_values(w1, li, Val(WG), Val(N), Val(NE))
    w2vs = lane_values_each(w2s, li, Val(WG), Val(N), Val(NE))
    s1 = inv_rms(w1, buf, part, li, sumsq(ov), N, post_eps, Val(WG), Val(W), backend)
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
    residual_norm!(x, h, o, w1, w2, scale, eps; n = length(x), post_eps = eps) -> x

The residual step between two sublayers, in one launch: `x .= (x .+ rmsnorm(o) .* w1) .* scale`,
then `h .= rmsnorm(x) .* w2` (the next sublayer's input); the first norm adds `post_eps` to
the mean square, the second `eps`. Either weight may be `nothing`.
With a tuple of weights `w2`, `h` holds one normalized copy per weight, one after another.
With `n < length(x)`, `x` and `o` hold `T = length(x) ÷ n` columns of `n` values, each
normalized on its own, and `h` holds the copies one after another, each `T` columns long.
"""
function residual_norm!(x::DenseVec{Float32}, h::DenseVec{Float32}, o::DenseVec{Float32}, w1, w2, scale::Real, eps::Real; n::Integer = length(x), post_eps::Real = eps)
    w2s = w2 isa Tuple ? w2 : (w2,)
    T, rem = divrem(length(x), n)
    n > 0 && iszero(rem) || throw(ArgumentError(lazy"length(x) = $(length(x)) is not a multiple of n = $n"))
    length(o) == length(x) || throw(DimensionMismatch(lazy"x and o must have equal lengths, got $(length(x)) and $(length(o))"))
    return launch_residual_norm!(x, h, o, w1, w2s, scale, post_eps, eps, T, n)
end

# `residual_norm!(x, h, o, w1, w2, scale, eps; n, post_eps)` with `o` the sublayer output
# `norm_add!(o, a, wa, b, wb, eps; n, gate)` would write, formed within the same launch (`o`
# itself is not written).
function residual_norm_add!(x::DenseVec{Float32}, h::DenseVec{Float32}, a::DenseVec{Float32}, wa, b::DenseVec{Float32}, wb, w1, w2, scale::Real, eps::Real; n::Integer = length(x), gate = nothing, post_eps::Real = eps)
    w2s = w2 isa Tuple ? w2 : (w2,)
    T = check_branches(x, a, wa, b, wb, gate, n)
    return launch_residual_norm!(x, h, (a, wa, b, wb, gate), w1, w2s, scale, post_eps, eps, T, n)
end

# The number of columns of `n` values in `o`, after checking that two branches `a` and `b`
# with weights `wa` and `wb` and a gate of one logit per column fit it.
function check_branches(o, a, wa, b, wb, gate, n)
    T, rem = divrem(length(o), n)
    n > 0 && iszero(rem) || throw(ArgumentError(lazy"length(o) = $(length(o)) is not a multiple of n = $n"))
    length(a) == length(b) == length(o) || throw(DimensionMismatch(lazy"o, a and b must have equal lengths, got $(length(o)), $(length(a)), $(length(b))"))
    for w in (wa, wb)
        w isa NoNorm || isnothing(w) || length(w) == n || throw(DimensionMismatch(lazy"weight has $(length(w)) values, o $n"))
    end
    isnothing(gate) || length(gate) == T || throw(DimensionMismatch(lazy"gate has $(length(gate)) values for $T columns"))
    return T
end

function launch_residual_norm!(x, h, o, w1, w2s, scale, post_eps, eps, T, n)
    length(h) >= length(x) * length(w2s) || throw(DimensionMismatch(lazy"h has $(length(h)) values, $(length(w2s)) normalized copies of $(length(x)) need $(length(x) * length(w2s))"))
    for w in (w1, w2s...)
        w isa NoNorm && continue
        isnothing(w) || length(w) == n || throw(DimensionMismatch(lazy"weight has $(length(w)) values, x $n"))
    end
    backend = get_backend(x)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, RESIDUAL_NORM_WG)
    residual_norm_kernel!(backend, wg)(x, h, o, w1, w2s, Float32(scale), Float32(post_eps), Float32(eps), Val(Int(n)), Val(wg), Val(W), Val(cld(n, wg)), backend; ndrange = wg * T)
    return x
end

# Workgroup `t + 1` takes column `t`, values `t * N .+ (1:N)` of `o`, `a` and `b`.
@kernel function norm_add_kernel!(o, ab, eps, ::Val{N}, ::Val{WG}, ::Val{W}, ::Val{NE}, backend) where {N, WG, W, NE}
    li = @index(Local, Linear)
    c = (@index(Group, Linear) - 1) * N
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    ov = sublayer_values(ab, c, li, buf, part, N, eps, Val(WG), Val(N), Val(NE), Val(W), backend)
    for k in 1:NE
        i = li + (k - 1) * WG
        if i <= N
            o[c + i] = ov[k]
        end
    end
end

"""
    norm_add!(o, a, wa, b, wb, eps; n = length(o), gate = nothing) -> o

`o .= rmsnorm(a) .* wa .+ rmsnorm(b) .* wb`, in one launch: two branches of a sublayer,
each normalized, summed. Either weight may be `nothing`, or `NoNorm()` to leave its branch
unnormalized. With `n < length(o)`, the vectors hold columns of `n` values, each normalized
on its own. With `gate` (one logit per column), column `t`'s first term is also multiplied
by `sigmoid(gate[t + 1])`.
"""
function norm_add!(o::DenseVec{Float32}, a::DenseVec{Float32}, wa, b::DenseVec{Float32}, wb, eps::Real; n::Integer = length(o), gate = nothing)
    T = check_branches(o, a, wa, b, wb, gate, n)
    backend = get_backend(o)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, RESIDUAL_NORM_WG)
    norm_add_kernel!(backend, wg)(o, (a, wa, b, wb, gate), Float32(eps), Val(Int(n)), Val(wg), Val(W), Val(cld(n, wg)), backend; ndrange = wg * T)
    return o
end

# --- Expert routing -----------------------------------------------------------------------

# One workgroup per column `t` (logits `t * E .+ (1:E)`, selections `t * K .+ (1:K)`), one
# logit per lane. `K` rounds of a workgroup argmax (ties to the lower
# index), each removing its winner; then lane 1 turns the winners into weights.
@kernel function route_topk_kernel!(ids, rw, logits, escale, ::Val{E}, ::Val{K}, ::Val{WG}) where {E, K, WG}
    li = @index(Local, Linear)
    t = @index(Group, Linear) - 1
    vals = @localmem Float32 (WG,)
    idxs = @localmem Int32 (WG,)
    selv = @localmem Float32 (K,)
    seli = @localmem Int32 (K,)
    v = li <= E ? logits[t * E + li] : -Inf32
    for r in 1:K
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
            selv[r] = vals[1]
            seli[r] = win
        end
        @synchronize
        li == win && (v = -Inf32)
    end
    if li == 1
        m = selv[1]
        total = 0.0f0
        for j in 1:K
            total += exp(selv[j] - m)
        end
        for j in 1:K
            e = seli[j]
            ids[t * K + j] = e - one(Int32)
            rw[t * K + j] = exp(selv[j] - m) / total * expert_scale(escale, e)
        end
    end
end

@inline expert_scale(::Nothing, e) = 1.0f0
@inline expert_scale(s, e) = s[e]

"""
    route_topk!(ids, rw, logits, escale; n = length(logits)) -> ids

Expert routing on the device: the `k = length(ids)` largest of `logits` (0-based expert
ids into `ids`, largest first), and their softmax weights renormalized over those `k`
(`exp(lᵢ - max) / Σ exp(lⱼ - max)`), each times `escale[id + 1]` (unless `escale` is
`nothing`) into `rw`. At most 1024 experts. With `n < length(logits)`, `logits` holds
columns of `n` experts' logits, routed each on its own, and `ids` and `rw` hold `k` values
per column.
"""
function route_topk!(ids::DenseVec{Int32}, rw::DenseVec{Float32}, logits::DenseVec{Float32}, escale; n::Integer = length(logits))
    E = Int(n)
    T, rem = divrem(length(logits), E)
    E > 0 && iszero(rem) || throw(ArgumentError(lazy"length(logits) = $(length(logits)) is not a multiple of n = $E"))
    k = length(ids) ÷ T
    1 <= k <= E || throw(ArgumentError(lazy"cannot select $k of $E experts"))
    E <= 1024 || throw(ArgumentError(lazy"$E experts; route_topk! takes at most 1024"))
    length(ids) == k * T || throw(DimensionMismatch(lazy"ids has $(length(ids)) values for $T columns"))
    length(rw) == k * T || throw(DimensionMismatch(lazy"rw has $(length(rw)) values for $k experts of $T columns"))
    isnothing(escale) || length(escale) == E || throw(DimensionMismatch(lazy"escale has $(length(escale)) values for $E experts"))
    backend = get_backend(logits)
    wg = max(nextpow(2, E), default_reduction_width(backend))
    check_workgroup_memory("route_topk_kernel!", 4 * (2 * wg + 2 * k), backend)
    route_topk_kernel!(backend, wg)(ids, rw, logits, escale, Val(E), Val(k), Val(wg); ndrange = wg * T)
    return ids
end

"""
    ExpertSlots(to_device, E, k, chunk)

A chunk's expert assignments grouped by expert, for [`matmul_experts!`](@ref), with room
for `chunk` tokens routed to `k` of `E` experts each (or to fewer, of fewer).
[`expert_slots!`](@ref) fills it for `T` tokens: the `n = k * T` slots hold the assignments ordered by expert, then token
(assignment `a` is token `a ÷ k`'s `a % k`-th expert); `tok[s + 1]` is the token of slot
`s`, `slot[a + 1]` the slot of assignment `a`, and `tiles` lists runs of at most `tn`
slots of one expert as `[count; expert; first slot; last slot + 1; …]`. `counts` is the
grouping's scratch.
"""
struct ExpertSlots{I}
    tok::I
    slot::I
    tiles::I
    counts::I
    E::Int
    k::Int
    n::Int
    tn::Int
end

# Assignments per workgroup of the grouping's first and last kernels.
const SLOT_BATCH = 256

ExpertSlots(to_device, E::Integer, k::Integer, chunk::Integer) =
    ExpertSlots(map(n -> to_device(zeros(Int32, n)), expert_slots_lengths(E, k, chunk))..., Int(E), Int(k), 0, MM_TN_E)

# The `Int32` lengths of `tok`, `slot`, `tiles` and `counts`.
expert_slots_lengths(E, k, chunk) = (k * chunk, k * chunk, 1 + 3 * slot_tiles(E, k * chunk, MM_TN_E_NARROW), E * cld(k * chunk, SLOT_BATCH))

# The most tiles `n` slots over `E` experts can need, `tn` slots to a tile.
slot_tiles(E, n, tn) = min(E, n) + cld(n, tn)
max_tiles(s::ExpertSlots) = slot_tiles(s.E, s.n, s.tn)

free_arrays!(s::ExpertSlots) = (free_arrays!(s.tok); free_arrays!(s.slot); free_arrays!(s.tiles); free_arrays!(s.counts))

# Grouping the assignments by expert takes three kernels. Each workgroup takes a batch of
# `B` consecutive assignments: it counts the batch's assignments per expert into
# `counts[batch * E + expert + 1]` and writes each assignment's rank among its batch's
# assignments of the same expert into `slot`.
@kernel function expert_count_kernel!(slot, counts, ids, n, ::Val{E}, ::Val{B}) where {E, B}
    li = @index(Local, Linear)
    b = @index(Group, Linear)
    stage = @localmem Int32 (B,)
    hist = @localmem Int32 (E,)
    a = (b - 1) * B + li
    x = a <= n ? ids[a] : -one(Int32)
    x = 0 <= x < E ? x : -one(Int32)
    stage[li] = x
    for e in li:B:E
        hist[e] = 0
    end
    @synchronize
    if x >= 0
        r = Int32(0)
        for i in 1:(li - 1)
            r += stage[i] == x
        end
        slot[a] = r
        KernelAbstractions.@atomic hist[x + 1] += Int32(1)
    end
    @synchronize
    for e in li:B:E
        counts[(b - 1) * E + e] = hist[e]
    end
end

# One workgroup of `WG >= E` lanes; lane `e + 1` owns expert `e`: its counts become the first
# slot of each batch's run of its assignments (`counts`), and it lists its own tiles. The first
# slot and first tile of each expert are prefix sums over the lanes.
@kernel function expert_tiles_kernel!(tiles, counts, n, ::Val{E}, ::Val{TN}, ::Val{B}, ::Val{WG}) where {E, TN, B, WG}
    li = @index(Local, Linear)
    slots = @localmem Int32 (WG,)
    runs = @localmem Int32 (WG,)
    nb = cld(n, B)
    total = Int32(0)
    if li <= E
        for b in 0:(nb - 1)
            h = counts[b * E + li]
            counts[b * E + li] = total
            total += h
        end
    end
    nt = cld(total, Int32(TN))
    slots[li] = total
    runs[li] = nt
    @synchronize
    d = 1
    while d < WG
        a = li > d ? slots[li - d] : Int32(0)
        r = li > d ? runs[li - d] : Int32(0)
        @synchronize
        slots[li] += a
        runs[li] += r
        @synchronize
        d *= 2
    end
    first_slot = slots[li] - total
    first_tile = runs[li] - nt
    if li <= E
        for q in 0:(nt - 1)
            tiles[3 * (first_tile + q) + 2] = li - 1
            tiles[3 * (first_tile + q) + 3] = first_slot + q * TN
            tiles[3 * (first_tile + q) + 4] = min(first_slot + (q + 1) * TN, first_slot + total)
        end
        for b in 0:(nb - 1)
            counts[b * E + li] += first_slot
        end
    end
    li == WG && (tiles[1] = runs[WG])
end

# Each assignment's slot: its batch's first slot of its expert plus its rank in the batch.
@kernel function expert_place_kernel!(tok, slot, counts, ids, n, ::Val{E}, ::Val{K}, ::Val{B}) where {E, K, B}
    a = @index(Global, Linear)
    if a <= n
        x = ids[a]
        if 0 <= x < E
            pos = Int(counts[((a - 1) ÷ B) * E + x + 1]) + Int(slot[a])
            tok[pos + 1] = (a - 1) ÷ K
            slot[a] = pos
        end
    end
end

"""
    expert_slots!(s::ExpertSlots, ids, E, k, T) -> ExpertSlots

Groups the assignments of `T` tokens to `k` of `E` experts each, `ids[t * k + j + 1]` the
`j`-th expert (0-based) of token `t` (as `route_topk!` writes them), into the vectors of
`s`; returns them as the `ExpertSlots` of those `n = k * T` slots.
"""
function expert_slots!(s::ExpertSlots, ids::DenseVec{Int32}, E::Integer, k::Integer, T::Integer)
    n = k * T
    tn = expert_tn(E, n)
    n <= length(s.slot) && 1 + 3 * slot_tiles(E, n, tn) <= length(s.tiles) && E * cld(n, SLOT_BATCH) <= length(s.counts) ||
        throw(ArgumentError(lazy"$T tokens of $k of $E experts do not fit slots made for $(s.k) of $(s.E) experts and $(length(s.slot) ÷ s.k) tokens"))
    length(ids) >= n || throw(DimensionMismatch(lazy"ids has $(length(ids)) values, $T tokens need $n"))
    E <= 1024 || throw(ArgumentError(lazy"$E experts; expert_slots! takes at most 1024"))
    backend = get_backend(ids)
    nb = cld(n, SLOT_BATCH)
    check_workgroup_memory("expert_count_kernel!", 4 * (SLOT_BATCH + Int(E)), backend)
    expert_count_kernel!(backend, SLOT_BATCH)(s.slot, s.counts, ids, Int(n), Val(Int(E)), Val(SLOT_BATCH); ndrange = nb * SLOT_BATCH)
    wg = clamp(nextpow(2, E), 256, 1024)
    expert_tiles_kernel!(backend, wg)(s.tiles, s.counts, Int(n), Val(Int(E)), Val(tn), Val(SLOT_BATCH), Val(wg); ndrange = wg)
    expert_place_kernel!(backend, SLOT_BATCH)(s.tok, s.slot, s.counts, ids, Int(n), Val(Int(E)), Val(Int(k)), Val(SLOT_BATCH); ndrange = nb * SLOT_BATCH)
    return ExpertSlots(s.tok, s.slot, s.tiles, s.counts, Int(E), Int(k), Int(n), tn)
end

@kernel function remap_tiles_kernel!(tiles, e2s)
    i = @index(Global, Linear) - 1
    if i < tiles[1]
        tiles[3i + 2] = e2s[tiles[3i + 2] + 1]
    end
end

"""
    remap_tiles!(s::ExpertSlots, e2s) -> s

Renumbers the experts of `s`'s tiles: tile expert `e` becomes `e2s[e + 1]`, for weights that
hold the experts in another order (the slots of an expert cache).
"""
function remap_tiles!(s::ExpertSlots, e2s::DenseVec{Int32})
    length(e2s) >= s.E || throw(DimensionMismatch(lazy"e2s has $(length(e2s)) values for $(s.E) experts"))
    remap_tiles_kernel!(get_backend(s.tiles), 64)(s.tiles, e2s; ndrange = max_tiles(s))
    return s
end

@kernel function moe_combine_kernel!(out, ys, rw, slot, ::Val{N}, ::Val{K}) where {N, K}
    g = @index(Global, Linear) - 1
    if g < length(out)
        t, i = divrem(g, N)
        acc = 0.0f0
        for j in 1:K
            a = t * K + j
            acc += rw[a] * ys[Int(slot[a]) * N + i + 1]
        end
        out[g + 1] = acc
    end
end

"""
    moe_combine!(out, ys, rw, s::ExpertSlots, N) -> out

Each token's weighted sum of its experts' outputs: `out[t * N .+ (1:N)] = Σⱼ rw[a] .* ys[slot(a) * N .+ (1:N)]`
over the token's assignments `a = t * k + j` (`j = 1:k`), where `ys` holds one output of `N`
values per slot of `s`.
"""
function moe_combine!(out::DenseVec{Float32}, ys::DenseVec{Float32}, rw::DenseVec{Float32}, s::ExpertSlots, N::Integer)
    T = s.n ÷ s.k
    length(out) == N * T || throw(DimensionMismatch(lazy"out has $(length(out)) values, $T tokens of $N need $(N * T)"))
    length(ys) >= N * s.n && length(rw) >= s.n || throw(DimensionMismatch(lazy"ys and rw are too short for $(s.n) slots"))
    moe_combine_kernel!(get_backend(out), 256)(out, ys, rw, s.slot, Val(Int(N)), Val(s.k); ndrange = length(out))
    return out
end

# --- Rotary position embedding (NEOX layout) -------------------------------------------

@kernel function rope_neox_kernel!(x, positions, base, mscale, factors, ::Val{HD}, ::Val{NH}) where {HD, NH}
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
        x[o + i + 1] = (a * c - b * s) * mscale
        x[o + i + half + 1] = (a * s + b * c) * mscale
    end
end

@inline factor(::Nothing, i) = 1.0f0
@inline factor(f, i) = f[i + 1]

"""
    rope_neox!(x, positions, base, factors, hd, nh; mscale = 1) -> x

Rotates, in place, each `hd`-value head of `x` (`nh` heads per position, positions in
`positions`, 0-based) by NEOX rotary embedding: value `i` pairs with `i + hd/2`, at angle
`position * base^(-2i/hd) / factors[i + 1]`, or with no factor when `isnothing(factors)`; the rotated
values are multiplied by `mscale` (ggml's attention factor). [`rope_layer`](@ref) gives the `factors` and
`mscale` of linear and YaRN scaling.
"""
function rope_neox!(x::DenseVec{Float32}, positions::DenseVec{<:Integer}, base::Real, factors, hd::Integer, nh::Integer; mscale::Real = 1)
    iseven(hd) || throw(ArgumentError(lazy"head size $hd is odd"))
    length(x) == hd * nh * length(positions) ||
        throw(DimensionMismatch(lazy"x has $(length(x)) values, not hd * nh * positions = $(hd * nh * length(positions))"))
    isnothing(factors) || length(factors) == hd ÷ 2 || throw(DimensionMismatch(lazy"factors has $(length(factors)) values, not hd/2 = $(hd ÷ 2)"))
    backend = get_backend(x)
    rope_neox_kernel!(backend, 256)(x, positions, Float32(base), Float32(mscale), factors, Val(Int(hd)), Val(Int(nh)); ndrange = length(positions) * nh * (hd ÷ 2))
    return x
end

# --- Attention heads of one position: norm, rotation, cache write ------------------------

# The head `src[soff .+ (1:HD)]`, RMS-normalized (times `w`) when `normalize`, its first
# `ROT` values rotated when `rotate` (NEOX pairs `i`, `i + ROT/2`, angle
# `pos * base^(-2i/ROT) / factors[i]`; the rest pass through), times `scale`, written to
# `dst[doff .+ (1:HD)]`; `dst` may be `src`. The rotated values are also multiplied by `mscale`
# (ggml's attention factor: it scales the cosines and sines). `hv` holds the head meanwhile.
@inline function norm_rope_head!(
        dst, doff, src, soff, w, normalize, rotate, scale, mscale, factors, pos, base, eps, hv, buf, part, li, ::Val{HD}, ::Val{ROT}, ::Val{WG}, ::Val{W}, backend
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
        rscale = scale * mscale
        for i in (li - 1):WG:(half - 1)
            θ = Float32(pos) * base^(-2.0f0 * i / ROT) / factor(factors, i)
            sn, c = sincos(θ)
            a = scaled(hv[i + 1] * s, w, i + 1)
            b = scaled(hv[i + half + 1] * s, w, i + half + 1)
            dst[doff + i + 1] = (a * c - b * sn) * rscale
            dst[doff + i + half + 1] = (a * sn + b * c) * rscale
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

# `norm_rope_head!` (scale 1) to row `row` of a cache: straight into a cache of plain values
# (`fmt` nothing), or into `hv` and from there, one block per thread, into a cache of `fmt`
# blocks.
@inline function cache_head!(
        cache, ::Nothing, row, src, soff, w, normalize, rotate, mscale, factors, pos, base, eps, hv, buf, part, li, vhd::Val{HD}, vrot, vwg, vw, backend
    ) where {HD}
    norm_rope_head!(cache, row * HD, src, soff, w, normalize, rotate, 1.0f0, mscale, factors, pos, base, eps, hv, buf, part, li, vhd, vrot, vwg, vw, backend)
    return nothing
end

@inline function cache_head!(
        cache, fmt::KVBlockFormat, row, src, soff, w, normalize, rotate, mscale, factors, pos, base, eps, hv, buf, part, li, vhd::Val{HD}, vrot, vwg::Val{WG}, vw, backend
    ) where {HD, WG}
    norm_rope_head!(hv, 0, src, soff, w, normalize, rotate, 1.0f0, mscale, factors, pos, base, eps, hv, buf, part, li, vhd, vrot, vwg, vw, backend)
    @synchronize
    nb = HD ÷ block_elems(fmt)
    for b in (li - 1):WG:(nb - 1)
        quantize_cache_block!(cache, (row * nb + b) * block_bytes(fmt), fmt, hv, b * block_elems(fmt))
    end
    return nothing
end

# FP8 values need no scale, so the threads quantize 4 values each, as the hardware encodes them.
@inline function cache_head!(
        cache, fmt::F8E4M3Format, row, src, soff, w, normalize, rotate, mscale, factors, pos, base, eps, hv, buf, part, li, vhd::Val{HD}, vrot, vwg::Val{WG}, vw, backend
    ) where {HD, WG}
    norm_rope_head!(hv, 0, src, soff, w, normalize, rotate, 1.0f0, mscale, factors, pos, base, eps, hv, buf, part, li, vhd, vrot, vwg, vw, backend)
    @synchronize
    for i in (li - 1):WG:(HD ÷ 4 - 1)
        put_bytes!(cache, row * HD + 4i, f8_e4m3_encode4(cache, hv[4i + 1], hv[4i + 2], hv[4i + 3], hv[4i + 4]))
    end
    return nothing
end

# Workgroup `t * (NH + 2NKV) + g + 1` takes token `t` (position `positions[t + 1]`, its q, k
# and v from `qo`, `ko`, `vo` plus `t * S` in `q`, `k`, `v`) and its query head g (in place),
# key head g - NH (to `kcache`) or value head g - NH - NKV (to `vcache`), at the position's
# slot of the `NS`-slot caches, whose block formats are `kfmt` and `vfmt` (`nothing` for
# plain values). Only the last `NS` positions are written, so that no two of them share a
# slot.
@kernel function attn_heads_kernel!(
        q, k, v, kcache, vcache, kfmt, vfmt, qw, kw, factors, positions, base, mscale, eps, qscale, qo, ko, vo, S, ::Val{VNORM},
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
        norm_rope_head!(q, qo + t * S + g * HD, q, qo + t * S + g * HD, qw, !(qw isa Nothing), true, qscale, mscale, factors, pos, base, eps, hv, buf, part, li, Val(HD), Val(ROT), Val(WG), Val(W), backend)
    elseif g < NH + NKV
        kh = g - NH
        cached && cache_head!(kcache, kfmt, (pos % NS) * NKV + kh, k, ko + t * S + kh * HD, kw, !(kw isa Nothing), true, mscale, factors, pos, base, eps, hv, buf, part, li, Val(HD), Val(ROT), Val(WG), Val(W), backend)
    else
        vh = g - NH - NKV
        cached && cache_head!(vcache, vfmt, (pos % NS) * NKV + vh, v, vo + t * S + vh * HD, nothing, VNORM, false, mscale, factors, pos, base, eps, hv, buf, part, li, Val(HD), Val(ROT), Val(WG), Val(W), backend)
    end
end

# The norm weights of q and k heads: `hd` values each, or `nothing` for no norm.
check_head_norms(qw, kw, hd) =
    all(w -> isnothing(w) || length(w) == hd, (qw, kw)) || throw(DimensionMismatch(lazy"q and k norm weights need hd = $hd values or nothing"))

"""
    attn_heads!(q, k, v, kcache, vcache, qw, kw, factors, positions, base, eps, hd, nh, nkv;
                rot = hd, vnorm = true, qscale = 1, mscale = 1) -> q

Prepares one position's attention inputs in one launch. Each head of `q` (`nh` of `hd`) is
RMS-normalized times `qw` (not normalized when `qw` is `nothing`, likewise `kw` for k), its first `rot` values rotated (NEOX pairs `i`, `i + rot/2`,
angle `pos * base^(-2i/rot) / factors[i+1]`; the rest pass through, all of them for
`rot = 0`), and multiplied by `qscale`, in place. The rotated values of q and k are also multiplied by `mscale`
(ggml's attention factor, which scales the cosines and sines).
 Each head of `k` (`nkv`) is normalized times `kw`, rotated, and
written to `kcache` at position `positions[1]`'s slot. Each head of `v` is normalized
without a weight (unless `vnorm` is false) and written to `vcache`. `v` may be `k`: it is
read unnormalized. The caches are `hd × nkv × ns`, slot slowest, of any float type (values
are rounded to it) or [`BlockRows`](@ref) (each row quantized as `quantize_kv_row!` does;
a block holding a non-finite value reads back as NaN); position `p` is in slot `p % ns`.
"""
function attn_heads!(
        q::DenseVec{Float32}, k::DenseVec{Float32}, v::DenseVec{Float32}, kcache::KVRows, vcache::KVRows,
        qw, kw, factors, positions::DenseVec{<:Integer}, base::Real, eps::Real, hd::Integer, nh::Integer, nkv::Integer;
        rot::Integer = hd, vnorm::Bool = true, qscale::Real = 1, mscale::Real = 1
    )
    iseven(hd) || throw(ArgumentError(lazy"head size $hd is odd"))
    iseven(rot) && 0 <= rot <= hd || throw(ArgumentError(lazy"rotated size $rot must be even and in 0:$hd"))
    length(q) == hd * nh || throw(DimensionMismatch(lazy"q has $(length(q)) values, not hd * nh = $(hd * nh)"))
    length(k) == length(v) == hd * nkv || throw(DimensionMismatch(lazy"k and v need hd * nkv = $(hd * nkv) values"))
    check_cache_rows(kcache, hd)
    check_cache_rows(vcache, hd)
    nc = cache_length(kcache)
    nc == cache_length(vcache) && nc >= hd * nkv && iszero(nc % (hd * nkv)) ||
        throw(DimensionMismatch(lazy"caches must be equal positive multiples of hd * nkv = $(hd * nkv)"))
    check_head_norms(qw, kw, hd)
    isnothing(factors) || length(factors) == rot ÷ 2 || throw(DimensionMismatch(lazy"factors has $(length(factors)) values, not rot/2 = $(rot ÷ 2)"))
    length(positions) == 1 || throw(DimensionMismatch(lazy"positions must hold one position, got $(length(positions))"))
    launch_attn_heads!(q, k, v, 0, 0, 0, 0, kcache, vcache, qw, kw, factors, positions, base, mscale, eps, hd, nh, nkv, rot, vnorm, qscale)
    return q
end

"""
    attn_heads!(y, R, qo, ko, vo, kcache, vcache, qw, kw, factors, positions, base, eps, hd, nh, nkv;
                rot = hd, vnorm = true, qscale = 1, mscale = 1) -> y

The same for `T = length(positions)` tokens at once: `y` holds `T` columns of `R` values,
token `t`'s queries, keys and values starting after `y[t * R + qo]`, `y[t * R + ko]` and
`y[t * R + vo]` (`vo == ko` when the values are the keys). Every token's keys and values go
to the caches, except where a later token of the chunk takes the same slot.
"""
function attn_heads!(
        y::DenseVec{Float32}, R::Integer, qo::Integer, ko::Integer, vo::Integer, kcache::KVRows, vcache::KVRows,
        qw, kw, factors, positions::DenseVec{<:Integer}, base::Real, eps::Real, hd::Integer, nh::Integer, nkv::Integer;
        rot::Integer = hd, vnorm::Bool = true, qscale::Real = 1, mscale::Real = 1
    )
    T = length(positions)
    iseven(hd) || throw(ArgumentError(lazy"head size $hd is odd"))
    iseven(rot) && 0 <= rot <= hd || throw(ArgumentError(lazy"rotated size $rot must be even and in 0:$hd"))
    length(y) == T * R || throw(DimensionMismatch(lazy"y has $(length(y)) values, not $T columns of R = $R"))
    max(qo + hd * nh, ko + hd * nkv, vo + hd * nkv) <= R || throw(DimensionMismatch(lazy"the heads do not fit in a column of R = $R values"))
    check_cache_rows(kcache, hd)
    check_cache_rows(vcache, hd)
    nc = cache_length(kcache)
    nc == cache_length(vcache) && nc >= hd * nkv && iszero(nc % (hd * nkv)) ||
        throw(DimensionMismatch(lazy"caches must be equal positive multiples of hd * nkv = $(hd * nkv)"))
    check_head_norms(qw, kw, hd)
    isnothing(factors) || length(factors) == rot ÷ 2 || throw(DimensionMismatch(lazy"factors has $(length(factors)) values, not rot/2 = $(rot ÷ 2)"))
    iszero(T) && return y
    launch_attn_heads!(y, y, y, qo, ko, vo, R, kcache, vcache, qw, kw, factors, positions, base, mscale, eps, hd, nh, nkv, rot, vnorm, qscale)
    return y
end

function launch_attn_heads!(q, k, v, qo, ko, vo, S, kcache, vcache, qw, kw, factors, positions, base, mscale, eps, hd, nh, nkv, rot, vnorm, qscale)
    backend = get_backend(q)
    W = default_reduction_width(backend)
    wg = 256
    check_workgroup_memory("attn_heads_kernel!", 4 * (Int(hd) + wg + 32), backend)
    attn_heads_kernel!(backend, wg)(
        q, k, v, cache_data(kcache), cache_data(vcache), cache_block_format(kcache), cache_block_format(vcache), qw, kw, factors, positions,
        Float32(base), Float32(mscale), Float32(eps), Float32(qscale), Int(qo), Int(ko), Int(vo), Int(S), Val(vnorm),
        Val(Int(hd)), Val(Int(rot)), Val(Int(nh)), Val(Int(nkv)), Val(cache_length(kcache) ÷ (Int(hd) * Int(nkv))), Val(wg), Val(W), backend; ndrange = wg * (nh + 2nkv) * length(positions)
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
function greedy!(out::DenseVec{<:Integer}, logits::DenseVec{Float32}, bestv::DenseVec{Float32}, besti::DenseVec{Int32})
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

# The bytes of `@localmem` one workgroup of `backend` can hold. A backend with a smaller limit
# defines its own; a kernel whose allocations depend on its arguments checks them against it
# before it launches.
workgroup_memory_bytes(::KernelAbstractions.Backend) = 65536

# Throws unless `bytes` of workgroup memory fit a workgroup of `backend`, naming `kernel`.
function check_workgroup_memory(kernel, bytes, backend)
    limit = workgroup_memory_bytes(backend)
    bytes <= limit || throw(ArgumentError(lazy"$kernel needs $bytes bytes of workgroup memory, over the $limit bytes a workgroup of $(typeof(backend)) holds"))
    return nothing
end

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
# stride's `acc .+ p .* a[...]`. With `fmt`, `a` is a cache argument read by `cache_value`.
@inline strided_load(a, i0, stride, n::Val) = strided_load(a, nothing, i0, stride, n)
@inline strided_load(a, fmt, i0, stride, ::Val{N}) where {N} = ntuple(i -> cache_value(a, fmt, i0 + (i - 1) * stride), Val(N))
@inline strided_load(::Nothing, i0, stride, ::Val{N}) where {N} = ntuple(_ -> 0.0f0, Val(N))
@inline strided_muladd(p, a, fmt, i0, stride, acc::NTuple{N}) where {N} = ntuple(i -> muladd(p, cache_value(a, fmt, i0 + (i - 1) * stride), acc[i]), Val(N))

# Attention over at most `C` positions: one workgroup per query head; each wavefront (`W`
# lanes) takes every `WG ÷ W`-th position. For a score, lane `l` multiplies values
# `l, l + W, ...` of the query (held in registers) and the cached key, and the wavefront sums
# them. Scores go to `scores[h * C .+ (1:C)]` and become softmax weights there. For the output, each wavefront sums
# its positions' weighted values, and `vsum` (`WG ÷ W` rows of `HD`) adds the wavefronts.
# Every lane runs the same number of score iterations (a position past `last` is computed
# from position `last` and discarded), because `tree_reduce!` may synchronize the group.
@kernel function attention_head_kernel!(out, q, kcache, vcache, kfmt, vfmt, scores, lastp, window, ::Val{HD}, ::Val{NH}, ::Val{NKV}, ::Val{NS}, ::Val{C}, ::Val{WG}, ::Val{W}, ::Val{NV}, ::Val{VS}, backend) where {HD, NH, NKV, NS, C, WG, W, NV, VS}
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
            s = muladd(qv[i], cache_value(kcache, kfmt, kb + lane + (i - 1) * W + 1), s)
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
        acc = strided_muladd(p, vcache, vfmt, vb, W, acc)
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
        part, q, kcache, vcache, kfmt, vfmt, lastp, window, nchunks,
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
            kv = strided_load(kcache, kfmt, ((min(u, c1) % NS) * NKV + kvh) * HD + lane + 1, W, Val(NV))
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
            acc = value_sums(sc, vcache, vfmt, c0, c1, NKV, NS, kvh, HD, d, C, Val(G))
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
@inline function value_sums(sc, vcache, vfmt, c0, c1, NKV, NS, kvh, HD, d, C, ::Val{G}) where {G}
    acc = ntuple(_ -> 0.0f0, Val(G))
    n = c1 - c0 + 1
    for u0 in 0:VSTEP:(n - 1)
        vs = ntuple(k -> cache_value(vcache, vfmt, (((c0 + min(u0 + k - 1, n - 1)) % NS) * NKV + kvh) * HD + d), Val(VSTEP))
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

# Attention of `ntok` consecutive tokens, in chunks of `C` positions, `TQ` tokens per
# workgroup: workgroup (kvh, c, b) takes the `G` query heads of key/value head `kvh` for
# tokens `b * TQ .+ (0:TQ-1)` (`TQ * G` query rows, in `qs`) over positions `c0 = base + c * C`
# to `c1` (`base` the first position the block's first token attends, `c1` at most the last
# its last token attends), so each cached key and value is read once for all of them, as in
# `attention_chunk_kernel!`. Positions a row's token does not attend get weight zero; each
# row's `(acc, m, z)` go to its token's partials in `part` for `attention_combine_kernel!`
# (`m = -Inf`, `z = 0` for a chunk the token does not reach). Every lane runs the same score
# iterations, because `tree_reduce!` may synchronize the group.
@kernel function attention_tokens_kernel!(
        part, q, kcache, vcache, kfmt, vfmt, lastp, window, nchunks, ntok, qstride,
        ::Val{HD}, ::Val{NH}, ::Val{NKV}, ::Val{NS}, ::Val{C}, ::Val{WG}, ::Val{W}, ::Val{NV}, ::Val{TQ}, backend
    ) where {HD, NH, NKV, NS, C, WG, W, NV, TQ}
    li = @index(Local, Linear)
    gk, gc, gb = @index(Group, NTuple)
    kvh = gk - 1
    c = gc - 1
    G = NH ÷ NKV
    R = TQ * G
    NW = WG ÷ W
    wave, lane = divrem(li - 1, W)
    # `@localmem` sizes from the type parameters alone: KernelAbstractions places the
    # allocations before the kernel body.
    qs = @localmem Float32 (TQ * (NH ÷ NKV) * HD,)
    sc = @localmem Float32 (TQ * (NH ÷ NKV) * C,)
    mz = @localmem Float32 (2 * TQ * (NH ÷ NKV),)
    red = @localmem Float32 (WG,)
    t0 = (gb - 1) * TQ
    c0 = first_position(last_position(lastp, t0), window) + c * C
    c1 = min(c0 + C - 1, last_position(lastp, min(t0 + TQ, ntok) - 1))
    for i in li:WG:(R * HD)
        tq, gd = divrem(i - 1, G * HD)
        qs[i] = q[min(t0 + tq, ntok - 1) * qstride + kvh * G * HD + gd + 1]
    end
    @synchronize
    for ub in 0:NW:(c1 - c0)
        u = c0 + ub + wave
        kv = strided_load(kcache, kfmt, ((min(u, c1) % NS) * NKV + kvh) * HD + lane + 1, W, Val(NV))
        for r in 0:(R - 1)
            s = 0.0f0
            for i in 1:NV
                s = muladd(qs[r * HD + lane + (i - 1) * W + 1], kv[i], s)
            end
            s = tree_reduce!(red, li, lane, W, s, backend)
            if iszero(lane) && u <= c1
                last = last_position(lastp, min(t0 + r ÷ G, ntok - 1))
                sc[r * C + ub + wave + 1] = first_position(last, window) <= u <= last ? s : -Inf32
            end
        end
    end
    @synchronize
    r = li - 1
    while r < R
        m = -Inf32
        for u in 0:(c1 - c0)
            m = max(m, sc[r * C + u + 1])
        end
        z = 0.0f0
        for u in 0:(c1 - c0)
            p = m == -Inf32 ? 0.0f0 : exp(sc[r * C + u + 1] - m)
            sc[r * C + u + 1] = p
            z += p
        end
        mz[2r + 1] = m
        mz[2r + 2] = z
        r += WG
    end
    @synchronize
    for d in li:WG:HD
        acc = value_sums(sc, vcache, vfmt, c0, c1, NKV, NS, kvh, HD, d, C, Val(R))
        for r in 0:(R - 1)
            t = t0 + r ÷ G
            if t < ntok
                part[t * nchunks * NH * (HD + 2) + (c * NH + kvh * G + r % G) * HD + d] = acc[r + 1]
            end
        end
    end
    r = li - 1
    while r < R
        t = t0 + r ÷ G
        if t < ntok
            moff = t * nchunks * NH * (HD + 2) + nchunks * NH * HD
            part[moff + 2 * (c * NH + kvh * G + r % G) + 1] = mz[2r + 1]
            part[moff + 2 * (c * NH + kvh * G + r % G) + 2] = mz[2r + 2]
        end
        r += WG
    end
end

# Whether `attention!` attends several tokens with `attention_tokens_kernel!` where it has no
# mma path, rather than one token per launch.
batched_attention(::KernelAbstractions.Backend) = false
# The most tokens a workgroup of `attention_tokens_kernel!` takes on `backend`: fewer give
# more workgroups for the same launch.
attention_tokens_cap(::KernelAbstractions.Backend) = typemax(Int)

# attention_partials!(part, q, kcache, vcache, last_from, window, nchunks, tokens, qstride,
# hd, nh, nkv, ns, backend) -> Bool: a backend's own kernel for `attention_tokens_kernel!`'s
# partial sums (the same chunks of `ATTN_CHUNK` positions from the first position the first
# token attends, the same layout of `part`), or `false` where it has none for these
# arguments.
attention_partials!(part, q, kcache, vcache, last_from, window, nchunks, tokens, qstride, hd, nh, nkv, ns, backend) = false

# direct_attention(backend, kcache, window, hd, nh, nkv) -> Bool: whether `backend`
# attends more than `COLS_MAX` consecutive tokens at once with `attention_direct!`, which
# writes `out` without scratch or partial sums; `attention!` then takes any number of them,
# and `prefill!` gives it a whole chunk.
direct_attention(backend, kcache, window, hd, nh, nkv) = false
# attention_direct!(out, q, kcache, vcache, last_from, hd, nh, nkv, ns, tokens, qstride, backend) -> out:
# `attention!` of `tokens` consecutive tokens on a backend with `direct_attention`.
function attention_direct! end

# tensor_chunk_attention(backend, kcache, vcache, window, hd, nh, nkv, parts) -> Bool: whether `backend` attends a
# prompt chunk of more than `SHORT_MAX` positions with `tensor_chunk_attention!`.
tensor_chunk_attention(backend, kcache, vcache, window, hd, nh, nkv, parts) = false
# tensor_chunk_attention!(out, y, R, qo, kcache, vcache, p0, hd, nh, nkv, parts, backend; overflow) -> out:
# `chunk_attention!`'s contract with window 0, on a backend with `tensor_chunk_attention`. `overflow` (a device vector
# of one `UInt32`) is set to nonzero when the chunk meets a query, key or value it cannot attend in Float16.
function tensor_chunk_attention! end
# tensor_chunk_overflow(backend) -> Bool: whether `tensor_chunk_attention!` on `backend` takes `overflow`.
tensor_chunk_overflow(backend) = false

# `attention!` of `tokens` consecutive tokens, the last at position `last`, with
# `attention_tokens_kernel!` and `attention_combine_kernel!`: as many tokens per workgroup as
# keep its queries within 4096 values, and within 16 query rows for a `BlockRows` cache
# (Metal's compiler does not finish the kernel for a Q5_1 cache at 32 rows of 128), and no
# more than `attention_tokens_cap(backend)`. The grid has `attention_chunks(last, window)`
# chunks, as `attention!` promises recorded launches and its scratch: with a window, a
# workgroup of `TQ` tokens spans up to `window + TQ - 1` positions, so `TQ` stays within what
# that many chunks hold.
function attention_tokens!(out, q, kcache, vcache, scratch, last_from, last, hd, nh, nkv, ns, window, tokens, qstride, backend)
    W = default_reduction_width(backend)
    wg = 256
    rows = kcache isa BlockRows || vcache isa BlockRows ? min(16, 4096 ÷ hd) : 4096 ÷ hd
    TQ = min(attention_tokens_cap(backend), max(1, rows ÷ (nh ÷ nkv)))
    iszero(window) || (TQ = min(TQ, ATTN_CHUNK - (window - 1) % ATTN_CHUNK))
    nchunks = attention_chunks(last, window)
    G = nh ÷ nkv
    if !attention_partials!(scratch, q, kcache, vcache, last_from, Int(window), nchunks, Int(tokens), Int(qstride), Int(hd), Int(nh), Int(nkv), Int(ns), backend)
        check_workgroup_memory("attention_tokens_kernel!", 4 * (TQ * G * (Int(hd) + ATTN_CHUNK + 2) + wg), backend)
        attention_tokens_kernel!(backend, (wg, 1, 1))(
            scratch, q, cache_data(kcache), cache_data(vcache), cache_block_format(kcache), cache_block_format(vcache),
            last_from, Int(window), nchunks, Int(tokens), Int(qstride),
            Val(Int(hd)), Val(Int(nh)), Val(Int(nkv)), Val(Int(ns)), Val(ATTN_CHUNK), Val(wg), Val(W), Val(Int(hd) ÷ W), Val(TQ), backend;
            ndrange = (wg * nkv, nchunks, cld(tokens, TQ)),
        )
    end
    combine_attention!(out, scratch, nchunks, hd, nh, tokens, wg, W, backend)
    return out
end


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
# The same with at most `P` parts: one part is each value rounded to `Float16`.
@inline tile_parts(x::NTuple{8}, ::Val{2}) = tile_parts(x)
@inline tile_parts(x::NTuple{8}, ::Val{1}) = (map(Float16, x),)
# The parts of 8 values `attention_mma_kernel!` read from a cache: two for a cache of floats, one
# for a `BlockRows` cache, whose values are rounded to `Float16` (far below their
# quantization error).
@inline cache_parts(x::NTuple{8}, ::Nothing) = tile_parts(x)
@inline cache_parts(x::NTuple{8}, fmt) = tile_parts(x, Val(1))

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
# `vload8` of a kernel's cache argument; for a block format, 8 values of one block (`i0` a
# multiple of 8, as for `vload8`, so they do not leave the block whose bytes are checked).
@inline cache_load8(c, ::Nothing, i0) = vload8(c, i0)
@inline function cache_load8(c, fmt, i0)
    b, j0 = divrem(i0, block_elems(fmt))
    yo = check_block(c, fmt, b)
    return @inbounds block_values8(fmt, c, yo, j0)
end
@inline keep8(x, keep) = map(v -> ifelse(keep, v, zero(v)), x)
@inline zero8() = ntuple(_ -> 0.0f0, Val(8))
# `a[i0 + k]` for `k <= n` when `keep`, otherwise zero.
@inline masked8(a, i0, keep, n) = ntuple(k -> ifelse(keep & (k <= n), a[i0 + k], 0.0f0), Val(8))
# Value `d` (0-based) of key/value head `kvh` at positions `p0 .+ (0:7)`, clamped to `p1`.
@inline values8(v, p0, p1, NS, NKV, kvh, HD, d) = ntuple(k -> v[((min(p0 + k - 1, p1) % NS) * NKV + kvh) * HD + d + 1], Val(8))

@inline zeros8(::Val{N}) where {N} = ntuple(_ -> zero8(), Val(N))
# `o[k]` (query row `8 * half + k - 1` of the lane) scaled by that row's entry of `al`.
@inline rescale8(o::NTuple{8}, al, half, off = 0) = ntuple(k -> o[k] * al[off + 8 * half + k], Val(8))

# The running value sums `os` of this wavefront's dimension tiles `wave + (j - 1) * NW`,
# rescaled by `al`, plus the weights `sc` of the chunk's `nv` positions from `c0` times
# their values (clamped to `c1`, staged through `vt`), for the `G` query rows as `NA` tiles
# of 16: `os[(j - 1) * NA + a]` holds rows `16 * (a - 1) .+ (0:15)` of tile `j`.
@inline function values_step(os::NTuple{N, NTuple{8, Float32}}, al, sc, vt, vcache, vfmt, c0, c1, nv, NS, NKV, kvh, HD, G, C, NW, NPT, wave, lane, ::Val{TR}, ::Val{NA}, backend) where {N, TR, NA}
    half = lane ÷ 16
    o = ntuple(i -> rescale8(os[i], al, half, 16 * ((i - 1) % NA)), Val(N))
    for p in 0:(NPT - 1)
        o = values_position_tile(o, p, sc, vt, vcache, vfmt, c0, c1, nv, NS, NKV, kvh, HD, G, C, NW, wave, lane, Val(TR), Val(NA), backend)
    end
    return o
end

# The sums `o` plus the weights of position tile `p` times its values. The weights' parts
# are formed once and serve every dimension tile; forming them per dimension tile makes
# the kernel about 10% slower at 24 query rows (Qwen3.8-27B, 4 tokens, 32K positions).
@inline function values_position_tile(o::NTuple{N, NTuple{8, Float32}}, p, sc, vt, vcache, vfmt, c0, c1, nv, NS, NKV, kvh, HD, G, C, NW, wave, lane, ::Val{TR}, ::Val{NA}, backend) where {N, TR, NA}
    r = lane % 16
    half = lane ÷ 16
    u0 = p * 16 + 8 * half
    wf = ntuple(Val(NA)) do a
        ra = 16 * (a - 1) + r
        tile_parts(masked8(sc, min(ra, G - 1) * C + u0, ra < G, nv - u0))
    end
    blocks = ntuple(Val(N ÷ NA)) do j
        dt = wave + (j - 1) * NW
        oj = ntuple(a -> o[(j - 1) * NA + a], Val(NA))
        if dt < HD ÷ 16
            v = if TR
                # The lane's column of the tile straight from memory: it addresses row
                # `8 * half + lane % 8` (clamped to `c1`) at column `8 * ((lane ÷ 8) % 2)`.
                tile_load8(vcache, ((min(c0 + p * 16 + 8 * half + lane % 8, c1) % NS) * NKV + kvh) * HD + dt * 16 + 8 * ((lane ÷ 8) % 2), backend)
            else
                values8_staged(vt, wave * 272, vcache, vfmt, c0 + p * 16, c1, NS, NKV, kvh, HD, dt * 16, r, half)
            end
            vp = cache_parts(v, vfmt)
            ntuple(a -> mma_parts_sum(wf[a], vp, oj[a], backend), Val(NA))
        else
            oj
        end
    end
    return ntuple(i -> blocks[(i - 1) ÷ NA + 1][(i - 1) % NA + 1], Val(N))
end


# `v` combined with every other lane's across the 32-lane wavefront by `op`.
@inline function wave_reduce(op, v, backend)
    v = op(v, lane_xor(v, Val(16), backend))
    v = op(v, lane_xor(v, Val(8), backend))
    v = op(v, lane_xor(v, Val(4), backend))
    v = op(v, lane_xor(v, Val(2), backend))
    return op(v, lane_xor(v, Val(1), backend))
end

# The online softmax step of a chunk: wavefront `wave` takes query rows `wave, wave + NW,
# ...` of the `G`; for each, its lanes share the `C` scores in `sc` of positions `c0 .+
# (0:nv-1)`, of which the row attends those in `rb[2g + 1]:rb[2g + 2]`, raise the running
# maximum `m` of `mz`, turn the scores into weights `exp(score - m)` (zero for the others),
# add their sum to the running total weight rescaled by `exp(m_old - m)`, and leave that
# scale in `al` for the value sums (1 while the row has attended no position). `C` is a
# multiple of 32.
@inline function chunk_softmax!(sc, mz, al, rb, c0, wave, lane, nv, ::Val{G}, ::Val{C}, ::Val{NW}, backend) where {G, C, NW}
    g = wave
    while g < G
        lo = rb[2g + 1] - c0
        hi = min(rb[2g + 2] - c0, nv - 1)
        mold = mz[2g + 1]
        m = mold
        for k in 0:(C ÷ 32 - 1)
            u = lane + 32k
            if lo <= u <= hi
                m = max(m, sc[g * C + u + 1])
            end
        end
        m = wave_reduce(max, m, backend)
        z = 0.0f0
        for k in 0:(C ÷ 32 - 1)
            u = lane + 32k
            p = lo <= u <= hi ? exp(sc[g * C + u + 1] - m) : 0.0f0
            sc[g * C + u + 1] = p
            z += p
        end
        z = wave_reduce(+, z, backend)
        if iszero(lane)
            a = m == -Inf32 ? 1.0f0 : exp(mold - m)
            al[g + 1] = a
            mz[2g + 1] = m
            mz[2g + 2] = muladd(a, mz[2g + 2], z)
        end
        g += NW
    end
    return nothing
end

# A backend whose memory loads can deliver a lane's 8 values of `mma_tile`'s second input
# down a column of a row-major 16-bit tile (`tile_load8(a, i0, backend)`: the 8 values of
# the column this lane holds, from the tile row at `a[i0 .+ (1:8)]`, which must be 16-byte
# aligned) says so through `has_tile_load`.
has_tile_load(::KernelAbstractions.Backend) = false
function tile_load8 end

# --- Tuned grid of the split attention ----------------------------------------------------

# A backend that can time `attention!` for its device says so by naming it (`tuning_identity`:
# a string covering the device and driver, part of the persisted key), numbering it in the
# process (`tuning_device`) and giving its multiprocessor count (`multiprocessor_count`).
tuning_identity(::KernelAbstractions.Backend) = nothing
tuning_device(::KernelAbstractions.Backend) = 0
function multiprocessor_count end

# Total workgroups of the mma path chosen by `tune_attention!`, by device number, the
# kernel's static parameters and its tokens per workgroup; `attention!` reads it. Guarded by
# `TUNING_LOCK`.
const TUNED_GROUPS = Dict{Tuple{Int, Int, Int, Int, Int, Int, DataType, DataType, Int}, Int}()
const TUNING_LOCK = ReentrantLock()

# Positions of the span `tune_attention!` times at most (a global layer's cache is capped
# here; a sliding layer times its window).
const TUNING_SPAN = 131072
# Measurements `tune_attention!` takes at most before it gives up on consistent times.
const TUNING_ATTEMPTS = 3

"""
    tuning_file() -> String

The file that records the tuned attention grids across processes: the environment variable
`ANVILLM_TUNING_FILE` if set, otherwise `anvillm/tuning.toml` under the first Julia depot.
"""
tuning_file() = get(() -> joinpath(first(DEPOT_PATH), "anvillm", "tuning.toml"), ENV, "ANVILLM_TUNING_FILE")
@strict_exempt :noalloc tuning_file reason = "builds a path"

"""
    clear_tuning!() -> nothing

Forgets the attention grids tuned in this process and deletes `tuning_file()`, so the next
`ModelState` measures them again.
"""
function clear_tuning!()
    @lock TUNING_LOCK begin
        empty!(TUNED_GROUPS)
        rm(tuning_file(); force = true)
    end
    return nothing
end
@strict_exempt :noalloc clear_tuning! reason = "deletes the tuning file"

# The entries of the tuning file's `attention` table (empty if there is no file).
@strict_exempt reason = "parses the tuning file, whose TOML values are untyped" function read_tuning()
    path = tuning_file()
    isfile(path) || return Dict{String, Any}()
    return get(TOML.parsefile(path), "attention", Dict{String, Any}())
end

function write_tuning(entries::AbstractDict)
    path = tuning_file()
    mkpath(dirname(path))
    # Written beside the file and moved over it, so a reader never sees half a file.
    tmp = path * ".tmp$(getpid())"
    open(io -> TOML.print(io, Dict("attention" => entries); sorted = true), tmp, "w")
    mv(tmp, path; force = true)
    return nothing
end

# The tuned total workgroups for these static parameters, or `nothing`.
tuned_groups(backend, hd, nh, nkv, ns, window, kcache, vcache, tg) =
    @lock TUNING_LOCK get(TUNED_GROUPS, (tuning_device(backend), hd, nh, nkv, ns, window, cache_kind(kcache), cache_kind(vcache), tg), nothing)

# Whether `attention!` takes the mma path for query heads `G` per key/value head over
# several chunks, with these arrays (plain arrays 16-byte aligned for `vload8`; `BlockRows`
# caches are read through `cache_load8`).
mma_attention(backend, W, G, arrays) = has_mma_tile(backend) && W == 32 && G <= 16 && all(a -> a isa BlockRows || a isa AbstractArray && iszero(UInt(pointer(a)) % 16), arrays)

# The kernel of the mma path and its arguments for `tg` tokens per workgroup, with the
# split count in `args[9]` a placeholder (it only scales the grid, so the compiled kernel is
# the same for every value). `blast` and `block` are the kernel's block mode;
# outside it `blast` is `nothing`, which adds no kernel argument, so verify's kernel takes
# the arguments it takes without block mode.
function attention_mma_setup(backend, scratch, q, kcache, vcache, lastp, win, hd, nh, nkv, ns, wg, tg = 1, blast = nothing, block = Val(false))
    W = default_reduction_width(backend)
    GR = tg * (nh ÷ nkv)
    NDS = wg ÷ W ÷ (ATTN_CHUNK ÷ 16)
    kern = attention_mma_kernel!(backend, (wg, 1))
    tr = has_tile_load(backend) && vcache isa AbstractVector{Float16}
    check_workgroup_memory("attention_mma_kernel!", 4 * (NDS * GR * ATTN_CHUNK + GR * ATTN_CHUNK + (tr ? 1 : wg ÷ 32 * 272) + 96) + 8 * 64, backend)
    args = (scratch, q, cache_data(kcache), cache_data(vcache), cache_block_format(kcache), cache_block_format(vcache), lastp, win, 1, 1, Int(hd * nh), blast, block, Val(Int(hd)), Val(Int(nh)), Val(Int(nkv)), Val(Int(ns)), Val(ATTN_CHUNK), Val(wg), Val(NDS * GR * ATTN_CHUNK), Val(GR * ATTN_CHUNK), Val(tr), Val(Int(tg)), Val(cld(GR, 16)), backend)
    return kern, args
end

# Tokens per workgroup of the mma path for `tokens` queries of `G` heads per key/value head:
# their rows fill as few workgroups of at most 32 rows (two 16-row tiles) as they can, spread
# evenly over them.
mma_tokens(tokens, G) = tokens == 1 ? 1 : min(cld(tokens, cld(tokens * G, 32)), 32 ÷ G)
# The tokens per workgroup `attention!` takes for 1 to `COLS_MAX` tokens.
mma_token_counts(G) = sort!(unique!([mma_tokens(t, G) for t in 1:COLS_MAX]))

"""
    tune_attention!(kcache, vcache, hd, nh, nkv, ns, window) -> Union{Int, Nothing}

Chooses the total number of workgroups of `attention!`'s mma path for caches of this shape
(the arguments `attention!` takes), for each number of tokens per workgroup it takes
(`mma_token_counts`, timed with that many tokens), and records them for `attention!` to use:
the one in `tuning_file()` if it has an entry for this device, driver, AnviLLM version and
shape, else the fastest of a few candidates (one to four, 8, 16 and 32 per multiprocessor,
and as many as the kernel can have resident), timed over `min(ns, $TUNING_SPAN)` positions,
or the `window`. Returns the count chosen for one token, or `nothing` if the backend cannot
time attention or the shape does not take the mma path.

Each candidate is run twice untimed, then sampled in turn (interleaved with the others),
and its median taken. A measurement whose slowest candidate takes more than 10 times the
fastest, which means the device was not running the kernels alone, is discarded and taken
again, up to $TUNING_ATTEMPTS in all; only a consistent one is recorded. Throws if all are
inconsistent, or if a time is not positive.
"""
function tune_attention!(kcache::KVRows, vcache::KVRows, hd::Integer, nh::Integer, nkv::Integer, ns::Integer, window::Integer)
    counts = mma_token_counts(nh ÷ nkv)
    groups = map(tg -> tune_attention!(kcache, vcache, hd, nh, nkv, ns, window, tg), counts)
    return groups[findfirst(isone, counts)]
end

# `tune_attention!` for `tg` tokens per workgroup.
function tune_attention!(kcache::KVRows, vcache::KVRows, hd::Integer, nh::Integer, nkv::Integer, ns::Integer, window::Integer, tg::Integer)
    backend = get_backend(cache_data(kcache))
    id = tuning_identity(backend)
    # Precompilation must not measure or write the tuning file.
    (isnothing(id) || !iszero(ccall(:jl_generating_output, Cint, ()))) && return nothing
    W = default_reduction_width(backend)
    G = nh ÷ nkv
    last = iszero(window) ? min(ns, TUNING_SPAN) - 1 : ns - 1
    first = first_position(last, window)
    nchunks = attention_chunks(last, window)
    (isone(nchunks) || !iszero(hd % W) || !mma_attention(backend, W, G, (kcache, vcache))) && return nothing
    key = (tuning_device(backend), Int(hd), Int(nh), Int(nkv), Int(ns), Int(window), cache_kind(kcache), cache_kind(vcache), Int(tg))
    return @lock TUNING_LOCK begin
        haskey(TUNED_GROUPS, key) && return TUNED_GROUPS[key]
        # shortcut: the version in the key does not change when the kernels are edited in a
        # development checkout, upgrade to a hash of the kernels' source if stale entries
        # bite; until then call `clear_tuning!()` after changing them.
        name = "$id | anvillm $(pkgversion(@__MODULE__)) | hd=$hd nh=$nh nkv=$nkv ns=$ns window=$window k=$(nameof(cache_kind(kcache))) v=$(nameof(cache_kind(vcache))) chunk=$ATTN_CHUNK$(isone(tg) ? "" : " tg=$tg")"
        stored = get(read_tuning(), name, nothing)
        if !isnothing(stored)
            stored isa Integer && stored > 0 || throw(ErrorException(lazy"$(tuning_file()): the entry for \"$name\" is $(repr(stored)), not a positive integer; call clear_tuning!() to remove it"))
            return TUNED_GROUPS[key] = Int(stored)
        end
        if TUNING_DEFERRED.depth[] > 0
            push!(TUNING_DEFERRED.requests, (kcache, vcache, hd, nh, nkv, ns, window, tg))
            return nothing
        end
        t0 = time_ns()
        groups, report = measure_attention_groups(backend, kcache, vcache, hd, nh, nkv, ns, window, first, last, nchunks, Int(tg))
        entries = read_tuning()
        entries[name] = groups
        write_tuning(entries)
        @info "Tuned attention for $name: $groups workgroups (medians by total workgroups: $report) in $(round((time_ns() - t0) / 1.0e9; digits = 2)) s"
        TUNED_GROUPS[key] = groups
    end
end

# The shapes `tune_attention!` was asked to measure inside `deferring_tuning`, and how many
# `deferring_tuning` calls are running. Guarded by `TUNING_LOCK`.
const TUNING_DEFERRED = (depth = Ref(0), requests = Any[])

"""
    deferring_tuning(f) -> f()

Runs `f()` with `tune_attention!`'s measurements put off: a shape it would time is noted
instead, and `attention!` takes its untuned grid for it meanwhile. When `f` returns and no
other `deferring_tuning` is running, the noted shapes are timed. `load_model` runs the
weight copies in it: timings beside the copies are several percent slower, unevenly across
the candidates, so the count chosen there changes from run to run.
"""
function deferring_tuning(f)
    @lock TUNING_LOCK TUNING_DEFERRED.depth[] += 1
    pending = Any[]
    local result
    try
        result = f()
    finally
        @lock TUNING_LOCK begin
            TUNING_DEFERRED.depth[] -= 1
            if iszero(TUNING_DEFERRED.depth[])
                append!(pending, TUNING_DEFERRED.requests)
                empty!(TUNING_DEFERRED.requests)
            end
        end
    end
    foreach(args -> tune_attention!(args...), pending)
    return result
end

# `tg` tokens ending at `last`, the last one attending `first:last`.
function measure_attention_groups(backend, kcache, vcache, hd, nh, nkv, ns, window, first, last, nchunks, tg)
    q = fill!(similar(cache_data(kcache), Float32, hd * nh * tg), 1)
    out = similar(q)
    scratch = similar(q, Float32, attention_scratch_length(ns, nh, hd; tokens = tg))
    last_from = copyto!(similar(q, Int32, tg), Int32.((last - tg + 1):last))
    try
        return time_attention_groups(backend, q, out, scratch, last_from, kcache, vcache, hd, nh, nkv, ns, window, first, last, nchunks, tg)
    finally
        # The scratch is large: free it now, and settle, so that later uploads are safe.
        free_arrays!((q, out, scratch, last_from))
        settle_frees!(backend)
    end
end

function time_attention_groups(backend, q, out, scratch, last_from, kcache, vcache, hd, nh, nkv, ns, window, first, last, nchunks, tg)
    wg = 256
    lastp, win = position_args(last_from, first, last, window)
    kern, args = attention_mma_setup(backend, scratch, q, kcache, vcache, lastp, win, hd, nh, nkv, ns, wg, tg)
    mps = multiprocessor_count(backend)
    resident = prod(resident_groups(kern, args, wg))
    wanted = sort!(unique!(vcat([round(Int, c * mps) for c in (1:0.5:4..., 8, 16, 32)], resident)))
    # Totals that give the same number of splits for this span run the same grid.
    candidates = Int[]
    splits = Int[]
    for g in wanted
        s = attention_splits(nchunks, nkv, g)
        s in splits || (push!(candidates, g); push!(splits, s))
    end
    run(g) = attention!(out, q, kcache, vcache, scratch, first, last, hd, nh, nkv, ns; last_from, window, groups = g, tokens = tg, qstride = hd * nh)
    for g in candidates, _ in 1:2
        run(g)
    end
    synchronize(backend)
    # Launches per sample: enough for about 5 ms, so that launch cost does not set the time.
    t0 = time_ns()
    for _ in 1:4
        run(candidates[1])
    end
    synchronize(backend)
    reps = clamp(cld(5_000_000, max(1, (time_ns() - t0) ÷ 4)), 1, 256)
    function measure()
        samples = [Float64[] for _ in candidates]
        for _ in 1:7, i in eachindex(candidates)
            t1 = time_ns()
            for _ in 1:reps
                run(candidates[i])
            end
            synchronize(backend)
            push!(samples[i], (time_ns() - t1) / reps)
        end
        return map(s -> sort(s)[cld(length(s), 2)], samples)
    end
    describe(times) = join(("$g: $(round(t / 1.0e3; digits = 1)) µs" for (g, t) in zip(candidates, times)), ", ")
    times, report = consistent_times(measure, describe, "attention tuning for hd=$hd nh=$nh nkv=$nkv ns=$ns")
    return candidates[argmin(times)], report
end

# `measure()` gives one median time per candidate. A measurement whose slowest candidate takes
# more than 10 times the fastest is discarded and repeated, up to `attempts` measurements in
# all; returns the first consistent one and `describe` of it. Throws if every measurement is
# inconsistent, or at once if a time is not positive.
function consistent_times(measure, describe, what; attempts = TUNING_ATTEMPTS)
    reports = String[]
    for attempt in 1:attempts
        times = measure()
        report = describe(times)
        all(t -> isfinite(t) && t > 0, times) ||
            throw(ErrorException(lazy"$what timed a non-positive duration; medians by total workgroups: $report"))
        maximum(times) <= 10 * minimum(times) && return times, report
        push!(reports, report)
        attempt < attempts && @warn "$what found candidates more than 10x apart; measuring again" report
    end
    throw(ErrorException("$what found candidates more than 10x apart in $attempts measurements, so the device was probably not running only these kernels; medians by total workgroups: " * join(reports, "; then ")))
end

# Attention over more than `C` positions with `mma_tile`, for 32-lane wavefronts and at most
# 16 query heads per key/value head. Workgroup (tg * NKV + kvh + 1, s + 1) takes the query
# heads of key/value head `kvh` of tokens `tg * TG .+ (0:TG-1)` (those below `ntok`), as
# `GR = TG * G` rows, token after token, and split `s` of the `nsplits` the `C`-position
# chunks of their joint span are divided into (`cld(nchunks, nsplits)` consecutive chunks
# each; the last splits may be empty), chunk by chunk; each row attends its own token's
# positions. It writes one partial sum per query head and token to `part`, laid out for
# `attention_combine_kernel!` as its chunk `s` of that token: the `HD` sums of head `h` at
# `(s * NH + h) * HD`, then the running maximum and total weight at
# `nsplits * NH * HD + 2 * (s * NH + h)` (`-Inf` and 0 for an empty split). Scores of a
# chunk: the `GR` queries (rows of A, in `NA` tiles of 16) times the keys of
# 16 positions (columns of B), summed over tiles of 16 dimensions; each of the `C ÷ 16`
# position tiles takes `NDS` wavefronts, which split the dimensions and add their sums
# through `sp`. The weights are an online softmax over the chunks: `exp(score - m)` with
# `m` the running maximum, the sums of earlier chunks rescaled by `exp(m_old - m)` (`al`,
# per row). Values: each wavefront keeps the sums of dimension tiles `wave + j * NW` in
# registers across chunks and multiplies the weights (`GR` rows) by the values of each
# position tile. Every input enters the tile multiplies as its `mma_parts`. Token `t` attends
# `first_position(lastp[t], window)` to `lastp[t]`; with `BLOCK`, to `blast` instead.
@kernel function attention_mma_kernel!(
        part, q, kcache, vcache, kfmt, vfmt, lastp, window, nsplits, ntok, qstride, blast, ::Val{BLOCK},
        ::Val{HD}, ::Val{NH}, ::Val{NKV}, ::Val{NS}, ::Val{C}, ::Val{WG}, ::Val{SP}, ::Val{SC}, ::Val{TR}, ::Val{TG}, ::Val{NA}, backend
    ) where {BLOCK, HD, NH, NKV, NS, C, WG, SP, SC, TR, TG, NA}
    li = @index(Local, Linear)
    gk, gs = @index(Group, NTuple)
    tg, kvh = divrem(gk - 1, NKV)
    s = gs - 1
    t0 = tg * TG
    if t0 < ntok
        G = NH ÷ NKV
        GR = TG * G
        nt = min(TG, ntok - t0)
        NW = WG ÷ 32
        NPT = C ÷ 16
        NDS = NW ÷ NPT
        TPS = HD ÷ 16 ÷ NDS
        NJ = cld(HD ÷ 16, NW)
        wave, lane = divrem(li - 1, 32)
        r = lane % 16
        half = lane ÷ 16
        sp = @localmem Float32 (SP,)
        sc = @localmem Float32 (SC,)
        vt = @localmem Float32 (TR ? 1 : WG ÷ 32 * 272,)
        mz = @localmem Float32 (64,)
        al = @localmem Float32 (32,)
        rb = @localmem Int (64,)
        first = first_position(last_position(lastp, t0), window)
        last = BLOCK ? blast : last_position(lastp, t0 + nt - 1)
        nchunks = cld(last - first + 1, C)
        # Every workgroup splits the longest span, so same-split workgroups read the same chunks.
        per = cld(ntok == 1 ? nchunks : most_chunks(lastp, ntok, window, blast, Val(BLOCK), Val(TG), Val(C)), nsplits)
        cs0 = s * per
        cs1 = min(cs0 + per, nchunks) - 1
        pt = wave % NPT
        ds = wave ÷ NPT
        qbs = query_bases(r, half, t0, ntok, qstride, kvh, G, GR, HD, Val(NA))
        if li <= 32
            al[li] = 1.0f0
        end
        if li <= GR
            mz[2li - 1] = -Inf32
            mz[2li] = 0.0f0
            # Row `li - 1`'s positions; none for a row past the last token.
            lt = (li - 1) ÷ G
            lr = last_position(lastp, min(t0 + lt, ntok - 1))
            rb[2li - 1] = lt < nt ? first_position(lr, window) : 1
            rb[2li] = lt < nt ? (BLOCK ? blast : lr) : 0
        end
        os = zeros8(Val(NJ * NA))
        ci = cs0
        @synchronize
        while ci <= cs1
            c0 = first + ci * C
            c1 = min(c0 + C - 1, last)
            kb = ((min(c0 + pt * 16 + r, c1) % NS) * NKV + kvh) * HD + 8 * half
            sacc = zeros8(Val(NA))
            for i in 0:(TPS - 1)
                d0 = (ds * TPS + i) * 16
                kp = cache_parts(cache_load8(kcache, kfmt, kb + d0), kfmt)
                sacc = row_scores(sacc, q, qbs, d0, kp, r, GR, backend)
            end
            for a in 1:NA, k in 1:8
                g = 16 * (a - 1) + 8 * half + k - 1
                if g < GR
                    sp[(ds * GR + g) * C + pt * 16 + r + 1] = sacc[a][k]
                end
            end
            @synchronize
            i = li
            while i <= GR * C
                t = 0.0f0
                for d in 0:(NDS - 1)
                    t += sp[d * GR * C + i]
                end
                sc[i] = t
                i += WG
            end
            @synchronize
            chunk_softmax!(sc, mz, al, rb, c0, wave, lane, c1 - c0 + 1, Val(GR), Val(C), Val(NW), backend)
            @synchronize
            os = values_step(os, al, sc, vt, vcache, vfmt, c0, c1, c1 - c0 + 1, NS, NKV, kvh, HD, GR, C, NW, NPT, wave, lane, Val(TR), Val(NA), backend)
            ci += 1
            @synchronize
        end
        for j in 1:NJ, a in 1:NA
            dt = wave + (j - 1) * NW
            if dt < HD ÷ 16
                o = os[(j - 1) * NA + a]
                for k in 1:8
                    gt, g = divrem(16 * (a - 1) + 8 * half + k - 1, G)
                    if gt < nt
                        pbase = (t0 + gt) * nsplits * NH * (HD + 2)
                        part[pbase + (s * NH + kvh * G + g) * HD + dt * 16 + r + 1] = o[k]
                    end
                end
            end
        end
        lt, g = divrem(li - 1, G)
        if lt < nt
            h = kvh * G + g
            moff = (t0 + lt) * nsplits * NH * (HD + 2) + nsplits * NH * HD
            part[moff + 2 * (s * NH + h) + 1] = mz[2li - 1]
            part[moff + 2 * (s * NH + h) + 2] = mz[2li]
        end
    end
end

# Attention of one token over block caches (`BlockRows`, `kfmt` and `vfmt` not `nothing`),
# without tile multiplies. Workgroup (kvh + 1, s + 1) takes the `G` query heads of key/value
# head `kvh` and split `s` of the `nsplits` that the tiles of `WG` positions are divided
# into (`cld` of them each; the last splits may be empty), tile by tile. Both caches are
# bounds-checked once, for all their slots (`check_slots`). Scores: each thread takes one
# position of the tile and loads its key row whole (`load_row`), then multiplies it with the
# `G` queries (`key_row_scores`: in `Float32` from `qs`, or from `q` for FP8 keys on a backend
# that defines `uniform_queries`; for Q4_0 and Q8_0 keys as integer products with the queries
# rounded to 8 bits in `qw`, `qd`, `qc`). The weights are an online softmax over the tiles:
# wavefront `g` takes head `g`'s scores, raises its running maximum `m` and leaves
# `exp(m_old - m)` in `st`. Values: each wavefront takes every `NW`-th position of the tile,
# `value_positions(vfmt)` at a time, and lane `l` dimensions `8l .+ (0:7)` of each 256 of it
# (`HD` a multiple of 256), with its `G × HD ÷ 32` sums and their block offsets' corrections
# in registers (`add_weighted`); the wavefronts' sums are added through `red` at the end.
# Writes the same partial sums, maximum and total weight to `part` as
# `attention_mma_kernel!` for one token, for `attention_combine_kernel!`.
@kernel function attention_block_token_kernel!(
        part, q, kcache, vcache, kfmt, vfmt, lastp, window, nsplits,
        ::Val{HD}, ::Val{NH}, ::Val{NKV}, ::Val{NS}, ::Val{WG}, backend
    ) where {HD, NH, NKV, NS, WG}
    li = @index(Local, Linear)
    gk, gs = @index(Group, NTuple)
    kvh = gk - 1
    s = gs - 1
    if kvh < NKV
        G = NH ÷ NKV
        NW = WG ÷ 32
        wave, lane = divrem(li - 1, 32)
        qs = @localmem Float32 (NH ÷ NKV * HD,)
        sc = @localmem Float32 (NH ÷ NKV * WG,)
        st = @localmem Float32 (3 * (NH ÷ NKV),)
        red = @localmem Float32 (NH ÷ NKV * HD,)
        qw = @localmem UInt32 (NH ÷ NKV * HD ÷ 4,)
        qd = @localmem Float32 (NH ÷ NKV * HD ÷ 32,)
        qc = @localmem Float32 (NH ÷ NKV * HD ÷ 32,)
        i = li
        while i <= G * HD
            qs[i] = q[kvh * G * HD + i]
            red[i] = 0.0f0
            i += WG
        end
        if li <= G
            st[3li - 2] = -Inf32
            st[3li - 1] = 0.0f0
            st[3li] = 1.0f0
        end
        last = last_position(lastp)
        check_slots(kcache, kfmt, NS * NKV * HD)
        check_slots(vcache, vfmt, NS * NKV * HD)
        qsrc = uniform_queries(kfmt, qs, q, kvh * G * HD, G * HD, backend)
        first = first_position(last, window)
        ntiles = cld(last - first + 1, WG)
        per = cld(ntiles, nsplits)
        t1 = min(s * per + per, ntiles) - 1
        NJ = HD ÷ 256
        NP = value_positions(vfmt)
        acc = zeros8(Val(G * NJ))
        cor = ntuple(_ -> 0.0f0, Val(G * NJ))
        @synchronize
        quantize_queries!(qw, qd, qc, qs, li, Val(G * HD ÷ 32), Val(WG))
        @synchronize
        for t in (s * per):t1
            p0 = first + t * WG
            u = p0 + li - 1
            sg = key_row_scores(kcache, kfmt, ((min(u, last) % NS) * NKV + kvh) * HD, qsrc, qw, qd, qc, Val(G), Val(HD), backend)
            for g in 1:G
                sc[(g - 1) * WG + li] = u <= last ? sg[g] : -Inf32
            end
            @synchronize
            tile_softmax!(sc, st, wave, lane, Val(G), Val(WG), Val(NW), backend)
            @synchronize
            acc = rescale_heads(acc, st, Val(NJ))
            cor = rescale_heads(cor, st, Val(NJ))
            r0 = p0 % NS
            j = wave
            while j < WG && p0 + j <= last
                vs = tile_codes8(vcache, vfmt, r0, j, last - p0, kvh, lane, Val(NS), Val(NKV), Val(HD), Val(WG), Val(NW), Val(NJ), Val(NP))
                acc, cor = add_weighted(acc, cor, sc, j, vs, Val(WG), Val(NJ), Val(NW), Val(unguarded_tile(vfmt, WG, NW)))
                j += NP * NW
            end
            @synchronize
        end
        for w in 0:(NW - 1)
            if wave == w
                for g in 1:G, jj in 1:NJ, k in 1:8
                    red[(g - 1) * HD + 256 * (jj - 1) + 8 * lane + k] += acc[(g - 1) * NJ + jj][k] - cor[(g - 1) * NJ + jj]
                end
            end
            @synchronize
        end
        i = li
        while i <= G * HD
            part[(s * NH + kvh * G) * HD + i] = red[i]
            i += WG
        end
        if li <= G
            moff = nsplits * NH * HD + 2 * (s * NH + kvh * G + li - 1)
            part[moff + 1] = st[3li - 2]
            part[moff + 2] = st[3li - 1]
        end
    end
end

# Whether `attention_block_token_kernel!` takes these caches for `G` query heads per
# key/value head: block caches with `hd` a multiple of 256, key rows of whole 16-byte loads
# (`load_row`), a value cache whose byte offsets fit 32 bits (`tile_codes8`), and at most
# 2048 query values per workgroup (`G * hd`), whose `G * hd ÷ 32` value sums per lane stay in
# registers (Gemma 4's 16 × 512 does not). That bound also keeps its workgroup memory, `block_token_bytes`,
# near 27 KiB at 256 lanes, within every backend's limit.
block_token_attention(kcache, vcache, hd, G) = false
# The workgroup memory of `attention_block_token_kernel!` with `WG` lanes.
block_token_bytes(hd, G, WG) = 4 * (2 * G * hd + G * WG + 3G + G * hd ÷ 4 + 2 * (G * hd ÷ 32))
function block_token_attention(kcache::BlockRows, vcache::BlockRows, hd, G)
    kf = cache_block_format(kcache)
    return iszero(hd % 256) && G * hd <= 2048 && iszero(hd ÷ block_elems(kf) * block_bytes(kf) % 16) &&
        iszero(UInt(pointer(cache_data(kcache))) % 16) && length(cache_data(vcache)) <= typemax(Int32)
end

# The positions of a value tile that `attention_block_token_kernel!` loads before it uses any:
# the loop over the tile waits for its loads once per step, so the steps' count sets the
# time spent on memory latency.
value_positions(fmt) = 2
value_positions(::F8E4M3Format) = 4

# Whether every step of `value_positions(fmt)` positions per wavefront lies within a tile of
# `WG` positions with `NW` wavefronts, so that `add_weighted` needs no check of the weights'
# index. Other formats check it.
unguarded_tile(fmt, WG, NW) = false
unguarded_tile(fmt::F8E4M3Format, WG, NW) = iszero(WG % (value_positions(fmt) * NW))

# The value sums `acc` of `attention_block_token_kernel!` (`NJ` per head) scaled by their
# head's `exp(m_old - m)` in `st`.
@inline rescale_heads(acc::NTuple{N}, st, ::Val{NJ}) where {N, NJ} =
    ntuple(i -> map(x -> x * st[3 * ((i - 1) ÷ NJ + 1)], acc[i]), Val(N))
# Throws unless the block cache `c` holds `n` values, so that every slot of it can be read
# without a check per block.
@inline check_slots(c, fmt, n) = (checkbounds(c, 1:(n ÷ block_elems(fmt) * block_bytes(fmt))); nothing)

# Each value of a block is `d * (x - o)` from its block's scale `d`, a code `x` and the
# format's offset `o` (`value_codes8`), so the value sums take `w * d` once per block and
# position, add `w * d * x` per value, and add `w * d * o` once to a correction that is
# subtracted at the end.

# The codes of tile positions `j .+ NW .* (0:P-1)`, `NJ` blocks each, all loaded before any
# is used: tile position `u` is in slot `r0 + u` modulo `NS`, and positions past `n` read
# `n` (their weights are zero). Offsets are 32-bit (`block_token_attention` checks that the
# value cache allows it).
@inline function tile_codes8(c, fmt, r0, j, n, kvh, lane, ::Val{NS}, ::Val{NKV}, ::Val{HD}, ::Val{WG}, ::Val{NW}, ::Val{NJ}, ::Val{P}) where {NS, NKV, HD, WG, NW, NJ, P}
    rb = Int32(HD ÷ block_elems(fmt) * block_bytes(fmt))
    return ntuple(Val(P)) do r
        u = min(j + (r - 1) * NW, n)
        slot = Int32(r0 + u)
        # A tile spans `WG` slots, so a ring of at least `WG` wraps it at most once.
        slot = NS >= WG ? slot - ifelse(slot >= Int32(NS), Int32(NS), Int32(0)) : slot % Int32(NS)
        row = (slot * Int32(NKV) + Int32(kvh)) * rb
        ntuple(Val(NJ)) do jj
            b, j0 = divrem(Int32(8 * lane + 256 * (jj - 1)), Int32(block_elems(fmt)))
            # In bounds: `check_slots` checked every slot of the cache.
            @inbounds value_codes8(fmt, c, row + b * Int32(block_bytes(fmt)), j0)
        end
    end
end
# `(d, x, o)` of values `j0 .+ (0:7)` of the block after `y[yo]`: its scale, their codes as
# `Float32` and the format's offset; for other formats the values themselves, scale 1.
Base.@propagate_inbounds value_codes8(fmt, y, yo, j0) = (1.0f0, block_values8(fmt, y, yo, j0), 0.0f0)
Base.@propagate_inbounds function value_codes8(::Q4_0Format, y, yo, j0)
    d = Float32(get_bytes(Float16, y, yo))
    w = (get_bytes(UInt64, y, yo + 2 + j0 % 16) >> (4 * (j0 ÷ 16))) & 0x0f0f0f0f0f0f0f0f
    return (d, ntuple(k -> Float32((w >> (8 * (k - 1))) % UInt8), Val(8)), 8.0f0)
end
Base.@propagate_inbounds function value_codes8(::Q8_0Format, y, yo, j0)
    d = Float32(get_bytes(Float16, y, yo))
    w = get_bytes(UInt64, y, yo + 2 + j0)
    return (d, ntuple(k -> Float32(reinterpret(Int8, (w >> (8 * (k - 1))) % UInt8)), Val(8)), 0.0f0)
end
# `acc` and `cor` plus each head's weights of tile positions `j .+ NW .* (0:P-1)` (in `sc`)
# times their codes `vs` and offsets.
@inline function add_weighted(acc::NTuple{N}, cor::NTuple{N}, sc, j, vs::NTuple{P}, ::Val{WG}, ::Val{NJ}, ::Val{NW}, ::Val{FULL}) where {N, P, WG, NJ, NW, FULL}
    for r in 1:P
        acc, cor = let acc = acc, cor = cor, u = j + (r - 1) * NW, v = vs[r]
            ws = ntuple(Val(N)) do i
                g, jj = divrem(i - 1, NJ)
                (FULL || u < WG ? sc[g * WG + u + 1] : 0.0f0) * v[jj + 1][1]
            end
            (
                ntuple(i -> map((a, x) -> muladd(ws[i], x, a), acc[i], v[(i - 1) % NJ + 1][2]), Val(N)),
                ntuple(i -> muladd(ws[i], v[(i - 1) % NJ + 1][3], cor[i]), Val(N)),
            )
        end
    end
    return acc, cor
end

# The scores of the `G` queries in `qs` (head `g` at `(g - 1) * HD`) with the key row of
# `HD` values at value offset `kb` of a block cache, the whole row loaded before any of it is
# used (`check_slots` checked every slot of the cache).
@inline function key_row_scores(c, fmt, kb, qs, qw, qd, qc, ::Val{G}, ::Val{HD}, backend) where {G, HD}
    rb = HD ÷ block_elems(fmt) * block_bytes(fmt)
    yo0 = kb ÷ block_elems(fmt) * block_bytes(fmt)
    row = load_row(c, yo0, Val(rb ÷ 16))
    return row_dots(ntuple(_ -> 0.0f0, Val(G)), qs, row, fmt, Val(HD), backend)
end
# `s` plus the dot products of the queries with the `HD` values of the block row `row`, 8
# values at a time. Written out step by step: the steps index `row` with constants, so it
# stays in registers (a loop over the steps puts it in scratch memory).
@generated function row_dots(s, qs, row, fmt, ::Val{HD}, backend) where {HD}
    steps = [:(s = row_dots8(s, qs, row, fmt, $i, Val(HD), backend)) for i in 0:(HD ÷ 8 - 1)]
    return :(@inline; $(steps...); s)
end
@inline function row_dots8(s, qs, row, fmt, i, ::Val{HD}, backend) where {HD}
    b, j0 = divrem(8i, block_elems(fmt))
    v = @inbounds block_values8(fmt, row, b * block_bytes(fmt), j0)
    return head_dots(s, qs, v, 8i, Val(HD))
end
# FP8 keys: the two words of the step are made to depend on the sums `s` of the step before,
# so the decoded values of one step are consumed by every head before the next step is
# decoded (otherwise the decoded row stays live across the heads and spills).
@inline function row_dots8(s, qs, row, fmt::F8E4M3Format, i, ::Val{HD}, backend) where {HD}
    b, j0 = divrem(8i, block_elems(fmt))
    yo = b * block_bytes(fmt) + j0
    w1 = order_after(get_bytes(UInt32, row, yo), s, backend)
    w2 = order_after(get_bytes(UInt32, row, yo + 4), s, backend)
    v = (f8_e4m3_decode4(row, w1)..., f8_e4m3_decode4(row, w2)...)
    return head_dots(s, qs, v, 8i, Val(HD))
end
# For Q4_0 and Q8_0 keys the scores are integer dot products with the queries rounded to
# 8 bits per block of 32 (`quantize_queries!`), as in the integer variant of llama.cpp's
# Vulkan flash attention: value `(c - o) * d` of a key block with codes `c` (offset `o`: 8
# for Q4_0, 0 for Q8_0) against query `x * dq` adds `d * dq * (Σ c * x - o * Σ x)`. Decode
# perplexity of Qwen3.8-27B (q4_0 caches, 2048 tokens after 131072): 2.1149 against 2.1108
# with `Float32` queries, a difference within the noise of the per-token differences.
@inline function key_row_scores(c, fmt::Union{Q4_0Format, Q8_0Format}, kb, qs, qw, qd, qc, ::Val{G}, ::Val{HD}, backend) where {G, HD}
    rb = HD ÷ 32 * block_bytes(fmt)
    yo0 = kb ÷ 32 * block_bytes(fmt)
    row = load_row(c, yo0, Val(rb ÷ 16))
    return row_int_dots(ntuple(_ -> 0.0f0, Val(G)), row, qw, qd, qc, fmt, Val(HD), backend)
end
# `row_dots` of the integer products, block by block, written out as `row_dots` is.
@generated function row_int_dots(s, row, qw, qd, qc, fmt, ::Val{HD}, backend) where {HD}
    steps = [:(s = block_int_dots(s, row, qw, qd, qc, fmt, $b, Val(HD), backend)) for b in 0:(HD ÷ 32 - 1)]
    return :(@inline; $(steps...); s)
end
# Bytes `i0 .+ (1:4)` of the byte tuple `row` as a little-endian word.
@inline row_word(row, i0) = UInt32(row[i0 + 1]) | UInt32(row[i0 + 2]) << 8 | UInt32(row[i0 + 3]) << 16 | UInt32(row[i0 + 4]) << 24
@inline function block_int_dots(s::NTuple{G}, row, qw, qd, qc, fmt::Q4_0Format, b, ::Val{HD}, backend) where {G, HD}
    yo = 18b
    d = Float32(get_bytes(Float16, row, yo))
    w = ntuple(i -> row_word(row, yo + 2 + 4 * (i - 1)), Val(4))
    lo = map(x -> x & 0x0f0f0f0f, w)
    hi = map(x -> (x >> 4) & 0x0f0f0f0f, w)
    return ntuple(Val(G)) do g
        k = (g - 1) * (HD ÷ 32) + b
        t = Int32(0)
        for i in 1:4
            t = dot4_us(lo[i], qw[8k + i], t, backend)
            t = dot4_us(hi[i], qw[8k + 4 + i], t, backend)
        end
        muladd(d, muladd(qd[k + 1], Float32(t), -qc[k + 1]), s[g])
    end
end
@inline function block_int_dots(s::NTuple{G}, row, qw, qd, qc, fmt::Q8_0Format, b, ::Val{HD}, backend) where {G, HD}
    yo = 34b
    d = Float32(get_bytes(Float16, row, yo))
    w = ntuple(i -> row_word(row, yo + 2 + 4 * (i - 1)), Val(8))
    return ntuple(Val(G)) do g
        k = (g - 1) * (HD ÷ 32) + b
        t = Int32(0)
        for i in 1:8
            t = dot4_ss(w[i], qw[8k + i], t, backend)
        end
        muladd(d * qd[k + 1], Float32(t), s[g])
    end
end

# The `NB` blocks of 32 queries in `qs` rounded to 8 bits as llama.cpp's `quantize_q8_1`
# rounds them: scale `d = max|x| / 127` into `qd`, codes `round(x / d)` packed 4 to a word
# into `qw`, and `8 d Σ codes` (the Q4_0 offset's share) into `qc`.
@inline function quantize_queries!(qw, qd, qc, qs, li, ::Val{NB}, ::Val{WG}) where {NB, WG}
    i = li
    while i <= NB
        base = (i - 1) * 32
        amax = 0.0f0
        for k in 1:32
            amax = max(amax, abs(qs[base + k]))
        end
        d = amax / 127.0f0
        t = Int32(0)
        for w in 0:7
            word = UInt32(0)
            for k in 0:3
                x = iszero(amax) ? Int32(0) : unsafe_trunc(Int32, round(qs[base + 4w + k + 1] / d, RoundNearestTiesAway))
                t += x
                word |= (x % UInt32 & 0xff) << (8k)
            end
            qw[8 * (i - 1) + w + 1] = word
        end
        qd[i] = d
        qc[i] = 8.0f0 * d * Float32(t)
        i += WG
    end
    return nothing
end

# The `16N` bytes of `c` after offset `yo0` as `N` 16-byte loads: `yo0` a multiple of 16
# and `c` 16-byte aligned.
@inline function load_row(c, yo0, ::Val{N}) where {N}
    p = reinterpret(Core.LLVMPtr{NTuple{16, VecElement{UInt8}}, 1}, pointer(c))
    chunks = ntuple(i -> unsafe_load(p, yo0 ÷ 16 + i, Val(16)), Val(N))
    return ntuple(i -> chunks[(i - 1) ÷ 16 + 1][(i - 1) % 16 + 1].value, Val(16N))
end
# `s[g]` plus head `g`'s queries in `qs` from dimension `d0` times the 8 values `v`.
@inline head_dots(s::NTuple{G}, qs, v, d0, ::Val{HD}) where {G, HD} = ntuple(Val(G)) do g
    x = queries8(qs, (g - 1) * HD + d0)
    t = s[g]
    for k in 1:8
        t = muladd(x[k], v[k], t)
    end
    t
end
# The queries `qs[i0 .+ (1:8)]`.
@inline queries8(qs, i0) = ntuple(k -> qs[i0 + k], Val(8))
# The queries the keys of `fmt` are multiplied with, as `queries8` reads them: `qs` (the
# workgroup's queries in local memory), or from the `n` queries of the global array `q` after
# `qb` when the backend reads them without local memory (all the workgroup's lanes read the
# same ones).
@inline uniform_queries(fmt, qs, q, qb, n, backend) = qs
# The queries of `q` from index `base + 1`, which `queries8` loads from global memory.
struct UniformQueries{Q}
    q::Q
    base::Int
end
@inline queries8(u::UniformQueries, i0) = ntuple(k -> u.q[u.base + i0 + k], Val(8))

# The online softmax step of a tile of `WG` scores per head in `sc` (`-Inf` for positions
# not attended): wavefront `g` takes head `g` (every `NW`-th head from its own), raises its
# running maximum in `st[3g + 1]`, turns its scores into weights `exp(score - m)`, adds their
# sum to the running total weight `st[3g + 2]` rescaled by `exp(m_old - m)`, and leaves that
# scale in `st[3g + 3]` (1 while the head has attended no position).
@inline function tile_softmax!(sc, st, wave, lane, ::Val{G}, ::Val{WG}, ::Val{NW}, backend) where {G, WG, NW}
    g = wave
    while g < G
        mold = st[3g + 1]
        m = mold
        for k in 0:(WG ÷ 32 - 1)
            m = max(m, sc[g * WG + lane + 32k + 1])
        end
        m = wave_reduce(max, m, backend)
        z = 0.0f0
        for k in 0:(WG ÷ 32 - 1)
            x = sc[g * WG + lane + 32k + 1]
            p = x == -Inf32 ? 0.0f0 : exp(x - m)
            sc[g * WG + lane + 32k + 1] = p
            z += p
        end
        z = wave_reduce(+, z, backend)
        if iszero(lane)
            a = m == -Inf32 ? 1.0f0 : exp(mold - m)
            st[3g + 3] = a
            st[3g + 1] = m
            st[3g + 2] = muladd(a, st[3g + 2], z)
        end
        g += NW
    end
    return nothing
end

# The score tiles `sacc` (one per row tile) plus this lane's rows' queries from dimension `d0`
# times the keys `kp`; rows from `GR` on are zero.
@inline row_scores(sacc::NTuple{NA}, q, qbs, d0, kp, r, GR, backend) where {NA} =
    ntuple(a -> mma_parts_sum(tile_parts(keep8(vload8(q, qbs[a] + d0), 16 * (a - 1) + r < GR)), kp, sacc[a], backend), Val(NA))

# The query offset of this lane's row of each of the `NA` row tiles (row `16 * (a - 1) + r`,
# the last row for one past `GR`), from dimension `8 * half`.
@inline query_bases(r, half, t0, ntok, qstride, kvh, G, GR, HD, ::Val{NA}) where {NA} = ntuple(Val(NA)) do a
    rt, rg = divrem(min(16 * (a - 1) + r, GR - 1), G)
    min(t0 + rt, ntok - 1) * qstride + (kvh * G + rg) * HD + 8 * half
end

# The most `C`-position chunks the joint span of any `TG` consecutive tokens of `ntok` has
# (each token's span ending at `blast` with `BLOCK`).
@inline function most_chunks(lastp, ntok, window, blast, ::Val{BLOCK}, ::Val{TG}, ::Val{C}) where {BLOCK, TG, C}
    n = 0
    t0 = 0
    while t0 < ntok
        f = first_position(last_position(lastp, t0), window)
        l = BLOCK ? blast : last_position(lastp, min(t0 + TG, ntok) - 1)
        n = max(n, cld(l - f + 1, C))
        t0 += TG
    end
    return n
end

# Rescales each chunk's sums by `exp(m_c - M)` (`M` the largest `m_c`) and divides by the
# rescaled total weight. A workgroup takes `DP` values of one query head: its lanes find
# `M` and the total weight together, then each of its `WG ÷ DP` lane groups sums every
# `WG ÷ DP`-th chunk of its values, the groups' sums added through workgroup memory. Chunk
# loops are `while` loops with lanes striding, so no lane waits on a long serial chain of
# loads.
@kernel function attention_combine_kernel!(out, part, nchunks, ntok, ::Val{HD}, ::Val{NH}, ::Val{WG}, ::Val{DP}, ::Val{W}, backend) where {HD, NH, WG, DP, W}
    li = @index(Local, Linear)
    tok, hb = divrem(@index(Group, Linear) - 1, NH * (HD ÷ DP))
    # Workgroups past the last token pad the grid (`combine_attention!`): they read the last token's partials and write nothing.
    live = tok < ntok
    tok = min(tok, ntok - 1)
    h, blk = divrem(hb, HD ÷ DP)
    CG = WG ÷ DP
    cg, dl = divrem(li - 1, DP)
    d = blk * DP + dl + 1
    buf = @localmem Float32 (WG,)
    wsum = @localmem Float32 (32,)
    pbase = tok * nchunks * NH * (HD + 2)
    moff = pbase + nchunks * NH * HD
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
        acc = muladd(exp(part[moff + 2 * (c * NH + h) + 1] - M), part[pbase + (c * NH + h) * HD + d], acc)
        c += CG
    end
    buf[li] = acc
    @synchronize
    if iszero(cg) && live
        s = 0.0f0
        for g in 0:(CG - 1)
            s += buf[g * DP + dl + 1]
        end
        out[(tok * NH + h) * HD + d] = s / Z
    end
end

# Head values per workgroup of `attention_combine_kernel!`.
combine_values(hd) = iszero(hd % 64) ? 64 : 32

# `attention_combine_kernel!` of `tokens` tokens from `nsplits` partials each. The grid is padded off the dispatch
# sizes `padded_groups` avoids: at 4, 8, 12 or 16 tokens of 32 heads of 128 it is a multiple of 65536 lanes.
function combine_attention!(out, scratch, nsplits, hd, nh, tokens, wg, W, backend)
    DP = combine_values(Int(hd))
    gx = padded_groups(Int(nh) * Int(tokens) * (Int(hd) ÷ DP), wg)
    attention_combine_kernel!(backend, wg)(out, scratch, nsplits, Int(tokens), Val(Int(hd)), Val(Int(nh)), Val(wg), Val(DP), Val(W), backend; ndrange = wg * gx)
    return out
end

# Positions per chunk of `attention!`: a workgroup of the chunk kernels, a step of the mma
# kernel's splits.
const ATTN_CHUNK = 64

"""
    attention_splits(nchunks, nkv, resident) -> Int

The number of splits per key/value head the mma path of `attention!` divides a span of
`nchunks` chunks into, given that `resident` workgroups of the kernel can be resident on
the device at once (`resident_groups`): with `nkv` workgroups per split, as many splits as
fill the device once, every split but the last taking the same whole number of chunks.
A workgroup streams its whole split, so a grid just over one round of residency leaves
its tail running on an otherwise idle device: on the R9700 at Qwen3.8-27B's shapes,
208–224 workgroups took 20% longer than 192.
"""
function attention_splits(nchunks::Integer, nkv::Integer, resident::Integer)
    target = max(1, resident ÷ nkv)
    return cld(nchunks, cld(nchunks, target))
end

# The positions the attention kernels attend, `first_position(last, window):last`: `last`
# is given, or read from a device array (its first entry) so that one recorded launch
# serves every position; `window` 0 attends every earlier position.
@inline last_position(p::Integer) = Int(p)
@inline last_position(p::AbstractVector) = Int(p[1])
@inline last_position(p::Integer, tok) = Int(p)
@inline last_position(p::AbstractVector, tok) = Int(p[tok + 1])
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
    attention_scratch_length(span, nh, hd; tokens = 1) -> Int

The scratch `attention!` needs to attend `span` positions with `nh` query heads of `hd`, for
up to `tokens` queries in one call. A cache of `ns` slots never has a longer span.
"""
attention_scratch_length(span::Integer, nh::Integer, hd::Integer; tokens::Integer = 1) = max(tokens * cld(span, ATTN_CHUNK) * nh * (hd + 2), nh * ATTN_CHUNK)

"""
    attention!(out, q, kcache, vcache, scratch, first, last, hd, nh, nkv, ns; last_from = nothing, window = 0) -> out

Scaled-by-one dot-product attention of the query `q` (`nh` heads of `hd`) over cache
positions `first:last` (0-based) of `kcache` and `vcache` (each `hd × nkv × ns`, slot slowest,
of any float type, read as `Float32`, or [`BlockRows`](@ref), read as the values
`dequantize_kv_row!` gives; position `p` is in slot `p % ns`, so the span may
be at most `ns` positions), query head `h` reading key/value head
`h ÷ (nh ÷ nkv)`. Writes the `nh` heads of
`hd` to `out`. `scratch` needs `attention_scratch_length(last - first + 1, nh, hd)` values (`ns` always suffices). `hd` must be
a multiple of the device's reduction width (32 on AMD RDNA).

With `last_from`, a device array, the kernels read the last position from its first entry
when they run and attend the `window` positions ending there (every earlier position for
`window` 0); `first:last` must be that span for the current position, as it sets the grid,
which stays valid for every position with the same `attention_chunks(last, window)`.

On the mma path (several chunks, a backend with `mma_tile`, caches of floats) the span is divided among
`groups` workgroups in all, if given; otherwise among the number `tune_attention!` chose for
this shape, else the number the kernel can have resident at once. Results differ by
rounding between counts.

With `tokens > 1`, `q` holds the queries of that many consecutive positions, token `t` (from
0) starting at `t * qstride`, and `out` their results, `hd * nh` values each. `last_from` is a
device array of the tokens' last positions, and `first:last` the span of the final token. On
the mma path the tokens share one launch, and a workgroup takes the query heads of up to 32
of them (`mma_tokens`) as the rows of its tile multiplies, so it reads each cache chunk once
for all of them; unless `groups` is given, the launch takes `tune_attention!`'s count for
that many tokens per workgroup, else as many workgroups as can be resident at once. `scratch` needs `attention_scratch_length(last - first + 1, nh, hd; tokens)` values.
Otherwise the tokens are attended one after another, or on a backend with
`batched_attention` together, several tokens to a workgroup. More than `COLS_MAX` tokens on a
backend with `direct_attention` go to its `attention_direct!`, which needs no `scratch`.
"""
function attention!(
        out::DenseVec{Float32}, q::DenseVec{Float32}, kcache::KVRows, vcache::KVRows,
        scratch::DenseVec{Float32}, first::Integer, last::Integer, hd::Integer, nh::Integer, nkv::Integer, ns::Integer;
        last_from = nothing, window::Integer = 0, groups = nothing, tokens::Integer = 1, qstride::Integer = hd * nh,
    )
    check_cache_rows(kcache, hd)
    check_cache_rows(vcache, hd)
    iszero(nh % nkv) || throw(ArgumentError(lazy"$nh query heads are not a multiple of $nkv key/value heads"))
    0 <= first <= last && last - first < ns || throw(ArgumentError(lazy"positions $first:$last do not fit a cache of $ns slots"))
    length(out) == hd * nh * tokens && length(q) >= (tokens - 1) * qstride + hd * nh ||
        throw(DimensionMismatch(lazy"out needs hd * nh * tokens = $(hd * nh * tokens) values and q $((tokens - 1) * qstride + hd * nh)"))
    cache_length(kcache) == cache_length(vcache) == hd * nkv * ns || throw(DimensionMismatch(lazy"caches need hd * nkv * ns = $(hd * nkv * ns) values"))
    direct = tokens > COLS_MAX && direct_attention(get_backend(q), kcache, window, hd, nh, nkv)
    need = attention_scratch_length(last - first + 1, nh, hd; tokens)
    direct || length(scratch) >= need ||
        throw(DimensionMismatch(lazy"scratch needs attention_scratch_length(last - first + 1, nh, hd; tokens) = $need values"))
    backend = get_backend(q)
    W = default_reduction_width(backend)
    iszero(hd % W) || throw(ArgumentError(lazy"head size $hd is not a multiple of the reduction width $W"))
    wg = 256
    G = nh ÷ nkv
    nchunks = cld(last - first + 1, ATTN_CHUNK)
    if tokens > 1
        (last_from isa AbstractVector && length(last_from) >= tokens) ||
            throw(ArgumentError(lazy"$tokens tokens need last_from, a device array of their last positions"))
        direct && return attention_direct!(out, q, kcache, vcache, last_from, hd, nh, nkv, ns, tokens, qstride, backend)
        if batched_attention(backend) && !mma_attention(backend, W, G, (q, kcache, vcache))
            # The scratch is sized from `first`, the grid from the window.
            first <= first_position(last, window) ||
                throw(ArgumentError(lazy"several tokens attend from first_position(last, window) = $(first_position(last, window)), not from first = $first"))
            return attention_tokens!(out, q, kcache, vcache, scratch, last_from, last, hd, nh, nkv, ns, window, tokens, qstride, backend)
        end
        if isone(nchunks) || !iszero(qstride % 8) || !mma_attention(backend, W, G, (q, kcache, vcache))
            nq = hd * nh
            for t in 0:(tokens - 1)
                attention!(
                    view(out, (t * nq + 1):((t + 1) * nq)), view(q, (t * qstride + 1):(t * qstride + nq)), kcache, vcache, scratch,
                    first_position(last - tokens + 1 + t, window), last - tokens + 1 + t, hd, nh, nkv, ns;
                    last_from = view(last_from, (t + 1):(t + 1)), window, groups,
                )
            end
            return out
        end
    end
    lastp, win = position_args(last_from, first, last, window)
    # The chunk kernels' workgroups past key/value head `nkv` do nothing; one such column is
    # added when the grid would otherwise sit on the dispatch-size penalty of `padded_groups`.
    gx = padded_groups(nkv * nchunks, wg) == nkv * nchunks ? Int(nkv) : nkv + 1
    if isone(nchunks)
        check_workgroup_memory("attention_head_kernel!", 4 * (2wg + wg ÷ W * Int(hd)), backend)
        attention_head_kernel!(backend, wg)(
            out, q, cache_data(kcache), cache_data(vcache), cache_block_format(kcache), cache_block_format(vcache), scratch, lastp, win, Val(Int(hd)), Val(Int(nh)), Val(Int(nkv)), Val(Int(ns)), Val(ATTN_CHUNK),
            Val(wg), Val(W), Val(Int(hd) ÷ W), Val(wg ÷ W * Int(hd)), backend; ndrange = wg * nh
        )
    elseif isone(tokens) && block_token_attention(kcache, vcache, hd, G) && mma_attention(backend, W, G, (q, kcache, vcache))
        check_workgroup_memory("attention_block_token_kernel!", block_token_bytes(Int(hd), G, wg), backend)
        kern = attention_block_token_kernel!(backend, (wg, 1))
        args = (
            scratch, q, cache_data(kcache), cache_data(vcache), cache_block_format(kcache), cache_block_format(vcache), lastp, win, 1,
            Val(Int(hd)), Val(Int(nh)), Val(Int(nkv)), Val(Int(ns)), Val(wg), backend,
        )
        # `groups`, else `tune_attention!`'s choice for this shape, else the kernel's occupancy.
        total = !isnothing(groups) ? Int(groups) : tuned_groups(backend, Int(hd), Int(nh), Int(nkv), Int(ns), Int(window), kcache, vcache, 1)
        isnothing(total) && (total = prod(resident_groups(kern, args, wg)))
        nsplits = clamp(total ÷ nkv, 1, cld(last - first + 1, wg))
        gxs = padded_groups(nkv * nsplits, wg) == nkv * nsplits ? Int(nkv) : nkv + 1
        kern(Base.setindex(args, nsplits, 9)...; ndrange = (wg * gxs, nsplits))
        combine_attention!(out, scratch, nsplits, hd, nh, 1, wg, W, backend)
    elseif mma_attention(backend, W, G, (q, kcache, vcache))
        tg = mma_tokens(Int(tokens), G)
        kern, args = attention_mma_setup(backend, scratch, q, kcache, vcache, lastp, win, hd, nh, nkv, ns, wg, tg)
        # `groups`, else `tune_attention!`'s choice for this shape and `tg`, else the kernel's
        # occupancy (`resident_groups`).
        total = !isnothing(groups) ? Int(groups) : tuned_groups(backend, Int(hd), Int(nh), Int(nkv), Int(ns), Int(window), kcache, vcache, tg)
        isnothing(total) && (total = prod(resident_groups(kern, args, wg)))
        nsplits = attention_splits(nchunks, nkv, total)
        ngx = cld(Int(tokens), tg) * Int(nkv)
        gxs = padded_groups(ngx * nsplits, wg) == ngx * nsplits ? ngx : ngx + 1
        kern(Base.setindex(Base.setindex(Base.setindex(args, nsplits, 9), Int(tokens), 10), Int(qstride), 11)...; ndrange = (wg * gxs, nsplits))
        combine_attention!(out, scratch, nsplits, hd, nh, tokens, wg, W, backend)
    else
        check_workgroup_memory("attention_chunk_kernel!", 4 * (G * Int(hd) + G * ATTN_CHUNK + 2 * Int(nh) + wg), backend)
        attention_chunk_kernel!(backend, (wg, 1))(
            scratch, q, cache_data(kcache), cache_data(vcache), cache_block_format(kcache), cache_block_format(vcache), lastp, win, nchunks,
            Val(Int(hd)), Val(Int(nh)), Val(Int(nkv)), Val(Int(ns)), Val(ATTN_CHUNK), Val(wg), Val(W), Val(Int(hd) ÷ W), Val(G * Int(hd)), Val(G * ATTN_CHUNK), backend;
            ndrange = (wg * gx, nchunks)
        )
        combine_attention!(out, scratch, nchunks, hd, nh, 1, wg, W, backend)
    end
    return out
end

# --- Attention of a chunk of positions ------------------------------------------------------

# `v` from the lane whose index differs from this one's in the bits of `mask`, within a
# wavefront: a backend with `mma_tile` defines it, and one with `has_lane_xor` does.
function lane_xor end
# Whether `backend` defines `lane_xor` for kernels that need no `mma_tile`.
has_lane_xor(backend) = has_mma_tile(backend)
# The same with the mask known when compiling, which a backend may exchange faster.
@inline lane_xor(v, ::Val{M}, backend) where {M} = lane_xor(v, M, backend)

# `w`, unchanged, but available only once every value of the tuple `s` is computed; a backend
# defines it to keep the compiler from scheduling the use of `w` earlier.
@inline order_after(w, s, backend) = w

# `c` plus the dot product of the 4 bytes of `a` with the 4 signed bytes of `b`, the bytes of
# `a` read as unsigned (`dot4_us`) or signed (`dot4_ss`). A backend with a 4-byte dot
# instruction defines its own.
@inline dot4_us(a::UInt32, b::UInt32, c::Int32, backend) = dot4_bytes(a, b, c, false)
@inline dot4_ss(a::UInt32, b::UInt32, c::Int32, backend) = dot4_bytes(a, b, c, true)
@inline function dot4_bytes(a, b, c, signed_a)
    for k in 0:3
        x = (a >> (8k)) % UInt8
        y = reinterpret(Int8, (b >> (8k)) % UInt8)
        c += (signed_a ? Int32(reinterpret(Int8, x)) : Int32(x)) * Int32(y)
    end
    return c
end

# Query row `gr` (0-based) of a key/value head: token `gr ÷ G`, query head `kvh * G + gr % G`.
@inline chunk_row(gr, G, kvh) = (gr ÷ G, kvh * G + gr % G)

# A lane's 8 values of query row `gr` (the token clamped to `T - 1`), dimensions `d .+ (1:8)`:
# one 16-byte load when `aligned` (`R`, `qo` and `d` multiples of 8, `y` 16-byte aligned).
@inline function chunk_query8(y, R, qo, gr, G, kvh, T, HD, d, ::Val{aligned}) where {aligned}
    t, h = chunk_row(gr, G, kvh)
    i0 = min(t, T - 1) * R + qo + h * HD + d
    return aligned ? vload8(y, i0) : load8(y, i0)
end

# This lane's query fragments of row `gr`, dimension tiles `d0 ÷ 16 .+ (0:NO-1)`, as their `P`
# parts: read once for all of the row's keys.
@inline chunk_queries(y, R, qo, gr, G, kvh, T, half, d0, ::Val{HD}, ::Val{NO}, ::Val{AL}, ::Val{P}) where {HD, NO, AL, P} =
    ntuple(i -> tile_parts(chunk_query8(y, R, qo, gr, G, kvh, T, HD, d0 + 16 * (i - 1) + 8 * half, Val(AL)), Val(P)), Val(NO))

# Scores of 16 keys (rows; this lane's key `kb`) against 16 query rows (columns; this lane's
# fragments `qf`, from dimension `d0`): `mma_tile` over the fragments' tiles in order.
@inline chunk_scores(qf, kcache, kfmt, kb, kvh, half, d0, ::Val{HD}, ::Val{NKV}, ::Val{NS}, ::Val{P}, backend) where {HD, NKV, NS, P} =
    scores_from(zero8(), qf, kcache, kfmt, ((kb % NS) * NKV + kvh) * HD + d0 + 8 * half, Val(P), backend)
@inline scores_from(s, ::Tuple{}, kcache, kfmt, kb0, ::Val, backend) = s
@inline scores_from(s, qf::Tuple, kcache, kfmt, kb0, ::Val{P}, backend) where {P} =
    scores_from(mma_parts_sum(tile_parts(cache_load8(kcache, kfmt, kb0), Val(P)), first(qf), s, backend), Base.tail(qf), kcache, kfmt, kb0 + 16, Val(P), backend)

# The scores of the `KT` key tiles from `kb`, this lane's key `r` of each clamped to `kmax`
# (tiles past `kmax` are zero; the mask removes them).
@inline function chunk_scores_tiles(qf, kcache, kfmt, kb, kmax, r, half, kvh, d0, ::Val{HD}, ::Val{NKV}, ::Val{NS}, ::Val{P}, ::Val{KT}, backend) where {HD, NKV, NS, P, KT}
    return ntuple(Val(KT)) do i
        kbi = kb + 16 * (i - 1)
        kbi <= kmax ? chunk_scores(qf, kcache, kfmt, min(kbi + r, kmax), kvh, half, d0, Val(HD), Val(NKV), Val(NS), Val(P), backend) : zero8()
    end
end

# A lane's partial scores of a step, `8 * KT` values, written to `sx` from `base` and added
# from another wavefront's at `ob`. A recursion over the tuple: `foreach` over closures is
# left as a call when this is the first kernel a process compiles, which costs the kernel 30%
# at head size 512.
@inline put_partials!(sx, base, ::Tuple{}) = nothing
@inline function put_partials!(sx, base, ss::Tuple)
    t = first(ss)
    Base.Cartesian.@nexprs 8 k -> sx[base + k] = t[k]
    return put_partials!(sx, base + 8, Base.tail(ss))
end
@inline add_partials(ss::NTuple{KT}, sx, ob) where {KT} = ntuple(i -> ntuple(k -> ss[i][k] + sx[ob + (i - 1) * 8 + k], Val(8)), Val(KT))

# Scores of keys `k0 .+ (0:7)` outside `lo:hi` set to -Inf; the same for `KT` tiles from `k0`.
@inline chunk_mask(s, k0, lo, hi) = ntuple(k -> lo <= k0 + k - 1 <= hi ? s[k] : -Inf32, Val(8))
@inline chunk_mask_tiles(ss::NTuple{KT}, k0, lo, hi) where {KT} = ntuple(i -> chunk_mask(ss[i], k0 + 16 * (i - 1), lo, hi), Val(KT))
# The weights `exp(s - mn)` of the tiles' scores (zero when `mn` is -Inf: no key yet).
@inline chunk_weights(ss::NTuple{KT}, mn) where {KT} = ntuple(i -> map(v -> mn == -Inf32 ? 0.0f0 : exp(v - mn), ss[i]), Val(KT))
@inline scale_tiles(o::NTuple{NO}, a) where {NO} = ntuple(j -> map(u -> u * a, o[j]), Val(NO))

# The values of positions `kb .+ (0:15)` (clamped to `kmax`) in dimension tile `dt`, as
# `mma_tile`'s second input: straight from memory with `tile_load8` when `TR` (the lane
# addresses row `8 * half + lane % 8` at column `8 * ((lane ÷ 8) % 2)`), else each lane reads
# 8 dimensions of one position with one load and the wavefront turns the tile through its own
# `16 × 17` part of local memory, from `tb`. A wavefront's local-memory operations complete in
# order, so no barrier is needed.
@inline function chunk_values8(vcache, vfmt, kb, kmax, kvh, dt, lane, tile, tb, ::Val{HD}, ::Val{NKV}, ::Val{NS}, ::Val{TR}, backend) where {HD, NKV, NS, TR}
    half = lane ÷ 16
    if TR
        return tile_load8(vcache, ((min(kb + 8 * half + lane % 8, kmax) % NS) * NKV + kvh) * HD + dt * 16 + 8 * ((lane ÷ 8) % 2), backend)
    else
        return values8_staged(tile, tb, vcache, vfmt, kb, kmax, NS, NKV, kvh, HD, dt * 16, lane % 16, half)
    end
end
@inline function values8_staged(tile, tb, vcache, vfmt, kb, kmax, NS, NKV, kvh, HD, d0, r, half)
    v = cache_load8(vcache, vfmt, ((min(kb + r, kmax) % NS) * NKV + kvh) * HD + d0 + 8 * half)
    for k in 1:8
        tile[tb + (8 * half + k - 1) * 17 + r + 1] = Float32(v[k])
    end
    return ntuple(k -> tile[tb + r * 17 + 8 * half + k], Val(8))
end

# The output tiles `o` (dimension tiles `NO * ds .+ (0:NO-1)` of the lane's query row) plus
# the weights `p` of 16 keys from `kb` times their values, accumulated by `mma_tile`.
@inline function chunk_pv(o::NTuple{NO}, p, vcache, vfmt, kb, kmax, kvh, ds, lane, tile, tb, ::Val{HD}, ::Val{NKV}, ::Val{NS}, ::Val{P}, ::Val{TR}, backend) where {NO, HD, NKV, NS, P, TR}
    pp = tile_parts(p, Val(P))
    return ntuple(Val(NO)) do j
        v = chunk_values8(vcache, vfmt, kb, kmax, kvh, ds * NO + j - 1, lane, tile, tb, Val(HD), Val(NKV), Val(NS), Val(TR), backend)
        mma_parts_sum(tile_parts(v, Val(P)), pp, o[j], backend)
    end
end
# The same over the key tiles from `kb` whose weights are `ps`, skipping those past `kmax`.
@inline chunk_pv_tiles(o, ::Tuple{}, vcache, vfmt, kb, kmax, kvh, ds, lane, tile, tb, vhd, vnkv, vns, vp, vtr, backend) = o
@inline function chunk_pv_tiles(o, ps::Tuple, vcache, vfmt, kb, kmax, kvh, ds, lane, tile, tb, vhd, vnkv, vns, vp, vtr, backend)
    kb <= kmax && (o = chunk_pv(o, first(ps), vcache, vfmt, kb, kmax, kvh, ds, lane, tile, tb, vhd, vnkv, vns, vp, vtr, backend))
    return chunk_pv_tiles(o, Base.tail(ps), vcache, vfmt, kb + 16, kmax, kvh, ds, lane, tile, tb, vhd, vnkv, vns, vp, vtr, backend)
end

# Where `acc` keeps the maximum of token `tr`, head `h`, for the wavefront of dimension split
# `ds` (each wavefront of a row keeps its own copy); its sum is `T * NH * DS` further on.
@inline chunk_mz(T, tr, h, ds, ::Val{NH}, ::Val{HD}, ::Val{DS}) where {NH, HD, DS} = T * NH * HD + (tr * NH + h) * DS + ds

# A lane's output tiles `o` with maximum `m` and sum `z` over some keys, merged with those
# `acc` holds from `base` (the maximum at `mzi + 1`, the sum `zoff` further on): to `dst`
# normalized when `LAST`, else back to `acc` with the merged maximum and sum. The two lanes of
# a row read the maximum and sum before either writes them: they are one wavefront's.
@inline function merge_tiles!(dst, acc, base, mzi, zoff, o::NTuple{NO}, m, z, half, ::Val{LAST}) where {NO, LAST}
    mo, zo = acc[mzi + 1], acc[mzi + 1 + zoff]
    mn = max(mo, m)
    ao = mo == -Inf32 ? 0.0f0 : exp(mo - mn)
    an = m == -Inf32 ? 0.0f0 : exp(m - mn)
    zn = zo * ao + z * an
    s = LAST ? 1.0f0 / zn : 1.0f0
    foreach(ntuple(identity, Val(NO))) do j
        foreach(ntuple(identity, Val(8))) do k
            i = base + 16 * (j - 1) + k
            dst[i] = (acc[i] * ao + o[j][k] * an) * s
        end
    end
    if !LAST && iszero(half)
        acc[mzi + 1] = mn
        acc[mzi + 1 + zoff] = zn
    end
    return nothing
end

# `o` scaled by `zi`, to `out` from `base`: tile `j` at `16 * (j - 1)`.
@inline function store_tiles!(out, base, o::NTuple{NO}, zi) where {NO}
    foreach(ntuple(identity, Val(NO))) do j
        foreach(ntuple(identity, Val(8))) do k
            out[base + 16 * (j - 1) + k] = o[j][k] * zi
        end
    end
    return nothing
end

# Each wavefront takes 16 query rows of key/value head `kvh` (see `chunk_row`) and the
# dimension split `ds` of `DS` (`HD ÷ 16 ÷ DS` output tiles); a workgroup of `NWV` wavefronts
# holds `NWV ÷ DS` row groups. Token `t` is at position `p0 + t` and attends
# `first_position(p0 + t, window):(p0 + t)` in the caches. The wavefront goes through those
# keys `KT` tiles of 16 at a time: scores (keys × query rows, a lane holding 8 keys of one
# row, the lane `xor 16` the other 8) over its own dimensions, the `DS` partial sums of a row
# group added through `sx`; masked; an online softmax per row that rescales the running output
# by `exp(m_old - m_new)`; then the weights (already in the layout of `mma_tile`'s second
# input) times the values. With `DS > 1` the key loop, which holds the barriers, is the same
# for every wavefront of the workgroup: it runs over the keys of all the workgroup's rows,
# a row's mask removing the keys past its own. `sx` holds two steps' partial sums, written
# in turn, so one barrier per step orders the writes before the reads.
#
# A launch takes only the keys in `klo:khi` (`klo` a multiple of `16 * KT`, or the first key).
# With `ACC`, a row's maximum, sum and unnormalized output over those keys are merged after
# the key loop into those `acc` holds (`chunk_acc_length`, from `chunk_acc_init!` before the
# first launch), and with `LAST` the merged output is written to `out` instead of `acc`.
# Every launch starts its rows afresh, so that the key loop is the same as without `ACC`:
# carrying `acc`'s values into it takes registers through it.
@kernel function chunk_attention_kernel!(
        out, acc, y, R, qo, kcache, vcache, kfmt, vfmt, p0, window, klo, khi, ::Val{HD}, ::Val{NH}, ::Val{NKV}, ::Val{NS}, ::Val{DS}, ::Val{NWV}, ::Val{KT}, ::Val{AL}, ::Val{P}, ::Val{TR},
        ::Val{ACC}, ::Val{LAST}, backend
    ) where {HD, NH, NKV, NS, DS, NWV, KT, AL, P, TR, ACC, LAST}
    li = @index(Local, Linear)
    gk, gq = @index(Group, NTuple)
    kvh = gk - 1
    G = NH ÷ NKV
    T = length(out) ÷ (NH * HD)
    NO = HD ÷ 16 ÷ DS
    RG = NWV ÷ DS
    wave, lane = divrem(li - 1, 32)
    rg, ds = divrem(wave, DS)
    r = lane % 16
    half = lane ÷ 16
    row0 = ((gq - 1) * RG + rg) * 16
    tile = @localmem Float32 (TR ? 1 : NWV * 16 * 17,)
    sx = @localmem Float32 (DS > 1 ? 2 * NWV * 32 * 8 * KT : 1,)
    rlo = DS > 1 ? (gq - 1) * RG * 16 : row0
    rhi = rlo + (DS > 1 ? RG : 1) * 16 - 1
    t_lo = rlo ÷ G
    if t_lo < T
        t_hi = min(T - 1, rhi ÷ G)
        kmax = min(p0 + t_hi, khi)
        tr, h = chunk_row(row0 + r, G, kvh)
        plast = p0 + min(tr, T - 1)
        pfirst = first_position(plast, window)
        m = -Inf32
        z = 0.0f0
        o = zeros8(Val(NO))
        # Key tiles start at multiples of 16 positions, so a row sums the same tiles in the same
        # order wherever the chunk starts; tiles before its window are masked entirely and
        # change nothing.
        kb = max(first_position(p0 + t_lo, window) ÷ 16 * 16, klo)
        qf = chunk_queries(y, R, qo, row0 + r, G, kvh, T, half, ds * NO * 16, Val(HD), Val(NO), Val(AL), Val(P))
        par = 0
        while kb <= kmax
            ss = chunk_scores_tiles(qf, kcache, kfmt, kb, kmax, r, half, kvh, ds * NO * 16, Val(HD), Val(NKV), Val(NS), Val(P), Val(KT), backend)
            if DS > 1
                put_partials!(sx, (par * NWV + wave) * 32 * 8 * KT + lane * 8 * KT, ss)
                @synchronize
                for d in 0:(DS - 1)
                    if d != ds
                        ss = add_partials(ss, sx, (par * NWV + rg * DS + d) * 32 * 8 * KT + lane * 8 * KT)
                    end
                end
                par = 1 - par
            end
            ss = chunk_mask_tiles(ss, kb + 8 * half, pfirst, min(plast, kmax))
            mx = maximum(maximum, ss)
            mn = max(m, max(mx, lane_xor(mx, 16, backend)))
            a = mn == -Inf32 ? 1.0f0 : exp(m - mn)
            ps = chunk_weights(ss, mn)
            zs = sum(sum, ps)
            z = z * a + zs + lane_xor(zs, 16, backend)
            m = mn
            o = chunk_pv_tiles(scale_tiles(o, a), ps, vcache, vfmt, kb, kmax, kvh, ds, lane, tile, wave * 16 * 17, Val(HD), Val(NKV), Val(NS), Val(P), Val(TR), backend)
            kb += 16 * KT
        end
        if tr < T
            base = tr * NH * HD + h * HD + ds * NO * 16 + 8 * half
            if ACC
                merge_tiles!(LAST ? out : acc, acc, base, chunk_mz(T, tr, h, ds, Val(NH), Val(HD), Val(DS)), T * NH * DS, o, m, z, half, Val(LAST))
            else
                store_tiles!(out, base, o, 1.0f0 / z)
            end
        end
    end
end

# How many wavefronts take a head of `hd` dimensions in `chunk_attention_kernel!`: each keeps
# at most 16 output tiles (256 dimensions). `nothing` when 4 are not enough.
function chunk_split(hd)
    i = findfirst(d -> iszero((hd ÷ 16) % d) && hd ÷ 16 ÷ d <= 16, (1, 2, 4))
    return isnothing(i) ? nothing : (1, 2, 4)[i]
end

"Values `chunk_attention!` keeps per query row between launches over parts of the keys: `hd` outputs, and the maximum and sum of each wavefront of the row."
chunk_acc_length(T::Integer, nh::Integer, hd::Integer) = T * nh * (hd + 2 * something(chunk_split(hd), 1))

# `acc` as before any keys: outputs and sums zero, maximums -Inf.
function chunk_acc_init!(acc, T, nh, hd)
    DS = chunk_split(hd)
    fill!(view(acc, 1:(T * nh * hd)), 0.0f0)
    fill!(view(acc, (T * nh * hd + 1):(T * nh * (hd + DS))), -Inf32)
    fill!(view(acc, (T * nh * (hd + DS) + 1):(T * nh * (hd + 2DS))), 0.0f0)
    return acc
end

"Positions of block caches that `chunk_attention!` turns into `Float16` per launch, when given staging buffers."
const STAGE_POSITIONS = 4096

# Positions `lo .+ (0:n8 ÷ (W ÷ 8) - 1)` of `src` (`W` values per slot, position `p` in slot
# `p % ns`; floats or blocks of `fmt`) as `Float16` to slot `p % S` of `dst`, 8 values per
# thread.
@kernel function stage_rows_kernel!(dst, src, fmt, lo, n8, ns, ::Val{S}, ::Val{W}) where {S, W}
    i = @index(Global, Linear) - 1
    if i < n8
        j, c = divrem(i, W ÷ 8)
        p = lo + j
        v = cache_load8(src, fmt, (p % ns) * W + 8 * c)
        d = (p % S) * W + 8 * c
        for k in 1:8
            dst[d + k] = Float16(v[k])
        end
    end
end

# Positions `lo:hi` of `cache` (`hd × nkv` per slot) into the `S`-slot `Float16` ring `dst`.
function stage_rows!(dst, cache, lo, hi, hd, nkv, S)
    W = hd * nkv
    n8 = (hi - lo + 1) * (W ÷ 8)
    stage_rows_kernel!(get_backend(dst), 256)(dst, cache_data(cache), cache_block_format(cache), Int(lo), n8, cache_length(cache) ÷ W, Val(S), Val(W); ndrange = n8)
    return dst
end

"""
    chunk_attention!(out, y, R, qo, kcache, vcache, p0, hd, nh, nkv; window = 0, parts = 2, staging = nothing) -> out

Attention for `T` consecutive positions `p0 .+ (0:T-1)` at once, `T = length(out) ÷ (hd *
nh)`: token `t`'s queries are `nh` heads of `hd` values after `y[t * R + qo]` (normalized,
rotated and scaled, as `attn_heads!` leaves them), and it attends `first_position(p0 + t,
window):(p0 + t)` in the caches (`hd × nkv × ns`, position `p` in slot `p % ns`; floats or
[`BlockRows`](@ref), read as the values `dequantize_kv_row!` gives), which
must already hold every one of those positions: a sliding ring of `ns` slots holds them for
`T <= ns - window + 1`. `out[t * hd * nh .+ (1:hd*nh)]` gets token `t`'s heads. Needs a
backend with `mma_tile` and 32-lane wavefronts, and `hd` a multiple of 16 of at most 1024.
The tile multiplies take `parts` `Float16` parts of the queries, keys, weights and values
(1 or 2, as `matmul!`'s `parts`).

With `staging`, a named tuple of device vectors `k` and `v` (`Float16`, `S` positions of
`hd * nkv` values or more, `S` taken as a multiple of 32) and `acc` (`Float32`, at least
`chunk_acc_length(T, nh, hd)`), `parts = 1` and a cache of blocks, the keys go `S` positions
at a time: both caches' values there are turned into `Float16` in `k` and `v` and attended as
`Float16` caches, and the ranges' results are merged. One part takes each value as its
`Float16` rounding either way; the weights are rounded against their range's maximum. On the
R9700, 512 tokens at 130000 positions with q4_0 caches take 32 ms this way (`S` = 4096)
against 114 read directly, and 29 with `Float16` caches of the same values.
"""
function chunk_attention!(
        out::DenseVec{Float32}, y::DenseVec{Float32}, R::Integer, qo::Integer, kcache::KVRows, vcache::KVRows,
        p0::Integer, hd::Integer, nh::Integer, nkv::Integer; window::Integer = 0, parts::Integer = 2, staging = nothing,
    )
    parts in (1, 2) || throw(ArgumentError(lazy"parts must be 1 or 2, got $parts"))
    check_cache_rows(kcache, hd)
    check_cache_rows(vcache, hd)
    T, rem = divrem(length(out), hd * nh)
    iszero(rem) || throw(DimensionMismatch(lazy"out has $(length(out)) values, not a whole number of tokens of hd * nh = $(hd * nh)"))
    length(y) >= (T - 1) * R + qo + hd * nh || throw(DimensionMismatch(lazy"y has $(length(y)) values, too few for $T tokens of R = $R"))
    iszero(hd % 16) || throw(ArgumentError(lazy"head size $hd is not a multiple of 16"))
    DS = chunk_split(hd)
    isnothing(DS) && throw(ArgumentError(lazy"head size $hd does not split into at most 4 parts of at most 256 dimensions"))
    iszero(nh % nkv) || throw(ArgumentError(lazy"$nh query heads do not divide into $nkv key/value heads"))
    ns, crem = divrem(cache_length(kcache), hd * nkv)
    cache_length(vcache) == cache_length(kcache) && ns > 0 && iszero(crem) || throw(DimensionMismatch(lazy"caches must be equal positive multiples of hd * nkv = $(hd * nkv)"))
    p0 >= 0 || throw(ArgumentError(lazy"p0 = $p0 is negative"))
    reach = iszero(window) ? p0 + T : min(p0 + T, window + T - 1)
    reach <= ns || throw(ArgumentError(lazy"a ring of $ns slots cannot hold the $reach positions $T tokens from $p0 attend (window $window)"))
    backend = get_backend(out)
    has_mma_tile(backend) && default_reduction_width(backend) == 32 ||
        throw(ArgumentError(lazy"chunk_attention! needs mma_tile and 32-lane wavefronts, which $backend does not provide"))
    iszero(T) && return out
    G = nh ÷ nkv
    # Queries are read 8 values at a time with one 16-byte load where their layout allows.
    aligned = iszero(R % 8) && iszero(qo % 8) && iszero(UInt(pointer(y)) % 16)
    tr = has_tile_load(backend) && vcache isa AbstractVector{Float16}
    # A workgroup is one row group when its wavefronts exchange scores, else four; those that
    # exchange take two key tiles per step, which halves the barriers (on the R9700 at hd 512,
    # 512 tokens at 130k positions: 97 ms, against 105 with one tile and 125 with four
    # wavefronts; at hd 256 one tile is fastest).
    NWV = isone(DS) ? 4 : DS
    KT = isone(DS) ? 1 : 2
    # The kernel's `tile` (without tile loads) and `sx`.
    check_workgroup_memory("chunk_attention_kernel!", 4 * (NWV * 16 * 17 + (DS > 1 ? 2 * NWV * 32 * 8 * KT : 1)), backend)
    launch(acc, kc, vc, kfmt, vfmt, NS, tr, klo, khi, merge, last) = chunk_attention_kernel!(backend, (32 * NWV, 1))(
        out, acc, y, Int(R), Int(qo), kc, vc, kfmt, vfmt, Int(p0), Int(window), Int(klo), Int(khi),
        Val(Int(hd)), Val(Int(nh)), Val(Int(nkv)), Val(NS), Val(DS), Val(NWV), Val(KT), Val(aligned), Val(Int(parts)), Val(tr), Val(merge), Val(last), backend;
        ndrange = (32 * NWV * nkv, cld(cld(T * G, 16), NWV ÷ DS)),
    )
    blocks = !isnothing(cache_block_format(kcache)) || !isnothing(cache_block_format(vcache))
    if isnothing(staging) || parts != 1 || !blocks
        launch(out, cache_data(kcache), cache_data(vcache), cache_block_format(kcache), cache_block_format(vcache), ns, tr, 0, typemax(Int), false, true)
        return out
    end
    S = min(length(staging.k), length(staging.v)) ÷ (hd * nkv) ÷ 32 * 32
    S > 0 || throw(DimensionMismatch(lazy"staging k and v must hold at least 32 * hd * nkv = $(32 * hd * nkv) values, got $(length(staging.k)) and $(length(staging.v))"))
    length(staging.acc) >= chunk_acc_length(T, nh, hd) ||
        throw(DimensionMismatch(lazy"staging acc holds $(length(staging.acc)) values, $T tokens need $(chunk_acc_length(T, nh, hd))"))
    # Ranges that start at multiples of `S` (and of `16 * KT`): a range's positions take
    # distinct slots of the rings, and the kernel steps through the same key tiles as in one
    # launch.
    kfirst, klast = first_position(p0, window) ÷ 16 * 16, p0 + T - 1
    ranges = (kfirst ÷ S * S):S:klast
    merge = length(ranges) > 1
    merge && chunk_acc_init!(staging.acc, T, nh, hd)
    for lo in ranges
        a, b = max(lo, kfirst), min(lo + S - 1, klast)
        stage_rows!(staging.k, kcache, a, b, hd, nkv, S)
        stage_rows!(staging.v, vcache, a, b, hd, nkv, S)
        launch(staging.acc, staging.k, staging.v, nothing, nothing, S, has_tile_load(backend), a, b, merge, b == klast)
    end
    return out
end

# --- Recurrent mixers: causal convolution and the gated delta rule -------------------------

@inline sigmoid(x) = 1.0f0 / (1.0f0 + exp(-x))
@inline silu(x) = x * sigmoid(x)
@inline silu_glu(g, u) = silu(g) * u

# `a[r + 1, t + 1] *= sigmoid(y[off + r + 1, t + 1])` over the `total = n * T` values of `a` (`n` rows), `y`'s columns
# holding `R` values. Threads past `total` pad the grid and do nothing.
@kernel function sigmoid_gate_kernel!(a, y, n, R, off, total)
    i = @index(Global, Linear) - 1
    if i < total
        t, r = divrem(i, n)
        a[i + 1] *= sigmoid(y[t * R + off + r + 1])
    end
end

"""
    sigmoid_gate!(a, y, n, R, off, T)

Multiply the `n × T` values of `a` (column-major, the first `n * T` elements) by `sigmoid` of rows
`off + 1:off + n` of the `T` columns of `R` values in `y`. A broadcast over the same values launches one lane per
value, which at 4096 rows and 16 columns is a multiple of 65536 lanes; this grid goes through `padded_groups`.
"""
function sigmoid_gate!(a, y, n, R, off, T)
    total = n * T
    0 <= off && off + n <= R || throw(ArgumentError(lazy"gate rows $(off + 1):$(off + n) are not within a column of $R"))
    length(a) >= total || throw(DimensionMismatch(lazy"a has $(length(a)) values, the gate covers $total"))
    length(y) >= R * T || throw(DimensionMismatch(lazy"y has $(length(y)) values, $T columns of $R need $(R * T)"))
    iszero(total) && return a
    wg = 256
    sigmoid_gate_kernel!(get_backend(a), wg)(a, y, n, R, off, total; ndrange = wg * padded_groups(cld(total, wg), wg))
    return a
end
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
function conv_step!(y::DenseVec{Float32}, x::DenseVec{Float32}, state::DenseVec{Float32}, w::DenseVec{Float32}, kw::Integer, act)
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
function l2norm!(y::DenseVec{Float32}, x::DenseVec{Float32}, eps::Real, n::Integer)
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
        o::DenseVec{Float32}, state::DenseVec{Float32}, q::DenseVec{Float32}, k::DenseVec{Float32}, v::DenseVec{Float32},
        alpha::DenseVec{Float32}, beta::DenseVec{Float32}, dt_bias::DenseVec{Float32}, a::DenseVec{Float32},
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
    check_workgroup_memory("delta_step_kernel!", 4 * (2 * Int(dk) + jb * ic), backend)
    delta_step_kernel!(backend, jb * ic)(
        o, state, q, k, v, alpha, beta, dt_bias, a, Val(Int(nk)), Val(Int(nv)), Val(Int(dk)), Val(Int(dv)), Val(jb), Val(ic);
        ndrange = jb * ic * nv * (dv ÷ jb)
    )
    return o
end

# The input of channel `c` at position `p` of the chunk: from `x`, or for `p < 0` from the
# state's rows (oldest first, row `KW - 1 + p` for position `p`).
@inline conv_input(x, state, p, c, ldx, C, KW) = p < 0 ? state[(KW - 1 + p) * C + c] : x[p * ldx + c]

# Lane `(t, c)` takes channel `c` at position `t`: every position's inputs are known, so the
# positions need no order. The sums are formed as in `conv_step_kernel!`.
@kernel function conv_chunk_kernel!(yqk, yv, x, state, w, act, T, ldx, ::Val{C}, ::Val{CQK}, ::Val{KW}) where {C, CQK, KW}
    g = @index(Global, Linear) - 1
    t, c0 = divrem(g, C)
    c = c0 + 1
    if t < T
        acc = 0.0f0
        for j in 1:(KW - 1)
            acc = muladd(conv_input(x, state, t - KW + j, c, ldx, C, KW), w[(c - 1) * KW + j], acc)
        end
        acc = muladd(x[t * ldx + c], w[c * KW], acc)
        if c <= CQK
            yqk[t * CQK + c] = act(acc)
        else
            yv[t * (C - CQK) + c - CQK] = act(acc)
        end
    end
end

# After `conv_chunk_kernel!`: each channel's state becomes its last `KW - 1` inputs; before
# that, slot `j < nsave` of `trail` receives the state after the first `j` positions.
@kernel function conv_state_kernel!(state, x, T, ldx, ::Val{C}, ::Val{KW}, trail, nsave) where {C, KW}
    c = @index(Global, Linear)
    if c <= C
        for j in 0:(nsave - 1), r in 1:(KW - 1)
            trail[(j * (KW - 1) + r - 1) * C + c] = conv_input(x, state, j - KW + r, c, ldx, C, KW)
        end
        last = ntuple(r -> conv_input(x, state, T - KW + r, c, ldx, C, KW), Val(KW - 1))
        for r in 1:(KW - 1)
            state[(r - 1) * C + c] = last[r]
        end
    end
end

"""
    conv_chunk!(yqk, yv, x, state, w, kw, act, T; ldx, nqk) -> yqk

`conv_step!` over `T` positions in order: position `t`'s `C` channels are
`x[t * ldx .+ (1:C)]` (`C = length(state) ÷ (kw - 1)`); its outputs' first `nqk` channels
go to `yqk[t * nqk .+ (1:nqk)]` and the rest to `yv[t * (C - nqk) .+ (1:(C - nqk))]`.
`state` then holds the last `kw - 1` positions' inputs. With `trail` (`length(state)` values per
slot), slot `j` receives the state after the first `j` positions, for each of its first
`min(T, slots)` slots.
"""
function conv_chunk!(
        yqk::DenseVec{Float32}, yv::DenseVec{Float32}, x::DenseVec{Float32}, state::DenseVec{Float32}, w::DenseVec{Float32},
        kw::Integer, act, T::Integer; ldx::Integer, nqk::Integer, trail::DenseVec{Float32} = state,
    )
    kw >= 2 || throw(ArgumentError(lazy"convolution width $kw must be at least 2"))
    C, rem = divrem(length(state), kw - 1)
    iszero(rem) && length(w) == kw * C && 0 <= nqk <= C && ldx >= C ||
        throw(DimensionMismatch(lazy"state of $(length(state)), w of $(length(w)), nqk = $nqk and ldx = $ldx do not fit $C channels of width $kw"))
    length(x) >= (T - 1) * ldx + C && length(yqk) >= T * nqk && length(yv) >= T * (C - nqk) ||
        throw(DimensionMismatch(lazy"x, yqk or yv is too short for $T positions"))
    backend = get_backend(x)
    conv_chunk_kernel!(backend, 256)(yqk, yv, x, state, w, act, Int(T), Int(ldx), Val(Int(C)), Val(Int(nqk)), Val(Int(kw)); ndrange = C * T)
    nsave = trail === state ? 0 : min(Int(T), length(trail) ÷ length(state))
    conv_state_kernel!(backend, 256)(state, x, Int(T), Int(ldx), Val(Int(C)), Val(Int(kw)), trail, nsave; ndrange = C)
    return yqk
end

# A workgroup takes `JB` value columns of head `h`, `IC` adjacent lanes per column, each lane
# holding `DK ÷ IC` of its column's rows of state (rows `lane`, `lane + IC`, ...) in registers
# from the chunk's first position to its last. Each position's decay and `sigmoid(beta)` come
# ready from `delta_gates_kernel!`; a lane reads its rows of the position's queries and keys
# straight from device memory, and the partial dot products of a column's lanes meet by lane
# exchanges. No lane waits on a barrier.
@inline scale_state(s::NTuple{N}, c) where {N} = ntuple(i -> s[i] * c, Val(N))
@inline update_state(s::NTuple{N}, k::NTuple{N}, d) where {N} = ntuple(i -> muladd(k[i], d, s[i]), Val(N))
# A sum of halves: a chain of `log2(N)` additions rather than `N`.
@inline pairwise_sum(t::Tuple{Any}) = t[1]
@inline function pairwise_sum(t::NTuple{N}) where {N}
    h = N ÷ 2
    return pairwise_sum(ntuple(i -> t[i], Val(h))) + pairwise_sum(ntuple(i -> t[h + i], Val(N - h)))
end
# The sum of the products of `s` and `x` as a chain of `muladd`s, which the backend may fuse.
# Generated: a recursion over `Base.tail` stops folding past 32 elements and leaves IR quadratic
# in the length, which GPUCompiler cannot compile in reasonable time.
@inline fma_dot(acc, ::Tuple{}, ::Tuple{}) = acc
@generated function fma_dot(acc, s::NTuple{N, Any}, x::NTuple{N, Any}) where {N}
    body = [:(acc = muladd(s[$i], x[$i], acc)) for i in 1:N]
    return Expr(:block, Expr(:meta, :inline), body..., :acc)
end
# Unchecked: the reads are `R` values `stride` apart from a base inside the arrays, whose
# lengths `delta_chunk!` checks against the positions, heads and rows it covers.
@inline rows_at(x, off, ::Val{N}) where {N} = ntuple(i -> @inbounds(x[off + i]), Val(N))
@inline rows_strided(x, base, ::Val{S}, ::Val{R}) where {S, R} = ntuple(r -> @inbounds(x[base + (r - 1) * S]), Val(R))
@inline function store_strided!(x, base, s::NTuple{R}, ::Val{S}) where {R, S}
    ntuple(r -> (@inbounds(x[base + (r - 1) * S] = s[r]); nothing), Val(R))
    return nothing
end
# The sum over `IC` adjacent lanes (a power of two), exchanging over masks 1, 2, ..., `IC ÷ 2`.
@inline xor_sum(v, ::Val{1}, backend) = v
@inline function xor_sum(v, ::Val{IC}, backend) where {IC}
    s = xor_sum(v, Val(IC ÷ 2), backend)
    return s + lane_xor(s, Val(IC ÷ 2), backend)
end

# `gates[(t * NV + h) + 1]` is position `t`'s decay of head `h`, `gates[T * NV + t * NV + h + 1]` its `sigmoid(beta)`.
@kernel function delta_gates_kernel!(gates, y, ldy, ao, bo, dt_bias, a, T, ::Val{NV}) where {NV}
    g = @index(Global, Linear) - 1
    if g < T * NV
        t, h = divrem(g, NV)
        yt = t * ldy + h + 1
        gates[g + 1] = exp(softplus(y[yt + ao] + dt_bias[h + 1]) * a[h + 1])
        gates[T * NV + g + 1] = sigmoid(y[yt + bo])
    end
end

@kernel function delta_chunk_kernel!(
        o, state, trail, nsave, qk, v, gates, T, ::Val{NK}, ::Val{NV}, ::Val{DK}, ::Val{DV}, ::Val{JB}, ::Val{IC}, ::Val{TR}, backend
    ) where {NK, NV, DK, DV, JB, IC, TR}
    li = @index(Local, Linear)
    g = @index(Group, Linear) - 1
    h, jb = divrem(g, DV ÷ JB)
    jl, lane = divrem(li - 1, IC)
    j = jb * JB + jl + 1
    sb = h * DK * DV + j + lane * DV
    qb = (h % NK) * DK + lane
    s = rows_strided(state, sb, Val(IC * DV), Val(DK ÷ IC))
    for t in 0:(T - 1)
        TR && t < nsave && store_strided!(trail, sb + t * NV * DK * DV, s, Val(IC * DV))
        gb = t * NV + h + 1
        qo = t * 2NK * DK + qb + 1
        k = rows_strided(qk, qo + NK * DK, Val(IC), Val(DK ÷ IC))
        q = rows_strided(qk, qo, Val(IC), Val(DK ÷ IC))
        s = scale_state(s, gates[gb])
        sk = xor_sum(fma_dot(0.0f0, s, k), Val(IC), backend)
        d = (v[t * NV * DV + h * DV + j] - sk) * gates[T * NV + gb]
        s = update_state(s, k, d)
        acc = xor_sum(fma_dot(0.0f0, s, q), Val(IC), backend)
        if iszero(lane)
            o[t * NV * DV + h * DV + j] = acc / sqrt(Float32(DK))
        end
    end
    store_strided!(state, sb, s, Val(IC * DV))
end

"""
    delta_chunk!(o, state, qk, v, y, T, ldy, ao, bo, dt_bias, a, nk, nv, dk, dv) -> o

`delta_step!` over `T` positions in order. With `trail` (`length(state)` values per slot), slot `j`
receives the state after the first `j` positions, for each of its first `min(T, slots)` slots.
Position `t` reads its queries and keys from
`qk[t * 2nk * dk .+ (1:2nk * dk)]` (queries first), its values from `v[t * nv * dv .+ (1:nv * dv)]`,
and its per-head `alpha` and `beta` from `y[t * ldy + ao .+ (1:nv)]` and `y[t * ldy + bo .+ (1:nv)]`;
its output goes to `o[t * nv * dv .+ (1:nv * dv)]`. `gates`, a device vector of `2nv * T` values, holds the
converted `alpha` and `beta` (without it each call allocates one). On a backend without lane exchanges
(`has_lane_xor`) it runs `delta_step!` once per position.
"""
function delta_chunk!(
        o::DenseVec{Float32}, state::DenseVec{Float32}, qk::DenseVec{Float32}, v::DenseVec{Float32}, y::DenseVec{Float32},
        T::Integer, ldy::Integer, ao::Integer, bo::Integer, dt_bias::DenseVec{Float32}, a::DenseVec{Float32},
        nk::Integer, nv::Integer, dk::Integer, dv::Integer; trail::DenseVec{Float32} = state,
        gates::Union{Nothing, DenseVec{Float32}} = nothing,
    )
    iszero(nv % nk) || throw(ArgumentError(lazy"$nv value heads do not share $nk key heads evenly"))
    length(qk) >= T * 2nk * dk && length(v) >= T * nv * dv && length(o) >= T * nv * dv ||
        throw(DimensionMismatch(lazy"qk, v or o is too short for $T positions"))
    length(y) >= (T - 1) * ldy + max(ao, bo) + nv || throw(DimensionMismatch(lazy"y is too short for $T positions"))
    length(state) == nv * dk * dv || throw(DimensionMismatch(lazy"state needs $nv × $dk × $dv values, has $(length(state))"))
    length(dt_bias) == length(a) == nv || throw(DimensionMismatch(lazy"dt_bias and a need $nv values"))
    isnothing(gates) || length(gates) >= 2nv * T || throw(DimensionMismatch(lazy"gates has $(length(gates)) values, $T positions of $nv heads need $(2nv * T)"))
    backend = get_backend(o)
    nsave = trail === state ? 0 : min(Int(T), length(trail) ÷ length(state))
    W = default_reduction_width(backend)
    # Lanes per column: 16 rows of state each, as many as a wavefront holds; up to 256 lanes.
    ic = min(W, nextpow(2, cld(dk, 16)))
    jb = gcd(dv, 256 ÷ ic)
    if !has_lane_xor(backend) || !iszero(dk % ic) || !iszero(jb * ic % W)
        nq, nvd = nk * dk, nv * dv
        for t in 0:(T - 1)
            t < nsave && copyto!(trail, t * length(state) + 1, state, 1, length(state))
            yt(off) = view(y, (t * ldy + off + 1):(t * ldy + off + nv))
            delta_step!(
                view(o, (t * nvd + 1):((t + 1) * nvd)), state, view(qk, (2t * nq + 1):((2t + 1) * nq)), view(qk, ((2t + 1) * nq + 1):((2t + 2) * nq)),
                view(v, (t * nvd + 1):((t + 1) * nvd)), yt(ao), yt(bo), dt_bias, a, nk, nv, dk, dv,
            )
        end
        return o
    end
    g = isnothing(gates) ? similar(o, 2nv * T) : gates
    delta_gates_kernel!(backend, 256)(g, y, Int(ldy), Int(ao), Int(bo), dt_bias, a, Int(T), Val(Int(nv)); ndrange = nv * T)
    delta_chunk_kernel!(backend, jb * ic)(
        o, state, trail, nsave, qk, v, g, Int(T), Val(Int(nk)), Val(Int(nv)), Val(Int(dk)), Val(Int(dv)), Val(jb), Val(ic), Val(nsave > 0), backend;
        ndrange = nv * dv * ic
    )
    return o
end
