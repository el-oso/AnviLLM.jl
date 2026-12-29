# Running error bounds of one product of a weight with `T` columns, on the paths `dflash_product!` takes. Each bound is a host
# walk of the route's kernel in its own order of operations (the kernel's index helpers give the chunk, lane and pass
# layouts), carrying for every value the exact Float64 counterpart `z` and a bound `e` on the computed value's distance from it
# (Higham §3.3): each `Float32` rounding of a result adds `u32 (|a| + |b| + 2e)` for operands `a` and `b` of the rounded
# operation (so terms that cancel count by magnitude), and each loss on the inputs enters where the input does.
# `few_ref.jl`'s `few_bound` is the bound of `:few`. The `:tile` bound follows `mm_kernel!` on a backend with `mma_tile`,
# assuming of the tile multiply what `few_ref.jl` does (at most `4 u32 (|C| + Σ |a b|)` per multiply), and CUDA's
# `packed_matmul!` (`tile_rule`).
# Needs `AnviLLM`, `LinearAlgebra` and `Random` loaded by the includer.

include(joinpath(@__DIR__, "few_ref.jl"))
const A = AnviLLM

const U32 = FEW_U
const U16SQ = FEW_U16SQ
const U16 = 2.0^-11
const SUBNORMAL = 2.0^-25
# The relative loss of `silu_glu(x, u) = x * (1 / (1 + exp(-x))) * u` formed in `Float32`, from the OpenCL full-profile
# single-precision limits (1 ulp at most `2 u32` of the result): `exp` 3 ulp (6 u32; the sum `1 + exp` passes it on
# relative to itself), the sum u32, the division 2.5 ulp (5 u32), the two products u32 each; 14 roundings of u32 at
# most, `γ(14)`.
const GLU_LOSS = 14 * U32 / (1 - 14 * U32)
# CUDA's tensor-core multiply (`mma16816` of AnviLLMCUDAExt) rounds its sums toward zero, a unit of 2^-23 (checked by
# the "CUDA's tensor-core tile product" item): 16 products, exact in Float32, and C added within γ_17 of that unit.
const TC_U = 2.0^-23
const TC_GAMMA = 17 * TC_U / (1 - 17 * TC_U)

# A computed value's exact counterpart and a bound on their distance: arrays of the output's shape.
rnd(operands, e) = e .+ U32 .* (operands .+ 2 .* e)
function addb((za, ea), (zb, eb))
    e = ea .+ eb
    return za .+ zb, rnd(abs.(za) .+ abs.(zb), e)
end
# `c` times a value, `c` exact in `Float32`.
mulb(c, (z, e)) = (c .* z, rnd(abs.(c .* z), abs.(c) .* e))

"""
    weight_tables(w::QWeight; rows = 1:w.M) -> NamedTuple

The weights of rows `rows` (1-based) of `w` as the `matvec_cols!` and `matvec!` kernels decode them, read through the
kernels' own chunk helpers (`chunk_at`, `chunk_fetch`, `group_word`, `gather_byte`): `length(rows) × K` arrays, indexed by
the row's place in `rows` and position along `K`, of the raw value `Q`, its sub-group's `SC` and `MN`, its chunk's `D` and
`DM`, the value `W = α Q + β` and the loss `Wd` of forming it in `Float32` (`u32 (|α Q| + |β|)`); and for each chunk `lane`
of a row (0-based) the positions `ks[lane + 1]` it covers, in the order a lane multiplies them. `M` is `length(rows)` and
`Mw` the weight's row count, which the kernels' schedules depend on. Only the rows' data is copied from the device.
"""
function weight_tables(w; rows = 1:w.M)
    fmt, K, Mw, M = w.fmt, w.K, w.M, length(rows)
    all(r -> 1 <= r <= Mw, rows) || throw(ArgumentError("rows $rows outside 1:$Mw"))
    NSB = K ÷ A.block_elems(fmt)
    # A row is `NSB` blocks, contiguous in `w.data` (`chunk_at`).
    stride = NSB * A.block_stride(fmt)
    span(a, b) = Array(view(w.data, ((a - 1) * stride + 1):(b * stride)))
    data = rows isa AbstractUnitRange ? span(first(rows), last(rows)) : reduce(vcat, (span(r, r) for r in rows))
    L = A.chunks_per_block(fmt) * NSB
    rule = A.value_rule(fmt)
    nsub, nwp, epw, xs = A.nsubgroups(fmt), A.words_per_subgroup(fmt), A.elems_per_word(fmt), A.subgroup_xstride(fmt)
    T = () -> zeros(M, K)
    Q, SC, MN, D, DM, W, Wd = T(), T(), T(), T(), T(), T(), T()
    seen = zeros(Int, M, K)
    ks = [Int[] for _ in 1:L]
    for r in 0:(M - 1), lane in 0:(L - 1)
        base, j, xbase = A.chunk_at(fmt, 0, r, M, NSB, 0, 0, lane)
        (d, dmin), scmn, words = A.chunk_fetch(fmt, data, base, j)
        for s in 0:(nsub - 1)
            sc, mn = scmn[s + 1]
            α, β = A.value_affine(rule, d, dmin, sc, mn)
            for wi in 0:(nwp - 1), b in 0:(epw - 1)
                k = xbase + s * xs + wi * epw + b + 1
                q = A.raw_value(rule, A.gather_byte(fmt, A.group_word(fmt, words, s, wi), s, b))
                Q[r + 1, k], SC[r + 1, k], MN[r + 1, k], D[r + 1, k], DM[r + 1, k] = q, sc, mn, d, dmin
                W[r + 1, k] = Float64(α) * Float64(q) + Float64(β)
                Wd[r + 1, k] = U32 * (abs(Float64(α) * Float64(q)) + abs(Float64(β)))
                seen[r + 1, k] += 1
                r == 0 && push!(ks[lane + 1], k)
            end
        end
    end
    all(isone, seen) || error("the chunk walk does not cover every weight once")
    return (; Q, SC, MN, D, DM, W, Wd, ks, L, nsub, gs = nwp * epw, rule, fmt, K, M, Mw)
end

"""
    product_bound(route, tb, dec, backend, xv; parts = 2) -> e

A bound on the distance of the device's `Float32` product `W * xv` on `route` from the Float64 product, with exactly `xv`
(`K × T`) as the activations. `tb` is `weight_tables` of the weight; `dec` its `q4k_decode` (Q4_K) or `BF16Rows` (BF16) for `:few`; `parts` the
`Float16` parts the tile product (`matmul!`) takes. `:tile8` is the int8 product (`int8_bound`).
"""
function product_bound(route, tb, dec, backend, xv; parts = 2)
    (; fmt, K, M, Mw) = tb
    T = size(xv, 2)
    route === :tile8 && return int8_bound(tb, xv; splits = int8_splits(backend, tb, T))
    if route === :few
        return last(few_bound(A.FEW_VARIANT, dec, Float32.(xv))) .+ U32 .* abs.(tb.W * xv)
    elseif route === :cols
        e = zeros(M, T)
        for t0 in 0:A.COLS_MAX:(T - 1)
            nc = min(A.COLS_MAX, T - t0)
            cols = (t0 + 1):(t0 + nc)
            e[:, cols] = cols_bound(tb, A.cols_schedule(fmt, K, Mw, nc, backend), xv[:, cols])
        end
        return e
    elseif tile_products(backend)
        return tile_bound(tb, xv; backend, parts, cols = T)
    elseif A.has_chunk_matmul(backend)
        throw(ArgumentError("no bound for `packed_matmul!` of $(nameof(typeof(backend)))"))
    end
    # `matmul!` without `mma_tile` runs `launch_mv_id!` with the columns as slots.
    return gather_bound(tb, A.mv_schedule(fmt, K, Mw, T, backend), xv)
end

"""
    perturbed_bound(route, tb, backend, X, E; parts = 2) -> e

A bound on the distance of the device's `Float32` product on `route` from the Float64 product `W * X` when the
activations it multiplies are any within `E` of `X` (both `K × T`): the route's rounding bound for those activations
plus `|W| E`. The tile multiplies take `E` into `tile_bound`. Every other route's bound grows with the magnitudes of
its operands and partial sums, so the bound of all its terms taken positive (the weights' decoded parts at their
magnitudes, the minimum's term added rather than subtracted) and the activations at `|X| + E` bounds that of any
activations within `E` of `X`. `:few` has no such bound. `:tile8` is `int8_bound` with `E`.
"""
function perturbed_bound(route, tb, backend, X, E; parts = 2)
    route === :few && throw(ArgumentError("no bound for a :few product of activations known only within a bound"))
    size(E) == size(X) || throw(DimensionMismatch("E is $(size(E)), X $(size(X))"))
    route === :tile8 && return int8_bound(tb, X; E, splits = int8_splits(backend, tb, size(X, 2)))
    spread = abs.(tb.W) * E
    if route !== :cols && tile_products(backend)
        return tile_bound(tb, X; backend, parts, E, cols = size(X, 2)) .+ spread
    end
    mags = merge(tb, (; W = abs.(tb.W), Q = abs.(tb.Q), SC = abs.(tb.SC), MN = abs.(tb.MN), D = abs.(tb.D), DM = .-abs.(tb.DM)))
    return product_bound(route, mags, nothing, backend, abs.(X) .+ E; parts) .+ spread
end

# The sums of the lanes of one row segment after the kernel's reduction: `tree_reduce!`'s halving tree over the
# `Lphys` lanes of each of `SK` segments, then `combine_segments!`'s left-to-right sum of the segments.
function reduce_lanes(lanes, Lphys, SK)
    segs = map(0:(SK - 1)) do seg
        v = lanes[(seg * Lphys + 1):((seg + 1) * Lphys)]
        o = Lphys ÷ 2
        while o >= 1
            for p in 1:o
                v[p] = addb(v[p], v[p + o])
            end
            o ÷= 2
        end
        first(v)
    end
    return foldl(addb, segs)
end

# `chunk_sums(acc, lane)` is a lane's pair after the chunk `lane`; lane `P` of the `Lphys * SK` takes chunks
# `P, P + Lphys * SK, ...` below `L`, from zero.
function row_bound(chunk_sums, zero_pair, L, Lphys, SK)
    lanes = map(0:(Lphys * SK - 1)) do P
        acc = zero_pair
        for lane in P:(Lphys * SK):(L - 1)
            acc = chunk_sums(acc, lane)
        end
        acc
    end
    return last(reduce_lanes(lanes, Lphys, SK))
end

# `mv_cols!`: per chunk, each value `α q + β` (formed in `Float32`, loss `Wd`) times the activation, added to the lane's
# sum, or with `sums_apart` to the chunk's own sum that is then added to the lane's.
function cols_bound(tb, sched, X)
    (; M) = tb
    T = size(X, 2)
    z0 = (zeros(M, T), zeros(M, T))
    apart = A.sums_apart(tb.fmt)
    function chunk(acc, lane)
        part = apart ? z0 : acc
        for k in tb.ks[lane + 1]
            xk = X[k:k, :]
            p = tb.W[:, k] .* xk
            part = addb(part, (p, rnd(abs.(p), tb.Wd[:, k] .* abs.(xk))))
        end
        return apart ? addb(acc, part) : part
    end
    return row_bound(chunk, z0, sched.L, sched.Lphys, sched.SK)
end

# `mv_id!` with `row_dot`'s chunk arithmetic: per sub-group the dot of raw values with the activations and the sum of the
# activations, scaled and summed over the chunk's sub-groups, then combined with the chunk's scales into the lane's sum.
function gather_bound(tb, sched, X)
    (; M, rule, gs) = tb
    T = size(X, 2)
    z0 = (zeros(M, T), zeros(M, T))
    affine = rule isa A.AffineMin
    function chunk(acc, lane)
        ks = tb.ks[lane + 1]
        sc_dot, mn_xs = z0, z0
        for s in 0:(tb.nsub - 1)
            sub = ks[(s * gs + 1):((s + 1) * gs)]
            dot, xsum = z0, z0
            for k in sub
                xk = X[k:k, :] .* ones(M)
                dot = addb(dot, mulb(tb.Q[:, k], (xk, zeros(M, T))))
                xsum = addb(xsum, (xk, zeros(M, T)))
            end
            sc_dot = addb(sc_dot, mulb(tb.SC[:, sub[1]], dot))
            affine && (mn_xs = addb(mn_xs, mulb(tb.MN[:, sub[1]], xsum)))
        end
        d, dmin = tb.D[:, ks[1]], tb.DM[:, ks[1]]
        part = mulb(d, sc_dot)
        affine && (part = addb(part, mulb(-dmin, mn_xs)))
        return addb(acc, part)
    end
    return row_bound(chunk, z0, sched.L, sched.Lphys, sched.SK)
end

# Whether `:tile` products on `backend` have a bound here: `mm_kernel!` with `mma_tile`, or CUDA's `packed_matmul!`.
tile_products(backend) = A.mma_products(backend) || nameof(typeof(backend)) === :CUDABackend

# The tile multiply of `backend` for a product of `T` columns of `tb`'s weight with `P` parts: the coefficient `c` of
# its bound `c (|C| + Σ |a b|)` per multiply, whether a pass reads its slices of 16 values in 32-value windows, and the
# number of splits of the passes. CUDA's `packed_matmul!` (`tc_kernel!`): `TC_GAMMA`, windows, and `tc_shape`'s split.
function tile_rule(backend, tb, T, P)
    nameof(typeof(backend)) === :CUDABackend || return (; c = 4 * U32, windows = false, splits = 1)
    ext = Base.get_extension(A, :AnviLLMCUDAExt)
    S = last(ext.tc_shape(A.mm_packed_length(tb.fmt, tb.K, P), tb.Mw, T, P, A.multiprocessor_count(backend)))
    return (; c = TC_GAMMA, windows = true, splits = S)
end

# The packed values (0-based, within a pass) of slice `s` of 16: in order, or with `windows` the two slices of each
# 32-value window `w` taking values 8t .. 8t + 3 and 8t + 4 .. 8t + 7 of it (t = 0..3).
function slice_values(s, windows)
    windows || return (16s):(16s + 15)
    w, h = divrem(s, 2)
    return [32w + 8t + 4h + i for t in 0:3 for i in 0:3]
end

# The tile product of `backend` (`tile_products`) with `parts` `Float16` parts. The activations and the weights (formed
# in `Float32`) enter as one `Float16` (`parts = 1`, losing at most `u16 = 2^-11` of the value and `2^-25`) or as
# `hi + lo` (`parts = 2`, losing at most `u16²` and `2^-25` each, with the product of the `lo` parts left out). The
# values of a pass (`mm_kp(parts)` positions in `mm_kpos`'s order) are multiplied 16 at a time (`slice_values`) by the
# tile multiplies (1 with one part, 3 with two), each adding at most `tile_rule`'s `c (|C| + Σ |a b|)`; the pass's sum
# starts from zero, and the passes are added in order in `Float32`: with `S` splits, those of each split
# (`cld(NP, S)` passes) from zero and then the splits' sums in order. `cols` is the product's column count, on which
# the split depends. With `E` (`K × T`), the bound of a product of activations within `E` of `X` (each partial sum then
# within `|W| E` of its value for `X`); with `E` zero, of the activations `X` themselves.
function tile_bound(tb, X; backend, cols, parts = 2, E = zero(X))
    (; fmt, K, M) = tb
    T = size(X, 2)
    P = parts
    P in (1, 2) || throw(ArgumentError("parts must be 1 or 2, got $P"))
    size(E) == size(X) || throw(DimensionMismatch("E is $(size(E)), X $(size(X))"))
    KP = A.mm_kp(P)
    nch = A.mm_chunks(fmt, K)
    KT = A.mm_packed_length(fmt, K, P)
    NP = KT ÷ KP
    tail = cld(nch * A.mm_chunk_values(fmt) % KP, 16)
    nmul = count(((i, j),) -> i + j <= P + 1, Iterators.product(1:P, 1:P))
    rule = tile_rule(backend, tb, cols, P)
    rule.windows && isodd(tail) && throw(ArgumentError("a last pass of $tail slices has no window layout"))
    NPS = cld(NP, rule.splits)
    absW, absX = abs.(tb.W), abs.(X) .+ E
    rep = P == 1 ? U16 : U16SQ
    δW = tb.Wd .+ rep .* absW .+ SUBNORMAL
    δX = rep .* absX .+ SUBNORMAL
    inputs = δW * absX .+ absW * δX .+ δW * δX .+ (P == 2 ? U16SQ .* (absW * absX) : 0.0)
    acc = (zeros(M, T), zeros(M, T))
    eacc = zeros(M, T)
    total, etotal = nothing, zeros(M, T)
    for p in 0:(NP - 1)
        z, e, ez = zeros(M, T), zeros(M, T), zeros(M, T)
        nslices = p == NP - 1 && !iszero(tail) ? tail : KP ÷ 16
        for s in 0:(nslices - 1)
            ks = Int[]
            for u in slice_values(s, rule.windows)
                k, valid = A.mm_kpos(fmt, u, p, nch, KP)
                valid && push!(ks, k + 1)
            end
            isempty(ks) && continue
            zs = tb.W[:, ks] * X[ks, :]
            S = (absW[:, ks] .+ δW[:, ks]) * (absX[ks, :] .+ δX[ks, :])
            # Each multiply takes the sum before the slice, which cancellation can leave as large as `|z| + S`.
            for _ in 1:nmul
                e = e .+ rule.c .* (abs.(z) .+ ez .+ e .+ S)
            end
            z = z .+ zs
            ez = ez .+ absW[:, ks] * E[ks, :]
        end
        # The sum of the passes rounds operands up to `|W| E` larger than those of `X`.
        acc = addb(acc, (z, e .+ U32 .* (eacc .+ ez)))
        eacc = eacc .+ ez
        # The end of a split: its sum is the first, or added to the earlier splits' (rounding operands up to `|W| E`
        # larger than those of `X`).
        if rule.splits > 1 && ((p + 1) % NPS == 0 || p == NP - 1)
            total = isnothing(total) ? acc : addb(total, (first(acc), last(acc) .+ U32 .* (etotal .+ eacc)))
            etotal = etotal .+ eacc
            acc, eacc = (zeros(M, T), zeros(M, T)), zeros(M, T)
        end
    end
    return last(rule.splits > 1 ? total : acc) .+ inputs
end

# The int8 tile product: activations rounded per block of 32 to 8 bits (`few_round`), exact integer sums per scale group
# of the weight, each scaled and added in `Float32`.

# Half the spacing of the `Float32` subnormals: the most a rounded `fma` below `floatmin` is from its exact value.
const SUBNORMAL32 = 2.0^-150
const FLOATMIN32 = Float64(floatmin(Float32))

# The factors of `tb`'s weight as the int8 product takes them, `M × K` each, and the size `G` of a scale group:
# `W = α q + β`, with `α` and `β` constant over each `G` values along `K` and `q` an integer of at most 8 bits. Q4_K: `α = d sc`, `β = -dmin m`, `q` in
# 0:15; Q6_K: `α = d sc`, `q - 32` in -32:31; Q8_0: `α = d`, `q` in -128:127. The products of the scales are exact in
# `Float32` (a `Float16` times at most 8 bits).
function int8_factors(tb)
    (; rule, fmt) = tb
    fmt isa Union{A.Q4KFormat, A.Q6KFormat, A.Q8_0Format} || throw(ArgumentError("no int8 product of a $(nameof(typeof(fmt))) weight"))
    α = tb.D .* tb.SC
    β = rule isa A.AffineMin ? .-(tb.DM .* tb.MN) : zero(α)
    q = rule isa A.Offset ? tb.Q .- 32 : tb.Q
    G = fmt isa A.Q6KFormat ? 16 : 32
    all(v -> all(==(first(v)), v), (view(f, r, k:(k + G - 1)) for f in (α, β), r in axes(α, 1), k in 1:G:tb.K)) ||
        error("a scale group of $G values with more than one scale")
    return α, β, q, G
end

"""
    int8_delta(xa) -> δ

A bound on `|x - dx xq|` for each activation, given a bound `xa` (`K × T`) on its magnitude, for `few_round`'s rounding
of a block of 32 with largest magnitude `amax`: `dx = fl(amax / 127)`, `xq = round(fl(x fl(1 / dx)))`.

With `u = 2^-24`: `fl(x fl(1 / dx))` is within `(2u + u²) |x / dx| <= 127 (2u + u²) / (1 - u) < 255 u` of `x / dx`,
so it is below 127.5 in magnitude, and rounding it to an integer adds at most 1/2. So `|x - dx xq| <= dx (1/2 + 255 u)`
with `dx <= (amax / 127) (1 + u)`. A block with `fl(amax / 127) < floatmin` becomes zeros: its activations are below
`127 floatmin` and lose themselves. `xa` bounds the block's `amax` but does not say which case the block is in, so `δ`
is the larger of the two.
"""
function int8_delta(xa)
    Base.require_one_based_indexing(xa)
    K, T = size(xa)
    δ = similar(xa)
    for b in 0:(K ÷ 32 - 1), t in 1:T
        ks = (32b + 1):(32b + 32)
        amax = maximum(view(xa, ks, t))
        δ[ks, t] .= max(amax / 127 * (1 + U32) * (0.5 + 255 * U32), min(amax, 127 * FLOATMIN32))
    end
    return δ
end

"""
    int8_arith(tb, X; splits = 1, E = zero(X)) -> e

A bound on the distance of the int8 product's result from the Float64 product `W x̃` of the rounded activations
`x̃ = dx xq` it multiplies, for activations within `E` of `X` (`K × T`): the `Float32` arithmetic alone, in the kernel's
order.

Per block of 32 in order along `K`, per scale group, with `S = Σ q xq` the group's integer sum:
`acc = fma(α, fl(dx F(S)), acc)`, and for a weight with a minimum then `acc = fma(β, sx, acc)` with
`sx = fl(dx Σ xq)` formed by the pack. `fl(dx F(S))` and `sx` are each within `u32` of their value (both at least
`floatmin` or zero, as `dx` is), and each `fma` rounds once: at most `u32 |r| + 2^-150` for its exact result `r`, and
nothing when its product is zero. The sums are not restarted per pass of 128. With `splits` splits of the passes
(`cld(NP, splits)` passes each), the sums of each split start from zero and the splits' sums are added in order.

Magnitudes are bounded from the factors separately (`|α| Σ |q| |x̃|` and `|β| Σ |x̃|`, which cancel inside `W`), with
`|x̃| <= |X| + E + δ` (`int8_delta`), and a partial sum for `x̃` is within `|W| (δ + E)` of that for `X`.

Lemma (the integer sums are exact for every `K`). Each tile multiply starts its `Int32` sums from the conversion bias
`0x4B400000 = 1262485504` and covers one scale group, so `|S| <= 32 · 128 · 127 = 520192` (Q8_0; 60960 for Q4_K, 65024
for Q6_K) whatever `K` is: the biased sum stays within `Int32` and within the `2^22` on either side of the bias where
its bits, read as a `Float32`, are `12582912 + S` exactly.
"""
function int8_arith(tb, X; splits = 1, E = zero(X))
    Base.require_one_based_indexing(X, E)
    (; K, M) = tb
    T = size(X, 2)
    size(E) == size(X) || throw(DimensionMismatch("E is $(size(E)), X $(size(X))"))
    K % 32 == 0 || throw(ArgumentError("the int8 product takes K in blocks of 32, got $K"))
    α, β, q, gs = int8_factors(tb)
    affine = tb.rule isa A.AffineMin
    xa = abs.(X) .+ E
    δ = int8_delta(xa)
    xm, spread = xa .+ δ, δ .+ E
    absW = abs.(tb.W)
    NP = cld(K, 128)
    NPS = cld(NP, splits)
    # A rounded `fma` of a product of magnitude at most `m`, one factor already within `u32` of its value, into a sum
    # whose exact value is at most `r`.
    fmab(e, m, r) = (e1 = e .+ U32 .* m; e1 .+ ifelse.(iszero.(m), 0.0, U32 .* (r .+ e1) .+ SUBNORMAL32))
    z, e, ez = zeros(M, T), zeros(M, T), zeros(M, T)
    total = nothing
    for p in 0:(NP - 1)
        for b in (4p):min(4p + 3, K ÷ 32 - 1)
            ks = (32b + 1):(32b + 32)
            for g in 0:(32 ÷ gs - 1)
                kg = ks[(g * gs + 1):((g + 1) * gs)]
                a = abs.(α[:, first(kg)]) .* (abs.(q[:, kg]) * xm[kg, :])
                if affine
                    # The sum after the scale's `fma` and before the minimum's.
                    e = fmab(e, a, abs.(z) .+ ez .+ a)
                else
                    z, ez = z .+ tb.W[:, kg] * X[kg, :], ez .+ absW[:, kg] * spread[kg, :]
                    e = fmab(e, a, abs.(z) .+ ez)
                end
            end
            if affine
                z, ez = z .+ tb.W[:, ks] * X[ks, :], ez .+ absW[:, ks] * spread[ks, :]
                e = fmab(e, abs.(β[:, first(ks)]) .* sum(xm[ks, :]; dims = 1), abs.(z) .+ ez)
            end
        end
        if splits > 1 && ((p + 1) % NPS == 0 || p == NP - 1)
            if isnothing(total)
                total = (z, e, ez)
            else
                zt, ezt, et = total[1] .+ z, total[3] .+ ez, total[2] .+ e
                total = (zt, et .+ U32 .* (abs.(zt) .+ ezt .+ et), ezt)
            end
            z, e, ez = zeros(M, T), zeros(M, T), zeros(M, T)
        end
    end
    return splits > 1 ? total[2] : e
end

"""
    int8_bound(tb, X; splits = 1, E = zero(X)) -> e

A bound on the distance of the int8 product from the Float64 product `W X`, for activations within `E` of `X`
(`K × T`): `int8_arith` plus `|W| (δ + E)`, the rounding of the activations to 8 bits (`int8_delta`) and their distance
from `X`.
"""
function int8_bound(tb, X; splits = 1, E = zero(X))
    xa = abs.(X) .+ E
    return int8_arith(tb, X; splits, E) .+ abs.(tb.W) * (int8_delta(xa) .+ E)
end

# The splits of the passes of the int8 product of `cols` columns of `tb`'s weight on `backend` (CUDA's `tc8_split`).
function int8_splits(backend, tb, cols)
    ext = Base.get_extension(A, :AnviLLMCUDAExt)
    return ext.tc8_split(A.mm_packed_length(tb.fmt, tb.K, 1), tb.Mw, cols, A.multiprocessor_count(backend))
end

"""
    int8_emulate(tb, x::AbstractMatrix{Float32}; splits = 1) -> (y, x̃)

The int8 product of `tb`'s weight with the columns of `x` (`K × T`) as the kernel computes it, in `Float32` on the
host and in the kernel's order (`int8_arith`), and the rounded activations `x̃ = dx xq` in Float64.
"""
function int8_emulate(tb, x::AbstractMatrix{Float32}; splits = 1)
    (; K, M) = tb
    Base.require_one_based_indexing(x)
    T = size(x, 2)
    size(x, 1) == K || throw(DimensionMismatch("x has $(size(x, 1)) rows, the weight K = $K"))
    α, β, q, gs = int8_factors(tb)
    α, β, q = Float32.(α), Float32.(β), Int.(q)
    affine = tb.rule isa A.AffineMin
    NB = K ÷ 32
    dx, sx, xq = zeros(Float32, NB, T), zeros(Float32, NB, T), zeros(Int, K, T)
    for t in 1:T, b in 0:(NB - 1)
        d, v = A.few_round(ntuple(k -> x[32b + k, t], Val(32)))
        dx[b + 1, t], sx[b + 1, t] = d, d * Float32(sum(v))
        xq[(32b + 1):(32b + 32), t] .= v
    end
    NP = cld(K, 128)
    NPS = cld(NP, splits)
    y = zeros(Float32, M, T)
    for t in 1:T, r in 1:M
        sums = map(0:(splits - 1)) do s
            acc = 0.0f0
            for p in (s * NPS):(min(NP, (s + 1) * NPS) - 1), b in (4p):min(4p + 3, NB - 1)
                for g in 0:(32 ÷ gs - 1)
                    kg = (32b + g * gs + 1):(32b + (g + 1) * gs)
                    S = sum(q[r, k] * xq[k, t] for k in kg)
                    abs(S) < 2^22 || error("the integer sum $S of a scale group is outside the bias conversion's range")
                    acc = fma(α[r, first(kg)], dx[b + 1, t] * Float32(S), acc)
                end
                affine && (acc = fma(β[r, 32b + 1], sx[b + 1, t], acc))
            end
            acc
        end
        y[r, t] = foldl(+, sums)
    end
    return y, Float64.(repeat(dx; inner = (32, 1))) .* xq
end

# Checks of products as `dflash_product!` runs them inside a caller, launch layout and activation pair included.

silu64(g) = g / (1 + exp(-g))

# Q4_K rows `rows` of `w` as `q4k_decode` gives them.
function q4k_rows(w, rows)
    n = (w.K ÷ 256) * 36
    return q4k_decode(reduce(vcat, (Array(view(w.data, ((r - 1) * n + 1):(r * n))) for r in rows)), eachindex(rows), w.K)
end

# The bound of the route a product took, for the rows `rows` of `w` (`tb` their `weight_tables`) and the activations `X`
# (`K × T`, Float64).
function route_bound(route, tb, w, rows, X, parts)
    if route === :few
        dec = w.fmt isa A.Q4KFormat ? q4k_rows(w, rows) : w.fmt isa A.BF16Format ? BF16Rows(tb.W) : error("a $(nameof(typeof(w.fmt))) product on :few")
        return product_bound(route, tb, dec, A.get_backend(w.data), X)
    elseif route === :cols || route === :tile || route === :tile8
        return product_bound(route, tb, nothing, A.get_backend(w.data), X; parts)
    end
    throw(ArgumentError("no bound for route :$route"))
end

"""
    product_record(idx, y, w, x, T, route, pair, ldy, yoff, parts) -> NamedTuple

Host copies of one `dflash_product!`'s output (every value up to its last column's last row), weight (left on the
device), activations and launch layout, for `product_check`. `pair` must be `nothing` or have `silu_glu` as its function.
"""
function product_record(idx, y, w, x, T, route, pair, ldy, yoff, parts)
    K, M = w.K, w.M
    isnothing(pair) || pair[2] === A.silu_glu || error("no activation bound for the pair function $(pair[2])")
    u = isnothing(pair) ? nothing : Array(view(pair[1], 1:(K * T)))
    return (; idx, w, x = Array(view(x, 1:(K * T))), u, y = Array(view(y, 1:((T - 1) * ldy + yoff + M))), T, route, ldy, yoff, parts)
end

"""
    product_check(rec; nrows = 16) -> ratio

The largest `|y - y64| / bound` of a `product_record` over `nrows` rows drawn with seed `rec.idx` (all rows when fewer),
with `y` read at the record's `ldy` and `yoff`, `y64` the Float64 product of the exactly dequantized rows and `bound`
that of the route the product took. The gated product's activations are the exact `silu_glu` of its `Float32` inputs,
with `GLU_LOSS` per activation of forming it in `Float32` added to the bound.
"""
function product_check(rec; nrows = 16)
    (; idx, w, T, route, ldy, yoff, parts) = rec
    K, M = w.K, w.M
    rows = M <= nrows ? collect(1:M) : sort(randperm(Xoshiro(idx), M)[1:nrows])
    tb = weight_tables(w; rows)
    x = reshape(Float64.(rec.x), K, T)
    X = isnothing(rec.u) ? x : silu64.(x) .* reshape(Float64.(rec.u), K, T)
    bound = route_bound(route, tb, w, rows, X, parts)
    isnothing(rec.u) || (bound = bound .+ abs.(tb.W) * (GLU_LOSS .* abs.(X)))
    yd = [Float64(rec.y[(t - 1) * ldy + yoff + r]) for r in rows, t in 1:T]
    return maximum(abs.(yd .- tb.W * X) ./ bound)
end

# The text of `dflash_product!` in src/quant/few.jl, and the expression of that text with `hook(y, w, x, T, route, pair,
# ldy, yoff, parts)` (the last four as `Int`) called before its final `return y`.
function product_texts(hook)
    path = joinpath(pkgdir(A), "src", "quant", "few.jl")
    defs = collect(eachmatch(r"^function dflash_product!\(.*?^end$"ms, read(path, String)))
    length(defs) == 1 || error("$path holds $(length(defs)) texts `function dflash_product!(` … `end`, not one")
    def = defs[1].match
    tail = "    return y\nend"
    endswith(def, tail) && length(findall(tail, def)) == 1 || error("`dflash_product!` in $path does not end in one `return y`")
    call = "    __product_hook__(y, w, x, Int(T), route, pair, Int(ldy), Int(yoff), Int(parts))\n"
    splice(ex) = ex === :__product_hook__ ? hook : ex isa Expr ? Expr(ex.head, map(splice, ex.args)...) : ex
    return def, splice(Meta.parse(chop(def; tail = length(tail)) * call * tail))
end

# Redefines `AnviLLM.dflash_product!` to call `hook` after each product (`product_texts`). Calls in a world from before
# the redefinition do not see it.
install_product_hook(hook) = (Core.eval(A, last(product_texts(hook))); nothing)

# Runs `f()` with `hook` installed (`install_product_hook`), in the newest world, and redefines `dflash_product!` from
# its source text again afterwards.
function with_product_hook(f, hook)
    def, hooked = product_texts(hook)
    Core.eval(A, hooked)
    try
        return Base.invokelatest(f)
    finally
        Core.eval(A, Meta.parse(def))
    end
end
