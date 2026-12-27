# Running error bounds (Higham §3.3) of a kernel's Float32 arithmetic, independent of its order of operations. A `V`
# holds a value's exact counterpart `z` and a bound `e` on the computed value's distance from it. Each rounded result
# adds `c u (|z| + p)`, `p` the bound its operands carry into it (`fl`): `c = 1` for `+ - *` and for a fused multiply-add,
# and for the library functions the OpenCL full-profile single-precision limits (which an OpenCL implementation such as
# PoCL must meet; of the GPU backends' libraries they are assumed, not checked): `/` 2.5 ulp, `sqrt`, `exp`, `log1p`
# 3 ulp, `sin` and `cos` 4 ulp, `pow` 16 ulp, 1 ulp being at most `2u` of the result. A sum of `n` terms in any order
# rounds each term at most `n - 1` times, and a dot product `n` times (`γ(n) Σ |a b|`).
# Needs nothing loaded by the includer.


const U = 2.0^-24
γ(n) = n * U / (1 - n * U)
struct V
    z::Float64
    e::Float64
end
val(x) = V(Float64(x), 0.0)
fl(z, p, c = 1) = V(z, p + c * U * (abs(z) + p))
Base.:+(a::V, b::V) = fl(a.z + b.z, a.e + b.e)
Base.:-(a::V, b::V) = fl(a.z - b.z, a.e + b.e)
Base.:-(a::V) = V(-a.z, a.e)
Base.:*(a::V, b::V) = fl(a.z * b.z, abs(a.z) * b.e + abs(b.z) * a.e + a.e * b.e)
function Base.:/(a::V, b::V)
    abs(b.z) > b.e || error("a divisor's bound reaches zero: $b")
    return fl(a.z / b.z, (abs(a.z) * b.e + abs(b.z) * a.e) / (abs(b.z) * (abs(b.z) - b.e)), 5)
end
# A function monotone on `[z - e, z + e]`, rounded within `c u`.
function map_v(f, a::V, c)
    z = f(a.z)
    return fl(z, max(abs(f(a.z + a.e) - z), abs(f(a.z - a.e) - z)), c)
end
# A function of Lipschitz constant `L`, rounded within `c u`.
map_lip(f, a::V, L, c) = fl(f(a.z), L * a.e, c)
Base.sqrt(a::V) = map_v(sqrt, a, 6)
Base.exp(a::V) = map_v(exp, a, 6)
# `max(a, eps)`, exact and 1-Lipschitz.
max_eps(a::V, eps) = V(max(a.z, eps), a.e)
function sum_v(xs)
    s = sum(x -> abs(x.z) + x.e, xs)
    return V(sum(x -> x.z, xs), sum(x -> x.e, xs) + γ(length(xs) - 1) * s)
end
function dot_v(as, bs)
    length(as) == length(bs) || throw(DimensionMismatch("$(length(as)) and $(length(bs)) terms"))
    p = sum(((a, b),) -> abs(a.z) * b.e + abs(b.z) * a.e + a.e * b.e, zip(as, bs))
    m = sum(((a, b),) -> abs(a.z * b.z), zip(as, bs))
    return V(sum(((a, b),) -> a.z * b.z, zip(as, bs)), p + γ(length(as)) * (m + p))
end
zs(x) = map(v -> v.z, x)
es(x) = map(v -> v.e, x)
# A product `W a` of an F32 weight by `cols_project!` or `matvec!`: each term rounds at most four times more than a
# dot product's (γ(K + 4)), plus the bounds the inputs carry.
function product_v(W, a)
    az, ae = zs(a), es(a)
    aW = abs.(W)
    return V.(W * az, aW * ae .+ γ(size(W, 2) + 4) .* (aW * (abs.(az) .+ ae)))
end
# AnviLLM's `sigmoid`, `silu` and `softplus`, operation by operation.
sigmoid_v(x::V) = val(1) / (val(1) + exp(-x))
silu_v(x::V) = x * sigmoid_v(x)
function softplus_v(x::V)
    abs(x.z - 20) > x.e || error("softplus's branch at 20 is within the bound of $x")
    return x.z > 20 ? x : map_v(log1p, exp(x), 6)
end
# `a` rounded `n` more times, relative to the magnitude `mag` of its terms: `γ(m) + γ(n) + γ(m) γ(n) <= γ(m + n)`.
more(a::V, mag, n) = V(a.z, a.e + γ(n) * (mag + a.e))
# Softmax attention of the query `q` over the key and value columns of `K` and `Vs` (exact values), the cells split
# into `parts` parts as QSA's attention splits them: each score a dot product; each weight `exp` of the score less
# its part's largest, times `exp` of that less the largest of all. The two exponents add to the score less the
# largest, each subtraction rounded relative to at most that difference, and the two `exp` round once each. The
# sums and the values' weighted sums run within the parts, then over the parts (`parts` more roundings), and their
# quotient is the output.
function attend_v(K, Vs, q, parts)
    qv = val.(q)
    s = [dot_v(val.(k), qv) for k in eachcol(K)]
    c, E = maximum(x -> x.z, s), maximum(x -> x.e, s)
    w = map(s) do x
        e = x.e + E
        p = exp(V(x.z - c, e + 2U * (abs(x.z - c) + e)))
        return fl(p.z, p.e, 6)
    end
    mag = [abs(x.z) + x.e for x in w]
    Z = more(sum_v(w), sum(mag), parts)
    return map(eachrow(Vs)) do v
        return more(dot_v(val.(v), w), sum(abs.(v) .* mag), parts) / Z
    end
end
# The largest `|got - z| / e` over the values, and whether every value is within its bound. A value of bound 0 is
# exact (as a product of exact zeros is) and must equal its counterpart.
ratio(g, w::V) = iszero(w.e) ? (Float64(g) == w.z ? 0.0 : Inf) : abs(Float64(g) - w.z) / w.e
function within(got, want::AbstractArray{V})
    length(got) == length(want) || throw(DimensionMismatch("$(length(got)) values against $(length(want)) bounds"))
    r = maximum(((g, w),) -> ratio(g, w), zip(got, want))
    return r, r <= 1
end
# `attention_mma_kernel!` and `attention_combine_kernel!` of the query `q` over the key and value columns of `K` and
# `Vs` (the cells' stored values, exact), the span divided into `nsplits` splits of `C`-position chunks. Inputs enter
# the tile multiplies as `mma_parts`: the query as `qparts`, the keys as `kparts` and the values as `vparts` (1 for a
# `Float16` cache, exact; 2 for a `Float32` one), losing `u16² |x| + 2^-25` with two parts and `u16 |x| + 2^-25` with
# one; with two parts on each side the product of the second parts is left out (`u16² Σ |a| |b|`). Each tile multiply
# adds at most `4 u32 (|C| + Σ |a b|)` (`tile_bound`'s rule), `nmul` of them per 16 values.
# - Scores: the `NDS` wavefronts of a position tile each sum `TPS` dimension tiles from zero, and their sums are
#   added in `sp` (`NDS - 1` roundings).
# - Weights: `exp(score - m)` with `m` the running maximum, then rescaled by `al = exp(m_old - m)` at each later chunk
#   of the split and by `exp(m_s - M)` in the combine. `M` is within the largest score bound `E` of the exact largest
#   score `c`. The subtractions chain to `M - score`, at most `|score - c| + e + E` for a score within `e`, and round
#   it by at most `u` of that (`2u` taken). Each `exp` adds 6 u: its own, at most `R` rescales (a split holds at
#   most `R + 1` chunks) and the combine's.
# - Total weight: per chunk `C ÷ 32` terms per lane and a 32-lane reduction, one fused rescale per later chunk, and
#   the combine's product and sum over the splits.
# - Values: the weights (`Float32`) enter as two parts. Each value sum takes the tile multiplies of its position
#   tiles in order. The accumulator before a tile is bounded by the magnitudes of the `(R + 1) C + 16` positions
#   up to the tile's end (a split holds at most `R + 1` chunks and starts from zero; the tiles' alignment to the
#   chunks is unknown), with one more tile for that alignment and `C ÷ 16` more for the chunk a causal row may have
#   no position in. The rescale products (`R + 1`) and the combine's fused sum over the splits round the sum again.
function attend_mma_v(K, Vs, q, nsplits, C; qparts = 2, kparts, vparts)
    size(K) == size(Vs) && size(K, 1) == length(q) || throw(DimensionMismatch("K $(size(K)), Vs $(size(Vs)), q $(length(q))"))
    all(in((1, 2)), (qparts, kparts, vparts)) || throw(ArgumentError("parts must be 1 or 2"))
    Base.require_one_based_indexing(K, Vs, q)
    hd, npos = size(K)
    U16 = 2.0^-11
    U16SQ, SUB = U16^2, 2.0^-25
    loss(x, parts) = parts == 2 ? U16SQ * abs(x) + SUB : U16 * abs(x) + SUB
    nmul(a, b) = count(((i, j),) -> i + j <= max(a, b) + 1, Iterators.product(1:a, 1:b))
    leftout(a, b) = a == 2 && b == 2 ? U16SQ : 0.0
    NDS = 256 ÷ 32 ÷ (C ÷ 16)
    TPS = hd ÷ 16 ÷ NDS
    qd = Float64.(q)
    δq = loss.(qd, qparts)
    δK = kparts == 1 ? zero(K) : loss.(K, kparts)
    nk = nmul(qparts, kparts)
    # The wavefronts' partial scores of every position, from zero over their dimension tiles.
    absK, absq = abs.(K), abs.(qd)
    partials = map(0:(NDS - 1)) do ds
        z, e = zeros(npos), zeros(npos)
        for i in 0:(TPS - 1)
            d = (ds * TPS + i) * 16 .+ (1:16)
            S = (absK[d, :] .+ δK[d, :])' * (absq[d] .+ δq[d])
            for _ in 1:nk
                e .+= 4U .* (abs.(z) .+ e .+ S)
            end
            z .+= K[d, :]' * qd[d]
            e .+= absK[d, :]' * δq[d] .+ δK[d, :]' * absq[d] .+ δK[d, :]' * δq[d] .+ leftout(qparts, kparts) .* (absK[d, :]' * absq[d])
        end
        V.(z, e)
    end
    # The exact score counterpart: `K' q` in one product, so that the exact attention is `softmax(K' q)` as written.
    sz = K' * qd
    s = [V(sz[p], sum_v([x[p] for x in partials]).e) for p in axes(K, 2)]
    c, E = maximum(x -> x.z, s), maximum(x -> x.e, s)
    R = cld(cld(npos, C) + 1, nsplits) - 1
    w = map(s) do x
        e = x.e + E
        p = map_v(exp, V(x.z - c, e + 2U * (abs(x.z - c) + e)), 0)
        return more(p, abs(p.z), 6 * (R + 2))
    end
    wz = map(x -> x.z, w)
    mag = [abs(x.z) + x.e for x in w]
    Z = V(sum(wz), sum(x -> x.e, w) + γ(C ÷ 32 + 4 + R + nsplits) * sum(mag))
    δw = U16SQ .* mag .+ SUB
    nv = nmul(2, vparts)
    NPT = C ÷ 16
    num = Vs * wz
    return map(axes(Vs, 1)) do d
        v = view(Vs, d, :)
        av = abs.(v)
        δv = vparts == 1 ? zero(av) : loss.(v, vparts)
        terms = (mag .+ δw) .* (av .+ δv)
        e = sum(((wi, vi),) -> wi.e * vi, zip(w, av)) + sum(δw .* av .+ mag .* δv .+ δw .* δv) + leftout(2, vparts) * sum(mag .* av)
        cs = [0.0; cumsum(terms)]
        # The magnitudes of the `L` positions up to position `i`.
        window(i, L) = cs[min(i, npos) + 1] - cs[max(min(i, npos) - L, 0) + 1]
        # A tile ending within 16 positions of `i`: its terms, and its split's earlier ones.
        Cmax(i) = window(i, (R + 1) * C + 16)
        Smax(i) = window(i, 32)
        et = 0.0
        for t in 1:cld(npos, 16), _ in 1:nv
            et += 4U * (Cmax(16t) + et + Smax(16t))
        end
        A = cs[end]
        Cm, Sm = maximum(Cmax, 16:16:(npos + 15)), maximum(Smax, 16:16:(npos + 15))
        for _ in 1:((1 + NPT) * nv)
            et += 4U * (Cm + et + Sm)
        end
        N = more(V(num[d], e + et), A, R + 1 + nsplits)
        return N / Z
    end
end
