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
