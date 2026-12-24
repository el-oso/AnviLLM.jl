# Prints the `PRODUCT_ROUTES` table of src/quant/few.jl from the logs in dflash7b/: for each
# (format, K, M, T) the fastest measured path. Run with `julia route_table.jl` (Base only).
#   G0_products.log: `PRODUCT who name fmt K M T path kernels µs bytes MB ratio` (paths matmul, cols)
#   G2_few.log:      `FEW who name fmt K M T variant µs bytes MB ratio err bound` (variant f16x2 only)
#   G3_few_pre.log:  `DIAG variant K M T pair µs MB ratio` (the paired down product, f16x2)
# Where several weights share a shape the fastest measurement counts. The paired down shape takes
# its few-column rows from G3_few_pre.log only.
#   X5_route_all_T.log: `ROUTE set name fmt K M T path µs bytes floor_µs ratio` (paths tile, cols, few; every T in 1:16,
#   the down product with its pair), and X5b_cols_over8.log (the same lines for `cols_project!` at T in 9:16 on every shape).
#   T3r_route_all_T.log: the same `ROUTE` lines, every path at every T in 1:16 from one run.
#   T6r_route_glimmer_qkv.log: the same lines for Glimmer's fused qkv (set glimmer_qkv), which T3r does not hold.
#   I4r_route_all_T.log: the same lines, all sets including glimmer_qkv, with `FEW_VARIANT = Val(:int8)`.
# When I4r exists it is the only source, else T3r and T6r when T3r exists, else the X5 files when X5 exists: the table is
# every shape and T, fastest path. A key that two logs both hold is an error.
const DIR = joinpath(@__DIR__, "dflash7b")
const PAIRED = (19968, 6656)
best = Dict{Tuple{String, Int, Int, Int}, NamedTuple}()
const I4R = joinpath(DIR, "I4r_route_all_T.log")
const T3R = joinpath(DIR, "T3r_route_all_T.log")
const T6R = joinpath(DIR, "T6r_route_glimmer_qkv.log")
const X5 = isfile(I4R) ? [(:I4r, I4R)] : isfile(T3R) ? [(:T3r, T3R), (:T6r, T6R)] : filter(((_, file),) -> isfile(file), [(:X5, joinpath(DIR, "X5_route_all_T.log")), (:X5b, joinpath(DIR, "X5b_cols_over8.log"))])
function offer!(key, route, us, log)
    cur = get(best, key, nothing)
    isnothing(cur) || cur.log === log || throw(ArgumentError("$key is measured in both $(cur.log) and $log"))
    return (isnothing(cur) || us < cur.us) && (best[key] = (; route, us, log))
end
for (tag, file) in X5, l in eachline(file)
    f = split(l)
    f[1] == "ROUTE" && offer!((f[4], parse(Int, f[5]), parse(Int, f[6]), parse(Int, f[7])), Symbol(f[8]), parse(Float64, f[9]), tag)
end
for l in (isempty(X5) ? eachline(joinpath(DIR, "G0_products.log")) : String[])
    f = split(l)
    f[1] == "PRODUCT" && offer!((f[4], parse(Int, f[5]), parse(Int, f[6]), parse(Int, f[7])), Symbol(f[8] == "matmul" ? "tile" : f[8]), parse(Float64, f[10]), :G0)
end
for l in (isempty(X5) ? eachline(joinpath(DIR, "G2_few.log")) : String[])
    f = split(l)
    f[1] == "FEW" && f[8] == "f16x2" && f[9] != "UNAVAILABLE" || continue
    K, M = parse(Int, f[5]), parse(Int, f[6])
    (K, M) == PAIRED && continue
    offer!((f[4], K, M, parse(Int, f[7])), :few, parse(Float64, f[9]), :G2)
end
for l in (isempty(X5) ? eachline(joinpath(DIR, "G3_few_pre.log")) : String[])
    f = split(l)
    f[1] == "DIAG" && f[2] == "f16x2" && f[6] == "silu" && offer!(("Q4KFormat", parse(Int, f[3]), parse(Int, f[4]), parse(Int, f[5])), :few, parse(Float64, f[7]), :G3pre)
end
for k in sort!(collect(keys(best)); by = k -> (k[1], k[2], k[3], k[4]))
    v = best[k]
    println("    (:", k[1], ", ", k[2], ", ", k[3], ", ", k[4], ") => (route = :", v.route, ", us = ", v.us, ", log = :", v.log, "),")
end
