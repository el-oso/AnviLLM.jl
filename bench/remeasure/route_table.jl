# Prints the `PRODUCT_ROUTES` table of src/quant/few.jl from the logs in dflash7b/: for each
# (format, K, M, T) the fastest measured path. Run with `julia route_table.jl` (Base only).
#   T3r_route_all_T.log: `ROUTE set name fmt K M T path µs bytes floor_µs ratio` (paths tile, cols, few; every T in 1:16,
#   the down product with its pair), measured with `FEW_VARIANT = Val(:f16x2)`.
#   T6r_route_glimmer_qkv.log: the same lines for Glimmer's fused qkv (set glimmer_qkv), which T3r does not hold.
# Where several weights share a shape the fastest measurement counts. A key that two logs both hold is an error.
const DIR = joinpath(@__DIR__, "dflash7b")
best = Dict{Tuple{String, Int, Int, Int}, NamedTuple}()
const LOGS = [(:T3r, joinpath(DIR, "T3r_route_all_T.log")), (:T6r, joinpath(DIR, "T6r_route_glimmer_qkv.log"))]
function offer!(key, route, us, log)
    cur = get(best, key, nothing)
    isnothing(cur) || cur.log === log || throw(ArgumentError("$key is measured in both $(cur.log) and $log"))
    return (isnothing(cur) || us < cur.us) && (best[key] = (; route, us, log))
end
for (tag, file) in LOGS, l in eachline(file)
    f = split(l)
    f[1] == "ROUTE" && offer!((f[4], parse(Int, f[5]), parse(Int, f[6]), parse(Int, f[7])), Symbol(f[8]), parse(Float64, f[9]), tag)
end
for k in sort!(collect(keys(best)); by = k -> (k[1], k[2], k[3], k[4]))
    v = best[k]
    println("    (:", k[1], ", ", k[2], ", ", k[3], ", ", k[4], ") => (route = :", v.route, ", us = ", v.us, ", log = :", v.log, "),")
end
