# Prints the `PRODUCT_ROUTES` table of src/quant/few.jl from dflash7b/I4r_route_all_T.log: for each
# (format, K, M, T) the fastest measured path. Run with `julia route_table.jl` (Base only).
#   I4r_route_all_T.log: `ROUTE set name fmt K M T path µs bytes floor_µs ratio` (paths tile, cols, few; every T in 1:16,
#   every set of `bench/dflash/route_products.jl`, the down product with its pair), measured with `FEW_VARIANT = Val(:int8)`.
# Where several weights share a shape the fastest measurement counts. A key that two logs both hold is an error.
const DIR = joinpath(@__DIR__, "dflash7b")
best = Dict{Tuple{String, Int, Int, Int}, NamedTuple}()
const LOGS = [(:I4r, joinpath(DIR, "I4r_route_all_T.log"))]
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
