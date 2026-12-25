# Time of every routed weight product of a DFlash cycle for every number of columns T in 1:16, on each path
# `dflash_product!` can take, with the scratch and the pair the call sites use:
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/route_products.jl TARGET DRAFTER
#
# One line per (shape, T, path), each shape once per set (the sets of drafter_products.jl):
#
#   ROUTE set name fmt K M T path µs bytes floor_µs ratio
#
# `path` is `tile` (`matmul!`), `cols` (`cols_project!`: launches of `matvec_cols!` of at most `COLS_MAX` columns) or `few` (`matmul_few!`, a Q4_K or BF16 weight with
# 3 <= T <= 16). The down product takes its activations as a pair `(up, silu_glu)` on every path: `tile` and `few` form
# them in the product, `cols` in `scratch.act` first, `COLS_MAX` columns at a time. `µs` is the median of 50 calls, each between two device
# synchronizations, after 5 warm calls; `floor_µs` is `bytes` at 640 GB/s. `bench/remeasure/route_table.jl` builds the
# route table from these lines.
include(joinpath(@__DIR__, "drafter_products.jl"))

const ALL_T = 1:16
# TS: the T to time, SETS: the `product_list` sets and NAMES: the product names (such as `conv_proj` and `selector`) to
# time; comma lists, default all.
const TS = haskey(ENV, "TS") ? parse.(Int, split(ENV["TS"], ',')) : ALL_T
all(in(ALL_T), TS) || throw(ArgumentError("TS = $TS has a T outside $ALL_T, the range the device buffers are sized for"))
const SETS = haskey(ENV, "SETS") ? String.(split(ENV["SETS"], ',')) : nothing
const NAMES = haskey(ENV, "NAMES") ? String.(split(ENV["NAMES"], ',')) : nothing

function time_routes(set, name, w, DevArray; Ts = TS, paths = (:tile, :cols, :few))
    (; fmt, K, M) = w
    backend = KA.get_backend(w.data)
    Tmax = maximum(ALL_T)
    x = DevArray(randn(Float32, K * Tmax))
    y = DevArray(zeros(Float32, M * Tmax))
    isdown = name == "down"
    up = isdown ? DevArray(randn(Float32, K * Tmax)) : nothing
    scratch = (;
        packed = DevArray(zeros(Float16, AnviLLM.matmul_scratch_length(fmt, K, Tmax))), act = DevArray(zeros(Float32, K * Tmax)),
        few = DevArray(zeros(Int8, AnviLLM.few_scratch_length(w, Tmax, AnviLLM.FEW_VARIANT))),
    )
    bytes = sizeof(w.data)
    floor_us = bytes / (FLOOR_GBPS * 1.0e3)
    for T in Ts, path in paths
        AnviLLM.route_available(path, w, T, backend) || continue
        xt, yt = view(x, 1:(K * T)), view(y, 1:(M * T))
        pair = isdown ? (view(up, 1:(K * T)), AnviLLM.silu_glu) : nothing
        call() = AnviLLM.dflash_product!(yt, w, xt, T, scratch; pair, prefer = path)
        us = time_us(call, backend)
        @printf("ROUTE %s %s %s %d %d %d %s %.1f %d %.1f %.2f\n", set, name, nameof(typeof(fmt)), K, M, T, path, us, bytes, floor_us, us / floor_us)
        flush(stdout)
    end
    return nothing
end

function main(target, drafter)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    f, m = load_target(target, 64)
    t0 = time()
    head = load_dflash(read_gguf(drafter), ROCArray, m)
    AMDGPU.synchronize()
    @printf("LOAD %s: %.1f s\n", basename(drafter), time() - t0)
    report("after loading the drafter")
    products = product_list(f, m, head, ROCArray)
    valid = unique(first.(products))
    isnothing(SETS) || all(in(valid), SETS) || throw(ArgumentError("SETS = $SETS names a set outside $valid"))
    names = unique(p[2] for p in products)
    isnothing(NAMES) || all(in(names), NAMES) || throw(ArgumentError("NAMES = $NAMES names a product outside $names"))
    for (set, name, w) in products
        isnothing(SETS) || set in SETS || continue
        isnothing(NAMES) || name in NAMES || continue
        time_routes(set, name, w, ROCArray)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
