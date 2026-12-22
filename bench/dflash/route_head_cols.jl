# Time of `cols_project!` on the target's output head for every number of columns T in 1:16, as `chunk_logits!`
# calls it (`ldy = w.M`, `yoff = 0`), in the lines of route_products.jl:
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/route_head_cols.jl TARGET
#
# `ROUTE glimmer output fmt K M T cols µs bytes floor_µs ratio`
include(joinpath(@__DIR__, "drafter_products.jl"))

function main(target)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    f, m = load_target(target, 64)
    w = m.output.w
    (; fmt, K, M) = w
    backend = KA.get_backend(w.data)
    Tmax = 16
    x = ROCArray(randn(Float32, K * Tmax))
    y = ROCArray(zeros(Float32, M * Tmax))
    bytes = sizeof(w.data)
    floor_us = bytes / (FLOOR_GBPS * 1.0e3)
    for T in 1:Tmax
        xt, yt = view(x, 1:(K * T)), view(y, 1:(M * T))
        us = time_us(() -> AnviLLM.cols_project!(yt, w, xt, T; ldy = w.M, yoff = 0), backend)
        @printf("ROUTE glimmer output %s %d %d %d cols %.1f %d %.1f %.2f\n", nameof(typeof(fmt)), K, M, T, us, bytes, floor_us, us / floor_us)
        flush(stdout)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
