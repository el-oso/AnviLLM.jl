# Time of `cols_project!` for 9 to 16 columns on every routed shape of route_products.jl, called as `dflash_product!` calls it
# (the down product with its pair), in the lines of route_products.jl:
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/route_cols_over8.jl TARGET DRAFTER
include(joinpath(@__DIR__, "route_products.jl"))

function main_cols(target, drafter)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    f, m = load_target(target, 64)
    head = load_dflash(read_gguf(drafter), ROCArray, m)
    AMDGPU.synchronize()
    for (set, name, w) in product_list(f, m, head, ROCArray)
        time_routes(set, name, w, ROCArray; Ts = 9:16, paths = (:cols,))
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_cols(ARGS[1], ARGS[2])
end
