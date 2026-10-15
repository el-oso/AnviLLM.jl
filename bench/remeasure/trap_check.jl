# An out-of-range expert id must stop a launch with a device error, not read foreign memory
# silently. Runs each Q4_K and Q6_K launch wrapper once with an in-range id set (must
# succeed) and with ids of 256, -1 and 10^6 against a 256-expert tensor (each must raise).
#
#   julia --startup-file=no --project=bench bench/remeasure/trap_check.jl
using AMDGPU, AnviLLM, GGUFForge

const ORNITH = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf"

function attempt(label, f)
    try
        f()
        AMDGPU.synchronize()
        println("  $label: completed")
        return :ok
    catch err
        println("  $label: raised ", typeof(err), ": ", first(split(sprint(showerror, err), "\n")))
        return :raised
    end
end

function main()
    f = read_gguf(ORNITH)
    w4h, _, K4, M4 = load_expert_weights(f, "blk.5.ffn_down_exps.weight")
    w6h, _, K6, M6 = load_expert_weights(f, "blk.0.ffn_down_exps.weight")
    w4 = ROCArray(w4h); w6 = ROCArray(w6h)
    x4 = AMDGPU.ones(Float32, K4); x6 = AMDGPU.ones(Float32, K6)
    rw = AMDGPU.ones(Float32, 2)
    unexpected = 0
    for (name, run) in (
            ("matvec_gather! Q4_K", ids -> AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), AMDGPU.zeros(Float32, 2M4), w4, x4, ids, K4, M4, 0)),
            ("matvec_gather_routed! Q4_K", ids -> AnviLLM.matvec_gather_routed!(AnviLLM.Q4KFormat(), AMDGPU.zeros(Float32, 2M4), AMDGPU.zeros(Float32, M4), w4, x4, ids, rw, K4, M4, 0)),
            ("matvec_gather! Q6_K", ids -> AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), AMDGPU.zeros(Float32, 2M6), w6, x6, ids, K6, M6, 0)),
            ("matvec_gather_routed! Q6_K", ids -> AnviLLM.matvec_gather_routed!(AnviLLM.Q6KFormat(), AMDGPU.zeros(Float32, 2M6), AMDGPU.zeros(Float32, M6), w6, x6, ids, rw, K6, M6, 0)),
        )
        println(name)
        attempt("ids = [3, 255]", () -> run(ROCArray(Int32[3, 255]))) === :ok || (unexpected += 1)
        for bad in (Int32[3, 256], Int32[-1, 3], Int32[3, 1_000_000])
            attempt("ids = $bad", () -> run(ROCArray(bad))) === :raised || (unexpected += 1)
        end
    end
    println(iszero(unexpected) ? "all outcomes as expected" : "$unexpected unexpected outcomes")
    return nothing
end

main()
