# Workgroup-size sweep for the Q4_K and Q5_K launches on real tensors: ThinkingCap-27B's
# dense shapes (including K = 17408, where 64-thread workgroups run at 58–67% of the
# streaming floor in `model_survey.jl`) and Ornith-35B's 8-slot expert shapes, for which 64
# was measured best (`q4k_groupsize.jl`). Same cold/hot protocol as `format_cmp.jl`.
#
#   julia --startup-file=no --project=bench bench/remeasure/kquant_wg.jl [WG ...]
include(joinpath(@__DIR__, "format_cmp.jl"))

const TCAP = "ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf"
const ORNITH35 = "Ornith-1.5-35B-Q4_K_M.gguf"
const CASES = (
    (TCAP, "blk.16.attn_gate.weight"),
    (TCAP, "blk.0.ssm_out.weight"),
    (TCAP, "blk.0.ffn_gate.weight"),
    (TCAP, "blk.1.ffn_down.weight"),
    (TCAP, "blk.51.ffn_down.weight"),
    (ORNITH35, "blk.0.ffn_gate_exps.weight"),
    (ORNITH35, "blk.5.ffn_down_exps.weight"),
)

function sweep(wgs)
    println(AMDGPU.device(), "  protocol: NREP=$NREP NLAUNCH=$NLAUNCH, 3 s warm-up per block")
    for WG in wgs
        @eval AnviLLM.workgroup(::Union{Q4KFormat, Q5KFormat}) = $WG
        println("---- Q4_K/Q5_K workgroup = $WG")
        for (file, name) in CASES
            run_case(file, name, "—")
        end
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && sweep(isempty(ARGS) ? (64, 128, 256) : parse.(Int, ARGS))
