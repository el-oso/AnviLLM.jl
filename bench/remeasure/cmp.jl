# Before/after timing of every AnviLLM kernel at Ornith's real shapes, on real Ornith weights,
# under one protocol for both sides:
#
#   "pre-KA"  — the hand-written `@roc` kernels in `preka.jl` (shuffle reduction in-kernel,
#               no host-side argument checks);
#   "current" — `AnviLLM` as loaded (KernelAbstractions kernels + the AMDGPU extension's
#               shuffle reduction + host-side argument validation).
#
# Two expert-selection protocols, each timed for both sides back to back:
#
#   cold — 32 disjoint 8-expert sets covering all 256 experts, rotated one per launch, so
#          each launch streams expert weights the previous launches did not touch (the
#          decode pattern; the working set exceeds the on-die caches);
#   hot  — one fixed 8-expert set reused every launch (cache-resident weights).
#
# Each timed block: 3 s of GPU warm-up to raise the clocks, then 5 reps × 4000 launches
# timed by `AMDGPU.@elapsed` (GPU events), reported as median per-launch time. The whole
# cold/hot × pre/current sequence runs twice ("pass 1", "pass 2") so drift is visible.
#
#   julia --startup-file=no --project=bench bench/remeasure/cmp.jl q4k   | tee results/.../cmp_q4k.log
#   julia --startup-file=no --project=bench bench/remeasure/cmp.jl q6k   | tee results/.../cmp_q6k.log
using AMDGPU, AnviLLM, GGUFForge, Random, Statistics
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)
include(joinpath(@__DIR__, "preka.jl"))
using .PreKA

const ORNITH = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf"
const NE = 256
const NU = 8
const NREP = 5
const NLAUNCH = 4000

function warm(sec = 3)
    a = AMDGPU.rand(Float32, 1 << 26)
    b = similar(a)
    t0 = time()
    while time() - t0 < sec
        b .= a .* 2.0f0 .+ 1.0f0
        AMDGPU.synchronize()
    end
    return
end

function timeit(f, idlist)
    n = length(idlist)
    ts = Float64[]
    for _ in 1:NREP
        t = AMDGPU.@elapsed for i in 1:NLAUNCH
            f(idlist[mod1(i, n)])
        end
        push!(ts, t / NLAUNCH)
    end
    return median(ts) * 1.0e6, ts .* 1.0e6
end

# Max |pre - cur| relative to max |cur| over the whole output buffer.
reldiff(a, b) = (ah = Array(a); bh = Array(b); maximum(abs.(ah .- bh)) / maximum(abs.(bh)))

function expert_sets(rng)
    perm = randperm(rng, NE) .- 1
    cold = [ROCArray(Int32.(perm[(8i + 1):(8i + 8)])) for i in 0:31]
    hot = [cold[1]]
    return cold, hot
end

# `pre(ids)` and `cur(ids)` launch one iteration of the kernel under test; `check()` returns
# the pre-vs-current output discrepancy after one launch of each with the same ids.
function run_case(name, pre, cur, check, rng)
    println("\n== ", name, " ==")
    cold, hot = expert_sets(rng)
    pre(hot[1]); cur(hot[1]); AMDGPU.synchronize()
    println("  pre-vs-current max rel diff: ", round(check(), sigdigits = 3))
    for pass in 1:2, (label, idlist) in (("cold", cold), ("hot ", hot)), (impl, f) in (("pre-KA ", pre), ("current", cur))
        warm()
        tm, ts = timeit(f, idlist)
        println("  pass $pass $label $impl: ", round(tm, digits = 2), " us/launch  (reps: ", join(round.(ts, digits = 2), " "), ")")
        flush(stdout)
    end
    return nothing
end

function main(group)
    println(AMDGPU.device(), "  wavefront=", AMDGPU.HIP.wavefrontsize(AMDGPU.device()))
    println("protocol: NREP=$NREP NLAUNCH=$NLAUNCH, 3 s clock warm-up before every timed block; cold = 32 disjoint 8-expert sets rotated per launch, hot = 1 fixed set")
    println("host load (1/5/15 min): ", Sys.loadavg())
    f = read_gguf(ORNITH)
    rng = MersenneTwister(2026)

    if group == "q4k"
        wg, dg, K, M = load_expert_weights(f, "blk.5.ffn_gate_exps.weight")
        wu, du, Ku, Mu = load_expert_weights(f, "blk.5.ffn_up_exps.weight")
        wd, dd, Kd, Md = load_expert_weights(f, "blk.5.ffn_down_exps.weight")
        @assert dg === du === dd === :Q4_K && (K, M) == (2048, 512) && (Kd, Md) == (512, 2048)
        println("tensors: blk.5 ffn_gate/up_exps (Q4_K, K=$K M=$M), blk.5 ffn_down_exps (Q4_K, K=$Kd M=$Md)")
        w1 = ROCArray(wg); w2 = ROCArray(wu); w3 = ROCArray(wd)
        x = ROCArray(randn(rng, Float32, K))
        xd = ROCArray(randn(rng, Float32, Kd * NU))
        rw = ROCArray(rand(rng, Float32, NU))
        ya = AMDGPU.zeros(Float32, M * NU); yb = AMDGPU.zeros(Float32, M * NU)
        yc = AMDGPU.zeros(Float32, M * NU); yd = AMDGPU.zeros(Float32, M * NU)
        za = AMDGPU.zeros(Float32, Md * NU); zb = AMDGPU.zeros(Float32, Md * NU)
        oa = AMDGPU.zeros(Float32, Md); ob = AMDGPU.zeros(Float32, Md)

        run_case(
            "Q4_K up/gate single matvec (K=$K, M=$M, xstride=0)",
            ids -> PreKA.launch!(ya, w2, x, ids, K, M, 0),
            ids -> AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), yb, w2, x, ids, K, M, 0),
            () -> reldiff(ya, yb), rng
        )

        run_case(
            "Q4_K down single matvec (K=$Kd, M=$Md, xstride=$Kd)",
            ids -> PreKA.launch!(za, w3, xd, ids, Kd, Md, Kd),
            ids -> AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), zb, w3, xd, ids, Kd, Md, Kd),
            () -> reldiff(za, zb), rng
        )

        run_case(
            "Q4_K gate+up fused, one dispatch (K=$K, M=$M)",
            ids -> PreKA.launch2!(ya, yc, w1, w2, x, ids, K, M, 0),
            ids -> AnviLLM.matvec_gather2!(AnviLLM.Q4KFormat(), yb, yd, w1, w2, x, ids, K, M, 0),
            () -> max(reldiff(ya, yb), reldiff(yc, yd)), rng
        )

        run_case(
            "Q4_K gate+up as two separate dispatches (K=$K, M=$M)",
            ids -> (PreKA.launch!(ya, w1, x, ids, K, M, 0); PreKA.launch!(yc, w2, x, ids, K, M, 0)),
            ids -> (AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), yb, w1, x, ids, K, M, 0); AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), yd, w2, x, ids, K, M, 0)),
            () -> max(reldiff(ya, yb), reldiff(yc, yd)), rng
        )

        run_case(
            "Q4_K down routed+reduce, two dispatches (K=$Kd, M=$Md, xstride=$Kd)",
            ids -> PreKA.launch_rw!(za, oa, w3, xd, ids, rw, Kd, Md, Kd),
            ids -> AnviLLM.matvec_gather_routed!(AnviLLM.Q4KFormat(), zb, ob, w3, xd, ids, rw, Kd, Md, Kd),
            () -> reldiff(oa, ob), rng
        )
    elseif group == "q6k"
        w6, d6, K6, M6 = load_expert_weights(f, "blk.0.ffn_down_exps.weight")
        @assert d6 === :Q6_K && (K6, M6) == (512, 2048)
        println("tensor: blk.0 ffn_down_exps (Q6_K, K=$K6 M=$M6)")
        w = ROCArray(w6)
        xd = ROCArray(randn(rng, Float32, K6 * NU))
        rw = ROCArray(rand(rng, Float32, NU))
        za = AMDGPU.zeros(Float32, M6 * NU); zb = AMDGPU.zeros(Float32, M6 * NU)
        oa = AMDGPU.zeros(Float32, M6); ob = AMDGPU.zeros(Float32, M6)

        run_case(
            "Q6_K down single matvec (K=$K6, M=$M6, xstride=$K6)",
            ids -> PreKA.launch_q6k!(za, w, xd, ids, K6, M6, K6),
            ids -> AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), zb, w, xd, ids, K6, M6, K6),
            () -> reldiff(za, zb), rng
        )

        run_case(
            "Q6_K down routed+reduce, two dispatches (K=$K6, M=$M6, xstride=$K6)",
            ids -> PreKA.launch_rw_q6k!(za, oa, w, xd, ids, rw, K6, M6, K6),
            ids -> AnviLLM.matvec_gather_routed!(AnviLLM.Q6KFormat(), zb, ob, w, xd, ids, rw, K6, M6, K6),
            () -> reldiff(oa, ob), rng
        )
    else
        error("unknown group $group (q4k | q6k)")
    end
    println("\nhost load at end: ", Sys.loadavg())
    return nothing
end

main(only(ARGS))
