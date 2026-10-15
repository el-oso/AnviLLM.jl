# Workgroup-size sweep for the Q4_K kernels at Ornith's shapes, on real Ornith weights.
# Per-thread work is unchanged across the sweep (same lane tiling, one row segment per
# thread); only the threads per workgroup, and so the number of workgroups, varies:
# 8 slots × cld(M, WG ÷ Lphys) groups. Same protocol as `cmp.jl` (3 s clock warm-up per
# block, 5 × 4000 launches, median; cold = 32 disjoint 8-expert sets rotated, hot = 1 set).
# The kernels are invoked directly, bypassing `workgroup(Q4KFormat())`;
# each variant's output is compared to `matvec_gather!`'s.
#
#   julia --startup-file=no --project=bench bench/remeasure/q4k_groupsize.jl [WG ...]
using AMDGPU, AnviLLM, GGUFForge, KernelAbstractions, Random, Statistics

const ORNITH = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf"
const NE = 256
const NU = 8
const NREP = 5
const NLAUNCH = 4000
# Optional arguments select a subset of workgroup sizes, so each can run in its own process.
const GROUPSIZES = isempty(ARGS) ? (64, 128, 256, 512, 1024) : Tuple(parse.(Int, ARGS))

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

function sized(K, M, WG, backend)
    Lphys, nreps = AnviLLM.tiling(4 * (K ÷ 256), backend)
    gx = cld(M, WG ÷ Lphys)
    return Lphys, nreps, gx
end

function one!(y, w, x, ids, K, M, xs, WG)
    backend = KernelAbstractions.get_backend(w)
    Lphys, nreps, gx = sized(K, M, WG, backend)
    AnviLLM.q4k_mv_id!(backend, (WG, 1))(y, w, x, ids, Val(K), Val(M), Val(xs), Val(Lphys), Val(nreps), Val(WG), backend; ndrange = (gx * WG, length(ids)))
    return nothing
end

function two!(y1, y2, w1, w2, x, ids, K, M, xs, WG)
    backend = KernelAbstractions.get_backend(w1)
    Lphys, nreps, gx = sized(K, M, WG, backend)
    AnviLLM.q4k_mv_id2!(backend, (WG, 1))(y1, y2, w1, w2, x, ids, Val(K), Val(M), Val(xs), Val(Lphys), Val(nreps), Val(WG), backend; ndrange = (gx * WG, length(ids)))
    return nothing
end

maxdiff(a, b) = maximum(abs.(Array(a) .- Array(b)))

function main()
    println(AMDGPU.device(), "  wavefront=", AMDGPU.HIP.wavefrontsize(AMDGPU.device()))
    println("protocol: NREP=$NREP NLAUNCH=$NLAUNCH, 3 s clock warm-up before every timed block; cold = 32 disjoint 8-expert sets rotated per launch, hot = 1 fixed set")
    println("workgroup(Q4KFormat()) = ", AnviLLM.workgroup(AnviLLM.Q4KFormat()))
    println("host load (1/5/15 min): ", Sys.loadavg())
    f = read_gguf(ORNITH)
    wg, _, K, M = load_expert_weights(f, "blk.5.ffn_gate_exps.weight")
    wu, _, _, _ = load_expert_weights(f, "blk.5.ffn_up_exps.weight")
    wd, _, Kd, Md = load_expert_weights(f, "blk.5.ffn_down_exps.weight")
    rng = MersenneTwister(2026)
    w1 = ROCArray(wg); w2 = ROCArray(wu); w3 = ROCArray(wd)
    x = ROCArray(randn(rng, Float32, K))
    xd = ROCArray(randn(rng, Float32, Kd * NU))
    ya = AMDGPU.zeros(Float32, M * NU); yb = AMDGPU.zeros(Float32, M * NU)
    yr = AMDGPU.zeros(Float32, M * NU); yr2 = AMDGPU.zeros(Float32, M * NU)
    za = AMDGPU.zeros(Float32, Md * NU); zr = AMDGPU.zeros(Float32, Md * NU)
    perm = randperm(rng, NE) .- 1
    cold = [ROCArray(Int32.(perm[(8i + 1):(8i + 8)])) for i in 0:31]
    hot = [cold[1]]
    backend = KernelAbstractions.get_backend(w1)

    cases = (
        (
            "Q4_K up/gate single matvec (K=$K, M=$M, xstride=0)", K, M,
            WG -> (ids -> one!(ya, w2, x, ids, K, M, 0, WG)),
            () -> AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), yr, w2, x, hot[1], K, M, 0), () -> maxdiff(ya, yr),
        ),
        (
            "Q4_K down single matvec (K=$Kd, M=$Md, xstride=$Kd)", Kd, Md,
            WG -> (ids -> one!(za, w3, xd, ids, Kd, Md, Kd, WG)),
            () -> AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), zr, w3, xd, hot[1], Kd, Md, Kd), () -> maxdiff(za, zr),
        ),
        (
            "Q4_K gate+up fused, one dispatch (K=$K, M=$M)", K, M,
            WG -> (ids -> two!(ya, yb, w1, w2, x, ids, K, M, 0, WG)),
            () -> AnviLLM.matvec_gather2!(AnviLLM.Q4KFormat(), yr, yr2, w1, w2, x, hot[1], K, M, 0), () -> max(maxdiff(ya, yr), maxdiff(yb, yr2)),
        ),
    )
    for (name, Kc, Mc, mk, ref, diff) in cases
        println("\n== ", name, " ==")
        for WG in GROUPSIZES
            g = mk(WG)
            ref(); g(hot[1]); AMDGPU.synchronize()
            ngroups = sized(Kc, Mc, WG, backend)[3] * NU
            println("  WG $(lpad(WG, 4)) ($(lpad(ngroups, 4)) workgroups)  max |diff| vs launch wrapper: ", diff())
        end
        for pass in 1:2, (label, idlist) in (("cold", cold), ("hot ", hot)), WG in GROUPSIZES
            g = mk(WG)
            warm()
            tm, ts = timeit(g, idlist)
            ngroups = sized(Kc, Mc, WG, backend)[3] * NU
            println("  pass $pass $label WG $(lpad(WG, 4)) ($(lpad(ngroups, 4)) groups): ", round(tm, digits = 2), " us/launch  (reps: ", join(round.(ts, digits = 2), " "), ")")
            flush(stdout)
        end
    end
    println("\nhost load at end: ", Sys.loadavg())
    return nothing
end

main()
