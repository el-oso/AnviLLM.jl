# Timing of `matvec_gather!` on real tensors of any supported format, against the DRAM
# streaming floor (weight bytes per launch at 640 GB/s) and against the per-dispatch time
# llama.cpp's Vulkan backend logs for the same shape (`GGML_VK_PERF_LOGGER=1 llama-bench`,
# median over timing blocks, first block excluded; passed in by hand per case below).
#
# cold = every launch reads weights the previous launches did not: expert tensors rotate
# through disjoint 8-expert sets covering every expert, dense tensors rotate through enough
# copies of the buffer to exceed 256 MB. hot = one fixed expert set / one buffer. Protocol as
# `cmp.jl`: 3 s of GPU warm-up before every timed block, 5 reps x 4000 launches timed by
# `AMDGPU.@elapsed`, median per-launch time.
#
#   julia --startup-file=no --project=bench bench/remeasure/format_cmp.jl
using AMDGPU, AnviLLM, GGUFForge, Random, Statistics

const MODELS = "/home/el_oso/Documents/claude/ornith15/models"
const NREP = 5
const NLAUNCH = 4000
const NU = 8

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

function timeit(f, n)
    ts = Float64[]
    for _ in 1:NREP
        t = AMDGPU.@elapsed for i in 1:NLAUNCH
            f(mod1(i, n))
        end
        push!(ts, t / NLAUNCH)
    end
    return median(ts) * 1.0e6
end

function run_case(file, name, vulkan_us)
    f = read_gguf(joinpath(MODELS, file))
    wh, dt, K, M = load_expert_weights(f, name)
    fmt = quant_format(dt)
    ne = n_experts(fmt, wh, K, M)
    nu = ne == 1 ? 1 : NU
    bytes = nu * M * (K ÷ block_elems(fmt)) * block_bytes(fmt)
    floor_us = bytes / 640.0e9 * 1.0e6
    rng = MersenneTwister(7)
    x = ROCArray(randn(rng, Float32, K))
    y = AMDGPU.zeros(Float32, M * nu)
    if ne == 1
        ncopy = cld(256 << 20, sizeof(wh))
        ws = [ROCArray(wh) for _ in 1:ncopy]
        ids = ROCArray(Int32[0])
        cold = i -> matvec_gather!(fmt, y, ws[i], x, ids, K, M, 0)
        hot = _ -> matvec_gather!(fmt, y, ws[1], x, ids, K, M, 0)
        ncold = ncopy
    else
        w = ROCArray(wh)
        perm = randperm(rng, ne) .- 1
        sets = [ROCArray(Int32.(perm[(nu * s + 1):(nu * s + nu)])) for s in 0:(ne ÷ nu - 1)]
        cold = i -> matvec_gather!(fmt, y, w, x, sets[i], K, M, 0)
        hot = _ -> matvec_gather!(fmt, y, w, x, sets[1], K, M, 0)
        ncold = length(sets)
    end
    cold(1); hot(1); AMDGPU.synchronize()
    warm(); tc = timeit(cold, ncold)
    warm(); th = timeit(hot, 1)
    println(
        rpad("$dt $name (K=$K M=$M nu=$nu)", 58),
        "  cold ", lpad(round(tc, digits = 2), 6), "  hot ", lpad(round(th, digits = 2), 6),
        "  floor ", lpad(round(floor_us, digits = 2), 6), "  vulkan ", lpad(vulkan_us, 6), " us"
    )
    flush(stdout)
    return nothing
end

const GEMMA = "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"

function main()
    println(AMDGPU.device(), "  protocol: NREP=$NREP NLAUNCH=$NLAUNCH, 3 s warm-up per block")
    run_case(GEMMA, "blk.0.ffn_gate_up_exps.weight", 36.09)
    run_case(GEMMA, "blk.0.ffn_down_exps.weight", 21.09)
    run_case(GEMMA, "blk.0.ffn_gate.weight", 9.75)
    run_case(GEMMA, "blk.0.ffn_down.weight", 10.98)
    run_case(GEMMA, "blk.0.attn_q.weight", 17.79)
    run_case(GEMMA, "blk.0.attn_output.weight", 15.54)
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
