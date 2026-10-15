# Samples the GPU's DPM clock levels (sysfs `pp_dpm_sclk`, `pp_dpm_mclk`, `pp_dpm_fclk`, the
# entry marked `*`) every 5 ms on a second thread while one Q4_K launch pattern runs
# back to back for 2 s after the usual 3 s warm-up, and reports the per-launch GPU time
# (`AMDGPU.@elapsed`) and the share of samples at each clock level. Hot expert set.
#
#   julia --startup-file=no -t 2 --project=bench bench/remeasure/clock_probe.jl
using AMDGPU, AnviLLM, GGUFForge, Random

const ORNITH = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf"
const DEV = first(filter(d -> isfile(joinpath(d, "device", "pp_dpm_sclk")), readdir("/sys/class/drm"; join = true)))  # card1 and its connectors share one device

current_level(f) = (l = only(filter(endswith("*"), readlines(joinpath(DEV, "device", f)))); strip(replace(l, "*" => "")))

function warm(sec = 3)
    a = AMDGPU.rand(Float32, 1 << 26); b = similar(a)
    t0 = time()
    while time() - t0 < sec
        b .= a .* 2.0f0 .+ 1.0f0; AMDGPU.synchronize()
    end
    return
end

function probe(name, f)
    warm()
    samples = Dict(k => String[] for k in ("pp_dpm_sclk", "pp_dpm_mclk", "pp_dpm_fclk"))
    stop = Threads.Atomic{Bool}(false)
    sampler = Threads.@spawn while !stop[]
        for (k, v) in samples
            push!(v, current_level(k))
        end
        sleep(0.005)
    end
    n = 0; tg = 0.0
    t0 = time()
    while time() - t0 < 2
        tg += AMDGPU.@elapsed for _ in 1:1000
            f()
        end
        n += 1000
    end
    stop[] = true; wait(sampler)
    println("== ", name, ": ", round(tg / n * 1.0e6, digits = 2), " us/launch over $n launches")
    for k in ("pp_dpm_sclk", "pp_dpm_mclk", "pp_dpm_fclk")
        v = samples[k]
        print("   $k ($(length(v)) samples):")
        for lvl in sort(unique(v))
            print("  ", lvl, " ", round(100 * count(==(lvl), v) / length(v), digits = 0), "%")
        end
        println()
    end
    return flush(stdout)
end

function main()
    println(AMDGPU.device(), "  threads=", Threads.nthreads())
    f = read_gguf(ORNITH)
    wg, _, K, M = load_expert_weights(f, "blk.5.ffn_gate_exps.weight")
    wu, _, _, _ = load_expert_weights(f, "blk.5.ffn_up_exps.weight")
    rng = MersenneTwister(2026)
    w1 = ROCArray(wg); w2 = ROCArray(wu)
    x = ROCArray(randn(rng, Float32, K))
    ids = ROCArray(Int32.(randperm(rng, 256)[1:8] .- 1))
    ya = AMDGPU.zeros(Float32, 8M); yb = AMDGPU.zeros(Float32, 8M)
    one() = AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), ya, w2, x, ids, K, M, 0)
    two() = (AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), ya, w1, x, ids, K, M, 0); AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), yb, w2, x, ids, K, M, 0))
    fused() = AnviLLM.matvec_gather2!(AnviLLM.Q4KFormat(), ya, yb, w1, w2, x, ids, K, M, 0)
    one(); two(); fused(); AMDGPU.synchronize()
    for _ in 1:2
        probe("up single matvec_gather! Q4_K (K=$K, M=$M)", one)
        probe("gate, up as two matvec_gather! Q4_K calls (per pair)", two)
        probe("gate+up fused matvec_gather2! Q4_K", fused)
    end
    return
end

main()
