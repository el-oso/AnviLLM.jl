# Device time of the QSA block-selection kernel alone: the bisection reference against the radix kernel,
# for each block count `nv` and token count `T`, with `TOP` and `KP` of Qwen4-35B-A3B (read from its
# GGUF header; the weights are not loaded).
#
#   taskset -c 0-5,12-17 julia --project=bench bench/remeasure/qsa_select.jl
#
# Scores are random non-negative floats; each position makes the token see `nv` complete blocks. A
# timing is the median over `BATCHES` batches of `LAUNCHES` back-to-back launches, divided by `LAUNCHES`,
# after warm-up. Every variant's selection is checked equal to the reference's.
using AnviLLM, GGUFForge, AMDGPU, KernelAbstractions, Statistics, Printf, Random

const GGUF = "/home/el_oso/Documents/claude/ornith15/models/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
md = AnviLLM.read_split_gguf(GGUF).metadata
mdkey(suffix) = md[only(k for k in keys(md) if endswith(k, suffix))]
ratio = Int(first(filter(!iszero, mdkey("attention.compress_ratios"))))
const KP = ratio
const TOP = Int(mdkey("attention.indexer.top_k")) ÷ ratio
envor(k, d) = (v = get(ENV, k, ""); isempty(v) ? d : v)
const LAUNCHES = 50
const BATCHES = 20
const NVS = parse.(Int, split(envor("NVS", "512,1024,8192,31250"), ","))
const TS = parse.(Int, split(envor("TS", "1,2,4,512"), ","))
println("KP = $KP, TOP = $TOP")

const WAVE = AnviLLM.default_reduction_width(ROCBackend())

single(k) = (sel, sc, pos, LD, T) -> k(get_backend(sel), 256)(sel, sc, pos, LD, Val(KP), Val(TOP), Val(256), Val(WAVE), get_backend(sel); ndrange = 256 * T)
function multi(G)
    ph = ROCArray(zeros(Int32, 4 * AnviLLM.QSA_MULTI_T * G * 256))
    st = ROCArray(zeros(Int32, 8 * AnviLLM.QSA_MULTI_T))
    cnt = ROCArray(zeros(Int32, 2 * AnviLLM.QSA_MULTI_T * G))
    return (sel, sc, pos, LD, T) -> AnviLLM.qsa_select_multi!(sel, sc, pos, LD, T, G, ph, st, cnt, Val(KP), Val(TOP), Val(WAVE))
end
const VARIANTS = [
    "bisect" => single(AnviLLM.qsa_select_bisect_kernel!),
    "radix" => single(AnviLLM.qsa_select_kernel!),
    ["multi$G" => multi(G) for G in parse.(Int, split(envor("GS", "8,16,32"), ","))]...,
]

function timeit(f, sel, sc, pos, LD, T)
    f(sel, sc, pos, LD, T)
    AMDGPU.synchronize()
    ts = map(1:BATCHES) do _
        AMDGPU.synchronize()
        t0 = time_ns()
        for _ in 1:LAUNCHES
            f(sel, sc, pos, LD, T)
        end
        AMDGPU.synchronize()
        (time_ns() - t0) / 1.0e3 / LAUNCHES
    end
    return median(ts)
end

rng = Xoshiro(1)
for nv in NVS
    @printf("nv = %d\n", nv)
    for T in TS
        scores = ROCArray(rand(rng, Float32, nv * T))
        pos = ROCArray(fill(Int32(nv * KP), T))
        sels = Dict(name => ROCArray(zeros(Int32, TOP * T)) for (name, _) in VARIANTS)
        row = String[]
        for (name, f) in VARIANTS
            (startswith(name, "multi") && T > AnviLLM.QSA_MULTI_T) && continue
            us = timeit(f, sels[name], scores, pos, nv, T)
            !isempty(get(ENV, "NOCHECK", "")) || sels[name] == sels["bisect"] || error("$name differs from bisect at nv = $nv, T = $T")
            push!(row, @sprintf("%s %8.1f", name, us))
        end
        println("  T = ", lpad(T, 3), "  ", join(row, "   "), "  (us)")
    end
end
