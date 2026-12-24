# The compiled code of `few_kernel!` (`AMDGPU.@device_code`: typed and LLVM IR, gfx1201 assembly) under ISA_DIR:
#
#   ISA_DIR=dir julia -t 4 --project=AnviLLMServer bench/dflash/few_isa.jl
#
# - `H16`, `H8`: `matmul_few!(…, Val(:f16x2))` on a 6656 × 19968 (K × M) Q4_K weight at T = 16 and T = 8
#   (`few_pre_kernel!` and `few_kernel!`).
# - `down16`: the same at T = 16 on 19968 × 6656 with the pair `(up, silu_glu)`.
# - one directory per cut-down variant of few_ablate.jl (`CUTS`), and `q8` and `int8` (`few_kernel!` alone on a
#   `Val(:int8)` scratch), on the 6656 × 19968 weight at T = 16.
using AMDGPU
include(joinpath(@__DIR__, "few_ablate.jl"))

function dump_isa(dir)
    sub(name) = mkpath(joinpath(dir, name))
    rng = Xoshiro(1)
    fmt = AnviLLM.Q4KFormat()
    K, M = 6656, 19968
    w = AnviLLM.QWeight(ROCArray(q4k_random(rng, M, K)), fmt, K, M)
    x = ROCArray(randn(rng, Float32, K * T))
    y = ROCArray(zeros(Float32, M * T))
    xs = ROCArray(zeros(Int8, AnviLLM.few_scratch_length(w, T, Val(:f16x2))))
    AMDGPU.@device_code dir = sub("H16") AnviLLM.matmul_few!(y, w, x, 16, Val(:f16x2); scratch = xs)
    AMDGPU.@device_code dir = sub("H8") AnviLLM.matmul_few!(y, w, x, 8, Val(:f16x2); scratch = xs)
    for v in CUTS
        AMDGPU.@device_code dir = sub(String(v)) launch_few!(y, w, xs, Val(v), Val(:step))
    end
    s8 = ROCArray(zeros(Int8, AnviLLM.few_scratch_length(w, T, Val(:int8))))
    for v in (:q8, :int8)
        AMDGPU.@device_code dir = sub(String(v)) launch_few!(y, w, s8, Val(v), Val(:step))
    end
    wd = AnviLLM.QWeight(ROCArray(q4k_random(rng, K, M)), fmt, M, K)
    xd = ROCArray(randn(rng, Float32, M * T))
    up = ROCArray(randn(rng, Float32, M * T))
    scratch = ROCArray(zeros(Int8, AnviLLM.few_scratch_length(wd, T, Val(:f16x2))))
    AMDGPU.@device_code dir = sub("down16") AnviLLM.matmul_few!(y, wd, xd, 16, Val(:f16x2); pair = (up, AnviLLM.silu_glu), scratch)
    AMDGPU.synchronize()
    return nothing
end

dump_isa(ENV["ISA_DIR"])
