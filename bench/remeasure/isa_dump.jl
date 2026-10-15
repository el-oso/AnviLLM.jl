# Writes the device code (typed/lowered Julia, unoptimized and optimized LLVM IR, GCN
# assembly) of `q6k_mv_id!` (K=512, M=2048) and `q4k_mv_id!` (K=2048, M=512) as the launch
# wrappers compile them, into `<outdir>/q6k` and `<outdir>/q4k`. Random weights: only the
# code is of interest.
#
#   julia --startup-file=no --project=bench bench/remeasure/isa_dump.jl <outdir>
using AMDGPU, AnviLLM
const OUT = ARGS[1]
K, M = 512, 2048
# Q6_K down shape; one expert, eight slots all selecting expert 0.
wq6 = ROCArray(rand(UInt8, M * (K ÷ 256) * 210))
x = ROCArray(rand(Float32, 8 * K))
ids = ROCArray(zeros(Int32, 8))
y = ROCArray(zeros(Float32, 8 * M))
AMDGPU.@device_code dir = joinpath(OUT, "q6k") AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), y, wq6, x, ids, K, M, K)
AMDGPU.synchronize()
# Q4_K gate/up shape
K2, M2 = 2048, 512
wq4 = ROCArray(rand(UInt32, M2 * (K2 ÷ 256) * 36))
x2 = ROCArray(rand(Float32, K2))
y2 = ROCArray(zeros(Float32, 8 * M2))
AMDGPU.@device_code dir = joinpath(OUT, "q4k") AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y2, wq4, x2, ids, K2, M2, 0)
AMDGPU.synchronize()
println("done")
