# Bit-exact output snapshot of every Q4_K/Q6_K launch wrapper on fixed, seeded synthetic
# data. Two runs of this script against different versions of the kernels are
# byte-identical if and only if the kernels compute the same values on the same inputs.
#
#   julia --startup-file=no --project=bench bench/remeasure/phase0_snapshot.jl <out.bin>
using AMDGPU, AnviLLM, Random

function fill_q4k!(w, nexperts, K, M)
    rand!(MersenneTwister(1), w)
    return w
end

function run_shape(K, M, nu)
    NSB = K ÷ 256
    nexperts = max(nu, 4)
    w4 = AMDGPU.ROCArray(rand(MersenneTwister(10 + K + M), UInt32, nexperts * M * NSB * 36))
    w4b = AMDGPU.ROCArray(rand(MersenneTwister(20 + K + M), UInt32, nexperts * M * NSB * 36))
    w6 = AMDGPU.ROCArray(rand(MersenneTwister(30 + K + M), UInt8, nexperts * M * NSB * 210))
    x = AMDGPU.ROCArray(rand(MersenneTwister(40 + K + M), Float32, K) .- 0.5f0)
    ids = AMDGPU.ROCArray(Int32[(i - 1) % nexperts for i in 1:nu])
    rw = AMDGPU.ROCArray(rand(MersenneTwister(50 + K + M), Float32, nu))

    y4 = AMDGPU.zeros(Float32, nu * M)
    AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y4, w4, x, ids, K, M, 0)

    y4a = AMDGPU.zeros(Float32, nu * M); y4b = AMDGPU.zeros(Float32, nu * M)
    AnviLLM.matvec_gather2!(AnviLLM.Q4KFormat(), y4a, y4b, w4, w4b, x, ids, K, M, 0)

    ystage4 = AMDGPU.zeros(Float32, nu * M); yout4 = AMDGPU.zeros(Float32, M)
    AnviLLM.matvec_gather_routed!(AnviLLM.Q4KFormat(), ystage4, yout4, w4, x, ids, rw, K, M, 0)

    y6 = AMDGPU.zeros(Float32, nu * M)
    AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), y6, w6, x, ids, K, M, 0)

    ystage6 = AMDGPU.zeros(Float32, nu * M); yout6 = AMDGPU.zeros(Float32, M)
    AnviLLM.matvec_gather_routed!(AnviLLM.Q6KFormat(), ystage6, yout6, w6, x, ids, rw, K, M, 0)

    AMDGPU.synchronize()
    return vcat(
        Array(y4), Array(y4a), Array(y4b), Array(ystage4), Array(yout4),
        Array(y6), Array(ystage6), Array(yout6)
    )
end

out = vcat(run_shape(2048, 512, 8), run_shape(512, 2048, 8), run_shape(256, 4, 1))
open(ARGS[1], "w") do io
    write(io, out)
end
println("wrote $(length(out)) Float32 values to $(ARGS[1])")
