# One-slot matvec (`mv_id!`) of a model weight on Metal with explicit lanes per row
# (`Lphys`), rows per segment (`R`), segments per row (`SK`) and workgroup size: time per
# product (median of 5 batches of 100 launches, after a warm-up) and its weight bandwidth,
# each result checked against the first shape's. The weight stays in the system cache from one
# launch to the next, so the bandwidths are above what a decode step, which reads each weight
# once, gets from memory; compare shapes by decoding (metal_kernel_times.jl).
#
#   julia --project=<env with AnviLLM, Metal> bench/remeasure/metal_mv_shapes.jl MODEL.gguf NAME "L:R:SK:WG,..."
using AnviLLM, GGUFForge, Metal, Statistics, Printf

path, name = ARGS[1], ARGS[2]
shapes = [Tuple(parse.(Int, split(s, ":"))) for s in split(ARGS[3], ",")]
f = read_gguf(path)
wq = AnviLLM.QWeight(f, name, MtlArray)
K, M, fmt = wq.K, wq.M, wq.fmt
x = MtlArray(Float32.(sin.(1:K)))
ids = MtlArray(Int32[0])
L = AnviLLM.chunks_per_block(fmt) * (K ÷ AnviLLM.block_elems(fmt))
width = 32
bytes = M * K ÷ AnviLLM.block_elems(fmt) * AnviLLM.block_bytes(fmt)
ref = nothing
for (Lp, R, SK, WG) in shapes
    y = Metal.zeros(Float32, M)
    nreps = cld(L, Lp * SK)
    gx = cld(M, WG ÷ Lp ÷ SK * R)
    kern = AnviLLM.mv_id!(MetalBackend(), (WG, 1))
    run!() = kern(y, wq.data, x, ids, fmt, Val(K), Val(M), Val(0), Val(Lp), Val(nreps), Val(WG), Val(R), Val(SK), Val(Lp == width), MetalBackend(); ndrange = (gx * WG, 1))
    run!(); Metal.synchronize()
    t = median(
        map(1:5) do _
            t0 = time_ns(); foreach(_ -> run!(), 1:100); Metal.synchronize(); (time_ns() - t0) / 100.0e3
        end
    )
    global ref = something(ref, Array(y))
    @printf("%s K=%d M=%d  lanes %2d rows %d split %d wg %3d: %6.1f µs  %5.1f GB/s  max diff %.1e\n", name, K, M, Lp, R, SK, WG, t, bytes / t / 1.0e3, maximum(abs.(Array(y) .- ref)) / maximum(abs.(ref)))
end
