# Tile shapes of the Metal tensor-operation product (`packed_mm_kernel!` in the Metal
# extension) on some of a model's weights: for each shape, the median of 5 timed runs after
# a warm-up, packing excluded, in 3 rounds over all shapes (the rounds interleave the
# shapes, so a change of clock or load affects them alike); each result checked against
# the first shape's. Also the packing alone (`mm_pack_kernel!`).
#
#   julia --project=<env with AnviLLM, Metal> bench/remeasure/metal_matmul_tiles.jl MODEL.gguf T "TMxTNxBK,..." [names...]
using AnviLLM, GGUFForge, Metal, Statistics, Printf
const X = Base.get_extension(AnviLLM, :AnviLLMMetalExt)

path = ARGS[1]
T = parse(Int, ARGS[2])
shapes = [Tuple(parse.(Int, split(s, "x"))) for s in split(ARGS[3], ",")]
names = length(ARGS) > 3 ? ARGS[4:end] : ["blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_qkv.weight"]
f = read_gguf(path)
function timed(g)
    g(); Metal.synchronize()
    return median(
        map(1:5) do _
            t0 = time_ns(); g(); Metal.synchronize(); (time_ns() - t0) / 1.0e3
        end
    )
end
for name in names
    wq = AnviLLM.QWeight(f, name, MtlArray)
    K, M, fmt = wq.K, wq.M, wq.fmt
    x = MtlArray(Float32.(sin.(1:(K * T)) .* 0.5))
    KT = AnviLLM.mm_packed_length(fmt, K, 1)
    xp = Metal.zeros(Float16, AnviLLM.matmul_scratch_length(fmt, K, T; parts = 1))
    pack!() = AnviLLM.mm_pack_kernel!(MetalBackend(), 256)(xp, x, nothing, nothing, T, fmt, Val(K), Val(KT), Val(1); ndrange = T * KT)
    tp = timed(pack!)
    ys = [Metal.zeros(Float32, M * T) for _ in shapes]
    runs = map(zip(shapes, ys)) do ((TM, TN, BK), y)
        () -> @metal threads = X.MMT_THREADS groups = (cld(M, TM), cld(T, TN)) X.packed_mm_kernel!(y, wq.data, xp, fmt, T, M, 0, KT, Val(K), Val(M), Val(1), Val(TM), Val(TN), Val(BK))
    end
    ts = [[timed(r) for r in runs] for _ in 1:3]
    ref = Array(ys[1])
    @printf("%s K=%d M=%d T=%d, packing %.0f µs\n", name, K, M, T, tp)
    for (i, (TM, TN, BK)) in enumerate(shapes)
        t = [ts[k][i] for k in 1:3]
        @printf(
            "  %3d x %3d, BK %3d: %s µs (best %5.2f TFLOP/s)  max diff %.1e\n", TM, TN, BK, join((@sprintf("%6.0f", v) for v in t), " "),
            2.0 * M * K * T / minimum(t) / 1.0e6, maximum(abs.(Array(ys[i]) .- ref)) / maximum(abs.(ref))
        )
    end
    flush(stdout)
end
