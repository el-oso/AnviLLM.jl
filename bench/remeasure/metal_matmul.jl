# `matmul!` on Metal (the tensor-operation path) for some of a model's weights, against
# `matvec_cols!` in chunks of `COLS_MAX` columns: median time of 5 runs after a warm-up, and
# the largest difference from `matvec_cols!` relative to its largest value.
#
#   julia --project=<env with AnviLLM, Metal> bench/remeasure/metal_matmul.jl MODEL.gguf [T] [parts] [names...]
using AnviLLM, GGUFForge, Metal, Statistics, Printf

path = ARGS[1]
T = parse(Int, get(ARGS, 2, "512"))
parts = parse(Int, get(ARGS, 3, "1"))
names = length(ARGS) > 3 ? ARGS[4:end] : ["blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.1.ffn_down.weight", "blk.0.attn_qkv.weight", "blk.0.ssm_alpha.weight"]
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
    K, M = wq.K, wq.M
    x = MtlArray(Float32.(sin.(1:(K * T)) .* 0.5))
    y = Metal.zeros(Float32, M * T)
    yc = Metal.zeros(Float32, M * T)
    packed = Metal.zeros(Float16, AnviLLM.matmul_scratch_length(wq.fmt, K, T; parts))
    C = AnviLLM.COLS_MAX
    mm!() = AnviLLM.matmul!(y, wq.data, x, wq.fmt, K, M; parts, packed)
    cols!() = foreach(0:C:(T - 1)) do t
        n = min(C, T - t)
        AnviLLM.matvec_cols!(view(yc, (t * M + 1):((t + n) * M)), wq, view(x, (t * K + 1):((t + n) * K)), n)
    end
    ta, tc = timed(mm!), timed(cols!)
    r = Array(yc)
    d = maximum(abs.(Array(y) .- r)) / maximum(abs.(r))
    fl = 2.0 * M * K * T
    @printf(
        "%-24s %-9s K=%5d M=%6d T=%4d parts=%d: matmul! %8.0f µs (%5.2f TFLOP/s), matvec_cols! %8.0f µs, rel diff %.2e\n",
        name, nameof(typeof(wq.fmt)), K, M, T, parts, ta, fl / ta / 1.0e6, tc, d
    )
    flush(stdout)
end
