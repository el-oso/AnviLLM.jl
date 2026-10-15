# Recorded steps (`ModelState`'s `graphs`) against direct launches: two states decode the
# same tokens (the test prompt, then greedy) and their logits are compared at every
# position up to `n`, which crosses every 64-position chunk boundary of attention and, past
# 1024, gemma-4's sliding window. Then decode speed with and without graphs, as decode.jl,
# and the cost of a step that records.
#
#   julia --project=bench bench/remeasure/graph_check.jl [31b|26b|qwen27b] [n]
using AnviLLM, GGUFForge, AMDGPU, Printf

const MODELS = Dict(
    "31b" => ("gemma-4-31B-it-qat-UD-Q4_K_XL.gguf", "gemma4_31b_ref.txt"),
    "26b" => ("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "gemma4_26b_ref.txt"),
    "qwen27b" => ("ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf", "qwen35_27b_ref.txt"),
)
file, ref = MODELS[get(ARGS, 1, "26b")]
n = parse(Int, get(ARGS, 2, "1100"))

f = read_gguf(joinpath("/home/el_oso/Documents/claude/ornith15/models", file))
m = load_model(f, ROCArray)
ids = parse.(Int32, split(first(filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "..", "..", "test", "data", ref)))), ','))

sg = ModelState(m, ROCArray; nctx = 2048, graphs = true)
sd = ModelState(m, ROCArray; nctx = 2048, graphs = false)
worst, at, differ = 0.0f0, -1, 0
for p in 0:(n - 1)
    if p < length(ids)
        forward!(sg, m, ids[p + 1], p)
        forward!(sd, m, ids[p + 1], p)
    else
        greedy!(sd)
        copyto!(sg.row, sd.row)
        forward!(sg, m, p)
        forward!(sd, m, p)
    end
    d = maximum(abs, Array(sg.logits) .- Array(sd.logits))
    d > 0 && (global differ += 1)
    d > worst && (global worst, at = d, p)
end
@printf("%s: positions 0–%d, logits differ at %d positions, largest difference %.3g (position %d)\n", file, n - 1, differ, worst, at)
flush(stdout)

function decode(st, start, k)
    AMDGPU.synchronize()
    t0 = time_ns()
    for i in 0:(k - 1)
        Array(st.row)
        forward!(st, m, start + i)
        greedy!(st)
    end
    AMDGPU.synchronize()
    return k / ((time_ns() - t0) / 1.0e9)
end
for (name, st) in (("graphs", sg), ("direct", sd))
    greedy!(st); decode(st, length(ids), 48)
    greedy!(st); short = decode(st, length(ids), 48)
    greedy!(st); decode(st, 1000, 32)
    greedy!(st); long = decode(st, 1000, 32)
    @printf("%s %s: %.2f tokens/s at positions %d–%d, %.2f at 1000–1031\n", file, name, short, length(ids), length(ids) + 47, long)
    flush(stdout)
end

# The cost of recording: steps alternating between positions whose attention has a
# different number of chunks, so that every step records. Between one chunk and two the
# kernels differ and the graph is instantiated anew; between two and three it is updated.
function alternating(st, a, b, k)
    AMDGPU.synchronize()
    t0 = time_ns()
    for i in 1:k
        forward!(st, m, isodd(i) ? a : b)
    end
    AMDGPU.synchronize()
    return (time_ns() - t0) / 1.0e6 / k
end
for (a, b, what) in ((40, 100, "instantiated"), (100, 140, "updated"))
    alternating(sg, a, b, 4)
    alternating(sd, a, b, 4)
    @printf("%s: a step that records (%s) %.2f ms, a direct step %.2f ms\n", file, what, alternating(sg, a, b, 16), alternating(sd, a, b, 16))
    flush(stdout)
end
