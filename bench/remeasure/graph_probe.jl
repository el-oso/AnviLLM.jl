# Upper bound of what HIP graphs can save per token: one token step (`forward!` and
# `greedy!` at a fixed position) launched directly, against the same step captured once
# as a HIP graph and replayed. Replaying at a fixed position rewrites the same cache slot,
# which is what the direct launches do too, so both run the same kernels on the same
# sizes. The replayed logits are checked against the direct ones first.
#
#   julia --project=bench bench/remeasure/graph_probe.jl [31b|26b|qwen27b]
using AnviLLM, GGUFForge, AMDGPU, Statistics, Printf

const MODELS = Dict(
    "31b" => ("gemma-4-31B-it-qat-UD-Q4_K_XL.gguf", "gemma4_31b_ref.txt"),
    "26b" => ("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "gemma4_26b_ref.txt"),
    "qwen27b" => ("ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf", "qwen35_27b_ref.txt"),
)
file, ref = MODELS[get(ARGS, 1, "31b")]

f = read_gguf(joinpath("/home/el_oso/Documents/claude/ornith15/models", file))
m = load_model(f, ROCArray)
st = ModelState(m, ROCArray; nctx = 2048)
ids = parse.(Int32, split(first(filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "..", "..", "test", "data", ref)))), ','))

step!(p) = (forward!(st, m, p); greedy!(st); nothing)

# Milliseconds per token over `n` steps, the next token read back every step as in decode.jl.
function per_token(run!, n)
    AMDGPU.synchronize()
    t0 = time_ns()
    for _ in 1:n
        Array(st.row)
        run!()
    end
    AMDGPU.synchronize()
    return (time_ns() - t0) / 1.0e6 / n
end

function compare(p)
    step!(p)
    AMDGPU.synchronize()
    fill!(st.row, ids[1])
    forward!(st, m, p)
    direct = Array(st.logits)
    graph = AMDGPU.HIP.capture(() -> step!(p))
    exec = AMDGPU.HIP.instantiate(graph)
    fill!(st.row, ids[1])
    AMDGPU.HIP.launch(exec)
    AMDGPU.synchronize()
    replayed = Array(st.logits)
    err = maximum(abs, replayed .- direct)
    d, g = Float64[], Float64[]
    for _ in 1:5
        push!(d, per_token(() -> step!(p), 32))
        push!(g, per_token(() -> AMDGPU.HIP.launch(exec), 32))
    end
    @printf(
        "%s position %d: direct %.3f ms/token (%.3f–%.3f), graph %.3f (%.3f–%.3f), %.1f%% less; logits max diff %.2g\n",
        file, p, median(d), extrema(d)..., median(g), extrema(g)..., 100 * (1 - median(g) / median(d)), err
    )
    return flush(stdout)
end

for (t, id) in enumerate(ids)
    forward!(st, m, id, t - 1)
end
compare(length(ids) + 1)
for p in (length(ids) + 1):999
    forward!(st, m, ids[p % length(ids) + 1], p)
end
compare(1000)
