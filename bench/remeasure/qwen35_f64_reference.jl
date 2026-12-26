# A Float64 reference for the qwen35 forward pass (Qwen3.8-27B) or the qwen35moe one
# (Ornith-1.5-35B), on the CPU: llama.cpp's `src/models/qwen35.cpp` and `qwen35moe.cpp`
# (gated delta-net and gated attention mixers, SiLU feed-forward or experts, pre-norms only) in Float64 throughout, every weight dequantized by ggml's own C code
# (libggml-base). A sequence goes through one layer at a time, all positions together; the
# delta-net recurrence and the causal convolution run position by position.
#
#   julia -t 10 --project=bench bench/remeasure/qwen35_f64_reference.jl [27b|35b] [text]
#
# It computes:
#  - greedy decoding of the test prompt (test/data/qwen35_27b_ref.txt, qwen35moe_35b_ref.txt): the reference's top
#    two tokens at each step along AnviLLM's 32 greedy tokens and along llama.cpp's;
#  - the perplexity of DESIGN.md by llama-perplexity's protocol (chunks of 1024 tokens; this
#    model adds no BOS, so the chunks are used as they are; the second half of each chunk
#    scored), next to AnviLLM's. The text is `text` (default DESIGN.md as it stands, so
#    editing it changes the chunks and the numbers).
# and writes test/data/qwen35_27b_f64_ref.txt (qwen35moe_35b_f64_ref.txt).
using AMDGPU
using Printf, Statistics
include("qwen35_f64_math.jl")

const MODEL_FILE, REF, OUT = Dict(
    "27b" => ("ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf", "qwen35_27b_ref.txt", "qwen35_27b_f64_ref.txt"),
    "35b" => ("Ornith-1.5-35B-Q4_K_M.gguf", "qwen35moe_35b_ref.txt", "qwen35moe_35b_f64_ref.txt"),
)[get(ARGS, 1, "27b")]
const MODEL = joinpath("/home/el_oso/Documents/claude/ornith15/models", MODEL_FILE)
const ROOT = joinpath(@__DIR__, "..", "..")

BLAS.set_num_threads(Threads.nthreads())

# --- AnviLLM on the GPU, for comparison ------------------------------------------------------

function anvillm_greedy(m, st, prompt, n)
    for (t, id) in enumerate(prompt)
        forward!(st, m, id, t - 1)
    end
    gen = Int[]
    for i in 1:n
        push!(gen, argmax(Array(st.logits)) - 1)
        i < n && forward!(st, m, gen[end], length(prompt) + i - 1)
    end
    return gen
end

logsumexp(x) = (m = maximum(x); m + log(sum(v -> exp(Float64(v) - m), x)))

function anvillm_logprobs(m, st, toks)
    lp = zeros(length(toks) - 1)
    for p in 0:(length(toks) - 2)
        l = Array(forward!(st, m, toks[p + 1], p))
        lp[p + 1] = l[toks[p + 2] + 1] - logsumexp(l)
    end
    return lp
end

# --- Run ----------------------------------------------------------------------------------

f = read_gguf(MODEL)
tok = GGUFTokenizer(f)
reflines = filter(l -> !startswith(l, "#"), readlines(joinpath(ROOT, "test", "data", REF)))
prompt = parse.(Int, split(reflines[1], ','))
llama_greedy = parse.(Int, split(reflines[2], ','))
NGEN = 32
CHUNK = 1024
design_ids = Int.(tokenize(tok, read(get(ARGS, 2, joinpath(ROOT, "DESIGN.md")), String)))
chunks = [design_ids[(k * CHUNK + 1):((k + 1) * CHUNK)] for k in 0:2]

m = load_model(f, ROCArray)
# Separate launches, Float32 cache: the path compared with this reference in DESIGN.md.
st = ModelState(m, ROCArray; nctx = CHUNK, cache_k = F32Format(), cache_v = F32Format(), persistent = false)
ours_greedy = anvillm_greedy(m, st, prompt, NGEN)
ours_lp = map(chunks) do c
    s = ModelState(m, ROCArray; nctx = CHUNK, cache_k = F32Format(), cache_v = F32Format(), persistent = false)
    anvillm_logprobs(m, s, c)
end
m = nothing; st = nothing; GC.gc(true)

out = IOBuffer()
println(out, "# Float64 reference (bench/remeasure/qwen35_f64_reference.jl) for $MODEL_FILE.")
println(out, "# Greedy lines: sequence name, then per step `token:ref_top1:ref_logit1:ref_top2:ref_logit2` along that sequence.")
println(out, "# Perplexity lines: chunk count, then the reference's and AnviLLM's running perplexity (llama-perplexity's protocol).")
for (name, seq) in (("anvillm", ours_greedy), ("llamacpp", llama_greedy[1:NGEN]))
    println("greedy pass along $name"); flush(stdout)
    best, _ = reference_forward(f, vcat(prompt, seq[1:(end - 1)]))
    steps = best[length(prompt):end]
    print(out, "greedy ", name)
    for (s, ((i1, v1), (i2, v2))) in zip(seq, steps)
        @printf(out, " %d:%d:%.6f:%d:%.6f", s, i1, v1, i2, v2)
    end
    println(out)
end
nll_ref = Float64[]
nll_ours = Float64[]
for (k, c) in enumerate(chunks)
    println("perplexity chunk $k"); flush(stdout)
    _, lp = reference_forward(f, c[1:(end - 1)]; targets = c[2:end])
    append!(nll_ref, -lp[(CHUNK ÷ 2 + 1):end])
    append!(nll_ours, -ours_lp[k][(CHUNK ÷ 2 + 1):end])
    @printf(out, "perplexity %d %.4f %.4f\n", k, exp(mean(nll_ref)), exp(mean(nll_ours)))
end
@printf(
    out, "# |Δ log p(next)| AnviLLM vs reference over the scored positions: median %.3e, max %.3e\n",
    median(abs.(nll_ref .- nll_ours)), maximum(abs.(nll_ref .- nll_ours))
)
scored = [(k, p) for k in eachindex(chunks) for p in (CHUNK ÷ 2):(CHUNK - 2)]
far = findall(>(0.01), abs.(nll_ref .- nll_ours))
println(out, "# |Δ log p| > 0.01 at: ", join(("$(scored[i][1]):$(scored[i][2]):$(round(nll_ours[i] - nll_ref[i], sigdigits = 3))" for i in far), " "))
s = String(take!(out))
print(s)
write(joinpath(ROOT, "test", "data", OUT), s)
