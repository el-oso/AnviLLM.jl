# A Float64 reference for the muse-glimmer forward pass (Muse-Glimmer-30B), on the CPU,
# read from the model as AnviLLM's recipe builds it (muse_glimmer_f64_math.jl), every
# weight dequantized by ggml's own C code. A sequence goes through one layer at a time, all
# positions together.
#
#   julia -t 12 --project bench/remeasure/muse_glimmer_f64_reference.jl <design_ids.txt> [gpu]
#
# `design_ids.txt` is llama-tokenize's `--ids` output for DESIGN.md (AnviLLM has no
# tokenizer for this file's `llama4` pre-tokenizer). It computes:
#  - per prompt position of test/data/muse_glimmer_ref.txt, the reference's top-5 next to
#    llama.cpp's, and along llama.cpp's greedy continuation (and with `gpu`, along AnviLLM's
#    32 greedy tokens) the reference's top two tokens at each step, and its own exact greedy
#    continuation, as long as llama.cpp's;
#  - the perplexity of DESIGN.md by llama-perplexity's protocol (chunks of 1024 tokens, the
#    first replaced by BOS, the second half of each chunk scored), and with `gpu`
#    AnviLLM's next to it (Float32 cache, separate launches).
# and writes test/data/muse_glimmer_f64_ref.txt.
include("muse_glimmer_f64_math.jl")
using Statistics

const MODEL = "/home/el_oso/Documents/claude/ornith15/models/muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
const ROOT = joinpath(@__DIR__, "..", "..")
const GPU = get(ARGS, 2, "") == "gpu"

BLAS.set_num_threads(Threads.nthreads())

f = read_gguf(MODEL)
bos = Int(f.metadata["tokenizer.ggml.bos_token_id"])
reflines = filter(l -> !startswith(l, "#"), readlines(joinpath(ROOT, "test", "data", "muse_glimmer_ref.txt")))
prompt = parse.(Int, split(reflines[1], ','))
llama_greedy = parse.(Int, split(reflines[2], ','))
llama_top5 = [[(parse(Int, a), parse(Float64, b)) for (a, b) in (split(p, ':') for p in split(l, ','))] for l in reflines[3:end]]
NGEN = 32
CHUNK = 1024
design_ids = parse.(Int, split(strip(read(ARGS[1], String), ['[', ']', '\n', ' ']), ','))
chunks = [
    let c = design_ids[(k * CHUNK + 1):((k + 1) * CHUNK)]
        c[1] = bos; c
    end for k in 0:2
]

if GPU
    using AMDGPU
    logsumexp(x) = (mx = maximum(x); mx + log(sum(v -> exp(Float64(v) - mx), x)))
    mg = load_model(f, ROCArray)
    st = ModelState(mg, ROCArray; nctx = CHUNK, cache_k = F32Format(), cache_v = F32Format(), persistent = false)
    for (t, id) in enumerate(prompt)
        forward!(st, mg, id, t - 1)
    end
    ours_greedy = Int[]
    for i in 1:NGEN
        push!(ours_greedy, argmax(Array(st.logits)) - 1)
        i < NGEN && forward!(st, mg, ours_greedy[end], length(prompt) + i - 1)
    end
    ours_lp = map(chunks) do c
        lp = zeros(length(c) - 1)
        for p in 0:(length(c) - 2)
            l = Array(forward!(st, mg, c[p + 1], p))
            lp[p + 1] = l[c[p + 2] + 1] - logsumexp(l)
        end
        lp
    end
    release!(st)
    mg = nothing; st = nothing; GC.gc(true)
end

m, pieces = cpu_model(f)
out = IOBuffer()
println(out, "# Float64 reference (bench/remeasure/muse_glimmer_f64_reference.jl) for $(basename(MODEL)).")
println(out, "# Greedy lines: sequence name, then per step `token:ref_top1:ref_logit1:ref_top2:ref_logit2` along that sequence.")
println(out, "# Perplexity lines: chunk count, then the reference's (and AnviLLM's) running perplexity (llama-perplexity's protocol).")
function write_steps(out, name, seq, steps)
    print(out, "greedy ", name)
    for (s, tp) in zip(seq, steps)
        (i1, v1), (i2, v2) = tp[1], tp[2]
        @printf(out, " %d:%d:%.6f:%d:%.6f", s, i1, v1, i2, v2)
    end
    println(out)
    return nothing
end
seqs = GPU ? (("anvillm", ours_greedy), ("llamacpp", llama_greedy)) : (("llamacpp", llama_greedy),)
for (name, seq) in seqs
    println("greedy pass along $name"); flush(stdout)
    tops, _ = reference_forward(m, pieces, vcat(prompt, seq[1:(end - 1)]))
    if name == "llamacpp"
        worst = 0.0
        for (t, l5) in enumerate(llama_top5)
            ids = first.(tops[t])
            ok = ids[1] == l5[1][1]
            d = maximum(abs(Dict(tops[t])[i] - v) for (i, v) in l5 if haskey(Dict(tops[t]), i); init = 0.0)
            worst = max(worst, d)
            @printf("pos %2d  ref %s  llama %s  top1 %s  max|Δ| %.4f\n", t - 1, ids, first.(l5), ok ? "same" : "DIFFERENT", d)
        end
        @printf(out, "# llama.cpp prompt top-5 logits vs the reference: largest difference %.4f\n", worst)
    end
    steps = tops[length(prompt):end]
    write_steps(out, name, seq, steps)
    name == "llamacpp" && (global llama_steps = steps)
end
# The exact greedy continuation, as long as llama.cpp's, from the reference's own top tokens
# along llama.cpp's continuation.
println("exact greedy continuation"); flush(stdout)
exact, exact_steps = exact_greedy(m, pieces, prompt, [first(first(s)) for s in llama_steps][1:length(llama_greedy)])
write_steps(out, "exact", exact, exact_steps)
nll_ref = Float64[]
nll_ours = Float64[]
for (k, c) in enumerate(chunks)
    println("perplexity chunk $k"); flush(stdout)
    _, lp = reference_forward(m, pieces, c[1:(end - 1)]; targets = c[2:end], top = 1)
    append!(nll_ref, -lp[(CHUNK ÷ 2 + 1):end])
    if GPU
        append!(nll_ours, -ours_lp[k][(CHUNK ÷ 2 + 1):end])
        @printf(out, "perplexity %d %.4f %.4f\n", k, exp(mean(nll_ref)), exp(mean(nll_ours)))
    else
        @printf(out, "perplexity %d %.4f\n", k, exp(mean(nll_ref)))
    end
end
if GPU
    @printf(
        out, "# |Δ log p(next)| AnviLLM vs reference over the scored positions: median %.3e, max %.3e\n",
        median(abs.(nll_ref .- nll_ours)), maximum(abs.(nll_ref .- nll_ours))
    )
end
s = String(take!(out))
print(s)
write(joinpath(ROOT, "test", "data", "muse_glimmer_f64_ref.txt"), s)
