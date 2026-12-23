# Forward-pass equivalence of `load_hf` with the GGUF route, on the CPU in Float64
# (qwen35_f64_math.jl): Qwen/Qwen3.5-4B as (a) unsloth's Q8_0 GGUF, (b) `load_hf` quantized
# to the same types, (c) `load_hf` in bf16 (the checkpoint's values unquantized). The prompt
# is the first 32 tokens of DESIGN.md (the GGUF's tokenizer); (a) decodes 16 greedy tokens,
# and (b) and (c) run along (a)'s sequence, so their greedy tokens equal (a)'s exactly when
# their top token matches at every generated position. Also checks that the checkpoint's
# tokenizer.json has the GGUF's vocabulary and merges.
#
#   julia -t 12 --project=. bench/remeasure/hf_forward_cmp.jl
#
# The converted tensor data goes to `converted/` beside the checkpoint.
using Printf, Statistics
include("qwen35_f64_math.jl")

const HFDIR = "/home/el_oso/Documents/claude/ornith15/models/hf/Qwen3.5-4B"
const ROOT = joinpath(@__DIR__, "..", "..")
const NPROMPT, NGEN = 32, 16

BLAS.set_num_threads(Threads.nthreads())

converted(name) = joinpath(HFDIR, "converted", name)
function hf(name, type)
    path = converted(name)
    mkpath(dirname(path))
    return load_hf(HFDIR, path; type, mtp = false)
end

ga = read_gguf(joinpath(HFDIR, "gguf", "Qwen3.5-4B-Q8_0.gguf"))
tok = GGUFTokenizer(ga)

tj = GGUFForge.JSON.parsefile(joinpath(HFDIR, "tokenizer.json"))
vocab = Dict(String(k) => Int(v) for (k, v) in tj["model"]["vocab"])
for a in tj["added_tokens"]
    vocab[String(a["content"])] = Int(a["id"])
end
gtokens = ga.metadata["tokenizer.ggml.tokens"]
nsame = count(i -> get(vocab, gtokens[i], -1) == i - 1, eachindex(gtokens))
merges = [m isa AbstractString ? String(m) : join(m, " ") for m in tj["model"]["merges"]]
@printf(
    "tokenizer.json: %d of %d GGUF tokens at the same id (%d in tokenizer.json); merges identical: %s\n",
    nsame, length(gtokens), length(vocab), merges == ga.metadata["tokenizer.ggml.merges"],
)

prompt = Int.(tokenize(tok, read(joinpath(ROOT, "DESIGN.md"), String)))[1:NPROMPT]

# (a): greedy decoding, one forward pass of the whole sequence per token.
seq = copy(prompt)
t = @elapsed for i in 1:NGEN
    best, _ = reference_forward(ga, seq)
    push!(seq, best[end][1][1])
end
@printf("(a) GGUF Q8_0 greedy: %.1f s for %d passes\n", t, NGEN)
println("prompt: ", repr(detokenize(tok, prompt)))
println("greedy: ", repr(detokenize(tok, seq[(NPROMPT + 1):end])), "  ", seq[(NPROMPT + 1):end])

# One pass along (a)'s sequence for each source: top two and log p of the next token.
targets = seq[2:end]
runs = Dict{String, Any}()
runs["a"] = reference_forward(ga, seq[1:(end - 1)]; targets)
filetype(g) = (name, dims) -> g.tensor_infos[g.index[name]].ggml_type
hb_types = AnviLLM.hf_default_type(GGUFForge.GGML_TYPE_BF16)
for (key, name, type) in (("b", "Qwen3.5-4B-Q8_0.data", filetype(ga)), ("c", "Qwen3.5-4B-BF16.data", hb_types))
    local tl = @elapsed h = hf(name, type)
    @printf("(%s) load_hf %.1f s\n", key, tl)
    runs[key] = reference_forward(h, seq[1:(end - 1)]; targets)
end

gen = NPROMPT:(length(seq) - 1)   # positions whose next token was generated
for (x, y) in (("a", "b"), ("a", "c"), ("b", "c"))
    (bx, lx), (by, ly) = runs[x], runs[y]
    top1 = count(t -> bx[t][1][1] == by[t][1][1], eachindex(bx))
    dl1 = [abs(bx[t][1][2] - by[t][1][2]) for t in eachindex(bx)]
    dlp = abs.(lx .- ly)
    @printf(
        "%s vs %s: same top token at %d of %d positions (generated: %d of %d); |Δ top logit| max %.3e median %.3e; |Δ log p(next)| max %.3e median %.3e\n",
        x, y, top1, length(bx), count(t -> bx[t][1][1] == by[t][1][1], gen), length(gen), maximum(dl1), median(dl1), maximum(dlp), median(dlp),
    )
end
for key in ("b", "c")
    b = runs[key][1]
    println("($key) greedy along (a): ", all(t -> b[t][1][1] == seq[t + 1], gen) ? "identical" : "differs at $(findall(t -> b[t][1][1] != seq[t + 1], gen))")
end
