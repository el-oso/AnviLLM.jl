# Decode speed of Qwen3.8-27B-pi (or, with `MODEL=35b`, Ornith-1.5-35B; `fcfusion` and
# `brilliance`, two Qwen3.8-27B fine-tunes) with and without speculative decoding by its
# next-token-prediction block (src/speculate.jl), and the share of proposals kept. Every model
# but Qwen3.8-27B-pi and the base Qwen3.8-27B (`qwenbase`, which takes Qwen3.8-27B-pi's block)
# holds the block in its own file.
#
#   [MODEL=35b] taskset -c 0-5,12-17 julia --project=bench bench/remeasure/speculate.jl [depth] [ntokens] [nmax...]
#
# `depth` (default 0) positions of the repository's source text come before a short chat
# prompt; the prompt is run untimed, then `ntokens` (default 128) tokens are decoded greedily,
# three times each, and the median rate is reported: `forward!` steps with the token read back
# (no drafts), and `Speculator` cycles for each `nmax` (default 1 and 2). The outputs of all
# are compared. One JSON line per configuration goes to bench/results/speculate/. CACHE
# (environment) is the key and value cache type of the model and the head, llama.cpp's names,
# one for both or `k,v` (default `f16`; another type adds `_<k>_<v>` to the file name);
# CONTEXT_FILE, a text file, replaces the source text as the context; DRAFT, a GGUF file, is
# the file whose next-token-prediction block drafts (default: the model's own, or
# Qwen3.8-27B-pi's for the two models without one). DRAFT_VOCAB, a token id list
# (`read_draft_vocab`), limits the head to those tokens (`_v<K>` in the file name); with
# VOCAB_ROWS=target their output rows are the model's own output weight's instead of the
# head's (`_v<K>t`).
using AnviLLM, GGUFForge, AMDGPU, Statistics, Printf

const MODELS = "/home/el_oso/Documents/claude/ornith15/models"
depth = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 0
ntokens = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 128
nmaxs = length(ARGS) >= 3 ? parse.(Int, ARGS[3:end]) : [1, 2]
outdir = joinpath(@__DIR__, "..", "results", "speculate")
key = get(ENV, "MODEL", "qwen27b")
const FILES = Dict(
    "qwen27b" => "Qwen3.8-27B-pi-Q4_K_M.gguf",
    "qwenbase" => "qwen/Qwen3.8-27B-Q4_K_M.gguf",
    "35b" => "Ornith-1.5-35B-Q4_K_M.gguf",
    "fcfusion" => "davidau/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf",
    "brilliance" => "davidau/Qwen3.8-27B-Turbo-Brilliance-50X-RI-NEO-MAX-MTP-Q4_K_M.gguf",
)
mkpath(outdir)

fm = read_gguf(joinpath(MODELS, FILES[key]))
nctx = depth + 512 + ntokens + 64
const CACHE_NAMES = Dict(
    "f32" => F32Format(), "f16" => F16Format(), "q8_0" => Q8_0Format(), "q4_0" => Q4_0Format(),
    "q4_1" => Q4_1Format(), "q5_0" => Q5_0Format(), "q5_1" => Q5_1Format(), "iq4_nl" => IQ4_NLFormat(), "f8_e4m3" => F8E4M3Format(),
)
cache_names = split(get(ENV, "CACHE", "f16"), ",")
cache_k, cache_v = CACHE_NAMES[first(cache_names)], CACHE_NAMES[last(cache_names)]
tag = cache_names == ["f16"] ? "" : "_$(first(cache_names))_$(last(cache_names))"
m = load_model(fm, ROCArray; nctx, cache_k, cache_v)
own = key ∉ ("qwen27b", "qwenbase")
draftfile = get(ENV, "DRAFT", joinpath(MODELS, "mtp", "mtp-Qwen3.8-27B-pi-Q8_0.gguf"))
vocab = haskey(ENV, "DRAFT_VOCAB") ? read_draft_vocab(ENV["DRAFT_VOCAB"]) : nothing
head = own && !haskey(ENV, "DRAFT") ? load_draft_head(fm, ROCArray, m; shared = true, vocab) : load_draft_head(read_gguf(draftfile), ROCArray, m; shared = false, vocab)
haskey(ENV, "DRAFT") && (tag *= "_" * first(first(splitext(basename(ENV["DRAFT"]))), 16))
if !isnothing(vocab)
    rows = get(ENV, "VOCAB_ROWS", "head")
    if rows == "target"
        hm = head.model
        out = OutputHead(AnviLLM.output_rows(m.output.w, sort(vocab), ROCArray), hm.output.pre, hm.output.softcap)
        AnviLLM.free_arrays!(hm.output.w.data)
        head = DraftHead(Model(hm.kinds, hm.order, hm.embed, hm.embed_scale, hm.embed_norm, out, hm.nembd, hm.eps, hm.ids0), head.enorm, head.hnorm, head.eh, head.vocab)
    else
        rows == "head" || error("VOCAB_ROWS must be head or target")
    end
    tag *= "_v$(length(vocab))" * (rows == "target" ? "t" : "")
end
tok = GGUFTokenizer(fm)
st = ModelState(m, ROCArray; nctx, chunk = 512, cache_k, cache_v)
ds = DraftState(head, ROCArray; nctx, chunk = 512, cache_k, cache_v)

context = Int32[]
if depth > 0
    srcdir = joinpath(@__DIR__, "..", "..", "src")
    text = haskey(ENV, "CONTEXT_FILE") ? read(ENV["CONTEXT_FILE"], String) :
        join((read(joinpath(srcdir, f), String) for f in sort(readdir(srcdir)) if endswith(f, ".jl") && f != "tokenizer.jl"), "\n")
    context = tokenize(tok, text)
    length(context) >= depth || error("the source text has only $(length(context)) tokens")
    context = context[1:depth]
end
question = tokenize(tok, "<|im_start|>user\nWrite a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; parse_special = true)
prompt = [context; question]

function plain()
    reset!(st)
    prefill!(st, m, prompt, 0)
    greedy!(st)
    AMDGPU.synchronize()
    out = [Int(only(Array(st.row)))]
    t0 = time_ns()
    while length(out) < ntokens
        forward!(st, m, length(prompt) + length(out) - 1)
        greedy!(st)
        push!(out, Int(only(Array(st.row))))
    end
    return out, (time_ns() - t0) / 1.0e9
end

function speculate(sp)
    AnviLLM.start!(sp, prompt)
    AMDGPU.synchronize()
    out = [sp.history[end]]
    t0 = time_ns()
    while length(out) < ntokens
        append!(out, AnviLLM.cycle!(sp))
    end
    return out[1:ntokens], (time_ns() - t0) / 1.0e9
end

function report(name, runs, ref, extra = "")
    rate = median([(ntokens - 1) / t for (_, t) in runs])
    same = all(o == ref for (o, _) in runs)
    @printf("%-8s %7.2f tok/s  %s%s\n", name, rate, same ? "output equal" : "OUTPUT DIFFERS", extra)
    open(joinpath(outdir, "speculate_$(key == "qwen27b" ? "" : key * "_")$(depth)$(tag)_$(name).json"), "w") do io
        println(io, "{\"depth\":$depth,\"config\":\"$name\",\"ntokens\":$ntokens,\"tokens_per_s\":$rate,\"output_equal\":$same$(isempty(extra) ? "" : ",\"detail\":\"$extra\"")}")
    end
    return rate
end

plain()
runs = [plain() for _ in 1:3]
ref = runs[1][1]
base = report("plain", runs, ref)
for nmax in nmaxs
    sp = Speculator(m, head, st, ds; nmax)
    speculate(sp)
    local runs = [speculate(sp) for _ in 1:3]
    rate = report("nmax$nmax", runs, ref, @sprintf(" accepted %.1f%% of proposals, %.3f tokens/cycle, %.2fx plain", 100 * sp.accepted / max(sp.drafted, 1), (sp.accepted + sp.cycles) / max(sp.cycles, 1), median([(ntokens - 1) / t for (_, t) in runs]) / base))
    release!(sp)
end
