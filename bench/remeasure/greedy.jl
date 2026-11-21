# Greedy continuation of prompts by AnviLLM, in the output format of greedy_llamacpp.cpp: per
# prompt file, the prompt's token ids (`tokenize` puts the BOS first when the vocabulary adds
# one), the `n_gen` greedy ids, and at each generated position the gap between the largest
# and second-largest logit. CACHE (environment) is the key and value cache type, llama.cpp's names, one for both
# or `k,v` (default `f16`).
#
#   julia --project=bench bench/remeasure/greedy.jl model.gguf n_gen prompt.txt...
using AnviLLM, GGUFForge, AMDGPU

const CACHE_NAMES = Dict(
    "f32" => F32Format(), "f16" => F16Format(), "q8_0" => Q8_0Format(), "q4_0" => Q4_0Format(),
    "q4_1" => Q4_1Format(), "q5_0" => Q5_0Format(), "q5_1" => Q5_1Format(), "iq4_nl" => IQ4_NLFormat(), "f8_e4m3" => F8E4M3Format(),
)
cache_names = split(get(ENV, "CACHE", "f16"), ",")
cache_k, cache_v = CACHE_NAMES[first(cache_names)], CACHE_NAMES[last(cache_names)]
path, n_gen, prompts = ARGS[1], parse(Int, ARGS[2]), ARGS[3:end]

f = read_gguf(path)
tok = GGUFTokenizer(f)
m = load_model(f, ROCArray; cache_k, cache_v)
for p in prompts
    ids = Int32.(tokenize(tok, read(p, String)))
    st = ModelState(m, ROCArray; nctx = length(ids) + n_gen + 16, cache_k, cache_v, chunk = 512)
    logits = Array(prefill!(st, m, ids, 0))
    gen, gap = Int32[], Float32[]
    for g in 0:(n_gen - 1)
        best, second = partialsortperm(logits, 1:2; rev = true)
        push!(gen, best - 1)
        push!(gap, logits[best] - logits[second])
        forward!(st, m, Int32(best - 1), length(ids) + g)
        logits = Array(st.logits)
    end
    println(join(ids, ','))
    println(join(gen, ','))
    println(join((string(round(x; digits = 4)) for x in gap), ','))
    release!(st)
end
