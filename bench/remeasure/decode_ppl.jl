# Perplexity of decode steps deep in a context: the text's first `depth` tokens through
# `prefill!`, then the next `n` tokens one `forward!` step at a time (each step's logits score
# the token after it). Prompt chunks and single-token steps run different kernels, so this
# checks the decode kernels at depth, which `ppl.jl` (all prompt chunks) does not.
#
#   julia --project=bench bench/remeasure/decode_ppl.jl <model> <llama-tokens.i32> <out.f32> <n> <depth>...
#
# `model` is a key of ppl.jl's table. Prints the perplexity of each depth's `n` tokens and
# writes every step's negative log-likelihood (Float32, depth after depth) to `out.f32`, for
# comparing two builds token by token. CACHE (environment) is the key and value cache type,
# llama.cpp's names, one for both or `k,v` (default `f16`).
using AnviLLM, GGUFForge, AMDGPU, Statistics, Printf

const MODELS = Dict(
    "qwen27b" => "Qwen3.8-27B-pi-Q4_K_M.gguf",
    "35b" => "Ornith-1.5-35B-Q4_K_M.gguf",
    "muse" => "muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
    "fcfusion" => "davidau/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf",
    "brilliance" => "davidau/Qwen3.8-27B-Turbo-Brilliance-50X-RI-NEO-MAX-MTP-Q4_K_M.gguf",
)
name, tokfile, out = ARGS[1:3]
n = parse(Int, ARGS[4])
depths = parse.(Int, ARGS[5:end])
ids = Int32.(reinterpret(Int32, read(tokfile)))
f = read_gguf(joinpath("/home/el_oso/Documents/claude/ornith15/models", MODELS[name]))
const CACHE_NAMES = Dict(
    "f32" => F32Format(), "f16" => F16Format(), "q8_0" => Q8_0Format(), "q4_0" => Q4_0Format(),
    "q4_1" => Q4_1Format(), "q5_0" => Q5_0Format(), "q5_1" => Q5_1Format(), "iq4_nl" => IQ4_NLFormat(), "f8_e4m3" => F8E4M3Format(),
)
cache_names = split(get(ENV, "CACHE", "f16"), ",")
cache_k, cache_v = CACHE_NAMES[first(cache_names)], CACHE_NAMES[last(cache_names)]
m = load_model(f, ROCArray; cache_k, cache_v)
st = ModelState(m, ROCArray; nctx = maximum(depths) + n + 1, chunk = 512, cache_k, cache_v)

# -log softmax(logits)[target + 1], in Float64 on the host.
function nll(logits, target)
    l = Float64.(Array(logits))
    mx = maximum(l)
    return mx + log(sum(exp.(l .- mx))) - l[target + 1]
end

all_nll = Float32[]
for d in depths
    reset!(st)
    lg = prefill!(st, m, view(ids, 1:d), 0)
    part = Float64[]
    for k in 0:(n - 1)
        push!(part, nll(lg, ids[d + k + 1]))
        lg = forward!(st, m, ids[d + k + 1], d + k)
    end
    append!(all_nll, Float32.(part))
    @printf("%s depth %d: decode perplexity of the next %d tokens %.6f\n", name, d, n, exp(mean(part)))
    flush(stdout)
end
write(out, all_nll)
# Freed before exit: a model still on the device at exit can leave the process spinning in
# hipStreamDestroy from a finalizer.
release!(st)
release!(m)
AMDGPU.synchronize()
