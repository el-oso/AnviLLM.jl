# Perplexity with llama-perplexity's chunking and scoring, on the GPU, without materializing a
# chunk's logits.
#
#   julia --project=bench bench/remeasure/ppl.jl <model> <text.txt> <llama-tokens.i32> <outdir> <ctx:chunks>...
#
# Each chunk is `ctx` consecutive tokens of the text's token ids (the file is llama.cpp's
# tokenization, checked against ours). A BOS replaces the chunk's first token when the
# vocabulary adds one. Only the second half is scored: the positions `ctx/2 .. ctx-2` predict
# the tokens after them, `ctx - ctx/2 - 1` per chunk. The per-token negative log-likelihoods
# (Float32, chunk after chunk) go to <outdir>/anvillm_<model>_<ctx>.nll.f32 and a summary line
# to <outdir>/anvillm_ppl_summary.txt. CACHE (environment) is the key and value cache type,
# llama.cpp's names, one for both or `k,v` (default `f16`); a cache other than f16 adds
# `_<k>_<v>` to the file names.
using AnviLLM, GGUFForge, AMDGPU, Statistics, KernelAbstractions, Random

const MODELS = Dict(
    "31b" => "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
    "26b" => "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
    "qwen27b" => "Qwen3.8-27B-pi-Q4_K_M.gguf",
    "35b" => "Ornith-1.5-35B-Q4_K_M.gguf",
    "muse" => "muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
    "fcfusion" => "davidau/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf",
    "brilliance" => "davidau/Qwen3.8-27B-Turbo-Brilliance-50X-RI-NEO-MAX-MTP-Q4_K_M.gguf",
)
name, textfile, tokfile, outdir = ARGS[1:4]
const CACHE_NAMES = Dict(
    "f32" => F32Format(), "f16" => F16Format(), "q8_0" => Q8_0Format(), "q4_0" => Q4_0Format(),
    "q4_1" => Q4_1Format(), "q5_0" => Q5_0Format(), "q5_1" => Q5_1Format(), "iq4_nl" => IQ4_NLFormat(), "f8_e4m3" => F8E4M3Format(),
)
cache_names = split(get(ENV, "CACHE", "f16"), ",")
cache_k, cache_v = CACHE_NAMES[first(cache_names)], CACHE_NAMES[last(cache_names)]
tag = cache_names == ["f16"] ? "" : "_$(first(cache_names))_$(last(cache_names))"
cases = [(parse(Int, first(split(a, ':'))), parse(Int, last(split(a, ':')))) for a in ARGS[5:end]]
mkpath(outdir)

f = read_gguf(joinpath("/home/el_oso/Documents/claude/ornith15/models", MODELS[name]))
tok = GGUFTokenizer(f)
ids = Int32.(reinterpret(Int32, read(tokfile)))
ours = tokenize(tok, read(textfile, String))
ours == ids || error("token ids differ from llama.cpp's: $(length(ours)) vs $(length(ids)), first mismatch at $(something(findfirst(splat(!=), collect(zip(ours, ids))), "the end of the shorter"))")
println("tokenization identical to llama.cpp: $(length(ids)) ids")
m = load_model(f, ROCArray)
V = m.output.w.M
n = m.nembd
c = m.output.softcap
L = ROCArray{Float32}(undef, V, 128)


# One workgroup per column of `L` (V values): out[col] = -log softmax(c * tanh(L / c))[target[col] + 1]
# (no cap when c == 0), with the reductions in Float32 across 256 threads.
@kernel function nll_kernel!(out, @Const(L), @Const(target), V, c)
    col = @index(Group, Linear)
    t = @index(Local, Linear)
    red = @localmem Float32 256
    base = (col - 1) * V
    mx = -Inf32
    for i in t:256:V
        x = L[base + i]
        x = iszero(c) ? x : c * tanh(x / c)
        mx = max(mx, x)
    end
    red[t] = mx
    @synchronize
    stride = 128
    while stride >= 1
        t <= stride && (red[t] = max(red[t], red[t + stride]))
        @synchronize
        stride >>= 1
    end
    gmax = red[1]
    @synchronize
    s = 0.0f0
    for i in t:256:V
        x = L[base + i]
        x = iszero(c) ? x : c * tanh(x / c)
        s += exp(x - gmax)
    end
    red[t] = s
    @synchronize
    stride = 128
    while stride >= 1
        t <= stride && (red[t] += red[t + stride])
        @synchronize
        stride >>= 1
    end
    if t == 1
        x = L[base + target[col] + 1]
        x = iszero(c) ? x : c * tanh(x / c)
        out[col] = gmax + log(red[1]) - x
    end
end

const NLL_OUT = ROCArray{Float32}(undef, 128)
const NLL_TGT = ROCArray{Int32}(undef, 128)

# NLL of `targets` (0-based ids) for the positions whose normalized outputs are columns
# `cols` of `st.pre.h`. All device buffers are allocated once: no allocation between kernels.
function nll_cols(st, cols, targets)
    out = Float32[]
    for blk in Iterators.partition(eachindex(cols), 128)
        T = length(blk)
        for g in Iterators.partition(1:T, 4)
            y = view(vec(L), ((first(g) - 1) * V + 1):(last(g) * V))
            x = view(st.pre.h, ((cols[blk[first(g)]] - 1) * n + 1):((cols[blk[last(g)]]) * n))
            matvec_cols!(y, m.output.w, x, length(g))
        end
        AMDGPU.synchronize()
        copyto!(NLL_TGT, 1, Int32.(targets[blk]), 1, T)
        AMDGPU.synchronize()
        nll_kernel!(ROCBackend(), 256)(NLL_OUT, L, NLL_TGT, V, c; ndrange = 256 * T)
        AMDGPU.synchronize()
        append!(out, Array(view(NLL_OUT, 1:T)))
    end
    return out
end

for (ctx, nchunk) in cases
    nchunk = min(nchunk, length(ids) ÷ ctx)
    first_scored = ctx ÷ 2
    st = ModelState(m, ROCArray; nctx = ctx, cache_k, cache_v, chunk = 512)
    nll = Float32[]
    t0 = time()
    for ch in 0:(nchunk - 1)
        chunk = ids[(ch * ctx + 1):((ch + 1) * ctx)]
        tok.add_bos && (chunk[1] = tok.bos)
        # PERTURB=f replaces the tokens after fraction f of each chunk with random ids: the NLLs
        # before that position must not change (causality check).
        pf = parse(Float64, get(ENV, "PERTURB", "0"))
        pf > 0 && (cut = round(Int, ctx * pf); chunk[(cut + 1):end] .= rand(Xoshiro(ch), Int32(1000):Int32(100000), ctx - cut))
        part = Float32[]
        reset!(st)  # clears the recurrent layers' state; attention caches are overwritten from position 0
        prefill!(
            st, m, chunk; on_chunk = (st, rng) -> begin
                lo = max(first(rng), first_scored + 1)
                hi = min(last(rng), ctx - 1)
                lo > hi && return
                cols = (lo - first(rng) + 1):(hi - first(rng) + 1)
                append!(part, nll_cols(st, cols, chunk[(lo + 1):(hi + 1)]))
            end
        )
        append!(nll, part)
        println("ctx $ctx chunk $(ch + 1)/$nchunk: nll range $(extrema(part)), ppl so far $(exp(mean(Float64, nll))) ($(round(time() - t0; digits = 1)) s)")
        flush(stdout)
    end
    @assert length(nll) == nchunk * (ctx - first_scored - 1)
    write(joinpath(outdir, "anvillm_$(name)$(tag)_$(ctx)$(haskey(ENV, "PERTURB") ? "_perturb" : "").nll.f32"), nll)
    line = "$name$tag ctx=$ctx chunks=$nchunk count=$(length(nll)) ppl=$(exp(mean(Float64, nll))) seconds=$(round(time() - t0; digits = 1))"
    open(io -> println(io, line), joinpath(outdir, "anvillm_ppl_summary.txt"), "a")
    println(line)
    flush(stdout)
    release!(st)
end
