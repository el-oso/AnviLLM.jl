# Greedy agreement of AnviLLM with llama.cpp, judged against a Float64 reference.
#
#   julia +1.13 --threads=8 --project=ENV bench/cuda/agree.jl MODEL.gguf [NTOKENS]
#
# For each of the six prompts of bench/nano/prompts, the raw text (no chat template; one trailing newline
# dropped, as `llama-completion -f` does; BOS added) is tokenized and NTOKENS (256) are decoded greedily by
#   1. `llama-completion --temp 0`, whose verbose prompt lists the token ids it fed (they must equal AnviLLM's), and
#   2. AnviLLM with a chunk of 8 on the device, keeping every step's logits.
# Both stop at an end-of-generation token. The generated texts are compared byte by byte; the first byte that
# differs is mapped to the AnviLLM token covering it, the first divergence. The comparison of that prompt ends
# there (the two engines continue from different texts), and the number of tokens that matched is reported.
#
# A first divergence is judged against the Float64 forward pass of the prompt and AnviLLM's tokens before it
# (bench/remeasure/qwen35_f64_math.jl for qwen35 and qwen35moe, gemma4_f64_math.jl for gemma4; any other
# architecture is an error before anything runs). With ℓA AnviLLM's logits at that position, ℓ64 the Float64
# logits, a AnviLLM's token and f the Float64 argmax, the divergence passes when a == f or
#     ℓ64[f] - ℓ64[a] <= B,   B = 2 max_{t in T} |e_t|,   e_t = (ℓA[t] - ℓ64[t]) - mean_{s in T}(ℓA[s] - ℓ64[s]),
# where T holds the 64 tokens of largest ℓ64 other than a and f: B is the largest error AnviLLM makes on the
# competing tokens at that position (after the common offset, which no argmax sees), once for each of the two
# logits. a and f are left out of T because ℓ64[f] - ℓ64[a] <= |e_a| + |e_f| holds whenever AnviLLM ranks a above
# f, so a bound that includes their own errors would pass every divergence. Anything else fails, and the script
# fails after all prompts have been judged. The Float64 passes run on the CPU after the model is released.
#
# Environment: LLAMA_COMPLETION (default ~/Documents/claude/ext-build/llama.cpp/build/bin/llama-completion),
# AGREE_DEVICE (cuda, amdgpu, or cpu), AGREE_PROMPTS (a directory; default bench/nano/prompts), AGREE_OUT (a
# directory: when set, NAME.llama.txt gets llama.cpp's generated text and NAME.ids two lines of comma-separated ids,
# the prompt and AnviLLM's generated tokens), ANVILLM_LIBGGML_BASE (the libggml-base the Float64 passes dequantize
# with; see `AnviLLM.libggml_base`).
# llama.cpp runs first for every prompt and exits, so the two engines never hold the card together.
using AnviLLM, GGUFForge, LinearAlgebra, Printf, Statistics

const DEVICE = get(ENV, "AGREE_DEVICE", "cuda")
if DEVICE == "cuda"
    using CUDA
    const DevArray = CuArray
elseif DEVICE == "amdgpu"
    using AMDGPU
    const DevArray = ROCArray
elseif DEVICE == "cpu"
    using KernelAbstractions
    const DevArray = Array
else
    error("AGREE_DEVICE is $(repr(DEVICE)), not \"cuda\", \"amdgpu\" or \"cpu\"")
end

module F64Qwen35
    include(joinpath(@__DIR__, "..", "remeasure", "qwen35_f64_math.jl"))
end
module F64Gemma4
    include(joinpath(@__DIR__, "..", "remeasure", "gemma4_f64_math.jl"))
end

const PROMPTS = ["dispatch_types_03", "performance_05", "metaprogramming_02", "strings_io_dates_04", "lessons_07", "linalg_sparse_02"]
const F64_ARCHS = ("qwen35", "qwen35moe", "gemma4")
const NCOMPETE = 64

# The ids listed under "number of tokens in prompt = N" in `llama-completion --verbose-prompt`'s log.
# Each line has a timestamp and level prefix (`0.04.170.620 I `) in the log.
function verbose_prompt_ids(log::AbstractString)
    m = match(r"number of tokens in prompt = (\d+)\n", log)
    isnothing(m) && error("the llama.cpp log has no \"number of tokens in prompt\" line")
    n = parse(Int, m[1])
    ids = [parse(Int, c[1]) for c in eachmatch(r"^(?:\S+ [A-Z] )? *(\d+) -> '"m, SubString(log, m.offset + ncodeunits(m.match)))]
    length(ids) >= n || error("the llama.cpp log lists $(length(ids)) prompt tokens, not $n")
    return ids[1:n]
end

# Length of the common prefix of two byte vectors.
function common_prefix(a, b)
    n = min(length(a), length(b))
    k = findfirst(i -> a[i] != b[i], 1:n)
    return isnothing(k) ? n : k - 1
end

# Index of the first token of `pieces` whose bytes reach past byte `b`; `length(pieces) + 1` when none does.
function token_past(pieces, b)
    n = 0
    for (k, p) in pairs(pieces)
        n += length(p)
        n > b && return k
    end
    return length(pieces) + 1
end

# First differing generated token between AnviLLM's `pieces` (one byte vector per token) and llama.cpp's text:
# `nothing` when the texts are equal, else the 1-based index of the AnviLLM step at which they part (one past the
# last step when AnviLLM's text is a prefix of llama.cpp's).
function first_divergence(pieces, llama_text)
    mine = reduce(vcat, pieces; init = UInt8[])
    b = common_prefix(mine, llama_text)
    b == length(mine) == length(llama_text) && return nothing
    return token_past(pieces, b)
end

# Greedy tokens after `ids` and the logits each was chosen from (host copies). Stops after an end-of-generation
# token or `n` tokens.
function greedy_run(m, DevArray, ids, n, eog)
    st = ModelState(m, DevArray; nctx = length(ids) + n + 16, chunk = 8)
    logits = Array(prefill!(st, m, ids, 0))
    gen, steps = Int32[], Vector{Vector{Float32}}()
    for g in 0:(n - 1)
        b = argmax(logits)
        push!(gen, b - 1)
        push!(steps, logits)
        (b - 1) in eog && break
        forward!(st, m, Int32(b - 1), length(ids) + g)
        logits = Array(st.logits)
    end
    release!(st)
    return gen, steps
end

# All Float64 logits (index i is token i - 1) at the last position of `ids`.
function reference_logits(f, ids)
    arch = f.metadata["general.architecture"]
    if arch in ("qwen35", "qwen35moe")
        return F64Qwen35.head_logits(f, F64Qwen35.reference_hidden(f, ids; verbose = false)[:, end])
    elseif arch == "gemma4"
        h = F64Gemma4.reference_hidden(f, ids; verbose = false)[:, end]
        return F64Gemma4.head_logits(f, h; softcap = Float64(f.metadata["gemma4.final_logit_softcapping"]))
    end
    error("no Float64 reference for the model family $(repr(arch))")
end

# The verdict at a first divergence (see the header): `la` AnviLLM's logits, `lf` the Float64 logits, `a` AnviLLM's
# token (0-based). Returns the Float64 argmax `top` (0-based), its Float64 lead `gap` over `a`, the bound `bound`,
# and `pass`.
function judge(la, lf, a; ncompete = NCOMPETE)
    axes(la) == axes(lf) || throw(DimensionMismatch("AnviLLM has $(length(la)) logits, the reference $(length(lf))"))
    f = argmax(lf)
    ia = firstindex(lf) + a
    rest = filter(t -> t != ia && t != f, partialsortperm(lf, 1:min(ncompete + 2, length(lf)); rev = true))
    rest = rest[1:min(ncompete, end)]
    isempty(rest) && error("the vocabulary has no competing tokens")
    d = [la[t] - lf[t] for t in rest]
    bound = 2 * maximum(abs, d .- mean(d))
    gap = lf[f] - lf[ia]
    return (; top = f - firstindex(lf), gap, bound, pass = f == ia || gap <= bound)
end

function llama_run(bin, model, prompt_file, n, dir)
    out, err = joinpath(dir, "out.txt"), joinpath(dir, "err.txt")
    cmd = `$bin -m $model -f $prompt_file -n $n --temp 0 --repeat-penalty 1.0 -ngl 99 -c 2048 -no-cnv --no-display-prompt --verbose-prompt`
    run(pipeline(cmd; stdout = out, stderr = err))
    return read(out), read(err, String)
end

function main(model, n)
    root = joinpath(@__DIR__, "..", "..")
    prompts = get(ENV, "AGREE_PROMPTS", joinpath(root, "bench", "nano", "prompts"))
    bin = get(ENV, "LLAMA_COMPLETION", joinpath(homedir(), "Documents", "claude", "ext-build", "llama.cpp", "build", "bin", "llama-completion"))
    isfile(bin) || error("$bin is missing; run bench/cuda/build_llamacpp.sh")
    f = read_gguf(model)
    arch = f.metadata["general.architecture"]
    arch in F64_ARCHS || error("no Float64 reference for the model family $(repr(arch)) (have: $(join(F64_ARCHS, ", ")))")
    BLAS.set_num_threads(Threads.nthreads())

    llama = Dict{String, Tuple{Vector{UInt8}, String}}()
    for name in PROMPTS
        t0 = time()
        mktempdir() do dir
            llama[name] = llama_run(bin, model, joinpath(prompts, name * ".txt"), n, dir)
        end
        @printf("llama.cpp %s: %.1f s\n", name, time() - t0)
        flush(stdout)
    end

    tok = GGUFTokenizer(f)
    eog = Set(Int(f.metadata[k]) for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id") if haskey(f.metadata, k))
    t0 = time()
    m = load_model(f, DevArray; nctx = 4096)
    @printf("load %.1f s\n", time() - t0)
    # Per divergent prompt: prompt ids, AnviLLM's tokens up to and including the divergent one, its logits there.
    pending = Tuple{String, Vector{Int}, Vector{Int32}, Vector{Float32}}[]
    for name in PROMPTS
        text = read(joinpath(prompts, name * ".txt"), String)
        endswith(text, "\n") && (text = chop(text))
        ids = Int.(tokenize(tok, text; parse_special = true, add_special = true))
        text_llama, log = llama[name]
        theirs = verbose_prompt_ids(log)
        theirs == ids || error("$name: llama.cpp fed $(length(theirs)) prompt tokens, AnviLLM $(length(ids)); first difference at index $(common_prefix(theirs, ids) + 1)")
        t0 = time()
        gen, steps = greedy_run(m, DevArray, Int32.(ids), n, eog)
        pieces = [detokenize!(UInt8[], tok, (t,); special = false) for t in gen]
        if haskey(ENV, "AGREE_OUT")
            write(joinpath(ENV["AGREE_OUT"], name * ".llama.txt"), text_llama)
            write(joinpath(ENV["AGREE_OUT"], name * ".ids"), join(ids, ',') * "\n" * join(gen, ',') * "\n")
        end
        k = first_divergence(pieces, text_llama)
        # Past the end of AnviLLM's text: the divergence is its end-of-generation token (an empty piece), if it
        # stopped on one; otherwise every generated token matched.
        if !isnothing(k) && k > length(gen)
            k = Int(last(gen)) in eog ? length(gen) : nothing
        end
        if isnothing(k)
            @printf("AGREE %s: prompt tokens %d; all %d generated tokens match; %.1f s\n", name, length(ids), length(gen), time() - t0)
        else
            @printf("AGREE %s: prompt tokens %d; first divergence at generated token %d (%d tokens matched); %.1f s\n", name, length(ids), k - 1, k - 1, time() - t0)
            mine = reduce(vcat, pieces; init = UInt8[])
            at = length(reduce(vcat, pieces[1:(k - 1)]; init = UInt8[]))
            window(v) = repr(String(v[max(1, at - 20 + 1):min(end, at + 20)]))
            println("  AnviLLM  : ", window(mine), "\n  llama.cpp: ", window(text_llama))
            push!(pending, (name, ids, gen[1:k], steps[k]))
        end
        flush(stdout)
    end
    release!(m)
    m = nothing
    GC.gc(true)

    piece(t) = repr(String(detokenize!(UInt8[], tok, (t,); special = false)))
    fails = String[]
    for (name, ids, gen, la) in pending
        t0 = time()
        lf = reference_logits(f, vcat(ids, Int.(gen[1:(end - 1)])))
        a = Int(gen[end])
        v = judge(la, lf, a)
        verdict = v.pass ? "PASS" : "FAIL"
        v.pass || push!(fails, name)
        @printf(
            "VERDICT %s %s: generated token %d, AnviLLM %s (Float64 %.4f), Float64 argmax %s (%.4f); Float64 lead %.4f, bound %.4f; %.1f s\n",
            verdict, name, length(gen) - 1, piece(a), lf[a + 1], piece(v.top), lf[v.top + 1], v.gap, v.bound, time() - t0
        )
        flush(stdout)
    end
    isempty(fails) || error("divergences where AnviLLM leaves the Float64 path beyond its bound: ", join(fails, ", "))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    1 <= length(ARGS) <= 2 || error("usage: agree.jl MODEL.gguf [NTOKENS]")
    main(ARGS[1], length(ARGS) == 2 ? parse(Int, ARGS[2]) : 256)
end
