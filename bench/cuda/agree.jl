# Greedy agreement of AnviLLM on CUDA with llama.cpp.
#
#   julia +1.13 --threads=4 --project=$HOME/Documents/claude/anvillm-cuda-env bench/cuda/agree.jl MODEL.gguf [NTOKENS]
#
# For each of the six prompts of bench/nano/prompts, the raw text (no chat template; one trailing newline
# dropped, as `llama-completion -f` does; BOS added) is tokenized and NTOKENS (256) are decoded greedily by
#   1. `llama-completion --temp 0`, whose verbose prompt lists the token ids it fed (they must equal AnviLLM's), and
#   2. AnviLLM with a chunk of 8 on `CuArray`, which also records every step's top-2 logit gap.
# Both stop at an end-of-generation token. The generated texts are compared byte by byte; the first byte that
# differs is mapped to the token covering it. A first divergence is a near-tie when AnviLLM's top-2 gap over its
# largest logit is at most 2 * TOL (each side may be TOL off in opposite directions); anything else is a bug and
# makes the script fail after all prompts have been compared.
#
# Environment: LLAMA_COMPLETION (default ~/Documents/claude/ext-build/llama.cpp/build/bin/llama-completion),
# TOL (1e-4, the relative tolerance of the speculation tests at chunks up to COLS_MAX), AGREE_DEVICE
# (cuda, amdgpu, or cpu for a check on a synthetic model), AGREE_PROMPTS (a directory; default bench/nano/prompts),
# AGREE_OUT (a directory: when set, NAME.llama.txt gets llama.cpp's generated text and NAME.ids two lines of
# comma-separated ids, the prompt and AnviLLM's generated tokens).
# llama.cpp runs first for every prompt and exits, so the two engines never hold the card together.
using AnviLLM, GGUFForge, Printf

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

const PROMPTS = ["dispatch_types_03", "performance_05", "metaprogramming_02", "strings_io_dates_04", "lessons_07", "linalg_sparse_02"]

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
# last step when AnviLLM stopped first).
function first_divergence(pieces, llama_text)
    mine = reduce(vcat, pieces; init = UInt8[])
    b = common_prefix(mine, llama_text)
    b == length(mine) == length(llama_text) && return nothing
    return token_past(pieces, b)
end

# Greedy tokens after `ids`, each step's top-2 logit gap over the largest logit, and the logits' largest value.
# Stops after an end-of-generation token or `n` tokens.
function greedy_run(m, DevArray, ids, n, eog)
    st = ModelState(m, DevArray; nctx = length(ids) + n + 16, chunk = 8)
    logits = Array(prefill!(st, m, ids, 0))
    gen, gaps = Int32[], Float64[]
    for g in 0:(n - 1)
        b, s = partialsortperm(logits, 1:2; rev = true)
        push!(gen, b - 1)
        push!(gaps, (logits[b] - logits[s]) / maximum(abs, logits))
        (b - 1) in eog && break
        forward!(st, m, Int32(b - 1), length(ids) + g)
        logits = Array(st.logits)
    end
    release!(st)
    return gen, gaps
end

function llama_run(bin, model, prompt_file, n, dir)
    out, err = joinpath(dir, "out.txt"), joinpath(dir, "err.txt")
    cmd = `$bin -m $model -f $prompt_file -n $n --temp 0 --repeat-penalty 1.0 -ngl 99 -c 2048 -no-cnv --no-display-prompt --verbose-prompt`
    run(pipeline(cmd; stdout = out, stderr = err))
    return read(out), read(err, String)
end

function main(model, n, tol)
    root = joinpath(@__DIR__, "..", "..")
    prompts = get(ENV, "AGREE_PROMPTS", joinpath(root, "bench", "nano", "prompts"))
    bin = get(ENV, "LLAMA_COMPLETION", joinpath(homedir(), "Documents", "claude", "ext-build", "llama.cpp", "build", "bin", "llama-completion"))
    isfile(bin) || error("$bin is missing; run bench/cuda/build_llamacpp.sh")
    llama = Dict{String, Tuple{Vector{UInt8}, String}}()
    for name in PROMPTS
        t0 = time()
        mktempdir() do dir
            llama[name] = llama_run(bin, model, joinpath(prompts, name * ".txt"), n, dir)
        end
        @printf("llama.cpp %s: %.1f s\n", name, time() - t0)
        flush(stdout)
    end

    f = read_gguf(model)
    tok = GGUFTokenizer(f)
    eog = Set(Int(f.metadata[k]) for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id") if haskey(f.metadata, k))
    t0 = time()
    m = load_model(f, DevArray; nctx = 4096)
    @printf("load %.1f s\n", time() - t0)
    bugs = String[]
    for name in PROMPTS
        text = read(joinpath(prompts, name * ".txt"), String)
        endswith(text, "\n") && (text = chop(text))
        ids = Int.(tokenize(tok, text; parse_special = true, add_special = true))
        text_llama, log = llama[name]
        theirs = verbose_prompt_ids(log)
        theirs == ids || error("$name: llama.cpp fed $(length(theirs)) prompt tokens, AnviLLM $(length(ids)); first difference at index $(common_prefix(theirs, ids) + 1)")
        t0 = time()
        gen, gaps = greedy_run(m, DevArray, Int32.(ids), n, eog)
        pieces = [detokenize!(UInt8[], tok, (t,); special = false) for t in gen]
        if haskey(ENV, "AGREE_OUT")
            write(joinpath(ENV["AGREE_OUT"], name * ".llama.txt"), text_llama)
            write(joinpath(ENV["AGREE_OUT"], name * ".ids"), join(ids, ',') * "\n" * join(gen, ',') * "\n")
        end
        k = first_divergence(pieces, text_llama)
        if isnothing(k)
            @printf("AGREE %s: prompt tokens %d; %d generated tokens equal; %.1f s\n", name, length(ids), length(gen), time() - t0)
        else
            gap = gaps[min(k, length(gaps))]
            kind = gap <= 2tol ? "near-tie" : "BUG"
            kind == "BUG" && push!(bugs, name)
            @printf("AGREE %s: prompt tokens %d; first divergence at generated token %d of %d; top-2 gap %.3e of the largest logit (2 TOL = %.1e): %s\n", name, length(ids), k - 1, length(gen), gap, 2tol, kind)
            mine = reduce(vcat, pieces; init = UInt8[])
            at = length(reduce(vcat, pieces[1:(k - 1)]; init = UInt8[]))
            window(v) = repr(String(v[max(1, at - 20 + 1):min(end, at + 20)]))
            println("  AnviLLM  : ", window(mine), "\n  llama.cpp: ", window(text_llama))
        end
        flush(stdout)
    end
    release!(m)
    isempty(bugs) || error("divergences that are not near-ties: ", join(bugs, ", "))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    1 <= length(ARGS) <= 2 || error("usage: agree.jl MODEL.gguf [NTOKENS]")
    main(ARGS[1], length(ARGS) == 2 ? parse(Int, ARGS[2]) : 256, parse(Float64, get(ENV, "TOL", "1.0e-4")))
end
