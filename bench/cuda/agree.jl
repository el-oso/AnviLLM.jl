# Greedy agreement of AnviLLM with llama.cpp, judged against a Float64 reference.
#
#   julia +1.13 --threads=8 --project=ENV bench/cuda/agree.jl MODEL.gguf [NTOKENS]
#   julia +1.13 --threads=8 --project=ENV bench/cuda/agree.jl --judge DIR     (the verdicts of AGREE_SAVE files)
#
# For each of the six prompts of bench/nano/prompts, the raw text (no chat template; one trailing newline
# dropped, as `llama-completion -f` does; BOS added) is tokenized and NTOKENS (256) are decoded greedily by
#   1. `llama-completion --temp 0`, whose verbose prompt lists the token ids it fed (they must equal AnviLLM's) and
#      whose `--prompt-cache-all` session file holds the prompt and every generated token id, and
#   2. AnviLLM with a chunk of 8 (AGREE_UBATCH when set) on the device, keeping every step's logits.
# The session file makes llama.cpp decode its prompt in two parts (all but the last token, then the last) so that
# it can save the state between them; AnviLLM runs the same two parts (`prefill!` of all but the last token, then
# `forward!` of the last), and both engines then decode one token at a time. llama.cpp's stdout ends with what it
# writes after the text (" [end of text]\n"
# after an end-of-generation token, the session file line, a blank line); that is removed, and the generated ids
# must detokenize to the rest. Both engines stop at an end-of-generation token. The generated token ids are
# compared; the first that differs is the first divergence. The texts are also compared byte by byte, and a byte
# divergence at another token is reported (the same text in other tokens). The comparison of a prompt ends at its
# first divergence (the two engines continue from different texts), and the number of tokens that matched is
# reported.
#
# A first divergence is judged against the Float64 forward pass of the prompt and AnviLLM's tokens before it
# (bench/remeasure/qwen35_f64_math.jl for qwen35 and qwen35moe, gemma4_f64_math.jl for gemma4, dory2_f64_math.jl for
# dory2; any other architecture is an error before anything runs). With ℓA AnviLLM's logits at that position, ℓ64 the Float64
# logits, a AnviLLM's token and f the Float64 argmax, the divergence passes when B <= BOUND_MAX and either a == f or
#     ℓ64[f] - ℓ64[a] <= B,   B = 2 max_{t in T} |e_t|,   e_t = (ℓA[t] - ℓ64[t]) - mean_{s in T}(ℓA[s] - ℓ64[s]),
# where T holds the 64 tokens of largest ℓ64 other than a and f. B is measured, not derived: the largest error
# AnviLLM makes on the competing tokens at that position (after the common offset, which no argmax sees), once for
# each of the two logits, so it grows with AnviLLM's own error. The ceiling BOUND_MAX = 1 logit (a factor e in a
# token's probability) keeps a forward pass that is wrong everywhere from passing on its own large B. a and f are
# left out of T because ℓ64[f] - ℓ64[a] <= |e_a| + |e_f| holds whenever AnviLLM ranks a above f, so a bound that
# includes their own errors would pass every divergence. Anything else fails, and the script fails after all
# prompts have been judged. The Float64 passes run on the CPU after the model is released.
#
# Environment: LLAMA_COMPLETION (default ~/Documents/claude/ext-build/llama.cpp/build/bin/llama-completion),
# AGREE_DEVICE (cuda, amdgpu, or cpu), AGREE_PROMPTS (a directory; default bench/nano/prompts), AGREE_NAMES (the
# prompts to run, file names in AGREE_PROMPTS without .txt, comma-separated, spaces around a name ignored; default
# the six of bench/nano/prompts), AGREE_CTX (llama.cpp's context, `-c`, a positive number; default 2048, which
# holds a prompt and its tokens up to 2048 in all), AGREE_OUT (a directory: when set, NAME.llama.txt gets
# llama.cpp's generated text and NAME.ids three lines of comma-separated ids: the prompt, AnviLLM's generated
# tokens and llama.cpp's), ANVILLM_LIBGGML_BASE (the libggml-base the Float64 passes dequantize with; see
# `AnviLLM.libggml_base`), AGREE_UBATCH (llama.cpp's `-ub` and AnviLLM's chunk; dory2 only, and required there),
# AGREE_SAVE (an empty or new directory: when set, each first divergence is written to NAME.divergence there,
# their names to `saved`, and the script stops before the Float64 passes; `agree.jl --judge DIR` then judges them
# on the CPU alone, with the same verdict).
#
# dory2: AGREE_LOOPS (default 2) and AGREE_LOOP_KV (per_loop or last_loop; default per_loop) are given to llama.cpp as
# `--override-kv dory2.num_loops=int:K,dory2.recurrent_kv_cache_mode=str:MODE` with `-lv 4` (the library's log, which
# must show both overrides and n_ubatch = AGREE_UBATCH) and
# to `load_model` as `loops` and `loop_kv`. Under last_loop the result depends on the chunk schedule, which is the same
# in both engines and in the Float64 pass at a divergence (`dory2_chunks`): the prompt but its last token in chunks of
# AGREE_UBATCH, then one position at a time. Under per_loop the Float64 pass runs as one chunk; its result does not
# depend on the chunks (test/dory2_tests.jl, "Float64 dory2 pass").
# bench/cuda/agree_selftest.jl tests the comparison and the verdict without a model.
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
module F64Dory2
    include(joinpath(@__DIR__, "..", "remeasure", "dory2_f64_math.jl"))
end

const PROMPTS = if haskey(ENV, "AGREE_NAMES")
    names = String.(strip.(split(ENV["AGREE_NAMES"], ",")))
    any(isempty, names) && error("AGREE_NAMES is $(repr(ENV["AGREE_NAMES"])), which has an empty name")
    names
else
    ["dispatch_types_03", "performance_05", "metaprogramming_02", "strings_io_dates_04", "lessons_07", "linalg_sparse_02"]
end
const CTX = let s = get(ENV, "AGREE_CTX", "2048"), c = tryparse(Int, s)
    !isnothing(c) && c > 0 || error("AGREE_CTX is $(repr(s)), not a positive number of positions")
    c
end
const F64_ARCHS = ("qwen35", "qwen35moe", "gemma4", "dory2")
const NCOMPETE = 64
const BOUND_MAX = 1.0
const SESSION_MAGIC = 0x6767736e      # LLAMA_SESSION_MAGIC ('ggsn') of ca6e2e460's include/llama.h
const SESSION_VERSION = 11            # LLAMA_SESSION_VERSION there

# llama-completion's stdout with what it writes after the generated text removed: " [end of text]\n" after an
# end-of-generation token, then (with --prompt-cache-all) "\nFUNC: saving final output to session file 'PATH'\n",
# then "\n\n" (tools/completion/completion.cpp). Throws when the output does not end that way.
function strip_trailer(out::AbstractVector{UInt8})
    m = match(r"(?: \[end of text\]\n)?\n[^\n]*: saving final output to session file '[^\n]*'\n\n\n\z", String(copy(out)))
    isnothing(m) && error("llama-completion's stdout does not end with the session-file line and blank line it writes after the text")
    return out[1:(m.offset - 1)]
end

# The token ids of a llama.cpp session file (`llama_state_save_file`): magic, version, count, then the ids.
function session_ids(path)
    return open(path) do io
        magic, version = read(io, UInt32), read(io, UInt32)
        magic == SESSION_MAGIC && version == SESSION_VERSION ||
            error("$path is not a llama.cpp session file of version $SESSION_VERSION (magic $(repr(magic)), version $version)")
        n = read(io, UInt32)
        4 * Int(n) <= filesize(path) - 12 || error("$path claims $n token ids, more than its $(filesize(path)) bytes hold")
        Int.(read!(io, Vector{Int32}(undef, n)))
    end
end

# 1-based index of the first generated token where the id sequences `mine` and `theirs` differ; `nothing` when they
# are equal. Throws when one is a proper prefix of the other: both engines generate the same number of tokens unless
# one stops on an end-of-generation token, which the other then differs at.
function first_id_divergence(mine, theirs)
    n = min(length(mine), length(theirs))
    k = findfirst(i -> mine[i] != theirs[i], 1:n)
    isnothing(k) || return k
    length(mine) == length(theirs) && return nothing
    error("one engine's $n generated tokens are a prefix of the other's ($(length(mine)) AnviLLM, $(length(theirs)) llama.cpp)")
end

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
# token or `n` tokens. The prompt runs as llama.cpp's does with a session file: all but its last token through
# `prefill!` in chunks of `chunk`, then the last token alone.
function greedy_run(m, DevArray, ids, n, eog; chunk = 8)
    length(ids) >= 2 || throw(ArgumentError("the prompt has $(length(ids)) tokens; the two-part prompt needs at least 2"))
    st = ModelState(m, DevArray; nctx = length(ids) + n + 16, chunk)
    st.pre.chunk == chunk || error("the state's chunk is $(st.pre.chunk), not $chunk: llama.cpp's ubatch would differ")
    prefill!(st, m, view(ids, 1:(length(ids) - 1)), 0)
    forward!(st, m, last(ids), length(ids) - 1)
    logits = Array(st.logits)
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

# The chunk lengths of the dory2 Float64 pass over the `ntotal` positions of a prompt of `nprompt` tokens and the
# generated tokens after it: under :last_loop the engines' schedule (the prompt but its last token in chunks of
# `ubatch`, then one position at a time), under :per_loop one chunk.
function dory2_chunks(nprompt, ntotal, ubatch, mode)
    2 <= nprompt <= ntotal || throw(ArgumentError("nprompt = $nprompt must be at least 2 and at most ntotal = $ntotal"))
    mode === :per_loop && return [ntotal]
    mode === :last_loop || throw(ArgumentError("mode = :$mode: expected :per_loop or :last_loop"))
    return vcat(length.(Iterators.partition(1:(nprompt - 1), ubatch)), ones(Int, ntotal - nprompt + 1))
end

# All Float64 logits (index i is token i - 1) at the last position of `ids`; for dory2, `loops`, `kv_mode` and the
# chunk lengths `chunk` (`dory2_chunks`).
function reference_logits(f, ids; loops = nothing, kv_mode = nothing, chunk = length(ids))
    arch = f.metadata["general.architecture"]
    if arch == "dory2"
        return F64Dory2.head_logits(f, F64Dory2.reference_hidden(f, ids; loops, kv_mode, chunk, verbose = false)[:, end])
    end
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
function judge(la, lf, a; ncompete = NCOMPETE, bound_max = BOUND_MAX)
    axes(la) == axes(lf) || throw(DimensionMismatch("AnviLLM has $(length(la)) logits, the reference $(length(lf))"))
    f = argmax(lf)
    ia = firstindex(lf) + a
    rest = filter(t -> t != ia && t != f, partialsortperm(lf, 1:min(ncompete + 2, length(lf)); rev = true))
    rest = rest[1:min(ncompete, end)]
    isempty(rest) && error("the vocabulary has no competing tokens")
    d = [la[t] - lf[t] for t in rest]
    bound = 2 * maximum(abs, d .- mean(d))
    gap = lf[f] - lf[ia]
    return (; top = f - firstindex(lf), gap, bound, pass = bound <= bound_max && (f == ia || gap <= bound))
end

# llama.cpp's generated text (trailer removed), its log, and the token ids of its session file.
function llama_run(bin, model, prompt_file, n, dir, extra = ``)
    out, err, session = joinpath(dir, "out.txt"), joinpath(dir, "err.txt"), joinpath(dir, "session.bin")
    cmd = `$bin -m $model -f $prompt_file -n $n --temp 0 --repeat-penalty 1.0 -ngl 99 -c $CTX -no-cnv --no-display-prompt --verbose-prompt --prompt-cache $session --prompt-cache-all $extra`
    run(pipeline(cmd; stdout = out, stderr = err))
    return strip_trailer(read(out)), read(err, String), session_ids(session)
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
    ubatch = haskey(ENV, "AGREE_UBATCH") ? parse(Int, ENV["AGREE_UBATCH"]) : nothing
    chunk = something(ubatch, 8)
    extra = isnothing(ubatch) ? `` : `-ub $ubatch`
    loops, kv_mode, loading = nothing, nothing, (;)
    if arch == "dory2"
        isnothing(ubatch) && error("dory2 needs AGREE_UBATCH: under last_loop the result depends on the chunk schedule")
        loops = parse(Int, get(ENV, "AGREE_LOOPS", "2"))
        kv_mode = Symbol(get(ENV, "AGREE_LOOP_KV", "per_loop"))
        kv_mode in (:per_loop, :last_loop) || error("AGREE_LOOP_KV is $(repr(String(kv_mode))), not per_loop or last_loop")
        extra = `$extra -lv 4 --override-kv dory2.num_loops=int:$loops,dory2.recurrent_kv_cache_mode=str:$kv_mode`
        loading = (; loops, loop_kv = kv_mode)
    elseif haskey(ENV, "AGREE_LOOPS") || haskey(ENV, "AGREE_LOOP_KV") || !isnothing(ubatch)
        # AGREE_UBATCH too: only a dory2 run checks in llama.cpp's log that the ubatch took effect.
        error("AGREE_LOOPS, AGREE_LOOP_KV and AGREE_UBATCH apply to dory2 only, not $(repr(arch))")
    end
    @printf("model %s (%s); chunk and ubatch %s; loops %s, kv mode %s\n", model, arch, isnothing(ubatch) ? "8 (llama.cpp: its default ubatch)" : ubatch, something(loops, "-"), something(kv_mode, "-"))

    llama = Dict{String, Tuple{Vector{UInt8}, String, Vector{Int}}}()
    for name in PROMPTS
        t0 = time()
        mktempdir() do dir
            llama[name] = llama_run(bin, model, joinpath(prompts, name * ".txt"), n, dir, extra)
        end
        @printf("llama.cpp %s: %.1f s\n", name, time() - t0)
        flush(stdout)
    end

    tok = GGUFTokenizer(f)
    eog = Set(Int(f.metadata[k]) for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id") if haskey(f.metadata, k))
    # Prompt and generated ids of llama.cpp, checked against its log and its text before the model loads.
    prompt_ids = Dict{String, Vector{Int}}()
    llama_gen = Dict{String, Vector{Int}}()
    for name in PROMPTS
        text = read(joinpath(prompts, name * ".txt"), String)
        endswith(text, "\n") && (text = chop(text))
        ids = Int.(tokenize(tok, text; parse_special = true, add_special = true))
        text_llama, log, session = llama[name]
        if arch == "dory2"
            for key in ("dory2.num_loops", "dory2.recurrent_kv_cache_mode")
                occursin(Regex("Using metadata override.*'$key'"), log) || error("$name: llama.cpp's log does not show the override of $key")
            end
            occursin(Regex("n_ubatch += $ubatch\n"), log) || error("$name: llama.cpp's log does not show n_ubatch = $ubatch")
        end
        theirs = verbose_prompt_ids(log)
        theirs == ids || error("$name: llama.cpp fed $(length(theirs)) prompt tokens, AnviLLM $(length(ids)); first difference at index $(common_prefix(theirs, ids) + 1)")
        session[1:min(end, length(ids))] == ids || error("$name: llama.cpp's session file does not start with the prompt ids")
        g = session[(length(ids) + 1):end]
        detok = reduce(vcat, [detokenize!(UInt8[], tok, (t,); special = false) for t in g]; init = UInt8[])
        detok == text_llama || error("$name: llama.cpp's generated ids do not detokenize to its text (bytes part at $(common_prefix(detok, text_llama)))")
        prompt_ids[name], llama_gen[name] = ids, g
    end
    t0 = time()
    m = load_model(f, DevArray; nctx = 4096, loading...)
    @printf("load %.1f s\n", time() - t0)
    # Per divergent prompt: prompt ids, AnviLLM's tokens up to and including the divergent one, its logits there.
    pending = Tuple{String, Vector{Int}, Vector{Int32}, Vector{Float32}}[]
    for name in PROMPTS
        ids, theirs = prompt_ids[name], llama_gen[name]
        text_llama = llama[name][1]
        t0 = time()
        gen, steps = greedy_run(m, DevArray, Int32.(ids), n, eog; chunk)
        pieces = [detokenize!(UInt8[], tok, (t,); special = false) for t in gen]
        if haskey(ENV, "AGREE_OUT")
            write(joinpath(ENV["AGREE_OUT"], name * ".llama.txt"), text_llama)
            write(joinpath(ENV["AGREE_OUT"], name * ".ids"), join(ids, ',') * "\n" * join(gen, ',') * "\n" * join(theirs, ',') * "\n")
        end
        k = first_id_divergence(gen, theirs)
        # Cross-check: the token at which the texts part. Past the end of AnviLLM's text it is its
        # end-of-generation token (an empty piece), if it stopped on one; otherwise the texts are equal.
        kb = first_divergence(pieces, text_llama)
        if !isnothing(kb) && kb > length(gen)
            kb = Int(last(gen)) in eog ? length(gen) : nothing
        end
        if isnothing(k)
            @printf("AGREE %s: prompt tokens %d; all %d generated tokens match; %.1f s\n", name, length(ids), length(gen), time() - t0)
        else
            @printf(
                "AGREE %s: prompt tokens %d; first divergence at generated token %d (%d tokens matched), AnviLLM %d, llama.cpp %d %s; %.1f s\n",
                name, length(ids), k - 1, k - 1, gen[k], theirs[k], repr(String(detokenize!(UInt8[], tok, (theirs[k],); special = false))), time() - t0
            )
            mine = reduce(vcat, pieces; init = UInt8[])
            at = length(reduce(vcat, pieces[1:(k - 1)]; init = UInt8[]))
            window(v) = repr(String(v[max(1, at - 20 + 1):min(end, at + 20)]))
            println("  AnviLLM  : ", window(mine), "\n  llama.cpp: ", window(text_llama))
            push!(pending, (name, ids, gen[1:k], steps[k]))
        end
        kb == k || println("  the texts part at generated token ", isnothing(kb) ? "none" : kb - 1, ", the ids at ", isnothing(k) ? "none" : k - 1)
        flush(stdout)
    end
    release!(m)
    m = nothing
    GC.gc(true)

    # Each divergence as the Float64 verdict needs it: the tokens before the divergent one, AnviLLM's token and logits,
    # and the chunk lengths the Float64 pass runs them in.
    divergences = map(pending) do (name, ids, gen, la)
        seq = vcat(ids, Int.(gen[1:(end - 1)]))
        chunks = arch == "dory2" ? dory2_chunks(length(ids), length(seq), chunk, kv_mode) : [length(seq)]
        (; name, model = abspath(model), model_bytes = filesize(model), loops = something(loops, 0), kv_mode = something(kv_mode, :none), seq, a = Int(gen[end]), la, chunks)
    end
    if haskey(ENV, "AGREE_SAVE")
        save_all(ENV["AGREE_SAVE"], divergences)
        return nothing
    end
    judge_all(f, divergences)
    return nothing
end

const DIVERGENCE_MAGIC = 0x61677265  # 'agre'

# Writes each divergence to NAME.divergence in `dir` and their names, one per line, to `dir/saved`, which tells a run
# without divergences from one that saved nothing. A `dir` that holds files is refused: a file of an earlier run would
# be judged with this run's.
function save_all(dir, divergences)
    isdir(dir) && !isempty(readdir(dir)) && error("AGREE_SAVE directory $dir is not empty")
    mkpath(dir)
    for d in divergences
        path = save_divergence(joinpath(dir, d.name * ".divergence"), d)
        @printf("SAVED %s: %d positions, %d Float64 chunks, in %s\n", d.name, length(d.seq), length(d.chunks), path)
    end
    write(joinpath(dir, "saved"), join(d.name * "\n" for d in divergences))
    return nothing
end

# A divergence (see `main`) in a binary file: the magic, then the model path and its size in bytes, the loop count (0
# for a model without loops), the KV mode, the token sequence, AnviLLM's token, its logits and the chunk lengths, each
# array after its length and each string as its bytes after their count.
function save_divergence(path, d)
    open(path, "w") do io
        wstr(s) = (b = Vector{UInt8}(String(s)); write(io, Int64(length(b)), b))
        warr(v) = write(io, Int64(length(v)), v)
        write(io, DIVERGENCE_MAGIC)
        wstr(d.name)
        wstr(d.model)
        write(io, Int64(d.model_bytes))
        write(io, Int64(d.loops))
        wstr(d.kv_mode)
        warr(Int64.(d.seq))
        write(io, Int64(d.a))
        warr(Float32.(d.la))
        warr(Int64.(d.chunks))
    end
    return path
end

function load_divergence(path)
    return open(path) do io
        read(io, UInt32) == DIVERGENCE_MAGIC || error("$path is not a divergence file written by this agree.jl")
        # A count read from a damaged file is checked against the bytes left before anything is allocated or read.
        function rcount(size)
            n = read(io, Int64)
            # Divided rather than `n * size`, which wraps around for a huge count.
            0 <= n <= (filesize(path) - position(io)) ÷ size || error("$path is damaged: a field of $n items runs past the end of the file")
            return n
        end
        rstr() = String(read(io, rcount(1)))
        rarr(T) = read!(io, Vector{T}(undef, rcount(sizeof(T))))
        name, model, model_bytes, loops, kv_mode = rstr(), rstr(), read(io, Int64), read(io, Int64), Symbol(rstr())
        seq, a, la, chunks = rarr(Int64), read(io, Int64), rarr(Float32), rarr(Int64)
        eof(io) || error("$path has bytes after its last field")
        (; name, model, model_bytes = Int(model_bytes), loops = Int(loops), kv_mode, seq = Int.(seq), a = Int(a), la, chunks = Int.(chunks))
    end
end

# The verdict at divergence `d` of the model `f`; prints its line and returns the `judge` result.
function judge_divergence(f, d)
    t0 = time()
    arch = f.metadata["general.architecture"]
    lf = arch == "dory2" ? reference_logits(f, d.seq; d.loops, d.kv_mode, chunk = d.chunks) : reference_logits(f, d.seq)
    v = judge(d.la, lf, d.a)
    # A file without a tokenizer (the self-test's synthetic model) shows token ids.
    tok = haskey(f.metadata, "tokenizer.ggml.model") ? GGUFTokenizer(f) : nothing
    piece(t) = isnothing(tok) ? "id $t" : repr(String(detokenize!(UInt8[], tok, (t,); special = false)))
    @printf(
        "VERDICT %s %s: position %d, AnviLLM %s (Float64 %.4f), Float64 argmax %s (%.4f); Float64 lead %.4f, measured bound %.4f (ceiling %.1f); %d Float64 chunks; %.1f s\n",
        v.pass ? "PASS" : "FAIL", d.name, length(d.seq), piece(d.a), lf[d.a + 1], piece(v.top), lf[v.top + 1], v.gap, v.bound, BOUND_MAX, length(d.chunks), time() - t0
    )
    flush(stdout)
    return v
end

# Judges every divergence and fails after all when any fails.
function judge_all(f, divergences)
    fails = [d.name for d in divergences if !judge_divergence(f, d).pass]
    isempty(fails) || error("divergences where AnviLLM leaves the Float64 path beyond its bound: ", join(fails, ", "))
    return nothing
end

# The verdicts of the divergence files in `dir` (written with AGREE_SAVE), on the CPU.
function judge_saved(dir)
    list = joinpath(dir, "saved")
    isfile(list) || error("$dir has no `saved` list: it was not written by an AGREE_SAVE run")
    files = sort!(filter(endswith(".divergence"), readdir(dir)))
    files == sort!(readlines(list) .* ".divergence") || error("the divergence files in $dir are not the ones its `saved` list names")
    isempty(files) && (println("no divergences saved in ", dir, ": nothing to judge"); return nothing)
    ds = load_divergence.(joinpath.(dir, files))
    models = unique((d.model, d.model_bytes) for d in ds)
    length(models) == 1 || error("the divergence files in $dir come from more than one model: ", join(first.(models), ", "))
    model, bytes = only(models)
    filesize(model) == bytes || error("$model has $(filesize(model)) bytes, not the $bytes it had when the divergences were saved")
    BLAS.set_num_threads(Threads.nthreads())
    judge_all(read_gguf(model), ds)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) == 2 && ARGS[1] == "--judge"
        judge_saved(ARGS[2])
    else
        1 <= length(ARGS) <= 2 || error("usage: agree.jl MODEL.gguf [NTOKENS] or agree.jl --judge DIR")
        main(ARGS[1], length(ARGS) == 2 ? parse(Int, ARGS[2]) : 256)
    end
end
