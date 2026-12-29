# Speed of a dory2 model at 1 to 4 loops in one recurrent KV mode: greedy decode tokens per second after a 64-token
# prompt (positions 64–127) and after a 1000-token prompt (positions 1000–1031), measured as
# bench/remeasure/decode.jl measures (the next token chosen on the device and read back every step; each range
# decoded twice from the same start and the second run timed), and prompt tokens per second for a prompt of
# SPEED_PROMPT tokens (default 512; prefilled twice, the second run timed).
#
#   julia +1.13 --project=ENV bench/dory2/speed.jl MODEL.gguf per_loop|last_loop OUTDIR
#
# SPEED_DEVICE is cuda (the default) or amdgpu; SPEED_LOOPS lists the loop counts to run (default "1,2,3,4"). The
# three prompts are the first 64, SPEED_PROMPT and 1000 tokens of the six bench/nano/prompts texts joined and
# repeated, cut where the text tokenizes back to the same ids; their texts are written to OUTDIR/prompt64.txt,
# prompt$SPEED_PROMPT.txt and prompt1000.txt (no trailing newline). bench/dory2/speed_llamacpp.sh feeds llama.cpp
# prompt64, prompt512 and prompt1000 with a context of 2048. The state's prompt chunk is SPEED_CHUNK positions
# (default 512, the server's default), capped by the backend (`st.pre.chunk`, printed).
#
# With SPEED_LOGITS, a directory, each loop count k writes there the logits after the timed prompt, after the timed
# decode from position 64 and after the one from 1000 (`k<k>-prompt.f32`, `-short.f32`, `-long.f32`, raw Float32), and
# `k<k>-buffers.txt`: the name, element type and length of every prompt-chunk buffer (`st.pre.buf`) of the state and
# of one with Q8_0 caches read with one part, whose chunks past SHORT_MAX need `chunk_attention!`'s staging.
#
# With SPEED_DRAFTS, a list of drafts per cycle such as "1,2,3", each loop count above 1 under per_loop also decodes
# SPEED_SPEC_TOKENS tokens (default 256) after the first prompt text as one user turn of the file's ChatML template
# (thinking open) three times plainly and, per entry of the list, three
# times with a `LoopDraft` speculator of that many drafts (after one warm run each): tokens per second of each run, the
# share of drafts kept, and whether the speculator's tokens are the plain run's.
using AnviLLM, GGUFForge, Printf
import KernelAbstractions as KA

const DEVICE = get(ENV, "SPEED_DEVICE", "cuda")
const CHUNK = let s = get(ENV, "SPEED_CHUNK", "512"), c = tryparse(Int, s)
    !isnothing(c) && c > 0 || error("SPEED_CHUNK is $(repr(s)), not a positive number of positions")
    c
end
if DEVICE == "cuda"
    using CUDA
    const DevArray = CuArray
elseif DEVICE == "amdgpu"
    using AMDGPU
    const DevArray = ROCArray
else
    error("SPEED_DEVICE is $(repr(DEVICE)), not \"cuda\" or \"amdgpu\"")
end

const PROMPTS = ["dispatch_types_03", "performance_05", "metaprogramming_02", "strings_io_dates_04", "lessons_07", "linalg_sparse_02"]
const SHORT, LONG = 64, 1000
const PROMPT = let s = get(ENV, "SPEED_PROMPT", "512"), n = tryparse(Int, s)
    !isnothing(n) && n > 0 || error("SPEED_PROMPT is $(repr(s)), not a positive number of tokens")
    n
end
const NSHORT, NLONG = 64, 32
const DRAFTS = let s = get(ENV, "SPEED_DRAFTS", ""), g = tryparse.(Int, split(s, ","; keepempty = false))
    all(x -> !isnothing(x) && x > 0, g) || error("SPEED_DRAFTS is $(repr(s)), not a list of positive numbers of drafts")
    Int.(g)
end
const NSPEC = let s = get(ENV, "SPEED_SPEC_TOKENS", "256"), n = tryparse(Int, s)
    !isnothing(n) && n > 0 || error("SPEED_SPEC_TOKENS is $(repr(s)), not a positive number of tokens")
    n
end

length(ARGS) == 3 || error("usage: speed.jl MODEL.gguf per_loop|last_loop OUTDIR")
model, mode, out = ARGS[1], Symbol(ARGS[2]), ARGS[3]
mode in (:per_loop, :last_loop) || error("the KV mode is $(repr(ARGS[2])), not per_loop or last_loop")
mkpath(out)

f = read_gguf(model)
tok = GGUFTokenizer(f)
text = join((read(joinpath(@__DIR__, "..", "nano", "prompts", p * ".txt"), String) for p in PROMPTS), "\n")
all_ids = Int32.(tokenize(tok, repeat(text, 4); parse_special = true, add_special = true))

# The first `n` ids from an offset at which their text tokenizes back to the same ids and does not end in a newline
# (llama-completion -f drops one).
function prompt(n)
    for s in 0:200
        ids = all_ids[(s + 1):(s + n)]
        t = String(detokenize!(UInt8[], tok, ids; special = false))
        !endswith(t, "\n") && Int32.(tokenize(tok, t; parse_special = true, add_special = true)) == ids && return ids, t
    end
    error("no offset up to 200 gives $n tokens that tokenize back to themselves")
end

prompts = Dict(n => prompt(n) for n in (SHORT, PROMPT, LONG))
for (n, (_, t)) in prompts
    write(joinpath(out, "prompt$n.txt"), t)
end

t0 = time()
m = load_model(f, DevArray; nctx = max(LONG + 2NLONG, PROMPT, SHORT + NSPEC + 16), loops = 4, loops_max = 4, loop_kv = mode)
@printf("load %.1f s\n", time() - t0)
flush(stdout)

for k in parse.(Int, split(get(ENV, "SPEED_LOOPS", "1,2,3,4"), ","))
    mk = with_loops(m, k)
    st = ModelState(mk, DevArray; nctx = max(LONG + 2NLONG, PROMPT, SHORT + NSPEC + 16), chunk = CHUNK)
    backend = KA.get_backend(st.x)
    function decode(start, n)
        KA.synchronize(backend)
        t = time_ns()
        for i in 0:(n - 1)
            Array(st.row)
            forward!(st, mk, start + i)
            greedy!(st)
        end
        KA.synchronize(backend)
        return n / ((time_ns() - t) / 1.0e9)
    end
    function prefill_rate(ids)
        reset!(st)
        KA.synchronize(backend)
        t = time_ns()
        prefill!(st, mk, ids, 0)
        KA.synchronize(backend)
        return length(ids) / ((time_ns() - t) / 1.0e9)
    end
    t1 = time()
    prefill_rate(first(prompts[PROMPT]))
    pp = prefill_rate(first(prompts[PROMPT]))
    reset!(st); prefill!(st, mk, first(prompts[SHORT]), 0)
    greedy!(st); decode(SHORT, NSHORT)
    greedy!(st); short = decode(SHORT, NSHORT)
    reset!(st); prefill!(st, mk, first(prompts[LONG]), 0)
    greedy!(st); decode(LONG, NLONG)
    greedy!(st); long = decode(LONG, NLONG)
    if haskey(ENV, "SPEED_LOGITS")
        dir = mkpath(ENV["SPEED_LOGITS"])
        logits(ids) = (reset!(st); prefill!(st, mk, ids, 0); Array(st.logits))
        write(joinpath(dir, "k$k-prompt.f32"), logits(first(prompts[PROMPT])))
        reset!(st); prefill!(st, mk, first(prompts[SHORT]), 0); greedy!(st); decode(SHORT, NSHORT)
        write(joinpath(dir, "k$k-short.f32"), Array(st.logits))
        reset!(st); prefill!(st, mk, first(prompts[LONG]), 0); greedy!(st); decode(LONG, NLONG)
        write(joinpath(dir, "k$k-long.f32"), Array(st.logits))
        q8 = ModelState(mk, DevArray; nctx = max(LONG + 2NLONG, PROMPT), chunk = CHUNK, prefill_parts = 1, cache_k = Q8_0Format(), cache_v = Q8_0Format())
        lines = ["$label.$n $(eltype(b)) $(length(b))" for (label, s) in (("default", st), ("q8_0", q8)) for (n, b) in pairs(s.pre.buf)]
        write(joinpath(dir, "k$k-buffers.txt"), join(lines, "\n") * "\n")
        release!(q8)
    end
    @printf(
        "anvillm k=%d %s chunk=%d: prompt %d tokens %.2f tok/s; decode %.2f tok/s at %d–%d, %.2f at %d–%d (%.1f s)\n",
        k, mode, st.pre.chunk, PROMPT, pp, short, SHORT, SHORT + NSHORT - 1, long, LONG, LONG + NLONG - 1, time() - t1
    )
    flush(stdout)
    if !isempty(DRAFTS) && k > 1 && mode === :per_loop
        ids = Int32.(tokenize(tok, "<|im_start|>user\n" * read(joinpath(@__DIR__, "..", "nano", "prompts", first(PROMPTS) * ".txt"), String) * "<|im_end|>\n<|im_start|>assistant\n<think>\n"; parse_special = true, add_special = true))
        P = length(ids)
        P + NSPEC + 16 <= st.nctx || error("the chat prompt of $P tokens and $NSPEC tokens do not fit the state's $(st.nctx) positions")
        rates(v) = @sprintf("%.2f (%.2f–%.2f)", sort(v)[2], minimum(v), maximum(v))
        # The first token and the NSPEC after it, and the rate of those NSPEC.
        function plain_run()
            reset!(st); prefill!(st, mk, ids, 0); greedy!(st)
            out = Int[]
            KA.synchronize(backend)
            t = time_ns()
            for i in 0:(NSPEC - 1)
                push!(out, only(Array(st.row)))
                forward!(st, mk, P + i)
                greedy!(st)
            end
            push!(out, only(Array(st.row)))
            KA.synchronize(backend)
            return NSPEC / ((time_ns() - t) / 1.0e9), out
        end
        function spec_run(sp)
            out = [AnviLLM.start!(sp, ids)]
            KA.synchronize(backend)
            t = time_ns()
            while length(out) < NSPEC + 1
                append!(out, AnviLLM.cycle!(sp))
            end
            KA.synchronize(backend)
            return (length(out) - 1) / ((time_ns() - t) / 1.0e9), out[1:(NSPEC + 1)]
        end
        plain_run()
        plain = [plain_run() for _ in 1:3]
        want = last(first(plain))
        @printf("anvillm k=%d plain decode of %d tokens after a chat prompt of %d: %s tok/s, median (min–max) of 3\n", k, NSPEC, P, rates(first.(plain)))
        for g in DRAFTS
            head = LoopDraft(mk, st; nmax = g)
            sp = Speculator(mk, head, st; nmax = g)
            spec_run(sp)
            runs = [spec_run(sp) for _ in 1:3]
            got = last(first(runs))
            same = something(findfirst(i -> got[i] != want[i], eachindex(want)), 0)
            @printf(
                "anvillm k=%d loop draft, %d drafts: %s tok/s, median (min–max) of 3; %.3f of plain's median; kept %d of %d drafts in %d cycles; tokens %s\n",
                k, g, rates(first.(runs)), sort(first.(runs))[2] / sort(first.(plain))[2], sp.accepted, sp.drafted, sp.cycles,
                iszero(same) ? "equal to plain's" : "differ from plain's at $same of $(NSPEC + 1)"
            )
            flush(stdout)
            release!(sp)
            release!(head)
        end
    end
    release!(st)
end
release!(m)
