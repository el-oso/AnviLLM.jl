# Inputs of the self-speculation cost model for a dory2 file (draft with one loop, check with LOOPS), measured:
#
# - Agreement: over AGREE_TOKENS tokens (default 2048) that the model at LOOPS loops generates greedily from the six
#   bench/nano/prompts texts (each as one user turn of the file's ChatML template, thinking open), the share of
#   positions where the argmax of the model at one loop, run over the same tokens on a state of its own, is the
#   token the LOOPS model chose; and for a draft of g tokens the mean number of them a check would keep, counted
#   on that sequence (the run of agreeing positions from each start, cut at g).
# - Costs, at the end of the last prompt's sequence, each the median of REPS (default 12) runs after two warm ones:
#   a decode step of the LOOPS model (step, argmax and its read back); a step of the one-loop model on a view of
#   the same state; `save_trail!` and `rollback!` of the view's recurrent states; and a chunk of T = 1..8 positions
#   of the LOOPS model with every position's logits, their argmaxes and one read back, as a speculative cycle checks.
# - The decode gain the model predicts for g = 1..7 drafts per cycle:
#   tokens per cycle / ((g t1 + save + chunk(g + 1)) / t4), with tokens per cycle from the counted runs and, beside
#   it, from independent positions, (1 - a^(g + 1)) / (1 - a).
#
#   julia +1.13 --project=ENV bench/dory2/agree_k.jl MODEL.gguf OUTDIR
#
# SPEED_DEVICE is cuda (the default) or amdgpu; LOOPS the target's loop count (default 4). OUTDIR/tokens.txt takes the
# generated ids, one prompt per line, and OUTDIR/agree.txt one 0 or 1 per generated token.
using AnviLLM, GGUFForge, Printf, Statistics
import KernelAbstractions as KA

const DEVICE = get(ENV, "SPEED_DEVICE", "cuda")
if DEVICE == "cuda"
    using CUDA
    const DevArray = CuArray
elseif DEVICE == "amdgpu"
    using AMDGPU
    const DevArray = ROCArray
else
    error("SPEED_DEVICE is $(repr(DEVICE)), not \"cuda\" or \"amdgpu\"")
end
function env_int(name, default)
    s = get(ENV, name, string(default))
    n = tryparse(Int, s)
    !isnothing(n) && n > 0 || error("$name is $(repr(s)), not a positive integer")
    return n
end

const PROMPTS = ["dispatch_types_03", "performance_05", "metaprogramming_02", "strings_io_dates_04", "lessons_07", "linalg_sparse_02"]
const NTOKENS = env_int("AGREE_TOKENS", 2048)
const LOOPS = env_int("LOOPS", 4)
const REPS = env_int("REPS", 12)
const TMAX = 8

length(ARGS) == 2 || error("usage: agree_k.jl MODEL.gguf OUTDIR")
model, out = ARGS
mkpath(out)
const T0 = time()
say(s) = (@printf("[%6.1f s] %s\n", time() - T0, s); flush(stdout))

f = read_gguf(model)
tok = GGUFTokenizer(f)
prompts = map(PROMPTS) do p
    text = read(joinpath(@__DIR__, "..", "nano", "prompts", p * ".txt"), String)
    Int32.(tokenize(tok, "<|im_start|>user\n" * text * "<|im_end|>\n<|im_start|>assistant\n<think>\n"; parse_special = true, add_special = true))
end
per_prompt = cld(NTOKENS, length(prompts))
nctx = maximum(length, prompts) + per_prompt + TMAX + 8

m = load_model(f, DevArray; nctx, loops = LOOPS, loops_max = LOOPS, loop_kv = :per_loop)
m1 = with_loops(m, 1)
st = ModelState(m, DevArray; nctx, chunk = TMAX)
AnviLLM.enable_trail!(st, TMAX + 1)
v1 = loop_state(st, m, m1)
st1 = ModelState(m1, DevArray; nctx, chunk = TMAX)
backend = KA.get_backend(st.x)
V = m.output.w.M
say("loaded $(basename(model)) on $DEVICE, $LOOPS loops, per_loop; chunk $(st.pre.chunk)")

# --- Agreement ---------------------------------------------------------------------------------------------
generated = Vector{Int32}[]
decode_s = 0.0
for prompt in prompts
    reset!(st)
    prefill!(st, m, prompt)
    greedy!(st)
    ids = Int32[]
    KA.synchronize(backend)
    t = time_ns()
    for pos in length(prompt):(length(prompt) + per_prompt - 1)
        id = only(Array(st.row))
        push!(ids, id)
        is_eog(tok, id) && break
        forward!(st, m, pos)
        greedy!(st)
    end
    KA.synchronize(backend)
    global decode_s += (time_ns() - t) / 1.0e9
    push!(generated, ids)
end
ngen = sum(length, generated)
write(joinpath(out, "tokens.txt"), join((join(ids, ' ') for ids in generated), '\n') * "\n")
say(@sprintf("generated %d tokens at %d loops (%s per prompt), %.1f tok/s", ngen, LOOPS, join(length.(generated), ", "), ngen / decode_s))
ngen >= NTOKENS ÷ 2 || error("only $ngen of $NTOKENS tokens were generated before the end-of-generation tokens")

lbuf = fill!(similar(st1.x, Float32, V * TMAX), 0)
next = fill!(similar(st1.row, Int32, TMAX), 0)
# Per prompt, whether the one-loop argmax after each position equals the token generated there.
agree = map(prompts, generated) do prompt, ids
    reset!(st1)
    P = length(prompt)
    P > 1 && prefill!(st1, m1, view(prompt, 1:(P - 1)))
    # Position P - 1 + j (the prompt's last token, then the generated ones) predicts ids[j + 1].
    seq = [prompt[end]; ids[1:(end - 1)]]
    hit = Bool[]
    for c in Iterators.partition(eachindex(seq), TMAX)
        T = length(c)
        prefill!(st1, m1, view(seq, c), P - 1 + first(c) - 1; logits = lbuf)
        for j in 1:T
            greedy!(view(next, j:j), view(lbuf, ((j - 1) * V + 1):(j * V)), st1.bestv, st1.besti)
        end
        append!(hit, Array(next)[1:T] .== view(ids, c))
    end
    hit
end
write(joinpath(out, "agree.txt"), join((join(Int.(h), ' ') for h in agree), '\n') * "\n")
alpha = sum(sum, agree) / ngen
say(@sprintf("agreement of 1 loop with %d loops: %.4f over %d tokens; per prompt %s", LOOPS, alpha, ngen, join((@sprintf("%.3f", mean(h)) for h in agree), ", ")))
# The drafts a check keeps of `g`, averaged over every start: the run of agreeing positions from it, cut at `g` and at
# the sequence's end.
function kept(g)
    total, starts = 0, 0
    for h in agree, s in eachindex(h)
        r = 0
        while r < g && s + r <= lastindex(h) && h[s + r]
            r += 1
        end
        total += r
        starts += 1
    end
    return total / starts
end

# --- Costs -------------------------------------------------------------------------------------------------
# The state holds the last prompt's sequence; every timed run starts from the recurrent states of slot 0, at the
# position after it.
p0 = length(prompts[end]) + length(generated[end])
toks = generated[end][max(1, end - TMAX + 1):end]
length(toks) == TMAX || error("the last prompt generated fewer than $TMAX tokens")
function timed(run!, stt)
    us = Float64[]
    for i in 1:(REPS + 2)
        KA.synchronize(backend)
        t = time_ns()
        run!()
        KA.synchronize(backend)
        i > 2 && push!(us, (time_ns() - t) / 1.0e3)
        AnviLLM.rollback!(stt, 0)
    end
    return median(us), minimum(us), maximum(us)
end
AnviLLM.save_trail!(st, 0)
step!(s, mm) = (forward!(s, mm, toks[1], p0); greedy!(s); Array(s.row))
t4 = timed(() -> step!(st, m), st)
t1 = timed(() -> step!(v1, m1), v1)
tsave = timed(() -> (AnviLLM.save_trail!(v1, 0); AnviLLM.rollback!(v1, 0)), v1)
function chunk!(T)
    prefill!(st, m, view(toks, 1:T), p0; logits = lbuf)
    for j in 1:T
        greedy!(view(next, j:j), view(lbuf, ((j - 1) * V + 1):(j * V)), st.bestv, st.besti)
    end
    return Array(next)
end
chunks = [timed(() -> chunk!(T), st) for T in 1:TMAX]
@printf("costs at position %d, µs, median (min–max) of %d:\n", p0, REPS)
@printf("  step, %d loops        %9.0f (%.0f–%.0f)\n", LOOPS, t4...)
@printf("  step, 1 loop (view)  %9.0f (%.0f–%.0f)   %.3f of the %d-loop step\n", t1..., t1[1] / t4[1], LOOPS)
@printf("  save and rollback    %9.0f (%.0f–%.0f)\n", tsave...)
for T in 1:TMAX
    @printf("  chunk of %d           %9.0f (%.0f–%.0f)   c(%d) = %.3f\n", T, chunks[T]..., T, chunks[T][1] / t4[1])
end
slope = (chunks[TMAX][1] - chunks[1][1]) / ((TMAX - 1) * t4[1])
@printf("  per extra position: %.3f of a step (from c(1) and c(%d))\n", slope, TMAX)

# --- Predicted gain ----------------------------------------------------------------------------------------
println("predicted decode gain over plain decoding at $LOOPS loops, g drafts per cycle:")
println("   g  kept (counted)  tokens/cycle  cycle/step   gain   gain, independent positions at a = $(round(alpha; digits = 4))")
best = (0.0, 0)
for g in 1:(TMAX - 1)
    cost = (g * t1[1] + tsave[1] + chunks[g + 1][1]) / t4[1]
    counted = (1 + kept(g)) / cost
    iid = (1 - alpha^(g + 1)) / (1 - alpha) / cost
    @printf("  %2d  %14.3f  %12.3f  %10.3f  %5.3f   %5.3f\n", g, kept(g), 1 + kept(g), cost, counted, iid)
    global best = max(best, (counted, g))
end
@printf(
    "PREDICTION %s %d loops: best gain %.3f at g = %d (a = %.4f, t1/t4 = %.3f, per extra position %.3f): %s\n",
    DEVICE, LOOPS, best[1], best[2], alpha, t1[1] / t4[1], slope, best[1] >= 1.1 ? "go (>= 1.10)" : "no go (< 1.10)"
)
flush(stdout)
foreach(release!, (v1, st1, st, m))
