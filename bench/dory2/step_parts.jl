# What cutting a dory2 decode step into parts costs, and what each part of the step costs.
#
# A step of the model at LOOPS loops (default 4), per_loop, at the position after a PARTS_DEPTH-token prompt
# (default 64), is recorded as one graph and as one graph per part: A (the embedding, the input blocks and loop 1),
# B_i (loop i, for i = 2..LOOPS) and C (the output blocks and the output head). Timed, each the median of REPS
# (default 16) runs after two warm ones, every run from the same recurrent states and followed by the argmax and
# its read back:
#
# - the step as one graph;
# - the parts one after another;
# - the parts with one value of the hidden vector read back after A and after each B_i, as a host that decides
#   after every loop whether to run the next would wait;
# - each part alone, and the embedding and input blocks alone, which is the share of a step that a one-loop
#   pass and a pass of LOOPS loops have in common.
#
#   julia +1.13 --project=ENV bench/dory2/step_parts.jl MODEL.gguf
#
# SPEED_DEVICE is cuda (the default) or amdgpu.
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
const LOOPS = env_int("LOOPS", 4)
const DEPTH = env_int("PARTS_DEPTH", 64)
const REPS = env_int("REPS", 16)
const PROMPTS = ["dispatch_types_03", "performance_05", "metaprogramming_02", "strings_io_dates_04", "lessons_07", "linalg_sparse_02"]

length(ARGS) == 1 || error("usage: step_parts.jl MODEL.gguf")
f = read_gguf(ARGS[1])
tok = GGUFTokenizer(f)
text = join((read(joinpath(@__DIR__, "..", "nano", "prompts", p * ".txt"), String) for p in PROMPTS), "\n")
ids = Int32.(tokenize(tok, repeat(text, 4); parse_special = true, add_special = true))
length(ids) > DEPTH || error("the prompt text has $(length(ids)) tokens, PARTS_DEPTH is $DEPTH")
p = AnviLLM.dory2_params(f.metadata)

m = load_model(f, DevArray; nctx = DEPTH + 64, loops = LOOPS, loops_max = LOOPS, loop_kv = :per_loop)
AnviLLM.has_graphs(KA.get_backend(m.ids0)) || error("the $DEVICE backend records no graphs")
st = ModelState(m, DevArray; nctx = DEPTH + 64, chunk = 64, graphs = false)
AnviLLM.enable_trail!(st, 1)
backend = KA.get_backend(st.x)
n = m.nembd

# The layer indices of each part: the input blocks and the loop's begin, then per loop its entry, blocks and exit, then
# the output blocks.
nin = p.ninput + 1
per_loop = p.nrec + 2
AnviLLM.nlayers(m) == nin + LOOPS * per_loop + p.nout || error("the model has $(AnviLLM.nlayers(m)) layers, the file's counts give $(nin + LOOPS * per_loop + p.nout)")
loop_range(i) = (nin + (i - 1) * per_loop + 1):(nin + i * per_loop)
input_range = 1:nin
output_range = (nin + LOOPS * per_loop + 1):AnviLLM.nlayers(m)

function embed!()
    AnviLLM.embed_launch!(m.embed, st.x, st.row, n)
    st.x .*= m.embed_scale
    return nothing
end
function layers!(r, pos)
    for i in r
        AnviLLM.with_layer((layer, ss) -> AnviLLM.run_sublayers!(st, m, layer, ss, i, pos, AnviLLM.no_observe), m, st.states, i)
    end
    return nothing
end

reset!(st)
prefill!(st, m, view(ids, 1:DEPTH))
greedy!(st)
token = only(Array(st.row))
pos = DEPTH
AnviLLM.save_trail!(st, 0)
fill!(st.pos, pos)

# name => the launches of the part
parts = [
    "A (embedding, input, loop 1)" => () -> (embed!(); layers!(first(input_range):last(loop_range(1)), pos)),
    ("B$i (loop $i)" => () -> layers!(loop_range(i), pos) for i in 2:LOOPS)...,
    "C (output, head)" => () -> layers!(output_range, pos),
]
whole = () -> (embed!(); layers!(1:AnviLLM.nlayers(m), pos))
input_only = () -> (embed!(); layers!(input_range, pos))
loop1_only = () -> layers!(loop_range(1), pos)

# A direct run compiles what the part launches; the recording follows it.
function record(launches)
    launches()
    KA.synchronize(backend)
    return AnviLLM.record_launches(launches, backend, nothing)
end
start!() = (AnviLLM.rollback!(st, 0); fill!(st.row, token); KA.synchronize(backend))
finish!() = (greedy!(st); Array(st.row))
function timed(run!)
    us = Float64[]
    for i in 1:(REPS + 2)
        start!()
        t = time_ns()
        run!()
        KA.synchronize(backend)
        i > 2 && push!(us, (time_ns() - t) / 1.0e3)
    end
    return median(us), minimum(us), maximum(us)
end

start!()
g_whole = record(whole)
start!()
g_parts = map(parts) do (_, launches)
    record(launches)
end
start!()
g_input = record(input_only)
g_loop1 = record(loop1_only)

replay(g) = AnviLLM.replay!(g, backend)
# The token of a step from the same states, by each route: the parts must compute what the whole step does.
start!(); forward!(st, m, pos); want = Array(st.logits)
start!(); replay(g_whole); Array(st.logits) == want || error("the recorded step's logits differ from forward!'s")
start!(); foreach(replay, g_parts); Array(st.logits) == want || error("the parts' logits differ from the whole step's")

t_whole = timed(() -> (replay(g_whole); finish!()))
t_parts = timed(() -> (foreach(replay, g_parts); finish!()))
t_read = timed() do
    for g in g_parts[1:(end - 1)]
        replay(g)
        Array(view(st.x, 1:1))
    end
    replay(g_parts[end])
    finish!()
end
@printf("%s, %d loops, per_loop, position %d; µs, median (min–max) of %d\n", DEVICE, LOOPS, pos, REPS)
@printf("  one graph                              %8.0f (%.0f–%.0f)\n", t_whole...)
@printf("  %d graphs                               %8.0f (%.0f–%.0f)   %+.0f µs, %+.0f per cut\n", length(g_parts), t_parts..., t_parts[1] - t_whole[1], (t_parts[1] - t_whole[1]) / (length(g_parts) - 1))
@printf("  %d graphs, a value read after each cut  %8.0f (%.0f–%.0f)   %+.0f µs, %+.0f per cut\n", length(g_parts), t_read..., t_read[1] - t_whole[1], (t_read[1] - t_whole[1]) / (length(g_parts) - 1))
println("  each part alone:")
alone = [timed(() -> replay(g)) for g in g_parts]
for ((name, _), t) in zip(parts, alone)
    @printf("    %-30s %8.0f (%.0f–%.0f)\n", name, t...)
end
@printf("    %-30s %8.0f   against the step without the argmax: one graph less the parts' sum %+.0f\n", "sum", sum(first, alone), timed(() -> replay(g_whole))[1] - sum(first, alone))
t_in = timed(() -> replay(g_input))
# Loop 1 follows the input blocks: its entry reads the state the loop's begin set.
t_l1 = timed(() -> (replay(g_input); KA.synchronize(backend); replay(g_loop1)))
@printf("  embedding and input blocks alone         %8.0f (%.0f–%.0f)   t_in\n", t_in...)
@printf("  loop 1 after them                        %8.0f   (both %.0f)\n", t_l1[1] - t_in[1], t_l1[1])
@printf(
    "PARTS %s: step %.0f µs; cut %+.0f µs each, with a read %+.0f; t_in %.0f, loop %.0f (mean of loops 2..%d), output and head %.0f\n",
    DEVICE, t_whole[1], (t_parts[1] - t_whole[1]) / (length(g_parts) - 1), (t_read[1] - t_whole[1]) / (length(g_parts) - 1),
    t_in[1], mean(first, alone[2:(end - 1)]), LOOPS, alone[end][1]
)
flush(stdout)
foreach(finalize, (g_whole, g_parts..., g_input, g_loop1))
release!(st)
release!(m)
