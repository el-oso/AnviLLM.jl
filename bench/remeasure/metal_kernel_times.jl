# Device time of every kernel in one decode step at a given depth, and in one prompt
# prefill, on Metal.
#
#   julia --project=<env with AnviLLM, Metal> bench/remeasure/metal_kernel_times.jl MODEL.gguf TEXT [depth] [prompt]
#
# `Metal.@profile` commits every launch in a command buffer of its own while it runs, and a
# kernel's time is its command buffer's GPU start-to-end span, so the GPU idling while the
# host launches is not counted. The unprofiled step time (launches batched into command
# buffers as usual, median of 3 runs of 32 steps) is printed beside the summed spans. The
# state takes chunks of 512 positions where `has_chunk_matmul` holds, else `COLS_MAX`. The depth's
# positions and the prompt are the first tokens of TEXT. Per kernel (name and threadgroup
# grid), the median over the profiled steps of its summed time per step is printed, slowest
# first; the prefill is profiled once.
using AnviLLM, GGUFForge, Metal, Statistics, Printf

const NSTEP = 12
path, textfile = ARGS[1], ARGS[2]
depth = parse(Int, get(ARGS, 3, "512"))
nprompt = parse(Int, get(ARGS, 4, "512"))

f = read_gguf(path)
tok = GGUFTokenizer(f)
ids = tokenize(tok, read(textfile, String))
length(ids) >= max(depth, nprompt) || error("TEXT has $(length(ids)) tokens, fewer than $(max(depth, nprompt))")
nctx = max(2048, depth + 256)
m = load_model(f, MtlArray; nctx)
st = ModelState(m, MtlArray; nctx, chunk = AnviLLM.has_chunk_matmul(MetalBackend()) ? 512 : AnviLLM.COLS_MAX)

# Per (name, grid): summed GPU span in µs and launch count, from one profile.
function spans(res)
    d = Dict{String, Float64}()
    c = Dict{String, Int}()
    for (name, t0, t1, ops) in zip(res.device.name, res.device.start, res.device.stop, res.device.ops)
        g = isempty(ops) ? "" : (o = first(ops); haskey(o, :threadgroups) ? string(" ", Int(o.threadgroups.width), "x", Int(o.threadgroups.height), " tg of ", Int(o.threads.width * o.threads.height)) : "")
        l = name * g
        d[l] = get(d, l, 0.0) + 1.0e6 * (t1 - t0)
        c[l] = get(c, l, 0) + 1
    end
    return d, c
end

function report(title, runs, reference)
    labels = union((keys(r) for (r, _) in runs)...)
    med = Dict(l => median([get(r, l, 0.0) for (r, _) in runs]) for l in labels)
    cnt = Dict(l => median([get(c, l, 0) for (_, c) in runs]) for l in labels)
    total = median([sum(values(r)) for (r, _) in runs])
    n = median([sum(values(c)) for (_, c) in runs])
    @printf("%s: summed spans %.0f µs, %d launches; unprofiled %.0f µs\n", title, total, n, reference)
    println("     µs  launches   share  kernel and grid")
    for l in sort(collect(labels); by = l -> -med[l])
        @printf("%8.1f  %8.0f  %5.1f%%  %s\n", med[l], cnt[l], 100 * med[l] / total, l)
    end
    return flush(stdout)
end

# Decode at `depth`.
prefill!(st, m, view(ids, 1:depth), 0)
greedy!(st)
pos = depth
step!() = (forward!(st, m, pos); greedy!(st); Array(st.row); global pos += 1; nothing)
foreach(_ -> step!(), 1:16)
times = map(1:3) do _
    t0 = time_ns()
    foreach(_ -> step!(), 1:32)
    (time_ns() - t0) / 32.0e3
end
unprofiled = median(times)
@printf("decode at positions %d+: %.2f tok/s unprofiled (%.0f µs/step)\n", depth, 1.0e6 / unprofiled, unprofiled)
runs = [spans(Metal.@profile step!()) for _ in 1:NSTEP]
report("decode step at depth ~$(pos)", runs, unprofiled)

# Prefill of `nprompt` tokens from position 0 (a fresh state), after an identical warm run.
run_prefill() = (reset!(st); prefill!(st, m, view(ids, 1:nprompt), 0); Metal.synchronize(); nothing)
run_prefill()
t0 = time_ns()
run_prefill()
tp = (time_ns() - t0) / 1.0e3
@printf("prefill of %d tokens: %.1f tok/s unprofiled (%.0f µs)\n", nprompt, nprompt / (tp / 1.0e6), tp)
report("prefill of $nprompt tokens", [spans(Metal.@profile run_prefill())], tp)
