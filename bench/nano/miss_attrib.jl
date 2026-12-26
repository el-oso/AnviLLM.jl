# Where Nano's decode waits for experts: every demanded upload of the tiered store by tier, layer and cause, each read from
# the disk tier with its time split into waiting, `pread` and upload, the host's wait per layer, and the free device memory.
#
#   MTP=0|1 NMAX=2 STATIC_MIB=20480 CACHE_MIB=4096 HOST_MIB=11264 CAL=1 julia -t 4 --project=bench bench/nano/miss_attrib.jl MODEL.gguf
#
# The protocol is that of bench/nano/speed_mtp.jl: the first 1K and 8K tokens of src/model.jl ("same-prompt") and of
# src/offload.jl ("other-prompt"), then three passes of 64 decoded tokens, pass 1 discarded. The states launch directly
# (`graphs = false`), so every break is a direct one and its wait is the host's (`wait_layer_ns`). `MTP=1` loads the model
# with `expert_mtp = true` and adds one `cycleN` cell: a speculator with N = NMAX drafts per cycle (default 2)
# on the same-prompt 1K text, three passes of 64 tokens, one row per cycle; the calibration must have counted the head's
# experts with the same NMAX. CHAT_IDS, a file of whitespace-separated token ids (a rendered chat prompt), adds the plain
# cell "chat" and, with MTP=1, the cell "cycleN chat". CAL=1 reads the calibration beside the model, CAL=0 (the default)
# none, and any other value is the path of the calibration file. Each pass after the first prints, per emitted token, the
# demanded disk reads, their `pread` and total times, and the wall time. The model is loaded with
# `trace_experts = true`, which also keeps the times of each read from the disk tier.
#
# Written to OUT (default bench/results/miss_attrib/mtpMTP), one file each:
#   steps.csv  one row per token (per cycle in `cycleN`) and routed layer, and a row with layer -1 holding the token's
#              totals and the counts that have no layer;
#   reads.csv  every read from the disk tier: its expert and its waiting, `pread` and upload times (ns);
#   trace.csv  the demanded experts of each pass, as counts per layer and expert.
# Free device memory, after collecting garbage and reclaiming what the backend keeps, is printed after the load, after the
# first state, after a recorded step (a state with `graphs = true`, stepped once and released), and after the speculator
# and its first cycle, with the least of them less `DEVICE_RESERVE` (spendable) and GPUActive from /proc/meminfo. A recorded
# step or speculator refused for leaving less than the reserve free is printed with the free memory after it, and the run
# goes on without it.
#
# Expected run time, from speed.log: load 112-158 s, the four prefills about 95 s, the decode passes about 30 s, about
# 10 s for the recorded step's compile and run; with MTP=1 the draft head, the speculator's 1K prefill and warm-up and
# its three passes add about 45 s. About 290 s with MTP=0 and 335 s with MTP=1; a timeout of 390 s and 420 s.
using AnviLLM, GGUFForge, AMDGPU, Printf

const N = 64
const PASSES = 3
const CAUSES = ("cold", "pred_skipped", "prefetch", "lru", "unpredicted", "unknown_pred")
const TOTALS = (
    :demand_hits, :demand_misses, :static_hits, :prefetch_issued, :prefetch_used, :predicted, :predicted_right,
    :late_prefetch, :reread, :idle_waits, :idle_ns, :wait_ns, :sync_ns, :break_ns,
)

say(args...) = (println(args...); flush(stdout))
sayf(f, args...) = say(Printf.format(Printf.Format(f), args...))

function gpu_active_kib()
    for line in eachline("/proc/meminfo")
        startswith(line, "GPUActive:") && return parse(Int, split(line)[2])
    end
    return -1
end

# Prints a refusal for leaving less than `DEVICE_RESERVE` free (`AnviLLM.check_reserve`), so the run goes on to report the
# free memory; rethrows any other error.
function refused(e, what)
    e isa ErrorException && occursin("GiB must stay free", e.msg) || rethrow()
    return sayf("%s refused: %s", what, e.msg)
end

const FREE = Int[]
function free_gib(stage)
    GC.gc(true)
    AnviLLM.reclaim_device_memory!(ROCBackend())
    free = AnviLLM.free_device_memory(ROCBackend())
    push!(FREE, free)
    return sayf("free device memory %s: %.2f GiB; GPUActive %d kB", stage, free / 2^30, gpu_active_kib())
end

csv(io, row...) = println(io, join(row, ","))

# The rows of one token (or cycle) of `cell`, from the statistics before (`a`) and after (`b`) it.
function step_rows(io, cell, pass, token, a, b, wall_ns)
    for l in axes(b.miss_layer, 1)
        d = b.miss_layer[l, :] .- a.miss_layer[l, :]
        c = b.miss_cause[l, :] .- a.miss_cause[l, :]
        csv(io, cell, pass, token, l - 1, d..., c..., b.wait_layer_ns[l] - a.wait_layer_ns[l], ntuple(_ -> "", length(TOTALS))..., "")
    end
    d = sum(b.miss_layer; dims = 1) .- sum(a.miss_layer; dims = 1)
    c = sum(b.miss_cause; dims = 1) .- sum(a.miss_cause; dims = 1)
    w = sum(b.wait_layer_ns) - sum(a.wait_layer_ns)
    return csv(io, cell, pass, token, -1, d..., c..., w, (getfield(b, f) - getfield(a, f) for f in TOTALS)..., wall_ns)
end

function write_reads(io, cell, pass, reads, E)
    for r in reads
        csv(io, cell, pass, r.key ÷ E, r.key % E, r.demand, r.queue_ns, r.pread_ns, r.upload_ns, r.total_ns)
    end
    return nothing
end

function write_trace(io, cell, pass, trace, E)
    counts = Dict{Int, Int}()
    foreach(k -> counts[k] = get(counts, k, 0) + 1, trace)
    for k in sort(collect(keys(counts)))
        csv(io, cell, pass, k ÷ E, k % E, counts[k])
    end
    return nothing
end

# A pass's totals per token, printed.
function summary(cell, pass, s, ntok, wall_ns)
    pt(x) = x / ntok
    causes = join((@sprintf("%s %.2f", n, pt(sum(s.miss_cause[:, i]))) for (i, n) in enumerate(CAUSES)), ", ")
    sayf(
        "%s pass %d per token: demand host %.2f disk %.2f; %s; late_prefetch %.2f reread %.2f idle_waits %.2f; wait %.2f ms",
        cell, pass, pt(s.demand_host), pt(s.demand_disk), causes, pt(s.late_prefetch), pt(s.reread), pt(s.idle_waits), pt(s.wait_ns) / 1.0e6,
    )
    if !isempty(s.reads)
        m(f) = sum(f, s.reads) / length(s.reads) / 1.0e6
        sayf("%s pass %d disk reads %d: mean queue %.3f ms, pread %.3f ms, upload %.3f ms, total %.3f ms", cell, pass, length(s.reads), m(r -> r.queue_ns), m(r -> r.pread_ns), m(r -> r.upload_ns), m(r -> r.total_ns))
    end
    sayf("%s pass %d demanded disk reads %.2f per token, their pread %.2f ms per token, their total %.2f ms per token; wall %.2f ms per token", cell, pass, count(r -> r.demand, s.reads) / ntok, sum(r -> r.demand ? r.pread_ns : 0, s.reads) / ntok / 1.0e6, sum(r -> r.demand ? r.total_ns : 0, s.reads) / ntok / 1.0e6, wall_ns / ntok / 1.0e6)
    nh = s.demand_host
    nh > 0 && sayf("%s pass %d host-memory demanded uploads: mean %.3f ms", cell, pass, s.lat_ns[AnviLLM.MISS_HOST, 2] / nh / 1.0e6)
    return nothing
end

# Runs `step()` (one token or cycle; returns the tokens it emitted) PASSES times until N tokens, writing the rows of each.
function passes(io, cell, m, step)
    off = m.offload
    for pass in 1:PASSES
        reset_offload_stats!(m)
        empty!(off.trace)
        emitted, i, wall_ns = 0, 0, 0
        a = offload_stats(m)
        while emitted < N
            t0 = time_ns()
            emitted += step()
            wall = time_ns() - t0
            wall_ns += wall
            b = offload_stats(m)
            step_rows(io.steps, cell, pass, i, a, b, wall)
            a, i = b, i + 1
        end
        s = offload_stats(m)
        write_reads(io.reads, cell, pass, s.reads, off.E)
        write_trace(io.trace, cell, pass, off.trace, off.E)
        foreach(flush, io)
        pass > 1 && summary(cell, pass, s, emitted, wall_ns)
    end
    return nothing
end

function main(path)
    mtp = get(ENV, "MTP", "0") == "1"
    nmax = parse(Int, get(ENV, "NMAX", "2"))
    calenv = get(ENV, "CAL", "0")
    cal = calenv == "1" ? string(first(splitext(path)), ".experts.toml") : calenv == "0" ? nothing : calenv
    mib(k, d) = parse(Int, get(ENV, k, string(d)))
    out = get(ENV, "OUT", joinpath(@__DIR__, "..", "results", "miss_attrib", "mtp$(Int(mtp))"))
    mkpath(out)
    f = read_gguf(path)
    sayf(
        "Threads.nthreads() = %d; static %d MiB, cache %d MiB, host %d MiB, calibration %s, expert_mtp %s; writing to %s",
        Threads.nthreads(), mib("STATIC_MIB", 20480), mib("CACHE_MIB", 4096), mib("HOST_MIB", 11264), cal, mtp, out,
    )
    t0 = time()
    m = load_model(
        f, ROCArray; nctx = 9000, expert_cache_mib = mib("CACHE_MIB", 4096), expert_static_mib = mib("STATIC_MIB", 20480),
        expert_host_mib = mib("HOST_MIB", 11264), expert_calibration = cal, expert_mtp = mtp, trace_experts = true,
        draft_max = nmax, chunk = 512,
    )
    head = mtp ? AnviLLM.load_draft_head(f, ROCArray, m; shared = true) : nothing
    AMDGPU.synchronize()
    sayf("load %.1f s", time() - t0)
    free_gib("after load")

    tok = GGUFTokenizer(f)
    src = joinpath(@__DIR__, "..", "..", "src")
    texts = (
        ("same-prompt", Int32.(tokenize(tok, read(joinpath(src, "model.jl"), String); add_special = false))),
        ("other-prompt", Int32.(tokenize(tok, read(joinpath(src, "offload.jl"), String); add_special = false))),
    )
    chat = haskey(ENV, "CHAT_IDS") ? parse.(Int32, split(read(ENV["CHAT_IDS"], String))) : nothing
    io = (
        steps = open(joinpath(out, "steps.csv"), "w"), reads = open(joinpath(out, "reads.csv"), "w"),
        trace = open(joinpath(out, "trace.csv"), "w"),
    )
    csv(io.steps, "cell", "pass", "token", "layer", "demand_host", "demand_disk", CAUSES..., "wait_ns", TOTALS..., "wall_ns")
    csv(io.reads, "cell", "pass", "layer", "expert", "demand", "queue_ns", "pread_ns", "upload_ns", "total_ns")
    csv(io.trace, "cell", "pass", "layer", "expert", "count")
    try
        first_state = true
        runs = Tuple{String, Vector{Int32}}[]
        for (label, ctx) in (("1K", 1024), ("8K", 8192)), (kind, text) in texts
            length(text) >= ctx + 1 || error("$kind has $(length(text)) tokens; $(ctx + 1) are needed")
            push!(runs, ("$kind $label", text[1:ctx]))
        end
        isnothing(chat) || push!(runs, ("chat", chat))
        for (cell, prompt) in runs
            ctx = length(prompt)
            st = ModelState(m, ROCArray; nctx = ctx + PASSES * N + 16, chunk = 512, graphs = false)
            t = time()
            prefill!(st, m, prompt, 0)
            greedy!(st)
            AMDGPU.synchronize()
            sayf("%s prefill %.1f s", cell, time() - t)
            first_state && free_gib("after the state ($cell)")
            pos = ctx
            passes(io, cell, m, () -> (forward!(st, m, pos); greedy!(st); Array(st.row); pos += 1; 1))
            release!(st)
            if first_state
                # One recorded step, for the device memory its graph takes.
                g = ModelState(m, ROCArray; nctx = ctx + 16, chunk = 512, graphs = true)
                try
                    prefill!(g, m, prompt, 0)
                    greedy!(g)
                    forward!(g, m, ctx)
                    AMDGPU.synchronize()
                    free_gib("after a recorded step")
                catch e
                    refused(e, "the recorded step")
                    free_gib("after the refused recorded step")
                finally
                    release!(g)
                end
                first_state = false
            end
        end
        if mtp
            cycles = [("cycle$nmax", last(texts[1])[1:1024])]
            isnothing(chat) || push!(cycles, ("cycle$nmax chat", chat))
            for (cell, text) in cycles
                nctx = length(text) + 2 * PASSES * N + 16
                st = ModelState(m, ROCArray; nctx, chunk = 512, graphs = false)
                ds = AnviLLM.DraftState(head, ROCArray; nctx, chunk = 512)
                sp = try
                    AnviLLM.Speculator(m, head, st, ds; nmax)
                catch e
                    refused(e, "the speculator")
                    free_gib("after the refused speculator")
                    nothing
                end
                if !isnothing(sp)
                    AnviLLM.start!(sp, text)
                    AnviLLM.cycle!(sp; nmax)
                    AMDGPU.synchronize()
                    free_gib("after the speculator and its first cycle ($cell)")
                    c0, a0, d0 = sp.cycles, sp.accepted, sp.drafted
                    passes(io, cell, m, () -> length(AnviLLM.cycle!(sp; nmax)))
                    sayf("%s: %d cycles, accepted %d of %d drafted", cell, sp.cycles - c0, sp.accepted - a0, sp.drafted - d0)
                    release!(sp)
                end
                foreach(release!, (ds, st))
            end
            release!(head)
        end
    finally
        foreach(close, io)
        if !isempty(FREE)
            spendable = minimum(FREE) - AnviLLM.DEVICE_RESERVE
            sayf("least free device memory %.2f GiB; spendable above the reserve %.2f GiB", minimum(FREE) / 2^30, spendable / 2^30)
        end
    end
    return release!(m)
end

main(ARGS[1])
