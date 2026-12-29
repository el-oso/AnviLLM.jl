# Where a dory2 decode step's device time goes, per kernel: for each KV mode (BUDGET_MODES, default
# "per_loop,last_loop"), loop count (BUDGET_LOOPS, default "1,4") and prompt depth (BUDGET_DEPTHS, default "64,1000"),
# the step time of a state that replays its recorded step and of one that launches directly, and per kernel (name,
# weight format, `Val` parameters, grid) its launches per step, device time per step, and for a product with a
# quantized weight the weight bytes one launch reads, the rate that implies, and the launch's time beyond reading those
# bytes at the device's copy rate (measured here: a broadcast copy of 256 MiB).
#
#   julia +1.13 --project=ENV bench/dory2/kernel_budget.jl MODEL.gguf
#
# SPEED_DEVICE is cuda (the default) or amdgpu.
# - amdgpu: `AMDGPU.Runtime.launch_tuple` is wrapped with a HIP event before and after each launch of the direct state,
#   and each profiled step is queued behind a kernel that keeps the device busy, so a span holds no host gap. The
#   events' cost per launch is taken as (summed spans − replayed step) / launches and subtracted (bench/remeasure/kernel_times.jl).
# - cuda: a CUPTI trace (`CUDA.@profile trace = true`) of the direct state's steps gives each kernel's own time.
using AnviLLM, GGUFForge, Printf, Statistics
import KernelAbstractions as KA

const DEVICE = get(ENV, "SPEED_DEVICE", "cuda")
const PROMPTS = ["dispatch_types_03", "performance_05", "metaprogramming_02", "strings_io_dates_04", "lessons_07", "linalg_sparse_02"]
const NPROF = 8
const TOP = 24
ints(name, default) = parse.(Int, split(get(ENV, name, default), ","))
const LOOP_COUNTS = ints("BUDGET_LOOPS", "1,4")
const DEPTHS = ints("BUDGET_DEPTHS", "64,1000")
const MODES = Symbol.(split(get(ENV, "BUDGET_MODES", "per_loop,last_loop"), ","))
all(in((:per_loop, :last_loop)), MODES) || error("BUDGET_MODES names $(MODES), not per_loop or last_loop")

# A kernel's label: its name, the weight format among its type parameters, the integers of its `Val` parameters (for
# the products K, M and the schedule) and its grid.
function label(s, vals_re, grid)
    name = match(r"gpu_[A-Za-z0-9_!]+", s)
    fmt = match(r"([A-Za-z0-9_]+Format)", s)
    # A name that writes a `Val` without its integer has lost a parameter: its integers are not K, M, ….
    vals = occursin(r"Val[,)]", s) ? String[] : [v.captures[1] for v in eachmatch(vals_re, s)]
    return string(isnothing(name) ? replace(first(s, 48), ' ' => '_') : name.match, " ", isnothing(fmt) ? "-" : fmt.captures[1], " ", isempty(vals) ? "-" : join(first(vals, 8), ","), " ", grid)
end

# Loaded in a statement of its own: the device's macros are expanded with the statement that uses them.
if DEVICE == "amdgpu"
    using AMDGPU
elseif DEVICE == "cuda"
    using CUDA
else
    error("SPEED_DEVICE is $(repr(DEVICE)), not \"cuda\" or \"amdgpu\"")
end

if DEVICE == "amdgpu"
    using AMDGPU: HIP
    const DevArray = ROCArray
    const PROF = Ref(false)
    const EVENTS = Tuple{String, HIP.HIPEvent, HIP.HIPEvent}[]
    const POOL = HIP.HIPEvent[]
    const LABELS = Dict{Any, String}()
    take_event!() = isempty(POOL) ? HIP.HIPEvent(AMDGPU.stream(); do_record = false, timing = true) : pop!(POOL)
    hip_label(ker, kw) = string(get!(() -> label(string(typeof(ker)), r"Val\{(-?\d+)\}", ""), LABELS, typeof(ker)), get(kw, :gridsize, 1))
    @eval AMDGPU.Runtime function launch_tuple(ker::HIPKernel, args::Tuple; stream::HIP.HIPStream = AMDGPU.stream(), call_kwargs...)
        AMDGPU.throw_if_exception(stream.device)
        prof = Main.PROF[]
        if prof
            e0 = Main.take_event!()
            HIP.hipEventRecord(e0.handle, stream.stream)
        end
        GC.@preserve args begin
            converted = _tmap(arg -> AMDGPU.rocconvert(arg, stream), args)
            call(ker, converted; stream, call_kwargs...)
        end
        if prof
            e1 = Main.take_event!()
            HIP.hipEventRecord(e1.handle, stream.stream)
            push!(Main.EVENTS, (Main.hip_label(ker, call_kwargs), e0, e1))
        end
        return nothing
    end
    KA.@kernel function spin!(a, n)
        s = a[1]
        for _ in 1:n
            s = s * 1.0000001f0 + 1.0f-7
        end
        a[1] = s
    end
    const SPIN = AMDGPU.zeros(Float32, 1)
    busy(n) = spin!(ROCBackend(), 1)(SPIN, Int32(n); ndrange = 1)
    # About 100 ms of device time, longer than the host takes to queue a step.
    busy(1000); AMDGPU.synchronize()
    const NSPIN = let t = time_ns()
        busy(10_000_000); AMDGPU.synchronize()
        round(Int, 0.1e9 / ((time_ns() - t) / 1.0e7))
    end
    # Per label, the µs and the launches of `NPROF` steps, each the median over the steps; the events' cost is in the µs.
    function profile(step!)
        runs = Dict{String, Tuple{Float64, Int}}[]
        for _ in 1:NPROF
            busy(NSPIN)
            PROF[] = true
            step!()
            PROF[] = false
            AMDGPU.synchronize()
            d = Dict{String, Tuple{Float64, Int}}()
            for (l, e0, e1) in EVENTS
                us, c = get(d, l, (0.0, 0))
                d[l] = (us + 1.0e6 * HIP.elapsed(e0, e1), c + 1)
                push!(POOL, e0, e1)
            end
            empty!(EVENTS)
            push!(runs, d)
        end
        labels = union(keys.(runs)...)
        return Dict(l => (median(first(get(r, l, (0.0, 0))) for r in runs), median(last(get(r, l, (0.0, 0))) for r in runs)) for l in labels)
    end
    const EVENT_COST = true
end

# `@static`: without CUDA loaded, its macro below cannot be expanded.
@static if DEVICE == "cuda"
    const DevArray = CuArray
    function profile(step!)
        res = CUDA.@profile trace = true begin
            for _ in 1:NPROF
                step!()
            end
            CUDA.synchronize()
        end
        d = res.device
        out = Dict{String, Tuple{Float64, Float64}}()
        for (name, start, stop, grid) in zip(d.name, d.start, d.stop, d.grid)
            ismissing(grid) && continue
            # The trace's demangled names write every `Val` after the first as the format's name: `Val<K>, Q4KFormat<M>, …`.
            l = label(name, r"(?:Val|Format)<(-?\d+)>", grid)
            us, c = get(out, l, (0.0, 0.0))
            out[l] = (us + 1.0e6 * (stop - start) / NPROF, c + 1 / NPROF)
        end
        return out
    end
    const EVENT_COST = false
end

length(ARGS) == 1 || error("usage: kernel_budget.jl MODEL.gguf")
const T0 = time()
say(s) = (@printf("[%6.1f s] %s\n", time() - T0, s); flush(stdout))
f = read_gguf(ARGS[1])
tok = GGUFTokenizer(f)
text = join((read(joinpath(@__DIR__, "..", "nano", "prompts", p * ".txt"), String) for p in PROMPTS), "\n")
ids = Int32.(tokenize(tok, repeat(text, 16); parse_special = true, add_special = true))
length(ids) >= maximum(DEPTHS) || error("the prompt text has $(length(ids)) tokens; the deepest prompt needs $(maximum(DEPTHS))")
nctx = maximum(DEPTHS) + 256

# The device's copy rate, bytes read per second: a broadcast copy of 256 MiB, the fastest of five.
const COPY_RATE = let x = fill!(DevArray{Float32}(undef, 1 << 26), 1), y = similar(x), b = KA.get_backend(x)
    y .= x; KA.synchronize(b)
    best = minimum(1:5) do _
        t = time_ns()
        y .= x
        KA.synchronize(b)
        (time_ns() - t) / 1.0e9
    end
    foreach(KA.unsafe_free!, (x, y))
    sizeof(Float32) * (1 << 26) / best
end
say(@sprintf("%s copy rate %.0f GB/s", DEVICE, COPY_RATE / 1.0e9))

# The weight bytes one launch of a product kernel reads, from its label: K M of its first two `Val` integers in the
# format's block size; `nothing` for a kernel without a weight format.
function weight_bytes(l)
    name, fmt, vals, _ = split(l, ' ')
    (fmt == "-" || vals == "-" || !occursin(r"mv_|matvec", name)) && return nothing
    v = parse.(Int, split(vals, ","))
    length(v) >= 2 && v[2] > 0 || return nothing
    F = getfield(AnviLLM, Symbol(fmt))()
    return v[1] * v[2] * block_bytes(F) / block_elems(F)
end

function report(title, prof, replayed_us, direct_us)
    total = sum(first, values(prof))
    launches = sum(last, values(prof))
    overhead = EVENT_COST ? (total - replayed_us) / launches : 0.0
    net(l) = prof[l][1] - prof[l][2] * overhead
    nettotal = total - launches * overhead
    @printf("BUDGET %s: replayed step %.0f µs (%.1f tok/s), direct step %.0f µs; %.0f launches, kernel time %.0f µs", title, replayed_us, 1.0e6 / replayed_us, direct_us, launches, nettotal)
    EVENT_COST ? @printf(" (spans %.0f µs less %.2f µs per launch for the events)\n", total, overhead) : @printf(" (%.1f%% of the replayed step)\n", 100 * nettotal / replayed_us)
    println("     µs/step  share  launches  µs/launch  MB/launch    GB/s  µs/launch over the copy rate  kernel format Val… grid")
    for l in first(sort(collect(keys(prof)); by = l -> -net(l)), TOP)
        c = prof[l][2]
        per = net(l) / c
        b = weight_bytes(l)
        if isnothing(b)
            @printf("  %10.1f %5.1f%% %9.1f %10.2f          -       -        -  %s\n", net(l), 100 * net(l) / nettotal, c, per, l)
        else
            @printf("  %10.1f %5.1f%% %9.1f %10.2f %10.2f %7.0f %8.2f  %s\n", net(l), 100 * net(l) / nettotal, c, per, b / 1.0e6, b / per / 1.0e3, per - 1.0e6 * b / COPY_RATE, l)
        end
    end
    fams = Dict{String, Tuple{Float64, Float64}}()
    for l in keys(prof)
        fam = first(split(l, ' '))
        us, c = get(fams, fam, (0.0, 0.0))
        fams[fam] = (us + net(l), c + prof[l][2])
    end
    println("  by kernel name:")
    for fam in sort(collect(keys(fams)); by = k -> -fams[k][1])
        @printf("  %10.1f %5.1f%% %9.1f  %s\n", fams[fam][1], 100 * fams[fam][1] / nettotal, fams[fam][2], fam)
    end
    flush(stdout)
    return nothing
end

for mode in MODES
    m = load_model(f, DevArray; nctx, loops = maximum(LOOP_COUNTS), loops_max = maximum(LOOP_COUNTS), loop_kv = mode)
    say("loaded $(basename(ARGS[1])), $mode")
    for k in LOOP_COUNTS
        mk = with_loops(m, k)
        sg = ModelState(mk, DevArray; nctx, chunk = 64)
        sd = ModelState(mk, DevArray; nctx, chunk = 64, graphs = false)
        backend = KA.get_backend(sg.x)
        for depth in DEPTHS
            # Steps from `depth` on, the next token chosen on the device and read back, as decoding does.
            function decoder(s)
                reset!(s)
                prefill!(s, mk, view(ids, 1:depth))
                greedy!(s)
                pos = Ref(depth)
                return function ()
                    Array(s.row)
                    forward!(s, mk, pos[])
                    greedy!(s)
                    pos[] += 1
                    return nothing
                end
            end
            function step_us(step!)
                foreach(_ -> step!(), 1:16)
                KA.synchronize(backend)
                t = time_ns()
                foreach(_ -> step!(), 1:32)
                KA.synchronize(backend)
                return (time_ns() - t) / 32.0e3
            end
            replayed = step_us(decoder(sg))
            direct! = decoder(sd)
            direct = step_us(direct!)
            report("$DEVICE $mode k=$k depth=$depth", profile(direct!), replayed, direct)
        end
        release!(sg)
        release!(sd)
        say("$mode k=$k done")
    end
    release!(m)
end
