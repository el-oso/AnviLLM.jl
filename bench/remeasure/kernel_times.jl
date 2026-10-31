# Device time of every kernel in one decode step (or one speculative cycle), for comparison
# with llama.cpp Vulkan's per-op times (`GGML_VK_PERF_LOGGER=1`, bench/remeasure/vk_perflog_ops.sh).
#
#   MODEL=<35b|muse|qwen27b> taskset -c 0-5,12-17 julia --project=bench bench/remeasure/kernel_times.jl [nmax]
#
# Without `nmax`, steps are `forward!` plus `greedy!`; with it, `Speculator` cycles with `nmax`
# drafts (MODEL 35b or qwen27b); DRAFT_VOCAB, a token id list (`read_draft_vocab`), limits
# the draft head to those tokens. The state launches directly (`graphs = false`) so that every
# launch passes through `AMDGPU.Runtime.launch_tuple`, which this script wraps with a timing
# event before and after the launch. A kernel's time is the span between its two events, so
# the GPU idling while the host launches is not counted. Each profiled step starts behind a
# kernel that keeps the GPU busy for ~30 ms, so the host has queued the step's launches
# before they run.
#
# The events add about 5 µs to every launch's span. Without drafts, the step time of a state
# that replays its recorded step (no events, no host gaps) is measured first; its difference
# from the summed spans, divided by the launches, is taken as the cost per launch and
# subtracted from each kernel's spans ("net"). With drafts the cycle's own time includes host
# waits, so the cost per launch comes from `OVERHEAD` (µs; the plain run's value). Per kernel
# (name, format, `Val` parameters and grid), the median over the profiled steps of its summed
# time per step is printed, slowest first.
using AnviLLM, GGUFForge, AMDGPU, KernelAbstractions, Statistics, Printf
using AMDGPU: HIP

const DIR = "/home/el_oso/Documents/claude/ornith15/models"
const FILES = Dict(
    "35b" => ("Ornith-1.5-35B-Q4_K_M.gguf", "Ornith-1.5-35B-Q4_K_M.gguf"),
    "muse" => ("muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf", nothing),
    "qwen27b" => ("Qwen3.8-27B-pi-Q4_K_M.gguf", "mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf"),
)
key = get(ENV, "MODEL", "35b")
nmax = isempty(ARGS) ? 0 : parse(Int, ARGS[1])
file, draftfile = FILES[key]
plain = iszero(nmax)
const NSTEP = 12

const PROF = Ref(false)
const EVENTS = Tuple{String, HIP.HIPEvent, HIP.HIPEvent}[]
const POOL = HIP.HIPEvent[]
const LABELS = Dict{Any, String}()

# The kernel's name, its quantization format and the integers of its `Val` parameters (for
# the matvec kernels K, M, xstride, lanes, passes, workgroup size, rows ...), and its grid.
function label(ker, kw)
    name = get!(LABELS, typeof(ker)) do
        s = string(typeof(ker))
        mt = match(r"gpu_[A-Za-z0-9_!]+", s)
        fmt = match(r"AnviLLM\.([A-Za-z0-9_]+Format)", s)
        vals = [m.captures[1] for m in eachmatch(r"Val\{(-?\d+)\}", s)]
        string(isnothing(mt) ? first(s, 60) : mt.match, isnothing(fmt) ? "" : " " * fmt.captures[1], isempty(vals) ? "" : " " * join(vals, ","))
    end
    return string(name, " ", get(kw, :gridsize, 1))
end

function take_event!()
    isempty(POOL) && return HIP.HIPEvent(AMDGPU.stream(); do_record = false, timing = true)
    return pop!(POOL)
end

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
        push!(Main.EVENTS, (Main.label(ker, call_kwargs), e0, e1))
    end
    return nothing
end

@kernel function spin!(a, n)
    s = a[1]
    for _ in 1:n
        s = s * 1.0000001f0 + 1.0f-7
    end
    a[1] = s
end
const SPIN = AMDGPU.zeros(Float32, 1)
busy() = spin!(ROCBackend(), 1)(SPIN, Int32(6_000_000); ndrange = 1)

# Per label, the summed span of its launches since the last call in µs, and their count.
function collect!()
    AMDGPU.synchronize()
    d = Dict{String, Float64}()
    c = Dict{String, Int}()
    for (l, e0, e1) in EVENTS
        d[l] = get(d, l, 0.0) + 1.0e6 * HIP.elapsed(e0, e1)
        c[l] = get(c, l, 0) + 1
        push!(POOL, e0, e1)
    end
    empty!(EVENTS)
    return d, c
end

function profile(f)
    runs = Tuple{Dict{String, Float64}, Dict{String, Int}}[]
    for _ in 1:NSTEP
        busy()
        PROF[] = true
        f()
        PROF[] = false
        push!(runs, collect!())
    end
    return runs
end

fm = read_gguf(joinpath(DIR, file))
nctx = 2048
m = load_model(fm, ROCArray; nctx)
tok = GGUFTokenizer(fm)
st = ModelState(m, ROCArray; nctx, chunk = 512, graphs = false)
text = key == "muse" ? read(joinpath(@__DIR__, "muse_prompt.txt"), String) :
    "<|im_start|>user\nWrite a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
prompt = tokenize(tok, text; parse_special = true)

if plain
    # Steps from the same position in a state that replays its recorded step, for the
    # unprofiled time, and in the state that launches directly, for the profile.
    function decoder(s)
        prefill!(s, m, prompt, 0)
        greedy!(s)
        pos = length(prompt)
        return function ()
            forward!(s, m, pos)
            greedy!(s)
            pos += 1
            Array(s.row)
            return nothing
        end
    end
    sg = ModelState(m, ROCArray; nctx, chunk = 512)
    replayed = decoder(sg)
    foreach(_ -> replayed(), 1:64)
    t0 = time_ns()
    foreach(_ -> replayed(), 1:64)
    unprofiled = (time_ns() - t0) / 64.0e3
    release!(sg)
    @printf("unprofiled (recorded steps): %.2f tok/s, %.0f µs/step\n", 1.0e6 / unprofiled, unprofiled)
    step! = decoder(st)
    foreach(_ -> step!(), 1:64)
    runs = profile(step!)
else
    vocab = haskey(ENV, "DRAFT_VOCAB") ? read_draft_vocab(ENV["DRAFT_VOCAB"]) : nothing
    head = draftfile == file ? load_draft_head(fm, ROCArray, m; shared = true, vocab) : load_draft_head(read_gguf(joinpath(DIR, draftfile)), ROCArray, m; vocab)
    ds = DraftState(head, ROCArray; nctx, chunk = 512)
    sp = Speculator(m, head, st, ds; nmax)
    AnviLLM.start!(sp, prompt)
    foreach(_ -> AnviLLM.cycle!(sp), 1:48)
    n0 = length(sp.history)
    t0 = time_ns()
    foreach(_ -> AnviLLM.cycle!(sp), 1:32)
    dt = (time_ns() - t0) / 1.0e9
    @printf(
        "unprofiled (direct launches): %.2f tok/s, %.0f µs/cycle, %.2f tokens/cycle\n",
        (length(sp.history) - n0) / dt, dt * 1.0e6 / 32, (length(sp.history) - n0) / 32
    )
    runs = profile(() -> (AnviLLM.cycle!(sp); nothing))
end

labels = union((keys(r) for (r, _) in runs)...)
med = Dict(l => median([get(r, l, 0.0) for (r, _) in runs]) for l in labels)
cnt = Dict(l => median([get(c, l, 0) for (_, c) in runs]) for l in labels)
total = median([sum(values(r)) for (r, _) in runs])
n = median([sum(values(c)) for (_, c) in runs])
overhead = plain ? (total - unprofiled) / n : parse(Float64, ENV["OVERHEAD"])
@printf(
    "%s, nmax %d: summed spans %.0f µs per %s (median of %d), %d launches, %.2f µs per launch taken as the events' cost, %.0f µs net\n",
    file, nmax, total, plain ? "step" : "cycle", NSTEP, n, overhead, total - n * overhead
)
println("  span µs  launches   net µs  net share  kernel grid")
for l in sort(collect(labels); by = l -> -(med[l] - cnt[l] * overhead))
    net = med[l] - cnt[l] * overhead
    @printf("%9.1f  %8.0f %8.1f  %8.1f%%  %s\n", med[l], cnt[l], net, 100 * net / (total - n * overhead), l)
end
