# Where a DFlash cycle's time goes, on Muse Glimmer 1.5 with a DFlash drafter:
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/cycle_breakdown.jl TARGET DRAFTER
#
# Settings come from the environment (common.jl): each DRAFT_MAX value (3, 7, 15), PROMPTS (the first two), NTOKENS (256),
# P_MIN (0, the speculators' `p_min`).
# Per prompt, from the same `start!`:
#
#   pass 1  `cycle!` as the engine runs it, unsynchronized: ms per cycle, tokens per cycle, the first three cycles'
#           times, and the compile time, GC time and bytes allocated during the pass.
#   pass 2  the same cycles split into phases with a device synchronization at each boundary (`phased_cycle!`, which
#           repeats `cycle!`'s greedy path step by step; its tokens must equal pass 1's): drafter catch-up and block
#           forward, draft selection on the host (its copy of the lattice), verify (`prefill!` of the last token and the
#           drafts with every position's logits; whether the chunk graph was replayed or recorded, or the chunk ran
#           directly), acceptance (greedy over the rows and the copy of the chosen ids), rollback, injection of the kept
#           rows into the drafter, and the host bookkeeping. Each phase's wall time and AMDGPU kernel launches.
#   pass 3  NPROF (20) phased cycles with a timing event pair around every launch: device time per kernel label and
#           phase. A replayed graph's kernels do not pass through the launch call, so a replayed verify shows none.
#
# With NVERIFY = n (> 0), in place of the passes and plain decoding, per prompt phased cycles whose verify chunks take
# every length T = 1 to draft_max + 1 in turn, n rounds, with each T's verify median per path (replayed, recorded or
# direct): the cost of a walk cut to T - 1 drafts, the block still drafted in full.
#
# Then plain decoding for reference: `forward!` steps with graphs (ms per token, launches per token: none while a
# recorded step replays), and with a second state made without graphs, the launches of one `forward!` and of one
# verify chunk of draft_max + 1 positions.
#
# Launches are counted in `AMDGPU.Runtime.launch_tuple(::HIPKernel, ...)`, which every KernelAbstractions and `@roc`
# launch calls; the method is redefined here with the counter and the events, its body otherwise AMDGPU 2.13.1's.
# Counting is on only in pass 2, pass 3 and the launch counts of plain decoding, so the timed passes pay one flag read
# per launch. Launches made while a stream records a graph are neither counted nor timed: they run only when the graph
# is replayed. On the CPU backend nothing passes through that call and every count is zero.
using AnviLLM, AnviLLMServer, GGUFForge, AMDGPU, Printf
using AMDGPU: HIP
# KernelAbstractions as AnviLLM loads it: the AnviLLMServer environment does not list it.
const KA = AnviLLM.KernelAbstractions
include(joinpath(@__DIR__, "accept.jl"))

const NPROF = parse(Int, get(ENV, "NPROF", "20"))
# With NVERIFY > 0, `verify_sweep` of NVERIFY rounds replaces the passes and plain decoding.
const NVERIFY = parse(Int, get(ENV, "NVERIFY", "0"))
const LAUNCHES = Ref(0)
const PROF = Ref(false)
const COUNT = Ref(false)
const EVENTS = Tuple{String, HIP.HIPEvent, HIP.HIPEvent}[]
const KERNEL_LABELS = Dict{Any, String}()
const RANGE = Ref(false)
# With SHAPE_LABELS=1 a kernel label ends with the integer `Val` parameters of the launch (`shape_suffix`).
const SHAPE_LABELS = get(ENV, "SHAPE_LABELS", "0") == "1"
# Largest |activation| entering a `few_kernel!` launch, by (K, M, T) of the product.
const RANGES = Dict{Tuple{Int, Int, Int}, Float64}()

# The label of a launch: the kernel's, and for `few_pre_kernel!` its number of sub-blocks (the last `Int` argument), which
# tells the products apart.
function launch_label(ker, args)
    l = kernel_label(ker)
    return occursin("few_pre_kernel", l) ? string(l, " nsub=", last(filter(a -> a isa Int, args))) : l
end
kernel_label(ker) = get!(KERNEL_LABELS, typeof(ker)) do
    s = string(typeof(ker))
    mt = match(r"gpu_[A-Za-z0-9_!]+", s)
    fmt = match(r"AnviLLM\.([A-Za-z0-9_]+Format)", s)
    string(isnothing(mt) ? first(s, 60) : mt.match, isnothing(fmt) ? "" : " " * fmt.captures[1], SHAPE_LABELS ? shape_suffix(s) : "")
end

# Records the largest |activation| of a `few_kernel!` launch from its arguments: the arrays y, w and the `Int8` scratch of
# `Val(:f16x2)` (each 8 activations as their 8 first `Float16` parts, then their 8 second parts), the `Int`s T, ldy and yoff,
# and the integer `Val`s K, M and H (`Val(6656)` is a `Val` whose parameter is an `Int` value, not a `Val{<:Integer}`).
# Synchronizes the device.
function note_range(args)
    arrays = filter(a -> a isa AbstractArray, args)
    ints = filter(a -> a isa Int, args)
    vals = map(a -> only(typeof(a).parameters), filter(a -> a isa Val && only(typeof(a).parameters) isa Integer, args))
    length(arrays) == 3 && length(ints) == 3 && length(vals) == 3 ||
        error("note_range: a few_kernel! launch with arguments $(map(typeof, args)), not y, w, xs, T, ldy, yoff, Val(K), Val(M), Val(H)")
    K, M = vals[1], vals[2]
    T = ints[1]
    AMDGPU.synchronize()
    parts = reshape(Float32.(reinterpret(Float16, Array(arrays[3])[1:(4K * T)])), 8, 2, :)
    x = sum(parts; dims = 2)
    key = (K, M, T)
    RANGES[key] = max(get(RANGES, key, 0.0), Float64(maximum(abs, x)))
    return nothing
end

@eval AMDGPU.Runtime function launch_tuple(ker::HIPKernel, args::Tuple; stream::HIP.HIPStream = AMDGPU.stream(), call_kwargs...)
    AMDGPU.throw_if_exception(stream.device)
    counting = $COUNT[]
    $RANGE[] && !HIP.is_capturing(stream) && occursin("few_kernel", $kernel_label(ker)) && $note_range(args)
    capturing = counting && HIP.is_capturing(stream)
    counting && !capturing && ($LAUNCHES[] += 1)
    prof = counting && $PROF[] && !capturing
    if prof
        e0 = HIP.HIPEvent(stream; do_record = false, timing = true)
        HIP.hipEventRecord(e0.handle, stream.stream)
    end
    GC.@preserve args begin
        converted = _tmap(arg -> AMDGPU.rocconvert(arg, stream), args)
        call(ker, converted; stream, call_kwargs...)
    end
    if prof
        e1 = HIP.HIPEvent(stream; do_record = false, timing = true)
        HIP.hipEventRecord(e1.handle, stream.stream)
        push!($EVENTS, ($launch_label(ker, args), e0, e1))
    end
    return nothing
end

const PHASES = (:draft, :select, :verify, :accept, :rollback, :inject, :host)

# Device time per kernel label of the events since the last call, in µs, and the number of launches per label.
function take_events!(backend)
    KA.synchronize(backend)
    d, c = Dict{String, Float64}(), Dict{String, Int}()
    for (l, e0, e1) in EVENTS
        d[l] = get(d, l, 0.0) + 1.0e6 * HIP.elapsed(e0, e1)
        c[l] = get(c, l, 0) + 1
    end
    empty!(EVENTS)
    return d, c
end

# One greedy cycle of `sp` with `cycle!`'s steps (no lookup, bias, constraint or sampling), a device synchronization
# after each phase. Returns the new tokens, each phase's wall time in µs and launches, the verify chunk's path, and with
# `prof` the device time per kernel label of each phase.
function phased_cycle!(sp, nmax; prof = false)
    (; m, head, st, ds) = sp
    backend = KA.get_backend(m.ids0)
    times, launches, kernels = Dict{Symbol, Float64}(), Dict{Symbol, Int}(), Dict{Symbol, Any}()
    KA.synchronize(backend)
    prof && (take_events!(backend); PROF[] = true)
    t0, l0 = time_ns(), LAUNCHES[]
    function mark!(phase)
        KA.synchronize(backend)
        t1, l1 = time_ns(), LAUNCHES[]
        times[phase] = (t1 - t0) / 1.0e3
        launches[phase] = l1 - l0
        prof && (kernels[phase] = take_events!(backend))
        t0, l0 = time_ns(), LAUNCHES[]
        return nothing
    end
    V = m.output.w.M
    last_token = sp.rows[end]
    AnviLLM.drafter_catch_up!(sp, head)
    n = min(sp.mtp_max, st.nctx - 1 - sp.n)
    drafting = nmax > 0 && n > 0
    drafting && AnviLLM.draft_block!(ds, head, last_token, sp.n, n)
    mark!(:draft)
    drafts = Int[]
    if drafting
        drafts = zeros(Int, n)
        count = AnviLLM.select_drafts!(drafts, ds, n; sp.p_min)
        count < min(sp.n_min, head.block_size - 1) && (count = 0)
        resize!(drafts, min(count, nmax))
    end
    mark!(:select)
    k = length(drafts)
    chunk = [last_token; drafts]
    T = k + 1
    # `launch_chunk!`'s choice for a verify chunk (every position's logits, so `head` is false).
    g = st.graphs
    key = isnothing(g) ? nothing : AnviLLM.chunk_key(g.keys, sp.n, T, false)
    graphed = !isnothing(key) && T <= AnviLLM.SHORT_MAX && (T <= AnviLLM.COLS_MAX || isnothing(m.offload))
    before = graphed ? (g.chunks[T].exec, g.chunks[T].key) : nothing
    prefill!(st, m, chunk, sp.n; logits = sp.logits)
    path = !graphed ? :direct : isnothing(before[1]) || before[2] != key ? :recorded : :replayed
    mark!(:verify)
    for j in 1:(k + 1)
        AnviLLM.add_bias!(sp, view(sp.logits, ((j - 1) * V + 1):(j * V)))
    end
    AnviLLM.greedy_rows!(view(sp.next, 1:(k + 1)), view(sp.logits, 1:((k + 1) * V)), V, k + 1, st.bestv, st.besti)
    chosen = Int.(Array(sp.next))
    a = 0
    while a < k && chosen[a + 1] == drafts[a + 1]
        a += 1
    end
    extra = chosen[a + 1]
    mark!(:accept)
    a < k && AnviLLM.rollback!(st, a + 1)
    mark!(:rollback)
    AnviLLM.drafter_kept!(sp, head, a)
    mark!(:inject)
    sp.cycles += 1
    sp.drafted += k
    sp.accepted += a
    new_tokens = [drafts[1:a]; extra]
    append!(sp.history, new_tokens)
    sp.rows = [chunk[1:(a + 1)]; extra]
    sp.n += a + 1
    mark!(:host)
    PROF[] = false
    return new_tokens, times, launches, path, T, kernels
end

# Runs cycles from `start!` until `n` tokens (or an end-of-generation token), drafting at most min(d, tokens left - 1),
# with `step(nmax)` doing one cycle and returning its new tokens.
function run_cycles(step, sp, tok, prompt, d, n)
    out = [AnviLLM.start!(sp, prompt)]
    while length(out) < n && !AnviLLM.is_eog(tok, Int32(out[end]))
        for t in step(min(d, n - length(out) - 1))
            push!(out, t)
            (length(out) == n || AnviLLM.is_eog(tok, Int32(t))) && break
        end
    end
    return out
end

med(v) = isempty(v) ? NaN : (s = sort(v); isodd(length(s)) ? s[(end + 1) ÷ 2] : (s[end ÷ 2] + s[end ÷ 2 + 1]) / 2)

# The three passes on one prompt. Returns pass 1's tokens.
function breakdown(sp, tok, name, prompt, d, n)
    backend = KA.get_backend(sp.m.ids0)
    # Pass 1: the engine's cycles.
    walls = Float64[]
    Base.cumulative_compile_timing(true)
    c0, gc0, b0 = Base.cumulative_compile_time_ns()[1], Base.gc_num().total_time, Base.gc_bytes()
    KA.synchronize(backend)
    tp = time_ns()
    out = run_cycles(sp, tok, prompt, d, n) do nmax
        t = time_ns()
        r = AnviLLM.cycle!(sp; nmax)
        push!(walls, (time_ns() - t) / 1.0e6)
        r
    end
    KA.synchronize(backend)
    total = (time_ns() - tp) / 1.0e9
    c1, gc1, b1 = Base.cumulative_compile_time_ns()[1], Base.gc_num().total_time, Base.gc_bytes()
    Base.cumulative_compile_timing(false)
    @printf(
        "BREAKDOWN %s d=%d pass 1 (unsynchronized cycle!): %d tokens, %d cycles, %.2f tokens per cycle; start! and cycles %.2f s; cycle! wall median %.2f ms, mean %.2f ms (the last cycle's injection overlaps the next); first three %s ms; compile %.3f s, GC %.3f s, allocated %.1f MB during the pass\n",
        name, d, length(out), length(walls), (length(out) - 1) / length(walls), total, med(walls), sum(walls) / length(walls),
        join((@sprintf("%.1f", w) for w in first(walls, 3)), ", "), (c1 - c0) / 1.0e9, (gc1 - gc0) / 1.0e9, (b1 - b0) / 1.0e6
    )
    flush(stdout)
    # Pass 2: the same cycles, phased.
    COUNT[] = true
    rows = []
    out2 = run_cycles(sp, tok, prompt, d, n) do nmax
        new, times, launches, path, T, _ = phased_cycle!(sp, nmax)
        push!(rows, (; times, launches, path, T))
        new
    end
    out2 == out || error("the phased cycles give other tokens than cycle!: first difference at $(first_difference(out2, out))")
    tot = [sum(values(r.times)) for r in rows]
    @printf("BREAKDOWN %s d=%d pass 2 (phased, synchronized): %d cycles, sum of phases median %.2f ms, mean %.2f ms\n", name, d, length(rows), med(tot) / 1.0e3, sum(tot) / length(tot) / 1.0e3)
    for p in PHASES
        ts = [r.times[p] for r in rows]
        ls = [r.launches[p] for r in rows]
        @printf("BREAKDOWN %s d=%d   %-8s median %8.2f ms, mean %8.2f ms, max %8.2f ms; launches median %.1f, max %d\n", name, d, p, med(ts) / 1.0e3, sum(ts) / length(ts) / 1.0e3, maximum(ts) / 1.0e3, med(ls), maximum(ls))
    end
    for path in unique(r.path for r in rows), T in sort(unique(r.T for r in rows if r.path == path))
        rs = [r for r in rows if r.path == path && r.T == T]
        @printf("BREAKDOWN %s d=%d   verify T=%d %s: %d cycles, median %.2f ms, launches median %.1f\n", name, d, T, path, length(rs), med([r.times[:verify] for r in rs]) / 1.0e3, med([r.launches[:verify] for r in rs]))
    end
    flush(stdout)
    # Pass 3: device time per kernel, from the start of the prompt.
    sums = Dict{Tuple{Symbol, String}, Tuple{Float64, Int}}()
    nprof = Ref(0)
    run_cycles(sp, tok, prompt, d, n) do nmax
        prof = nprof[] < NPROF
        new, _, _, _, _, kernels = phased_cycle!(sp, nmax; prof)
        if prof
            nprof[] += 1
            for (p, (dt, cnt)) in kernels, (l, v) in dt
                s = get(sums, (p, l), (0.0, 0))
                sums[(p, l)] = (s[1] + v, s[2] + cnt[l])
            end
        end
        new
    end
    # Pass 4: the largest |activation| entering each `few` product (the f16x2 variant needs it below 65504) in 3 phased cycles;
    # a replayed verify graph passes no launch hook, so the verify products are read in `plain_reference`.
    empty!(RANGES)
    nr = Ref(0)
    run_cycles(sp, tok, prompt, d, n) do nmax
        RANGE[] = nr[] < 3
        nr[] += 1
        new = first(phased_cycle!(sp, nmax))
        RANGE[] = false
        new
    end
    report_ranges("draft and inject, $name d=$d")
    COUNT[] = false
    for p in PHASES
        ks = sort([(l, v...) for ((q, l), v) in sums if q == p]; by = x -> -x[2])
        isempty(ks) && continue
        @printf("BREAKDOWN %s d=%d pass 3 %s: device %.2f ms per cycle over %d cycles in %d launches per cycle\n", name, d, p, sum(x -> x[2], ks) / 1.0e3 / nprof[], nprof[], sum(x -> x[3], ks) ÷ nprof[])
        for (l, v, c) in first(ks, 12)
            @printf("BREAKDOWN %s d=%d   %-8s %8.3f ms per cycle  %5.1f launches per cycle  %s\n", name, d, p, v / 1.0e3 / nprof[], c / nprof[], l)
        end
    end
    flush(stdout)
    return out
end

# Phased cycles from one `start!` whose verify chunks take every length T = 1 to d + 1 in turn (T - 1 of the walk's
# drafts of a block of `d` masks; T = 1 drafts no block), NVERIFY rounds. Per T and verify path: the cycles, the
# verify median and the median of the other phases' sum.
function verify_sweep(sp, name, prompt, d, rounds)
    AnviLLM.start!(sp, prompt)
    rows = []
    for _ in 1:rounds, T in 1:(d + 1)
        sp.n + d + 1 < sp.st.nctx || error("the sweep needs more than the context's $(sp.st.nctx) positions")
        _, times, _, path, Tv, _ = phased_cycle!(sp, T - 1)
        Tv == T || error("a cycle limited to $(T - 1) drafts verified $Tv positions")
        push!(rows, (; T, path, verify = times[:verify], other = sum(values(times)) - times[:verify]))
    end
    for T in 1:(d + 1), path in (:replayed, :direct, :recorded)
        rs = [r for r in rows if r.T == T && r.path == path]
        isempty(rs) && continue
        @printf("VERIFY %s d=%d T=%d %s: %d cycles, verify median %.2f ms, other phases median %.2f ms\n", name, d, T, path, length(rs), med([r.verify for r in rs]) / 1.0e3, med([r.other for r in rs]) / 1.0e3)
    end
    return flush(stdout)
end

# One line per few-routed product (K, M, T) with the largest |activation| seen.
function report_ranges(what)
    for ((K, M, T), v) in sort!(collect(RANGES))
        @printf("RANGE %s K=%d M=%d T=%d max|x|=%.4g\n", what, K, M, T, v)
    end
    empty!(RANGES)
    return flush(stdout)
end

# Plain decoding after `prompt` with the speculator's state (graphs as made), and the launches of one step and one
# verify chunk of `T` positions in `bare`, a state without graphs.
function plain_reference(sp, bare, prompt, T, nsteps)
    (; m, st) = sp
    backend = KA.get_backend(m.ids0)
    AnviLLM.reset!(st)
    prefill!(st, m, prompt, 0)
    greedy!(st)
    pos = length(prompt)
    for i in 0:7  # compiles, and records the step graph
        forward!(st, m, pos + i)
        greedy!(st)
    end
    pos += 8
    step!(i) = (Array(st.row); forward!(st, m, pos + i); greedy!(st))
    KA.synchronize(backend)
    t0 = time_ns()
    foreach(step!, 0:(nsteps - 1))
    KA.synchronize(backend)
    dt = (time_ns() - t0) / 1.0e6 / nsteps
    COUNT[] = true
    l0 = LAUNCHES[]
    foreach(step!, nsteps:(2nsteps - 1))
    graph_launches = (LAUNCHES[] - l0) / nsteps
    AnviLLM.reset!(bare)
    prefill!(bare, m, prompt, 0)
    greedy!(bare)
    forward!(bare, m, length(prompt))
    KA.synchronize(backend)
    l1 = LAUNCHES[]
    forward!(bare, m, length(prompt) + 1)
    step_launches = LAUNCHES[] - l1
    logits = similar(st.logits, T * m.output.w.M)
    chunk = fill(Int(only(Array(bare.row))), T)
    RANGE[] = true
    prefill!(bare, m, chunk, length(prompt) + 2; logits)
    KA.synchronize(backend)
    RANGE[] = false
    report_ranges("verify chunk of $T positions")
    KA.synchronize(backend)
    l2 = LAUNCHES[]
    prefill!(bare, m, chunk, length(prompt) + 2; logits)
    KA.synchronize(backend)
    verify_launches = LAUNCHES[] - l2
    COUNT[] = false
    @printf(
        "BREAKDOWN plain decode with graphs: %.2f ms per token over %d steps (each with greedy! and the id copy), %.2f launches per token; without graphs: %d launches per forward!, %d per verify chunk of %d positions with every position's logits\n",
        dt, nsteps, graph_launches, step_launches, verify_launches, T
    )
    return flush(stdout)
end

function main(target, drafter)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    dir = target_dir(target)
    f0 = read_gguf(target)
    tok = GGUFTokenizer(f0)
    ids = prompt_ids(f0, tok, dir)
    nctx = context_length(ids)
    f, m = load_target(target, nctx)
    head = load_dflash(read_gguf(drafter), ROCArray, m)
    st = ModelState(m, ROCArray; nctx, chunk = 512, capture = head.target_layers)
    ds = DFlashState(head, m; ctx = nctx, chunk = 512)
    bare = ModelState(m, ROCArray; nctx = maximum(p -> length(ids[p]), ALL_PROMPTS) + 64, chunk = 512, graphs = false)
    report("after loading the target, the drafter and the states")
    names = haskey(ENV, "PROMPTS") ? PROMPTS : ALL_PROMPTS[1:2]
    for d in DRAFT_MAX
        println("DRAFT_MAX = $d")
        sp = Speculator(m, head, st, ds; nmax = d, p_min = P_MIN)
        if NVERIFY > 0
            foreach(p -> verify_sweep(sp, p, ids[p], d, NVERIFY), names)
        else
            for p in names
                breakdown(sp, tok, p, ids[p], d, NTOKENS)
            end
            plain_reference(sp, bare, ids[first(names)], d + 1, 64)
        end
        release!(sp)
    end
    report("at the end")
    foreach(release!, (bare, ds, st, head, m))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
