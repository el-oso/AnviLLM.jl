# Where the time of a DFlash cycle outside the verify chunk goes, stage by stage, on Muse Glimmer 1.5 with its drafter:
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/draft_stages.jl TARGET DRAFTER
#
# Settings as cycle_breakdown.jl (PROMPTS, NTOKENS, P_MIN); DRAFT_MAX takes one value. Per prompt, from one `start!`:
#
#   pass 1  `cycle!` unsynchronized: wall time per cycle by verify length T.
#   pass 2  the same cycles phased as `phased_cycle!` (a device synchronization at each phase boundary), with the drafter's
#           block forward run, cycle by cycle in turn, three ways:
#             :plain   `draft_block!` itself: the time until it returns (host enqueue) and until the device finishes.
#             :sync    `staged_draft!`, a copy of `draft_block!`'s body with a device synchronization after each stage.
#             :events  the same copy with a timing event pair around every launch: device time per stage, launches,
#                      and the device's idle time between consecutive launches.
#           Each cycle runs the drafter once, right after the previous verify, so no run just before leaves its weights
#           in the caches. The tokens must equal pass 1's.
#
# Then per draft stage the bytes it must move (weights, key/value cells it attends, activations in and out) over 640 GB/s
# and its multiply-adds over 172 TFLOP/s (DESIGN.md: `mma_tile` from registers), the larger being the floor.
using AnviLLM, AnviLLMServer, GGUFForge, AMDGPU, Printf
using AMDGPU: HIP
include(joinpath(@__DIR__, "cycle_breakdown.jl"))

const GBS = 640.0e9
const FLOPS = 172.0e12

# The kind of a stage named "L<i> <kind>", or the name itself.
stage_kind(s) = (m = match(r"^L\d+ (.*)$", s); isnothing(m) ? s : m.captures[1])

# `draft_block!`'s body with `mark!(stage)` after each stage.
function staged_draft!(ds, head, anchor, pos0, n, mark!)
    T = n + 1
    for (L, c) in zip(head.layers, ds.caches)
        reach = iszero(L.window) ? pos0 + T : min(L.window + n, pos0 + T)
        reach <= c.nslots || error("ring too short")
    end
    for (l, (L, c)) in enumerate(zip(head.layers, ds.caches)), p in AnviLLM.first_position(pos0, L.window):(pos0 - 1)
        ds.slot_pos[l][p % c.nslots + 1] == p || error("layer $l's ring does not hold position $p")
    end
    ds.last_n[] = 0
    for (record, c) in zip(ds.slot_pos, ds.caches), p in pos0:(pos0 + n)
        record[p % c.nslots + 1] = -1
    end
    mark!("host checks")
    b = ds.blk
    E, hd, nh, nkv = head.nembd, head.headdim, head.nheads, head.nkv
    nq, nk, k = nh * hd, nkv * hd, head.topk
    V = head.output.M
    prefix = AnviLLM.prefix
    mm!(y, w, x, t = T; kw...) = AnviLLM.dflash_product!(y, w, x, t, b; kw...)
    x, h, o, dyn = prefix(b.x, E * T), prefix(b.h, E * T), prefix(b.o, E * T), prefix(b.dyn, length(b.dyn) ÷ head.block_size * T)
    q, kb, vb, att = prefix(b.q, nq * T), prefix(b.kb, nk * T), prefix(b.vb, nk * T), prefix(b.att, nq * T)
    gate, up = prefix(b.gate, length(b.gate) ÷ head.block_size * T), prefix(b.up, length(b.up) ÷ head.block_size * T)
    tok, positions = prefix(b.tok, T), prefix(b.bpos, T)
    copyto!(tok, Int32[anchor; fill(head.mask_token, n)])
    copyto!(positions, Int32.(pos0:(pos0 + n)))
    AnviLLM.launch_dequant_rows!(head.embed.fmt, x, head.embed.data, tok, E)
    mark!("embed")
    backend = KA.get_backend(x)
    W = AnviLLM.default_reduction_width(backend)
    for (l, (L, c)) in enumerate(zip(head.layers, ds.caches))
        AnviLLM.rmsnorm!(h, x, L.vecs.attn_norm, head.eps, E)
        mm!(dyn, L.mats.attn_conv_proj, h)
        AnviLLM.block_conv!(o, h, dyn, L.vecs.attn_conv_base, 0, head)
        mark!("L$l attn norm+conv_proj+conv")
        mm!(q, L.mats.q, o)
        mm!(kb, L.mats.k, o)
        mm!(vb, L.mats.v, o)
        mark!("L$l q,k,v products")
        AnviLLM.launch_q_heads!(q, L.vecs.q_norm, c.k, c.v, positions, head, 1 / sqrt(hd))
        AnviLLM.launch_attn_heads!(kb, kb, vb, 0, 0, 0, nk, c.k, c.v, nothing, L.vecs.k_norm, nothing, positions, head.rope_base, 1.0f0, head.eps, hd, 0, nkv, hd, false, 1.0f0)
        mark!("L$l q/k norm+rope, cache write")
        if AnviLLM.mma_attention(backend, W, nh ÷ nkv, (q, c.k, c.v))
            span = pos0 + n - AnviLLM.first_position(pos0, L.window) + 1
            scratch = prefix(b.logits, AnviLLM.attention_scratch_length(span, nh, hd; tokens = T))
            AnviLLM.block_attention!(att, q, c.k, c.v, scratch, positions, pos0, n, hd, nh, nkv, c.nslots; window = L.window, causal = head.causal)
        else
            AnviLLM.block_attention_kernel!(backend, hd)(
                att, q, c.k, c.v, Int(pos0), L.window, Int(pos0 + n), head.causal, 1.0f0, Val(c.nslots), Val(hd), Val(nh), Val(nkv);
                ndrange = hd * nh * T,
            )
        end
        mark!("L$l block attention")
        mm!(o, L.mats.o, att)
        AnviLLM.block_conv!(h, o, dyn, L.vecs.attn_conv_base, 1, head)
        AnviLLM.add_kernel!(backend, 256)(x, h; ndrange = length(x))
        mark!("L$l o product+conv+add")
        AnviLLM.rmsnorm!(h, x, L.vecs.ffn_norm, head.eps, E)
        mm!(dyn, L.mats.ffn_conv_proj, h)
        AnviLLM.block_conv!(o, h, dyn, L.vecs.ffn_conv_base, 0, head)
        mark!("L$l ffn norm+conv_proj+conv")
        mm!(gate, L.mats.gate, o)
        mm!(up, L.mats.up, o; stored = AnviLLM.few_stored(L.mats.gate, L.mats.up, T, backend, nothing))
        mark!("L$l gate,up products")
        mm!(h, L.mats.down, gate; pair = (up, AnviLLM.silu_glu))
        AnviLLM.block_conv!(o, h, dyn, L.vecs.ffn_conv_base, 1, head)
        AnviLLM.add_kernel!(backend, 256)(x, o; ndrange = length(x))
        mark!("L$l down product+conv+add")
    end
    AnviLLM.rmsnorm!(h, x, head.out_norm, head.eps, E)
    res = prefix(b.res, E * n)
    copyto!(res, 1, h, E + 1, E * n)
    logits = prefix(b.logits, V * n)
    mm!(logits, head.output, res, n)
    mark!("out norm+logits product")
    cand, unary = prefix(b.cand, k * n), prefix(b.unary, k * n)
    AnviLLM.topk_rows!(cand, unary, logits, V, k; part_ids = b.tids, part_vals = b.tvals)
    mark!("top-k")
    sgate = prefix(b.sgate, head.rank * n)
    mm!(sgate, head.selector.hidden, res, n)
    pids = prefix(b.pids, 1 + (n - 1) * k)
    copyto!(pids, 1, Int32[anchor], 1, 1)
    n > 1 && copyto!(pids, 2, cand, 1, (n - 1) * k)
    prows, srows = prefix(b.prows, head.rank * length(pids)), prefix(b.srows, head.rank * k * n)
    AnviLLM.table_rows!(prows, head.selector.predecessor, pids)
    AnviLLM.table_rows!(srows, head.selector.successor, cand)
    lat = prefix(b.lat, n * (k + k * k))
    AnviLLM.lattice_kernel!(backend, 256)(lat, cand, unary, prows, srows, sgate, Val(k), head.rank; ndrange = length(lat))
    ds.last_n[] = n
    mark!("selector+lattice")
    return ds
end

nbytes(a) = length(a) * sizeof(eltype(a))
wbytes(w) = nbytes(w.data)
# Bytes and multiply-add FLOPs of a product of `w` by `T` columns: the weights, the columns in and out.
prod_cost(w, T) = (wbytes(w) + 4 * T * (w.K + w.M), 2.0 * w.K * w.M * T)

# Per stage kind of `staged_draft!` at `pos0` with `n` masks: (bytes, FLOPs) summed over the layers.
function stage_costs(head, ds, pos0, n)
    T = n + 1
    E, hd, nh, nkv, V, k, r = head.nembd, head.headdim, head.nheads, head.nkv, head.output.M, head.topk, head.rank
    nq, nk = nh * hd, nkv * hd
    c = Dict{String, Tuple{Float64, Float64}}()
    add!(s, bf) = (old = get(c, s, (0.0, 0.0)); c[s] = (old[1] + bf[1], old[2] + bf[2]))
    add!("embed", (T * wbytes(head.embed) / head.embed.M + 4 * T * E, 0.0))
    for (L, cache) in zip(head.layers, ds.caches)
        m = L.mats
        cd = m.attn_conv_proj.M
        norm_conv = (8.0 * T * E + 4.0 * T * cd + 4.0 * T * E * 2 + 4.0 * length(L.vecs.attn_conv_base), 0.0)
        add!("attn norm+conv_proj+conv", prod_cost(m.attn_conv_proj, T) .+ norm_conv)
        add!("q,k,v products", prod_cost(m.q, T) .+ prod_cost(m.k, T) .+ prod_cost(m.v, T))
        add!("q/k norm+rope, cache write", (8.0 * T * (nq + 2nk) + T * 2nk * sizeof(eltype(cache.k)), 0.0))
        npos = pos0 + T - AnviLLM.first_position(pos0, L.window)
        add!("block attention", (2.0 * npos * nk * sizeof(eltype(cache.k)) + 8.0 * T * nq, 4.0 * hd * nh * T * npos))
        add!("o product+conv+add", prod_cost(m.o, T) .+ (4.0 * T * E * 5, 0.0))
        add!("ffn norm+conv_proj+conv", prod_cost(m.ffn_conv_proj, T) .+ norm_conv)
        add!("gate,up products", prod_cost(m.gate, T) .+ prod_cost(m.up, T))
        add!("down product+conv+add", prod_cost(m.down, T) .+ (4.0 * T * m.down.K + 4.0 * T * E * 5, 0.0))
    end
    add!("out norm+logits product", prod_cost(head.output, n) .+ (8.0 * T * E, 0.0))
    add!("top-k", (4.0 * V * n, 0.0))
    s = head.selector
    add!("selector+lattice", prod_cost(s.hidden, n) .+ ((1 + (n - 1) * k + k * n) * wbytes(s.predecessor) / s.predecessor.M, 2.0 * r * n * (k + k * k)))
    return c
end

# The drafter forward of one cycle, run in `mode`. Returns a NamedTuple of what the mode measures.
function run_draft!(ds, head, anchor, pos0, n, mode, backend)
    if mode === :plain
        t0 = time_ns()
        AnviLLM.draft_block!(ds, head, anchor, pos0, n)
        t1 = time_ns()
        KA.synchronize(backend)
        return (; host = (t1 - t0) / 1.0e3, wall = (time_ns() - t0) / 1.0e3)
    end
    stages = String[]
    walls, launches, ranges = Float64[], Int[], UnitRange{Int}[]
    t, l, e = Ref(time_ns()), Ref(LAUNCHES[]), Ref(length(EVENTS) + 1)
    PROF[] = mode === :events
    function mark!(name)
        mode === :sync && KA.synchronize(backend)
        t1 = time_ns()
        push!(stages, name)
        push!(walls, (t1 - t[]) / 1.0e3)
        push!(launches, LAUNCHES[] - l[])
        push!(ranges, e[]:length(EVENTS))
        t[], l[], e[] = t1, LAUNCHES[], length(EVENTS) + 1
        return nothing
    end
    staged_draft!(ds, head, anchor, pos0, n, mark!)
    PROF[] = false
    KA.synchronize(backend)
    mode === :sync && return (; stages, walls, launches)
    # Device time of each stage's launches, and the idle time before each launch since the previous launch ended.
    busy = [sum((1.0e6 * HIP.elapsed(EVENTS[i][2], EVENTS[i][3]) for i in r); init = 0.0) for r in ranges]
    idle = [sum((1.0e6 * HIP.elapsed(EVENTS[i - 1][3], EVENTS[i][2]) for i in r if i > 1); init = 0.0) for r in ranges]
    span = isempty(EVENTS) ? 0.0 : 1.0e6 * HIP.elapsed(EVENTS[1][2], EVENTS[end][3])
    labels = Dict{String, Tuple{Float64, Int}}()
    for (lab, e0, e1) in EVENTS
        v = get(labels, lab, (0.0, 0))
        labels[lab] = (v[1] + 1.0e6 * HIP.elapsed(e0, e1), v[2] + 1)
    end
    empty!(EVENTS)
    return (; stages, walls, launches, busy, idle, span, labels)
end

# `phased_cycle!` with the drafter's forward run by `run_draft!` in `mode`. Returns the new tokens, each phase's wall
# time in µs and launches, the verify length T, the accepted count and the draft measurements.
function staged_cycle!(sp, nmax, mode)
    (; m, head, st, ds) = sp
    backend = KA.get_backend(m.ids0)
    times, launches = Dict{Symbol, Float64}(), Dict{Symbol, Int}()
    KA.synchronize(backend)
    t0, l0 = time_ns(), LAUNCHES[]
    function mark!(phase)
        KA.synchronize(backend)
        t1, l1 = time_ns(), LAUNCHES[]
        times[phase] = (t1 - t0) / 1.0e3
        launches[phase] = l1 - l0
        t0, l0 = time_ns(), LAUNCHES[]
        return nothing
    end
    V = m.output.w.M
    last_token = sp.rows[end]
    AnviLLM.drafter_catch_up!(sp, head)
    n = min(sp.mtp_max, st.nctx - 1 - sp.n)
    drafting = nmax > 0 && n > 0
    draft = drafting ? run_draft!(ds, head, last_token, sp.n, n, mode, backend) : nothing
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
    prefill!(st, m, chunk, sp.n; logits = sp.logits)
    mark!(:verify)
    for j in 1:(k + 1)
        row = view(sp.logits, ((j - 1) * V + 1):(j * V))
        AnviLLM.add_bias!(sp, row)
        greedy!(view(sp.next, j:j), row, st.bestv, st.besti)
    end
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
    return new_tokens, (; times, launches, T = k + 1, a, mode, draft, pos0 = sp.n - a - 1, n)
end

const MODES = (:plain, :sync, :events)

function stages_prompt!(sp, tok, prompt, d, n, pass1, pass2)
    # Pass 1: the engine's cycles.
    out = run_cycles(sp, tok, prompt, d, n) do nmax
        d0 = sp.drafted
        t = time_ns()
        r = AnviLLM.cycle!(sp; nmax)
        push!(pass1, (; wall = (time_ns() - t) / 1.0e3, T = sp.drafted - d0 + 1))
        r
    end
    COUNT[] = true
    i = Ref(0)
    out2 = run_cycles(sp, tok, prompt, d, n) do nmax
        i[] += 1
        new, row = staged_cycle!(sp, nmax, MODES[mod1(i[], 3)])
        push!(pass2, row)
        new
    end
    COUNT[] = false
    out2 == out || error("the staged cycles give other tokens than cycle!: first difference at $(first_difference(out2, out))")
    return nothing
end

ms(x) = x / 1.0e3

function report_stages(head, ds, pass1, pass2)
    # Pass 1 against pass 2's phase sums (`:plain` cycles: the drafter as the engine runs it).
    plain = [r for r in pass2 if r.mode === :plain && !isnothing(r.draft)]
    for (what, sel) in (("all T", r -> true), ("T=16", r -> r.T == 16))
        w1 = [r.wall for r in pass1 if sel(r)]
        rs = filter(sel, plain)
        tot = [sum(values(r.times)) for r in rs]
        @printf("CYCLE %s: cycle! unsynchronized median %.2f ms mean %.2f ms over %d cycles; phased (:plain) sum median %.2f ms mean %.2f ms over %d cycles\n", what, ms(med(w1)), ms(sum(w1) / max(length(w1), 1)), length(w1), ms(med(tot)), ms(sum(tot) / max(length(tot), 1)), length(rs))
        for p in PHASES
            ts = [r.times[p] for r in rs]
            @printf("CYCLE %s   %-8s median %7.3f ms mean %7.3f ms, launches median %.1f\n", what, p, ms(med(ts)), ms(sum(ts) / length(ts)), med([r.launches[p] for r in rs]))
        end
    end
    @printf("DRAFT :plain draft_block!: host enqueue median %.3f ms, device done median %.3f ms over %d cycles\n", ms(med([r.draft.host for r in plain])), ms(med([r.draft.wall for r in plain])), length(plain))
    for mode in (:sync, :events)
        rs = [r for r in pass2 if r.mode === mode && !isnothing(r.draft)]
        @printf("DRAFT %s: draft phase median %.3f ms, sum of stage walls median %.3f ms over %d cycles\n", mode, ms(med([r.times[:draft] for r in rs])), ms(med([sum(r.draft.walls) for r in rs])), length(rs))
    end
    sy = [r.draft for r in pass2 if r.mode === :sync && !isnothing(r.draft)]
    ev = [r.draft for r in pass2 if r.mode === :events && !isnothing(r.draft)]
    @printf("DRAFT :events: device busy median %.3f ms, first launch to last end median %.3f ms, idle between launches median %.3f ms, launches %d\n", ms(med([sum(e.busy) for e in ev])), ms(med([e.span for e in ev])), ms(med([sum(e.idle) for e in ev])), sum(first(ev).launches))
    # Per stage (each cycle's values of a stage, medians over cycles), per layer and summed by kind.
    names = first(sy).stages
    rc = first(r for r in pass2 if r.mode === :events && !isnothing(r.draft))
    costs = stage_costs(head, ds, rc.pos0, rc.n)
    println("STAGE name | sync wall ms | device busy ms | idle before launches ms | events host ms | launches")
    for (j, s) in enumerate(names)
        @printf("STAGE %-34s %8.3f %8.3f %8.3f %8.3f %4d\n", s, ms(med([d.walls[j] for d in sy])), ms(med([e.busy[j] for e in ev])), ms(med([e.idle[j] for e in ev])), ms(med([e.walls[j] for e in ev])), first(ev).launches[j])
    end
    kinds = unique(stage_kind.(names))
    println("KIND name | sync wall ms | device busy ms | idle ms | launches | MB moved | GFLOP | floor ms | busy/floor | wall/floor")
    for kd in kinds
        js = findall(s -> stage_kind(s) == kd, names)
        w = med([sum(d.walls[js]) for d in sy])
        bz = med([sum(e.busy[js]) for e in ev])
        id = med([sum(e.idle[js]) for e in ev])
        by, fl = get(costs, kd, (0.0, 0.0))
        floor = 1.0e6 * max(by / GBS, fl / FLOPS)
        @printf("KIND %-30s %8.3f %8.3f %8.3f %4d %9.2f %8.2f %8.4f %7.1f %7.1f\n", kd, ms(w), ms(bz), ms(id), sum(first(ev).launches[js]), by / 1.0e6, fl / 1.0e9, ms(floor), bz / floor, w / floor)
    end
    println("KERNEL label | device ms per cycle | launches per cycle")
    agg = Dict{String, Tuple{Float64, Int}}()
    for e in ev, (l, (v, c)) in e.labels
        a = get(agg, l, (0.0, 0))
        agg[l] = (a[1] + v, a[2] + c)
    end
    for (l, (v, c)) in sort(collect(agg); by = x -> -x[2][1])
        @printf("KERNEL %-60s %8.3f %6.1f\n", l, ms(v / length(ev)), c / length(ev))
    end
    # Weight shapes and bytes, for the floors.
    for (i, L) in enumerate(head.layers), (nm, w) in pairs(L.mats)
        i == 1 && @printf("WEIGHT layer %s %-16s %s K=%d M=%d %.2f MB route(T=%d)=%s\n", "1", nm, nameof(typeof(w.fmt)), w.K, w.M, wbytes(w) / 1.0e6, head.block_size, AnviLLM.product_route(w, head.block_size, KA.get_backend(w.data)))
    end
    for (nm, w) in (("output", head.output), ("selector.hidden", head.selector.hidden), ("embed", head.embed), ("fc", head.fc))
        @printf("WEIGHT %-22s %s K=%d M=%d %.2f MB route(T=%d)=%s\n", nm, nameof(typeof(w.fmt)), w.K, w.M, wbytes(w) / 1.0e6, head.block_size - 1, AnviLLM.product_route(w, head.block_size - 1, KA.get_backend(w.data)))
    end
    @printf("HEAD layers %d, E %d, heads %d/%d x %d, windows %s, cache eltype %s, slots %s, topk %d, rank %d, V %d\n", length(head.layers), head.nembd, head.nheads, head.nkv, head.headdim, join((L.window for L in head.layers), ","), eltype(first(ds.caches).k), join((c.nslots for c in ds.caches), ","), head.topk, head.rank, head.output.M)
    # Injection, acceptance and selection launches per cycle with what they moved.
    return flush(stdout)
end

function stages_main(target, drafter)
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
    report("after loading the target, the drafter and the states")
    d = only(DRAFT_MAX)
    sp = Speculator(m, head, st, ds; nmax = d, p_min = P_MIN)
    names = haskey(ENV, "PROMPTS") ? PROMPTS : ALL_PROMPTS[1:2]
    # The first prompt compiles; its cycles are not reported.
    pass1, pass2 = [], []
    for (i, p) in enumerate(names)
        i == 2 && (empty!(pass1); empty!(pass2))
        stages_prompt!(sp, tok, ids[p], d, NTOKENS, pass1, pass2)
        @printf("PROMPT %s done: %d pass-1 cycles so far\n", p, length(pass1))
        flush(stdout)
    end
    report_stages(head, ds, pass1, pass2)
    report("at the end")
    foreach(release!, (sp, ds, st, head, m))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    stages_main(ARGS[1], ARGS[2])
end
