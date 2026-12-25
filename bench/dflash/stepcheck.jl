# The accuracy check of DFlash decoding with Muse Glimmer 1.5: every step's logits of teacher-forced paths against
# plain decoding, and the matrix products of sampled verify chunks against their derived error bounds.
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/stepcheck.jl TARGET DRAFTER
#   julia --project=AnviLLMServer bench/dflash/stepcheck.jl --selfcheck
#
# Per prompt of PROMPTS, on one target state without graphs (`dflash_product!` runs on the host for every chunk):
#
#   plain    NTOKENS greedy `forward!` steps, stopping after an end-of-generation token: the reference tokens, and at
#            every step plain's two largest logits `a` and `b` and its largest |logit|.
#   table16  the reference tokens from the prompt in chunks of 16 (the last chunk shorter), routed by the product table.
#   cols16   the same with every product of the chunks, the shorter last one included, forced to `:cols`; a product on
#            another route throws.
#   cols8    in chunks of 8, forced to `:cols` the same way; its rows compare it with cols16 (`cols8_vs_cols16`).
#   dflash_dD  for each D of DRAFT_MAX, a Speculator (P_MIN) whose cycles verify the drafter's drafts against the
#            reference tokens (`teacher_cycle!`): a cycle keeps the drafts equal to the reference's next tokens and
#            adds the reference's next one, so every path sees plain's context.
#
# At every step, `dgap_rel = |(ℓa - ℓb)_path - (ℓa - ℓb)_plain| / max|ℓ_plain|` (for cols8_vs_cols16 the second gap is
# cols16's), and whether the path's largest logit is plain's token (cols16's for cols8_vs_cols16).
#
# Products (a): for each T in CHECK_T (1 to 16) once per prompt, at a chunk of table16 drawn with seed
# 1000 × (the prompt's place in ALL_PROMPTS) + T, the state is saved, the next T reference tokens run as one chunk with
# every `dflash_product!` recorded, and the state is restored before table16 goes on. Each recorded product is
# compared, on 16 rows drawn with seed (the product's place in the chunk), with the Float64 product of the exactly
# dequantized rows: the ratio is the largest |y - y64| over the bound of the route it took (`few_bound` of FEW_VARIANT,
# `cols_bound`, or `tile_bound` with the state's `prefill_parts`; test/product_bound.jl). The gated product's
# activations are taken as the exact `silu_glu` of its `Float32` inputs, with the 8 u32 per activation of forming it
# in `Float32` added to the bound.
#
# Before the DFlash paths, `selfcheck` decodes the first prompt for 64 tokens at d = 15 with `cycle!` and with
# `teacher_cycle!` in free mode; tokens and every kept logit row must be bitwise equal. The first prompt's table16 runs
# a second time, without the product checks, and its logits must be bitwise equal to the first run's.
#
# Files in OUT/<target>/ (a run replaces the rows of its own prompts and keeps the others', so runs of different
# prompts add up; the summary and the gate cover every prompt the files hold):
#   ids/, plain.csv                       as `accept.jl plain` writes them;
#   stepcheck_<variant>.csv               prompt,path,step,ref_token,plain_margin,dgap_rel,argmax_agree,cycle,accepted,own
#                                         (cycle: the DFlash drafting cycle, 0 for a cycle without drafts);
#   stepcheck_<variant>_products.csv      prompt,T,step,idx,fmt,K,M,route,ratio;
#   stepcheck_<variant>_summary.csv       section,name,stat,value.
# `<variant>` is FEW_VARIANT's symbol. Each of the first three files has a sidecar `<file>.meta`, one line with the run's
# commit, NTOKENS, CHECK_T, FEW_VARIANT and DRAFT_MAX (`run_meta`); a run whose line differs from an existing file's
# throws before it starts, so rows of different settings never merge. REF_CSV optionally names an earlier run's
# stepcheck_*.csv, not this run's own: its table16 path, after a check that its reference tokens are this run's, joins
# the reference pairs of (b).
#
# The gate (exit 1 when it fails):
#   (a) every product ratio is finite, above 0 and at most 1;
#   (b) table16's p99 of `dgap_rel` and its number of argmax disagreements are each at most the largest of the
#       reference pairs' (cols16 against plain, cols8_vs_cols16, and with REF_CSV its table16): a statistical
#       comparison, not a derived bound. rms is printed beside them and decides nothing.
# A failed self-check or determinism run throws. The DFlash rows and acceptance never fail the run.
#
# `--selfcheck` runs the host checks of the product check and the gate on a synthetic Q4_K weight; it loads no GPU
# package. Settings come from the environment as in common.jl, and CHECK_T (comma list, 1 to 16 by default).
using AnviLLM, LinearAlgebra, Random, Statistics, Printf, Test
include(joinpath(@__DIR__, "..", "..", "test", "product_bound.jl"))
const SELFCHECK = ARGS == ["--selfcheck"]
SELFCHECK ? include(joinpath(@__DIR__, "common.jl")) : include(joinpath(@__DIR__, "accept.jl"))

const CHECK_T = parse.(Int, split(get(ENV, "CHECK_T", join(1:16, ',')), ','))
all(in(1:16), CHECK_T) || throw(ArgumentError("CHECK_T = $CHECK_T has a T outside 1:16"))
const CHUNK = 16
variant_name() = typeof(AnviLLM.FEW_VARIANT).parameters[1]

# Product capture.

const CAPTURE = Ref(false)
const RECORDS = Any[]
# The route every product must take while it is set (a forced path); `nothing` otherwise.
const FORCED = Ref{Union{Nothing, Symbol}}(nothing)

# Called by the redefined `dflash_product!` (`install_product_hook`, test/product_bound.jl) after each product: throws
# when a forced path's product took another route, and records the product while CAPTURE is set.
function on_product!(y, w, x, T, route, pair, ldy, yoff, parts)
    f = FORCED[]
    isnothing(f) || route === f ||
        error("a run forced to :$f multiplied $(nameof(typeof(w.fmt))) K=$(w.K) M=$(w.M) at T=$T on :$route")
    CAPTURE[] && push!(RECORDS, product_record(length(RECORDS) + 1, y, w, x, T, route, pair, ldy, yoff, parts))
    return nothing
end

# `product_check` of `y` (`M × T`) as the product of the host weight `w` and `x` on `route`.
product_check_host(w, x, y, route; parts = 2) =
    product_check((; idx = 1, w, x = vec(x), u = nothing, y = vec(y), T = size(x, 2), route, ldy = w.M, yoff = 0, parts))

# Gate (a): every ratio finite, above 0 and at most 1.
gate_a(ratios) = all(r -> isfinite(r) && 0 < r <= 1, ratios)

# Gate (b): the p99 of `dgap_rel` and the argmax disagreements of `cand` each at most the largest of `refs`'; rms is reported only.
gate_b(cand, refs) = all(s -> getproperty(cand, s) <= maximum(r -> getproperty(r, s), refs), (:p99, :disagree))

# Logit paths.

# Indices of the largest and the second largest value of `l`.
function top_two(l)
    i = argmax(l)
    j = i == firstindex(l) ? firstindex(l) + 1 : firstindex(l)
    for k in eachindex(l)
        k != i && l[k] > l[j] && (j = k)
    end
    return i, j
end

# One step's logits: the path's top two indices, its largest |logit|, and its logits at plain's top two `ab`.
function step_record(l, ab)
    i, j = top_two(l)
    return (; i, j, lmax = Float64(maximum(abs, l)), la = Float64(l[ab[1]]), lb = Float64(l[ab[2]]))
end

function with_routes(f, overrides)
    R = AnviLLM.PRODUCT_ROUTES
    old = Dict(k => R[k] for k in keys(overrides))
    for (k, r) in overrides
        R[k] = merge(R[k], (; route = r))
    end
    try
        return f()
    finally
        merge!(R, old)
    end
end

# Every entry of the product table whose column count is in `Ts`, set to `route`.
all_routes(route, Ts) = Dict(k => route for k in keys(AnviLLM.PRODUCT_ROUTES) if k[4] in Ts)

# Runs `f` with every table entry at up to `T` columns set to `route` (a chunk run of `T` ends in one shorter chunk)
# and FORCED set, so a product on any other route throws.
function forced(f, route, T)
    return with_routes(all_routes(route, 1:T)) do
        FORCED[] = route
        try
            return f()
        finally
            FORCED[] = nothing
        end
    end
end

"""
    plain_run(st, m, tok, prompt) -> (; tokens, steps)

`NTOKENS` greedy `forward!` steps after `prompt`, stopping after an end-of-generation token: the tokens (0-based) and
per step the `step_record` at its own top two.
"""
function plain_run(st, m, tok, prompt)
    AnviLLM.reset!(st)
    logits = Array(prefill!(st, m, Int32.(prompt), 0))
    tokens, steps = Int[], []
    for g in 0:(NTOKENS - 1)
        r = step_record(logits, top_two(logits))
        push!(tokens, r.i - 1)
        push!(steps, r)
        (g == NTOKENS - 1 || AnviLLM.is_eog(tok, Int32(r.i - 1))) && break
        forward!(st, m, Int32(r.i - 1), length(prompt) + g)
        logits = Array(st.logits)
    end
    return (; tokens, steps)
end

"""
    chunk_run(st, m, lg, prompt, ref, T; ab, force = nothing, at_chunk = nothing, keep = false) -> steps (, logits)

The reference tokens `ref` after `prompt` from a reset state, in chunks of `T` (the last one shorter): per step, the
`step_record` at plain's top two `ab[step]`. Step `s` follows `ref[s - 1]`. With `force`, every product of the chunks,
the shorter last one included, takes that route (`forced`); the prompt's prefill is the same as the other paths'.
`at_chunk(i)` runs before each full chunk, whose tokens are `ref[i:(i + T - 1)]`. With `keep`, every step's logits are
returned too (`V × length(ref)`).
"""
function chunk_run(st, m, lg, prompt, ref, T; ab, force = nothing, at_chunk = nothing, keep = false)
    Base.require_one_based_indexing(ref)
    V = m.output.w.M
    P = length(prompt)
    N = length(ref)
    steps = Vector{Any}(undef, N)
    L = keep ? zeros(Float32, V, N) : nothing
    function note!(s, l)
        steps[s] = step_record(l, ab[s])
        keep && (L[:, s] = l)
        return nothing
    end
    AnviLLM.reset!(st)
    note!(1, Array(prefill!(st, m, Int32.(prompt), 0)))
    function chunks()
        i = 1
        while i < N
            n = min(T, N - i)
            n == T && !isnothing(at_chunk) && at_chunk(i)
            prefill!(st, m, Int32.(ref[i:(i + n - 1)]), P + i - 1; logits = lg)
            C = reshape(Array(view(lg, 1:(V * n))), V, n)
            for j in 1:n
                note!(i + j, view(C, :, j))
            end
            i += n
        end
        return nothing
    end
    isnothing(force) ? chunks() : forced(chunks, force, T)
    return keep ? (steps, L) : steps
end

const COPY = (s = Ref(0.0), rows = Ref(0))

# The number of leading `drafts` equal to `want`'s first values.
function leading(want, drafts)
    n = 0
    while n < length(drafts) && want[n + 1] == drafts[n + 1]
        n += 1
    end
    return n
end

"""
    teacher_cycle!(sp, ref; nmax = sp.nmax) -> (; accepted, own, kept)

One cycle of `cycle!`'s calls in its order, for greedy decoding without lookup or constraint, that keeps the drafts
equal to `ref`'s first tokens (the reference's next tokens) and adds `ref[accepted + 1]`; with `ref = nothing`, the
target's own choices instead, as `cycle!` does. `own` counts the drafts equal to the target's argmax chain (what a
verify accepts at this context); `kept` holds the logits of the kept positions, one column each, copied to the host.
"""
function teacher_cycle!(sp, ref; nmax = sp.nmax)
    (; m, head, st) = sp
    nmax <= sp.nmax || throw(ArgumentError("nmax = $nmax exceeds the speculator's $(sp.nmax)"))
    V = m.output.w.M
    last_token = sp.rows[end]
    AnviLLM.drafter_catch_up!(sp, head)
    drafts = AnviLLM.drafter_propose!(sp, head, nmax)
    k = length(drafts)
    isnothing(ref) || length(ref) > k || throw(ArgumentError("$k drafts need $(k + 1) reference tokens, ref has $(length(ref))"))
    chunk = [last_token; drafts]
    prefill!(st, m, chunk, sp.n; logits = sp.logits)
    AnviLLM.drafter_checked!(sp, head, k + 1)
    for j in 1:(k + 1)
        AnviLLM.add_bias!(sp, view(sp.logits, ((j - 1) * V + 1):(j * V)))
    end
    AnviLLM.greedy_rows!(view(sp.next, 1:(k + 1)), view(sp.logits, 1:((k + 1) * V)), V, k + 1, st.bestv, st.besti)
    chosen = Int.(Array(sp.next))
    own = leading(chosen, drafts)
    a = isnothing(ref) ? own : leading(ref, drafts)
    extra = isnothing(ref) ? chosen[a + 1] : ref[a + 1]
    a < k && AnviLLM.rollback!(st, a + 1)
    t0 = time()
    kept = reshape(Array(view(sp.logits, 1:(V * (a + 1)))), V, a + 1)
    COPY.s[] += time() - t0
    COPY.rows[] += a + 1
    sp.cycles += 1
    sp.drafted += k
    sp.accepted += a
    AnviLLM.drafter_kept!(sp, head, a)
    append!(sp.history, [drafts[1:a]; extra])
    sp.rows = [chunk[1:(a + 1)]; extra]
    sp.n += a + 1
    return (; accepted = a, own, kept)
end

# The first 64 tokens of `prompt` at d = 15, once with `cycle!` and once with `teacher_cycle!(sp, nothing)`: throws
# unless the tokens and every kept logit row are bitwise equal.
function selfcheck(sp, prompt)
    sp.nmax >= 15 || throw(ArgumentError("the self-check drafts 15 tokens, the speculator at most $(sp.nmax)"))
    V = sp.m.output.w.M
    runs = map((:cycle, :teacher)) do mode
        out = [AnviLLM.start!(sp, prompt)]
        rows = Matrix{Float32}[]
        while length(out) < 64
            nmax = min(15, 64 - length(out) - 1)
            if mode === :cycle
                a0 = sp.accepted
                append!(out, AnviLLM.cycle!(sp; nmax))
                a = sp.accepted - a0
                push!(rows, reshape(Array(view(sp.logits, 1:(V * (a + 1)))), V, a + 1))
            else
                r = teacher_cycle!(sp, nothing; nmax)
                append!(out, sp.history[(end - r.accepted):end])
                push!(rows, r.kept)
            end
        end
        (out, rows)
    end
    (t1, r1), (t2, r2) = runs
    t1 == t2 || error("self-check: cycle! gives tokens $t1, teacher_cycle! $t2")
    length(r1) == length(r2) && all(reinterpret(UInt32, a) == reinterpret(UInt32, b) for (a, b) in zip(r1, r2)) ||
        error("self-check: the kept logits of cycle! and teacher_cycle! differ")
    println("SELFCHECK: 64 tokens in $(length(r1)) cycles, tokens and kept logits bitwise equal")
    return flush(stdout)
end

# Rows of the CSV files.

fmt6(x) = @sprintf("%.6g", x)
plain_margin(r) = (r.la - r.lb) / r.lmax

# Rows of a chunk path against plain (or, with `other`, against that path, normalized by plain's largest |logit|).
function path_rows(p, name, plain, steps; other = nothing)
    return map(eachindex(steps)) do s
        q, r = plain.steps[s], steps[s]
        o = isnothing(other) ? q : other[s]
        agree = r.i == (isnothing(other) ? q.i : o.i)
        (p, name, s, plain.tokens[s], fmt6(plain_margin(q)), fmt6(abs((r.la - r.lb) - (o.la - o.lb)) / q.lmax), Int(agree), "", "", "")
    end
end

# The settings a file's rows depend on, one line: the commit (with `-dirty` for uncommitted changes to tracked files),
# NTOKENS, CHECK_T, FEW_VARIANT and DRAFT_MAX.
function run_meta()
    commit = readchomp(`git -C $(@__DIR__) describe --always --dirty --abbrev=40`)
    return "commit=$commit;NTOKENS=$NTOKENS;CHECK_T=$(join(CHECK_T, ' '));FEW_VARIANT=$(variant_name());DRAFT_MAX=$(join(DRAFT_MAX, ' '))"
end

meta_path(path) = path * ".meta"

# Throws unless `path` is absent or its sidecar `meta_path(path)` holds `meta`: rows of runs with other settings never mix.
function check_meta(path, meta)
    isfile(path) || return nothing
    mp = meta_path(path)
    isfile(mp) || throw(ArgumentError("$path has no metadata file $mp, so its rows cannot be merged with this run's; move it away"))
    old = readchomp(mp)
    old == meta || throw(ArgumentError("$path holds rows of a run with other settings: $old, this run's $meta"))
    return nothing
end

# Writes `rows` (first column the prompt) to `path` after the file's rows of other prompts, and `meta` to the sidecar
# `meta_path(path)`, after `check_meta`.
function replace_prompts(path, header, rows, meta)
    check_meta(path, meta)
    mine = Set(string(r[1]) for r in rows)
    kept = String[]
    if isfile(path)
        lines = readlines(path)
        first(lines) == header || throw(ArgumentError("$path has the header $(first(lines)), not $header"))
        kept = [l for l in lines[2:end] if !isempty(l) && !(first(split(l, ',')) in mine)]
    end
    write(meta_path(path), meta, '\n')
    return write(path, join([header; kept; [join(r, ',') for r in rows]], '\n'), '\n')
end

# Throws when REF_CSV `ref` is the run's own step file `own`: the gate would compare table16 with itself.
function check_ref_csv(ref, own)
    same = isfile(ref) && isfile(own) ? realpath(ref) == realpath(own) : normpath(abspath(ref)) == normpath(abspath(own))
    same && throw(ArgumentError("REF_CSV $ref is this run's own $own"))
    return nothing
end

const STEP_HEADER = "prompt,path,step,ref_token,plain_margin,dgap_rel,argmax_agree,cycle,accepted,own"
const PRODUCT_HEADER = "prompt,T,step,idx,fmt,K,M,route,ratio"

# The summary and the gate.

function path_stats(rs)
    isempty(rs) && error("no rows")
    d = [parse(Float64, r["dgap_rel"]) for r in rs]
    k = argmax(d)
    dis = [r for r in rs if r["argmax_agree"] == "0"]
    return (; n = length(d), rms = sqrt(mean(abs2, d)), median = median(d), p99 = quantile(d, 0.99), max = d[k], at = rs[k], disagree = length(dis), dis)
end

where_(r) = "$(r["prompt"]):$(r["step"]) (plain margin $(r["plain_margin"]))"

# Per DFlash path: accepted drafts and `own` per drafting cycle.
function acceptance_rows(rs)
    cyc = Dict((r["prompt"], r["cycle"]) => r for r in rs if r["cycle"] != "0")
    n = length(cyc)
    return n, sum(r -> parse(Int, r["accepted"]), values(cyc); init = 0) / max(n, 1), sum(r -> parse(Int, r["own"]), values(cyc); init = 0) / max(n, 1)
end

function summarize(dir, drafter)
    v = variant_name()
    rows = read_csv(joinpath(dir, "stepcheck_$v.csv"))
    prods = read_csv(joinpath(dir, "stepcheck_$(v)_products.csv"))
    out = Any[]
    stat!(section, name, stat, value) = (push!(out, (section, name, stat, value)); println("SUMMARY $section $name $stat $value"))
    prompts = sort(unique(r["prompt"] for r in rows))
    stat!("run", "prompts", "list", join(prompts, ' '))
    stat!("run", "meta", "line", readchomp(meta_path(joinpath(dir, "stepcheck_$v.csv"))))
    paths = unique(r["path"] for r in rows)
    stats = Dict(p => path_stats(filter(r -> r["path"] == p, rows)) for p in paths)
    if haskey(ENV, "REF_CSV")
        mine = Dict((r["prompt"], r["step"]) => r["ref_token"] for r in rows if r["path"] == "table16")
        theirs = filter(r -> r["path"] == "table16", read_csv(ENV["REF_CSV"]))
        refd = Dict((r["prompt"], r["step"]) => r["ref_token"] for r in theirs if r["prompt"] in prompts)
        refd == mine || error("REF_CSV $(ENV["REF_CSV"]): its table16 reference tokens are not this run's ($(length(refd)) and $(length(mine)) steps)")
        stats["ref_table16"] = path_stats(filter(r -> r["prompt"] in prompts, theirs))
        stat!("run", "REF_CSV", "file", ENV["REF_CSV"])
    end
    for (name, s) in sort(collect(stats); by = first)
        for f in (:n, :rms, :median, :p99, :max)
            stat!("dgap_rel", name, f, fmt6(getproperty(s, f)))
        end
        stat!("dgap_rel", name, "max_at", where_(s.at))
        stat!("argmax", name, "disagreements", s.disagree)
        for r in s.dis
            stat!("argmax", name, "disagreement", where_(r))
        end
    end
    theirs_path = joinpath(dir, "llamacpp_$(name_of(drafter)).csv")
    theirs = isfile(theirs_path) ? read_csv(theirs_path) : nothing
    for p in filter(startswith("dflash_d"), paths)
        d = parse(Int, chop(p; head = 8, tail = 0))
        n, acc, own = acceptance_rows(filter(r -> r["path"] == p, rows))
        stat!("acceptance", p, "drafting_cycles", n)
        stat!("acceptance", p, "accepted_per_cycle", fmt6(acc))
        stat!("acceptance", p, "own_per_cycle", fmt6(own))
        ll = isnothing(theirs) || !any(r -> parse(Int, r["d"]) == d, theirs) ? "n/a" : fmt6(acceptance(theirs, d, "draft_n_accepted", "draft_cycles"))
        stat!("acceptance", p, "llamacpp_accepted_per_cycle", ll)
    end
    ratios = [parse(Float64, r["ratio"]) for r in prods]
    for key in sort(unique((r["route"], r["fmt"], r["K"], r["M"]) for r in prods))
        rs = [parse(Float64, r["ratio"]) for r in prods if (r["route"], r["fmt"], r["K"], r["M"]) == key]
        name = "$(key[1]) $(key[2]) K=$(key[3]) M=$(key[4])"
        stat!("products", name, "count", length(rs))
        stat!("products", name, "max_ratio", fmt6(maximum(rs)))
        stat!("products", name, "min_ratio", fmt6(minimum(rs)))
    end
    pass_a = !isempty(ratios) && gate_a(ratios)
    bad = [r for r in prods if !gate_a([parse(Float64, r["ratio"])])]
    stat!("gate", "a", "products", length(ratios))
    stat!("gate", "a", "failing", length(bad))
    for r in first(bad, 20)
        stat!("gate", "a", "failing_product", "$(r["prompt"]) T=$(r["T"]) step=$(r["step"]) idx=$(r["idx"]) $(r["fmt"]) K=$(r["K"]) M=$(r["M"]) $(r["route"]) ratio=$(r["ratio"])")
    end
    stat!("gate", "a", "result", pass_a ? "pass" : "FAIL")
    refs = [stats[k] for k in ("cols16", "cols8_vs_cols16", "ref_table16") if haskey(stats, k)]
    cand = stats["table16"]
    for f in (:rms, :p99, :disagree)
        stat!("gate", "b", "$(f)_table16", fmt6(getproperty(cand, f)))
        stat!("gate", "b", "$(f)_reference_max", fmt6(maximum(r -> getproperty(r, f), refs)))
    end
    pass_b = gate_b(cand, refs)
    stat!("gate", "b", "kind", "statistical comparison, not a derived bound")
    stat!("gate", "b", "result", pass_b ? "pass" : "FAIL")
    write_csv(joinpath(dir, "stepcheck_$(v)_summary.csv"), "section,name,stat,value", out)
    flush(stdout)
    return pass_a && pass_b
end

# The run.

function main(target, drafter)
    println("pathof(AnviLLM) = ", pathof(AnviLLM), "; FEW_VARIANT ", variant_name(), "; CHECK_T ", CHECK_T)
    dir = target_dir(target)
    v = variant_name()
    meta = run_meta()
    println("META ", meta)
    # Before the runs, so that a file of other settings stops the run before its hours of work, not after.
    foreach(f -> check_meta(joinpath(dir, f), meta), ("plain.csv", "stepcheck_$v.csv", "stepcheck_$(v)_products.csv"))
    haskey(ENV, "REF_CSV") && check_ref_csv(ENV["REF_CSV"], joinpath(dir, "stepcheck_$v.csv"))
    f0 = read_gguf(target)
    tok = GGUFTokenizer(f0)
    ids = prompt_ids(f0, tok, dir)
    nctx = context_length(ids)
    f, m = load_target(target, nctx)
    t0 = time()
    head = load_dflash(read_gguf(drafter), ROCArray, m)
    AMDGPU.synchronize()
    @printf("LOAD %s: %.1f s\n", basename(drafter), time() - t0)
    st = ModelState(m, ROCArray; nctx, chunk = 512, capture = head.target_layers, graphs = false)
    ds = DFlashState(head, m; ctx = nctx, chunk = 512)
    V = m.output.w.M
    lg = ROCArray(zeros(Float32, V * CHUNK))
    snap = snapshot(st)
    report("after loading the drafter and the states")
    rows, prows, plains, refs = [], [], [], Dict{String, Any}()
    for (n, p) in enumerate(PROMPTS)
        place = findfirst(==(p), ALL_PROMPTS)
        prompt = ids[p]
        t0 = time()
        plain = plain_run(st, m, tok, prompt)
        N = length(plain.tokens)
        refs[p] = plain
        append!(plains, [(p, s, plain.tokens[s], plain.steps[s].la - plain.steps[s].lb, plain_margin(plain.steps[s])) for s in 1:N])
        @printf("PLAIN %s: %d tokens in %.1f s\n", p, N, time() - t0)
        ab = [(r.i, r.j) for r in plain.steps]
        ref = plain.tokens
        # (a): the chunks of table16 to check, by the first reference token's index.
        full = (N - 1 - CHUNK) ÷ CHUNK   # last index c of a full chunk at i = 16c + 1
        plan = Dict{Int, Vector{Int}}()
        for T in CHECK_T
            c = rand(Xoshiro(1000 * place + T), 0:full)
            push!(get!(plan, CHUNK * c + 1, Int[]), T)
        end
        tcheck = Ref(0.0)
        function at_chunk(i)
            haskey(plan, i) || return nothing
            snapshot!(snap, st)
            for T in plan[i]
                t1 = time()
                empty!(RECORDS)
                CAPTURE[] = true
                try
                    prefill!(st, m, Int32.(ref[i:(i + T - 1)]), length(prompt) + i - 1; logits = lg)
                finally
                    CAPTURE[] = false
                end
                isempty(RECORDS) && error("no product recorded in the chunk of $T at step $(i + 1)")
                rs = map(product_check, RECORDS)
                for (rec, r) in zip(RECORDS, rs)
                    push!(prows, (p, T, i + 1, rec.idx, nameof(typeof(rec.w.fmt)), rec.w.K, rec.w.M, rec.route, fmt6(r)))
                end
                empty!(RECORDS)
                restore!(st, snap)
                dt = time() - t1
                tcheck[] += dt
                @printf("PRODUCTS %s T=%d step %d: %d products, largest ratio %.3g, smallest %.3g; %.1f s\n", p, T, i + 1, length(rs), maximum(rs), minimum(rs), dt)
                flush(stdout)
            end
            return nothing
        end
        t0 = time()
        res = chunk_run(st, m, lg, prompt, ref, CHUNK; ab, at_chunk, keep = n == 1)
        table = n == 1 ? res[1] : res
        @printf("TABLE16 %s: %.1f s, of which %.1f s in %d checked chunks\n", p, time() - t0, tcheck[], length(CHECK_T))
        if n == 1
            t0 = time()
            again, L2 = chunk_run(st, m, lg, prompt, ref, CHUNK; ab, keep = true)
            same = reinterpret(UInt32, res[2]) == reinterpret(UInt32, L2)
            @printf("DETERMINISM %s: table16 again %.1f s; logits of all %d steps bitwise equal: %s\n", p, time() - t0, N, same)
            same || error("determinism: the two table16 runs of $p differ at steps $(findall(s -> reinterpret(UInt32, res[2][:, s]) != reinterpret(UInt32, L2[:, s]), 1:N))")
            res = L2 = nothing
        end
        t0 = time()
        c16 = chunk_run(st, m, lg, prompt, ref, 16; ab, force = :cols)
        c8 = chunk_run(st, m, lg, prompt, ref, 8; ab, force = :cols)
        @printf("COLS %s: cols16 and cols8 %.1f s\n", p, time() - t0)
        append!(rows, path_rows(p, "table16", plain, table))
        append!(rows, path_rows(p, "cols16", plain, c16))
        append!(rows, path_rows(p, "cols8_vs_cols16", plain, c8; other = c16))
        flush(stdout)
    end
    t0 = time()
    sp = Speculator(m, head, st, ds; nmax = 15, p_min = P_MIN)
    selfcheck(sp, ids[first(PROMPTS)])
    release!(sp)
    @printf("SELFCHECK: %.1f s with the speculator's construction\n", time() - t0)
    for d in DRAFT_MAX
        sp = Speculator(m, head, st, ds; nmax = d, p_min = P_MIN)
        for p in PROMPTS
            t0 = time()
            plain = refs[p]
            ref = plain.tokens
            N = length(ref)
            first_token = AnviLLM.start!(sp, ids[p])
            first_token == ref[1] || error("d=$d $p: the speculator's first token is $first_token, plain's $(ref[1])")
            done, cycle = 1, 0
            while done < N
                k0 = sp.drafted
                r = teacher_cycle!(sp, view(ref, (done + 1):N); nmax = min(d, N - done - 1))
                c = sp.drafted > k0 ? (cycle += 1) : 0
                for j in 1:(r.accepted + 1)
                    s = done + j
                    q = plain.steps[s]
                    l = view(r.kept, :, j)
                    dgap = abs((Float64(l[q.i]) - Float64(l[q.j])) - (q.la - q.lb)) / q.lmax
                    push!(rows, (p, "dflash_d$d", s, ref[s], fmt6(plain_margin(q)), fmt6(dgap), Int(argmax(l) == q.i), c, r.accepted, r.own))
                end
                done += r.accepted + 1
            end
            @printf("DFLASH d=%d %s: %d steps, %d drafting cycles, %d drafts, %d kept; %.1f s\n", d, p, N, cycle, sp.drafted, sp.accepted, time() - t0)
            flush(stdout)
        end
        release!(sp)
    end
    @printf("COPY of kept logits: %d rows in %.2f s (%.2f s per 1000 rows)\n", COPY.rows[], COPY.s[], 1000 * COPY.s[] / max(COPY.rows[], 1))
    report("after the runs")
    replace_prompts(joinpath(dir, "plain.csv"), "prompt,step,token,gap,margin", plains, meta)
    replace_prompts(joinpath(dir, "stepcheck_$v.csv"), STEP_HEADER, rows, meta)
    replace_prompts(joinpath(dir, "stepcheck_$(v)_products.csv"), PRODUCT_HEADER, prows, meta)
    release!(snap)
    foreach(release!, (ds, st, head, m))
    pass = summarize(dir, drafter)
    println(pass ? "STEPCHECK: pass" : "STEPCHECK: FAIL")
    return pass
end

function host_selfcheck()
    @testset "stepcheck host checks" begin
        rng = Xoshiro(1)
        M, K = 64, 512
        w = AnviLLM.QWeight(q4k_random(rng, M, K), AnviLLM.Q4KFormat(), K, M)
        x = randn(rng, Float32, K, 4)
        tb = weight_tables(w)
        exact_y = tb.W * Float64.(x)
        bound = product_bound(:cols, tb, nothing, AnviLLM.get_backend(w.data), Float64.(x))
        @test product_check_host(w, x, exact_y, :cols) <= 1                  # the exact product passes
        @test product_check_host(w, x, exact_y .+ 2 .* bound, :cols) > 1     # off by twice the bound fails
        @test_throws "no bound for route :gpu" product_check_host(w, x, exact_y, :gpu)

        sub = weight_tables(w; rows = [3, 17, 64])
        @test sub.M == 3 && sub.Mw == M
        @test sub.W == tb.W[[3, 17, 64], :] && sub.Wd == tb.Wd[[3, 17, 64], :] && sub.ks == tb.ks
        @test_throws "outside 1:64" weight_tables(w; rows = [0, 3])

        # The redefined `dflash_product!` records a host product, whose check passes and is not 0.
        y = zeros(Float32, M * 4)
        empty!(RECORDS)
        CAPTURE[] = true
        AnviLLM.dflash_product!(y, w, vec(x), 4, (; packed = nothing, act = nothing, few = nothing); prefer = :cols)
        CAPTURE[] = false
        rec = only(RECORDS)
        @test rec.route === :cols && rec.y == y && rec.x == vec(x)
        @test 0 < product_check(rec) <= 1
        empty!(RECORDS)

        # A forced run sets every table entry at up to T columns, the shorter last chunk's included, and restores them.
        R = AnviLLM.PRODUCT_ROUTES
        before = copy(R)
        @test any(k -> k[4] == 15 && R[k].route === :few, keys(R)) && any(k -> k[4] == 7 && R[k].route === :few, keys(R))
        for T in (16, 8)
            forced(:cols, T) do
                @test FORCED[] === :cols
                @test all(k -> R[k].route === :cols, filter(k -> k[4] <= T, collect(keys(R))))
                @test all(k -> R[k] == before[k], filter(k -> k[4] > T, collect(keys(R))))
            end
        end
        @test R == before && isnothing(FORCED[])
        # A product on the forced route passes; one on another route throws, and FORCED is cleared after it.
        scratch = (; packed = nothing, act = nothing, few = nothing)
        @test forced(() -> AnviLLM.dflash_product!(y, w, vec(x), 4, scratch; prefer = :cols), :cols, 4) == y
        @test_throws "a run forced to :tile multiplied Q4KFormat K=512 M=64 at T=4 on :cols" forced(:tile, 4) do
            AnviLLM.dflash_product!(y, w, vec(x), 4, scratch; prefer = :cols)
        end
        @test R == before && isnothing(FORCED[])

        @test gate_a([0.5, 1.0])
        @test !gate_a([0.5, 0.0])     # a ratio of exactly 0 fails
        @test !gate_a([0.5, NaN]) && !gate_a([Inf]) && !gate_a([1.01])
        s(rms, p99, disagree) = (; rms, p99, disagree)
        @test gate_b(s(1, 2, 3), [s(1, 1, 3), s(0, 2, 0)])
        @test !gate_b(s(1, 2, 4), [s(1, 1, 3), s(0, 2, 0)])
        @test !gate_b(s(1, 3, 3), [s(1, 1, 3), s(0, 2, 0)])
        @test gate_b(s(9, 2, 3), [s(1, 1, 3), s(0, 2, 0)])   # rms decides nothing

        @test top_two(Float32[1, 5, 3, 5]) == (2, 4)
        @test top_two([9.0, 1.0]) == (1, 2)
        mktempdir() do dir
            path = joinpath(dir, "x.csv")
            meta = run_meta()
            @test startswith(meta, "commit=") && occursin(";NTOKENS=$NTOKENS;", meta) && occursin(";FEW_VARIANT=$(variant_name());", meta)
            replace_prompts(path, "prompt,v", [("a", 1), ("b", 2)], meta)
            replace_prompts(path, "prompt,v", [("b", 3), ("c", 4)], meta)
            @test [(r["prompt"], r["v"]) for r in read_csv(path)] == [("a", "1"), ("b", "3"), ("c", "4")]
            @test readchomp(meta_path(path)) == meta
            # Rows of other settings, or of a file without metadata, are refused and leave the file as it was.
            other = replace(meta, "NTOKENS=$NTOKENS" => "NTOKENS=$(NTOKENS + 1)")
            @test_throws "holds rows of a run with other settings" replace_prompts(path, "prompt,v", [("d", 5)], other)
            @test [r["prompt"] for r in read_csv(path)] == ["a", "b", "c"] && readchomp(meta_path(path)) == meta
            rm(meta_path(path))
            @test_throws "has no metadata file" replace_prompts(path, "prompt,v", [("d", 5)], meta)
            # REF_CSV naming the run's own step file is refused, whether or not that file exists yet.
            own = joinpath(dir, "stepcheck_f16x2.csv")
            @test_throws "is this run's own" check_ref_csv(joinpath(dir, ".", "stepcheck_f16x2.csv"), own)
            write(own, "x\n")
            symlink(own, joinpath(dir, "ref.csv"))
            @test_throws "is this run's own" check_ref_csv(joinpath(dir, "ref.csv"), own)
            @test isnothing(check_ref_csv(path, own))
        end
    end
    return nothing
end

# A top-level statement of its own, so that the run's calls see the redefinition.
abspath(PROGRAM_FILE) == (@__FILE__) && install_product_hook(on_product!)

if abspath(PROGRAM_FILE) == @__FILE__
    if SELFCHECK
        host_selfcheck()
    else
        main(ARGS[1], ARGS[2]) || exit(1)
    end
end
