# Offline simulation of DFlash walk-stopping rules from full-walk cycle CSVs (no model, no GPU):
#
#   julia bench/dflash/stop_rule_sim.jl VERIFY_LOG FULLWALK_DIR [MEASURED05_DIR]
#
# VERIFY_LOG is a `cycle_breakdown.jl` NVERIFY sweep at DRAFT_MAX = 15 (verify ms by T). FULLWALK_DIR holds the P_MIN = 0
# run of `accept.jl dflash` with CYCLES=1: `cycles_*_d{3,7,15}.csv` (every cycle's whole walk, with the probability of every
# row) and `dflash_*.csv` (per prompt decode seconds and cycles). MEASURED05_DIR holds the `dflash_*.csv` of a P_MIN = 0.5
# run of the same prompts, used only to check the simulation.
#
# Cycle model, per cycle that drafts k tokens: time = V(k + 1) + O_d, tokens = min(a, k) + 1.
#   V(T)  the verify median of T positions, pooled over prompts and paths as in stop_rule.jl's `cycle_costs`.
#   O_d   everything else: the drafter forwards the whole block of d whatever the walk keeps (the walk is a selection on
#         the block's lattice), so O_d does not depend on k. It is calibrated per d from the P_MIN = 0 run as
#         (decode ms - Σ V(d + 1)) / cycles, and is never fitted to a P_MIN = 0.5 run.
#   a     the cycle's accepted drafts: the step of pos0 to the next cycle of the same prompt, less one. A prompt's last
#         cycle is left out.
# A rule keeps a prefix of the recorded walk; a cut does not move later cycles' positions or contexts, so later drafts
# are those of the full walk (a bias that grows with the share of cut cycles).
#
# Rules, as `select_drafts!` applies them (the walk stops before the first row that fails the test):
#   token θ  stop before a row whose probability is below θ (`p_min`).
#   cum c    stop before a row whose cumulative product of probabilities is below c.
#   floor f  with mode :force at least f drafts are kept whatever the test says; with :drop a walk shorter than f is
#            dropped (`n_min`).
#   cap m    at most m drafts.
using Printf
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "stop_rule.jl"))

const DS = (3, 7, 15)
const TOKEN_GRID = [0.0; 0.05:0.05:0.95; 0.97; 0.99]
const CUM_GRID = [0.0; 0.05:0.05:0.95]

# Number of drafts a rule keeps from the walk probabilities `p`.
function drafted(p, kind, θ, f, mode, cap)
    n, c = 0, 1.0
    for x in p
        n >= cap && break
        c *= x
        (kind == :token ? x : c) < θ && break
        n += 1
    end
    return n < f ? (mode == :force ? min(f, cap) : 0) : n
end

# Per prompt tok/s of `cycles` (a vector of (; prompt, a, p)) under `rule` and the costs V (index T) and O, and the
# mean drafts per cycle.
function rate(cycles, V, O, rule)
    tok, ms, drafts = Dict{String, Int}(), Dict{String, Float64}(), 0
    for x in cycles
        k = drafted(x.p, rule...)
        tok[x.prompt] = get(tok, x.prompt, 0) + min(x.a, k) + 1
        ms[x.prompt] = get(ms, x.prompt, 0.0) + V[k + 1] + O
        drafts += k
    end
    return Dict(p => 1000 * tok[p] / ms[p] for p in keys(tok)), drafts / length(cycles)
end
mean_rate(cycles, V, O, rule) = (r = first(rate(cycles, V, O, rule)); sum(values(r)) / length(r))

function walk_cycles(path)
    rows = read_csv(path)
    out = []
    for p in ALL_PROMPTS
        rs = [r for r in rows if r["prompt"] == p]
        for i in 1:(length(rs) - 1)
            a = parse(Int, rs[i + 1]["pos0"]) - parse(Int, rs[i]["pos0"]) - 1
            probs = parse.(Float64, split(rs[i]["probs"]))
            0 <= a <= length(probs) || error("$path: $p at pos0 $(rs[i]["pos0"]) accepts $a of $(length(probs)) drafts")
            push!(out, (; prompt = p, a, p = probs))
        end
    end
    return out
end

function dflash_rows(dir)
    f = only(filter(n -> startswith(n, "dflash_") && !endswith(n, "_prefill.csv"), readdir(dir)))
    return read_csv(joinpath(dir, f))
end

# O_d: the P_MIN = 0 run's decode ms per cycle less the verify cost of a full block.
function calibrate(rows, d, V)
    rs = [r for r in rows if parse(Int, r["d"]) == d]
    ms = sum(parse(Float64, r["decode_s"]) for r in rs) * 1000
    n = sum(parse(Int, r["cycles"]) for r in rs)
    return (ms - n * V[d + 1]) / n
end

meanstd(v) = (sum(v) / length(v), sqrt(sum(abs2, v .- sum(v) / length(v)) / (length(v) - 1)))

function validate(d, V, O, cycles, rows0, rows05)
    for (name, p_min, rows) in (("P_MIN=0", 0.0, rows0), ("P_MIN=0.5", 0.5, rows05))
        isnothing(rows) && continue
        ms = [r for r in rows if parse(Int, r["d"]) == d]
        r, kmean = rate(cycles, V, O, (:token, p_min, 0, :force, d))
        sim = [r[p] for p in ALL_PROMPTS]
        meas = [parse(Float64, only(m for m in ms if m["prompt"] == p)["decode_tps"]) for p in ALL_PROMPTS]
        dr = sum(parse(Int, m["drafted"]) for m in ms) / sum(parse(Int, m["cycles"]) for m in ms)
        mu, sd = meanstd(sim .- meas)
        @printf(
            "VALIDATE d=%2d %-9s simulated %.2f tok/s, %.2f drafts/cycle; measured %.2f, %.2f drafts/cycle; per-prompt diff mean %+.2f, sd %.2f, sd of mean %.2f\n",
            d, name, sum(sim) / 6, kmean, sum(meas) / 6, dr, mu, sd, sd / sqrt(6)
        )
    end
    return
end

function search(cycles, V, O, d)
    rules = Tuple[]
    for (kind, grid) in ((:token, TOKEN_GRID), (:cum, CUM_GRID)), θ in grid, f in 0:2, mode in (:force, :drop), cap in 1:d
        (iszero(f) && mode == :drop) && continue
        f <= cap && push!(rules, (kind, θ, f, mode, cap))
    end
    return sort!([(mean_rate(cycles, V, O, r), r) for r in rules]; by = first, rev = true)
end

function report(d, V, cycles, rows0, rows05)
    O = calibrate(rows0, d, V)
    @printf("CALIBRATE d=%2d: O = %.2f ms, %d cycles\n", d, O, length(cycles))
    validate(d, V, O, cycles, rows0, rows05)
    scored = search(cycles, V, O, d)
    p0 = (:token, 0.0, 0, :force, d)
    base = mean_rate(cycles, V, O, p0)
    @printf("BEST d=%2d baseline P_MIN=0 %.2f tok/s\n", d, base)
    for (name, pred) in (
            ("any rule", r -> true), ("token, floor 0, cap d", r -> r[1] == :token && iszero(r[3]) && r[5] == d),
            ("token, any floor, cap d", r -> r[1] == :token && r[5] == d), ("cum, any floor, cap d", r -> r[1] == :cum && r[5] == d),
            ("fixed length (θ=0), any cap", r -> iszero(r[2]) && iszero(r[3])),
        )
        s, r = first(filter(s -> pred(s[2]), scored))
        @printf("BEST d=%2d %-28s %.2f tok/s (%+.1f%% over P_MIN=0) rule %s\n", d, name, s, 100 * (s / base - 1), r)
    end
    # Held-out: the best rule of one fold of prompts, scored on the other.
    A = [x for x in cycles if x.prompt in FOLD_A]
    B = [x for x in cycles if !(x.prompt in FOLD_A)]
    for (tr, te) in ((A, B), (B, A))
        r = first(search(tr, V, O, d))[2]
        @printf("HELDOUT d=%2d rule %s: %.2f tok/s on the other fold (its P_MIN=0: %.2f)\n", d, r, mean_rate(te, V, O, r), mean_rate(te, V, O, p0))
    end
    return
end

# Accounting check on synthetic cycles with a known answer.
function selfcheck()
    V = [10.0, 20.0, 30.0, 40.0]
    cyc = [(; prompt = "x", a = 2, p = [0.9, 0.9, 0.1]), (; prompt = "x", a = 0, p = [0.2, 0.9, 0.9])]
    near(a, b) = abs(a - b) < 1.0e-9
    @assert drafted([0.9, 0.9, 0.1], :token, 0.5, 0, :force, 3) == 2
    @assert iszero(drafted([0.2, 0.9, 0.9], :token, 0.5, 0, :force, 3))
    @assert drafted([0.2, 0.9, 0.9], :token, 0.5, 1, :force, 3) == 1
    @assert iszero(drafted([0.2, 0.9, 0.9], :token, 0.5, 1, :drop, 3))
    @assert drafted([0.9, 0.9, 0.9], :token, 0.5, 0, :force, 2) == 2
    @assert drafted([0.9, 0.9, 0.9], :cum, 0.8, 0, :force, 3) == 2  # 0.9 and 0.81 pass, 0.729 fails
    # P_MIN = 0: both cycles draft 3 (T = 4, 40 ms + O = 5 each); tokens 3 and 1.
    r, k = rate(cyc, V, 5.0, (:token, 0.0, 0, :force, 3))
    @assert near(r["x"], 1000 * 4 / 90) && near(k, 3)
    # θ = 0.5: cycle 1 drafts 2 (30 ms, 3 tokens), cycle 2 drafts 0 (10 ms, 1 token).
    r, k = rate(cyc, V, 5.0, (:token, 0.5, 0, :force, 3))
    @assert near(r["x"], 1000 * 4 / 50) && near(k, 1)
    # Calibration inverts the P_MIN = 0 time: 2 cycles, 90 ms of decode, V(4) = 40 give O = 5.
    return @assert near(calibrate([Dict("d" => "3", "decode_s" => "0.09", "cycles" => "2")], 3, V), 5.0)
end

function main(log, fulldir, dir05)
    selfcheck()
    println("SELFCHECK ok")
    _, V, _, _ = cycle_costs(log)
    rows0 = dflash_rows(fulldir)
    rows05 = isnothing(dir05) ? nothing : dflash_rows(dir05)
    for d in DS
        name = only(filter(n -> startswith(n, "cycles_") && endswith(n, "_d$d.csv"), readdir(fulldir)))
        report(d, V, walk_cycles(joinpath(fulldir, name)), rows0, rows05)
    end
    return
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2], length(ARGS) >= 3 ? ARGS[3] : nothing)
end
