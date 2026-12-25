# Held-out choice of a DFlash walk's stopping threshold, from recorded cycles and measured cycle times (no model):
#
#   julia bench/dflash/stop_rule.jl VERIFY_LOG CYCLES_CSV [CYCLES_CSV ...]
#
# VERIFY_LOG is the output of `cycle_breakdown.jl` with NVERIFY > 0 at DRAFT_MAX = 15. Each CYCLES_CSV is a
# `cycles_*_d15.csv` of `accept.jl dflash` with CYCLES=1 and p_min = 0 (one token window), whose rows hold each
# cycle's whole walk with the margin and the probability of every row (`walk_margins`).
#
# The cost of a cycle that verifies T positions is c(T) = V(T) + O(T): V the verify median, with the share of
# recorded verifies among that T's cycles paid at the recorded median and the rest at the replayed or direct one;
# O the median of the cycle's other phases. The log's cycles of T = 1 draft no block, while a walk cut before its
# first row still drafts the whole block, so O(1) is O(2). Medians of the prompts are pooled weighted by cycles.
#
# A cycle's accepted drafts `a` are the step of pos0 to the next cycle of the same prompt, less one; each prompt's
# last cycle and any cycle with fewer than 15 drafts are left out. A threshold θ on a row quantity keeps the drafts
# before the first row below θ (`select_drafts!`'s break; n_min = 0, so none may be kept): d' drafts, of which
# min(a, d') are accepted, at the cost c(d' + 1). The score of a set of cycles is Σ (min(a, d') + 1) / Σ c(d' + 1),
# tokens per ms; θ = 0 is the fixed block of 15. Each cycle keeps its recorded walk, so a cut that would move the
# later cycles' positions is not followed.
#
# Quantities: `p` the probability 1 / Σ exp(score - best) (`p_min`), `g` the gap between the two best scores over
# the largest score magnitude. Per quantity and window: θ swept on one fold of prompts and scored on the other, each
# way, the folds FOLD_A and the rest; the plateau around the best θ on all six prompts (its grid neighbours' scores
# relative to it).
using Printf
include(joinpath(@__DIR__, "common.jl"))

const FOLD_A = ["dispatch_types_03", "performance_05", "lessons_07"]
const GRIDS = Dict(
    "p" => [0.0; 0.005; 0.01:0.01:0.1; 0.12:0.02:0.3; 0.35:0.05:0.9],
    "g" => [0.0; 0.001; 0.002; 0.003; 0.005; 0.0075; 0.01:0.005:0.05; 0.06:0.01:0.1; 0.12:0.02:0.2],
)
const NBLOCK = 15

# c(T) for T = 1:NBLOCK + 1 from the verify sweep's lines.
function cycle_costs(log)
    rx = r"^VERIFY (\S+) d=(\d+) T=(\d+) (replayed|direct|recorded): (\d+) cycles, verify median ([\d.]+) ms, other phases median ([\d.]+) ms"
    lines = [m for m in (match(rx, l) for l in eachline(log)) if !isnothing(m)]
    all(m -> parse(Int, m[2]) == NBLOCK, lines) || error("$log holds a sweep of another block than $NBLOCK")
    stats = Dict{Tuple{Int, String}, Tuple{Float64, Float64, Int}}()
    for m in lines
        T, path, n, v, o = parse(Int, m[3]), m[4], parse(Int, m[5]), parse(Float64, m[6]), parse(Float64, m[7])
        a = get(stats, (T, path), (0.0, 0.0, 0))
        stats[(T, path)] = (a[1] + n * v, a[2] + n * o, a[3] + n)
    end
    V, O, share = zeros(NBLOCK + 1), zeros(NBLOCK + 1), zeros(NBLOCK + 1)
    for T in 1:(NBLOCK + 1)
        fast = [p for p in ("replayed", "direct") if haskey(stats, (T, p))]
        isempty(fast) && error("T = $T has no replayed or direct verify in $log")
        nf = sum(stats[(T, p)][3] for p in fast)
        vf = sum(stats[(T, p)][1] for p in fast) / nf
        rec = get(stats, (T, "recorded"), (0.0, 0.0, 0))
        share[T] = rec[3] / (nf + rec[3])
        V[T] = iszero(rec[3]) ? vf : (1 - share[T]) * vf + share[T] * rec[1] / rec[3]
        O[T] = (sum(stats[(T, p)][2] for p in fast) + rec[2]) / (nf + rec[3])
    end
    O[1] = O[2]
    return V .+ O, V, O, share
end

# Per kept cycle: prompt, accepted drafts, and the walk's probabilities and relative gaps.
function read_cycles(path)
    rows = read_csv(path)
    haskey(first(rows), "probs") || error("$path has no probs column")
    out = []
    for p in ALL_PROMPTS
        rs = [r for r in rows if r["prompt"] == p]
        for i in 1:(length(rs) - 1)
            drafts = parse_ids(rs[i]["drafts"])
            length(drafts) == NBLOCK || continue
            a = parse(Int, rs[i + 1]["pos0"]) - parse(Int, rs[i]["pos0"]) - 1
            0 <= a <= NBLOCK || error("$path: $p at pos0 $(rs[i]["pos0"]) accepts $a drafts")
            push!(out, (; prompt = p, a, probs = parse.(Float64, split(rs[i]["probs"])), gaps = parse.(Float64, split(rs[i]["margins"]))))
        end
    end
    return out
end

kept(vals, θ) = something(findfirst(<(θ), vals), length(vals) + 1) - 1
row_values(x, q) = q == "p" ? x.probs : x.gaps

# Tokens and ms of `cycles` with threshold θ on quantity `q`.
function totals(cycles, q, θ, c)
    tokens, ms = 0, 0.0
    for x in cycles
        d = kept(row_values(x, q), θ)
        tokens += min(x.a, d) + 1
        ms += c[d + 1]
    end
    return tokens, ms
end
score(cycles, q, θ, c) = /(totals(cycles, q, θ, c)...)

best_θ(cycles, q, c) = argmax(θ -> score(cycles, q, θ, c), GRIDS[q])

function window(path, c)
    cycles = read_cycles(path)
    A = [x for x in cycles if x.prompt in FOLD_A]
    B = [x for x in cycles if !(x.prompt in FOLD_A)]
    println("WINDOW $path: $(length(cycles)) cycles ($(length(A)) in fold A, $(length(B)) in fold B); fixed d = 15: ", @sprintf("%.4f", score(cycles, "p", 0.0, c)), " tokens/ms")
    result = Dict{String, Any}()
    for q in ("p", "g")
        held = []
        for (name, sweep, test) in (("A -> B", A, B), ("B -> A", B, A))
            θ = best_θ(sweep, q, c)
            s, s0 = score(test, q, θ, c), score(test, q, 0.0, c)
            push!(held, (; θ, s, s0, test))
            @printf("HELDOUT %s %s: θ = %g swept on %s, held-out %.4f against d = 15 %.4f tokens/ms: %+.1f%%\n", q, name, θ, name[1:1], s, s0, 100 * (s / s0 - 1))
        end
        # Pooled held-out: each fold scored with the other's θ.
        tok, ms = sum(h -> totals(h.test, q, h.θ, c)[1], held), sum(h -> totals(h.test, q, h.θ, c)[2], held)
        grid = GRIDS[q]
        θall = best_θ(cycles, q, c)
        i = findfirst(==(θall), grid)
        sall = score(cycles, q, θall, c)
        nb = [grid[j] for j in (i - 1, i + 1) if checkindex(Bool, eachindex(grid), j)]
        @printf("POOLED %s: held-out %.4f tokens/ms; all six prompts best θ = %g at %.4f (%+.1f%% over d = 15), neighbours %s\n", q, tok / ms, θall, sall, 100 * (sall / score(cycles, q, 0.0, c) - 1), join((@sprintf("θ = %g: %+.1f%%", t, 100 * (score(cycles, q, t, c) / sall - 1)) for t in nb), ", "))
        for t in grid
            @printf("SWEEP %s θ = %-7g all %.4f  A %.4f  B %.4f  mean d' %.2f\n", q, t, score(cycles, q, t, c), score(A, q, t, c), score(B, q, t, c), sum(x -> kept(row_values(x, q), t), cycles) / length(cycles))
        end
        result[q] = (; held, pooled = tok / ms, θall, neighbours = [score(cycles, q, t, c) / sall - 1 for t in nb])
    end
    return result
end

function main(log, paths)
    c, V, O, share = cycle_costs(log)
    for T in 1:(NBLOCK + 1)
        @printf("COST T=%2d: V %.2f ms (recorded share %.2f), O %.2f ms, c %.2f ms\n", T, V[T], share[T], O[T], c[T])
    end
    return [window(p, c) for p in paths]
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2:end])
end
