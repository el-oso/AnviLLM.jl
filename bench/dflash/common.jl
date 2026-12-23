# Settings and package-free helpers shared by accept.jl and llamacpp.jl (checked by accept_selfcheck.jl).

const ALL_PROMPTS = ["dispatch_types_03", "performance_05", "metaprogramming_02", "strings_io_dates_04", "lessons_07", "linalg_sparse_02"]
# The prompts a run decodes: PROMPTS, a comma-separated subset of ALL_PROMPTS (all of them by default).
const PROMPTS = let ps = String.(split(get(ENV, "PROMPTS", join(ALL_PROMPTS, ',')), ','))
    all(in(ALL_PROMPTS), ps) || throw(ArgumentError("PROMPTS = $(ENV["PROMPTS"]) names a prompt outside $ALL_PROMPTS"))
    ps
end
const PROMPT_DIR = get(ENV, "PROMPT_DIR", "/home/el_oso/Documents/claude/AnviLLM-nano/bench/nano/prompts")
const OUT = get(ENV, "OUT", joinpath(@__DIR__, "..", "results", "dflash"))
const NTOKENS = parse(Int, get(ENV, "NTOKENS", "1024"))
# `dflash` decodes after the prompt and the first START tokens of the plain reference.
const START = parse(Int, get(ENV, "START", "0"))
const PREFILL_TOKENS = parse(Int, get(ENV, "PREFILL_TOKENS", "7800"))
const DRAFT_MAX = parse.(Int, split(get(ENV, "DRAFT_MAX", "3,7,15"), ','))
const TOL = parse(Float64, get(ENV, "TOL", "1e-3"))
const ACC_TOL = 0.05   # the accepted drafts per cycle of the two engines agree within this fraction

name_of(path) = first(splitext(basename(path)))
target_dir(target) = mkpath(joinpath(OUT, name_of(target)))

# Gap between the two largest values of `v`, and that gap over the largest magnitude in `v`.
function top2(v)
    i = argmax(v)
    g = v[i] - maximum(v[j] for j in eachindex(v) if j != i)
    return g, g / maximum(abs, v)
end

# The first index where two id lists differ, counting a missing entry as a difference; `nothing` when equal.
first_difference(a, b) = findfirst(k -> k > length(a) || k > length(b) || a[k] != b[k], 1:max(length(a), length(b)))

# `(verdict, i)` for greedy tokens `got` against the reference `want` whose top-2 gaps over their largest logit are
# `margins`: `:equal` (i = 0), `:near_tie` (first difference i at a reference margin of at most 2tol), or `:mismatch`
# (the first token differs, or the first difference is not a near-tie). Tokens after the first difference are not compared.
function agreement(got, want, margins, tol)
    Base.require_one_based_indexing(got, want, margins)
    length(margins) == length(want) || throw(DimensionMismatch("$(length(want)) reference tokens, $(length(margins)) margins"))
    i = first_difference(got, want)
    isnothing(i) && return :equal, 0
    # Equal tokens up to the shorter sequence end both on the same token: a length difference alone is a bug.
    i > min(length(got), length(want)) && throw(ArgumentError("equal tokens but lengths $(length(got)) and $(length(want))"))
    return (i > 1 && margins[i] <= 2tol ? :near_tie : :mismatch), i
end

# The greedy walk of a DFlash selector lattice of rows of `k + k^2` values (`select_drafts!`'s layout), for its
# first `count` rows: the tokens and, per row, the gap between the best and second-best successor score in the row
# of the predecessor chosen, that gap over the largest magnitude among those scores, and the probability
# `1 / Σ exp(score - best)` of the chosen successor (`select_drafts!`'s `p_min` test).
function walk_margins(lat, k, count)
    Base.require_one_based_indexing(lat)
    row = k + k * k
    tokens, gaps, margins, probs = Int[], Float64[], Float64[], Float64[]
    pred = 0
    for i in 0:(count - 1)
        s = Float64.(lat[(i * row + k + pred * k + 1):(i * row + k + pred * k + k)])
        best = argmax(s)
        g, r = top2(s)
        push!(tokens, Int(lat[i * row + best]))
        push!(gaps, g)
        push!(margins, r)
        push!(probs, 1 / sum(x -> exp(x - s[best]), s))
        pred = best - 1
    end
    return tokens, gaps, margins, probs
end

# The rows of a CSV file with a header line and no quoted fields, as Dicts of strings.
function read_csv(path)
    lines = readlines(path)
    header = split(lines[1], ',')
    return [Dict(zip(header, split(l, ','; limit = length(header)))) for l in lines[2:end] if !isempty(l)]
end

write_csv(path, header, rows) = write(path, join([header; [join(r, ',') for r in rows]], '\n'), '\n')

# Writes `rows` (first columns `d` and `prompt`) to `path` after the rows the file holds for other pairs of draft_max
# and prompt, so that runs of different draft_max values or prompts add to one file.
function update_csv(path, header, rows)
    kept = String[]
    if isfile(path)
        lines = readlines(path)
        first(lines) == header || throw(ArgumentError("$path has the header $(first(lines)), not $header"))
        new = Set((string(r[1]), string(r[2])) for r in rows)
        kept = [l for l in lines[2:end] if !isempty(l) && !(Tuple(split(l, ','; limit = 3)[1:2]) in new)]
    end
    return write(path, join([header; kept; [join(r, ',') for r in rows]], '\n'), '\n')
end

# The integer `Val` parameters of a launch's argument-type string, as " K=… M=… H=…" for the three of a `few_kernel!` and
# " V1=… V2=…" otherwise, in argument order; "" when there are none.
function shape_suffix(typestr::AbstractString)
    vals = [m.captures[1] for m in eachmatch(r"Val\{(\d+)\}", typestr)]
    isempty(vals) && return ""
    names = length(vals) == 3 && occursin("few_kernel", typestr) ? ["K", "M", "H"] : ["V$i" for i in eachindex(vals)]
    return join(" $n=$v" for (n, v) in zip(names, vals))
end

ids_string(v) = join(v, ' ')
parse_ids(s) = isempty(strip(s)) ? Int[] : parse.(Int, split(s))

# Mean accepted drafts per drafting cycle over the rows of draft_max `d`: Σ accepted / Σ drafting cycles.
function acceptance(rows, d, acc_key, cycles_key)
    rs = filter(r -> parse(Int, r["d"]) == d, rows)
    return sum(r -> parse(Int, r[acc_key]), rs) / sum(r -> parse(Int, r[cycles_key]), rs)
end

# The ids accept.jl wrote to DIR/ids for prompt `name`.
read_ids(dir, name) = parse.(Int, readlines(joinpath(dir, "ids", name * ".txt")))

# Positions every state holds: the longest of the prompts, START and NTOKENS, or the long prompt and a few tokens.
context_length(ids) = max(maximum(length(ids[p]) for p in ALL_PROMPTS) + START + NTOKENS + 16, PREFILL_TOKENS + 64)

vram_used_mb() = parse(Int, match(r"USED_VRAM:\s*(\d+)", read(`amd-smi metric -m`, String))[1])
