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

# Readers of a llama-server DFlash dump (LLAMA_DFLASH_DUMP; the format is described in teacher_features.jl) and
# comparisons of two selector lattices.
# The last dumped row of each position below pos0, as a K × pos0 matrix; throws when a position is missing.
function llama_features(path, K, pos0)
    raw = read(path)
    rec = 4 + 4K
    iszero(length(raw) % rec) || error("$path holds $(length(raw)) bytes, not records of $rec")
    F = fill(NaN32, K, pos0)
    for r in 0:(length(raw) ÷ rec - 1)
        p = reinterpret(Int32, raw[(r * rec + 1):(r * rec + 4)])[1]
        p < pos0 && (F[:, p + 1] = reinterpret(Float32, raw[(r * rec + 5):((r + 1) * rec)]))
    end
    any(isnan, F) && error("$path lacks a row for some position below $pos0")
    return F
end

function read_lattice(path)
    raw = read(path)
    pos0, anchor, k, n = reinterpret(Int32, raw[1:16])
    lat = reinterpret(Float32, raw[17:end])
    length(lat) == n * (k + k * k) || error("$path: $(length(lat)) values, not $n rows of $(k + k * k)")
    return (; pos0 = Int(pos0), anchor = Int(anchor), k = Int(k), n = Int(n), lat = collect(lat))
end

walk(lat, k, n) = walk_margins(lat, k, n)[1]

leading_count(a, b) = something(findfirst(k -> a[k] != b[k], 1:min(length(a), length(b))), min(length(a), length(b)) + 1) - 1

# Per row: shared candidate ids, and the largest score difference over the (predecessor, successor) pairs both hold.
# Row 1's predecessor is the anchor, whose rows are all equal: its first row stands for it.
function lattice_rows(a, b, k, n)
    row = k + k * k
    out = []
    for i in 0:(n - 1)
        ca, cb = Int.(a[(i * row + 1):(i * row + k)]), Int.(b[(i * row + 1):(i * row + k)])
        pa = iszero(i) ? [-1] : Int.(a[((i - 1) * row + 1):((i - 1) * row + k)])
        pb = iszero(i) ? [-1] : Int.(b[((i - 1) * row + 1):((i - 1) * row + k)])
        d = 0.0
        for (jb, t) in pairs(pb), (sb, c) in pairs(cb)
            ja = findfirst(==(t), pa)
            sa = findfirst(==(c), ca)
            (isnothing(ja) || isnothing(sa)) && continue
            d = max(d, abs(a[i * row + k + (ja - 1) * k + sa] - b[i * row + k + (jb - 1) * k + sb]))
        end
        push!(out, (; shared = length(intersect(ca, cb)), dmax = d))
    end
    return out
end
