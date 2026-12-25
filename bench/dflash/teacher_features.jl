# AnviLLM's DFlash drafter inputs against llama.cpp's at one block: the target's captured layer inputs of every
# context position, and the block drafted from each engine's features.
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/teacher_features.jl TARGET DRAFTER
#
# DUMP names the directory of a llama-server run with the DFlash dump patch (LLAMA_DFLASH_DUMP, host-copy features):
# features.bin holds every injected row as an Int32 position and `head.fc.K` Float32 values (the target layer inputs
# in `head.target_layers` order); the last row of a position is the one its cache holds at the dumped block.
# lattice.bin holds four Int32 (pos0, anchor, top-k k, rows n) and n rows of k + k^2 Float32 (candidate ids, then the
# successor scores, as `ds.blk.lat`). The context is PROMPT's ids from OUT/TARGET-NAME/ids followed by the plain
# reference (OUT/TARGET-NAME/plain.csv); it must be llama.cpp's committed tokens before pos0, which holds when pos0 is
# before llama.cpp's first difference from plain.
#
# Prints, per target layer and position range, the largest |AnviLLM - llama.cpp| over the largest |llama.cpp| of each
# position's row (and their median), then the drafts of `draft_block!` + `select_drafts!` at pos0 from AnviLLM's own
# features and from llama.cpp's (injected with `inject!`), against llama.cpp's walk of its lattice, and per lattice row
# the overlap of the candidate ids and the largest score difference over the (predecessor, successor) pairs both share.
include(joinpath(@__DIR__, "accept.jl"))
using Statistics

const DUMP = ENV["DUMP"]
const PROMPT = get(ENV, "PROMPT", "dispatch_types_03")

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

function main(target, drafter)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    dir = joinpath(OUT, name_of(target))
    ids = Dict(p => read_ids(dir, p) for p in [ALL_PROMPTS; "prefill"])
    L = read_lattice(joinpath(DUMP, "lattice.bin"))
    plain = [parse(Int, r["token"]) for r in read_csv(joinpath(dir, "plain.csv")) if r["prompt"] == PROMPT]
    seq = [ids[PROMPT]; plain]
    pos0 = L.pos0
    seq[pos0 + 1] == L.anchor || error("the context's token at $pos0 is $(seq[pos0 + 1]), llama.cpp's anchor $(L.anchor)")
    nctx = context_length(ids)
    f, m = load_target(target, nctx)
    head = load_dflash(read_gguf(drafter), ROCArray, m)
    st = ModelState(m, ROCArray; nctx, chunk = 512, capture = head.target_layers)
    ds = DFlashState(head, m; ctx = nctx, chunk = 512)
    K, E = head.fc.K, m.nembd
    K == length(head.target_layers) * E || error("fc.K = $K is not $(length(head.target_layers)) layers of $E")
    report("after loading")

    # (a) AnviLLM's features from one prefill of the context, against llama.cpp's.
    Fd = similar(st.x, Float32, K * pos0)
    store(s, c) = copyto!(view(Fd, (K * (first(c) - 1) + 1):(K * last(c))), AnviLLM.captured_columns(s, head, length(c)))
    AnviLLM.reset!(st)
    prefill!(st, m, seq[1:pos0], 0; on_chunk = store)
    A = reshape(Array(Fd), K, pos0)
    B = llama_features(joinpath(DUMP, "features.bin"), K, pos0)
    P = length(ids[PROMPT])
    ranges = [("prompt 0:$(P - 1)", 1:P), ("gen 0-63", (P + 1):min(P + 64, pos0)), ("gen 64-127", (P + 65):min(P + 128, pos0)), ("gen 128+", (P + 129):pos0)]
    println("FEATURES per layer and range: max over positions of max|A-B|/max|B| (median over positions)")
    for (j, layer) in enumerate(head.target_layers)
        rows = ((j - 1) * E + 1):(j * E)
        rel = [maximum(abs.(A[rows, p] .- B[rows, p])) / maximum(abs, B[rows, p]) for p in 1:pos0]
        parts = join(("$name $(round(maximum(rel[r]); sigdigits = 3)) ($(round(median(rel[r]); sigdigits = 3)))" for (name, r) in ranges if !isempty(r)), "; ")
        println("FEATURES layer $layer: $parts")
    end
    flush(stdout)

    # (b) The block at pos0 from each engine's features.
    Fl = similar(st.x, Float32, K * pos0)
    copyto!(Fl, vec(B))
    ref = walk(L.lat, L.k, L.n)
    for (name, F) in (("AnviLLM features", Fd), ("llama.cpp features", Fl))
        AnviLLM.truncate_injected!(ds, 0)
        for c in Iterators.partition(0:(pos0 - 1), ds.chunk)
            AnviLLM.inject!(ds, head, view(F, (K * first(c) + 1):(K * (last(c) + 1))), first(c), length(c))
        end
        AnviLLM.draft_block!(ds, head, L.anchor, pos0, L.n)
        drafts = zeros(Int, L.n)
        AnviLLM.select_drafts!(drafts, ds, L.n)
        lat = Array(view(ds.blk.lat, 1:(L.n * (L.k + L.k^2))))
        rows = lattice_rows(lat, L.lat, L.k, L.n)
        println("DRAFT $name: [$(ids_string(drafts))]; common prefix with llama.cpp's walk $(leading_count(drafts, ref)) of $(L.n)")
        println("  lattice rows, shared candidates of $(L.k): ", join((r.shared for r in rows), ' '))
        println("  lattice rows, max |score difference| over shared pairs: ", join((round(r.dmax; sigdigits = 3) for r in rows), ' '))
    end
    println("DRAFT llama.cpp walk of its lattice: [$(ids_string(ref))]")
    flush(stdout)
    report("after the runs")
    foreach(release!, (ds, st, head, m))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
