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
# With SAVE set, also writes the block from llama.cpp's features as SAVE/anvillm_NAME.bin in compare_dump.jl's format
# (`l_out-` of the last layer, `result_norm` and `result_output` of the masks).
include(joinpath(@__DIR__, "accept.jl"))
using Statistics

const DUMP = ENV["DUMP"]
const PROMPT = get(ENV, "PROMPT", "dispatch_types_03")

# Four Int32 dimensions, then the values as Float32: the format of ref_block.jl and compare_dump.jl.
function save_tensor(path, x, dims)
    open(path, "w") do io
        write(io, Int32[dims...; ones(Int32, 4 - length(dims))])
        write(io, Float32.(x))
    end
    return path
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
        if name == "llama.cpp features" && haskey(ENV, "SAVE")
            E, T, V = head.nembd, L.n + 1, head.output.M
            save_tensor(joinpath(ENV["SAVE"], "anvillm_l_out-$(length(head.layers) - 1).bin"), Array(view(ds.blk.x, 1:(E * T))), (E, T))
            save_tensor(joinpath(ENV["SAVE"], "anvillm_result_norm.bin"), Array(view(ds.blk.res, 1:(E * L.n))), (E, L.n))
            save_tensor(joinpath(ENV["SAVE"], "anvillm_result_output.bin"), Array(view(ds.blk.logits, 1:(V * L.n))), (V, L.n))
        end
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
