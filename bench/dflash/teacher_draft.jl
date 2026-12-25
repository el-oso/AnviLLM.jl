# AnviLLM's DFlash drafter on llama.cpp's contexts: for every draft llama.cpp logged, the block AnviLLM drafts at the
# same position after the same tokens, compared with llama.cpp's.
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/teacher_draft.jl TARGET DRAFTER
#   julia --project=AnviLLMServer bench/dflash/teacher_draft.jl --selfcheck TARGET DRAFTER
#
# Reads, from OUT/TARGET-NAME/ (as bench/dflash/llamacpp.jl wrote them for LLAMA_D, 15 by default): ids/,
# plain.csv, llamacpp_DRAFTER-NAME.csv and llamacpp_DRAFTER-NAME_dLLAMA_D.log, whose "DRAFT pos0 = P: ids" lines give
# each cycle's position (the last committed token's) and drafts. A cycle's accepted count is the next line's pos0 - P -
# 1, so llama.cpp's committed tokens are the logged drafts it accepted, except the target's token after them (the
# token at the next pos0), which the log does not hold. That token is AnviLLM's target's argmax at the same verify row;
# where that argmax is the draft llama.cpp rejected, the row's best other token is taken and the cycle is flagged
# (`bonus_second`). Per prompt (the requests in the log follow ALL_PROMPTS, checked against the CSV's first drafts):
#
#   incremental  `start!` on the prompt, llama.cpp's first token, then per logged cycle: the drafter proposes a full
#                walk of LLAMA_D tokens (p_min 0) as `cycle!` does, the target checks llama.cpp's own drafts in one
#                chunk, and the cycle keeps llama.cpp's accepted count (`rollback!`, `drafter_kept!`), so the drafter's
#                cache holds the kept rows of verify chunks as in `cycle!`.
#   clean        one prefill of the committed tokens before the last cycle's position, its captured layer inputs
#                stored; per cycle, the positions up to its pos0 injected from them, then `draft_block!` and
#                `select_drafts!` with the same anchor.
#
# `target_disagree` counts the accepted drafts at which AnviLLM's target argmax is not llama.cpp's token (the tokens
# are llama.cpp's either way). Writes OUT/TARGET-NAME/teacher_DRAFTER-NAME_dLLAMA_D.csv (one row per cycle) and prints,
# per bin of generated position (pos0 minus the prompt's length) and mode, the fraction of blocks token-identical to
# llama.cpp's (over the logged draft, shorter than LLAMA_D only near the token limit) and the mean common-prefix
# length; "certain" rows leave out every cycle of a prompt from its first flagged cycle (`bonus_second` or
# `target_disagree`) on, whose contexts may hold a token llama.cpp did not commit.
#
# `--selfcheck` loads no model: it parses the log, checks it against the CSV, and prints the cycles per bin.
const SELFCHECK = first(ARGS, 1) == ["--selfcheck"]
SELFCHECK ? include(joinpath(@__DIR__, "common.jl")) : include(joinpath(@__DIR__, "accept.jl"))
using Printf

const LLAMA_D = parse(Int, get(ENV, "LLAMA_D", "15"))
const BINS = [(0, 128), (128, 256), (256, 512), (512, typemax(Int))]
bin_label(b) = b[2] == typemax(Int) ? "$(b[1])+" : "$(b[1])-$(b[2])"

leading(a, b) = something(findfirst(k -> a[k] != b[k], 1:min(length(a), length(b))), min(length(a), length(b)) + 1) - 1

# The DRAFT lines of each request in a llama-server log, in request order: vectors of (pos0, drafts).
function llama_requests(log)
    reqs = Vector{Vector{Tuple{Int, Vector{Int}}}}()
    for l in eachline(log)
        occursin("launch_slot_", l) && push!(reqs, Tuple{Int, Vector{Int}}[])
        m = match(r"DRAFT pos0 = (\d+):([\d ]*)", l)
        isnothing(m) || push!(last(reqs), (parse(Int, m[1]), parse_ids(m[2])))
    end
    return reqs
end

# Per prompt of ALL_PROMPTS: its CSV row and its logged cycles, checked to belong together.
function llama_blocks(dir, drafter)
    rows = filter(r -> parse(Int, r["d"]) == LLAMA_D, read_csv(joinpath(dir, "llamacpp_$(name_of(drafter)).csv")))
    reqs = llama_requests(joinpath(dir, "llamacpp_$(name_of(drafter))_d$(LLAMA_D).log"))
    [r["prompt"] for r in rows] == ALL_PROMPTS || error("the CSV's d = $LLAMA_D rows are $([r["prompt"] for r in rows]), not ALL_PROMPTS")
    length(reqs) == length(rows) || error("the log has $(length(reqs)) requests, the CSV $(length(rows)) rows")
    out = Dict{String, Any}()
    for (r, blocks) in zip(rows, reqs)
        p = r["prompt"]
        first(blocks)[1] == parse(Int, r["prompt_tokens"]) || error("$p: first pos0 $(first(blocks)[1]), prompt $(r["prompt_tokens"]) tokens")
        first(blocks)[2][1:3] == parse_ids(r["first_draft"])[1:3] || error("$p: the log's first draft is not the CSV's")
        all(b -> 1 <= length(b[2]) <= LLAMA_D, blocks) || error("$p: a logged draft is not 1 to $LLAMA_D tokens")
        steps = diff([b[1] for b in blocks])
        all(k -> 1 <= steps[k] <= length(blocks[k][2]) + 1, eachindex(steps)) || error("$p: a pos0 step is more than its draft + 1")
        sum(steps .- 1) <= parse(Int, r["draft_n_accepted"]) || error("$p: more accepted drafts in the log than in the CSV")
        out[p] = (; row = r, blocks)
    end
    return out
end

bin_of(g) = findfirst(b -> b[1] <= g < b[2], BINS)

function summarize(recs)
    @printf("%-8s %-8s %-11s %7s %10s %12s\n", "subset", "bin", "mode", "blocks", "identical", "mean prefix")
    for subset in ("all", "certain"), b in BINS, mode in ("incremental", "clean")
        rs = filter(r -> b[1] <= r.gen_pos < b[2] && (subset == "all" || r.certain), recs)
        isempty(rs) && continue
        common = mode == "clean" ? [r.clean_common for r in rs] : [r.incr_common for r in rs]
        @printf("%-8s %-8s %-11s %7d %10.3f %12.2f\n", subset, bin_label(b), mode, length(rs), count(r -> (mode == "clean" ? r.clean_common : r.incr_common) == length(r.llama), rs) / length(rs), sum(common) / length(rs))
    end
    return flush(stdout)
end

if SELFCHECK
    @assert leading([1, 2, 3], [1, 2, 4]) == 2 && leading([1, 2], [1, 2]) == 2 && iszero(leading([5], [4]))
    dir = joinpath(OUT, name_of(ARGS[2]))
    lb = llama_blocks(dir, ARGS[3])
    for p in ALL_PROMPTS
        P = parse(Int, lb[p].row["prompt_tokens"])
        counts = [count(b -> bin_of(b[1] - P) == i, lb[p].blocks) for i in eachindex(BINS)]
        println("SELFCHECK $p: $(length(lb[p].blocks)) cycles, per bin $counts")
    end
    exit(0)
end

# The incremental mode for one prompt: the committed tokens through the last cycle's pos0 and one record per cycle.
function incremental(sp, prompt, first_tok, blocks)
    (; m, head, st) = sp
    V = m.output.w.M
    own_first = AnviLLM.start!(sp, prompt)
    sp.rows = [first_tok]
    sp.history[end] = first_tok
    seq = [prompt; first_tok]
    recs = []
    for (k, (pos0, ref)) in enumerate(blocks)
        sp.n == pos0 == length(seq) - 1 || error("cycle $k: the speculator is at $(sp.n), the log at $pos0")
        AnviLLM.drafter_catch_up!(sp, head)
        mine = AnviLLM.drafter_propose!(sp, head, length(ref))
        length(mine) == length(ref) || error("cycle $k: a walk of $(length(mine)) tokens")
        if k == length(blocks)
            push!(recs, (; pos0, mine, a = -1, disagree = 0, second = false))
            break
        end
        a = blocks[k + 1][1] - pos0 - 1
        chunk = [sp.rows[end]; ref]
        prefill!(st, m, chunk, sp.n; logits = sp.logits)
        AnviLLM.drafter_checked!(sp, head, length(chunk))
        for j in eachindex(chunk)
            row = view(sp.logits, ((j - 1) * V + 1):(j * V))
            AnviLLM.add_bias!(sp, row)
            AnviLLM.greedy!(view(sp.next, j:j), row, st.bestv, st.besti)
        end
        chosen = Int.(Array(sp.next))
        disagree = count(j -> chosen[j] != ref[j], 1:a)
        bonus = chosen[a + 1]
        second = a < length(ref) && bonus == ref[a + 1]
        if second
            row = Array(view(sp.logits, (a * V + 1):((a + 1) * V)))
            row[ref[a + 1] + 1] = -Inf32
            bonus = argmax(row) - 1
        end
        a < length(ref) && AnviLLM.rollback!(st, a + 1)
        AnviLLM.drafter_kept!(sp, head, a)
        append!(sp.history, [ref[1:a]; bonus])
        sp.rows = [chunk[1:(a + 1)]; bonus]
        sp.n += a + 1
        append!(seq, [ref[1:a]; bonus])
        push!(recs, (; pos0, mine, a, disagree, second))
    end
    return seq, recs, own_first
end

# The clean mode for one prompt: per cycle, the drafts from features of one prefill of `seq` (stored in `F`).
function clean(sp, seq, blocks, F)
    (; m, head, st, ds) = sp
    K = head.fc.K
    N = last(blocks)[1]
    AnviLLM.reset!(st)
    store(s, c) = copyto!(view(F, (K * (first(c) - 1) + 1):(K * last(c))), AnviLLM.captured_columns(s, head, length(c)))
    prefill!(st, m, seq[1:N], 0; on_chunk = store)
    AnviLLM.truncate_injected!(ds, 0)
    v = 0
    out = Vector{Int}[]
    for (pos0, ref) in blocks
        for c in Iterators.partition(v:(pos0 - 1), ds.chunk)
            AnviLLM.inject!(ds, head, view(F, (K * first(c) + 1):(K * (last(c) + 1))), first(c), length(c))
        end
        v = pos0
        AnviLLM.draft_block!(ds, head, seq[pos0 + 1], pos0, LLAMA_D)
        mine = zeros(Int, LLAMA_D)
        AnviLLM.select_drafts!(mine, ds, LLAMA_D) == LLAMA_D || error("a clean walk shorter than $LLAMA_D")
        push!(out, mine[1:length(ref)])
    end
    return out
end

function main(target, drafter)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    dir = joinpath(OUT, name_of(target))
    lb = llama_blocks(dir, drafter)
    ids = Dict(p => read_ids(dir, p) for p in [ALL_PROMPTS; "prefill"])
    ref = read_csv(joinpath(dir, "plain.csv"))
    nctx = context_length(ids)
    f, m = load_target(target, nctx)
    t0 = time()
    head = load_dflash(read_gguf(drafter), ROCArray, m)
    AMDGPU.synchronize()
    @printf("LOAD %s: %.1f s\n", basename(drafter), time() - t0)
    st = ModelState(m, ROCArray; nctx, chunk = 512, capture = head.target_layers)
    ds = DFlashState(head, m; ctx = nctx, chunk = 512)
    sp = Speculator(m, head, st, ds; nmax = LLAMA_D, p_min = 0)
    F = similar(st.x, Float32, head.fc.K * maximum(last(lb[p].blocks)[1] for p in ALL_PROMPTS))
    report("after loading the drafter and the states")
    recs = []
    for p in ALL_PROMPTS
        (; row, blocks) = lb[p]
        P = length(ids[p])
        t1 = time()
        seq, inc, own_first = incremental(sp, ids[p], parse(Int, row["first_token"]), blocks)
        AMDGPU.synchronize()
        t2 = time()
        cl = clean(sp, seq, blocks, F)
        AMDGPU.synchronize()
        t3 = time()
        # llama.cpp's tokens equal AnviLLM's plain ones before step vs_anvillm_plain (0: none differ).
        plain = [parse(Int, r["token"]) for r in ref if r["prompt"] == p]
        dv_llama = parse(Int, row["vs_anvillm_plain"])
        dv_seq = something(first_difference(seq[(P + 1):end], plain[1:min(end, length(seq) - P)]), 0)
        certain = true
        for (k, (r, mine_clean)) in enumerate(zip(inc, cl))
            pos0, lref = blocks[k]
            rec = (;
                prompt = p, cycle = k, pos0, gen_pos = pos0 - P, a = r.a, target_disagree = r.disagree, bonus_second = r.second, certain,
                incr_common = leading(r.mine, lref), clean_common = leading(mine_clean, lref), llama = lref, incr = r.mine, clean = mine_clean,
            )
            push!(recs, rec)
            (r.second || r.disagree > 0) && (certain = false)
        end
        rs = filter(r -> r.prompt == p, recs)
        @printf(
            "TEACHER %s: %d cycles; incremental %.1f s, clean %.1f s; AnviLLM's first token %d, llama.cpp's %s; first difference from plain: llama.cpp step %d, derived tokens step %d; %d cycles with target disagreements, %d with bonus_second; identical incremental %.3f, clean %.3f\n",
            p, length(blocks), t2 - t1, t3 - t2, own_first, row["first_token"], dv_llama, dv_seq, count(r -> r.target_disagree > 0, rs), count(r -> r.bonus_second, rs),
            count(r -> r.incr_common == length(r.llama), rs) / length(rs), count(r -> r.clean_common == length(r.llama), rs) / length(rs)
        )
        flush(stdout)
        write_csv(
            joinpath(dir, "teacher_$(name_of(drafter))_d$(LLAMA_D).csv"),
            "prompt,cycle,pos0,gen_pos,a_llama,target_disagree,bonus_second,certain,incr_common,clean_common,llama,incremental,clean",
            [(r.prompt, r.cycle, r.pos0, r.gen_pos, r.a, r.target_disagree, r.bonus_second, r.certain, r.incr_common, r.clean_common, ids_string(r.llama), ids_string(r.incr), ids_string(r.clean)) for r in recs],
        )
    end
    summarize(recs)
    report("after the runs")
    foreach(release!, (sp, ds, st, head, m))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
