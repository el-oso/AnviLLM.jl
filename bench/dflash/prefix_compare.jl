# DFlash cycles of AnviLLM and llama.cpp compared on the common prefix of their texts:
#
#   julia --project=AnviLLMServer bench/dflash/prefix_compare.jl TARGET DRAFTER
#
# Needs no GPU and loads no model. Reads, under OUT/<target>/:
#   plain.csv                           AnviLLM's plain greedy tokens;
#   llamacpp_<drafter>.csv              llama.cpp's first step unlike plain (`vs_anvillm_plain`, 0 when equal) per (d, prompt);
#   llamacpp_<drafter>_d<d>.log         its server log, with a `DRAFT pos0 = P: ids` line per cycle (LLAMA_DRAFT_LOG=1);
#   cycles_<drafter>_d<d>.csv           AnviLLM's cycles (`accept.jl dflash` with CYCLES=1), when present;
#   dflash_<drafter>.csv                AnviLLM's DFlash verdict and first step unlike plain (`div_step`) per (d, prompt).
#
# A cycle at pos0 P holds the last accepted token at position P and drafts the next ones. It belongs to the common
# prefix when the tokens it drafts and the one it adds all come before the first step where llama.cpp's text leaves
# plain's and before the first step where AnviLLM's DFlash text does (a recorded near-tie; any other verdict but
# `equal` is an error). In the prefix both engines see the same context at the same P,
# so equal drafters give equal drafts at every P both visit. Per d and prompt the script prints both engines' accepted
# drafts per cycle over the prefix, and for each P both visit whether the drafts are equal; the first unequal one is
# printed with AnviLLM's selector margins. llama.cpp's accepted count is the step to its next pos0, checked against plain.
using Printf
include(joinpath(@__DIR__, "common.jl"))

# One vector of (pos0, drafts) per request in the log, in order.
function llama_cycles(text)
    parts = split(text, "processing task")[2:end]
    return [[(parse(Int, m[1]), parse_ids(m[2])) for m in eachmatch(r"DRAFT pos0 = (\d+):([\d ]*)", s)] for s in parts]
end

# The cycles of the prefix as (pos0, drafts, accepted), given each cycle's (pos0, drafts) and the next pos0 after it.
# `P` is the prompt length (pos0 of the first cycle), `want` the plain tokens from step 1, `div` the first step not
# shared. Errors when an accepted count disagrees with the plain tokens.
function prefix_cycles(cycles, P, want, div)
    out = Tuple{Int, Vector{Int}, Int}[]
    for j in 1:(length(cycles) - 1)
        p0, drafts = cycles[j]
        a = cycles[j + 1][1] - p0 - 1
        s = p0 - P + 1  # plain step of the token at p0
        s + length(drafts) + 1 < div || continue
        n = 0
        while n < length(drafts) && drafts[n + 1] == want[s + n + 1]
            n += 1
        end
        n == a || error("the cycle at pos0 $p0 accepted $a drafts, but $n of [$(ids_string(drafts))] follow the plain text")
        isempty(drafts) || push!(out, (p0, drafts, a))
    end
    return out
end

function main(target, drafter)
    dir = joinpath(OUT, name_of(target))
    plain = read_csv(joinpath(dir, "plain.csv"))
    theirs = read_csv(joinpath(dir, "llamacpp_$(name_of(drafter)).csv"))
    dflash = read_csv(joinpath(dir, "dflash_$(name_of(drafter)).csv"))
    for d in DRAFT_MAX
        logs = llama_cycles(read(joinpath(dir, "llamacpp_$(name_of(drafter))_d$d.log"), String))
        mine_path = joinpath(dir, "cycles_$(name_of(drafter))_d$d.csv")
        mine = isfile(mine_path) ? read_csv(mine_path) : nothing
        isnothing(mine) && println("PREFIX d=$d: no $mine_path; llama.cpp only")
        tot = zeros(Int, 6)  # llama.cpp cycles, accepted; AnviLLM cycles, accepted; shared pos0, unequal drafts
        for (i, p) in enumerate(ALL_PROMPTS)
            row = only(filter(r -> r["prompt"] == p && parse(Int, r["d"]) == d, theirs))
            P = parse(Int, row["prompt_tokens"])
            want = [parse(Int, r["token"]) for r in plain if r["prompt"] == p]
            # 0 in the CSV means llama.cpp's text equals plain's; the prefix then runs to the end of plain's tokens.
            div = parse(Int, row["vs_anvillm_plain"])
            iszero(div) && (div = length(want) + 1)
            dflash_row = only(filter(r -> r["prompt"] == p && parse(Int, r["d"]) == d, dflash))
            verdict = dflash_row["verdict"]
            verdict in ("equal", "near_tie") || error("d=$d $p: DFlash text is $verdict against plain")
            tie = ""
            if verdict == "near_tie"
                step = parse(Int, dflash_row["div_step"])
                tie = @sprintf("; DFlash near-tie at step %d (reference margin %.3e)", step, parse(Float64, dflash_row["ref_margin"]))
                div = min(div, step)
            end
            first(logs[i])[1] == P || error("d=$d $p: request $i of the log starts at pos0 $(first(logs[i])[1]), not $P")
            ll = prefix_cycles(logs[i], P, want, div)
            tot[1] += length(ll)
            tot[2] += sum(c -> c[3], ll; init = 0)
            line = @sprintf("PREFIX d=%d %s: prefix ends before step %d%s; llama.cpp %d cycles, %.3f per cycle", d, p, div, tie, length(ll), sum(c -> c[3], ll; init = 0) / max(length(ll), 1))
            if !isnothing(mine)
                rs = filter(r -> r["prompt"] == p, mine)
                cyc = [(parse(Int, r["pos0"]), parse_ids(r["drafts"])) for r in rs]
                margins = Dict(parse(Int, r["pos0"]) => r["margins"] for r in rs)
                an = prefix_cycles(cyc, P, want, div)
                tot[3] += length(an)
                tot[4] += sum(c -> c[3], an; init = 0)
                theirs_at = Dict(c[1] => c[2] for c in ll)
                shared = [(c[1], c[2], theirs_at[c[1]]) for c in an if haskey(theirs_at, c[1])]
                unequal = filter(c -> c[2] != c[3], shared)
                tot[5] += length(shared)
                tot[6] += length(unequal)
                line *= @sprintf("; AnviLLM %d cycles, %.3f per cycle; %d pos0 visited by both, drafts unequal at %d", length(an), sum(c -> c[3], an; init = 0) / max(length(an), 1), length(shared), length(unequal))
                if !isempty(unequal)
                    p0, a, b = first(unequal)
                    line *= " (first at pos0 $p0: AnviLLM [$(ids_string(a))] margins [$(margins[p0])], llama.cpp [$(ids_string(b))])"
                end
            end
            println(line)
        end
        @printf("PREFIX d=%d: llama.cpp %.3f accepted drafts per cycle over %d prefix cycles", d, tot[2] / max(tot[1], 1), tot[1])
        isnothing(mine) || @printf("; AnviLLM %.3f over %d (ratio %.3f); drafts unequal at %d of %d shared pos0", tot[4] / max(tot[3], 1), tot[3], (tot[4] / tot[3]) / (tot[2] / tot[1]), tot[6], tot[5])
        println()
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
