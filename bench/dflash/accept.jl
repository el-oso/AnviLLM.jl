# Greedy decoding of Muse Glimmer 1.5 with a DFlash drafter, against the target alone and against llama.cpp.
# One mode per process:
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/accept.jl ids     TARGET
#   julia -t 4 --project=AnviLLMServer bench/dflash/accept.jl plain   TARGET
#   julia -t 4 --project=AnviLLMServer bench/dflash/accept.jl dflash  TARGET DRAFTER
#   julia -t 4 --project=AnviLLMServer bench/dflash/accept.jl compare TARGET DRAFTER
#
#   ids      the prompts' ids (no model loaded): the six prompts rendered through the chat template with BOS, and the
#            first PREFILL_TOKENS (7800) tokens of src/model.jl. Every other mode writes them too.
#   plain    the target alone: NTOKENS (1024) greedy tokens of each prompt with `forward!` steps, stopping after an
#            end-of-generation token; each step's token and top-2 logit gap. The reference of `dflash`. Its tok/s
#            includes copying each step's logits to the host. With PREFILL=1, the long prompt's prefill as well.
#   dflash   the target with DRAFTER, one Speculator per entry of DRAFT_MAX (3,7,15): per prompt the first cycle's
#            draft with the selector's margin at each of its tokens, the tokens against the reference, prefill and
#            decode times, and the drafting cycles and accepted drafts. With PREFILL=1, the prefill of the long
#            prompt with injection into the drafter, twice (the second is reported). With START = s, each prompt is
#            followed by the reference's first s tokens and the reference's next NTOKENS are compared; P_MIN sets
#            the speculators' `p_min` (0).
#   compare  (no model) the first drafts and the accepted drafts per cycle against those bench/dflash/llamacpp.jl
#            recorded for the same files.
#
# Files go to OUT (bench/results/dflash)/TARGET-NAME/: ids/, plain.csv, plain_summary.csv, dflash_DRAFTER-NAME.csv (a
# run replaces the rows of its own draft_max and prompt pairs and keeps the others), dflash_DRAFTER-NAME_prefill.csv. Settings
# come from the environment (common.jl). Prompts are read from PROMPT_DIR. A cycle drafts at most
# min(draft_max, tokens left - 1), as llama-server does, so both engines stop at the same token count.
#
# Token agreement follows the test suite's `tokens_agree`: each path's logits are taken to be within TOL (relative to
# the largest logit) of exact ones, so the tokens may differ only where the reference's top-2 gap over its largest
# logit is at most 2 TOL. The first token must agree, the first difference is reported with its gap, and nothing
# after it is compared. A first draft token that differs from llama.cpp's is a near-tie by the same rule applied
# to the selector's scores in the row walked.
using AnviLLM, AnviLLMServer, GGUFForge, AMDGPU, Printf
include(joinpath(@__DIR__, "common.jl"))

# The rendered prompt without the template's leading BOS text.
function rendered_prompt(f, text)
    md = f.metadata
    tokens = md["tokenizer.ggml.tokens"]
    bos = String(tokens[Int(md["tokenizer.ggml.bos_token_id"]) + 1])
    eos = String(tokens[Int(md["tokenizer.ggml.eos_token_id"]) + 1])
    template = AnviLLMServer.ChatTemplate(String(md["tokenizer.chat_template"]))
    request = Dict{String, Any}("messages" => Any[Dict{String, Any}("role" => "user", "content" => text)])
    ctx = AnviLLMServer.template_context(request; bos_token = bos, eos_token = eos, content_format = AnviLLMServer.content_format(template))
    r = AnviLLMServer.render(template, ctx)
    return startswith(r, bos) ? chop(r; head = ncodeunits(bos), tail = 0) : r
end

# The prompts' ids (0-based, BOS first) and the long prompt's, written to DIR/ids/NAME.txt (one id per line).
function prompt_ids(f, tok, dir)
    idir = mkpath(joinpath(dir, "ids"))
    ids = Dict{String, Vector{Int}}()
    for p in ALL_PROMPTS
        ids[p] = tokenize(tok, rendered_prompt(f, read(joinpath(PROMPT_DIR, p * ".txt"), String)); parse_special = true, add_special = true)
    end
    corpus = tokenize(tok, read(joinpath(@__DIR__, "..", "..", "src", "model.jl"), String); add_special = false)
    length(corpus) >= PREFILL_TOKENS || error("src/model.jl has $(length(corpus)) tokens, PREFILL_TOKENS is $PREFILL_TOKENS")
    ids["prefill"] = corpus[1:PREFILL_TOKENS]
    for (k, v) in ids
        write(joinpath(idir, k * ".txt"), join(v, '\n'), '\n')
    end
    println("IDS ", join(("$p $(length(ids[p]))" for p in [ALL_PROMPTS; "prefill"]), ", "), " tokens; context ", context_length(ids), "; written to ", idir)
    flush(stdout)
    return ids
end

cgroup_dir() = joinpath("/sys/fs/cgroup", strip(split(readline("/proc/self/cgroup"), "::")[2], '/'))
function report(tag)
    d = cgroup_dir()
    stat = Dict(split(l)[1] => parse(Int, split(l)[2]) for l in eachline(joinpath(d, "memory.stat")))
    gib(x) = round(x / 2^30; digits = 2)
    peak = isfile(joinpath(d, "memory.peak")) ? gib(parse(Int, readline(joinpath(d, "memory.peak")))) : NaN
    println("MEM $tag: host peak $peak GiB, anon $(gib(stat["anon"])) GiB, file $(gib(stat["file"])) GiB; VRAM used $(vram_used_mb()) MB (amd-smi)")
    return flush(stdout)
end

function load_target(target, nctx)
    f = read_gguf(target)
    t0 = time()
    m = load_model(f, ROCArray; nctx)
    AMDGPU.synchronize()
    @printf("LOAD %s: %.1f s\n", basename(target), time() - t0)
    report("after loading the target")
    return f, m
end

function mode_ids(target)
    f = read_gguf(target)
    return prompt_ids(f, GGUFTokenizer(f), target_dir(target))
end

function mode_plain(target)
    PROMPTS == ALL_PROMPTS || throw(ArgumentError("plain writes the reference of every prompt; PROMPTS is set to $PROMPTS"))
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    dir = target_dir(target)
    f0 = read_gguf(target)
    tok = GGUFTokenizer(f0)
    ids = prompt_ids(f0, tok, dir)
    nctx = context_length(ids)
    f, m = load_target(target, nctx)
    st = ModelState(m, ROCArray; nctx, chunk = 512)
    rows, summary = [], []
    for p in PROMPTS
        prompt = Int32.(ids[p])
        AnviLLM.reset!(st)
        t0 = time()
        logits = Array(prefill!(st, m, prompt, 0))
        tp = time() - t0
        gen = Int[]
        t1 = time()
        for g in 0:(NTOKENS - 1)
            b = argmax(logits)
            gap, margin = top2(logits)
            push!(gen, b - 1)
            push!(rows, (p, g + 1, b - 1, gap, margin))
            (g == NTOKENS - 1 || AnviLLM.is_eog(tok, Int32(b - 1))) && break
            forward!(st, m, Int32(b - 1), length(prompt) + g)
            logits = Array(st.logits)
        end
        td = time() - t1
        push!(summary, (p, length(prompt), length(gen), round(tp; digits = 4), round(td; digits = 4), round((length(gen) - 1) / td; digits = 3)))
        @printf("PLAIN %s: prompt %d tokens in %.2f s; %d tokens; decode %.2f tok/s (logits copied to the host every step); smallest top-2 margin %.2e\n", p, length(prompt), tp, length(gen), (length(gen) - 1) / td, minimum(r[5] for r in rows if r[1] == p))
        flush(stdout)
        write_csv(joinpath(dir, "plain.csv"), "prompt,step,token,gap,margin", rows)
        write_csv(joinpath(dir, "plain_summary.csv"), "prompt,prompt_tokens,ntokens,prefill_s,decode_s,decode_tps", summary)
    end
    if get(ENV, "PREFILL", "0") == "1"
        long = Int32.(ids["prefill"])
        for rep in 1:2
            AnviLLM.reset!(st)
            t0 = time()
            prefill!(st, m, long, 0)
            AMDGPU.synchronize()
            dt = time() - t0
            rep == 2 && @printf("PLAIN PREFILL %d tokens without a drafter: %.2f s = %.1f tok/s (second of two)\n", length(long), dt, length(long) / dt)
        end
    end
    report("after the plain runs")
    release!(st)
    return release!(m)
end

# The first cycle's draft after `start!`, and the selector's margins along its walk; `cycle!` then drafts it again.
function peek_draft(sp, d)
    drafts = AnviLLM.drafter_propose!(sp, sp.head, d)
    ds = sp.ds
    k = ds.topk
    lat = Array(ds.blk.lat)[1:(ds.last_n[] * (k + k * k))]
    tokens, gaps, margins = walk_margins(lat, k, length(drafts))
    tokens == drafts || error("the walk of the lattice gives $tokens, the drafter $drafts")
    return drafts, gaps, margins
end

# With CYCLES=1, `dflash` writes every cycle to OUT/<target>/cycles_<drafter>_d<d>.csv: the position of the cycle's
# last accepted token (pos0, as llama.cpp's LLAMA_DRAFT_LOG lines), its drafts and their selector margins and
# probabilities (`walk_margins`), read back from the lattice of the block the cycle drafted. The read is a
# device-to-host copy per cycle.
const CYCLES = get(ENV, "CYCLES", "0") == "1"
# The speculators' `p_min`.
const P_MIN = parse(Float64, get(ENV, "P_MIN", "0"))

function cycle_record(sp, prompt, pos0, k, a, new)
    ds = sp.ds
    t = ds.topk
    lat = Array(ds.blk.lat)[1:(ds.last_n[] * (t + t * t))]
    drafts, _, margins, probs = iszero(k) ? (Int[], Float64[], Float64[], Float64[]) : walk_margins(lat, t, k)
    new[1:a] == drafts[1:a] || error("the lattice walk [$(ids_string(drafts))] does not give the cycle's accepted tokens [$(ids_string(new[1:a]))]")
    return (prompt, pos0, ids_string(drafts), ids_string(round.(margins; sigdigits = 4)), ids_string(round.(probs; sigdigits = 4)))
end

function mode_dflash(target, drafter)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    dir = target_dir(target)
    ref = read_csv(joinpath(dir, "plain.csv"))
    f0 = read_gguf(target)
    tok = GGUFTokenizer(f0)
    ids = prompt_ids(f0, tok, dir)
    nctx = context_length(ids)
    f, m = load_target(target, nctx)
    t0 = time()
    head = load_dflash(read_gguf(drafter), ROCArray, m)
    AMDGPU.synchronize()
    @printf("LOAD %s: %.1f s\n", basename(drafter), time() - t0)
    st = ModelState(m, ROCArray; nctx, chunk = 512, capture = head.target_layers)
    ds = DFlashState(head, m; ctx = nctx, chunk = 512)
    report("after loading the drafter and the states")
    out_csv = joinpath(dir, "dflash_$(name_of(drafter)).csv")
    header = "d,prompt,prompt_tokens,ntokens,prefill_s,decode_s,decode_tps,cycles,draft_cycles,drafted,accepted,acc_per_cycle,first_draft,first_draft_margins,verdict,div_step,ref_gap,ref_margin,chunk_gap,ref_deficit"
    rows = []
    V = m.output.w.M
    nbad = 0
    sp = nothing
    for d in DRAFT_MAX
        sp = Speculator(m, head, st, ds; nmax = d, p_min = P_MIN)
        cycles = []
        for p in PROMPTS
            # The decode follows the prompt and the reference's first START tokens; the reference may run longer
            # than START + NTOKENS, and its steps START + 1 to START + NTOKENS are compared.
            rs = [r for r in ref if r["prompt"] == p]
            length(rs) > START || error("the reference of $p has $(length(rs)) tokens, START is $START")
            window = [r for r in rs if START < parse(Int, r["step"]) <= START + NTOKENS]
            want = [parse(Int, r["token"]) for r in window]
            gaps = [parse(Float64, r["gap"]) for r in window]
            margins = [parse(Float64, r["margin"]) for r in window]
            prompt = [ids[p]; [parse(Int, r["token"]) for r in rs if parse(Int, r["step"]) <= START]]
            t0 = time()
            out = [AnviLLM.start!(sp, prompt)]
            AMDGPU.synchronize()
            tp = time() - t0
            draft, _, dmargins = peek_draft(sp, d)
            # At the first token unlike the reference's: the verify chunk's own top-2 gap, and how far the
            # reference token's logit lies below the chunk's largest.
            div = nothing
            ncycles = 0
            t1 = time()
            while length(out) < NTOKENS && !AnviLLM.is_eog(tok, Int32(out[end]))
                d0, a0, pos0 = sp.drafted, sp.accepted, sp.n
                new = AnviLLM.cycle!(sp; nmax = min(d, NTOKENS - length(out) - 1))
                sp.drafted > d0 && (ncycles += 1)
                CYCLES && push!(cycles, cycle_record(sp, p, pos0, sp.drafted - d0, sp.accepted - a0, new))
                for (j, t) in pairs(new)
                    push!(out, t)
                    k = length(out)
                    if isnothing(div) && (k > length(want) || t != want[k])
                        l = Array(view(sp.logits, ((j - 1) * V + 1):(j * V)))
                        div = (; chunk_gap = top2(l)[1], deficit = k > length(want) ? NaN : maximum(l) - l[want[k] + 1])
                    end
                    (k == NTOKENS || AnviLLM.is_eog(tok, Int32(t))) && break
                end
            end
            AMDGPU.synchronize()
            td = time() - t1
            verdict, i = agreement(out, want, margins, TOL)
            verdict === :mismatch && (nbad += 1)
            gi, mi = 0 < i <= length(want) ? (gaps[i], margins[i]) : (NaN, NaN)
            cg, rd = isnothing(div) ? (NaN, NaN) : (div.chunk_gap, div.deficit)
            acc = sp.accepted / max(ncycles, 1)
            push!(
                rows, (
                    d, p, length(prompt), length(out), round(tp; digits = 4), round(td; digits = 4), round((length(out) - 1) / td; digits = 3), sp.cycles, ncycles,
                    sp.drafted, sp.accepted, round(acc; digits = 4), ids_string(draft), ids_string(round.(dmargins; sigdigits = 4)), verdict, i, gi, mi, cg, rd,
                )
            )
            update_csv(out_csv, header, rows)
            CYCLES && write_csv(joinpath(dir, "cycles_$(name_of(drafter))_d$d.csv"), "prompt,pos0,drafts,margins,probs", cycles)
            @printf(
                "DFLASH d=%d %s: %d tokens; prefill %.2f s; decode %.2f tok/s; %d drafting cycles, %d of %d drafts accepted, %.3f per cycle; first draft [%s]; tokens %s",
                d, p, length(out), tp, (length(out) - 1) / td, ncycles, sp.accepted, sp.drafted, acc, ids_string(draft), verdict
            )
            verdict === :equal || @printf(" at step %d: reference gap %.4g (margin %.3e, near-tie limit %.1e); verify chunk gap %.4g, reference token %.4g below its best", i, gi, mi, 2TOL, cg, rd)
            println()
            flush(stdout)
        end
        d == last(DRAFT_MAX) || release!(sp)
    end
    if get(ENV, "PREFILL", "0") == "1"
        long = ids["prefill"]
        for rep in 1:2
            t0 = time()
            AnviLLM.start!(sp, long)
            AMDGPU.synchronize()
            dt = time() - t0
            if rep == 2
                @printf("DFLASH PREFILL %d tokens with injection: %.2f s = %.1f tok/s (second of two)\n", length(long), dt, length(long) / dt)
                write_csv(joinpath(dir, "dflash_$(name_of(drafter))_prefill.csv"), "prompt_tokens,prefill_s,prefill_tps", [(length(long), round(dt; digits = 4), round(length(long) / dt; digits = 1))])
            end
        end
    end
    report("after the DFlash runs")
    foreach(release!, (sp, ds, st, head, m))
    iszero(nbad) || error("$nbad runs differ from the target alone where the reference is not a near-tie (2 TOL = $(2TOL))")
    return nothing
end

function mode_compare(target, drafter)
    dir = joinpath(OUT, name_of(target))
    mine = read_csv(joinpath(dir, "dflash_$(name_of(drafter)).csv"))
    theirs = read_csv(joinpath(dir, "llamacpp_$(name_of(drafter)).csv"))
    nbad = 0
    for d in DRAFT_MAX
        for p in ALL_PROMPTS
            a = only(filter(r -> r["prompt"] == p && parse(Int, r["d"]) == d, mine))
            b = only(filter(r -> r["prompt"] == p && parse(Int, r["d"]) == d, theirs))
            b["vs_anvillm_plain"] == "1" && println("COMPARE d=$d $p: llama.cpp's first token is not AnviLLM's, so the first drafts follow different contexts")
            da, db = parse_ids(a["first_draft"]), parse_ids(b["first_draft"])
            i = first_difference(da, db)
            if isnothing(i)
                println("COMPARE d=$d $p: first draft equal ($(length(da)) tokens)")
            else
                ms = parse.(Float64, split(a["first_draft_margins"]))
                near = i <= length(ms) && ms[i] <= 2TOL
                near || (nbad += 1)
                println("COMPARE d=$d $p: first draft differs at token $i: AnviLLM [$(a["first_draft"])], llama.cpp [$(b["first_draft"])]; selector margin there $(i <= length(ms) ? ms[i] : NaN) (near-tie limit $(2TOL)): ", near ? "near-tie" : "MISMATCH")
            end
        end
        x, y = acceptance(mine, d, "accepted", "draft_cycles"), acceptance(theirs, d, "draft_n_accepted", "draft_cycles")
        ok = abs(x - y) <= ACC_TOL * y
        ok || (nbad += 1)
        @printf("COMPARE d=%d: accepted drafts per cycle AnviLLM %.3f, llama.cpp %.3f (ratio %.3f; mean length %.3f vs %.3f): %s\n", d, x, y, x / y, 1 + x, 1 + y, ok ? "within 5%" : "MISS")
        tps(rows, key) = sum(r -> parse(Float64, r[key]), filter(r -> parse(Int, r["d"]) == d, rows)) / length(ALL_PROMPTS)
        @printf("COMPARE d=%d: decode tok/s, mean over the prompts: AnviLLM %.2f, llama.cpp %.2f\n", d, tps(mine, "decode_tps"), tps(theirs, "decode_tps"))
    end
    for (label, file, key) in (("AnviLLM", "dflash_$(name_of(drafter))_prefill.csv", "prefill_tps"), ("llama.cpp", "llamacpp_$(name_of(drafter))_prefill.csv", "prompt_tps"))
        path = joinpath(dir, file)
        isfile(path) && println("COMPARE prefill with injection, $label: ", only(read_csv(path))[key], " tok/s")
    end
    iszero(nbad) || error("$nbad comparisons failed")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode, target = ARGS[1], ARGS[2]
    mode == "ids" ? mode_ids(target) : mode == "plain" ? mode_plain(target) :
        mode == "dflash" ? mode_dflash(target, ARGS[3]) : mode == "compare" ? mode_compare(target, ARGS[3]) : error("unknown mode $mode")
end
