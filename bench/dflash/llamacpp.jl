# llama-server with a DFlash drafter on the prompt ids accept.jl wrote, for accept.jl's `compare`:
#
#   julia --project=AnviLLMServer bench/dflash/llamacpp.jl TARGET DRAFTER
#
# Per entry of DRAFT_MAX one server (`--spec-type draft-dflash --spec-draft-n-max d`, one slot, every layer of both
# models on the GPU) and per prompt one greedy /completion of NTOKENS tokens, which stops after an end-of-generation
# token as accept.jl does. The server must log every draft: run with LLAMA_DRAFT_LOG set, a llama-server built with
# a local line after `slot.stats.n_draft_tokens += draft.size();` in tools/server/server-context.cpp that prints
# "DRAFT pos0 = P: ids" for a non-empty draft. The first such line of a request is its first cycle's draft; their
# count is the drafting cycles, as the server's "draft acceptance" line counts them. With PREFILL=1, the long
# prompt's prefill at the first draft_max, twice (the second is reported).
#
# Writes OUT/TARGET-NAME/llamacpp_DRAFTER-NAME.csv (a run replaces the rows of its own draft_max and prompt pairs) and
# llamacpp_DRAFTER-NAME_prefill.csv, and each server's log beside them. LLAMA_BIN is the build's bin directory.
using HTTP, JSON, Printf
include(joinpath(@__DIR__, "common.jl"))

const LLAMA_BIN = get(ENV, "LLAMA_BIN", "/home/el_oso/Documents/claude/llama.cpp-nano/build/bin")
const PORT = parse(Int, get(ENV, "PORT", "18432"))

# The first draft, the number of drafts and the last acceptance line in a stretch of the server's log.
function parse_server_log(text)
    drafts = collect(eachmatch(r"DRAFT pos0 = \d+:([\d ]*)", text))
    m = match(r"draft acceptance = [\d.]+ \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)", text)
    acc, gen, ml = isnothing(m) ? (0, 0, NaN) : (parse(Int, m[1]), parse(Int, m[2]), parse(Float64, m[3]))
    return (; first_draft = isempty(drafts) ? Int[] : parse_ids(drafts[1][1]), cycles = length(drafts), accepted = acc, generated = gen, mean_len = ml)
end

function start_server(target, drafter, d, ctx, io)
    cmd = `$(LLAMA_BIN)/llama-server -m $target -md $drafter --spec-type draft-dflash --spec-draft-n-max $d -ngl 99 -ngld 99 -c $ctx -np 1 --host 127.0.0.1 --port $PORT`
    proc = run(pipeline(addenv(cmd, "LD_LIBRARY_PATH" => LLAMA_BIN, "LLAMA_DRAFT_LOG" => "1"); stdout = io, stderr = io); wait = false)
    t0 = time()
    while true
        process_running(proc) || error("llama-server exited with $(proc.exitcode) before it was ready")
        if time() - t0 > 300
            kill(proc)
            error("llama-server was not ready after 300 s")
        end
        ok = try
            HTTP.get("http://127.0.0.1:$PORT/health"; readtimeout = 2, retry = false, status_exception = false).status == 200
        catch
            false
        end
        ok && break
        sleep(1)
    end
    @printf("LLAMA server d=%d ready after %.1f s\n", d, time() - t0)
    return proc
end

function complete(ids, n)
    body = JSON.json(Dict("prompt" => ids, "n_predict" => n, "temperature" => 0, "top_k" => 1, "cache_prompt" => false, "return_tokens" => true))
    r = HTTP.post("http://127.0.0.1:$PORT/completion", ["Content-Type" => "application/json"], body; readtimeout = 3600, retry = false)
    return JSON.parse(String(r.body))
end

# The log written since byte `from`, after giving the server's log thread a moment to write it.
function log_since(path, from)
    sleep(1)
    return open(io -> (seek(io, from); read(io, String)), path)
end

function main(target, drafter)
    dir = joinpath(OUT, name_of(target))
    ids = Dict(p => read_ids(dir, p) for p in [ALL_PROMPTS; "prefill"])
    ref = read_csv(joinpath(dir, "plain.csv"))
    ctx = context_length(ids)
    header = "d,prompt,prompt_tokens,ntokens,prompt_tps,decode_tps,draft_n,draft_n_accepted,draft_cycles,acc_per_cycle,mean_len_log,first_draft,first_token,vs_anvillm_plain,vram_mb"
    out_csv = joinpath(dir, "llamacpp_$(name_of(drafter)).csv")
    rows = []
    for d in DRAFT_MAX
        log = joinpath(dir, "llamacpp_$(name_of(drafter))_d$(d).log")
        io = open(log, "w")
        proc = start_server(target, drafter, d, ctx, io)
        try
            vram = vram_used_mb()
            println("LLAMA d=$d VRAM used $vram MB (amd-smi)")
            flush(stdout)
            for p in PROMPTS
                from = filesize(log)
                r = complete(ids[p], NTOKENS)
                s = parse_server_log(log_since(log, from))
                t = r["timings"]
                tokens = Int.(r["tokens"])
                drafted, accepted = Int(get(t, "draft_n", 0)), Int(get(t, "draft_n_accepted", 0))
                s.cycles > 0 || error("no DRAFT lines in $log: the server was not built with the draft log line, or LLAMA_DRAFT_LOG was not passed")
                (s.generated, s.accepted) == (drafted, accepted) ||
                    error("the log counts $(s.accepted) of $(s.generated) drafts accepted, the timings $accepted of $drafted")
                acc = accepted / s.cycles
                abs(1 + acc - s.mean_len) < 0.01 || println("LLAMA note: 1 + accepted per cycle = $(1 + acc), the log's mean len $(s.mean_len)")
                want = [parse(Int, x["token"]) for x in ref if x["prompt"] == p]
                dv = first_difference(tokens, want)
                push!(
                    rows, (
                        d, p, length(ids[p]), Int(t["predicted_n"]), round(t["prompt_per_second"]; digits = 2), round(t["predicted_per_second"]; digits = 3),
                        drafted, accepted, s.cycles, round(acc; digits = 4), s.mean_len, ids_string(s.first_draft), first(tokens), something(dv, 0), vram,
                    )
                )
                update_csv(out_csv, header, rows)
                @printf(
                    "LLAMA d=%d %s: %d tokens; prompt %.1f tok/s; decode %.2f tok/s; %d drafting cycles, %d of %d drafts accepted, %.3f per cycle; first draft [%s]; tokens %s AnviLLM's plain run%s\n",
                    d, p, t["predicted_n"], t["prompt_per_second"], t["predicted_per_second"], s.cycles, accepted, drafted, acc, ids_string(s.first_draft),
                    isnothing(dv) ? "equal to" : "differ from", isnothing(dv) ? "" : " at step $dv"
                )
                flush(stdout)
            end
            if get(ENV, "PREFILL", "0") == "1" && d == first(DRAFT_MAX)
                long = ids["prefill"]
                complete(long, 1)
                t = complete(long, 1)["timings"]
                @printf("LLAMA PREFILL %d tokens with the drafter: %.1f tok/s (second of two)\n", t["prompt_n"], t["prompt_per_second"])
                write_csv(joinpath(dir, "llamacpp_$(name_of(drafter))_prefill.csv"), "prompt_tokens,prompt_tps", [(Int(t["prompt_n"]), round(t["prompt_per_second"]; digits = 1))])
                flush(stdout)
            end
        finally
            kill(proc)
            wait(proc)
            close(io)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
