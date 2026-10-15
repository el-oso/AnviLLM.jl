# Tokenizer throughput on a text file, for one GGUF's tokenizer: one task with a cold
# workspace (new for each run), one task warm (the same workspace again), and `tokenize!`
# on all threads after warming on the same text. Median (and range) of the runs, in MB/s.
#
#   julia -t 10 --project=bench bench/remeasure/tokenizer_speed.jl <model.gguf> <text>
using AnviLLM, GGUFForge, Statistics

function speeds(tok, text; runs = 9)
    s = codeunits(text)
    mb = length(s) / 1.0e6
    out = sizehint!(Int32[], length(s) ÷ 2)
    cold = map(1:runs) do _
        ws = AnviLLM.BPEWorkspace(tok)
        GC.gc()
        t = @elapsed AnviLLM.tokenize_range!(empty!(out), tok, ws, s, 1, length(s), true)
        AnviLLM.release_workspace!(ws)
        mb / t
    end
    ws = AnviLLM.BPEWorkspace(tok)
    AnviLLM.tokenize_range!(empty!(out), tok, ws, s, 1, length(s), true)
    warm = [mb / @elapsed(AnviLLM.tokenize_range!(empty!(out), tok, ws, s, 1, length(s), true)) for _ in 1:runs]
    tokenize!(empty!(out), tok, text; parse_special = true)
    threads = [mb / @elapsed(tokenize!(empty!(out), tok, text; parse_special = true)) for _ in 1:runs]
    return cold, warm, threads, length(out)
end

summary(v) = string(round(median(v); digits = 1), " (", round(minimum(v); digits = 1), "–", round(maximum(v); digits = 1), ")")

function main(gguf, path)
    tok = GGUFTokenizer(read_gguf(gguf))
    text = read(path, String)
    cold, warm, par, n = speeds(tok, text)
    println(
        basename(gguf), ": ", n, " tokens, MB/s: 1 task cold ", summary(cold), ", warm ", summary(warm),
        "; ", Threads.nthreads(), " threads warm ", summary(par)
    )
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
