# Qwen4-35B-A3B decode and prompt speed by depth for one key/value cache type, with no drafts
# and with the sidecar draft head at each `nmax`, plus the head's cycles, drafted and accepted
# counts.
#
#   [CACHE=q8_0,q4_0] [DEPTHS=1024,4096,...] [NMAXS=1,2,3 (empty: no drafts)] [REPS=3] [NTOKENS=128] [DRAFT_VOCAB=ids.txt] \
#     taskset -c 0-5,12-17 julia --project=bench bench/remeasure/qwen4_baseline.jl
#
# The context is the first `depth` tokens of the repository's source and design text; the
# last tokens of it are a short chat question, so the prompt holds exactly `depth` tokens.
# Per depth and cache type the prompt runs through `prefill!` `REPS` times (prompt speed
# is its median) and decoded greedily for `NTOKENS` tokens after each, without drafts and
# then with a `Speculator` for each `nmax`; the outputs are compared. Depths of 16384 and more
# are not warmed by an extra untimed run (the median of `REPS` covers a first run that
# compiles). A depth whose state would leave less than 2 GiB of device memory free,
# extrapolated from the two smallest depths, is recorded as not fitting and skipped.
# One JSON line per configuration goes to bench/results/speculate/ (the names of speculate.jl,
# with `qwen4` as the model; DRAFT_VOCAB adds `_v<K>`).
using AnviLLM, GGUFForge, AMDGPU, Statistics, Printf

const DIR = "/home/el_oso/Documents/claude/ornith15/models/qwen4"
const CACHE_NAMES = Dict(
    "f32" => F32Format(), "f16" => F16Format(), "q8_0" => Q8_0Format(), "q4_0" => Q4_0Format(),
)
depths = parse.(Int, split(get(ENV, "DEPTHS", "1024,4096,16384,32768,65536,125000"), ","))
nmaxs = parse.(Int, filter(!isempty, split(get(ENV, "NMAXS", "1,2,3"), ",")))
reps = parse(Int, get(ENV, "REPS", "3"))
ntokens = parse(Int, get(ENV, "NTOKENS", "128"))
cache_names = split(get(ENV, "CACHE", "f16"), ",")
cache_k, cache_v = CACHE_NAMES[first(cache_names)], CACHE_NAMES[last(cache_names)]
tag = cache_names == ["f16"] ? "" : "_$(first(cache_names))_$(last(cache_names))"
outdir = joinpath(@__DIR__, "..", "results", "speculate")
mkpath(outdir)
flushln(args...) = (println(args...); flush(stdout))

fm = AnviLLM.read_split_gguf(joinpath(DIR, "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"))
vocab = haskey(ENV, "DRAFT_VOCAB") ? read_draft_vocab(ENV["DRAFT_VOCAB"]) : nothing
isnothing(vocab) || (tag *= "_v$(length(vocab))")
tok = GGUFTokenizer(fm)
m = load_model(fm, ROCArray; nctx = 4096, cache_k, cache_v)
head = load_draft_head(read_gguf(joinpath(DIR, "mtp-Qwen4-35B-A3B-Q4_0.gguf")), ROCArray, m; shared = false, vocab, rope_md = fm.metadata)

root = joinpath(@__DIR__, "..", "..")
files = [joinpath(root, "DESIGN.md"); [joinpath(root, "src", f) for f in sort(readdir(joinpath(root, "src"))) if endswith(f, ".jl") && f != "tokenizer.jl"]]
text = join((read(f, String) for f in files), "\n")
context_all = tokenize(tok, text)
maximum(depths) <= length(context_all) || error("the text has only $(length(context_all)) tokens")
question = tokenize(tok, "<|im_start|>user\nWrite a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; parse_special = true)

function free_bytes()
    GC.gc(true)
    backend = AnviLLM.KernelAbstractions.get_backend(ROCArray(UInt8[]))
    AnviLLM.reclaim_device_memory!(backend)
    AnviLLM.settle_frees!(backend)
    return Int(AnviLLM.free_device_memory(backend))
end
perpos = Ref(NaN)   # device bytes per position of a state and draft state
first_used = Ref((0, 0))   # device bytes and context length of the first depth's state

function report(depth, name, fields)
    path = joinpath(outdir, "speculate_qwen4_$(depth)$(tag)_$(name).json")
    open(path, "w") do io
        println(io, "{\"depth\":$depth,\"config\":\"$name\",\"ntokens\":$ntokens,", fields, "}")
    end
    return nothing
end

for depth in depths
    nctx = depth + ntokens + 64
    context = context_all[1:(depth - length(question))]
    prompt = [context; question]
    if isfinite(perpos[]) && free_bytes() - perpos[] * nctx < 2 * 2^30
        flushln("depth $depth $(first(cache_names))/$(last(cache_names)): does not fit (predicted $(round(perpos[] * nctx / 2^30; digits = 2)) GiB of state, $(round(free_bytes() / 2^30; digits = 2)) GiB free)")
        report(depth, "plain", "\"fits\":false")
        continue
    end
    f0 = free_bytes()
    st = ModelState(m, ROCArray; nctx, chunk = 512, cache_k, cache_v)
    ds = DraftState(head, ROCArray; nctx, chunk = 512, cache_k, cache_v)
    used = f0 - free_bytes()
    flushln("depth $depth: state $(round(used / 2^30; digits = 2)) GiB, $(round(free_bytes() / 2^30; digits = 2)) GiB free")
    if depth == depths[1]
        first_used[] = (used, nctx)
    elseif depth == depths[2]
        perpos[] = (used - first_used[][1]) / (nctx - first_used[][2])
    end

    function plain()
        reset!(st)
        AMDGPU.synchronize()
        t0 = time_ns()
        prefill!(st, m, prompt, 0)
        AMDGPU.synchronize()
        tp = (time_ns() - t0) / 1.0e9
        greedy!(st)
        out = [Int(only(Array(st.row)))]
        t0 = time_ns()
        while length(out) < ntokens
            forward!(st, m, length(prompt) + length(out) - 1)
            greedy!(st)
            push!(out, Int(only(Array(st.row))))
        end
        return out, (time_ns() - t0) / 1.0e9, tp
    end
    function speculate(sp)
        AMDGPU.synchronize()
        t0 = time_ns()
        AnviLLM.start!(sp, prompt)
        AMDGPU.synchronize()
        tp = (time_ns() - t0) / 1.0e9
        out = [sp.history[end]]
        t0 = time_ns()
        while length(out) < ntokens
            append!(out, AnviLLM.cycle!(sp))
        end
        return out[1:ntokens], (time_ns() - t0) / 1.0e9, tp
    end

    depth < 16384 && plain()
    runs = [plain() for _ in 1:reps]
    ref = runs[1][1]
    rate = median([(ntokens - 1) / t for (_, t, _) in runs])
    pp = median([depth / tp for (_, _, tp) in runs])
    same = all(o == ref for (o, _, _) in runs)
    report(depth, "plain", @sprintf("\"fits\":true,\"tokens_per_s\":%.3f,\"prefill_tokens_per_s\":%.2f,\"output_equal\":%s,\"runs\":%s", rate, pp, same, string([round((ntokens - 1) / t; digits = 3) for (_, t, _) in runs])))
    @printf("depth %d %s/%s plain: %.2f tok/s, prefill %.1f tok/s %s\n", depth, first(cache_names), last(cache_names), rate, pp, same ? "" : "OUTPUT DIFFERS")
    flush(stdout)
    for nmax in nmaxs
        sp = Speculator(m, head, st, ds; nmax)
        depth < 16384 && speculate(sp)
        stats = NTuple{3, Int}[]
        sruns = map(1:reps) do _
            r = speculate(sp)
            push!(stats, (sp.cycles, sp.drafted, sp.accepted))
            r
        end
        srate = median([(ntokens - 1) / t for (_, t, _) in sruns])
        spp = median([depth / tp for (_, _, tp) in sruns])
        same = all(o == ref for (o, _, _) in sruns)
        cyc, dr, acc = (median(getindex.(stats, i)) for i in 1:3)
        report(depth, "nmax$nmax", @sprintf("\"fits\":true,\"tokens_per_s\":%.3f,\"prefill_tokens_per_s\":%.2f,\"output_equal\":%s,\"cycles\":%.1f,\"drafted\":%.1f,\"accepted\":%.1f,\"speedup\":%.4f,\"runs\":%s", srate, spp, same, cyc, dr, acc, srate / rate, string([round((ntokens - 1) / t; digits = 3) for (_, t, _) in sruns])))
        @printf("depth %d %s/%s nmax %d: %.2f tok/s (%.3fx), cycles %.0f drafted %.0f accepted %.0f (%.1f%%) %s\n", depth, first(cache_names), last(cache_names), nmax, srate, srate / rate, cyc, dr, acc, 100 * acc / max(dr, 1), same ? "" : "OUTPUT DIFFERS")
        flush(stdout)
        release!(sp)
    end
    release!(ds)
    release!(st)
end
