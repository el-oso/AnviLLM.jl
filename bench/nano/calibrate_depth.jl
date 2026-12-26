# Expert counts of Mistral 5 Nano decoding at depth into held-out source code, and how they would place a recorded run's
# lookups against the model's calibration file.
#
#   STATIC_MIB=20480 CACHE_MIB=4096 HOST_MIB=11264 CAL=1 TRACE=steps/trace.csv julia -t 4 --project=bench \
#       bench/nano/calibrate_depth.jl MODEL.gguf
#
# For each of TEXTS (default src/dflash.jl, src/tokenizer.jl, src/ops.jl; none of them is a text of
# bench/nano/speed_mtp.jl or miss_attrib.jl) and each depth of DEPTHS (default 1024 and 8192): a prefill of the first
# `depth` tokens, then NTOKENS (default 512) greedy decode steps with the model's expert tallies on. CHATS, a comma-separated list of
# files of whitespace-separated token ids (rendered chat prompts, none of them a prompt the speed benches use), adds one
# run per file: its whole prompt, then the same NTOKENS steps. Only the decode steps
# are counted. The counts are written as a calibration file to OUT (default
# bench/results/calibrate_depth/MODEL.experts.toml).
#
# With HEAD_NMAX > 0 the model is loaded with its draft head's experts in the store (`expert_mtp`, `draft_max = CAL_NMAX`,
# default 2, the head_nmax of the calibration read for the tiers), and after each counted decode a speculator with
# HEAD_NMAX drafts per cycle starts from the same prefill and decodes at least NTOKENS tokens with the head's tallies on.
# The head's counts, scaled to the model's counted tokens (`per_model_tokens`), are the file's head rows, with
# head_nmax = HEAD_NMAX. The prompts prefill in chunks of 512.
#
# CAL=1 reads the calibration beside the model for the tiers, CAL=0 none, any other value is a calibration file's path.
#
# With TRACE, a trace.csv of bench/nano/miss_attrib.jl (lookups per layer and expert of every pass), the lookups of the
# trace's passes 2 and 3 are placed by `simulate_tiers` at STATIC_MIB and HOST_MIB under the calibration file beside the
# model (old) and under the new counts (new), and the lookups per tier are printed for both.
using AnviLLM, GGUFForge, AMDGPU, Printf

say(args...) = (println(args...); flush(stdout))
sayf(f, args...) = say(Printf.format(Printf.Format(f), args...))

function read_trace(path, L, E)
    t = zeros(Int, L, E)
    for line in Iterators.drop(eachline(path), 1)
        cell, pass, layer, expert, count = split(line, ",")
        parse(Int, pass) > 1 && (t[parse(Int, layer) + 1, parse(Int, expert) + 1] += parse(Int, count))
    end
    return t
end

function main(path)
    t0 = time()
    mib(k, d) = parse(Int, get(ENV, k, string(d)))
    static, host = mib("STATIC_MIB", 20480), mib("HOST_MIB", 11264)
    c = get(ENV, "CAL", "0")
    cal = c == "1" ? AnviLLM.calibration_path(path) : c == "0" ? nothing : c
    hnmax = parse(Int, get(ENV, "HEAD_NMAX", "0"))
    calnmax = parse(Int, get(ENV, "CAL_NMAX", "2"))
    ntokens = parse(Int, get(ENV, "NTOKENS", "512"))
    depths = parse.(Int, split(get(ENV, "DEPTHS", "1024,8192"), ","))
    src = joinpath(@__DIR__, "..", "..", "src")
    texts = split(get(ENV, "TEXTS", "dflash.jl,tokenizer.jl,ops.jl"), ",")
    out = get(ENV, "OUT", joinpath(@__DIR__, "..", "results", "calibrate_depth", basename(AnviLLM.calibration_path(path))))
    mkpath(dirname(out))
    f = read_gguf(path)
    tok = GGUFTokenizer(f)
    runs = Tuple{String, Vector{Int32}}[]
    for name in texts
        v = Int32.(tokenize(tok, read(joinpath(src, name), String); add_special = false))
        length(v) >= maximum(depths) || error("$name has $(length(v)) tokens; $(maximum(depths)) are needed")
        append!(runs, ("$name at $depth", v[1:depth]) for depth in depths)
    end
    chats = haskey(ENV, "CHATS") ? split(ENV["CHATS"], ",") : String[]
    append!(runs, (basename(c), parse.(Int32, split(read(c, String)))) for c in chats)
    m = load_model(
        f, ROCArray; nctx = maximum(length.(last.(runs))) + ntokens + 32, expert_cache_mib = mib("CACHE_MIB", 4096),
        expert_static_mib = static, expert_host_mib = host, expert_calibration = cal, expert_mtp = hnmax > 0,
        draft_max = calnmax, chunk = 512,
    )
    head = hnmax > 0 ? AnviLLM.load_draft_head(f, ROCArray, m; shared = true) : nothing
    AMDGPU.synchronize()
    sayf("load %.1f s", time() - t0)
    blocks = AnviLLM.moe_blocks(m)
    counts = zeros(Int, length(blocks), blocks[1].router.M)
    heads = isnothing(head) ? AnviLLM.LatentMoE[] : AnviLLM.moe_blocks(head.model)
    hc = zeros(Int, length(heads), size(counts, 2))
    generated = 0
    for (name, prompt) in runs
        depth = length(prompt)
        t = time()
        st = ModelState(m, ROCArray; nctx = depth + ntokens + 16, chunk = 512, graphs = false)
        try
            prefill!(st, m, prompt, 0)
            greedy!(st)
            foreach(b -> AnviLLM.count_experts!(b, true), blocks)
            for i in 0:(ntokens - 1)
                forward!(st, m, depth + i)
                greedy!(st)
            end
            for (l, b) in enumerate(blocks)
                counts[l, :] .+= AnviLLM.expert_counts(b)
            end
        finally
            foreach(b -> AnviLLM.count_experts!(b, false), blocks)
            release!(st)
        end
        sayf("counted %s (%d tokens of prompt): %d tokens in %.1f s (prefill included); total %d", name, depth, ntokens, time() - t, sum(counts))
        isnothing(head) && continue
        t = time()
        nctx = depth + ntokens + 32
        st = ModelState(m, ROCArray; nctx, chunk = 512, graphs = false)
        ds = sp = nothing
        g = 0
        try
            ds = AnviLLM.DraftState(head, ROCArray; nctx, chunk = 512)
            sp = AnviLLM.Speculator(m, head, st, ds; nmax = hnmax)
            AnviLLM.start!(sp, prompt)
            foreach(b -> AnviLLM.count_experts!(b, true), heads)
            while g < ntokens
                g += length(AnviLLM.cycle!(sp))
            end
            for (l, b) in enumerate(heads)
                hc[l, :] .+= AnviLLM.expert_counts(b)
            end
        finally
            foreach(b -> AnviLLM.count_experts!(b, false), heads)
            isnothing(sp) || release!(sp)
            isnothing(ds) || release!(ds)
            release!(st)
        end
        generated += g
        sayf("counted the head on %s (%d tokens of prompt): %d tokens in %d cycles, %.1f s (prefill included); head total %d", name, depth, g, sp.cycles, time() - t, sum(hc))
    end
    if isnothing(head)
        AnviLLM.write_calibration(out, f, counts)
    else
        AnviLLM.write_calibration(out, f, vcat(counts, AnviLLM.per_model_tokens(hc, generated, ntokens * length(runs))); nmax = hnmax)
        release!(head)
    end
    say("wrote ", out)
    if haskey(ENV, "TRACE")
        _, tensors = AnviLLM.expert_layers(f)
        E = size(counts, 2)
        bytes = [(length(t[1][1]) + length(t[2][1]) + length(t[3][1])) ÷ E for t in tensors]
        trace = read_trace(ENV["TRACE"], size(counts)...)
        old = AnviLLM.read_calibration(AnviLLM.calibration_path(path), f; model_path = path)
        for (label, c) in (("old", old), ("new", counts))
            s = AnviLLM.simulate_tiers(trace, c, bytes, static << 20, host << 20)
            n = s.static + s.host + s.disk
            sayf("SIMULATE %s: static %d host %d disk %d of %d lookups (disk %.2f%%)", label, s.static, s.host, s.disk, n, 100 * s.disk / n)
        end
    end
    sayf("total %.1f s", time() - t0)
    return release!(m)
end

main(ARGS[1])
