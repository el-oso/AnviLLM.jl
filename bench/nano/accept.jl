# Acceptance and measurement of Mistral 5 Nano on the tiered expert store. One mode per process:
#
#   julia -t 4 --project=AnviLLMServer bench/nano/accept.jl MODEL.gguf MODE
#
#   calibrate   counts the greedy experts of every prompt (512 tokens each, tallies kept at 256 and 512), writes MODEL.experts.toml
#   bitwise     512 greedy tokens of one prompt; prints the hash of every step's logits
#   agree       teacher-forced: the first 64 tokens of every llama.cpp transcript in bench/nano/llamacpp; per prompt the positions where llama.cpp's token is not this engine's argmax, and the largest logit gap g
#   speed       decode tok/s at 1K and 8K context of src/model.jl ("same") and src/offload.jl ("other"), prompt tok/s, store counters per token
#   decode      4096 greedy tokens of one prompt, with the cgroup's memory counters every 512
#   logits      this engine's full-vocabulary logits at the first NSTEPS positions of PROMPT, fed llama.cpp's tokens, against the dump LOGITS
#   prefill     PROMPT's last-position logits from the chunked prefill and from decode steps, against each other and llama.cpp's (dump LOGITS)
#   run         every prompt: prefill, then NTOKENS (512) greedy tokens with the recorded steps; one line of timings and counters per prompt
#
# Tier sizes (MiB) come from the environment: STATIC_MIB, CACHE_MIB, HOST_MIB; CAL=1 reads the calibration file beside MODEL.
# PREDICT=1 loads the model with next-layer expert prediction (`expert_predict = true`); the default,
# PREDICT=0, loads it without.
# MTP=1 loads it with a layer for its draft head's experts (`expert_mtp`); `calibrate` then also counts the head's experts in a
# speculative decode of every prompt with NMAX (2, the server's default) drafts per cycle and writes them as the file's
# `head_counts`; with CAL=1 the calibration must have been recorded with the same NMAX.
# The memory counters are those of the cgroup the process runs in.
# Prompts are rendered through the model's chat template (thinking on, generation prompt added) and tokenized as the server
# does, with BOS; `agree` feeds the BOS-less sequence llama.cpp's prompts are, so both implementations see identical ids.
using AnviLLM, AnviLLMServer, GGUFForge, AMDGPU, Printf

const DIR = @__DIR__
const PROMPTS = ["dispatch_types_03", "performance_05", "metaprogramming_02", "strings_io_dates_04", "lessons_07", "linalg_sparse_02"]

cgroup_dir() = joinpath("/sys/fs/cgroup", strip(split(readline("/proc/self/cgroup"), "::")[2], '/'))
function cg_report(tag)
    d = cgroup_dir()
    kv(f) = Dict(split(l)[1] => parse(Int, split(l)[2]) for l in eachline(joinpath(d, f)))
    ev, stat = kv("memory.events"), kv("memory.stat")
    gib(x) = round(x / 2^30; digits = 3)
    println(
        "MEM $tag: peak $(gib(parse(Int, readline(joinpath(d, "memory.peak"))))) GiB, current $(gib(parse(Int, readline(joinpath(d, "memory.current"))))) GiB, ",
        "file cache $(gib(stat["file"])) GiB, anon $(gib(stat["anon"])) GiB, events low=$(ev["low"]) high=$(ev["high"]) max=$(ev["max"]) oom=$(ev["oom"]) oom_kill=$(ev["oom_kill"])",
    )
    return flush(stdout)
end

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

function prompt_ids(f, tok, name; bos = true, drop_newline = false)
    text = read(joinpath(DIR, "prompts", name * ".txt"), String)
    # llama.cpp's `-f` drops one trailing newline, and the transcripts were made that way.
    drop_newline && endswith(text, "\n") && (text = chop(text))
    return Int32.(tokenize(tok, rendered_prompt(f, text); parse_special = true, add_special = bos))
end

function load(path)
    cal = get(ENV, "CAL", "0") == "1" ? string(first(splitext(path)), ".experts.toml") : nothing
    mib(k, d) = parse(Int, get(ENV, k, string(d)))
    predict = parse(Bool, get(ENV, "PREDICT", "0"))
    f = read_gguf(path)
    println("Threads.nthreads() = ", Threads.nthreads(), "; static ", mib("STATIC_MIB", 0), " MiB, cache ", mib("CACHE_MIB", 4096), " MiB, host ", mib("HOST_MIB", 0), " MiB, calibration ", cal, ", prediction ", predict)
    t0 = time()
    m = load_model(
        f, ROCArray; nctx = 9000, expert_cache_mib = mib("CACHE_MIB", 4096), expert_static_mib = mib("STATIC_MIB", 0),
        expert_host_mib = mib("HOST_MIB", 0), expert_calibration = cal, expert_predict = predict, expert_mtp = get(ENV, "MTP", "0") == "1",
        draft_max = parse(Int, get(ENV, "NMAX", "2")),
    )
    AMDGPU.synchronize()
    @printf("load %.1f s\n", time() - t0)
    cg_report("after load")
    return f, m
end

# Greedy decoding. Returns the tokens, the hash of every step's logits (the prompt's last position's first), and the
# gap between the two largest logits per step. `stop(gen, gap)` ends the run early; `every(i)` runs after step i.
function greedy_run(m, ids, n; stop = (gen, gap) -> false, every = i -> nothing)
    st = ModelState(m, ROCArray; nctx = length(ids) + n + 16, chunk = 512)
    logits = Array(prefill!(st, m, ids, 0))
    gen, gap, h = Int32[], Float32[], UInt(0)
    for g in 0:(n - 1)
        h = hash(reinterpret(UInt32, logits), h)
        b, s = partialsortperm(logits, 1:2; rev = true)
        push!(gen, b - 1)
        push!(gap, logits[b] - logits[s])
        stop(gen, gap) && break
        forward!(st, m, Int32(b - 1), length(ids) + g)
        logits = Array(st.logits)
        every(g + 1)
    end
    release!(st)
    return gen, gap, h
end

# Expert tallies as `record_expert_counts` keeps them, read after 256 and after 512 generated tokens of every prompt (the
# tallies are cumulative, so one pass gives both). After every prompt the cumulative counts are printed and the calibration
# file is rewritten from the 512-token counts, so an interrupted run keeps the finished prompts.
function mode_calibrate(path)
    f, m = load(path)
    tok = GGUFTokenizer(f)
    blocks = AnviLLM.moe_blocks(m)
    c256 = zeros(Int, length(blocks), blocks[1].router.M)
    c512 = zero(c256)
    _, tensors = AnviLLM.expert_layers(f)
    E = size(c512, 2)
    bytes = [(length(t[1][1]) + length(t[2][1]) + length(t[3][1])) ÷ E for t in tensors]
    mtp = get(ENV, "MTP", "0") == "1"
    nmax = parse(Int, get(ENV, "NMAX", "2"))
    head = mtp ? AnviLLM.load_draft_head(f, ROCArray, m; shared = true) : nothing
    heads = mtp ? AnviLLM.moe_blocks(head.model) : AnviLLM.LatentMoE[]
    hc = zeros(Int, length(heads), E)
    generated = 0
    for (k, p) in enumerate(PROMPTS)
        reset_offload_stats!(m)
        t0 = time()
        ids = prompt_ids(f, tok, p)
        st = ModelState(m, ROCArray; nctx = length(ids) + 513, graphs = false)
        try
            for (pos, t) in enumerate(ids)
                forward!(st, m, Int32(t), pos - 1)
            end
            greedy!(st)
            foreach(b -> AnviLLM.count_experts!(b, true), blocks)
            for i in 0:511
                forward!(st, m, Int32(only(Array(st.row))), length(ids) + i)
                greedy!(st)
                if i + 1 in (256, 512)
                    dest = i + 1 == 256 ? c256 : c512
                    for (l, b) in enumerate(blocks)
                        dest[l, :] .+= AnviLLM.expert_counts(b)
                    end
                end
            end
        finally
            foreach(b -> AnviLLM.count_experts!(b, false), blocks)
            release!(st)
        end
        dt = time() - t0
        s = offload_stats(m)
        @printf("calibrate %s: %.0f s, %.2f tok/s (prompt of %d tokens included); static_hits %d demand_hits %d host_misses %d disk_reads %d\n", p, dt, 512 / dt, length(ids), s.static_hits, s.demand_hits, s.host_misses, s.disk_reads)
        cg_report("after $p")
        # c256 holds prompts 1..k after 256 tokens; c512 after 512 tokens, so both are cumulative over the finished prompts.
        for (name, c) in (("COUNTS256", c256), ("COUNTS512", c512)), l in axes(c, 1)
            println(name, " after ", k, " ", l, " ", join(c[l, :], ","))
        end
        for (static, host) in ((22528, 11264), (10240, 11264))
            t256 = AnviLLM.assign_tiers(c256, bytes, static << 20, host << 20)
            t512 = AnviLLM.assign_tiers(c512, bytes, static << 20, host << 20)
            for (tier, name) in ((AnviLLM.TIER_STATIC, "static"), (AnviLLM.TIER_HOST, "host"))
                a, b = t256 .== tier, t512 .== tier
                @printf("TIERS after %d prompts, static=%d MiB host=%d MiB: %s set of the 512-token counts has %d experts, %d (%.1f%%) are in the same tier at 256 tokens\n", k, static, host, name, count(b), count(a .& b), 100 * count(a .& b) / count(b))
            end
            a, b = t256 .!= AnviLLM.TIER_DISK, t512 .!= AnviLLM.TIER_DISK
            @printf("TIERS after %d prompts, static=%d MiB host=%d MiB: in-memory (static or host) set: %d experts, %d (%.1f%%) in memory at 256 tokens too\n", k, static, host, count(b), count(a .& b), 100 * count(a .& b) / count(b))
        end
        if mtp
            t1 = time()
            h, g = AnviLLM.head_counts(m, head, heads, [ids], 512, nmax, ROCArray)
            hc .+= h
            generated += g
            @printf("calibrate %s head: %.0f s for %d speculated tokens, %d head expert choices\n", p, time() - t1, g, sum(h))
        end
        written = mtp ? vcat(c512, AnviLLM.per_model_tokens(hc, generated, 512 * k)) : c512
        out = AnviLLM.write_calibration(AnviLLM.calibration_path(path), f, written; nmax = mtp ? nmax : nothing)
        println("wrote ", out, " after ", k, " prompts; total ", sum(c512), " zero-count experts ", count(iszero, c512), " max ", maximum(c512))
        flush(stdout)
    end
    isnothing(head) || release!(head)
    return release!(m)
end

function mode_bitwise(path)
    f, m = load(path)
    tok = GGUFTokenizer(f)
    gen, _, h = greedy_run(m, prompt_ids(f, tok, "dispatch_types_03"), 512)
    println("BITWISE static=", get(ENV, "STATIC_MIB", "0"), " tokens=", length(gen), " logits_hash=", repr(h), " tokens_hash=", repr(hash(gen)))
    println("offload_stats ", offload_stats(m))
    cg_report("after 512 tokens")
    return release!(m)
end

# Teacher-forced agreement with llama.cpp: feeds the first NPOS (64) tokens of each llama.cpp transcript and, at every position,
# reports g = largest logit minus the logit of llama.cpp's token (zero where they agree). g >= LIMIT is a bug.
function mode_agree(path)
    f, m = load(path)
    tok = GGUFTokenizer(f)
    npos = parse(Int, get(ENV, "NPOS", "64"))
    limit = parse(Float64, get(ENV, "G_LIMIT", "0.30"))
    piece(t) = repr(detokenize(tok, [Int(t)]; special = true))  # 0-based token id
    for name in PROMPTS
        ref = tokenize(tok, read(joinpath(DIR, "llamacpp", name * ".txt"), String); parse_special = true, add_special = false)
        length(ref) >= npos || error("$name: transcript has only $(length(ref)) tokens")
        ids = prompt_ids(f, tok, name; bos = false, drop_newline = true)
        st = ModelState(m, ROCArray; nctx = length(ids) + npos + 16, chunk = 512)
        logits = Array(prefill!(st, m, ids, 0))
        gs = zeros(npos)
        for k in 1:npos
            gs[k] = maximum(logits) - logits[ref[k] + 1]
            gs[k] >= limit && println("AGREE BUG $name: position $(k - 1): g $(gs[k]); anvillm $(argmax(logits) - 1) $(piece(argmax(logits) - 1)), llama.cpp $(ref[k]) $(piece(ref[k]))")
            k < npos || break
            forward!(st, m, Int32(ref[k]), length(ids) + k - 1)
            logits = Array(st.logits)
        end
        release!(st)
        pos = findall(>(0), gs)
        @printf("AGREE %s: prompt tokens %d; positions %d; g>0 at %d; max g %.4f (position %d); g>0 list %s\n", name, length(ids), npos, length(pos), maximum(gs), argmax(gs) - 1, join(("$(i - 1):$(round(gs[i]; digits = 4))" for i in pos), " "))
        flush(stdout)
    end
    return release!(m)
end

function mode_decode(path)
    f, m = load(path)
    tok = GGUFTokenizer(f)
    reset_offload_stats!(m)
    gen, _, _ = greedy_run(m, prompt_ids(f, tok, "lessons_07"), 4096; every = i -> iszero(i % 512) && cg_report("decode token $i"))
    println("decoded ", length(gen), " tokens; offload_stats ", offload_stats(m))
    return release!(m)
end

function mode_speed(path)
    f, m = load(path)
    tok = GGUFTokenizer(f)
    corpus = Int32.(tokenize(tok, read(joinpath(DIR, "..", "..", "src", "model.jl"), String); add_special = false))
    other = Int32.(tokenize(tok, read(joinpath(DIR, "..", "..", "src", "offload.jl"), String); add_special = false))
    n = 64
    for (label, ctx) in (("1K", 1024), ("8K", 8192))
        for (kind, text) in (("same-prompt", corpus), ("other-prompt", other))
            length(text) >= ctx + 1 || (println("SPEED skip $kind $label: only $(length(text)) tokens"); continue)
            st = ModelState(m, ROCArray; nctx = ctx + 4n + 16, chunk = 512)
            reset_offload_stats!(m)
            t0 = time()
            prefill!(st, m, text[1:ctx], 0)
            AMDGPU.synchronize()
            tp = time() - t0
            sp = offload_stats(m)
            @printf("SPEED prompt %s %s: %d tokens in %.2f s = %.1f tok/s\n", kind, label, ctx, tp, ctx / tp)
            @printf(
                "SPEED prefill %s %s per token: demand_misses %.3f host_misses %.3f disk_reads %.3f wait %.3f ms; prefetch requested %.3f issued %.3f predicted %.3f\n",
                kind, label, sp.demand_misses / ctx, sp.host_misses / ctx, sp.disk_reads / ctx, sp.wait_ns / ctx / 1.0e6, sp.prefetch_requested / ctx, sp.prefetch_issued / ctx, sp.predicted / ctx
            )
            greedy!(st)
            pos = ctx
            for rep in 1:3  # pass 1 compiles and fills the store; passes 2 and 3 are reported
                reset_offload_stats!(m)
                AMDGPU.synchronize()
                t0 = time()
                for i in 0:(n - 1)
                    Array(st.row)
                    forward!(st, m, pos + i)
                    greedy!(st)
                end
                AMDGPU.synchronize()
                dt = time() - t0
                pos += n
                s = offload_stats(m)
                rep > 1 && @printf(
                    "SPEED decode %s %s pass %d: %.2f tok/s (%.2f ms/token); per token: demand_misses %.1f host_misses %.1f disk_reads %.1f static_hits %.1f wait %.2f ms break %.2f ms sync %.2f ms; prefetch requested %.2f issued %.2f predicted %.2f; ms/token minus wait %.2f\n",
                    kind, label, rep, n / dt, 1000dt / n, s.demand_misses / n, s.host_misses / n, s.disk_reads / n, s.static_hits / n, s.wait_ns / n / 1.0e6, s.break_ns / n / 1.0e6, s.sync_ns / n / 1.0e6,
                    s.prefetch_requested / n, s.prefetch_issued / n, s.predicted / n, 1000dt / n - s.wait_ns / n / 1.0e6
                )
                flush(stdout)
            end
            release!(st)
        end
    end
    cg_report("after speed")
    return release!(m)
end
# Decodes every prompt greedily with the recorded steps and the stores' counters off, printing each prompt's line when it ends.
function mode_run(path)
    f, m = load(path)
    tok = GGUFTokenizer(f)
    n = parse(Int, get(ENV, "NTOKENS", "512"))
    cache = parse(Int, get(ENV, "CACHE_MIB", "4096")) << 20
    counts = AnviLLM.read_calibration(AnviLLM.calibration_path(path), f; model_path = path)
    pb = AnviLLM.offload_device_bytes(f, cache, counts, parse(Int, get(ENV, "STATIC_MIB", "0")) << 20, parse(Int, get(ENV, "HOST_MIB", "0")) << 20)
    weights = sum(t -> (contains(t.name, "_exps.weight") || t.name == "per_layer_token_embd.weight") ? 0 : length(GGUFForge.raw_tensor_bytes(f, t.name)), f.tensor_infos)
    gib(x) = round(x / 2^30; digits = 3)
    @printf("DEVICE TOTAL weights %.3f + slots %.3f + static %.3f + spare %.3f = %.3f GiB (before the state)\n", gib(weights), gib(pb.lru), gib(pb.static), gib(pb.spare), gib(weights + pb.lru + pb.static + pb.spare))
    rates = Float64[]
    for p in PROMPTS
        ids = prompt_ids(f, tok, p)
        st = ModelState(m, ROCArray; nctx = length(ids) + n + 16, chunk = 512)
        reset_offload_stats!(m)
        t0 = time()
        prefill!(st, m, ids, 0)
        AMDGPU.synchronize()
        tp = time() - t0
        greedy!(st)
        t1 = time()
        for i in 0:(n - 1)
            Array(st.row)
            forward!(st, m, length(ids) + i)
            greedy!(st)
        end
        AMDGPU.synchronize()
        td = time() - t1
        s = offload_stats(m)
        push!(rates, n / td)
        @printf("RUN %s: wall %.1f s, prefill %d tokens %.1f tok/s, decode %.2f tok/s (%.2f ms/token); static_hits %d demand_hits %d host_misses %d disk_reads %d\n", p, tp + td, length(ids), length(ids) / tp, n / td, 1000td / n, s.static_hits, s.demand_hits, s.host_misses, s.disk_reads)
        @printf("RUN %s: prefetch requested %d issued %d dropped %d used %d predicted %d predicted_right %d; per token wait %.2f ms sync %.2f ms break %.2f ms\n", p, s.prefetch_requested, s.prefetch_issued, s.prefetch_dropped, s.prefetch_used, s.predicted, s.predicted_right, s.wait_ns / n / 1.0e6, s.sync_ns / n / 1.0e6, s.break_ns / n / 1.0e6)
        cg_report("after $p")
        release!(st)
    end
    @printf("RUN mean decode %.2f tok/s\n", sum(rates) / length(rates))
    return release!(m)
end
# Feeds llama.cpp's greedy tokens of one prompt and compares this engine's full-vocabulary logits at generated steps 0..NSTEPS-1
# with the float32 dump LOGITS (steps x n_vocab) taken from llama.cpp at the same positions.
function mode_logits(path)
    f, m = load(path)
    tok = GGUFTokenizer(f)
    name = get(ENV, "PROMPT", "lessons_07")
    nsteps = parse(Int, get(ENV, "NSTEPS", "5"))
    ref = tokenize(tok, read(joinpath(DIR, "llamacpp", name * ".txt"), String); parse_special = true, add_special = false)
    ids = prompt_ids(f, tok, name; bos = false, drop_newline = true)
    theirs = reshape(reinterpret(Float32, read(ENV["LOGITS"])), length(f.metadata["tokenizer.ggml.tokens"]), :)
    st = ModelState(m, ROCArray; nctx = length(ids) + nsteps + 16, chunk = 512)
    logits = Array(prefill!(st, m, ids, 0))
    piece(t) = repr(detokenize(tok, [Int(t)]; special = true))  # 0-based token id
    top5(v) = partialsortperm(v, 1:5; rev = true)
    for k in 0:(nsteps - 1)
        a, b = Float64.(logits), Float64.(theirs[:, k + 1])
        d = a .- b
        mean_d = sum(d) / length(d)
        ma, mb = sum(a) / length(a), sum(b) / length(b)
        r = sum((a .- ma) .* (b .- mb)) / sqrt(sum(abs2, a .- ma) * sum(abs2, b .- mb))
        ta, tb = top5(a), top5(b)
        @printf("LOGITS step %d (fed %s): max|d| %.4f at token %d; rms d %.4f; rms d minus mean d %.4f (mean d %.4f); pearson %.8f\n", k, k == 0 ? "prompt" : piece(ref[k]), maximum(abs, d), argmax(abs.(d)) - 1, sqrt(sum(abs2, d) / length(d)), sqrt(sum(abs2, d .- mean_d) / length(d)), mean_d, r)
        println("LOGITS step $k anvillm top5: ", join(("$(i - 1) $(piece(i - 1)) $(round(a[i]; digits = 4))" for i in ta), " | "))
        println("LOGITS step $k llama   top5: ", join(("$(i - 1) $(piece(i - 1)) $(round(b[i]; digits = 4))" for i in tb), " | "))
        @printf("LOGITS step %d top-2 margin: anvillm %.4f, llama.cpp %.4f, delta %.4f; llama.cpp's top-2 tokens in anvillm: %.4f vs %.4f\n", k, a[ta[1]] - a[ta[2]], b[tb[1]] - b[tb[2]], (a[ta[1]] - a[ta[2]]) - (b[tb[1]] - b[tb[2]]), a[tb[1]], a[tb[2]])
        flush(stdout)
        k + 1 < nsteps || break
        ref[k + 1] == Int(argmax(b)) - 1 || println("LOGITS note: the reference token $(ref[k + 1]) is not llama.cpp's step-$k argmax")
        forward!(st, m, Int32(ref[k + 1]), length(ids) + k)
        logits = Array(st.logits)
    end
    release!(st)
    return release!(m)
end
# The logits at the last position of PROMPT's prompt from the chunked prefill (a) and from feeding the prompt token by token
# through decode steps (b), compared with each other and with llama.cpp's first-step logits (step 0 of the dump LOGITS).
function mode_prefill(path)
    f, m = load(path)
    tok = GGUFTokenizer(f)
    name = get(ENV, "PROMPT", "lessons_07")
    ids = prompt_ids(f, tok, name; bos = false, drop_newline = true)
    nv = length(f.metadata["tokenizer.ggml.tokens"])
    theirs = Float64.(reshape(reinterpret(Float32, read(ENV["LOGITS"])), nv, :)[:, 1])
    st = ModelState(m, ROCArray; nctx = length(ids) + 16, chunk = 512)
    a = Float64.(Array(prefill!(st, m, ids, 0)))
    release!(st)
    st = ModelState(m, ROCArray; nctx = length(ids) + 16, chunk = 512)
    for (pos, t) in enumerate(ids)
        forward!(st, m, Int32(t), pos - 1)
    end
    b = Float64.(Array(st.logits))
    release!(st)
    for (label, x, y) in (("(a) chunked prefill vs (b) token by token", a, b), ("(b) token by token vs llama.cpp", b, theirs), ("(a) chunked prefill vs llama.cpp", a, theirs))
        d = x .- y
        md = sum(d) / length(d)
        mx, my = sum(x) / length(x), sum(y) / length(y)
        r = sum((x .- mx) .* (y .- my)) / sqrt(sum(abs2, x .- mx) * sum(abs2, y .- my))
        tx, ty = partialsortperm(x, 1:2; rev = true), partialsortperm(y, 1:2; rev = true)
        @printf("PREFILL %s: prompt tokens %d; max|d| %.4f at token %d; rms d %.4f; rms d minus mean d %.4f (mean d %.4f); pearson %.8f; top-2 margin %.4f vs %.4f (delta %.4f); argmax %d vs %d\n", label, length(ids), maximum(abs, d), argmax(abs.(d)) - 1, sqrt(sum(abs2, d) / length(d)), sqrt(sum(abs2, d .- md) / length(d)), md, r, x[tx[1]] - x[tx[2]], y[ty[1]] - y[ty[2]], (x[tx[1]] - x[tx[2]]) - (y[ty[1]] - y[ty[2]]), tx[1] - 1, ty[1] - 1)
    end
    return release!(m)
end

path, mode = ARGS[1], ARGS[2]
Dict("calibrate" => mode_calibrate, "bitwise" => mode_bitwise, "agree" => mode_agree, "speed" => mode_speed, "decode" => mode_decode, "run" => mode_run, "logits" => mode_logits, "prefill" => mode_prefill)[mode](path)
