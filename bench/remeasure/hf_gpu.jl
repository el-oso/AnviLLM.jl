# Qwen/Qwen3.5-4B on the GPU from its Hugging Face checkpoint (`load_hf`, each tensor in the
# GGUF's type) against unsloth's GGUF files of it.
#
#   julia --project=. bench/remeasure/hf_gpu.jl cmp
#       Q8_0 and Q4_K_M: logits at each position of a 32-token prompt (the first 32 tokens of
#       DESIGN.md), 64 greedy tokens, and log p of each next token along the GGUF's sequence.
#   julia --project=. bench/remeasure/hf_gpu.jl decode gguf|hf
#       Q8_0 decode speed, as decode.jl measures it (Float16 cache, separate launches), at
#       positions 32-95 and 1000-1031. Run each source in fresh processes, interleaved.
#   julia --project=. bench/remeasure/hf_gpu.jl spec [nmax...]
#       Q8_0 with the next-token-prediction block (`load_hf(...; mtp = true)`): 128 greedy
#       tokens after a chat prompt, plain and by `Speculator` for each `nmax` (default 2 3),
#       median of three runs, outputs compared.
#
# The converted tensor data goes to `converted/` beside the checkpoint.
using AnviLLM, GGUFForge, AMDGPU, Printf, Statistics

const HFDIR = "/home/el_oso/Documents/claude/ornith15/models/hf/Qwen3.5-4B"
const ROOT = joinpath(@__DIR__, "..", "..")
gguf(name) = read_gguf(joinpath(HFDIR, "gguf", "Qwen3.5-4B-$name.gguf"))
filetype(g) = (name, dims) -> haskey(g.index, name) ? g.tensor_infos[g.index[name]].ggml_type :
    AnviLLM.hf_default_type(GGUFForge.GGML_TYPE_Q8_0)(name, dims)
function hf(name; mtp = false)
    g = gguf(name)
    mkpath(joinpath(HFDIR, "converted"))
    t = @elapsed h = load_hf(HFDIR, joinpath(HFDIR, "converted", "gpu-$name$(mtp ? "-mtp" : "").data"); type = filetype(g), mtp)
    @printf("load_hf %s: %.1f s\n", name, t)
    flush(stdout)
    return h
end

logsumexp(x) = (m = maximum(x); m + log(sum(v -> exp(Float64(v) - m), x)))

# Logits after each prompt token, then `n` greedy tokens.
function run(m, prompt, n)
    st = ModelState(m, ROCArray; nctx = 256)
    L = [Array(forward!(st, m, id, t - 1)) for (t, id) in enumerate(prompt)]
    gen = Int[]
    for i in 1:n
        push!(gen, argmax(Array(st.logits)) - 1)
        i < n && forward!(st, m, gen[end], length(prompt) + i - 1)
    end
    release!(st)
    return L, gen
end

# log p of each next token of `toks`.
function logprobs(m, toks)
    st = ModelState(m, ROCArray; nctx = 256)
    lp = [(l = Array(forward!(st, m, toks[p + 1], p)); l[toks[p + 2] + 1] - logsumexp(l)) for p in 0:(length(toks) - 2)]
    release!(st)
    return lp
end

function cmp()
    tok = GGUFTokenizer(gguf("Q8_0"))
    prompt = Int.(tokenize(tok, read(joinpath(ROOT, "DESIGN.md"), String)))[1:32]
    for name in ("Q8_0", "Q4_K_M")
        g, h = gguf(name), hf(name)
        # The load_hf tensors with the GGUF's bytes where they differ (only `ssm_a`, by 1 ulp
        # in some values; see hf_equivalence.jl): what remains is any difference of the runs.
        data = Vector{UInt8}(h.data)
        for info in h.tensor_infos
            a, b = GGUFForge.raw_tensor_bytes(h, info.name), GGUFForge.raw_tensor_bytes(g, info.name)
            a == b || (data[(info.offset + 1):(info.offset + length(b))] .= b)
        end
        mixed = GGUFForge.GGUFFile(h.metadata, h.tensor_infos, h.index, @view(data[1:end]), h.alignment)
        res = Dict{String, Any}()
        for (key, f) in (("gguf", g), ("gguf again", g), ("hf", h), ("hf with the GGUF's differing bytes", mixed))
            m = load_model(f, ROCArray)
            L, gen = run(m, prompt, 64)
            res[key] = (L, gen, m)
        end
        La, ga, ma = res["gguf"]
        seq = vcat(prompt, ga)
        lpa = logprobs(ma, seq)
        for key in ("gguf again", "hf", "hf with the GGUF's differing bytes")
            Lb, gb, mb = res[key]
            dl = [maximum(abs.(a .- b)) for (a, b) in zip(La, Lb)]
            d = abs.(lpa .- logprobs(mb, seq))
            nsame = something(findfirst(i -> ga[i] != gb[i], eachindex(ga)), length(ga) + 1) - 1
            @printf(
                "%s, GGUF vs %s: prompt logits max |Δ| %.3e (identical at %d of %d positions); greedy tokens equal for the first %d of 64; |Δ log p(next)| along the GGUF's sequence: max %.3e median %.3e\n",
                name, key, maximum(dl), count(iszero, dl), length(dl), nsame, maximum(d), median(d),
            )
        end
        println("  greedy (GGUF): ", repr(detokenize(tok, ga)))
        if name == "Q4_K_M"
            # Scale for the Q4_K_M differences: the Q8_0 GGUF against the Q4_K_M GGUF.
            m8 = load_model(gguf("Q8_0"), ROCArray)
            d = abs.(lpa .- logprobs(m8, seq))
            @printf("Q4_K_M GGUF vs Q8_0 GGUF: |Δ log p(next)| along the Q4_K_M GGUF's sequence: max %.3e median %.3e\n", maximum(d), median(d))
            m8 = nothing
        end
        res = ma = data = mixed = nothing
        GC.gc(true)
        flush(stdout)
    end
    return nothing
end

function decode(source)
    f = source == "hf" ? hf("Q8_0") : gguf("Q8_0")
    tok = GGUFTokenizer(gguf("Q8_0"))
    m = load_model(f, ROCArray)
    st = ModelState(m, ROCArray; nctx = 2048, cache_k = F16Format(), cache_v = F16Format())
    ids = Int32.(tokenize(tok, read(joinpath(ROOT, "DESIGN.md"), String)))[1:32]
    function steps(start, n)
        AMDGPU.synchronize()
        t0 = time_ns()
        for i in 0:(n - 1)
            Array(st.row)
            forward!(st, m, start + i)
            greedy!(st)
        end
        AMDGPU.synchronize()
        return n / ((time_ns() - t0) / 1.0e9)
    end
    for (t, id) in enumerate(ids)
        forward!(st, m, id, t - 1)
    end
    greedy!(st); steps(length(ids), 64)
    greedy!(st); short = steps(length(ids), 64)
    p = length(ids) + 64
    while p < 1000
        forward!(st, m, ids[p % length(ids) + 1], p)
        p += 1
    end
    greedy!(st); steps(p, 32)
    greedy!(st); long = steps(p, 32)
    @printf("%s Q8_0: %.2f tokens/s at positions 32-95; %.2f at %d-%d\n", source, short, long, p, p + 31)
    return nothing
end

function spec(nmaxs)
    ntokens = 128
    f = hf("Q8_0"; mtp = true)
    tok = GGUFTokenizer(gguf("Q8_0"))
    nctx = 1024
    m = load_model(f, ROCArray; nctx)
    head = load_draft_head(f, ROCArray, m)
    st = ModelState(m, ROCArray; nctx, chunk = 512)
    ds = DraftState(head, ROCArray; nctx, chunk = 512)
    prompt = tokenize(tok, "<|im_start|>user\nWrite a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; parse_special = true)
    function plain()
        reset!(st)
        prefill!(st, m, prompt, 0)
        greedy!(st)
        AMDGPU.synchronize()
        out = [Int(only(Array(st.row)))]
        t0 = time_ns()
        while length(out) < ntokens
            forward!(st, m, length(prompt) + length(out) - 1)
            greedy!(st)
            push!(out, Int(only(Array(st.row))))
        end
        return out, (time_ns() - t0) / 1.0e9
    end
    function speculate(sp)
        AnviLLM.start!(sp, prompt)
        AMDGPU.synchronize()
        out = [sp.history[end]]
        t0 = time_ns()
        while length(out) < ntokens
            append!(out, AnviLLM.cycle!(sp))
        end
        return out[1:ntokens], (time_ns() - t0) / 1.0e9
    end
    rate(runs) = median([(ntokens - 1) / t for (_, t) in runs])
    plain()
    runs = [plain() for _ in 1:3]
    ref = runs[1][1]
    base = rate(runs)
    @printf("plain   %7.2f tok/s  %s\n", base, all(o == ref for (o, _) in runs) ? "runs equal" : "RUNS DIFFER")
    println("  ", repr(detokenize(tok, ref[1:32])), " ...")
    for nmax in nmaxs
        sp = Speculator(m, head, st, ds; nmax)
        speculate(sp)
        r = [speculate(sp) for _ in 1:3]
        @printf(
            "nmax %d  %7.2f tok/s  %s, accepted %.1f%% of proposals, %.2fx plain\n", nmax, rate(r),
            all(o == ref for (o, _) in r) ? "output equals plain" : "OUTPUT DIFFERS", 100 * sp.accepted / max(sp.drafted, 1), rate(r) / base,
        )
        release!(sp)
        flush(stdout)
    end
    return nothing
end

mode = get(ARGS, 1, "cmp")
mode == "cmp" ? cmp() : mode == "decode" ? decode(ARGS[2]) : mode == "spec" ? spec(length(ARGS) >= 2 ? parse.(Int, ARGS[2:end]) : [2, 3]) : error("unknown mode $mode")
