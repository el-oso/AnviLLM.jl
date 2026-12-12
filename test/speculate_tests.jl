@testmodule DraftRef begin
    export host_weight, host_draft_hidden
    using AnviLLM, GGUFForge, KernelAbstractions
    include(joinpath(pkgdir(AnviLLM), "test", "draft_ref.jl"))
end

@testitem "qwen35 draft head: hidden state and logits equal a Float64 host computation (real GGUF)" tags = [:real_model] setup = [DraftRef, Dev] begin
    using AnviLLM, GGUFForge, Random

    path = joinpath(MODELS, "mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf")
    f = read_gguf(path)
    head = load_draft_head(f, DevArray)
    n = head.model.nembd
    rng = MersenneTwister(11)
    tokens = [107, 9001, 54321]
    hin = randn(rng, Float32, n, 3)
    ref = host_draft_hidden(f, head, tokens, Float64.(hin))

    # One token at a time, with a Float32 cache: the matvec path.
    ds = DraftState(head, DevArray; nctx = 64, cache_k = F32Format(), cache_v = F32Format(), chunk = 8)
    for t in 1:3
        draft_step!(ds, head, DevArray(hin[:, t]), t - 1; token = tokens[t])
    end
    hidden = Array(view(ds.st.h, 1:n))
    @test maximum(abs, hidden .- ref) <= 1.0e-5 * maximum(abs, ref)
    logits = Array(ds.st.logits)
    rows = [argmax(logits); 1; 1000; 50_000; 200_000]
    @test logits[rows] ≈ host_weight(head.model.output.w, rows .- 1)' * ref rtol = 1.0e-5

    # The three rows at once: the matrix-product path rounds to Float16.
    draft_rows!(ds, head, tokens, DevArray(hin), 0)
    @test maximum(abs, Array(AnviLLM.last_hidden(ds, head, 3)) .- ref) <= 1.0e-2 * maximum(abs, ref)
    @test argmax(Array(ds.st.logits)) == argmax(logits)

    @test_throws "outside the vocabulary" draft_step!(ds, head, DevArray(hin[:, 1]), 5; token = head.model.embed.M + 5)
    @test_throws "nextn_predict_layers = 0" load_draft_head(read_gguf(joinpath(MODELS, "Qwen3.8-27B-pi-Q4_K_M.gguf")), DevArray)
    release!(ds)
    release!(head)
end

@testitem "qwen35 speculative decoding equals decoding without drafts (real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge

    models = MODELS
    fm = read_gguf(joinpath(models, "Qwen3.8-27B-pi-Q4_K_M.gguf"))
    m = load_model(fm, DevArray; nctx = 2048)
    head = load_draft_head(read_gguf(joinpath(models, "mtp", "mtp-Qwen3.8-27B-pi-Q8_0.gguf")), DevArray, m)
    tok = GGUFTokenizer(fm)
    chat(u) = "<|im_start|>user\n$u<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompts = [
        "Write a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.",
        "List the planets of the solar system in order from the sun, with one fact about each.",
    ]
    st = ModelState(m, DevArray; nctx = 2048, chunk = 64)
    ds = DraftState(head, DevArray; nctx = 2048, chunk = 64)
    ref_st = ModelState(m, DevArray; nctx = 2048, chunk = 64)

    function plain(prompt, n)
        reset!(ref_st)
        prefill!(ref_st, m, prompt, 0)
        greedy!(ref_st)
        out = [Int(only(Array(ref_st.row)))]
        while length(out) < n
            forward!(ref_st, m, length(prompt) + length(out) - 1)
            greedy!(ref_st)
            push!(out, Int(only(Array(ref_st.row))))
        end
        return out
    end

    # A few positions' logits at once: the last block is also `st.logits`, and each position's
    # logits choose the token that a prefill ending there chooses.
    let toks = tokenize(tok, chat(first(prompts)); parse_special = true)[1:3], V = m.output.w.M
        logits = devzeros(Float32, 3V)
        reset!(st)
        prefill!(st, m, toks, 0; logits)
        host = Array(logits)
        @test host[(2V + 1):(3V)] == Array(st.logits)
        for j in 1:3
            reset!(ref_st)
            prefill!(ref_st, m, toks[1:j], 0)
            @test argmax(host[((j - 1) * V + 1):(j * V)]) == argmax(Array(ref_st.logits))
        end
    end

    for text in prompts
        prompt = tokenize(tok, chat(text); parse_special = true)
        expected = plain(prompt, 120)
        for nmax in (0, 1, 2, 3, 6)
            sp = Speculator(m, head, st, ds; nmax)
            out = generate!(sp, prompt, 120)
            @test out == expected
            0 < nmax <= 3 && @test sp.accepted > 0.75 * sp.drafted
            release!(sp)
        end
    end
    @test_throws "do not fit the state's chunk" Speculator(m, head, st, ds; nmax = 64)
    # The model's device memory must be free for the next test item in this worker: the
    # next model does not fit beside it, and a pool allocation that fails for lack of memory
    # corrupts HIP's runtime heap on ROCm 7.1 (ROCr warns "Can't find memory handle", the
    # process aborts at exit) unless HIP's memory-pool VM heap is off.
    foreach(release!, (st, ds, ref_st))
    release!(head)
    release!(m)
end

@testitem "qwen35 speculative decoding over FP8 caches equals decoding without drafts (real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge

    models = MODELS
    fm = read_gguf(joinpath(models, "Qwen3.8-27B-pi-Q4_K_M.gguf"))
    m = load_model(fm, DevArray; nctx = 2048, cache_k = F8E4M3Format(), cache_v = F8E4M3Format())
    head = load_draft_head(read_gguf(joinpath(models, "mtp", "mtp-Qwen3.8-27B-pi-Q8_0.gguf")), DevArray, m)
    tok = GGUFTokenizer(fm)
    chat(u) = "<|im_start|>user\n$u<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompt = tokenize(tok, chat("List the planets of the solar system in order from the sun, with one fact about each."); parse_special = true)
    caches = (cache_k = F8E4M3Format(), cache_v = F8E4M3Format())
    st = ModelState(m, DevArray; nctx = 2048, chunk = 64, caches...)
    ds = DraftState(head, DevArray; nctx = 2048, chunk = 64, caches...)
    ref_st = ModelState(m, DevArray; nctx = 2048, chunk = 64, caches...)

    prefill!(ref_st, m, prompt, 0)
    greedy!(ref_st)
    expected = [Int(only(Array(ref_st.row)))]
    while length(expected) < 80
        forward!(ref_st, m, length(prompt) + length(expected) - 1)
        greedy!(ref_st)
        push!(expected, Int(only(Array(ref_st.row))))
    end
    for nmax in (0, 2, 6)
        sp = Speculator(m, head, st, ds; nmax)
        @test generate!(sp, prompt, 80) == expected
        0 < nmax <= 3 && @test sp.accepted > 0.5 * sp.drafted
        release!(sp)
    end
    foreach(release!, (st, ds, ref_st))
    release!(head)
    release!(m)
end

@testitem "qwen35 speculative decoding with a draft vocabulary: greedy equals decoding without drafts, sampled drafts follow the vocabulary's distribution (real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge, Random

    fm = read_gguf(joinpath(MODELS, "Qwen3.8-27B-pi-Q4_K_M.gguf"))
    m = load_model(fm, DevArray; nctx = 2048)
    fh = read_gguf(joinpath(MODELS, "mtp", "mtp-Qwen3.8-27B-pi-Q8_0.gguf"))
    V = m.output.w.M
    # The 32768 tokens most frequent in coding transcripts (bench/remeasure/draft_vocab.jl).
    common = read_draft_vocab(joinpath(MODELS, "mtp", "mtp-Qwen3.8-27B-pi-Q8_0.vocab32768.txt"))
    @test length(common) == 32768
    @test_throws "is empty" load_draft_head(fh, DevArray, m; vocab = Int[])
    @test_throws "repeats a token id" load_draft_head(fh, DevArray, m; vocab = [1, 2, 1])
    @test_throws "outside the vocabulary 0:$(V - 1)" load_draft_head(fh, DevArray, m; vocab = [0, V])

    tok = GGUFTokenizer(fm)
    chat(u) = "<|im_start|>user\n$u<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompt = tokenize(tok, chat("Write a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works."); parse_special = true)
    st = ModelState(m, DevArray; nctx = 2048, chunk = 64)
    ref_st = ModelState(m, DevArray; nctx = 2048, chunk = 64)
    reset!(ref_st)
    prefill!(ref_st, m, prompt, 0)
    greedy!(ref_st)
    expected = [Int(only(Array(ref_st.row)))]
    while length(expected) < 120
        forward!(ref_st, m, length(prompt) + length(expected) - 1)
        greedy!(ref_st)
        push!(expected, Int(only(Array(ref_st.row))))
    end

    full = load_draft_head(fh, DevArray, m)
    fds = DraftState(full, DevArray; nctx = 64, chunk = 8)
    rng = MersenneTwister(5)
    hin = DevArray(randn(rng, Float32, m.nembd))
    lf = Array(draft_step!(fds, full, hin, 0; token = 107))
    foreach(release!, (fds, full))
    # The second vocabulary leaves out tokens of the reply, which then are never proposed.
    for vocab in (common, common[1:512])
        head = load_draft_head(fh, DevArray, m; vocab)
        @test head.model.output.w.M == length(vocab)
        inside = falses(V)
        inside[vocab .+ 1] .= true
        ds = DraftState(head, DevArray; nctx = 2048, chunk = 64)
        # Each token's logit is the full head's; the others are -Inf.
        l = Array(draft_step!(ds, head, hin, 0; token = 107))
        @test l[inside] ≈ lf[inside] rtol = 1.0e-5
        @test all(==(-Inf32), l[.!inside])
        @test l[sort(vocab) .+ 1] == Array(ds.st.logits)
        vocab === common || @test count(t -> !inside[t + 1], expected) > 10
        for nmax in (1, 3)
            sp = Speculator(m, head, st, ds; nmax)
            @test generate!(sp, prompt, 120) == expected
            vocab === common && @test sp.accepted > 0.75 * sp.drafted
            release!(sp)
        end

        # Sampled: each proposal's distribution is the head's over the vocabulary, zero elsewhere,
        # and the proposals are draws from it.
        T = 0.7f0
        sp = Speculator(m, head, st, ds; nmax = 3, sampling = SamplingParams(temperature = T, top_k = 0, top_p = 1, min_p = 0), seed = 3)
        AnviLLM.start!(sp, prompt)
        for _ in 1:20
            AnviLLM.cycle!(sp)
            q = Array(sp.rejection.q)
            for i in 1:3
                qi = q[((i - 1) * V + 1):(i * V)]
                @test iszero(sum(qi[.!inside]))
                @test sum(Float64, qi) ≈ 1 rtol = 1.0e-4
            end
            @test all(d -> inside[d + 1], Array(sp.drafts)[1:3])
            # The last proposal's logits are still the head's.
            lh = Float64.(Array(ds.logits))
            w = exp.((lh .- maximum(lh)) ./ T)
            @test q[(2V + 1):(3V)] ≈ w ./ sum(w) rtol = 1.0e-4 atol = 1.0e-7
        end
        release!(sp)
        release!(ds)
        release!(head)
    end
    foreach(release!, (st, ref_st))
    release!(m)
end

@testitem "qwen35moe speculative decoding with the model's own block equals decoding without drafts (real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge

    f = read_gguf(joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf"))
    m = load_model(f, DevArray; nctx = 2048)
    @test_throws "shared = true needs the target model" load_draft_head(f, DevArray; shared = true)
    # The file is the model's own: the head takes its embedding and output from the model.
    head = load_draft_head(f, DevArray, m; shared = true)
    @test head.model.embed === m.embed && head.model.output.w === m.output.w
    @test head.model.kinds[1][1][2].block isa Parallel
    tok = GGUFTokenizer(f)
    chat(u) = "<|im_start|>user\n$u<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompts = [
        "Write a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.",
        "List the planets of the solar system in order from the sun, with one fact about each.",
    ]
    st = ModelState(m, DevArray; nctx = 2048, chunk = 64)
    ds = DraftState(head, DevArray; nctx = 2048, chunk = 64)
    ref_st = ModelState(m, DevArray; nctx = 2048, chunk = 64)
    function plain(prompt, n)
        reset!(ref_st)
        prefill!(ref_st, m, prompt, 0)
        greedy!(ref_st)
        out = [Int(only(Array(ref_st.row)))]
        while length(out) < n
            forward!(ref_st, m, length(prompt) + length(out) - 1)
            greedy!(ref_st)
            push!(out, Int(only(Array(ref_st.row))))
        end
        return out
    end
    for text in prompts
        prompt = tokenize(tok, chat(text); parse_special = true)
        expected = plain(prompt, 120)
        for nmax in (0, 1, 2, 3)
            sp = Speculator(m, head, st, ds; nmax)
            @test generate!(sp, prompt, 120) == expected
            # One draft is kept 72-83% of the time on these prompts (llama.cpp's draft-mtp: 54
            # of 65 on the first, as here); a draft chained on a draft rarely is.
            nmax == 1 && @test sp.accepted > 0.7 * sp.drafted
            release!(sp)
        end
    end
    foreach(release!, (st, ds, ref_st))
    release!(head)
    release!(m)
end

@testitem "matvec_cols! gives each column the product matvec! gives it (float rounding), every format" setup = [Dev] begin
    using AnviLLM, Random

    # Offsets of each format's f16 scale fields within a block, overwritten with finite values.
    f16_fields = Dict(:Q4_K => (0, 2), :Q5_K => (0, 2), :Q6_K => (208,), :Q4_0 => (0,), :Q8_0 => (0,))
    rng = MersenneTwister(77)
    bf16 = Symbol("Core.BFloat16")
    for dtype in (:Q4_K, :Q5_K, :Q6_K, :Q4_0, :Q8_0, :Float32, bf16), trial in 1:6
        fmt = quant_format(dtype)
        be = block_elems(fmt)
        bb = block_bytes(fmt)
        K = be * rand(rng, 1:(be == 256 ? 40 : 200))
        # Few rows split each row's chunks among segments; many fill the device.
        M = rand(rng, (7, 64, 300, 5000))
        nb = M * (K ÷ be)
        raw = rand(rng, UInt8, nb * bb)
        if dtype === :Float32
            raw = collect(reinterpret(UInt8, randn(rng, Float32, nb * be)))
        elseif dtype === bf16
            raw = collect(reinterpret(UInt8, map(v -> UInt16(reinterpret(UInt32, v) >> 16), randn(rng, Float32, nb * be))))
        else
            for b in 0:(nb - 1), off in f16_fields[dtype]
                h = reinterpret(UInt16, Float16(0.5 + 0.5 * rand(rng)))
                raw[b * bb + off + 1] = h % UInt8
                raw[b * bb + off + 2] = (h >> 8) % UInt8
            end
        end
        w = QWeight(DevArray(collect(reinterpret(AnviLLM.weight_eltype(fmt), raw))), fmt, K, M)
        ids = DevArray(Int32[0])
        for T in 1:AnviLLM.COLS_MAX
            x = DevArray(randn(rng, Float32, T * K))
            ldy, yoff = M + 5, 3
            y = devzeros(Float32, (T - 1) * ldy + yoff + M)
            matvec_cols!(y, w, x, T; ldy, yoff)
            for t in 1:T
                one = devzeros(Float32, M)
                AnviLLM.matvec!(one, w, view(x, ((t - 1) * K + 1):(t * K)), ids)
                got, ref = Array(view(y, ((t - 1) * ldy + yoff + 1):((t - 1) * ldy + yoff + M))), Array(one)
                @test maximum(abs, got .- ref) <= 2.0e-6 * maximum(abs, ref)
            end
        end
    end
    w = QWeight(devzeros(UInt8, 144), Q4KFormat(), 256, 1)
    @test_throws "columns are not in" matvec_cols!(devzeros(Float32, 40), w, devzeros(Float32, 256 * 9), 9)
    @test_throws "y has" matvec_cols!(devzeros(Float32, 1), w, devzeros(Float32, 512), 2)
end

@testitem "load_draft_head frees every array it allocated before it failed (real GGUF)" tags = [:real_model] setup = [Dev] skip = !isfile(joinpath(get(ENV, "ANVILLM_TEST_MODELS", "/home/el_oso/Documents/claude/ornith15/models"), "mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf")) begin
    using AnviLLM, GGUFForge

    f = read_gguf(joinpath(MODELS, "mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf"))
    calls = Ref(0)
    limit = Ref(typemax(Int))
    held = Any[]
    function to_device(x)
        (calls[] += 1) > limit[] && error("allocation refused")
        a = DevArray(x)
        push!(held, a)
        return a
    end
    isfreed(a) = try
        a.buf[]
        false
    catch
        true
    end
    free() = (devsync(); AnviLLM.reclaim_device_memory!(DEV_BACKEND); AnviLLM.free_device_memory(DEV_BACKEND))
    GC.gc(true)
    before = isnothing(AnviLLM.free_device_memory(DEV_BACKEND)) ? nothing : free()
    head = load_draft_head(f, to_device)
    weights = isnothing(before) ? nothing : before - free()
    release!(head)
    # Only the last allocation is refused, after the weights are on the device.
    limit[] = calls[] - 1
    calls[] = 0
    empty!(held)
    GC.gc(true)
    before = isnothing(weights) ? nothing : free()
    for _ in 1:2
        calls[] = 0
        @test_throws "allocation refused" load_draft_head(f, to_device)
    end
    isnothing(before) || @test before - free() < weights ÷ 2
    small = filter(a -> length(a) > 0, held)
    @test !isempty(small)
    DevArray === Array || @test all(isfreed, small)
end

@testitem "qwen35 speculative decoding with lookup drafts equals decoding without drafts (real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge

    models = MODELS
    fm = read_gguf(joinpath(models, "Qwen3.8-27B-pi-Q4_K_M.gguf"))
    m = load_model(fm, DevArray; nctx = 2048)
    head = load_draft_head(read_gguf(joinpath(models, "mtp", "mtp-Qwen3.8-27B-pi-Q8_0.gguf")), DevArray, m)
    tok = GGUFTokenizer(fm)
    chat(u) = "<|im_start|>user\n$u<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    # A reply that quotes the prompt, so that the lookup has drafts to make.
    text = "Repeat this sentence three times, exactly: the quick brown fox jumps over the lazy dog near the river bank."
    prompt = tokenize(tok, chat(text); parse_special = true)
    st = ModelState(m, DevArray; nctx = 2048, chunk = 64)
    ds = DraftState(head, DevArray; nctx = 2048, chunk = 64)
    ref_st = ModelState(m, DevArray; nctx = 2048, chunk = 64)

    prefill!(ref_st, m, prompt, 0)
    greedy!(ref_st)
    expected = [Int(only(Array(ref_st.row)))]
    while length(expected) < 80
        forward!(ref_st, m, length(prompt) + length(expected) - 1)
        greedy!(ref_st)
        push!(expected, Int(only(Array(ref_st.row))))
    end
    for types in (["ngram-simple"], ["ngram-map-k"], ["ngram-map-k4v"], ["ngram-mod"], ["ngram-cache"], ["ngram-simple", "ngram-mod"])
        lookup = Lookup(types; spec_ngram_simple_size_n = 3, spec_ngram_simple_size_m = 6, spec_ngram_map_k_size_n = 3, spec_ngram_map_k_size_m = 6, spec_ngram_map_k4v_size_n = 3, spec_ngram_map_k4v_size_m = 6, spec_ngram_mod_n_match = 3, spec_ngram_mod_n_min = 2, spec_ngram_mod_n_max = 6)
        sp = Speculator(m, head, st, ds; nmax = 6, mtp_max = 2, lookup)
        @test generate!(sp, prompt, 80) == expected
        @test sp.lookup_drafted > 0
        release!(sp)
    end
    foreach(release!, (st, ds, ref_st))
    release!(head)
    release!(m)
end
