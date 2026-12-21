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

@testitem "lookup-only speculation on a synthetic muse-glimmer with window 64 and a context past the ring, with rejections, equals plain decoding" setup = [Dev] begin
    using AnviLLM, GGUFForge

    m = load_model(first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer")))), DevArray; warm = false, nctx = 256)
    prompt = repeat(Int.(mod.(7 .* (1:9) .+ 3, 200)), 12)
    ntokens = 120    # the prompt and the output pass the ring's 64 + 8 - 1 positions

    ref = ModelState(m, DevArray; nctx = 256, chunk = 8)
    prefill!(ref, m, prompt)
    want = Int[]
    for p in length(prompt):(length(prompt) + ntokens - 1)
        greedy!(ref)
        t = Int(only(Array(ref.row)))
        push!(want, t)
        forward!(ref, m, Int32(t), p)
    end

    st = ModelState(m, DevArray; nctx = 256, chunk = 8)
    @test_throws "exceeds the state's chunk of 8" AnviLLM.enable_trail!(st, 9)
    lookup = AnviLLM.Lookup(["ngram-simple"]; spec_ngram_simple_size_n = 2, spec_ngram_simple_size_m = 7)
    sp = Speculator(m, st; nmax = 7, lookup)
    got = generate!(sp, prompt, ntokens)
    @test got == want
    @test sp.drafted > sp.accepted   # at least one cycle rejected a proposal
    foreach(release!, (ref, st, sp, m))
end
