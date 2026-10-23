@testmodule DraftRef begin
    export host_weight, host_draft_hidden
    using AnviLLM, GGUFForge, AMDGPU
    include(joinpath(pkgdir(AnviLLM), "test", "draft_ref.jl"))
end

@testitem "qwen35 draft head: hidden state and logits equal a Float64 host computation (real GGUF)" setup = [DraftRef] begin
    using AnviLLM, GGUFForge, AMDGPU, Random

    path = "/home/el_oso/Documents/claude/ornith15/models/mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf"
    f = read_gguf(path)
    head = load_draft_head(f, ROCArray)
    n = head.model.nembd
    rng = MersenneTwister(11)
    tokens = [107, 9001, 54321]
    hin = randn(rng, Float32, n, 3)
    ref = host_draft_hidden(f, head, tokens, Float64.(hin))

    # One token at a time, with a Float32 cache: the matvec path.
    ds = DraftState(head, ROCArray; nctx = 64, kv_eltype = Float32, chunk = 8)
    for t in 1:3
        draft_step!(ds, head, ROCArray(hin[:, t]), t - 1; token = tokens[t])
    end
    hidden = Array(view(ds.st.h, 1:n))
    @test maximum(abs, hidden .- ref) <= 1.0e-5 * maximum(abs, ref)
    logits = Array(ds.st.logits)
    rows = [argmax(logits); 1; 1000; 50_000; 200_000]
    @test logits[rows] ≈ host_weight(head.model.output.w, rows .- 1)' * ref rtol = 1.0e-5

    # The three rows at once: the matrix-product path rounds to Float16.
    draft_rows!(ds, head, tokens, ROCArray(hin), 0)
    @test maximum(abs, Array(AnviLLM.last_hidden(ds, head, 3)) .- ref) <= 1.0e-2 * maximum(abs, ref)
    @test argmax(Array(ds.st.logits)) == argmax(logits)

    @test_throws "outside the vocabulary" draft_step!(ds, head, ROCArray(hin[:, 1]), 5; token = head.model.embed.M + 5)
    @test_throws "nextn_predict_layers = 0" load_draft_head(read_gguf("/home/el_oso/Documents/claude/ornith15/models/Qwen3.8-27B-pi-Q4_K_M.gguf"), ROCArray)
    release!(ds)
    release!(head)
end

@testitem "qwen35 speculative decoding equals decoding without drafts (real GGUF)" begin
    using AnviLLM, GGUFForge, AMDGPU

    models = "/home/el_oso/Documents/claude/ornith15/models"
    fm = read_gguf(joinpath(models, "Qwen3.8-27B-pi-Q4_K_M.gguf"))
    m = load_model(fm, ROCArray; nctx = 2048)
    head = load_draft_head(read_gguf(joinpath(models, "mtp", "mtp-Qwen3.8-27B-pi-Q8_0.gguf")), ROCArray, m)
    tok = GGUFTokenizer(fm)
    chat(u) = "<|im_start|>user\n$u<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompts = [
        "Write a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.",
        "List the planets of the solar system in order from the sun, with one fact about each.",
    ]
    st = ModelState(m, ROCArray; nctx = 2048, chunk = 64)
    ds = DraftState(head, ROCArray; nctx = 2048, chunk = 64)
    ref_st = ModelState(m, ROCArray; nctx = 2048, chunk = 64)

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
        logits = AMDGPU.zeros(Float32, 3V)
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

@testitem "qwen35moe speculative decoding with the model's own block equals decoding without drafts (real GGUF)" begin
    using AnviLLM, GGUFForge, AMDGPU

    f = read_gguf("/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf")
    m = load_model(f, ROCArray; nctx = 2048)
    @test_throws "shared = true needs the target model" load_draft_head(f, ROCArray; shared = true)
    # The file is the model's own: the head takes its embedding and output from the model.
    head = load_draft_head(f, ROCArray, m; shared = true)
    @test head.model.embed === m.embed && head.model.output.w === m.output.w
    @test head.model.kinds[1][1][2].block isa Parallel
    tok = GGUFTokenizer(f)
    chat(u) = "<|im_start|>user\n$u<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompts = [
        "Write a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.",
        "List the planets of the solar system in order from the sun, with one fact about each.",
    ]
    st = ModelState(m, ROCArray; nctx = 2048, chunk = 64)
    ds = DraftState(head, ROCArray; nctx = 2048, chunk = 64)
    ref_st = ModelState(m, ROCArray; nctx = 2048, chunk = 64)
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

@testitem "matvec_cols! gives each column the product matvec! gives it (float rounding), every format" begin
    using AnviLLM, AMDGPU, Random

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
        w = QWeight(ROCArray(collect(reinterpret(AnviLLM.weight_eltype(fmt), raw))), fmt, K, M)
        ids = ROCArray(Int32[0])
        for T in 1:AnviLLM.COLS_MAX
            x = ROCArray(randn(rng, Float32, T * K))
            ldy, yoff = M + 5, 3
            y = AMDGPU.zeros(Float32, (T - 1) * ldy + yoff + M)
            matvec_cols!(y, w, x, T; ldy, yoff)
            for t in 1:T
                one = AMDGPU.zeros(Float32, M)
                AnviLLM.matvec!(one, w, view(x, ((t - 1) * K + 1):(t * K)), ids)
                got, ref = Array(view(y, ((t - 1) * ldy + yoff + 1):((t - 1) * ldy + yoff + M))), Array(one)
                @test maximum(abs, got .- ref) <= 2.0e-6 * maximum(abs, ref)
            end
        end
    end
    w = QWeight(AMDGPU.zeros(UInt8, 144), Q4KFormat(), 256, 1)
    @test_throws "columns are not in" matvec_cols!(AMDGPU.zeros(Float32, 40), w, AMDGPU.zeros(Float32, 256 * 9), 9)
    @test_throws "y has" matvec_cols!(AMDGPU.zeros(Float32, 1), w, AMDGPU.zeros(Float32, 512), 2)
end
