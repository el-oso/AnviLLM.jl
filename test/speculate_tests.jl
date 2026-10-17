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

    for text in prompts
        prompt = tokenize(tok, chat(text); parse_special = true)
        expected = plain(prompt, 120)
        for nmax in (0, 1, 2, 3)
            sp = Speculator(m, head, st, ds; nmax)
            out = generate!(sp, prompt, 120)
            @test out == expected
            nmax > 0 && @test sp.accepted > sp.drafted ÷ 2
            release!(sp)
        end
    end
    @test_throws "do not fit the state's chunk" Speculator(m, head, st, ds; nmax = 64)
end
