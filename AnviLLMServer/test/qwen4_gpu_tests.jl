@testitem "qwen4exp's greedy tokens and log probabilities follow llama.cpp's (Qwen4-35B-A3B Q4_K_M, real GGUF)" tags = [:real_model] begin
    using AnviLLM, AnviLLMServer, GGUFForge, AMDGPU, JSON

    path = "/home/el_oso/Documents/claude/ornith15/models/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
    if !isfile(path)
        @info "skipping the qwen4exp model test: $path not found"
        return
    end
    f = AnviLLM.read_split_gguf(path)
    tok = AnviLLM.GGUFTokenizer(f)
    nctx = 4096
    m = load_model(f, ROCArray; nctx)
    @test m.streams == 4
    template = AnviLLMServer.ChatTemplate(f.metadata["tokenizer.chat_template"])
    refs = Dict{String, Any}()
    for name in ("plain", "tool")
        lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "qwen4", "ref_$name.txt")))
        refs[name] = [(hex2bytes(split(l, '\t')[1]), parse(Float64, split(l, '\t')[2])) for l in lines]
    end
    # llama.cpp's own backends (GPU and CPU) differ from each other by up to 0.4 in the log probability of a
    # generated token and, after some tens of tokens, take different greedy paths at near ties; the
    # references here are the GPU's, and the tolerances those differences.
    for (name, nsame, tol) in (("plain", 35, 0.3), ("tool", 38, 0.05))
        req = JSON.parsefile(joinpath(@__DIR__, "qwen4", "req_$name.json"))
        ctx = AnviLLMServer.template_context(req; content_format = AnviLLMServer.content_format(template))
        ids = tokenize(tok, AnviLLMServer.render(template, ctx); parse_special = true)
        st = ModelState(m, ROCArray; nctx)
        for (p, t) in enumerate(ids)
            forward!(st, m, t, p - 1)
        end
        pos = length(ids)
        for i in 1:nsame
            lg = Float64.(Array(st.logits))
            mx = maximum(lg)
            lp = lg .- (mx + log(sum(exp.(lg .- mx))))
            next = argmax(lg) - 1
            bytes, ref_lp = refs[name][i]
            @test codeunits(detokenize(tok, Int32[next]; special = true)) == bytes
            @test abs(lp[next + 1] - ref_lp) < tol
            forward!(st, m, Int32(next), pos)
            pos += 1
        end
        release!(st)
    end
    # Prompt chunks leave the logits forward! gives: a short prompt, a long one through the dense kernels, and one past the
    # point where QSA chooses cells (the first 2600 tokens of DESIGN.md).
    req = JSON.parsefile(joinpath(@__DIR__, "qwen4", "req_plain.json"))
    ctx = AnviLLMServer.template_context(req; content_format = AnviLLMServer.content_format(template))
    short = tokenize(tok, AnviLLMServer.render(template, ctx); parse_special = true)
    toks = tokenize(tok, read(joinpath(@__DIR__, "..", "..", "DESIGN.md"), String))[1:2600]
    for prompt in (short, toks)
        st = ModelState(m, ROCArray; nctx, chunk = 512)
        ref = ModelState(m, ROCArray; nctx)
        for (p, t) in enumerate(prompt)
            forward!(ref, m, t, p - 1)
        end
        got = Float64.(Array(prefill!(st, m, prompt)))
        want = Float64.(Array(ref.logits))
        top = partialsortperm(want, 1:20; rev = true)
        @test argmax(got) == argmax(want)
        @test maximum(abs.(got[top] .- want[top])) < 0.5
        release!(st)
        release!(ref)
    end
    release!(m)
end

@testitem "qwen4exp's Unsloth file runs with the draft head it holds, and its greedy tokens follow llama.cpp's" tags = [:real_model] begin
    using AnviLLM, AnviLLMServer, GGUFForge, AMDGPU, JSON

    path = "/home/el_oso/Documents/claude/ornith15/models/qwen4-unsloth/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    if !isfile(path)
        @info "skipping the Unsloth qwen4exp model test: $path not found"
        return
    end
    f = AnviLLM.read_split_gguf(path)
    @test AnviLLMServer.has_draft_block(f)
    tok = AnviLLM.GGUFTokenizer(f)
    nctx = 1024
    m = load_model(f, ROCArray; nctx)
    template = AnviLLMServer.ChatTemplate(f.metadata["tokenizer.chat_template"])
    lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "qwen4", "ref_unsloth_plain.txt")))
    ref = [(hex2bytes(split(l, '\t')[1]), parse(Float64, split(l, '\t')[2])) for l in lines]
    req = JSON.parsefile(joinpath(@__DIR__, "qwen4", "req_plain.json"))
    ctx = AnviLLMServer.template_context(req; content_format = AnviLLMServer.content_format(template))
    ids = tokenize(tok, AnviLLMServer.render(template, ctx); parse_special = true)
    st = ModelState(m, ROCArray; nctx, chunk = 64)
    for (p, t) in enumerate(ids)
        forward!(st, m, t, p - 1)
    end
    plain = Int[]
    for i in 1:35
        lg = Float64.(Array(st.logits))
        mx = maximum(lg)
        lp = lg .- (mx + log(sum(exp.(lg .- mx))))
        next = argmax(lg) - 1
        @test codeunits(detokenize(tok, Int32[next]; special = true)) == ref[i][1]
        @test abs(lp[next + 1] - ref[i][2]) < 0.3
        push!(plain, next)
        forward!(st, m, Int32(next), length(ids) + i - 1)
    end

    # The head the file holds drafts for the target, which checks every token: the result is plain decoding's.
    head = AnviLLM.load_draft_head(f, ROCArray, m; shared = true)
    ds = AnviLLM.DraftState(head, ROCArray; nctx, chunk = 64)
    sp = AnviLLM.Speculator(m, head, st, ds; nmax = 3)
    @test generate!(sp, ids, 35) == plain
    @test sp.accepted > 0
    foreach(release!, (sp, ds, head, st, m))
end
