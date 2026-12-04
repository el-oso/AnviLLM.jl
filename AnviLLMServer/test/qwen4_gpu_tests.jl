@testitem "qwen4exp's greedy tokens and log probabilities follow llama.cpp's (Qwen4-35B-A3B Q4_K_M, real GGUF)" begin
    using AnviLLM, AnviLLMServer, GGUFForge, AMDGPU, JSON

    path = "/home/el_oso/Documents/claude/ornith15/models/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
    if !isfile(path)
        @info "skipping the qwen4exp model test: $path not found"
        return
    end
    f = AnviLLM.read_split_gguf(path)
    tok = AnviLLM.GGUFTokenizer(f)
    nctx = 2048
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
    release!(m)
end
