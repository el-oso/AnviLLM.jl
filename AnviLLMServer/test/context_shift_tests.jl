@testitem "requests: n_keep and n_discard" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    spec = S.gen_spec(JSON.parse("{}"))
    @test isnothing(spec.n_keep) && iszero(spec.n_discard)
    spec = S.gen_spec(JSON.parse("""{"n_keep":-1,"n_discard":7}"""))
    @test spec.n_keep == -1 && spec.n_discard == 7
    @test S.gen_spec(JSON.parse("""{"n_keep":12.0}""")).n_keep == 12
    @test_throws "'n_keep' must be at least -1" S.gen_spec(JSON.parse("""{"n_keep":-2}"""))
    @test_throws "'n_discard' must be at least 0" S.gen_spec(JSON.parse("""{"n_discard":-1}"""))
    @test_throws "'n_keep' must be an integer" S.gen_spec(JSON.parse("""{"n_keep":1.5}"""))
    @test_throws "'n_discard' must be a number" S.gen_spec(JSON.parse("""{"n_discard":"half"}"""))
    @test_throws "'n_keep' must be at most" S.gen_spec(JSON.parse("""{"n_keep":4294967296}"""))

    # The error body of an oversized prompt has llama.cpp's extra fields, in its order.
    plain = S.openai_error(S.bad_request("x"))["error"]
    @test collect(keys(plain)) == ["code", "message", "type"]
    e = S.ApiError(400, "exceed_context_size_error", "m", Pair{String, Any}["n_prompt_tokens" => 9, "n_ctx" => 8])
    @test collect(keys(S.openai_error(e)["error"])) == ["code", "message", "type", "n_prompt_tokens", "n_ctx"]
end

@testitem "context shift: which models can use it" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    for f in AnviLLM.synthetic_ggufs(Val(:qwen35)), ctx in (nothing, 64, 100_000)
        @test occursin("context shift is not supported for qwen35", S.shift_unsupported(f.metadata, ctx, 512))
    end
    for f in AnviLLM.synthetic_ggufs(Val(:qwen35moe))
        @test occursin("not supported for qwen35moe", S.shift_unsupported(f.metadata, nothing, 512))
    end
    # gemma4 and muse-glimmer: the architecture alone does not decide, the context does (window 64 here).
    for arch in (:gemma4, Symbol("muse-glimmer")), f in AnviLLM.synthetic_ggufs(Val(arch))
        @test isnothing(S.shift_unsupported(f.metadata, nothing, 16))
        @test isnothing(S.shift_unsupported(f.metadata, 64 + 16 - 1, 16))
        @test isnothing(S.shift_unsupported(f.metadata, 32, 16))
        msg = S.shift_unsupported(f.metadata, 64 + 16, 16)
        @test occursin("its sliding-window layers keep a ring of 79 positions", msg) && occursin("a context of at most 79 does", msg)
    end
end

@testitem "context shift: command line, override files" begin
    using AnviLLMServer
    const S = AnviLLMServer

    path, o = S.parse_serve_args(["m.gguf", "--context-shift", "--keep", "-1"])
    @test o == Dict(:context_shift => true, :keep => -1)
    path, o = S.parse_serve_args(["--keep=16", "m.gguf", "--no-context-shift"])
    @test o == Dict(:context_shift => false, :keep => 16)
    @test_throws "--keep needs an integer of at least -1" S.parse_serve_args(["m.gguf", "--keep", "-2"])
    @test_throws "--keep needs an integer of at least -1" S.parse_serve_args(["m.gguf", "--keep", "all"])
    @test_throws "--keep needs a value" S.parse_serve_args(["m.gguf", "--keep"])
    @test_throws "--context-shift takes no value" S.parse_serve_args(["m.gguf", "--context-shift=on"])
    @test_throws "--context-shift applies to one model" S.parse_serve_args(["--models-dir", "/models", "--context-shift"])
    @test_throws "--keep applies to one model" S.parse_serve_args(["--models-dir", "/models", "--keep", "4"])

    mktempdir() do dir
        file = joinpath(dir, "m.anvillm.toml")
        write(file, "context_shift = true\nkeep = -1\n")
        @test S.read_override(file) == Dict("context_shift" => true, "keep" => -1)
        write(file, "context_shift = 1\n")
        @test_throws "context_shift must be true or false" S.read_override(file)
        write(file, "keep = -2\n")
        @test_throws "keep must be an integer of at least -1" S.read_override(file)
    end
end

# llama.cpp's context-shift bookkeeping (tools/server/server-context.cpp) as arithmetic: the number
# of tokens its cache holds when a reply of `generated` tokens to a prompt of `n` tokens ends, and
# how many shifts happened.
@testmodule ShiftSim begin
    export simulate_shifts

    function simulate_shifts(n, nctx, generated, n_keep, n_discard, bos)
        held, shifts = n, 0
        keep = min(nctx - 4, (n_keep < 0 ? n : n_keep) + (bos ? 1 : 0))
        for g in 1:(generated - 1) # the last token is sampled but never run
            if held + 1 >= nctx
                left = held - keep
                held -= clamp(iszero(n_discard) ? left ÷ 2 : n_discard, 0, max(0, left - 1))
                shifts += 1
            end
            held += 1
        end
        return held, shifts
    end
end

@testitem "context shift: the bookkeeping reproduces llama-server's measured cache sizes" setup = [ShiftSim] begin
    # llama-server v1.0.0 on gemma4-v2-Q6_K, -c 1024 --context-shift -np 1, a 30-token prompt
    # (BOS included), 1500 tokens generated: the slot's `tokens_cached` after each request.
    for (n_keep, n_discard, cached) in ((0, 0, 1018), (10, 0, 1023), (-1, 0, 537), (4, 100, 929))
        @test first(simulate_shifts(30, 1024, 1500, n_keep, n_discard, true)) == cached
    end
end

@testitem "context shift: /v1/messages forwards n_keep and n_discard" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    body = JSON.parse("""{"max_tokens":10,"n_keep":-1,"n_discard":7,"messages":[{"role":"user","content":"hi"}]}""")
    spec = S.gen_spec(S.anthropic_to_openai(body))
    @test spec.n_keep == -1 && spec.n_discard == 7
    body = JSON.parse("""{"max_tokens":10,"messages":[{"role":"user","content":"hi"}]}""")
    spec = S.gen_spec(S.anthropic_to_openai(body))
    @test isnothing(spec.n_keep) && iszero(spec.n_discard)
    body["n_keep"] = -2
    @test_throws "'n_keep' must be at least -1" S.gen_spec(S.anthropic_to_openai(body))
end

@testitem "context shift: --no-context-shift is accepted with --models-dir" begin
    using AnviLLMServer
    const S = AnviLLMServer

    path, o = S.parse_serve_args(["--models-dir", "/models", "--no-context-shift"])
    @test !haskey(o, :context_shift)
    @test_throws "--context-shift applies to one model" S.parse_serve_args(["--models-dir", "/models", "--context-shift"])
end

@testitem "context shift: router entries need a ctx for a sliding-window model" begin
    using AnviLLMServer, AnviLLM, GGUFForge, TOML
    const S = AnviLLMServer

    f = first(AnviLLM.synthetic_ggufs(Val(:gemma4)))
    mktempdir() do dir
        kvs = Pair{String, Any}[k => v for (k, v) in f.metadata]
        push!(kvs, "tokenizer.chat_template" => "{{ messages }}", "tokenizer.ggml.tokens" => ["t$i" for i in 1:8])
        GGUFForge.write_gguf(joinpath(dir, "g.gguf"), kvs, Pair{String, Any}["blk.0.attn_norm.weight" => ones(Float32, 8)])
        function entry(settings)
            open(io -> TOML.print(io, settings), joinpath(dir, "g.anvillm.toml"), "w")
            return only(S.discover_models(dir; chunk = 16))
        end
        @test isnothing(entry(Dict("context_shift" => false)).error)
        e = entry(Dict("context_shift" => true))
        @test occursin("context_shift needs a ctx in the override file", e.error)
        @test isnothing(entry(Dict("context_shift" => true, "ctx" => 32)).error)
        @test occursin("a context of 100000", entry(Dict("context_shift" => true, "ctx" => 100_000)).error)
    end
end
