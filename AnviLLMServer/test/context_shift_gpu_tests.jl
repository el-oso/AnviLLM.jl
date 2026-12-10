@testmodule ShiftModel begin
    export MODEL, QWEN, available, chat_body
    using JSON

    # gemma4 with a 1024-token sliding window: at a context of at most window + chunk - 1 its
    # window layers hold every position, the only configuration llama.cpp can shift for it.
    const MODEL = "/home/el_oso/Documents/claude/ornith15/models/gemma4-v2-Q6_K.gguf"
    const QWEN = "/home/el_oso/Documents/claude/ornith15/models/Qwen3.8-27B-pi-Q4_K_M.gguf"
    available() = isfile(MODEL) && isfile(QWEN)

    function chat_body(; max_tokens, extra...)
        d = Dict{String, Any}(
            "messages" => [Dict("role" => "user", "content" => "Count from 1 to 5000, one number per line, and write nothing else.")],
            "temperature" => 0, "max_tokens" => max_tokens,
        )
        for (k, v) in extra
            d[String(k)] = v
        end
        return JSON.parse(JSON.json(d))
    end
end

@testitem "context shift: engines that cannot shift refuse at startup (real GGUF)" tags = [:real_model] setup = [ShiftModel] begin
    using AnviLLMServer, AMDGPU
    const S = AnviLLMServer

    if !available()
        @info "skipping the context shift refusal test: model files not found"
    else
        # These throw before the weights are loaded.
        @test_throws "context shift is not supported for qwen35" Engine(QWEN; ctx = 4096, context_shift = true)
        @test_throws "multi-section RoPE" Engine(QWEN; ctx = 1024, context_shift = true)
        @test_throws "keep a ring of 1087 positions" Engine(MODEL; ctx = 4096, chunk = 64, context_shift = true)
        @test_throws "keep a ring of 1535 positions" Engine(MODEL; ctx = 2048, context_shift = true)
        @test_throws "keep = -2 must be at least -1" Engine(MODEL; ctx = 1024, keep = -2)
        @test_throws "context shift cannot be used with a draft head" Engine(MODEL; ctx = 1024, draft = MODEL, context_shift = true)
        # A context the window covers is not refused.
        @test isnothing(S.shift_unsupported(S.GGUFForge.read_gguf(MODEL).metadata, 1024, 64))
    end
end

@testitem "context shift: overflow behavior of the engine and the server (gemma4, real GGUF)" tags = [:real_model] setup = [ShiftModel, ShiftSim] begin
    using AnviLLMServer, JSON, AMDGPU, HTTP, Sockets
    const S = AnviLLMServer

    if !available()
        @info "skipping the context shift test: model files not found"
    else
        nctx = 256
        engine = Engine(MODEL; ctx = nctx, chunk = 64, alias = "test-model", context_shift = true)
        try
            ask(b) = complete(engine, b, S.gen_spec(b))
            bos = engine.tokenizer.add_bos
            @test bos # the model's tokenizer adds BOS, which n_keep counts on top of its value

            # Without a shift the reply ends when the state holds nctx - 1 tokens: nctx - n generated.
            engine.context_shift = false
            c = ask(chat_body(max_tokens = 1000))
            @test c.finish == :length && c.completion_tokens == nctx - c.prompt_tokens
            @test length(engine.held) == nctx - 1

            # With it the reply goes on to its own limit, and the state holds what llama.cpp's would.
            engine.context_shift = true
            for (n_keep, n_discard) in ((nothing, 0), (10, 0), (-1, 0), (4, 50), (500, 0), (0, 1000))
                extra = isnothing(n_keep) ? (; n_discard) : (; n_keep, n_discard)
                c = ask(chat_body(; max_tokens = 700, extra...))
                # A reply that goes wrong after a shift can end early with the end-of-generation token. The
                # state then holds every token before it, as at the limit, where the last one is not run.
                sampled = c.completion_tokens + (c.finish == :stop)
                @test sampled > nctx - c.prompt_tokens + 1 && (c.finish == :stop || c.completion_tokens == 700)
                want, shifts = simulate_shifts(c.prompt_tokens, nctx, sampled, something(n_keep, 0), n_discard, bos)
                @test length(engine.held) == want
                @test shifts > 0
                # Every snapshot is of a prefix of the tokens held.
                @test all(s -> s.pos <= length(engine.held), engine.saved)
            end

            # The tokens kept from the start of the prompt stay where they were, whatever the shift moved.
            ask(chat_body(max_tokens = 1))
            prompt_head = copy(engine.held[1:20])
            ask(chat_body(; max_tokens = 700, n_keep = 12))
            @test engine.held[1:13] == prompt_head[1:13] # 12 tokens and the BOS

            # n_keep and n_discard do nothing when the context does not shift.
            engine.context_shift = false
            c = ask(chat_body(max_tokens = 1000, n_keep = 5, n_discard = 3))
            @test c.finish == :length && c.completion_tokens == nctx - c.prompt_tokens && length(engine.held) == nctx - 1
            engine.context_shift = true

            # The server's default `keep` applies when a request has no n_keep.
            engine.keep = 12
            c = ask(chat_body(; max_tokens = 700))
            want, shifts = simulate_shifts(c.prompt_tokens, nctx, c.completion_tokens + (c.finish == :stop), 12, 0, bos)
            @test shifts > 0 && length(engine.held) == want
            engine.keep = 0

            # A reply cancelled after a shift leaves the state at a snapshot of a prefix of what it holds,
            # and the same request then gives the reply an uncancelled one gives.
            ref = ask(chat_body(; max_tokens = 400))
            ntext = Ref(0)
            cancel(reply) = (ntext[] += 1; ntext[] > 330 && throw(S.Cancelled()))
            @test_throws S.Cancelled complete(engine, chat_body(; max_tokens = 400), S.gen_spec(chat_body(; max_tokens = 400)); on_reply = cancel)
            @test all(s -> s.pos <= length(engine.held), engine.saved)
            again = ask(chat_body(; max_tokens = 400))
            @test again.completion_tokens == ref.completion_tokens && again.reply.content == ref.reply.content

            # A prompt of nctx tokens or more is refused whether or not the context shifts, as in llama.cpp.
            long = chat_body(; max_tokens = 5)
            long["messages"][1]["content"] = "word "^400
            for on in (true, false)
                engine.context_shift = on
                err = try
                    ask(long)
                    nothing
                catch e
                    e
                end
                @test err isa S.ApiError && err.status == 400 && err.type == "exceed_context_size_error"
                @test occursin("exceeds the available context size (256 tokens), try increasing it", err.message)
                @test Dict(err.extra)["n_ctx"] == nctx && Dict(err.extra)["n_prompt_tokens"] >= nctx
            end
            engine.context_shift = true

            # Through the HTTP server.
            port = let l = Sockets.listen(IPv4("127.0.0.1"), 0)
                p = Int(getsockname(l)[2])
                close(l)
                p
            end
            url = "http://127.0.0.1:$port"
            server = AnviLLMServer.serve(engine; port)
            try
                headers = ["Content-Type" => "application/json"]
                post(endpoint, body) = (r = HTTP.post(url * endpoint, headers, JSON.json(body); status_exception = false); (r.status, JSON.parse(String(r.body))))
                props = JSON.parse(String(HTTP.get(url * "/props").body))["default_generation_settings"]
                @test iszero(props["params"]["n_keep"]) && iszero(props["params"]["n_discard"]) && props["n_ctx"] == nctx
                status, j = post("/v1/chat/completions", chat_body(; max_tokens = 600, n_keep = 8, n_discard = 40))
                @test status == 200 && j["choices"][1]["finish_reason"] in ("length", "stop") && j["usage"]["completion_tokens"] > nctx - j["usage"]["prompt_tokens"]
                @test j["usage"]["prompt_tokens"] + j["usage"]["completion_tokens"] > nctx
                # /v1/messages passes n_keep and n_discard on as well.
                ask(chat_body(max_tokens = 1))
                prompt_head = copy(engine.held[1:12])
                text = chat_body(max_tokens = 1)["messages"][1]["content"]
                status, j = post("/v1/messages", Dict("max_tokens" => 600, "temperature" => 0, "n_keep" => 8, "n_discard" => 40, "messages" => [Dict("role" => "user", "content" => text)]))
                @test status == 200 && j["usage"]["input_tokens"] + j["usage"]["output_tokens"] > nctx
                @test engine.held[1:9] == prompt_head[1:9] # 8 tokens and the BOS stay where they were
                status, j = post("/v1/chat/completions", chat_body(; max_tokens = 5, n_keep = -2))
                @test status == 400 && occursin("'n_keep' must be at least -1", j["error"]["message"])
                status, j = post("/v1/chat/completions", chat_body(; max_tokens = 5, n_discard = 1.5))
                @test status == 400 && occursin("'n_discard' must be an integer", j["error"]["message"])
                status, j = post("/v1/chat/completions", long)
                @test status == 400 && j["error"]["type"] == "exceed_context_size_error" && j["error"]["n_ctx"] == nctx && j["error"]["n_prompt_tokens"] >= nctx
                # Streaming goes through a shift as well.
                body = JSON.json(chat_body(; max_tokens = 500, stream = true))
                text = String(HTTP.post(url * "/v1/chat/completions", headers, body).body)
                datas = [m[1] for m in eachmatch(r"data: (.*)\n\n", text)]
                @test datas[end] == "[DONE]" && JSON.parse(datas[end - 1])["choices"][1]["finish_reason"] in ("length", "stop")
                # Without the shift the same request ends at the context.
                engine.context_shift = false
                status, j = post("/v1/chat/completions", chat_body(; max_tokens = 5000))
                @test status == 200 && j["choices"][1]["finish_reason"] == "length" && j["usage"]["prompt_tokens"] + j["usage"]["completion_tokens"] == nctx
            finally
                close(server)
            end
        finally
            close(engine)
        end
        GC.gc(true)
    end
end

@testitem "context shift: a grammar-constrained reply crosses shifts and still matches (gemma4, real GGUF)" tags = [:real_model] setup = [ShiftModel, ShiftSim] begin
    using AnviLLMServer, AMDGPU
    const S = AnviLLMServer

    if !available()
        @info "skipping the constrained context shift test: model files not found"
    else
        nctx = 256
        engine = Engine(MODEL; ctx = nctx, chunk = 64, alias = "test-model", context_shift = true)
        try
            bos = engine.tokenizer.add_bos
            # The grammar's state is over the reply text, so shifting the cached tokens does not touch it.
            for (grammar, pattern) in (("root ::= [0-9]{400}", r"^[0-9]{400}$"), ("root ::= [a-z]{900} \" \" [a-z]{900}", r"^[a-z]{900} [a-z]{900}$"))
                body = chat_body(; max_tokens = 1000, grammar)
                c = complete(engine, body, S.gen_spec(body))
                @test c.finish == :stop
                @test occursin(pattern, c.reply.content)
                # The reply is longer than the context, so the state shifted at least once.
                @test c.completion_tokens > nctx - c.prompt_tokens + 1
                want, shifts = simulate_shifts(c.prompt_tokens, nctx, c.completion_tokens + 1, 0, 0, bos)
                @test shifts > 0 && length(engine.held) == want
            end
        finally
            close(engine)
        end
    end
end
