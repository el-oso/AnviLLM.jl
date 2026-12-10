@testmodule TokenServer begin
    using AnviLLMServer, AnviLLM, GGUFForge, HTTP, JSON, Sockets
    const S = AnviLLMServer

    const MODELS = "/home/el_oso/Documents/claude/ornith15/models"
    # fixture name => GGUF file; the fixtures are llama.cpp's answers (tokens/generate.jl)
    const GGUFS = ["qwen35" => "Ornith-1.5-9B-Q4_K_M.gguf", "gemma4" => "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"]

    # What the token routes use of an engine: a model's tokenizer and chat template, without its weights.
    struct TokenizerEngine
        tokenizer::AnviLLM.GGUFTokenizer
        template::S.ChatTemplate
        format::Any
        bos::String
        eos::String
        alias::String
        defaults::Dict{String, Any}
    end
    Base.close(::TokenizerEngine) = nothing
    S.model_info(e::TokenizerEngine) = (; alias = e.alias, path = "/m/$(e.alias).gguf", nctx = 4096, template = e.template.source, bos = e.bos, eos = e.eos, cache_types = ("f16", "f16"), speculative = false, sampling = S.SamplingParams())

    function tokenizer_engine(gguf; add_eos = false, template = nothing, defaults = Dict{String, Any}())
        md = read_gguf(joinpath(MODELS, gguf)).metadata
        add_eos && (md["tokenizer.ggml.add_eos_token"] = true)
        tokens = md["tokenizer.ggml.tokens"]
        text(key) = haskey(md, key) ? String(tokens[Int(md[key]) + 1]) : ""
        source = something(template, String(md["tokenizer.chat_template"]))
        return TokenizerEngine(
            AnviLLM.GGUFTokenizer(md), S.ChatTemplate(source), S.reply_format(source),
            text("tokenizer.ggml.bos_token_id"), text("tokenizer.ggml.eos_token_id"), first(splitext(gguf)), defaults,
        )
    end

    function free_port()
        l = Sockets.listen(IPv4("127.0.0.1"), 0)
        p = Int(getsockname(l)[2])
        close(l)
        return p
    end

    # Runs `f(post)` against a server over `backend`; `post(path, body; headers)` is the
    # status and parsed body of the reply. `worker_ref` receives the server's worker.
    function with_server(f, backend; api_key = "k", worker_ref = Ref{Any}(nothing))
        worker = S.Worker(backend)
        worker_ref[] = worker
        port = free_port()
        server = HTTP.serve!(h -> S.handle(worker, api_key, nothing, h), "127.0.0.1", port; stream = true, verbose = -1)
        auth = ["Authorization" => "Bearer $api_key", "Content-Type" => "application/json"]
        post(path, body; headers = auth) = (x = HTTP.post("http://127.0.0.1:$port$path", headers, JSON.json(body); status_exception = false, retry = false); (x.status, JSON.parse(String(x.body))))
        try
            return f(post)
        finally
            close(server)
            close(worker.jobs)
        end
    end
end

@testitem "token routes answer as llama.cpp does (tokenizer, template; real GGUFs)" tags = [:real_model] setup = [TokenServer] begin
    using JSON
    using .TokenServer: GGUFS, MODELS, tokenizer_engine, with_server

    # Requests whose bodies llama.cpp accepts although a field has the wrong type or the body
    # is not an object; the server answers them with HTTP 400.
    rejected_here = ["tokenize body array", "tokenize add_special string", "detokenize float"]
    # Counts on which the Gemma 4 prompt differs from llama.cpp's; they must still answer 200.
    other_chat_path_for = Dict(
        "gemma4" => ["chat input_tokens no_generation_prompt", "responses input_tokens developer"],
        "qwen35" => String[],
    )
    n_compared = Ref(0)
    n_models = Ref(0)
    for (name, gguf) in GGUFS
        if !isfile(joinpath(MODELS, gguf))
            @info "skipping token routes for $name: $gguf not found"
            continue
        end
        n_models[] += 1
        recorded = JSON.parsefile(joinpath(@__DIR__, "tokens", "expected", name * ".json"))
        with_server(tokenizer_engine(gguf)) do post
            for c in recorded
                status, body = post(c["path"], c["request"])
                if c["name"] in rejected_here
                    @test status == 400
                elseif c["name"] in other_chat_path_for[name]
                    @test (c["name"], status) == (c["name"], 200)
                elseif c["status"] == 200
                    @test (c["name"], status) == (c["name"], 200)
                    @test (c["name"], body) == (c["name"], c["response"])
                    n_compared[] += 1
                else
                    # An error llama.cpp reports as a 400 or a 500 is a 400 here, with a message.
                    @test (c["name"], status) == (c["name"], 400)
                    @test !isempty(body["error"]["message"])
                end
            end
            # Authorization is the same as the other routes'.
            @test post("/tokenize", Dict("content" => "x"); headers = ["Content-Type" => "application/json"])[1] == 401
            @test post("/tokenize", Dict("content" => "x"); headers = ["x-api-key" => "k"])[1] == 200
        end
    end
    n_models[] > 0 && @test n_compared[] > 100
end

@testitem "token routes hand message content to a template as its probe decides (real tokenizer)" tags = [:real_model] setup = [TokenServer] begin
    using JSON
    using .TokenServer: GGUFS, MODELS, tokenizer_engine, with_server

    gguf = last(first(GGUFS))
    if !isfile(joinpath(MODELS, gguf))
        @info "skipping content formats in the token routes: $gguf not found"
    else
        chat = JSON.parsefile(joinpath(@__DIR__, "chat_templates", "requests", "content_parts.json"))
        anthropic = Dict("model" => "x", "max_tokens" => 8, "messages" => chat["messages"][2:end])
        for name in ("typed_only", "string_only", "string_or_parts", "string_and_typed")
            source = read(joinpath(@__DIR__, "content_templates", name * ".jinja"), String)
            with_server(tokenizer_engine(gguf; template = source)) do post
                count(text) = length(post("/tokenize", Dict("content" => text, "parse_special" => true))[2]["tokens"])
                status, applied = post("/apply-template", chat)
                @test status == 200
                @test applied["prompt"] == read(joinpath(@__DIR__, "chat_templates", "expected", name, "content_parts.txt"), String)
                @test post("/v1/chat/completions/input_tokens", chat)[2]["input_tokens"] == count(applied["prompt"])
                _, applied = post("/apply-template", anthropic)
                @test post("/v1/messages/count_tokens", anthropic)[2]["input_tokens"] == count(applied["prompt"])
            end
        end
    end
end

@testitem "token routes: invalid UTF-8 pieces are byte arrays, emoji pieces strings (real GGUF)" tags = [:real_model] setup = [TokenServer] begin
    using .TokenServer: GGUFS, MODELS, tokenizer_engine, with_server

    gguf = last(first(GGUFS))
    if isfile(joinpath(MODELS, gguf))
        with_server(tokenizer_engine(gguf)) do post
            _, r = post("/tokenize", Dict("content" => "𓀀 ok", "with_pieces" => true))
            pieces = [t["piece"] for t in r["tokens"]]
            @test any(p -> p isa AbstractVector, pieces) && " ok" in pieces
            # The byte arrays of the pieces that are not valid UTF-8 make the text again.
            _, tokens = post("/tokenize", Dict("content" => "𓀀 ok"))
            _, text = post("/detokenize", Dict("tokens" => tokens["tokens"]))
            @test text["content"] == "𓀀 ok"
            @test collect(UInt8, Iterators.flatten(p isa AbstractVector ? p : codeunits(p) for p in pieces)) == codeunits("𓀀 ok")
        end
    end
end

@testitem "token routes: model selection in router mode" tags = [:real_model] setup = [TokenServer, FakeRouter] begin
    using .TokenServer: GGUFS, MODELS, tokenizer_engine, with_server
    using AnviLLMServer, AnviLLM
    using .FakeRouter: entry
    const S = AnviLLMServer

    gguf = last(first(GGUFS))
    if isfile(joinpath(MODELS, gguf))
        loads = String[]
        load(e) = (push!(loads, e.id); tokenizer_engine(gguf))
        r = S.Router([entry("a"), entry("b")], load; free = () -> 8 * 2^30, log = devnull)
        with_server(r) do post
            s, e = post("/tokenize", Dict("content" => "hi"))
            @test s == 400 && e["error"]["message"] == "model name is missing from the request"
            s, e = post("/tokenize?autoload=false", Dict("model" => "a", "content" => "hi"))
            @test s == 400 && e["error"]["message"] == "model is not loaded" && isempty(loads)
            s, e = post("/tokenize", Dict("model" => "zzz", "content" => "hi"))
            @test s == 400 && e["error"]["message"] == "model 'zzz' not found"
            s, t = post("/tokenize", Dict("model" => "a", "content" => "hi"))
            @test s == 200 && !isempty(t["tokens"]) && loads == ["a"]
            @test post("/detokenize", Dict("model" => "a", "tokens" => t["tokens"]))[2] == Dict("content" => "hi")
            @test post("/v1/messages/count_tokens", Dict("model" => "a", "messages" => [Dict("role" => "user", "content" => "hi")]))[2]["input_tokens"] > 0
            @test post("/apply-template", Dict("model" => "a", "messages" => [Dict("role" => "user", "content" => "hi")]))[1] == 200
            @test loads == ["a"] # served by the loaded model
        end
    end
end

@testitem "token routes: billing header and Responses requests" begin
    using AnviLLMServer
    const S = AnviLLMServer

    # The stamp of a billing header is replaced; other system prompts are unchanged.
    header = "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;You are Claude Code."
    @test S.normalize_billing_header(header) == replace(header, "a5145" => "fffff")
    @test S.normalize_billing_header("x-anthropic-billing-header: cch=a5145") == "x-anthropic-billing-header: cch=a5145"
    @test S.normalize_billing_header("x-anthropic-billing-header: nothing") == "x-anthropic-billing-header: nothing"
    @test S.normalize_billing_header("You are Claude. cch=a5145;") == "You are Claude. cch=a5145;"
    body = Dict{String, Any}("system" => [Dict("type" => "text", "text" => header), Dict("type" => "text", "text" => " More.")], "messages" => [Dict("role" => "user", "content" => "hi")])
    @test S.anthropic_to_openai(body)["messages"][1]["content"] == replace(header, "a5145" => "fffff") * " More."

    # Responses requests become chat requests.
    chat = S.responses_to_openai(
        Dict{String, Any}(
            "model" => "m", "instructions" => "Be brief.", "max_output_tokens" => 7, "reasoning" => Dict("effort" => "low"),
            "tools" => [Dict("type" => "function", "name" => "f", "parameters" => Dict()), Dict("type" => "web_search")],
            "input" => [
                Dict("role" => "user", "content" => "Hi"),
                Dict("role" => "assistant", "type" => "message", "content" => [Dict("type" => "output_text", "text" => "Checking.")]),
                Dict("type" => "function_call", "call_id" => "c1", "name" => "f", "arguments" => "{}"),
                Dict("type" => "function_call_output", "call_id" => "c1", "output" => "ok"),
            ],
        )
    )
    @test !haskey(chat, "input") && !haskey(chat, "instructions") && !haskey(chat, "max_output_tokens") && !haskey(chat, "reasoning")
    @test chat["max_tokens"] == 7 && chat["reasoning_effort"] == "low"
    @test [m["role"] for m in chat["messages"]] == ["system", "user", "assistant", "tool"]
    @test chat["messages"][3]["content"] == [Dict("text" => "Checking.", "type" => "text")] && only(chat["messages"][3]["tool_calls"])["id"] == "c1"
    @test length(chat["tools"]) == 1 && chat["tools"][1]["function"]["strict"] === true && !haskey(chat["tools"][1]["function"], "type")
    @test_throws "'input' is required" S.responses_to_openai(Dict{String, Any}())
    @test_throws "'previous_response_id' is not supported" S.responses_to_openai(Dict{String, Any}("input" => "x", "previous_response_id" => "r"))
    @test_throws "'input' must be a string or array of objects" S.responses_to_openai(Dict{String, Any}("input" => 3))
    @test_throws "Cannot determine type of 'item'" S.responses_to_openai(Dict{String, Any}("input" => [Dict("foo" => 1)]))
end

@testitem "token routes: a router answers for its loaded model while a generation holds it" tags = [:real_model] setup = [TokenServer, FakeRouter] begin
    using .TokenServer: GGUFS, MODELS, tokenizer_engine, with_server
    using AnviLLMServer, AnviLLM
    using .FakeRouter: entry
    const S = AnviLLMServer

    gguf = last(first(GGUFS))
    if isfile(joinpath(MODELS, gguf))
        r = S.Router([entry("a"), entry("b")], e -> tokenizer_engine(gguf); free = () -> 8 * 2^30, log = devnull)
        with_server(r) do post
            @test post("/tokenize", Dict("model" => "a", "content" => "hi"))[1] == 200 # loads a
            lock(r.lock) do # a generation's hold on the router
                s, t = post("/tokenize", Dict("model" => "a", "content" => "hi"))
                @test s == 200 && !isempty(t["tokens"])
                @test post("/v1/messages/count_tokens", Dict("model" => "a", "messages" => [Dict("role" => "user", "content" => "hi")]))[2]["input_tokens"] > 0
                # b must load first, which waits for the generation to end.
                answered = Channel{Any}(1)
                @async put!(answered, post("/tokenize", Dict("model" => "b", "content" => "hi")))
                sleep(1)
                @test !isready(answered) && r.current_id == "a"
                unlock(r.lock)
                try
                    @test take!(answered)[1] == 200
                finally
                    lock(r.lock)
                end
            end
            @test r.current_id == "b"
        end
    end
end

@testitem "token routes: a single model answers while a job runs on the worker" tags = [:real_model] setup = [TokenServer] begin
    using AnviLLMServer, AnviLLM
    using .TokenServer: GGUFS, MODELS, tokenizer_engine, with_server
    const S = AnviLLMServer

    gguf = last(first(GGUFS))
    if isfile(joinpath(MODELS, gguf))
        ref = Ref{Any}(nothing)
        with_server(tokenizer_engine(gguf); worker_ref = ref) do post
            started, release = Channel{Nothing}(1), Channel{Nothing}(1)
            S.submit!(ref[], "test job") do _
                put!(started, nothing)
                take!(release)
            end
            take!(started)
            try
                s, t = post("/tokenize", Dict("content" => "hi"))
                @test s == 200 && !isempty(t["tokens"])
                @test post("/v1/messages/count_tokens", Dict("messages" => [Dict("role" => "user", "content" => "hi")]))[2]["input_tokens"] > 0
            finally
                put!(release, nothing)
            end
        end
    end
end

@testitem "token routes: malformed system blocks count as empty text" tags = [:real_model] setup = [TokenServer] begin
    using AnviLLMServer, AnviLLM
    using .TokenServer: GGUFS, MODELS, tokenizer_engine, with_server
    const S = AnviLLMServer

    @test S.system_text([Dict("type" => "text")]) == ""
    @test S.system_text([Dict("type" => "text", "text" => 5), 3, "x", Dict("type" => "text", "text" => "ok")]) == "ok"
    @test S.block_text([Dict("type" => "text"), nothing, Dict("type" => "text", "text" => "a")]) == "a"
    gguf = last(first(GGUFS))
    if isfile(joinpath(MODELS, gguf))
        with_server(tokenizer_engine(gguf)) do post
            msgs = [Dict("role" => "user", "content" => "hi")]
            none = post("/v1/messages/count_tokens", Dict("messages" => msgs, "system" => ""))
            for system in ([Dict("type" => "text")], [3, Dict("type" => "text", "text" => 5)], [Dict("type" => "image")])
                @test post("/v1/messages/count_tokens", Dict("messages" => msgs, "system" => system)) == none
            end
        end
    end
end

@testitem "token routes: a vocabulary that adds EOS gets the template's trailing EOS once" tags = [:real_model] setup = [TokenServer] begin
    using AnviLLMServer, AnviLLM
    using .TokenServer: GGUFS, MODELS, tokenizer_engine, with_server
    const S = AnviLLMServer

    gguf = last(first(GGUFS))
    if isfile(joinpath(MODELS, gguf))
        template = "{% for m in messages %}{{ m['content'] }}{% endfor %}{{ eos_token }}"
        engine = tokenizer_engine(gguf; add_eos = true, template)
        @test engine.tokenizer.add_eos && !isempty(engine.eos)
        with_server(engine) do post
            body = Dict("messages" => [Dict("role" => "user", "content" => "hi")])
            @test post("/apply-template", body)[2] == Dict("prompt" => "hi")
            ids = AnviLLM.tokenize(engine.tokenizer, "hi"; parse_special = true)
            @test ids[end] == engine.tokenizer.eos && ids[end - 1] != engine.tokenizer.eos
            @test post("/v1/chat/completions/input_tokens", body)[2]["input_tokens"] == length(ids)
        end
    end
end

@testitem "the server's chat_template_kwargs sit under the request's own (real GGUF)" tags = [:real_model] setup = [TokenServer] begin
    using JSON
    using .TokenServer: MODELS, tokenizer_engine, with_server
    const S = AnviLLMServer

    gguf = "Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(joinpath(MODELS, gguf))
        @info "skipping the template kwargs test: $gguf not found"
    else
        obj(pairs...) = JSON.Object{String, Any}(pairs...)
        function prompt(engine, extra)
            body = obj("messages" => Any[obj("role" => "user", "content" => "hi")])
            merge!(body, extra)
            return with_server(engine) do post
                status, j = post("/apply-template", body)
                @test status == 200
                j["prompt"]
            end
        end
        thinking_off = Dict{String, Any}("chat_template_kwargs" => obj("enable_thinking" => false))
        plain = prompt(tokenizer_engine(gguf), obj())
        off = prompt(tokenizer_engine(gguf), obj("chat_template_kwargs" => obj("enable_thinking" => false)))
        @test plain != off
        # the server's default applies to a request that sets none
        @test prompt(tokenizer_engine(gguf; defaults = thinking_off), obj()) == off
        # the request's entry replaces the default of the same name
        @test prompt(tokenizer_engine(gguf; defaults = thinking_off), obj("chat_template_kwargs" => obj("enable_thinking" => true))) == plain
        # the entries of both are kept
        @test prompt(tokenizer_engine(gguf; defaults = thinking_off), obj("chat_template_kwargs" => obj("other" => 1))) == off
        @test S.with_template_kwargs((; defaults = thinking_off), obj("chat_template_kwargs" => obj("other" => 1)))["chat_template_kwargs"] == obj("enable_thinking" => false, "other" => 1)
        # a request field that is not an object is ignored, as in llama-server
        @test S.with_template_kwargs((; defaults = thinking_off), obj("chat_template_kwargs" => 3))["chat_template_kwargs"] == obj("enable_thinking" => false)
        @test S.with_template_kwargs((; defaults = Dict{String, Any}()), obj("chat_template_kwargs" => 3))["chat_template_kwargs"] == 3
    end
end

@testitem "a continued assistant message makes the prompt llama.cpp makes (real GGUF)" tags = [:real_model] setup = [TokenServer] begin
    using JSON
    using .TokenServer: MODELS, tokenizer_engine, with_server

    gguf = "Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(joinpath(MODELS, gguf))
        @info "skipping the continuation test: $gguf not found"
    else
        obj(pairs...) = JSON.Object{String, Any}(pairs...)
        m(role, content; kw...) = merge(obj("role" => role, "content" => content), obj((string(k) => v for (k, v) in kw)...))
        ask(post, messages; extra...) = post("/apply-template", merge(obj("messages" => messages), obj((string(k) => v for (k, v) in extra)...)))
        user_turn = "<|im_start|>user\nName a capital.<|im_end|>\n<|im_start|>assistant\n"
        # llama-server b1b770d's /apply-template answers
        with_server(tokenizer_engine(gguf)) do post
            status, j = ask(post, Any[m("user", "Name a capital."), m("assistant", "The capital of France is")])
            @test status == 200 && j["prompt"] == user_turn * "<think>\n\n</think>\n\nThe capital of France is"
            status, j = ask(post, Any[m("user", "Name a capital."), m("assistant", ""; reasoning_content = "Easy")])
            @test j["prompt"] == user_turn * "<think>\nEasy"
            status, j = ask(post, Any[m("user", "Name a capital."), m("assistant", "Paris."; reasoning_content = "Easy.")]; chat_template_kwargs = obj("enable_thinking" => false))
            @test j["prompt"] == user_turn * "<think>\nEasy.\n</think>\n\nParis."
            status, j = ask(post, Any[m("user", "a"), m("assistant", "b"), m("assistant", "c")])
            @test status == 400 && j["error"]["message"] == "Cannot have 2 or more assistant messages at the end of the list."
            status, j = ask(post, Any[m("user", "a"), m("assistant", "b")]; continue_final_message = true)
            @test status == 400 && j["error"]["message"] == "Cannot set both add_generation_prompt and continue_final_message to true."
            status, j = ask(post, Any[m("user", "a"), m("assistant", "b")]; add_generation_prompt = false, continue_final_message = "reasoning_content")
            @test j["prompt"] == "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think>\n"
        end
        # Without the prefill option the last message is a whole one.
        with_server(tokenizer_engine(gguf; defaults = Dict{String, Any}("prefill_assistant" => false))) do post
            status, j = ask(post, Any[m("user", "Name a capital."), m("assistant", "Paris.")])
            @test status == 200 && endswith(j["prompt"], "Paris.<|im_end|>\n<|im_start|>assistant\n<think>\n")
        end
    end
end
