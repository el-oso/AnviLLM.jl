@testitem "Muse Glimmer replies parse as llama.cpp parses them" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    # cases.json: raw reply texts with llama.cpp's parse of each (and of every prefix of the
    # streamed ones); see muse_replies/generate.jl.
    cases = JSON.parsefile(joinpath(@__DIR__, "muse_replies", "cases.json"))
    genprompt = "<|start|>assistant"
    for case in cases
        tools = Dict{String, Any}()
        if case["tool_choice"] != "none"
            for t in case["tools"]
                tools[t["function"]["name"]] = t["function"]["parameters"]
            end
        end
        text = case["text"]
        ends = case["prefixes"] ? [k for k in 1:ncodeunits(text) if isvalid(text, k) && (k == ncodeunits(text) || isvalid(text, k + 1))] : [ncodeunits(text)]
        expected = case["prefixes"] ? case["expected"] : [case["expected"]]
        @test length(ends) == length(expected)
        for (k, want) in zip(ends, expected)
            prefix = text[1:k]
            if haskey(want, "error")
                @test_throws "does not match the expected Muse Glimmer format" S.parse_reply(S.MuseReply(), genprompt, prefix, tools, false)
                continue
            end
            r = S.parse_reply(S.MuseReply(), genprompt, prefix, tools, k < ncodeunits(text))
            got = (r.reasoning, r.content, [(c.name, c.arguments) for c in r.calls])
            @test got == (want["reasoning_content"], want["content"], [(c["name"], c["arguments"]) for c in want["tool_calls"]])
        end
    end

    @test S.reply_format("<|eom|> ... <atem:function_calls> ...") isa S.MuseReply
    @test S.reply_format("<tool_call> <function= <parameter=") isa S.QwenReply

    # Streaming: the deltas of the successive parses add up to the final reply.
    tools = Dict{String, Any}("get_weather" => JSON.parse("""{"type":"object","properties":{"location":{"type":"string"},"days":{"type":"integer"}}}"""))
    text = " to=self<|message|>Check.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"location\">Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    d = S.ReplyDiffer()
    reasoning, args = let reasoning = "", args = ""
        for k in 1:ncodeunits(text)
            delta = S.advance!(d, S.parse_reply(S.MuseReply(), genprompt, text[1:k], tools, true))
            reasoning *= delta.reasoning
            for c in delta.calls
                args *= c.arguments
            end
        end
        (reasoning, args)
    end
    @test reasoning == "Check."
    @test JSON.parse(args) == Dict("location" => "Paris", "days" => 3)
end

@testitem "strftime_now and the reasoning strength reach the template" begin
    using AnviLLMServer, JSON
    now = 1_709_642_096.0
    t = ChatTemplate("{{ strftime_now('%Y-%m-%d %H:%M') }}|{{ strftime_now is defined }}")
    @test render(t, Dict{String, Any}(); now) == string(Libc.strftime("%Y-%m-%d %H:%M", now), "|True")
    @test_throws "strftime_now() takes one string" render(ChatTemplate("{{ strftime_now(1) }}"), Dict{String, Any}())

    req(extra...) = JSON.Object{String, Any}("messages" => Any[JSON.Object{String, Any}("role" => "user", "content" => "hi")], extra...)
    @test !haskey(template_context(req()), "reasoning_strength")
    ctx = template_context(req("reasoning_effort" => "low"))
    @test (ctx["reasoning_effort"], ctx["reasoning_strength"]) == ("low", "low")
    # A kwarg effort is mirrored; an explicit strength wins; the request's effort replaces the kwarg.
    ctx = template_context(req("chat_template_kwargs" => Dict("reasoning_effort" => "medium")))
    @test (ctx["reasoning_effort"], ctx["reasoning_strength"]) == ("medium", "medium")
    ctx = template_context(req("reasoning_effort" => "low", "chat_template_kwargs" => Dict("reasoning_strength" => "max")))
    @test (ctx["reasoning_effort"], ctx["reasoning_strength"]) == ("low", "max")
    ctx = template_context(req("reasoning_effort" => "high", "chat_template_kwargs" => Dict("reasoning_effort" => "low")))
    @test ctx["reasoning_strength"] == "high"
    ctx = template_context(req("reasoning_effort" => "none", "chat_template_kwargs" => Dict("reasoning_effort" => "low")))
    @test ctx["enable_thinking"] == false && !haskey(ctx, "reasoning_effort") && !haskey(ctx, "reasoning_strength")
end

@testitem "the Muse Glimmer template renders byte for byte as llama.cpp (real GGUF)" tags = [:real_model] begin
    using AnviLLMServer, GGUFForge, JSON

    path = "/home/el_oso/Documents/claude/ornith15/models/muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the Muse Glimmer template: $path not found"
    else
        dir = joinpath(@__DIR__, "chat_templates")
        meta = read_gguf(path).metadata
        tokens = meta["tokenizer.ggml.tokens"]
        bos = String(tokens[Int(meta["tokenizer.ggml.bos_token_id"]) + 1])
        eos = String(tokens[Int(meta["tokenizer.ggml.eos_token_id"]) + 1])
        template = ChatTemplate(meta["tokenizer.chat_template"])
        # llama.cpp's probe finds these templates take both string and typed content (/props chat_template_caps).
        @test (template.supports_string_content, template.supports_typed_content) == (true, true)
        # The system block states the date, which the expected texts hold as of when they were generated.
        undated(text) = replace(text, r"Current date: \d{4}-\d\d-\d\d\." => "Current date: DATE.")
        for requests in ("requests", "muse_requests"), file in sort(readdir(joinpath(dir, requests)))
            endswith(file, ".json") || continue
            request = JSON.parsefile(joinpath(dir, requests, file))
            expected = read(joinpath(dir, "expected", "muse", replace(file, ".json" => ".txt")), String)
            prompt = render(template, template_context(request; bos_token = bos, eos_token = eos, content_format = AnviLLMServer.content_format(template)))
            startswith(prompt, bos) && (prompt = prompt[(ncodeunits(bos) + 1):end])
            @test undated(prompt) == undated(expected)
        end
    end
end

@testitem "the Muse Glimmer 1.5 template renders byte for byte as llama.cpp" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    # expected/glimmer15: llama.cpp's /apply-template rendering of each request with an empty BOS
    # (see chat_templates/generate.jl and render_oracle.cpp).
    dir = joinpath(@__DIR__, "chat_templates")
    template = ChatTemplate(read(joinpath(dir, "muse-glimmer-1.5.jinja"), String))
    @test (template.supports_string_content, template.supports_typed_content) == (true, true)
    # The system block states the date, which the expected texts hold as of when they were generated.
    undated(text) = replace(text, r"Current date: \d{4}-\d\d-\d\d\." => "Current date: DATE.")
    files = [(requests, file) for requests in ("requests", "muse_requests", "glimmer15_requests") for file in sort(readdir(joinpath(dir, requests))) if endswith(file, ".json")]
    @test length(files) >= 30
    for (requests, file) in files
        request = JSON.parsefile(joinpath(dir, requests, file))
        expected = read(joinpath(dir, "expected", "glimmer15", replace(file, ".json" => ".txt")), String)
        context() = template_context(request; content_format = S.content_format(template))
        if startswith(expected, "ERROR: ")
            @test_throws Exception render(template, context())
        else
            @test (file, undated(render(template, context()))) == (file, undated(expected))
        end
    end

    # The reasoning effort levels and rejected levels of llama.cpp's caps (tests/test-chat.cpp).
    @test S.reasoning_effort_levels(template) == (["low", "medium", "high", "xhigh"], ["minimal", "max"])
    strength(effort) = match(r"Reasoning strength: (\d+)\.", render(template, template_context(JSON.parse("""{"reasoning_effort": "$effort", "messages": [{"role": "user", "content": "Hi."}]}"""))))[1]
    @test strength.(["low", "medium", "high", "xhigh"]) == ["8", "32", "256", "512"]
    @test_throws "Unsupported reasoning_effort: max" render(template, template_context(JSON.parse("""{"reasoning_effort": "max", "messages": []}""")))

    # Tools: the recipient list goes through `unique(case_sensitive=true)`, and deferred tools are told apart with `sameas`.
    request = JSON.parsefile(joinpath(dir, "glimmer15_requests", "glimmer15_tools_unsorted.json"))
    prompt = render(template, template_context(request))
    @test occursin("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., zeta)\", \"user\".", prompt)
    @test occursin("{\"name\": \"Beta\", \"description\": \"Deferred. [deferred: use tool_search to load full schema]\", \"defer_loading\": true}", prompt)
    @test occursin("{\"name\": \"delta\", \"description\": \"The function's flag wins.\", \"parameters\": ", prompt)
    bad = JSON.parse("""{"tools": [{"type": "function", "function": {"name": "f", "defer_loading": "yes"}}], "messages": []}""")
    @test_throws "Expected 'defer_loading' to be a boolean" template_context(bad)
end

@testitem "unique filter" begin
    using AnviLLMServer
    r(s, vars = Dict{String, Any}()) = render(ChatTemplate(s), vars)
    @test r("{{ ['a', 'A', 'b', 'a'] | unique | join(',') }}") == "a,b"
    @test r("{{ ['a', 'A', 'b', 'a'] | unique(case_sensitive=true) | join(',') }}") == "a,A,b"
    @test r("{{ ['a', 'A', 'b'] | unique(true) | join(',') }}") == "a,A,b"
    @test r("{{ [1, 1.0, true, 2, 'x', 'X'] | unique | length }}") == "3"
    vars = Dict{String, Any}("xs" => [Dict("n" => "x", "i" => 1), Dict("n" => "X", "i" => 2), Dict("n" => "y", "i" => 3)])
    @test r("{{ xs | unique(attribute='n') | map(attribute='i') | join(',') }}", vars) == "1,3"
    @test r("{{ xs | unique(case_sensitive=true, attribute='n') | map(attribute='i') | join(',') }}", vars) == "1,2,3"
    deep = Dict{String, Any}("xs" => [Dict("a" => Dict("b" => [1, 2])), Dict("a" => Dict("b" => [1, 3])), Dict("a" => Dict("b" => [2]))])
    @test r("{{ xs | unique(attribute='a.b.0') | length }}", deep) == "2"
    @test r("{{ [] | unique | length }}") == "0"
    @test_throws "unknown filter 'unique'" r("{{ 'abc' | unique }}")
    @test_throws "unique takes at most" r("{{ [1] | unique(true, 'n', 3) }}")
    @test_throws "unexpected keyword argument 'casesensitive'" r("{{ [1] | unique(casesensitive=true) }}")
    # case_sensitive is taken by its truth value.
    @test r("{{ ['a', 'A'] | unique(case_sensitive=1) | join(',') }}") == "a,A"
    @test r("{{ ['a', 'A'] | unique(case_sensitive='') | join(',') }}") == "a"
end

@testitem "the Muse tool grammar names the recipient of every message" begin
    using AnviLLMServer
    const S = AnviLLMServer
    tools = [Dict("type" => "function", "function" => Dict("name" => "get_weather", "parameters" => Dict("type" => "object", "properties" => Dict("city" => Dict("type" => "string")))))]
    g = S.tool_grammar(S.MuseReply(), tools, :auto, true)
    @test !g.lazy && isempty(g.triggers)
    @test (g.thinking_start, g.thinking_ends) == ("<|start|>assistant to=self<|message|>", ["<|eom|>"])
    grammar = S.Grammar(S.parse_gbnf(g.text; token_id = _ -> nothing))
    state(text) = S.accept_bytes(grammar, grammar.initial, codeunits(text))
    accepts(text) = (s = state(text); !iszero(s) && S.accepting(grammar, s))
    call = "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    reasoning = "<|start|>assistant to=self<|message|>Look it up.<|eom|>"
    @test accepts(reasoning * call)
    @test accepts(reasoning * "<|start|>assistant to=commentary<|message|>Checking.<|eom|>" * call)
    @test accepts(reasoning * "<|start|>assistant to=user<|message|>Sunny.")
    @test accepts(reasoning * "<|start|>assistant<|message|>Sunny.<|eom|>" * call)
    # A recipient that is not a tool of the request cannot start, so a call names the tool it opened.
    @test iszero(state("<|start|>assistant to=bash"))
    @test iszero(state("<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"Bash\""))
end
