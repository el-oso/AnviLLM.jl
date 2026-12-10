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
