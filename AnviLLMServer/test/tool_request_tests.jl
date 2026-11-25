@testitem "tool fields are read and refused as llama-server does" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    # cases.json: what llama-server answers to requests with unusual tool fields
    # (see tool_requests/generate.sh); its message is the whole text, including the dump of `tools`.
    cases = JSON.parsefile(joinpath(@__DIR__, "tool_requests", "cases.json"))
    @test length(cases) > 30
    for c in cases
        body = S.obj("messages" => Any[S.obj("role" => "user", "content" => "hi")], "max_tokens" => 1, "temperature" => 0)
        merge!(body, c["fragment"])
        got = try
            S.gen_spec(body)
            (200, "")
        catch e
            e isa S.ApiError || rethrow()
            (e.status, e.message)
        end
        @test (c["fragment"], got) == (c["fragment"], (c["status"], c["message"]))
    end

    # Reading the fields.
    spec(extra...) = S.gen_spec(merge(S.obj("messages" => Any[]), S.obj(extra...)))
    weather = Any[S.obj("type" => "function", "function" => S.obj("name" => "get_weather", "parameters" => S.obj("type" => "object")))]
    s = spec()
    @test s.tool_spec.choice === :auto && s.tool_spec.parallel === nothing && isempty(s.tool_spec.tools) && isempty(s.tools)
    s = spec("tools" => weather, "tool_choice" => "required", "parallel_tool_calls" => false)
    @test s.tool_spec.choice === :required && s.tool_spec.parallel === false && collect(keys(s.tools)) == ["get_weather"]
    @test s.tool_spec.tools == weather
    s = spec("tools" => weather, "tool_choice" => "none")
    @test s.tool_spec.choice === :none && isempty(s.tools) # no call is parsed
    # a named function is read as `auto`, with llama-server
    s = spec("tools" => weather, "tool_choice" => S.obj("type" => "function", "function" => S.obj("name" => "get_weather")))
    @test s.tool_spec.choice === :auto && !isempty(s.tools)
    # the Anthropic request maps its tool_choice as llama-server does: `none` is not mapped
    a = S.anthropic_to_openai(S.obj("messages" => Any[S.obj("role" => "user", "content" => "hi")], "tool_choice" => S.obj("type" => "any")))
    @test a["tool_choice"] == "required"
    a = S.anthropic_to_openai(S.obj("messages" => Any[S.obj("role" => "user", "content" => "hi")], "tool_choice" => S.obj("type" => "tool", "name" => "x")))
    @test a["tool_choice"] == "required"
    a = S.anthropic_to_openai(S.obj("messages" => Any[S.obj("role" => "user", "content" => "hi")], "tool_choice" => S.obj("type" => "auto")))
    @test a["tool_choice"] == "auto"
    a = S.anthropic_to_openai(S.obj("messages" => Any[S.obj("role" => "user", "content" => "hi")], "tool_choice" => S.obj("type" => "none")))
    @test !haskey(a, "tool_choice")

    # nlohmann::json's text of numbers.
    @test S.json_float(3.0) == "3.0" && S.json_float(1.5) == "1.5" && S.json_float(1.0e20) == "1e+20" && S.json_float(1.0e-7) == "1e-07"
    @test S.json_float(123456789012345.0) == "123456789012345.0" && S.json_float(1.5e300) == "1.5e+300" && S.json_float(1.234e-5) == "1.234e-05"
    @test S.json_float(0.1) == "0.1" && S.json_float(-0.0) == "-0.0" && S.json_float(-2.5e-3) == "-0.0025" && S.json_float(1.0e15) == "1e+15"
    @test S.json_dump(S.obj("a" => Any[], "b" => S.obj(), "c" => Any[1, "x\n"]), 2) == "{\n  \"a\": [],\n  \"b\": {},\n  \"c\": [\n    1,\n    \"x\\n\"\n  ]\n}"
    @test S.json_dump(S.obj("a" => Any[1, nothing, true])) == "{\"a\":[1,null,true]}"
end
