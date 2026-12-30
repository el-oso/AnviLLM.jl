@testitem "text is released only at UTF-8 character boundaries" begin
    using AnviLLMServer
    const S = AnviLLMServer

    text = "aé€😀b\n中"
    bytes = collect(codeunits(text))
    d = S.TextDecoder()
    pieces = [S.decode!(d, [b]) for b in bytes]
    @test all(isvalid, pieces)
    @test join(pieces) == text
    @test pieces[2] == "" && pieces[3] == "é" # the first byte of "é" waits for its second
    @test isempty(d.pending)

    # Any split of the byte stream gives the same text.
    for cut in 1:(length(bytes) - 1)
        d = S.TextDecoder()
        @test S.decode!(d, bytes[1:cut]) * S.decode!(d, bytes[(cut + 1):end]) == text
    end

    d = S.TextDecoder()
    @test S.decode!(d, UInt8[0x61, 0xe2, 0x82]) == "a"
    @test S.flush!(d) == "�" # a character that never completes becomes U+FFFD
    @test S.decode!(S.TextDecoder(), UInt8[0xff, 0x62]) == "�b"
end

@testitem "stop strings are never emitted, even partly" begin
    using AnviLLMServer
    const S = AnviLLMServer

    function run(pieces, stops)
        f = S.StopFilter(stops)
        released = String[]
        for p in pieces
            push!(released, S.feed!(f, p))
            @test !any(s -> occursin(s, join(released)), stops)
        end
        isnothing(f.hit) && push!(released, S.finish!(f))
        return join(released), f.hit
    end

    @test run(["Hello ", "wor", "ld"], ["STOP"]) == ("Hello world", nothing)
    @test run(["abc ST", "OP def"], ["STOP"]) == ("abc ", "STOP")
    @test run(string.(collect("abc STOP def")), ["STOP"]) == ("abc ", "STOP")
    @test run(["abc ST", "ART"], ["STOP"]) == ("abc START", nothing) # held text is released once it cannot be a stop
    @test run(["ends with ST"], ["STOP"]) == ("ends with ST", nothing) # and when generation ends
    @test run(["x</s", ">y"], ["</s>", "\n\n"]) == ("x", "</s>")
    @test run(["a\n", "\nb"], ["</s>", "\n\n"]) == ("a", "\n\n")
    @test run(["caf", "é€", "É"], ["é€É"]) == ("caf", "é€É")
    @test run(["caf", "é€x"], ["é€É"]) == ("café€x", nothing)
    @test run(["one", "two"], ["twoo", "one"]) == ("", "one") # the earliest stop wins
    @test run(["text"], String[]) == ("text", nothing)

    f = S.StopFilter(["STOP"])
    S.feed!(f, "aSTOP")
    @test S.feed!(f, "more") == "" # nothing after the stop
end

@testitem "reasoning is split from content as llama.cpp does" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    none = Dict{String, Any}()

    # Qwen: the generation prompt already opened <think>.
    qwen = "<|im_start|>assistant\n<think>\n"
    r = S.parse_reply(S.QwenReply(), qwen, "I should greet.\n</think>\n\nHello!", none, false)
    # One newline before </think> is not reasoning: the reasoning body ends at "\n</think>" in llama.cpp-v1 (b1b770d)
    # common/parsers/qwen3-coder.cpp:78-79 and llama.cpp-qwen4 (c3e91d61a) common/parsers/qwen3-coder.cpp:84-87.
    @test r.reasoning == "I should greet."
    @test r.content == "Hello!" # whitespace after </think> is dropped
    @test isempty(r.calls)

    # Thinking off: the template wrote an empty closed block.
    off = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    r = S.parse_reply(S.QwenReply(), off, "Hello!", none, false)
    @test (r.reasoning, r.content) == ("", "Hello!")

    # A model that opens <think> itself, and one that never closes it.
    r = S.parse_reply(S.QwenReply(), "<|im_start|>assistant\n", "<think>\n  hmm\n</think>answer", none, false)
    @test (r.reasoning, r.content) == ("hmm", "answer")
    # Only that one newline goes; while streaming, a newline that may open "\n</think>" waits.
    r = S.parse_reply(S.QwenReply(), qwen, "a\n\n</think>b", none, false)
    @test (r.reasoning, r.content) == ("a\n", "b")
    @test S.parse_reply(S.QwenReply(), qwen, "thinking\n", none, true).reasoning == "thinking"
    @test S.parse_reply(S.QwenReply(), qwen, "thinking\n", none, false).reasoning == "thinking\n"
    r = S.parse_reply(S.QwenReply(), qwen, "still thinking", none, false)
    @test (r.reasoning, r.content) == ("still thinking", "")

    # With partial text, a possible start of </think> is held back; the final parse keeps it.
    @test S.parse_reply(S.QwenReply(), qwen, "abc</thi", none, true).reasoning == "abc"
    @test S.parse_reply(S.QwenReply(), qwen, "abc</thi", none, false).reasoning == "abc</thi"
    @test S.parse_reply(S.QwenReply(), off, "1 <", none, true).content == "1 <"

    # Without tools, <tool_call> text is content.
    r = S.parse_reply(S.QwenReply(), off, "see <tool_call> here", none, false)
    @test r.content == "see <tool_call> here"

    # Gemma: <|channel>thought ... <channel|>, no whitespace skipped after the closing marker.
    gemma = "<|turn>model\n"
    r = S.parse_reply(S.GemmaReply(), gemma, "<|channel>thought\nlet me think<channel|>\nThe answer.", none, false)
    @test (r.reasoning, r.content) == ("let me think", "\nThe answer.")
    r = S.parse_reply(S.GemmaReply(), gemma * "<|channel>thought\n<channel|>", "Hi!", none, false)
    @test (r.reasoning, r.content) == ("", "Hi!") # thinking off
    r = S.parse_reply(S.GemmaReply(), gemma, "Hi!<|channel>thought\n<channel|>", none, false)
    @test (r.reasoning, r.content) == ("", "Hi!") # an empty block after the content
    r = S.parse_reply(S.GemmaReply(), gemma, "Hi!<channel|> junk", none, false)
    @test r.content == "Hi!" # a stray closing marker ends the reply
    r = S.parse_reply(S.GemmaReply(), gemma, "<|channel>thought\nabc<chan", none, true)
    @test (r.reasoning, r.content) == ("abc", "")

    # Plain templates give the text as content.
    @test S.parse_reply(S.PlainReply(), "", "x <think>y", none, false).content == "x <think>y"

    @test S.reply_format("... '<|tool_call>call:' ...") isa S.GemmaReply
    @test S.reply_format("<tool_call> <function= <parameter=") isa S.QwenReply
    @test S.reply_format("{{ messages }}") isa S.PlainReply

    # Growing text only ever extends the reasoning and the content.
    full = "plan it\n</think>\n\nThe result is ready."
    function grows(text)
        prev = S.parse_reply(S.QwenReply(), qwen, "", none, true)
        for k in 1:ncodeunits(text)
            cur = S.parse_reply(S.QwenReply(), qwen, text[1:thisind(text, k)], none, true)
            @test startswith(cur.reasoning, prev.reasoning) && startswith(cur.content, prev.content)
            prev = cur
        end
        return prev
    end
    last_reply = grows(full)
    @test (last_reply.reasoning, last_reply.content) == ("plan it", "The result is ready.")
end

@testitem "tool calls are parsed from both reply formats, whole and streamed" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    # Feeds the text in growing prefixes of `n` bytes through the streaming path and returns
    # the final reply and the message the deltas add up to.
    function accumulate(format, genprompt, text, tools, n)
        d = S.ReplyDiffer()
        reasoning, content = "", ""
        calls = Dict{Int, Any}()
        function take(delta)
            reasoning *= delta.reasoning
            content *= delta.content
            for c in delta.calls
                entry = get!(calls, c.index, Any["", ""])
                isempty(c.name) || (entry[1] = c.name)
                entry[2] *= c.arguments
            end
            return
        end
        stop = 0
        while stop < ncodeunits(text)
            stop = min(stop + n, ncodeunits(text))
            take(S.advance!(d, S.parse_reply(format, genprompt, text[1:thisind(text, stop)], tools, true)))
        end
        final = S.parse_reply(format, genprompt, text, tools, false)
        take(S.advance!(d, final))
        return final, reasoning, content, [(calls[k][1], calls[k][2]) for k in sort!(collect(keys(calls)))], d.ids
    end

    # --- Qwen3.5 / Ornith: <tool_call><function=...><parameter=...> ---
    tools = Dict{String, Any}(
        "get_weather" => JSON.parse("""{"type":"object","properties":{"city":{"type":"string"}}}"""),
        "run_query" => JSON.parse(
            """{"type":"object","properties":{"table":{"type":"string"},"limit":{"type":"integer"},
            "filters":{"type":"object"},"columns":{"type":"array"},"note":{"type":"string"}}}"""
        ),
        "ping" => JSON.parse("""{"type":"object","properties":{}}"""),
    )
    gp = "<|im_start|>assistant\n<think>\n"
    text = "Need both.\n</think>\n\nLet me look.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n" *
        "<tool_call>\n<function=run_query>\n<parameter=table>\nrecords\n</parameter>\n<parameter=limit>\n5\n</parameter>\n" *
        "<parameter=filters>\n{\"year\": 2024, \"ok\": true}\n</parameter>\n<parameter=columns>\n[\"a\", \"b\"]\n</parameter>\n" *
        "<parameter=note>\nline one\nline \"two\"\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>"
    r = S.parse_reply(S.QwenReply(), gp, text, tools, false)
    @test r.reasoning == "Need both."
    @test r.content == "Let me look.\n\n"
    @test [c.name for c in r.calls] == ["get_weather", "run_query", "ping"]
    @test JSON.parse(r.calls[1].arguments) == Dict("city" => "Paris")
    @test JSON.parse(r.calls[2].arguments) ==
        Dict("table" => "records", "limit" => 5, "filters" => Dict("year" => 2024, "ok" => true), "columns" => ["a", "b"], "note" => "line one\nline \"two\"")
    @test r.calls[3].arguments == "{}"
    # A string-typed parameter stays a string even if it looks like JSON; an undeclared one is JSON if it parses.
    r2 = S.parse_reply(S.QwenReply(), gp, "</think><tool_call>\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n<parameter=extra>\n7\n</parameter>\n</function>\n</tool_call>", tools, false)
    @test JSON.parse(r2.calls[1].arguments) == Dict("city" => "123", "extra" => 7)
    # The model may omit the first <tool_call>.
    r3 = S.parse_reply(S.QwenReply(), gp, "</think>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>", tools, false)
    @test JSON.parse(r3.calls[1].arguments) == Dict("city" => "Rome")
    # No tools in the request: nothing is parsed.
    @test isempty(S.parse_reply(S.QwenReply(), gp, text, Dict{String, Any}(), false).calls)

    for n in (1, 2, 5, 17, 1000)
        final, reasoning, content, calls, ids = accumulate(S.QwenReply(), gp, text, tools, n)
        @test reasoning == final.reasoning && content == final.content
        @test calls == [(c.name, c.arguments) for c in final.calls]
        @test length(unique(ids)) == 3
    end

    # --- Gemma 4: <|tool_call>call:NAME{key:value,...}<tool_call|> ---
    gtools = Dict{String, Any}("get_weather" => Dict(), "run_query" => Dict())
    ggp = "<|turn>model\n"
    gtext = "<|channel>thought\nCheck.<channel|>Let me look.<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>" *
        "<|tool_call>call:run_query{columns:[<|\"|>a<|\"|>,<|\"|>b<|\"|>],filters:{note:<|\"|>café \"q\"<|\"|>,ok:true,ratio:0.5,year:-2024,none:null},limit:5,table:<|\"|>records<|\"|>,empty:{},list:[]}<tool_call|>"
    r = S.parse_reply(S.GemmaReply(), ggp, gtext, gtools, false)
    @test (r.reasoning, r.content) == ("Check.", "Let me look.")
    @test [c.name for c in r.calls] == ["get_weather", "run_query"]
    @test JSON.parse(r.calls[1].arguments) == Dict("city" => "Paris")
    @test JSON.parse(r.calls[2].arguments) == Dict(
        "columns" => ["a", "b"], "limit" => 5, "table" => "records", "empty" => Dict(), "list" => [],
        "filters" => Dict("note" => "café \"q\"", "ok" => true, "ratio" => 0.5, "year" => -2024, "none" => nothing),
    )
    @test isempty(S.parse_reply(S.GemmaReply(), ggp, gtext, Dict{String, Any}(), false).calls)
    for n in (1, 3, 8, 1000)
        final, reasoning, content, calls, ids = accumulate(S.GemmaReply(), ggp, gtext, gtools, n)
        @test reasoning == final.reasoning && content == final.content
        @test calls == [(c.name, c.arguments) for c in final.calls]
        @test length(ids) == 2
    end

    # Replies of gemma-4-31B-it and gemma-4-26B-A4B-it (greedy, served by AnviLLMServer) with the
    # message llama.cpp's Gemma 4 parser makes of each: thinking on, thinking off (the template's
    # generation prompt closes an empty thought), and the turn after a tool result.
    rtools = Dict{String, Any}(
        "get_weather" => JSON.parse("""{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}}}"""),
        "get_time" => JSON.parse("""{"type":"object","properties":{"timezone":{"type":"string"}}}"""),
        "search" => JSON.parse("""{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"},"filters":{"type":"object"}}}"""),
    )
    for (genprompt, text, reasoning, content, calls) in [
            (
                "<|turn>model\n",
                "<|channel>thought\nThe user is asking for a search of documents.\nI should look at the available tools to see if there is a search function.\nThe `search` tool seems appropriate.\nIt takes a `query`, `filters` (which can include `tags` and `year`), and a `limit`.\n\nUser's request:\n- Query: 'quantum error correction'\n- Year: 2024\n- Tags: 'physics', 'review'\n- Limit: 5\n\nI will map these to the `search` tool parameters:\n- `query`: 'quantum error correction'\n- `filters`: `{'year': 2024, 'tags': ['physics', 'review']}`\n- `limit`: 5<channel|><|tool_call>call:search{filters:{tags:[<|\"|>physics<|\"|>,<|\"|>review<|\"|>],year:2024},limit:5,query:<|\"|>quantum error correction<|\"|>}<tool_call|>",
                "The user is asking for a search of documents.\nI should look at the available tools to see if there is a search function.\nThe `search` tool seems appropriate.\nIt takes a `query`, `filters` (which can include `tags` and `year`), and a `limit`.\n\nUser's request:\n- Query: 'quantum error correction'\n- Year: 2024\n- Tags: 'physics', 'review'\n- Limit: 5\n\nI will map these to the `search` tool parameters:\n- `query`: 'quantum error correction'\n- `filters`: `{'year': 2024, 'tags': ['physics', 'review']}`\n- `limit`: 5", "", [("search", "{\"filters\":{\"tags\":[\"physics\",\"review\"],\"year\":2024},\"limit\":5,\"query\":\"quantum error correction\"}")],
            ),
            (
                "<|turn>model\n",
                "<|channel>thought\nThe user wants to perform two actions:\n1. Get the weather in Paris.\n2. Get the current time in the \"Asia/Tokyo\" time zone.\n\nI should look for tools that can perform these tasks.\n- `get_weather(city: str, unit: str = None)` seems appropriate for the first task. I'll use `city=\"Paris\"`.\n- `get_time(timezone: str)` seems appropriate for the second task. I'll use `timezone=\"Asia/Tokyo\"`.\n\nThe user explicitly requested to \"Make both calls now\", implying I should generate tool calls for both.<channel|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|><|tool_call>call:get_time{timezone:<|\"|>Asia/Tokyo<|\"|>}<tool_call|>",
                "The user wants to perform two actions:\n1. Get the weather in Paris.\n2. Get the current time in the \"Asia/Tokyo\" time zone.\n\nI should look for tools that can perform these tasks.\n- `get_weather(city: str, unit: str = None)` seems appropriate for the first task. I'll use `city=\"Paris\"`.\n- `get_time(timezone: str)` seems appropriate for the second task. I'll use `timezone=\"Asia/Tokyo\"`.\n\nThe user explicitly requested to \"Make both calls now\", implying I should generate tool calls for both.", "", [("get_weather", "{\"city\":\"Paris\"}"), ("get_time", "{\"timezone\":\"Asia/Tokyo\"}")],
            ),
            (
                "<|turn>model\n<|channel>thought\n<channel|>",
                "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|><|tool_call>call:get_time{timezone:<|\"|>Asia/Tokyo<|\"|>}<tool_call|>",
                "", "", [("get_weather", "{\"city\":\"Paris\"}"), ("get_time", "{\"timezone\":\"Asia/Tokyo\"}")],
            ),
            (
                "<|channel>thought\n",
                "The user is asking for the current weather in Paris and specifically requested to use the tool. I have already called the `get_weather` tool with `city=\"Paris\"` and received the response \"Sunny, 21 C\". Now I need to convey this information to the user.<channel|>The current weather in Paris is sunny with a temperature of 21°C.",
                "The user is asking for the current weather in Paris and specifically requested to use the tool. I have already called the `get_weather` tool with `city=\"Paris\"` and received the response \"Sunny, 21 C\". Now I need to convey this information to the user.", "The current weather in Paris is sunny with a temperature of 21°C.", Tuple{String, String}[],
            ),
            (
                "",
                "<|channel>thought\n<channel|>The weather in Paris right now is sunny and 21°C.",
                "", "The weather in Paris right now is sunny and 21°C.", Tuple{String, String}[],
            ),
        ]
        parsed = S.parse_reply(S.GemmaReply(), genprompt, text, rtools, false)
        @test (parsed.reasoning, parsed.content, [(c.name, c.arguments) for c in parsed.calls]) == (reasoning, content, calls)
        final, sreasoning, scontent, scalls, _ = accumulate(S.GemmaReply(), genprompt, text, rtools, 3)
        @test (sreasoning, scontent, scalls) == (reasoning, content, calls)
    end
    # A call cut off by the token limit keeps the name and the arguments so far.
    cut = S.parse_reply(S.QwenReply(), gp, "</think><tool_call>\n<function=get_weather>\n<parameter=city>\nPar", tools, false)
    @test cut.calls[1].name == "get_weather" && startswith(cut.calls[1].arguments, "{\"city\":\"Par")
end

@testitem "requests: the model file's sampling defaults" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    # As a GGUF stores them: Float32 and Int32 values, next to keys without a request field.
    md = Dict{String, Any}(
        "general.sampling.temp" => 1.0f0, "general.sampling.top_k" => Int32(20), "general.sampling.top_p" => 0.95f0,
        "general.sampling.penalty_last_n" => Int32(128), "general.sampling.xtc_probability" => 0.5f0,
        "general.architecture" => "qwen35",
    )
    g = S.gguf_sampling(md)
    @test g == Dict("temperature" => 1.0f0, "top_k" => 20, "top_p" => 0.95f0, "repeat_last_n" => 128, "xtc_probability" => 0.5f0)
    @test S.gguf_sampling(Dict{String, Any}("general.sampling.sequence" => "top_k;temperature", "general.sampling.mirostat" => Int32(2), "general.sampling.mirostat_tau" => 4.0f0)) ==
        Dict("samplers" => ["top_k", "temperature"], "mirostat" => 2, "mirostat_tau" => 4.0f0)
    @test S.gguf_sampling(Dict{String, Any}("general.sampling.penalty_last_n" => Int32(-1)))["repeat_last_n"] == 0
    @test isempty(S.gguf_sampling(Dict{String, Any}("general.architecture" => "qwen35")))

    # The request wins over an override file's setting, which wins over the file's.
    defaults = merge(g, Dict{String, Any}("top_k" => 30))
    @test S.sampling_params(defaults) == S.SamplingParams(temperature = 1.0, top_k = 30, top_p = 0.95, penalty_last_n = 128, xtc_probability = 0.5)
    spec = S.gen_spec(merge(defaults, JSON.parse("""{"temperature":0.6}""")))
    @test spec.sampling == S.SamplingParams(temperature = 0.6, top_k = 30, top_p = 0.95, penalty_last_n = 128, xtc_probability = 0.5)

    # /props reports the model's defaults.
    info = (; keep = 0, alias = "m", path = "/m.gguf", nctx = 4096, template = "", bos = "", eos = "", cache_types = ("f16", "f16"), speculative = false, sampling = S.sampling_params(defaults))
    p = JSON.parse(JSON.json(S.props_json(info, false)))["default_generation_settings"]["params"]
    @test p["temperature"] ≈ 1.0 && p["top_k"] == 30 && p["top_p"] ≈ 0.95 && p["min_p"] ≈ 0.05
end

@testitem "requests: qwen4exp's sampling defaults without thinking" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    gguf = Dict{String, Any}("temperature" => 1.0f0, "top_k" => 20, "top_p" => 0.95f0)
    qwen4 = Dict{String, Any}("general.architecture" => "qwen4exp")
    off = (; defaults = gguf, non_thinking = S.non_thinking_sampling(qwen4, Dict{String, Any}()))
    @test off.non_thinking == Dict("temperature" => 0.7, "top_p" => 0.8, "top_k" => 20, "presence_penalty" => 1.5)
    request(s) = JSON.parse(s)
    sampling(e, s) = S.gen_spec(S.with_defaults(e, request(s))).sampling
    nothink = S.SamplingParams(temperature = 0.7, top_k = 20, top_p = 0.8, presence_penalty = 1.5)
    think = S.SamplingParams(temperature = 1.0, top_k = 20, top_p = 0.95)
    msg = """"messages":[{"role":"user","content":"hi"}]"""

    # Every way to turn thinking off.
    for extra in (""""reasoning_effort":"none",""", """"reasoning_effort":"off",""", """"chat_template_kwargs":{"enable_thinking":false},""", """"chat_template_kwargs":{"reasoning_effort":"off"},""")
        @test sampling(off, "{$extra$msg}") == nothink
    end
    # Thinking on, or unspecified: the file's settings.
    for extra in ("", """"reasoning_effort":"high",""", """"chat_template_kwargs":{"enable_thinking":true},""")
        @test sampling(off, "{$extra$msg}") == think
    end
    # The server's template variables turn thinking off too, unless the request names an effort.
    served = (; defaults = merge(gguf, Dict("chat_template_kwargs" => Dict("enable_thinking" => false))), non_thinking = off.non_thinking)
    @test sampling(served, "{$msg}") == nothink
    @test sampling(served, """{"chat_template_kwargs":{"enable_thinking":true},$msg}""") == think

    # A field the client sends wins; the others take the non-thinking value.
    @test sampling(off, """{"reasoning_effort":"none","temperature":0.2,"presence_penalty":0,$msg}""") ==
        S.SamplingParams(temperature = 0.2, top_k = 20, top_p = 0.8, presence_penalty = 0)

    # Settings the operator's defaults name are left to them; other architectures have none.
    @test S.non_thinking_sampling(qwen4, Dict{String, Any}("temperature" => 0.1)) == Dict("top_p" => 0.8, "top_k" => 20, "presence_penalty" => 1.5)
    @test isempty(S.non_thinking_sampling(Dict{String, Any}("general.architecture" => "qwen35moe"), Dict{String, Any}()))
    # An engine without the field (or with none for its architecture) is unchanged.
    @test S.with_defaults((; defaults = gguf), request("""{"reasoning_effort":"none",$msg}""")) == merge(gguf, request("""{"reasoning_effort":"none",$msg}"""))
end

@testitem "requests: settings and the Anthropic mapping" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    spec = S.gen_spec(JSON.parse("{}"))
    @test spec.sampling == S.SamplingParams() && spec.max_tokens == -1 && isempty(spec.stops) && !spec.stream
    @test S.gen_spec(JSON.parse("{}")).seed != S.gen_spec(JSON.parse("{}")).seed # no seed: a random one

    body = JSON.parse(
        """{"temperature":0.2,"top_p":0.5,"top_k":10,"min_p":0.1,"repeat_penalty":1.1,"frequency_penalty":0.3,
        "presence_penalty":0.4,"seed":42,"max_completion_tokens":7,"max_tokens":9,"stop":["a","b"],"stream":true,
        "stream_options":{"include_usage":true},
        "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}"""
    )
    spec = S.gen_spec(body)
    @test spec.sampling == S.SamplingParams(temperature = 0.2, top_p = 0.5, top_k = 10, min_p = 0.1, repeat_penalty = 1.1, frequency_penalty = 0.3, presence_penalty = 0.4)
    @test spec.seed == 42 && spec.max_tokens == 7 && spec.stops == ["a", "b"] && spec.stream && spec.include_usage
    @test collect(keys(spec.tools)) == ["f"]
    body["tool_choice"] = "none"
    @test isempty(S.gen_spec(body).tools)
    @test S.gen_spec(JSON.parse("""{"stop":"x"}""")).stops == ["x"]
    @test_throws "'temperature' must be a number" S.gen_spec(JSON.parse("""{"temperature":"hot"}"""))
    @test_throws "'stop' must be a string" S.gen_spec(JSON.parse("""{"stop":3}"""))
    err = try
        S.gen_spec(JSON.parse("""{"tools":[{}]}"""))
    catch e
        e
    end
    @test err isa S.ApiError && err.status == 500 && err.message == "Failed to parse tools: Missing tool type: {}; tools = [\n  {}\n]"

    anth = JSON.parse(
        """{"model":"x","max_tokens":100,"system":[{"type":"text","text":"Be brief."},{"type":"text","text":" Really."}],
        "stop_sequences":["END"],"temperature":0.3,"stream":true,
        "tools":[{"name":"get_weather","description":"Weather.","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],
        "tool_choice":{"type":"any"},
        "messages":[
          {"role":"user","content":"Weather in Paris?"},
          {"role":"assistant","content":[{"type":"thinking","thinking":"Use the tool."},{"type":"text","text":"Checking."},
             {"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}]},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"Sunny"},{"type":"text","text":", 21 C"}]},
             {"type":"text","text":"Thanks."}]}
        ]}"""
    )
    oai = S.anthropic_to_openai(anth)
    @test oai["max_tokens"] == 100 && oai["stop"] == ["END"] && oai["temperature"] == 0.3 && oai["stream"] === true
    @test oai["tool_choice"] == "required"
    @test oai["tools"][1]["function"]["name"] == "get_weather"
    @test oai["tools"][1]["function"]["parameters"]["properties"]["city"]["type"] == "string"
    m = oai["messages"]
    @test [x["role"] for x in m] == ["system", "user", "assistant", "user", "tool"]
    @test m[1]["content"] == "Be brief. Really."
    @test m[3]["reasoning_content"] == "Use the tool." && m[3]["content"][1]["text"] == "Checking."
    @test m[3]["tool_calls"][1]["id"] == "toolu_1" && JSON.parse(m[3]["tool_calls"][1]["function"]["arguments"]) == Dict("city" => "Paris")
    @test m[4]["content"][1]["text"] == "Thanks."
    @test m[5]["tool_call_id"] == "toolu_1" && m[5]["content"] == "Sunny, 21 C"
    # The mapped request goes through the template context.
    ctx = template_context(oai)
    @test length(ctx["messages"]) == 5 && ctx["messages"][3]["tool_calls"][1]["function"]["arguments"]["city"] == "Paris"
    @test S.gen_spec(oai).stops == ["END"] && S.gen_spec(oai).max_tokens == 100

    @test_throws "'messages' is required" S.anthropic_to_openai(JSON.parse("{}"))
end

@testitem "responses and stream events" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    calls = [S.ToolCall("get_weather", "{\"city\":\"Paris\"}")]
    reply = S.ParsedReply("Think.", "Checking.", calls)
    ids = ["call_a"]
    nocalls = S.ToolCall[]

    r = S.chat_response("chatcmpl-1", "m", reply, ids, :stop, 10, 5)
    @test r["object"] == "chat.completion" && r["model"] == "m"
    ch = r["choices"][1]
    @test ch["finish_reason"] == "tool_calls"
    @test ch["message"]["content"] == "Checking." && ch["message"]["reasoning_content"] == "Think."
    @test ch["message"]["tool_calls"][1] == JSON.parse("""{"id":"call_a","type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":\\"Paris\\"}"}}""")
    @test r["usage"] == Dict("prompt_tokens" => 10, "completion_tokens" => 5, "total_tokens" => 15)
    plain = S.chat_response("id", "m", S.ParsedReply("", "Hi", nocalls), String[], :stop, 1, 1)
    @test plain["choices"][1]["finish_reason"] == "stop"
    @test !haskey(plain["choices"][1]["message"], "reasoning_content") && !haskey(plain["choices"][1]["message"], "tool_calls")
    @test S.chat_response("id", "m", S.ParsedReply("", "Hi", nocalls), String[], :length, 1, 1)["choices"][1]["finish_reason"] == "length"

    a = S.message_response("msg_1", "m", reply, ids, :stop, nothing, 10, 5)
    @test a["type"] == "message" && a["stop_reason"] == "tool_use" && isnothing(a["stop_sequence"])
    @test [b["type"] for b in a["content"]] == ["thinking", "text", "tool_use"]
    @test a["content"][3]["input"] == Dict("city" => "Paris") && a["content"][3]["id"] == "call_a"
    @test a["usage"] == Dict("input_tokens" => 10, "output_tokens" => 5)
    text_reply = S.ParsedReply("", "x", nocalls)
    @test S.message_response("m", "m", text_reply, String[], :stop, "END", 1, 1)["stop_reason"] == "stop_sequence"
    @test S.message_response("m", "m", text_reply, String[], :length, nothing, 1, 1)["stop_reason"] == "max_tokens"
    @test S.message_response("m", "m", text_reply, String[], :stop, nothing, 1, 1)["stop_reason"] == "end_turn"

    # SSE framing.
    @test S.sse(Dict("a" => 1)) == "data: {\"a\":1}\n\n"
    @test S.sse("[DONE]") == "data: [DONE]\n\n"
    @test S.sse("message_stop", Dict("type" => "message_stop")) == "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"

    # OpenAI chunks add up to the message.
    d = S.ReplyDiffer()
    chunks = [
        S.chunk_json("id", "m", S.advance!(d, S.ParsedReply("Th", "", nocalls))),
        S.chunk_json("id", "m", S.advance!(d, S.ParsedReply("Think.", "Che", [S.ToolCall("get_weather", "{")]))),
        S.chunk_json("id", "m", S.advance!(d, reply)),
    ]
    deltas = [c["choices"][1]["delta"] for c in chunks]
    @test join(get(x, "reasoning_content", "") for x in deltas) == "Think."
    @test join(get(x, "content", "") for x in deltas) == "Checking."
    tc = [t for x in deltas for t in get(x, "tool_calls", [])]
    @test iszero(tc[1]["index"]) && tc[1]["type"] == "function" && tc[1]["function"]["name"] == "get_weather" && tc[1]["id"] == d.ids[1]
    @test !haskey(tc[2], "id") && !haskey(tc[2]["function"], "name")
    @test join(t["function"]["arguments"] for t in tc) == "{\"city\":\"Paris\"}"
    @test S.chunk_json("id", "m", JSON.Object{String, Any}(), "stop")["choices"][1]["finish_reason"] == "stop"
    usage = S.usage_chunk_json("id", "m", 3, 4)
    @test isempty(usage["choices"]) && usage["usage"]["total_tokens"] == 7
    shrinking = S.ReplyDiffer()
    S.advance!(shrinking, S.ParsedReply("", "abc", nocalls))
    @test_throws "changed instead of growing" S.advance!(shrinking, S.ParsedReply("", "x", nocalls))

    # Anthropic stream: blocks open in order of appearance and close when the next kind starts.
    s = S.AnthropicStream("msg_1", "m")
    d = S.ReplyDiffer()
    out = S.message_start(s, 12)
    out *= S.block_events!(s, S.advance!(d, S.ParsedReply("Th", "", nocalls)))
    out *= S.block_events!(s, S.advance!(d, S.ParsedReply("Think.", "Che", nocalls)))
    out *= S.block_events!(s, S.advance!(d, reply))
    out *= S.message_stop(s, "tool_use", nothing, 5)
    events = [(m[1], JSON.parse(m[2])) for m in eachmatch(r"event: (\w+)\ndata: (.*)\n\n", out)]
    @test [e[1] for e in events] == [
        "message_start", "content_block_start", "content_block_delta", "content_block_delta", # thinking
        "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta", "content_block_delta", # signature, stop, text
        "content_block_stop", "content_block_start", "content_block_delta", "content_block_stop", # text stop, tool_use
        "message_delta", "message_stop",
    ]
    @test events[1][2]["message"]["usage"]["input_tokens"] == 12
    types = [get(get(e[2], "delta", Dict()), "type", "") for e in events]
    @test "signature_delta" in types && "thinking_delta" in types && "text_delta" in types && "input_json_delta" in types
    starts = [e[2] for e in events if e[1] == "content_block_start"]
    @test [(x["index"], x["content_block"]["type"]) for x in starts] == [(0, "thinking"), (1, "text"), (2, "tool_use")]
    @test starts[3]["content_block"]["name"] == "get_weather" && starts[3]["content_block"]["id"] == d.ids[1]
    @test events[end - 1][2]["delta"]["stop_reason"] == "tool_use" && events[end - 1][2]["usage"]["output_tokens"] == 5
    @test join(e[2]["delta"]["partial_json"] for e in events if get(get(e[2], "delta", Dict()), "type", "") == "input_json_delta") == "{\"city\":\"Paris\"}"
end

@testitem "command line arguments" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    path, o = S.parse_serve_args(["m.gguf"])
    @test path == "m.gguf" && isempty(o)
    path, o = S.parse_serve_args(["--port", "9000", "m.gguf", "--host=0.0.0.0", "--ctx", "4096", "--chunk=256", "--alias", "x", "--api-key", "k"])
    @test path == "m.gguf" && o == Dict(:port => 9000, :host => "0.0.0.0", :ctx => 4096, :chunk => 256, :alias => "x", :api_key => "k")
    path, o = S.parse_serve_args(["m.gguf", "--draft", "d.gguf", "--draft-max=3"])
    @test path == "m.gguf" && o == Dict(:draft => "d.gguf", :draft_max => 3)
    path, o = S.parse_serve_args(["m.gguf", "--ui", "/ui/dist"])
    @test path == "m.gguf" && o == Dict(:ui => "/ui/dist")
    @test_throws "--ui needs a value" S.parse_serve_args(["m.gguf", "--ui"])
    path, o = S.parse_serve_args(["m.gguf", "--chat-template-kwargs", "{\"enable_thinking\":false,\"n\":[1,2]}"])
    @test o[:chat_template_kwargs] == JSON.Object("enable_thinking" => false, "n" => [1, 2])
    path, o = S.parse_serve_args(["--models-dir", "d", "--chat-template-kwargs={\"a\":\"b\"}"])
    @test path === nothing && o[:chat_template_kwargs] == JSON.Object("a" => "b")
    # llama.cpp reads other JSON through its items: an array under its indices, a scalar under ""
    @test S.parse_serve_args(["m.gguf", "--chat-template-kwargs", "[7,8]"])[2][:chat_template_kwargs] == JSON.Object("0" => 7, "1" => 8)
    @test S.parse_serve_args(["m.gguf", "--chat-template-kwargs", "5"])[2][:chat_template_kwargs] == JSON.Object("" => 5)
    @test_throws "error while handling argument \"--chat-template-kwargs\"" S.parse_serve_args(["m.gguf", "--chat-template-kwargs", "notjson"])
    @test_throws "--chat-template-kwargs needs a value" S.parse_serve_args(["m.gguf", "--chat-template-kwargs"])
    @test S.parse_serve_args(["m.gguf", "--draft-max", "0"])[2][:draft_max] == 0
    @test_throws "--draft-max needs an integer of at least 0" S.parse_serve_args(["m.gguf", "--draft-max", "-1"])
    @test_throws "unknown option --bogus" S.parse_serve_args(["m.gguf", "--bogus", "1"])
    @test_throws "--port needs a positive integer" S.parse_serve_args(["m.gguf", "--port", "abc"])
    @test_throws "--port needs a value" S.parse_serve_args(["m.gguf", "--port"])
    @test_throws "serve needs a model file" S.parse_serve_args(["--port", "1"])
    @test_throws "unexpected argument b.gguf" S.parse_serve_args(["a.gguf", "b.gguf"])
    path, o = S.parse_serve_args(["m.gguf", "--ssl-cert", "c.crt", "--ssl-key=c.key", "--api-key-file", "k"])
    @test o == Dict(:ssl_cert => "c.crt", :ssl_key => "c.key", :api_key_file => "k")
    @test_throws "--ssl-cert and --ssl-key go together" S.parse_serve_args(["m.gguf", "--ssl-cert", "c.crt"])
    @test_throws "--ssl-cert and --ssl-key go together" S.parse_serve_args(["m.gguf", "--ssl-key", "c.key"])
    @test_throws "--api-key and --api-key-file exclude each other" S.parse_serve_args(["m.gguf", "--api-key", "a", "--api-key-file", "k"])
    path, o = S.parse_serve_args(["--models-dir", "/models", "--port", "443", "--chunk", "256"])
    @test isnothing(path) && o == Dict(:models_dir => "/models", :port => 443, :chunk => 256)
    @test_throws "give a model file or --models-dir, not both" S.parse_serve_args(["m.gguf", "--models-dir", "/models"])
    for flag in ("--ctx", "--alias", "--draft", "--draft-max")
        @test_throws "$flag applies to one model" S.parse_serve_args(["--models-dir", "/models", flag, "2"])
    end
    @test_throws "serve needs a model file or --models-dir" S.parse_serve_args(String[])
    path, o = S.parse_serve_args(["m.gguf", "--cache-type-k", "q8_0", "--cache-type-v=q4_0"])
    @test o == Dict(:cache_type_k => "q8_0", :cache_type_v => "q4_0")
    @test_throws "unknown cache type \"q3\"" S.parse_serve_args(["m.gguf", "--cache-type-k", "q3"])
    for name in ("f16", "f32", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "f8_e4m3")
        @test S.check_cache_format(S.cache_format(name)) === S.cache_format(name)
    end
    @test_throws "cache type bf16 is not supported (supported: f16, f32, f8_e4m3, iq4_nl, q4_0, q4_1, q5_0, q5_1, q8_0)" S.check_cache_format(S.cache_format("bf16"))
    redirect_stderr(devnull) do
        redirect_stdout(devnull) do
            @test S.run_cli(String[]) == 2
            @test iszero(S.run_cli(["--help"]))
            @test iszero(S.run_cli(["serve", "--help"]))
            @test S.run_cli(["frobnicate"]) == 2
            @test S.run_cli(["serve", "--port", "x", "m.gguf"]) == 2
            @test S.run_cli(["serve", "/nonexistent/model.gguf"]) == 1
            @test S.run_cli(["serve", "--draft", "/nonexistent/draft.gguf", @__FILE__]) == 1
            @test S.run_cli(["serve", "--draft-max", "2", @__FILE__]) == 2
            @test S.run_cli(["serve", "--ssl-cert", "/nonexistent.crt", "--ssl-key", "/nonexistent.key", @__FILE__]) == 2
            @test S.run_cli(["serve", "--models-dir", "/nonexistent"]) == 1
            mktempdir() do dir
                @test S.run_cli(["serve", "--models-dir", dir]) == 2 # no models in it
            end
        end
    end
end

@testitem "ANVILLM_DEVICE=cudax is refused naming amdgpu, cuda and metal" begin
    using AnviLLMServer
    const S = AnviLLMServer

    withenv("ANVILLM_DEVICE" => "cudax") do
        @test_throws "ANVILLM_DEVICE is \"cudax\", not one of \"amdgpu\", \"cuda\", \"metal\"" S.load_device_package()
    end
    # The package of a valid value that is not installed is named with the variable.
    if isnothing(Base.find_package("CUDA"))
        withenv("ANVILLM_DEVICE" => "cuda") do
            @test_throws "ANVILLM_DEVICE is \"cuda\" but its package CUDA cannot be loaded" S.load_device_package()
        end
    end
end

@testitem "a device package whose extension sets no device is reported" begin
    using AnviLLMServer
    const S = AnviLLMServer

    saved = S.DEVICE[]
    pkgs = copy(S.DEVICE_PACKAGES)
    try
        S.DEVICE[] = nothing
        # Base64 loads, and no extension of it sets the device.
        S.DEVICE_PACKAGES["amdgpu"] = Base.PkgId(Base.UUID("2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"), "Base64")
        withenv("ANVILLM_DEVICE" => "amdgpu") do
            @test_throws "ANVILLM_DEVICE is \"amdgpu\" and Base64 is loaded, but its extension AnviLLMServerBase64Ext did not set the device" S.load_device_package()
        end
    finally
        merge!(empty!(S.DEVICE_PACKAGES), pkgs)
        S.DEVICE[] = saved
    end
end

@testitem "an engine without a loaded device package names ANVILLM_DEVICE" begin
    using AnviLLMServer
    const S = AnviLLMServer

    saved = S.DEVICE[]
    try
        S.DEVICE[] = nothing
        withenv("ANVILLM_DEVICE" => "cuda") do
            @test_throws "ANVILLM_DEVICE is \"cuda\" but no device package is loaded" S.Engine("/nonexistent/model.gguf")
        end
        withenv("ANVILLM_DEVICE" => nothing) do
            @test_throws "ANVILLM_DEVICE is \"amdgpu\" but no device package is loaded" S.Engine("/nonexistent/model.gguf")
        end
    finally
        S.DEVICE[] = saved
    end
end

@testitem "TLS and API key options" begin
    using AnviLLMServer, HTTP, MbedTLS, Sockets
    const S = AnviLLMServer

    mktempdir() do dir
        crt, key, keyfile = joinpath(dir, "s.crt"), joinpath(dir, "s.key"), joinpath(dir, "apikey")
        run(pipeline(`openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj /CN=localhost -addext subjectAltName=DNS:localhost,IP:127.0.0.1 -keyout $key -out $crt`; stderr = devnull))
        write(keyfile, "secret\n")

        @test S.serve_credentials("k", nothing, nothing, nothing) == ("k", nothing)
        @test S.serve_credentials(nothing, keyfile, nothing, nothing) == ("secret", nothing)
        @test S.serve_credentials(nothing, nothing, crt, key)[2] isa MbedTLS.SSLConfig
        @test_throws "give api_key or api_key_file, not both" S.serve_credentials("k", keyfile, nothing, nothing)
        @test_throws "go together" S.serve_credentials(nothing, nothing, crt, nothing)
        @test_throws "go together" S.serve_credentials(nothing, nothing, nothing, key)
        @test_throws "no such file" S.serve_credentials(nothing, nothing, joinpath(dir, "none.crt"), key)
        write(keyfile, "\n")
        @test_throws "is empty" S.serve_credentials(nothing, keyfile, nothing, nothing)

        # The configuration serves HTTPS through HTTP.serve!, as `serve` does.
        port = let l = Sockets.listen(IPv4("127.0.0.1"), 0)
            p = Int(getsockname(l)[2])
            close(l)
            p
        end
        _, sslconfig = S.serve_credentials(nothing, nothing, crt, key)
        server = HTTP.serve!(h -> (HTTP.setstatus(h, 200); HTTP.startwrite(h); write(h, "ok")), "127.0.0.1", port; stream = true, verbose = -1, sslconfig)
        try
            r = HTTP.get("https://127.0.0.1:$port/"; require_ssl_verification = false, retry = false)
            @test r.status == 200 && String(r.body) == "ok"
            @test_throws Exception HTTP.get("http://127.0.0.1:$port/"; retry = false, readtimeout = 3)
        finally
            close(server)
        end
    end
end

@testitem "llama.cpp web UI: props, models, disabled features, static files" begin
    using AnviLLMServer, HTTP, JSON, Sockets
    const S = AnviLLMServer

    gzip(s) = read(pipeline(IOBuffer(s), `gzip -c`))
    gunzip(b) = String(read(pipeline(IOBuffer(b), `gzip -dc`)))

    struct FakeEngine end
    S.model_info(::FakeEngine) = (; keep = 0, alias = "m", path = "/models/m.gguf", nctx = 4096, template = "{{ messages }}", bos = "<s>", eos = "</s>", cache_types = ("q8_0", "q4_0"), speculative = true, sampling = S.SamplingParams())

    p = JSON.parse(JSON.json(S.props_json(S.model_info(FakeEngine()), true)))
    @test p["role"] == "model" && p["model_alias"] == "m" && p["model_path"] == "/models/m.gguf"
    @test p["cache_type_k"] == "q8_0" && p["cache_type_v"] == "q4_0"
    @test p["default_generation_settings"]["n_ctx"] == 4096 && p["default_generation_settings"]["speculative"] === true
    @test p["default_generation_settings"]["params"]["top_k"] == 40 && p["default_generation_settings"]["params"]["temperature"] ≈ 0.8
    @test p["modalities"] == Dict("vision" => false, "video" => false, "audio" => false)
    @test p["chat_template"] == "{{ messages }}" && p["build_info"] == S.build_info() && startswith(p["build_info"], "anvillm ")
    @test p["ui"] === true && p["cors_proxy_enabled"] === false
    @test JSON.parse(JSON.json(S.props_json(S.model_info(FakeEngine()), false)))["ui"] === false
    m = JSON.parse(JSON.json(S.models_json(S.model_info(FakeEngine()))))
    @test m["data"][1]["id"] == "m" && m["data"][1]["meta"]["n_ctx"] == 4096 && m["models"][1]["name"] == "m"

    mktempdir() do dir
        mkpath(joinpath(dir, "ui", "_gzip", "_app", "immutable"))
        mkpath(joinpath(dir, "ui", "_app", "immutable"))
        ui = joinpath(dir, "ui")
        write(joinpath(ui, "index.html"), "<html>plain</html>")
        write(joinpath(ui, "_app", "immutable", "a.js"), "plain js")
        write(joinpath(ui, "other.txt"), "no gzip copy")
        write(joinpath(ui, "_gzip", "index.html"), gzip("<html>gz</html>"))
        write(joinpath(ui, "_gzip", "_app", "immutable", "a.js"), gzip("gz js"))
        write(joinpath(dir, "secret.txt"), "secret")
        symlink(joinpath(dir, "secret.txt"), joinpath(ui, "link.txt"))
        root = S.ui_root(ui)

        @test S.ui_root(nothing) === nothing
        @test_throws "no index.html" S.ui_root(dir)
        a = S.ui_asset(root, "/", true)
        @test a.gzip && a.type == "text/html; charset=utf-8" && a.file == joinpath(root, "_gzip", "index.html")
        a = S.ui_asset(root, "/", false)
        @test !a.gzip && a.file == joinpath(root, "index.html")
        @test S.ui_asset(root, "/other.txt", true).file == joinpath(root, "other.txt") && !S.ui_asset(root, "/other.txt", true).gzip
        @test S.ui_asset(root, "/_app/immutable/a.js", true).type == "text/javascript; charset=utf-8"
        for bad in ("/missing.js", "/_gzip/index.html", "/../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt", "/_app/../../secret.txt", "/link.txt", "/_app", "/a\0b")
            @test isnothing(S.ui_asset(root, bad, true))
        end

        port = let l = Sockets.listen(IPv4("127.0.0.1"), 0)
            p = Int(getsockname(l)[2])
            close(l)
            p
        end
        worker = S.Worker(FakeEngine())
        server = HTTP.serve!(h -> S.handle(worker, "secret", root, h), "127.0.0.1", port; stream = true, verbose = -1)
        url = "http://127.0.0.1:$port"
        get(path, headers = []) = HTTP.get(url * path, headers; status_exception = false, retry = false, decompress = false)
        try
            # UI files need no key.
            r = get("/", ["Accept-Encoding" => "gzip"])
            @test r.status == 200 && HTTP.header(r, "Content-Encoding") == "gzip" && gunzip(r.body) == "<html>gz</html>"
            @test HTTP.header(r, "Cross-Origin-Opener-Policy") == "same-origin"
            r = get("/")
            @test r.status == 200 && isempty(HTTP.header(r, "Content-Encoding")) && String(r.body) == "<html>plain</html>"
            r = get("/_app/immutable/a.js", ["Accept-Encoding" => "gzip"])
            @test occursin("immutable", HTTP.header(r, "Cache-Control"))
            @test get("/%2e%2e/secret.txt").status == 401 # not a UI file, so it needs the key
            @test get("/%2e%2e/secret.txt", ["Authorization" => "secret"]).status == 404
            # API routes keep the key.
            @test get("/props").status == 401
            @test get("/v1/models").status == 401
            @test get("/tools").status == 401
            @test get("/health").status == 200
            r = get("/props?autoload=false", ["Authorization" => "secret"])
            @test r.status == 200 && JSON.parse(String(r.body))["model_alias"] == "m"
            @test JSON.parse(String(get("/v1/models", ["x-api-key" => "secret"]).body))["data"][1]["id"] == "m"
            for path in ("/tools", "/cors-proxy")
                r = get(path, ["Authorization" => "Bearer secret"])
                @test r.status == 403
                e = JSON.parse(String(r.body))["error"]
                @test e["message"] == "this feature is disabled" && e["type"] == "feature_disabled"
                r = HTTP.post(url * path, ["Authorization" => "secret"], "{}"; status_exception = false, retry = false)
                @test r.status == 403
            end
            r = HTTP.post(url * "/v1/streams/lookup", ["Authorization" => "secret"], """{"conversation_ids":["a"]}"""; retry = false)
            @test JSON.parse(String(r.body)) == []
        finally
            close(server)
            close(worker.jobs)
        end
    end
end

@testmodule RouterFiles begin
    using GGUFForge, TOML

    # A small GGUF file of architecture `arch` with `blocks` blocks, `nextn` of them
    # next-token-prediction blocks, and a tensor for each block in `tensor_blocks`
    # (`blk.L.nextn.eh_proj.weight` for the prediction blocks).
    function qwen_file(
            path; arch = "qwen35", blocks = 4, nextn = 0, tensor_blocks = 0:(blocks - 1), template = true,
            name = "test model", vocab = 8, extra = Pair{String, Any}[],
        )
        a(k) = "$arch.$k"
        kvs = Pair{String, Any}[
            "general.architecture" => arch, "general.name" => name,
            a("block_count") => UInt32(blocks), a("context_length") => UInt32(65536), a("embedding_length") => UInt32(64),
            a("feed_forward_length") => UInt32(128), a("attention.head_count") => UInt32(4), a("attention.head_count_kv") => UInt32(2),
            a("attention.key_length") => UInt32(32), a("attention.value_length") => UInt32(32), a("full_attention_interval") => UInt32(4),
            a("ssm.conv_kernel") => UInt32(4), a("ssm.group_count") => UInt32(2), a("ssm.inner_size") => UInt32(64),
            a("ssm.state_size") => UInt32(16), a("ssm.time_step_rank") => UInt32(4),
            "tokenizer.ggml.tokens" => ["t$i" for i in 1:vocab],
        ]
        nextn > 0 && push!(kvs, a("nextn_predict_layers") => UInt32(nextn))
        template && push!(kvs, "tokenizer.chat_template" => "{{ messages }}")
        append!(kvs, extra)
        tensors = Pair{String, Any}[]
        for L in tensor_blocks
            push!(tensors, (L >= blocks - nextn ? "blk.$L.nextn.eh_proj.weight" : "blk.$L.attn_norm.weight") => ones(Float32, 64))
        end
        mkpath(dirname(path))
        return GGUFForge.write_gguf(path, kvs, tensors)
    end

    write_toml(path, d) = open(io -> TOML.print(io, d), path, "w")
end

@testitem "router: model discovery, draft files and override files" setup = [RouterFiles] begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer
    using .RouterFiles: qwen_file, write_toml

    mktempdir() do dir
        qwen_file(joinpath(dir, "A-Q4_K_M.gguf"); name = "a model")
        # A draft-only file for A: block 4 only; matched by its name (general.name differs).
        qwen_file(joinpath(dir, "mtp", "mtp-A-Q8_0.gguf"); blocks = 5, nextn = 1, tensor_blocks = [4], name = "draft")
        # Its own prediction block.
        qwen_file(joinpath(dir, "sub", "B-Q4_K_M.gguf"); blocks = 5, nextn = 1)
        # Matched by general.name, whatever the file names.
        qwen_file(joinpath(dir, "C.gguf"); name = "the c model")
        qwen_file(joinpath(dir, "other-draft.gguf"); blocks = 5, nextn = 1, tensor_blocks = [4], name = "the c model")
        # A qwen35moe model with its own block: one proposal.
        qwen_file(joinpath(dir, "M.gguf"); arch = "qwen35moe", blocks = 5, nextn = 1)
        # A draft file whose shape differs from every model: never chosen.
        qwen_file(joinpath(dir, "mtp-Z.gguf"); blocks = 9, nextn = 1, tensor_blocks = [8])
        qwen_file(joinpath(dir, "Z.gguf"); vocab = 9)
        # A split model: one entry named after the first shard, the other shard skipped.
        split_kv(no) = Pair{String, Any}["split.no" => UInt16(no), "split.count" => UInt16(2), "split.tensors.count" => Int32(4)]
        qwen_file(joinpath(dir, "split", "S-00001-of-00002.gguf"); tensor_blocks = 0:1, extra = split_kv(0))
        qwen_file(joinpath(dir, "split", "S-00002-of-00002.gguf"); tensor_blocks = 2:3, extra = split_kv(1))
        # Files that are not models: a projector, no template, an architecture without a
        # recipe, a file of prediction blocks only (as gemma4-assistant), a broken file.
        qwen_file(joinpath(dir, "mmproj-A-F16.gguf"))
        qwen_file(joinpath(dir, "notemplate.gguf"); template = false)
        qwen_file(joinpath(dir, "llama.gguf"); arch = "llama")
        qwen_file(joinpath(dir, "assistant.gguf"); blocks = 4, nextn = 4)
        write(joinpath(dir, "broken.gguf"), "not a gguf")
        write(joinpath(dir, "readme.txt"), "x")

        log = IOBuffer()
        entries = S.discover_models(dir; log)
        text = String(take!(log))
        byid = Dict(e.id => e for e in entries)
        @test sort(collect(keys(byid))) == ["A-Q4_K_M", "B-Q4_K_M", "C", "M", "S", "Z"]
        @test byid["A-Q4_K_M"].draft == joinpath(dir, "mtp", "mtp-A-Q8_0.gguf") && byid["A-Q4_K_M"].draft_max == 3
        @test byid["B-Q4_K_M"].draft == joinpath(dir, "sub", "B-Q4_K_M.gguf") && byid["B-Q4_K_M"].draft_max == 3
        @test byid["C"].draft == joinpath(dir, "other-draft.gguf")
        @test byid["M"].draft == joinpath(dir, "M.gguf") && byid["M"].draft_max == 1
        @test isnothing(byid["Z"].draft) && iszero(byid["Z"].draft_max)
        @test byid["S"].path == joinpath(dir, "split", "S-00001-of-00002.gguf") && byid["S"].arch == "qwen35"
        @test byid["S"].layout.weights == 4 * 64 * 4 # the tensors of both shards
        @test occursin("skipping $(joinpath(dir, "split", "S-00002-of-00002.gguf")): shard 2 of a split model", text)
        @test byid["A-Q4_K_M"].trained == 65536 && byid["A-Q4_K_M"].arch == "qwen35"
        for (file, reason) in (
                "mmproj-A-F16.gguf" => "a multimodal projector", "notemplate.gguf" => "no chat template",
                "llama.gguf" => "no recipe for architecture llama", "broken.gguf" => "",
            )
            @test occursin("skipping $(joinpath(dir, file)): $reason", text)
        end
        @test !occursin("assistant.gguf", text) && !occursin("readme", text) # draft files and other files are not reported
        # A separate draft file's tensors count with the model's.
        @test byid["A-Q4_K_M"].layout.weights == S.tensor_bytes(S.read_gguf(joinpath(dir, "A-Q4_K_M.gguf"))) + S.tensor_bytes(S.read_gguf(joinpath(dir, "mtp", "mtp-A-Q8_0.gguf")))

        @test S.gguf_role("x.gguf", S.read_gguf(joinpath(dir, "assistant.gguf"))) == (:draft, "holds only next-token-prediction blocks")
        @test S.base_name("/m/Swift-1.5-Qwen3.8-27B-Uncensored-Dynamic-MTP-UD-Q4_K_XL.gguf") == "Swift-1.5-Qwen3.8-27B-Uncensored-Dynamic-MTP"
        @test S.base_name("mtp-Qwen3.8-27B-pi-Q8_0.gguf") == "mtp-Qwen3.8-27B-pi" && S.base_name("gemma4-v2-Q6_K.gguf") == "gemma4-v2"

        # Two draft files that both match: no default.
        qwen_file(joinpath(dir, "mtp-A-Q4_K_M.gguf"); blocks = 5, nextn = 1, tensor_blocks = [4])
        @test isnothing(only(e for e in S.discover_models(dir) if e.id == "A-Q4_K_M").draft)
        rm(joinpath(dir, "mtp-A-Q4_K_M.gguf"))

        # Override files.
        write_toml(
            joinpath(dir, "sub", "B-Q4_K_M.anvillm.toml"),
            Dict("alias" => "bee", "ctx" => 8192, "draft_max" => 2, "sampling" => Dict("temperature" => 0.3, "top_k" => 20)),
        )
        write_toml(joinpath(dir, "C.anvillm.toml"), Dict("draft" => false, "cache_type_k" => "f32", "cache_type_v" => "f32"))
        write_toml(joinpath(dir, "Z.anvillm.toml"), Dict("draft" => "mtp/missing.gguf"))
        write(joinpath(dir, "mtp", "A.vocab.txt"), "5\n0\n")
        write_toml(joinpath(dir, "M.anvillm.toml"), Dict("draft" => "../$(basename(dir))/mtp/mtp-A-Q8_0.gguf", "draft_max" => 4, "draft_vocab" => "mtp/A.vocab.txt"))
        entries = S.discover_models(dir)
        byid = Dict(e.id => e for e in entries)
        b = byid["bee"]
        @test b.aliases == ["B-Q4_K_M"] && b.ctx == 8192 && b.draft_max == 2 && b.sampling == Dict("temperature" => 0.3, "top_k" => 20)
        @test isnothing(byid["C"].draft) && iszero(byid["C"].draft_max)
        # Float32 caches add the Float16 caches' bytes again to each position.
        c = byid["C"]
        @test c.cache_k === c.cache_v === S.AnviLLM.F32Format() && b.cache_k === b.cache_v === S.AnviLLM.F16Format()
        cf = S.read_gguf(c.path)
        full = filter(a -> iszero(a.window), first(S.layer_shapes(cf.metadata)))
        @test c.layout.per_position - S.memory_layout(cf).per_position == sum(a -> 2 * 2 * a.hd * a.nkv, full)
        @test occursin("the draft file $(joinpath(dir, "mtp", "missing.gguf")) does not exist", byid["Z"].error)
        @test byid["M"].draft == joinpath(dir, "mtp", "mtp-A-Q8_0.gguf") && byid["M"].draft_max == 4
        @test byid["M"].draft_vocab == joinpath(dir, "mtp", "A.vocab.txt") && isnothing(b.draft_vocab)

        # The expert host tier and the prompt cache share the host budget; the override file holds the tier options.
        sfile = joinpath(dir, "split", "S.anvillm.toml")
        write_toml(sfile, Dict("expert_host_mib" => 10000, "cache_ram_mib" => 8192))
        s = only(e for e in S.discover_models(dir) if e.id == "S")
        @test occursin("expert_host_mib = 10000", s.error) && occursin("host_budget_mib = 16384", s.error)
        s = only(e for e in S.discover_models(dir; host_budget_mib = 20000) if e.id == "S")
        @test s.expert_host_mib == 10000 && iszero(s.expert_static_mib) && isnothing(s.expert_calibration) && s.expert_disk_cache_mib == AnviLLM.DEFAULT_DISK_CACHE_MIB
        @test !occursin("host_budget_mib", something(s.error, ""))
        write_toml(sfile, Dict("expert_host_mib" => 10000, "expert_disk_cache_mib" => 0))
        @test iszero(only(e for e in S.discover_models(dir) if e.id == "S").expert_disk_cache_mib)
        rm(sfile)

        bad = joinpath(dir, "bad.toml")
        write_toml(bad, Dict("contxt" => 1))
        @test_throws "unknown key contxt" S.read_override(bad)
        write_toml(bad, Dict("ctx" => 0))
        @test_throws "ctx must be a positive integer" S.read_override(bad)
        write_toml(bad, Dict("sampling" => Dict("temp" => 1)))
        @test_throws "unknown sampling key temp" S.read_override(bad)
        write_toml(bad, Dict("sampling" => Dict("top_p" => "high")))
        @test_throws "sampling.top_p must be a number" S.read_override(bad)
        for v in (-1, 1.5, 2^31)
            write_toml(bad, Dict("sampling" => Dict("repeat_last_n" => v)))
            @test_throws "sampling.repeat_last_n must be an integer from 0" S.read_override(bad)
        end
        write_toml(bad, Dict("sampling" => Dict("repeat_last_n" => 0)))
        @test S.read_override(bad)["sampling"]["repeat_last_n"] == 0
        write_toml(bad, Dict("draft" => 3))
        @test_throws "draft must be a file name or false" S.read_override(bad)
        write_toml(bad, Dict("draft_vocab" => "none.txt"))
        @test_throws "the draft vocabulary file $(joinpath(dir, "none.txt")) does not exist" S.read_override(bad)
        write_toml(bad, Dict("cache_type_k" => "q3"))
        @test_throws "unknown cache_type_k \"q3\"" S.read_override(bad)
        write_toml(bad, Dict("cache_type_v" => 8))
        @test_throws "cache_type_v must be a string" S.read_override(bad)
        write_toml(bad, Dict("expert_cache_mib" => 0))
        @test_throws "expert_cache_mib must be a positive integer" S.read_override(bad)
        write_toml(bad, Dict("expert_cache_mib" => 2048))
        @test S.read_override(bad) == Dict("expert_cache_mib" => 2048)
        for k in ("expert_static_mib", "expert_host_mib", "expert_disk_cache_mib")
            write_toml(bad, Dict(k => -1))
            @test_throws "$k must be a non-negative integer" S.read_override(bad)
            write_toml(bad, Dict(k => 1.5))
            @test_throws "$k must be a non-negative integer" S.read_override(bad)
        end
        write_toml(bad, Dict("expert_calibration" => "none.bin"))
        @test_throws "the expert calibration file $(joinpath(dir, "none.bin")) does not exist" S.read_override(bad)
        write(joinpath(dir, "cal.bin"), "x")
        write_toml(bad, Dict("expert_static_mib" => 0, "expert_host_mib" => 4096, "expert_calibration" => "cal.bin"))
        @test S.read_override(bad) == Dict("expert_static_mib" => 0, "expert_host_mib" => 4096, "expert_calibration" => joinpath(dir, "cal.bin"))
        write(bad, "ctx = ")
        @test_throws ArgumentError S.read_override(bad)

        # Two models answering to one name.
        write_toml(joinpath(dir, "C.anvillm.toml"), Dict("alias" => "bee"))
        @test_throws "two models answer to \"bee\"" S.discover_models(dir)
        @test_throws "no such directory" S.discover_models(joinpath(dir, "none"))
    end
end

@testitem "router: context arithmetic" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    # A qwen35 model: 8 blocks, every 4th full attention (2 layers), the rest delta nets.
    md = Dict{String, Any}(
        "general.architecture" => "qwen35", "qwen35.block_count" => 8, "qwen35.embedding_length" => 256,
        "qwen35.feed_forward_length" => 512, "qwen35.attention.head_count" => 4, "qwen35.attention.head_count_kv" => 2,
        "qwen35.attention.key_length" => 128, "qwen35.full_attention_interval" => 4, "qwen35.ssm.conv_kernel" => 4,
        "qwen35.ssm.group_count" => 2, "qwen35.ssm.inner_size" => 512, "qwen35.ssm.state_size" => 128,
        "qwen35.ssm.time_step_rank" => 4, "tokenizer.ggml.tokens" => fill("t", 1000),
    )
    attention, recurrent = S.layer_shapes(md)
    @test attention == fill((; hd = 128, nh = 4, nkv = 2, window = 0), 2)
    @test recurrent == fill(4 * (3 * (2 * 2 * 128 + 4 * 128) + 4 * 128 * 128), 6)
    # Keys and values of 2 heads of 128 Float16 values per layer and position, and the scores
    # scratch: 8 tokens × 4 heads × (128 + 2) Float32 per 64 positions.
    scores = 4 * 8 * 4 * 130
    @test AnviLLM.attention_scratch_length(128, 4, 128; tokens = 8) * 4 - AnviLLM.attention_scratch_length(64, 4, 128; tokens = 8) * 4 == scores
    pp, fixed = S.state_layout(attention, recurrent, 512, 5)
    @test pp == 2 * (2 * 2 * 128 * 2) + cld(scores, 64)
    @test fixed == 5 * 6 * recurrent[1] + scores

    # Quantized caches: a row of 128 values is 4 blocks, 34 bytes each in Q8_0 and 18 in Q4_0.
    # The prompt's staging adds two Float16 rings of STAGE_POSITIONS × 2 heads × 128 values
    # and the kept values of 512 tokens × 4 heads × (128 + 2).
    pq, fq = S.state_layout(attention, recurrent, 512, 5; cache_k = AnviLLM.Q8_0Format(), cache_v = AnviLLM.Q4_0Format())
    @test pq == 2 * (2 * (4 * 34 + 4 * 18)) + cld(scores, 64)
    @test fq == fixed + 2 * 2 * AnviLLM.STAGE_POSITIONS * 2 * 128 + 4 * 512 * 4 * (128 + 2)
    # FP8 is one byte per value, with no scale.
    p8, f8 = S.state_layout(attention, recurrent, 512, 5; cache_k = AnviLLM.F8E4M3Format(), cache_v = AnviLLM.F8E4M3Format())
    @test p8 == 2 * (2 * (128 + 128)) + cld(scores, 64)
    @test f8 == fq

    # With a draft head: one more full-attention layer, its scratch, and a trail of 3 + 1.
    f = (; metadata = md, tensor_infos = [])
    l0 = S.memory_layout(f; chunk = 512, snapshots = 4)
    l3 = S.memory_layout(f; chunk = 512, snapshots = 4, draft_max = 3)
    @test l0.per_position == pp && l0.fixed == fixed + S.scratch_bytes(md, 512, 0)
    hp, hf = S.state_layout(attention[1:1], Int[], 512, 1)
    @test l3.per_position == pp + hp
    @test l3.fixed == 9 * 6 * recurrent[1] + scores + S.scratch_bytes(md, 512, 3) + hf + S.scratch_bytes(md, 512, 0)
    @test S.scratch_bytes(md, 512, 3) == 4 * (512 * (8 * 256 + 2 * 1024) + 1000 * 6)

    # Sliding-window layers hold window + chunk - 1 positions whatever the context.
    g = Dict{String, Any}(
        "general.architecture" => "gemma4", "gemma4.block_count" => 4, "gemma4.attention.head_count" => 8,
        "gemma4.attention.head_count_kv" => Int32[4, 4, 4, 1], "gemma4.attention.key_length" => 512,
        "gemma4.attention.key_length_swa" => 256, "gemma4.attention.sliding_window" => 1024,
        "gemma4.attention.sliding_window_pattern" => Bool[1, 1, 1, 0],
    )
    attention, recurrent = S.layer_shapes(g)
    @test attention == [fill((; hd = 256, nh = 8, nkv = 4, window = 1024), 3); (; hd = 512, nh = 8, nkv = 1, window = 0)]
    @test isempty(recurrent)
    pp, fixed = S.state_layout(attention, recurrent, 512, 1)
    gscores = 4 * 8 * 8 * 514
    @test pp == 2 * 2 * 512 * 1 + cld(gscores, 64)
    @test fixed == 3 * 2 * 2 * 256 * 4 * 1535 + gscores + 4 * AnviLLM.attention_scratch_length(1535, 8, 256; tokens = 8)
    @test_throws "no memory layout for architecture llama" S.layer_shapes(Dict{String, Any}("general.architecture" => "llama", "llama.attention.head_count" => 1, "llama.attention.head_count_kv" => 1))

    # fit_context: free memory less the margin, the fixed part and (unless loaded) the weights
    # with WEIGHTS_SLACK, over the per-position bytes, down to a multiple of 4096, at most the
    # trained context.
    GiB = 2^30
    l = S.MemoryLayout(10GiB, 64 * 1024, GiB)
    @test S.fit_context(20GiB, l; margin = GiB, trained = 1 << 20, loaded = true) == 18 * 16384 - 18 * 16384 % 4096
    @test S.fit_context(20GiB, l; margin = GiB, trained = 1 << 20) == (20 - 1 - 1 - 10 - 1) * 16384
    @test S.fit_context(20GiB, l; margin = GiB, trained = 65536) == 65536
    @test S.fit_context(13GiB + 300 * 1024^2, l; margin = GiB, trained = 1 << 20) == 4096 # 300 MiB: 4800 positions
    @test_throws "the model does not fit: 13.0 GiB of device memory are free; its weights take 10.0 GiB" S.fit_context(13GiB, l; margin = GiB, trained = 1 << 20)
    @test S.fit_context(GiB + 64 * 1024 * 2100 + GiB, l; margin = GiB, trained = 2048, loaded = true) == 2048 # a trained context below 4096
    @test S.state_bytes(l, 100) == GiB + 100 * 64 * 1024
    # check_state_fits: the states for ctx and the margin must fit in the free memory beside the
    # loaded weights, which are not counted again.
    @test S.check_state_fits(l, 16384, 2GiB + 16384 * 64 * 1024; margin = GiB) == 16384
    # The service margin: the measured slack beyond the states plus the reserve left unused; a
    # context fit after loading leaves at least that much free.
    @test S.MARGIN == S.STATE_SLACK + S.DEVICE_RESERVE
    ctx = S.fit_context(20GiB, l; margin = S.MARGIN, trained = 1 << 20, loaded = true)
    @test 20GiB - S.state_bytes(l, ctx) >= S.MARGIN > 20GiB - S.state_bytes(l, ctx + 4096)
    @test_throws "ctx 16385 needs 3.0 GiB of device memory beside the weights, with 1.0 GiB kept free; 3.0 GiB are free" S.check_state_fits(l, 16385, 3GiB; margin = GiB)
end

@testmodule FakeRouter begin
    using AnviLLMServer, HTTP, JSON, Sockets
    const S = AnviLLMServer

    struct FakeEngine
        id::String
        nctx::Int
        log::Vector{String} # "close ID" when closed
    end
    FakeEngine(id, nctx) = FakeEngine(id, nctx, String[])
    Base.close(e::FakeEngine) = push!(e.log, "close $(e.id)")
    S.model_info(e::FakeEngine) = (; keep = 0, alias = e.id, path = "/m/$(e.id).gguf", nctx = e.nctx, template = "{{ m }}", bos = "", eos = "", cache_types = ("f16", "f16"), speculative = false, sampling = S.SamplingParams())
    S.chat_completions(e::FakeEngine, r, body) = S.send_json!(r, 200, Dict("model" => e.id, "temperature" => get(body, "temperature", nothing)))
    S.messages(e::FakeEngine, r, body) = S.send_json!(r, 200, Dict("type" => "message", "model" => e.id))

    entry(id; aliases = String[], error = nothing, ctx = nothing) =
        S.ModelEntry(id, aliases, "/m/$id.gguf", "qwen35", nothing, 0, ctx, 65536, S.MemoryLayout(2^30, 1024, 2^20), Dict{String, Any}(), error, S.AnviLLM.F16Format(), S.AnviLLM.F16Format(), nothing, false, 0, nothing)

    function free_port()
        l = Sockets.listen(IPv4("127.0.0.1"), 0)
        p = Int(getsockname(l)[2])
        close(l)
        return p
    end
end

@testitem "router: switching models one at a time" setup = [FakeRouter] begin
    using AnviLLMServer
    const S = AnviLLMServer
    using .FakeRouter: FakeEngine, entry

    events = String[]
    loads = String[]
    function load(e)
        push!(loads, e.id)
        e.id == "huge" && error("the model's tensors take 40 GiB; 30 GiB of device memory are free")
        return FakeEngine(e.id, 4096, events)
    end
    r = S.Router([entry("a"; aliases = ["alpha"]), entry("b"), entry("huge"), entry("broken"; error = "x.toml: unknown key y")], load; free = () -> 8 * 2^30, log = devnull)

    @test S.with_model(e -> e.id, r, "a") == "a"
    @test S.with_model(e -> e.id, r, "alpha") == "a" # by alias, no reload
    @test loads == ["a"] && isempty(events)
    @test S.with_model(e -> e.id, r, "b") == "b"
    @test loads == ["a", "b"] && events == ["close a"]
    @test_throws "model is not loaded" S.with_model(e -> e.id, r, "a"; autoload = false)
    @test_throws "model 'c' not found" S.with_model(identity, r, "c")
    @test_throws "model name is missing from the request" S.with_model(identity, r, nothing)
    # A load that fails leaves nothing loaded and is reported.
    @test_throws "40 GiB" S.with_model(identity, r, "huge")
    @test events == ["close a", "close b"] && isnothing(r.current)
    st = S.router_models_json(r)["data"][3]["status"]
    @test st["value"] == "unloaded" && st["failed"] === true && st["exit_code"] == 1 && occursin("40 GiB", st["error"])
    @test_throws "x.toml: unknown key y" S.with_model(identity, r, "broken")
    @test "broken" ∉ loads
    # A later successful load clears the failure.
    S.with_model(identity, r, "a")
    @test !haskey(S.router_models_json(r)["data"][1]["status"], "failed")

    # Requests run one at a time: a switch waits for the running request.
    order = String[]
    started = Channel{Nothing}(1)
    t1 = Threads.@spawn S.with_model(r, "a") do e
        put!(started, nothing)
        sleep(0.5)
        push!(order, "a done")
    end
    take!(started)
    t2 = Threads.@spawn S.with_model(e -> push!(order, "b ran"), r, "b")
    wait(t1); wait(t2)
    @test order == ["a done", "b ran"]
    close(r)
    @test events[end] == "close b" && isnothing(r.current)
end

@testitem "router: endpoints and their llama-server shapes" setup = [FakeRouter] begin
    using AnviLLMServer, HTTP, JSON
    const S = AnviLLMServer
    using .FakeRouter: FakeEngine, entry, free_port

    gate = Channel{Nothing}(Inf) # each load waits for a token, so the tests see "loading"
    load(e) = (take!(gate); FakeEngine(e.id, e.id == "a" ? 8192 : 4096))
    r = S.Router([entry("a"; aliases = ["alpha"]), entry("b"; ctx = 16384)], load; free = () -> 2^30 + 2^20 + 1024 * 40960 + S.MARGIN + S.WEIGHTS_SLACK, log = devnull)
    port = free_port()
    worker = S.Worker(r)
    server = HTTP.serve!(h -> S.handle(worker, "k", nothing, h), "127.0.0.1", port; stream = true, verbose = -1)
    url = "http://127.0.0.1:$port"
    auth = ["Authorization" => "Bearer k"]
    get(path) = (x = HTTP.get(url * path, auth; status_exception = false, retry = false); (x.status, JSON.parse(String(x.body))))
    post(path, body) = (x = HTTP.post(url * path, auth, JSON.json(body); status_exception = false, retry = false); (x.status, JSON.parse(String(x.body))))
    status(id) = only(m for m in get("/models")[2]["data"] if m["id"] == id)["status"]["value"]
    function until(f)
        for _ in 1:200
            f() && return true
            sleep(0.025)
        end
        return false
    end
    try
        # The status feed, read from the start.
        sse = Channel{Any}(Inf)
        feed = @async HTTP.open("GET", url * "/models/sse", auth) do io
            buf = ""
            while !eof(io)
                buf *= String(readavailable(io))
                while occursin("\n\n", buf)
                    rec, buf = split(buf, "\n\n"; limit = 2)
                    put!(sse, JSON.parse(chopprefix(rec, "data: ")))
                end
            end
        end
        @test until(() -> !isempty(r.listeners))

        s, m = get("/v1/models")
        @test s == 200 && m["object"] == "list" && !haskey(m, "models")
        a = m["data"][1]
        @test a["id"] == "a" && a["aliases"] == ["alpha"] && a["object"] == "model" && a["owned_by"] == "anvillm" && a["created"] isa Integer
        @test a["status"] == Dict("value" => "unloaded", "args" => ["--ctx", "40960"]) # the context that fits
        @test a["meta"] == Dict("n_ctx" => 40960, "n_ctx_train" => 65536) && a["path"] == "/m/a.gguf"
        @test a["architecture"] == Dict("input_modalities" => ["text"], "output_modalities" => ["text"])
        @test a["source"] == "preset" && a["can_remove"] === false
        @test m["data"][2]["meta"]["n_ctx"] == 16384 # set by its override file

        s, p = get("/props")
        @test s == 200 && p["role"] == "router" && p["models_autoload"] === true && p["max_instances"] == 1
        @test p["default_generation_settings"] == Dict("params" => Dict(), "n_ctx" => 0) && startswith(p["build_info"], "anvillm ")
        @test get("/props?model=a&autoload=false") == (400, Dict("error" => Dict("code" => 400, "message" => "model is not loaded", "type" => "invalid_request_error")))

        # /models/load replies at once; the feed and the list follow the load.
        @test post("/models/load", Dict("model" => "alpha")) == (200, Dict("success" => true))
        @test until(() -> status("a") == "loading")
        @test post("/models/load", Dict("model" => "a"))[1] == 400 # already running
        put!(gate, nothing)
        @test until(() -> status("a") == "loaded")
        @test take!(sse) == Dict("model" => "a", "event" => "status_change", "data" => Dict("status" => "loading"))
        @test take!(sse) == Dict("model" => "a", "event" => "status_change", "data" => Dict("status" => "loaded"))
        @test get("/v1/models")[2]["data"][1]["meta"]["n_ctx"] == 8192 # the loaded engine's
        s, p = get("/props?model=a&autoload=false")
        @test s == 200 && p["role"] == "model" && p["model_alias"] == "a" && p["default_generation_settings"]["n_ctx"] == 8192
        @test post("/models/load", Dict("model" => "nope")) == (404, Dict("error" => Dict("code" => 404, "message" => "model is not found", "type" => "not_found_error")))
        @test post("/models/unload", Dict("model" => "b")) == (400, Dict("error" => Dict("code" => 400, "message" => "model is not running", "type" => "invalid_request_error")))
        @test post("/models/unload", Dict("model" => "nope"))[2]["error"]["message"] == "model is not found"

        # Generation routes select by `model`, loading it (and unloading the other) first.
        put!(gate, nothing)
        @test post("/v1/chat/completions", Dict("model" => "b", "messages" => [])) == (200, Dict("model" => "b", "temperature" => nothing))
        @test take!(sse)["data"] == Dict("status" => "unloaded", "exit_code" => 0)
        @test [take!(sse)["data"]["status"] for _ in 1:2] == ["loading", "loaded"]
        @test status("a") == "unloaded" && status("b") == "loaded"
        @test post("/v1/messages", Dict("model" => "b", "messages" => [])) == (200, Dict("type" => "message", "model" => "b"))
        s, e = post("/v1/chat/completions", Dict("messages" => []))
        @test s == 400 && e["error"]["message"] == "model name is missing from the request"
        s, e = post("/v1/chat/completions", Dict("model" => "zzz", "messages" => []))
        @test s == 400 && e["error"]["message"] == "model 'zzz' not found"
        x = HTTP.post(url * "/v1/messages", auth, JSON.json(Dict("model" => "zzz", "messages" => [])); status_exception = false, retry = false)
        @test x.status == 400 && JSON.parse(String(x.body)) == Dict("type" => "error", "error" => Dict("type" => "invalid_request_error", "message" => "model 'zzz' not found"))
        s, e = post("/v1/chat/completions?autoload=false", Dict("model" => "a", "messages" => []))
        @test s == 400 && e["error"]["message"] == "model is not loaded"

        @test post("/models/unload", Dict("model" => "b")) == (200, Dict("success" => true))
        @test until(() -> status("b") == "unloaded") && isnothing(r.current)
        # /props?model= loads the model unless autoload is false.
        put!(gate, nothing)
        s, p = get("/props?model=alpha")
        @test s == 200 && p["model_alias"] == "a"

        # Single-model routes stay: health without a key, the key everywhere else.
        @test HTTP.get(url * "/health"; retry = false).status == 200
        @test HTTP.get(url * "/v1/models"; status_exception = false, retry = false).status == 401
        @test HTTP.post(url * "/models/load", [], "{}"; status_exception = false, retry = false).status == 401
    finally
        S.end_streams!(r) # the feed would keep the listener open
        close(server)
        close(worker.jobs)
    end
end

@testitem "command line: --expert-cache-mib" begin
    using AnviLLMServer
    const S = AnviLLMServer

    path, o = S.parse_serve_args(["m.gguf", "--expert-cache-mib", "6000"])
    @test path == "m.gguf" && o[:expert_cache_mib] == 6000
    _, o = S.parse_serve_args(["--expert-cache-mib=512", "m.gguf"])
    @test o[:expert_cache_mib] == 512
    @test_throws "--expert-cache-mib needs a positive integer" S.parse_serve_args(["m.gguf", "--expert-cache-mib", "0"])
    @test_throws "--expert-cache-mib needs a positive integer" S.parse_serve_args(["m.gguf", "--expert-cache-mib", "auto"])
    @test_throws "--expert-cache-mib applies to one model" S.parse_serve_args(["--models-dir", "/models", "--expert-cache-mib", "6000"])
    # llama.cpp's flags count layers, which the device cache does not.
    for flag in ("-ncmoe", "--n-cpu-moe", "-cmoe", "--cpu-moe")
        @test_throws "use --expert-cache-mib N" S.parse_serve_args(["m.gguf", flag, "8"])
    end
    @test_throws "use --expert-cache-mib N" S.parse_serve_args(["m.gguf", "--n-cpu-moe=8"])
    @test occursin("--expert-cache-mib N", S.USAGE)
end

@testitem "the host budget bounds the expert host tier, the prompt cache and the disk tier together" begin
    using AnviLLMServer, AnviLLM, GGUFForge
    const S = AnviLLMServer

    @test isnothing(S.host_budget_error(8192, 8192, 16384))
    @test isnothing(S.host_budget_error(0, 8192, 16384))
    @test occursin("cache_ram_mib = 20000", S.host_budget_error(0, 20000, 16384))
    msg = S.host_budget_error(0, -1, 16384)
    @test occursin("no limit", msg) && occursin("finite --cache-ram", msg) && occursin("host_budget_mib = 16384", msg)
    msg = S.host_budget_error(10000, 8192, 16384)
    @test occursin("expert_host_mib = 10000", msg) && occursin("cache_ram_mib = 8192", msg) && occursin("host_budget_mib = 16384", msg)
    # The page cache the disk tier keeps counts too.
    @test isnothing(S.host_budget_error(4096, 8192, 16384, 4096))
    @test S.host_budget_error(4096, 8192, 16384, 4097) == "expert_host_mib = 4096 and cache_ram_mib = 8192 and the disk tier's 4097 MiB of page cache take 16385 MiB of host memory, over host_budget_mib = 16384 (--host-budget-mib); lower --expert-disk-cache-mib (expert_disk_cache_mib in the toml file) or raise --host-budget-mib"
    # At most the cap, at most every expert tensor (the next-token-prediction block's included, beyond the trunk's `expert_bytes`) less both tiers.
    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true)
    total = sum(t -> endswith(t.name, "_exps.weight") ? length(GGUFForge.raw_tensor_bytes(f, t.name)) : 0, f.tensor_infos)
    @test total > S.expert_bytes(f) > 0
    tier = cld(total, 1 << 20)
    @test S.disk_cache_mib(f, 0, 0, true, tier + 1) == tier
    # The cap, when the disk tier is larger.
    @test S.disk_cache_mib(f, 0, 0, true, tier - 1) == tier - 1
    @test iszero(S.disk_cache_mib(f, 0, 0, false, tier))
    @test iszero(S.disk_cache_mib(f, 1, 1 << 20, true, tier))
    _, o = S.parse_serve_args(["m.gguf", "--expert-static-mib", "0", "--expert-host-mib=4096", "--expert-calibration", "c.bin"])
    @test o[:expert_static_mib] == 0 && o[:expert_host_mib] == 4096 && o[:expert_calibration] == "c.bin"
    @test S.parse_serve_args(["m.gguf", "--expert-disk-cache-mib", "0"])[2][:expert_disk_cache_mib] == 0
    @test_throws "--expert-disk-cache-mib needs a non-negative integer" S.parse_serve_args(["m.gguf", "--expert-disk-cache-mib", "-1"])
    @test_throws "--expert-host-mib needs a non-negative integer" S.parse_serve_args(["m.gguf", "--expert-host-mib", "-1"])
    @test_throws "--expert-calibration applies to one model" S.parse_serve_args(["--models-dir", "d", "--expert-calibration", "c.bin"])
    @test occursin("--expert-host-mib N", S.USAGE) && occursin("--host-budget-mib N", S.USAGE)
    @test_throws "--host-budget-mib needs a positive integer" S.parse_serve_args(["m.gguf", "--host-budget-mib", "0"])
    _, o = S.parse_serve_args(["--models-dir", "d", "--host-budget-mib", "20000"])
    @test o[:host_budget_mib] == 20000
end

@testitem "requests: logit_bias, ignore_eos, token limits and the penalty window (real vocabulary)" tags = [:real_model] begin
    using AnviLLMServer, AnviLLM, GGUFForge, JSON
    const S = AnviLLMServer

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the request field tests: $path not found"
    else
        tok = AnviLLM.GGUFTokenizer(read_gguf(path).metadata)
        parse(s) = JSON.parse(s)
        bias(s; kw...) = S.sampling_params(parse(s); tokenizer = tok, kw...).logit_bias
        text(t) = AnviLLM.tokenize(tok, t; parse_special = false, add_special = false)
        hello = text("hello")
        @test !isempty(hello)

        # The object form: a key that is a whole integer is a token id, any other key is text.
        b = bias("""{"logit_bias":{"15":5,"16":false,"hello":-2.5,"x":"no","99999999":1,"-3":2,"17":true," 18":1}}""")
        @test Set(b) == Set([Int32(15) => 5.0f0, Int32(16) => -Inf32, Int32(18) => 1.0f0, (Int32(t) => -2.5f0 for t in hello)...])
        # An empty key reads as the number 0, as `strtol` does.
        @test bias("""{"logit_bias":{"":4}}""") == [Int32(0) => 4.0f0]
        # The array form: [token, bias] pairs, token an integer or text, `false` for -Inf; other entries are skipped.
        b = bias("""{"logit_bias":[[15,5],["hello",-2.5],[16,false],[99999999,1],[15],"junk",[15,true],[1.5,1],[20,"x"],[-1,1]]}""")
        @test b == [Int32(15) => 5.0f0, (Int32(t) => -2.5f0 for t in hello)..., Int32(16) => -Inf32]
        # A bias of a non-container is ignored.
        @test isempty(bias("""{"logit_bias":3}"""))
        @test isempty(bias("""{"logit_bias":null}"""))
        # The vocabulary is needed to read one.
        @test_throws "need the model's vocabulary" S.sampling_params(parse("""{"logit_bias":{"1":1}}"""))

        # ignore_eos removes every end-of-generation token; the model's suppressed tokens always go.
        eog = [Int32(t) => -Inf32 for t in tok.eog]
        @test !isempty(eog) && bias("""{"ignore_eos":true}""") == eog
        @test isempty(bias("""{"ignore_eos":false}"""))
        @test bias("""{"logit_bias":{"15":1},"ignore_eos":true}""") == [Int32(15) => 1.0f0; eog]
        @test bias("""{}"""; suppress = Int32[3, 4]) == [Int32(3) => -Inf32, Int32(4) => -Inf32]
        @test_throws "'ignore_eos' must be a boolean" S.sampling_params(parse("""{"ignore_eos":"yes"}"""); tokenizer = tok)
        @test S.gen_spec(parse("""{"ignore_eos":true}"""); tokenizer = tok).sampling.logit_bias == eog
        @test isempty(S.gen_spec(parse("""{"temperature":0.5}""")).sampling.logit_bias)

        # The token limit is the first present of n_predict, max_completion_tokens and max_tokens.
        limit(s) = S.gen_spec(parse(s)).max_tokens
        @test limit("{}") == -1
        @test limit("""{"n_predict":5,"max_completion_tokens":7,"max_tokens":9}""") == 5
        @test limit("""{"max_completion_tokens":7,"max_tokens":9}""") == 7
        @test limit("""{"max_tokens":9}""") == 9
        @test limit("""{"n_predict":null,"max_tokens":9}""") == 9
        @test limit("""{"max_tokens":0}""") == 0
        @test limit("""{"max_tokens":-1}""") == -1
        @test limit("""{"max_tokens":5.9}""") == 5
        @test_throws "'max_tokens' must be between -1" S.gen_spec(parse("""{"max_tokens":-2}"""))
        @test_throws "'n_predict' must be between -1" S.gen_spec(parse("""{"n_predict":4294967296}"""))
        @test_throws "'n_predict' must be a number" S.gen_spec(parse("""{"n_predict":"ten"}"""))

        # The penalty window: 0 disables the penalties; a negative one is an error.
        window(s) = S.gen_spec(parse(s)).sampling.penalty_last_n
        @test window("{}") == 64 && window("""{"repeat_last_n":0}""") == 0 && window("""{"repeat_last_n":512.7}""") == 512
        @test_throws "'repeat_last_n' must be between 0" S.gen_spec(parse("""{"repeat_last_n":-1}"""))

        # Values llama-server clamps.
        p = S.sampling_params(parse("""{"top_k":-5,"top_p":3,"min_p":-1,"temperature":-2}"""))
        @test p.top_k == 0 && p.top_p == 1 && p.min_p == 0 && p.temperature == 0
        @test S.sampling_params(parse("""{"top_k":1e300}""")).top_k == typemax(Int32)

        # The model's suppressed tokens, from the GGUF array.
        md = Dict{String, Any}("tokenizer.ggml.tokens" => ["a", "b", "c"], "tokenizer.ggml.suppress_tokens" => Int32[0, 2, 5, -1])
        @test S.gguf_suppress_tokens(md) == Int32[0, 2]
        @test isempty(S.gguf_suppress_tokens(Dict{String, Any}("tokenizer.ggml.tokens" => ["a"])))
    end
end

@testitem "requests: sampler fields, their order and DRY's breakers (real vocabulary)" tags = [:real_model] begin
    using AnviLLMServer, AnviLLM, GGUFForge, JSON
    const S = AnviLLMServer

    parse(s) = JSON.parse(s)
    params(s; kw...) = S.sampling_params(parse(s); kw...)
    # The settings llama-server reports when a request names none, and the ones it reads.
    d = S.SamplingParams()
    @test d.typical_p == 1 && d.top_n_sigma == -1 && d.xtc_probability == 0 && d.xtc_threshold ≈ 0.1 && d.dynatemp_range == 0 && d.dynatemp_exponent == 1
    @test d.dry_multiplier == 0 && d.dry_base == 1.75 && d.dry_allowed_length == 2 && d.dry_penalty_last_n == 64
    @test d.dry_sequence_breakers == ["\n", ":", "\"", "*"] && d.mirostat == 0 && d.mirostat_tau == 5 && d.mirostat_eta ≈ 0.1 && d.min_keep == 0
    @test d.samplers == [:penalties, :dry, :top_n_sigma, :top_k, :typ_p, :top_p, :min_p, :xtc, :temperature]

    p = params(
        """{"typical_p":0.7,"top_n_sigma":1.5,"xtc_probability":0.4,"xtc_threshold":0.2,"dynatemp_range":0.3,"dynatemp_exponent":2,
        "mirostat":2,"mirostat_tau":4,"mirostat_eta":0.2,"min_keep":3,"dry_allowed_length":4,"dry_penalty_last_n":128}"""
    )
    @test p.typical_p ≈ 0.7 && p.top_n_sigma ≈ 1.5 && p.xtc_probability ≈ 0.4 && p.xtc_threshold ≈ 0.2 && p.dynatemp_range ≈ 0.3 && p.dynatemp_exponent == 2
    @test p.mirostat == 2 && p.mirostat_tau == 4 && p.mirostat_eta ≈ 0.2 && p.min_keep == 3 && p.dry_allowed_length == 4 && p.dry_penalty_last_n == 128
    # Clamped as llama-server clamps them; hard limits are errors.
    p = params("""{"xtc_probability":3,"xtc_threshold":-1,"mirostat":7,"dry_base":0.5,"typical_p":-2}""")
    @test p.xtc_probability == 1 && p.xtc_threshold == 0 && p.mirostat == 2 && p.dry_base == 1.75 && p.typical_p == -2
    @test params("""{"dry_base":2.5}""").dry_base == 2.5
    @test_throws "'min_keep' must be between 0" params("""{"min_keep":-1}""")
    @test_throws "'dry_allowed_length' must be between 0" params("""{"dry_allowed_length":-1}""")
    @test_throws "'dry_penalty_last_n' must be between 0" params("""{"dry_penalty_last_n":-5}""")
    @test_throws "'typical_p' must be a number" params("""{"typical_p":"high"}""")
    @test_throws "'dry_sequence_breakers' must be a non-empty array of strings" params("""{"dry_sequence_breakers":[]}""")
    @test_throws "'dry_sequence_breakers' must be a non-empty array of strings" params("""{"dry_sequence_breakers":"\\n"}""")
    @test params("""{"dry_sequence_breakers":["a","bc"]}""").dry_sequence_breakers == ["a", "bc"]

    # The sampler order: an array of names (with llama.cpp's aliases), or a string of letters.
    @test params("""{"samplers":["top_k","top-p","temp","nucleus"]}""").samplers == [:top_k, :top_p, :temperature, :top_p]
    @test params("""{"samplers":"kfmt"}""").samplers == [:top_k, :min_p, :temperature]
    @test params("""{"samplers":[]}""").samplers == Symbol[]
    @test params("""{"samplers":3}""").samplers == d.samplers
    @test_throws "'samplers' must be an array of strings or a string" params("""{"samplers":[1,2]}""")
    @test_throws "the adaptive_p sampler is not supported" params("""{"samplers":["adaptive_p"]}""")
    @test_throws "the infill sampler is not supported" params("""{"samplers":"i"}""")

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the DRY breaker tests: $path not found"
    else
        tok = AnviLLM.GGUFTokenizer(read_gguf(path).metadata)
        detok(t) = String(AnviLLM.detokenize!(UInt8[], tok, (Int32(t),); special = true))
        # With DRY on, the breakers become tokens: every token that contains one has no tail, and
        # every token that ends in the start of one has the tokens of the rest as its tail.
        b = AnviLLM.dry_breakers(tok, ["\n\n"])
        whole = Set(t for (t, tail) in b if isempty(tail))
        @test whole == Set(Int32(t) for t in 0:(tok.nvocab - 1) if occursin("\n\n", detok(t)))
        @test !isempty(whole)
        partial = Dict(t => tail for (t, tail) in b if !isempty(tail))
        @test !isempty(partial)
        for (t, tail) in partial
            w = detok(t)
            @test endswith(w, "\n") && !occursin("\n\n", w)
            @test tail == AnviLLM.tokenize(tok, "\n"; parse_special = false, add_special = false)
        end
        @test Set(keys(partial)) == Set(Int32(t) for t in 0:(tok.nvocab - 1) if endswith(detok(t), "\n") && !occursin("\n\n", detok(t)))
        # The default breakers' tokens all appear, and an empty or very long breaker is handled.
        db = AnviLLM.dry_breakers(tok, d.dry_sequence_breakers)
        @test any(p -> detok(first(p)) == "\n" && isempty(last(p)), db)
        @test isempty(AnviLLM.dry_breakers(tok, [""]))
        long = AnviLLM.dry_breakers(tok, ["x"^100])
        @test all(p -> length(last(p)) <= 20, long)

        # A request with DRY gets its breakers' tokens, through the cache when one is given.
        cache = S.BreakerCache()
        spec = S.gen_spec(parse("""{"dry_multiplier":0.8,"dry_sequence_breakers":["\\n\\n"]}"""); tokenizer = tok, breakers = cache)
        @test spec.sampling.dry_multiplier ≈ 0.8 && Set(spec.sampling.dry_breakers) == Set(b)
        again = S.gen_spec(parse("""{"dry_multiplier":0.8,"dry_sequence_breakers":["\\n\\n"]}"""); tokenizer = tok, breakers = cache)
        @test again.sampling.dry_breakers === cache.found
        other = S.gen_spec(parse("""{"dry_multiplier":0.8,"dry_sequence_breakers":["ab"]}"""); tokenizer = tok, breakers = cache)
        @test other.sampling.dry_breakers == AnviLLM.dry_breakers(tok, ["ab"]) && cache.texts == ["ab"]
        # DRY off finds none; DRY on without a vocabulary is an error.
        @test isempty(S.gen_spec(parse("{}"); tokenizer = tok, breakers = cache).sampling.dry_breakers)
        @test_throws "DRY needs the model's vocabulary" S.gen_spec(parse("""{"dry_multiplier":0.8}"""))
    end

    # /props reports the model's sampling defaults under llama-server's names.
    defaults = merge(S.gguf_sampling(Dict{String, Any}("general.sampling.sequence" => "top_k;temperature", "general.sampling.xtc_probability" => 0.25f0)), Dict{String, Any}("typical_p" => 0.9, "dry_multiplier" => 0.5))
    info = (; keep = 0, alias = "m", path = "/m.gguf", nctx = 4096, template = "", bos = "", eos = "", cache_types = ("f16", "f16"), speculative = false, sampling = S.sampling_params(defaults))
    pp = JSON.parse(JSON.json(S.props_json(info, false)))["default_generation_settings"]["params"]
    @test pp["typical_p"] ≈ 0.9 && !haskey(pp, "typ_p") && pp["xtc_probability"] ≈ 0.25 && pp["xtc_threshold"] ≈ 0.1 && pp["dry_multiplier"] ≈ 0.5
    @test pp["dry_base"] == 1.75 && pp["dry_allowed_length"] == 2 && pp["dry_penalty_last_n"] == 64 && pp["dry_sequence_breakers"] == ["\n", ":", "\"", "*"]
    @test pp["samplers"] == ["top_k", "temperature"] && pp["top_n_sigma"] == -1 && pp["mirostat"] == 0 && pp["mirostat_tau"] == 5 && pp["min_keep"] == 0
    @test pp["dynatemp_range"] == 0 && pp["dynatemp_exponent"] == 1 && pp["ignore_eos"] === false && pp["repeat_last_n"] == 64
    @test JSON.parse(JSON.json(S.props_json((; info..., sampling = S.SamplingParams()), false)))["default_generation_settings"]["params"]["samplers"] ==
        ["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature"]
end

@testitem "requests: DRY breakers are deduplicated and limited as llama-server does" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    p = S.sampling_params(JSON.parse("""{"dry_sequence_breakers":["a","b","a","b","c"]}"""))
    @test p.dry_sequence_breakers == ["a", "b", "c"]
    many = join((string("\"x", i, "\"") for i in 1:64), ",")
    @test length(S.sampling_params(JSON.parse("""{"dry_sequence_breakers":[$many,"x1"]}""")).dry_sequence_breakers) == 64
    @test_throws "at most 64 distinct entries" S.sampling_params(JSON.parse("""{"dry_sequence_breakers":[$many,"y"]}"""))
end

@testitem "requests: penalties llama.cpp refuses, and numbers no integer holds" begin
    using AnviLLMServer, JSON, TOML
    const S = AnviLLMServer
    parse(s) = JSON.parse(s)
    for bad in ("0", "-1", "-0.5", "1e300", "1e-300")
        @test_throws "Failed to initialize samplers: penalty_repeat must be finite and greater than 0" S.gen_spec(parse("""{"repeat_penalty":$bad}"""))
    end
    for field in ("frequency_penalty", "presence_penalty")
        name = field == "frequency_penalty" ? "penalty_freq" : "penalty_present"
        @test_throws "Failed to initialize samplers: $name must be finite" S.gen_spec(parse("""{"$field":1e300}"""))
        @test_throws "$name must be finite" S.gen_spec(parse("""{"$field":-1e300}"""))
    end
    @test S.gen_spec(parse("""{"repeat_penalty":1.5,"frequency_penalty":-2,"presence_penalty":3}""")).sampling.repeat_penalty == 1.5
    # The same refusal for an override file's defaults.
    mktempdir() do dir
        file = joinpath(dir, "m.anvillm.toml")
        for (k, v) in ("repeat_penalty" => 0.0, "frequency_penalty" => 1.0e300, "presence_penalty" => -1.0e300)
            open(io -> TOML.print(io, Dict("sampling" => Dict(k => v))), file, "w")
            @test_throws "sampling: penalty_" S.read_override(file)
        end
    end

    # Counts no Int holds are the 400 llama-server gives, not an InexactError.
    for key in ("max_tokens", "n_predict", "max_completion_tokens", "n_keep", "n_discard", "repeat_last_n", "min_keep", "dry_allowed_length", "dry_penalty_last_n")
        for v in ("1e300", "-1e300", "1e19", "-1e19")
            err = try
                S.gen_spec(parse("""{"$key":$v}"""))
                nothing
            catch e
                e
            end
            @test err isa S.ApiError && err.status == 400
        end
    end
    # Clamped fields take them too.
    @test S.sampling_params(parse("""{"top_k":1e300,"mirostat":1e300,"temperature":1e300}""")).top_k == typemax(Int32)
end

@testitem "serve drafts one token per step by default with a nemochonk model's own head" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    nano = AnviLLM.nemochonk_synthetic(; mtp = true)
    other = AnviLLM.nemochonk_synthetic(; mtp = true)
    qwen = AnviLLM.write_synthetic_gguf(joinpath(mktempdir(), "qwen.gguf"), AnviLLM.qwen4exp_synthetic(; mtp = true))
    @test S.cli_draft_max(nano, nano) == 1
    @test S.cli_draft_max(nano, other) == 2
    @test S.cli_draft_max(nano, nothing) == 2
    @test S.cli_draft_max(qwen, qwen) == 2
end

@testitem "router: a nemochonk model drafts with its own head only when its override file asks" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    # Its own head: no drafting by default. A draft file the override file names: the CLI's 2 proposals.
    @test iszero(S.router_draft_max(Dict{String, Any}(), "nemochonk"))
    @test S.router_draft_max(Dict{String, Any}("draft" => "head.gguf"), "nemochonk") == 2
    @test S.router_draft_max(Dict{String, Any}("draft_max" => 1), "nemochonk") == 1
    @test S.router_draft_max(Dict{String, Any}(), "qwen35moe") == 1
end

@testitem "router: a nemochonk model gets a memory layout and a fitted context, its own head's experts in the store" setup = [RouterFiles] begin
    using AnviLLMServer, AnviLLM, GGUFForge
    const S = AnviLLMServer
    using .RouterFiles: write_toml

    mktempdir() do dir
        g = AnviLLM.nemochonk_synthetic_gguf(; mtp = true)
        g.metadata["tokenizer.chat_template"] = "{{ messages }}"
        g.metadata["tokenizer.ggml.tokens"] = fill("t", 512)
        path = AnviLLM.write_synthetic_gguf(joinpath(dir, "Nano.gguf"), g)
        log = IOBuffer()
        e = only(S.discover_models(dir; log))
        @test e.arch == "nemochonk" && isnothing(e.draft) && isnothing(e.error)
        @test e.layout == S.memory_layout(g; chunk = 512, snapshots = 4)
        @test e.layout.per_position > 0 && e.layout.weights == S.tensor_bytes(g)
        # Free memory for the weights and 100000 positions, of 1 << 20 trained: the multiple of 4096 below.
        free = S.MARGIN + e.layout.weights + S.WEIGHTS_SLACK + S.state_bytes(e.layout, 100000)
        @test S.fit_context(free, e.layout; margin = S.MARGIN, trained = e.trained) == 98304 < e.trained

        # Its own head with offloaded experts: the weights count the slots in place of every expert, the head's included.
        write_toml(joinpath(dir, "Nano.anvillm.toml"), Dict("draft_max" => 1, "expert_cache_mib" => 64))
        e = only(S.discover_models(dir))
        @test e.draft == path && e.draft_max == 1 && e.expert_cache_mib == 64 && isnothing(e.error)
        # The device holds the tensors that are not experts (as `load_model`'s check counts them) and the slots the offload
        # allocates with every expert in the store, the head's included; its spare slots are within `WEIGHTS_SLACK`.
        pool = AnviLLM.offload_device_bytes(g, 64 << 20, nothing, 0, 0; mtp = true)
        rest = sum(t -> contains(t.name, "_exps.weight") ? 0 : length(GGUFForge.raw_tensor_bytes(g, t.name)), g.tensor_infos)
        @test rest + pool.lru + pool.static <= e.layout.weights == rest + (64 << 20)
        @test pool.spare <= S.WEIGHTS_SLACK
        # Without the head its experts are not read at all.
        @test S.memory_layout(g; chunk = 512, expert_cache_mib = 64).weights == e.layout.weights
        # The head adds its state and the speculator's trail and buffers.
        @test e.layout.per_position > S.memory_layout(g; chunk = 512).per_position
        @test e.layout.fixed > S.memory_layout(g; chunk = 512).fixed

        # A draft head in another file cannot draft for offloaded experts: the model is listed with the Engine's refusal.
        head = AnviLLM.nemochonk_synthetic(; mtp = true)
        write_toml(joinpath(dir, "Nano.anvillm.toml"), Dict("draft" => head, "draft_max" => 1, "expert_cache_mib" => 64))
        e = only(S.discover_models(dir))
        @test e.error == "a nemochonk model with offloaded experts (--expert-cache-mib) drafts only with the head in its own file (--draft the model file itself); the draft head $head is another file"
        # Without the offload it may.
        write_toml(joinpath(dir, "Nano.anvillm.toml"), Dict("draft" => head, "draft_max" => 1))
        @test isnothing(only(S.discover_models(dir)).error)

        # A draft vocabulary is in the layout.
        write(joinpath(dir, "Nano.vocab"), join(0:2:127, "\n"))
        write_toml(joinpath(dir, "Nano.anvillm.toml"), Dict("draft_max" => 1, "draft_vocab" => "Nano.vocab"))
        e = only(S.discover_models(dir))
        @test isnothing(e.error)
        @test e.layout == S.memory_layout(g; chunk = 512, snapshots = 4, draft_max = 1, draft_vocab = Int32.(0:2:127))
        @test e.layout.weights > S.memory_layout(g; chunk = 512, snapshots = 4, draft_max = 1).weights

        # A chunk too long for the head's layout lists the model with the reason.
        write_toml(joinpath(dir, "Nano.anvillm.toml"), Dict("draft_max" => 1))
        B = AnviLLM.TI_SCORE_BUDGET
        e = only(S.discover_models(dir; chunk = B ÷ 16 + 1))
        @test e.error == "chunk = $(B ÷ 16 + 1) tokens at top_k = 16 positions exceed the indexer's score budget of $B pairs; the draft head needs a chunk of at most $(B ÷ 16)"
    end
end

@testitem "a nemochonk model's memory layout counts its caches and recurrent states as its state allocates them" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    # A stub device that records every array it places, by identity (as in the dory2 layout item).
    struct Recorder{T} <: AbstractVector{T}
        placed::IdDict{Any, Int}
    end
    Base.size(::Recorder) = (0,)
    Base.similar(r::Recorder, ::Type{T}, dims::Dims) where {T} = (a = zeros(T, dims); r.placed[a] = sizeof(a); a)
    AnviLLM.KernelAbstractions.get_backend(::Recorder) = AnviLLM.KernelAbstractions.get_backend(zeros(1))
    recorder(placed) = x -> isempty(x) ? Recorder{eltype(x)}(placed) : (placed[x] = sizeof(x); x)

    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true)
    md = f.metadata
    md["tokenizer.ggml.tokens"] = fill("t", 512)
    attention, recurrent = S.layer_shapes(md)
    # Blocks 0–5: delta nets but for block 3, indexed attention of one key/value head; the head's block 6 is not counted.
    @test attention == [(; hd = 128, nh = 2, nkv = 1, window = 0)]
    @test length(recurrent) == 5 && allequal(recurrent)
    @test S.dense_reach(md) == 16
    m = load_model(f, recorder(IdDict{Any, Int}()); warm = false)
    hw = IdDict{Any, Int}()
    head = AnviLLM.load_draft_head(f, recorder(hw), m; shared = true)
    # A head that proposes 64 of the 512 tokens, with its own copy of their output rows.
    vocab = Int32.(0:2:127)
    vw = IdDict{Any, Int}()
    vhead = AnviLLM.load_draft_head(f, recorder(vw), m; shared = true, vocab)
    # The layout's weights count the copy.
    rows = S.memory_layout(f; draft_max = 1, draft_vocab = vocab).weights - S.memory_layout(f; draft_max = 1).weights
    @test 0 < sum(values(vw)) - sum(values(hw)) <= rows
    for nctx in (256, 40960)
        sp = IdDict{Any, Int}()
        st = ModelState(m, recorder(sp); nctx, chunk = 512)
        chunk = st.pre.chunk
        l = S.memory_layout(f; chunk, snapshots = 0)
        @test sum(recurrent) == AnviLLM.trail_bytes((st.states, st.aux), 1)
        indexed = [s for layers in st.states for layer in layers for s in layer if s isa AnviLLM.IndexedState]
        @test length(indexed) == 1
        caches = sum(s -> sizeof(s.kv.k) + sizeof(s.kv.v) + sizeof(s.ik), indexed)
        # Keys and values of one head of 128 `Float16`, and the indexer's keys of 128.
        @test caches == nctx * 3 * 2 * 128
        # The rest per position is the indexer's scores of every cell, in the step's and the chunk's scratch.
        @test l.per_position == 3 * 2 * 128 + 2 * 4
        @test sum(values(sp)) <= S.state_bytes(l, nctx)
        # The chunk's indexer scores are within the fixed bound.
        @test 0 < sizeof(st.pre.buf.ia_sc) <= S.indexer_fixed_bytes(md)
        # What the head adds to the layout is `mtp_state_layout`'s count, which holds the recorded head state.
        hp = IdDict{Any, Int}()
        AnviLLM.DraftState(head, recorder(hp); nctx, chunk = 512)
        added = S.state_bytes(S.memory_layout(f; chunk, snapshots = 0, draft_max = 1), nctx) -
            S.state_bytes(S.memory_layout(f; chunk, snapshots = 0, draft_max = 1, head = false), nctx)
        hpp, hpf = S.mtp_state_layout(f, chunk, 1)
        @test added == hpp * nctx + hpf
        @test sum(values(hp)) <= added
        # So does the state of the head with a vocabulary.
        vp = IdDict{Any, Int}()
        AnviLLM.DraftState(vhead, recorder(vp); nctx, chunk = 512)
        vadded = S.state_bytes(S.memory_layout(f; chunk, snapshots = 0, draft_max = 1, draft_vocab = vocab), nctx) -
            S.state_bytes(S.memory_layout(f; chunk, snapshots = 0, draft_max = 1, head = false), nctx)
        @test sum(values(vp)) <= vadded
        # The vocabulary's logits beside the full ones make that state larger, and the layout counts the difference.
        @test 0 < sum(values(vp)) - sum(values(hp)) <= vadded - added
        release!(st)
    end
    release!(m)
    # The head's count bounds `mtp_device_bytes`'s state at every context, on both sides of where the indexer's chunk
    # scores go from a whole chunk's tokens to fewer and to one.
    B = AnviLLM.TI_SCORE_BUDGET
    for chunk in (16, 512), v in (nothing, vocab)
        hpp, hpf = S.mtp_state_layout(f, chunk, 1; vocab = v)
        for nctx in (1, 16, 17, 4096, B ÷ chunk, B ÷ chunk + 1, B ÷ 2, B, B + 1, 3B)
            state = AnviLLM.mtp_device_bytes(f, AnviLLM.KernelAbstractions.CPU(); nmax = 1, nctx, chunk, cache_k = AnviLLM.F16Format(), cache_v = AnviLLM.F16Format(), npred = 4, vocab = v).state
            @test state <= hpp * nctx + hpf
        end
    end
    @test_throws "chunk = $(B ÷ 16 + 1) tokens at top_k = 16 positions exceed the indexer's score budget" S.mtp_state_layout(f, B ÷ 16 + 1, 1)
end

@testitem "an engine refuses a nemochonk draft head from another file when the experts are offloaded" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    nano = AnviLLM.nemochonk_synthetic(; mtp = true)
    other = AnviLLM.nemochonk_synthetic(; mtp = true)
    saved = S.DEVICE[]
    S.DEVICE[] = Array
    try
        @test_throws "a nemochonk model with offloaded experts (--expert-cache-mib) drafts only with the head in its own file (--draft the model file itself); the draft head $other is another file" S.Engine(
            nano; ctx = 256, chunk = 8, draft = other, expert_cache_mib = 64,
        )
        # A draft path that does not exist says so.
        missing_head = joinpath(dirname(other), "no-such-head.gguf")
        @test_throws "the draft file $missing_head does not exist" S.Engine(nano; ctx = 256, chunk = 8, draft = missing_head, expert_cache_mib = 64)
    finally
        S.DEVICE[] = saved
    end
end

@testitem "an engine reserves the expert layer of a nemochonk head loaded from its own file" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    nano = AnviLLM.nemochonk_synthetic_gguf(; mtp = true)
    path = tempname()
    other = tempname()
    touch(path); touch(other)
    @test S.engine_expert_mtp(nano, path, path, 64)
    @test !S.engine_expert_mtp(nano, path, path, nothing)
    @test !S.engine_expert_mtp(nano, path, nothing, 64)
    @test !S.engine_expert_mtp(nano, path, other, 64)
    @test !S.engine_expert_mtp(AnviLLM.qwen4exp_synthetic(; mtp = true), path, path, 64)
end

@testitem "memory layout of a qwen4exp model counts its indexers and per-layer embedding" begin
    using AnviLLMServer, AnviLLM, GGUFForge
    const S = AnviLLMServer

    f = AnviLLM.qwen4exp_synthetic()
    md = f.metadata
    md["tokenizer.ggml.tokens"] = fill("t", 512)
    attention, recurrent = S.layer_shapes(md)
    @test length(attention) == 2 && all(a -> a == (; hd = 128, nh = 2, nkv = 1, window = 0), attention)
    # Six delta-net layers, then the convolution history of the per-layer embedding: 9 positions of 2 streams of 256 values.
    @test length(recurrent) == 7 && recurrent[end] == 4 * 9 * 2 * 256
    # Per position and QSA layer: raw keys (128 Float16) and one block key (128 Float16) per 4 positions; the chunk's scores.
    @test S.indexer_bytes(md, 512) == 2 * (2 * 128 + cld(2 * 128, 4)) + cld(4 * 512, 4)
    # With a key cache of q4_0 blocks the indexer's keys are rows of 4 blocks of 18 bytes.
    @test S.indexer_bytes(md, 512; cache_k = AnviLLM.Q4_0Format()) == 2 * (72 + cld(72, 4)) + cld(4 * 512, 4)
    @test S.indexer_bytes(Dict{String, Any}("general.architecture" => "qwen35"), 512) == 0
    l = S.memory_layout(f; chunk = 512)
    @test l.weights == S.tensor_bytes(f) && l.per_position > S.indexer_bytes(md, 512)
    # The per-layer embedding table stays in host memory.
    @test S.tensor_bytes(f) + length(GGUFForge.raw_tensor_bytes(f, "per_layer_token_embd.weight")) == sum(t -> length(GGUFForge.raw_tensor_bytes(f, t.name)), f.tensor_infos)
    # A file with its own draft head: the head's attention layer, its keys and its indexer's keys add per position.
    g = AnviLLM.qwen4exp_synthetic(; mtp = true)
    g.metadata["tokenizer.ggml.tokens"] = fill("t", 512)
    @test S.has_draft_block(g)
    @test S.memory_layout(g; chunk = 512, draft_max = 3).per_position > S.memory_layout(g; chunk = 512).per_position + S.indexer_bytes(g.metadata, 512; head = true)
    # The model fits its trained context: 1 << 20 positions are far past any device, so the context is what fits.
    @test S.fit_context(32 << 30, l; margin = 1 << 30, trained = 1 << 20, loaded = true) <= 1 << 20
end

@testitem "Qwen4's compact thinking is parsed, continued and closed as llama.cpp does" tags = [:real_model] begin
    using AnviLLMServer, GGUFForge, JSON
    const S = AnviLLMServer
    none = Dict{String, Any}()
    compact = S.QwenReply(true, true)
    qwen = "<|im_start|>assistant\n<think>"

    r = S.parse_reply(compact, qwen, "I'm\nthinking</think>Hello, world!\nWhat's up?", none, false)
    @test (r.reasoning, r.content) == ("I'm\nthinking", "Hello, world!\nWhat's up?")
    # Thinking off: the template wrote an empty block.
    r = S.parse_reply(compact, "<|im_start|>assistant\n<think></think>", "Hello, world!", none, false)
    @test (r.reasoning, r.content) == ("", "Hello, world!")
    tools = Dict{String, Any}("special_function" => Dict{String, Any}("properties" => Dict{String, Any}("arg1" => Dict{String, Any}("type" => "integer"))))
    r = S.parse_reply(compact, qwen, "I'm\nthinking</think><tool_call>\n<function=special_function>\n<parameter=arg1>\n1\n</parameter>\n</function>\n</tool_call>", tools, false)
    @test r.reasoning == "I'm\nthinking" && isempty(r.content)
    @test [(c.name, JSON.parse(c.arguments)) for c in r.calls] == [("special_function", Dict("arg1" => 1))]

    # A continued message is written back as the template renders it.
    msg = Dict{String, Any}("role" => "assistant", "content" => "Hello, ", "reasoning_content" => "I'm thinking")
    for (mode, want) in ((:content, "<|im_start|>assistant\n<think>I'm thinking</think>Hello, "), (:reasoning, "<|im_start|>assistant\n<think>I'm thinking"))
        @test S.continuation_prompt(compact, "", S.Continuation(mode, msg)) == want
    end

    # The grammar's reasoning budget closes with the bare tag.
    tool = Dict{String, Any}(
        "type" => "function", "function" => Dict{String, Any}(
            "name" => "special_function",
            "parameters" => Dict{String, Any}("type" => "object", "properties" => Dict{String, Any}("arg1" => Dict{String, Any}("type" => "integer")), "required" => ["arg1"]),
        )
    )
    @test S.tool_grammar(compact, [tool], :auto, false).thinking_ends == ["</think>", "<tool_call>"]
    @test S.tool_grammar(S.QwenReply(true), [tool], :auto, false).thinking_ends == ["\n</think>", "</think>", "<tool_call>"]

    # The format is found from the template: a generation prompt that ends with `<think></think>` when thinking is off.
    path = "/home/el_oso/Documents/claude/ornith15/models/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
    if isfile(path)
        source = String(read_gguf(path).metadata["tokenizer.chat_template"])
        template = S.ChatTemplate(source)
        @test S.reply_format(source, template) == S.QwenReply(true, true)
        # llama.cpp's probe (common/jinja/caps.cpp) finds these levels (tests/test-chat.cpp, test_reasoning_effort_caps).
        levels, rejected = S.reasoning_effort_levels(template)
        @test levels == ["low", "high", "xhigh"]
        @test Set(rejected) == Set(["minimal", "medium", "max"])
    end
end

@testitem "a qwen4exp model's memory layout shrinks with its key and value cache formats, indexer keys included" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    f = AnviLLM.qwen4exp_synthetic(16)
    f.metadata["tokenizer.ggml.tokens"] = fill("t", 512)
    f16, q8, q4 = AnviLLM.F16Format(), AnviLLM.Q8_0Format(), AnviLLM.Q4_0Format()
    per_position(k, v) = S.memory_layout(f; chunk = 512, cache_k = k, cache_v = v).per_position
    # Two attention layers of one key/value head of 128 values; the indexers' keys follow the key cache's format.
    kv(k, v) = 2 * (AnviLLM.kv_row_bytes(k, 128) + AnviLLM.kv_row_bytes(v, 128)) + S.indexer_bytes(f.metadata, 512; cache_k = k)
    for (k, v) in ((q8, q8), (q4, q4), (q8, q4), (f16, q4))
        @test per_position(f16, f16) - per_position(k, v) == kv(f16, f16) - kv(k, v)
    end
    @test per_position(q4, q4) < per_position(q8, q8) < per_position(f16, f16)
end

@testitem "a QSA model's memory layout bounds its dense-attention scratch and leaves a host-side token embedding out of the weights" begin
    using AnviLLMServer, AnviLLM, GGUFForge
    const S = AnviLLMServer

    f = AnviLLM.qwen4exp_synthetic(16; embedding = :Q8_0)
    f.metadata["tokenizer.ggml.tokens"] = fill("t", 512)
    md = f.metadata
    # top_k 16 and compress ratio 4: positions below 16 + 4 - 1 attend densely.
    @test S.dense_reach(md) == 19
    attention, recurrent = S.layer_shapes(md)
    scores = S.scores_bytes(attention[1], 19)
    # The scratch is the same at every context: it is in the fixed part, not per position.
    pp, fixed = S.state_layout(attention, recurrent, 512, 1; reach = 19)
    pp0, fixed0 = S.state_layout(attention, recurrent, 512, 1)
    @test pp0 - pp == cld(S.scores_bytes(attention[1], 128) - S.scores_bytes(attention[1], 64), 64)
    @test fixed == fixed0 - (S.scores_bytes(attention[1], 128) - S.scores_bytes(attention[1], 64)) + scores
    @test S.memory_layout(f; chunk = 512).per_position == pp + S.indexer_bytes(md, 512)
    # Only a model without an indexer, or with a full-attention layer that has none, is unbounded.
    @test isnothing(S.dense_reach(Dict{String, Any}("general.architecture" => "qwen35")))

    # The token embedding of a file with its own output matrix stays on the host.
    @test AnviLLM.keeps_embedding_on_host(f)
    @test S.memory_layout(f; chunk = 512).weights == S.tensor_bytes(f) - length(GGUFForge.raw_tensor_bytes(f, "token_embd.weight"))
end

@testitem "memory layout of a dory2 model counts its loop states, KV caches and constants exactly" begin
    using AnviLLMServer, AnviLLM, GGUFForge
    const S = AnviLLMServer
    const KA = AnviLLM.KernelAbstractions

    # A stub device that records every array it places, by identity: the arrays given to it, and those `similar` makes
    # from the empty array it returns for an empty one, through which the weight loader allocates.
    struct Recorder{T} <: AbstractVector{T}
        placed::IdDict{Any, Int}
    end
    Base.size(::Recorder) = (0,)
    Base.similar(r::Recorder, ::Type{T}, dims::Dims) where {T} = (a = zeros(T, dims); r.placed[a] = sizeof(a); a)
    KA.get_backend(::Recorder) = KA.get_backend(zeros(1))
    recorder(placed) = x -> isempty(x) ? Recorder{eltype(x)}(placed) : (placed[x] = sizeof(x); x)

    # The objects `x` reaches.
    function reach!(seen, x)
        (isbits(x) || x isa Union{Module, Type, Function, Symbol, String}) && return seen
        haskey(seen, x) && return seen
        seen[x] = nothing
        if x isa Array
            isbitstype(eltype(x)) || foreach(i -> isassigned(x, i) && reach!(seen, x[i]), eachindex(x))
        else
            foreach(i -> isdefined(x, i) && reach!(seen, getfield(x, i)), 1:nfields(x))
        end
        return seen
    end
    # The bytes of the recorded arrays that `root` keeps: those `load_model` frees before it returns are not counted.
    kept(placed, root) = (seen = reach!(IdDict{Any, Nothing}(), root); sum(b for (a, b) in placed if haskey(seen, a); init = 0))

    caches!(d, c::AnviLLM.KVCache) = (d[c] = nothing; d)
    caches!(d, x::Union{Tuple, AbstractVector}) = (eltype(x) <: Number || foreach(y -> caches!(d, y), x); d)
    caches!(d, _) = d

    # The default synthetic model has a loop adapter of rank 32 and input mixing; the second has neither.
    cases = [(AnviLLM.dory2_synthetic_gguf(), 1:4), (AnviLLM.dory2_synthetic_gguf(; adapter_rank = 0, input_mixing = false), 2:2)]
    nctx, chunk = 64, 8
    for (f, counts) in cases
        md = f.metadata
        md["tokenizer.ggml.tokens"] = fill("t", 512)
        p = AnviLLM.dory2_params(md)
        @test p.pattern == "M*M-*-M"
        rbytes = 4 * sum(AnviLLM.hdn_state_lengths(p.hdn))
        for loops_max in counts, loop_kv in (:per_loop, :last_loop)
            attention, recurrent = S.layer_shapes(md; loops_max, loop_kv)
            # Block 1 is an input attention layer, block 4 the recurrent one: one cache per loop, or one for every loop.
            @test length(attention) == (loop_kv === :per_loop ? 1 + loops_max : 2)
            @test all(==((; hd = p.hd, nh = p.nh, nkv = p.nkv, window = 0)), attention)
            # Blocks 0 and 6 run once, block 2 once per loop.
            @test recurrent == fill(rbytes, 2 + loops_max)

            placed = IdDict{Any, Int}()
            m = load_model(f, recorder(placed); warm = false, loops = 1, loops_max, loop_kv)
            l = S.memory_layout(f; chunk, snapshots = 0, loops_max, loop_kv)
            @test l.weights == S.tensor_bytes(f) - S.dory2_host_bytes(f) + S.loop_constant_bytes(f, loops_max)
            # What the model keeps on the device, but for its step id `ids0`, which no architecture's layout counts.
            @test kept(placed, m) - sizeof(m.ids0) == l.weights
            @test kept(placed, m) - sizeof(m.ids0) - (S.tensor_bytes(f) - S.dory2_host_bytes(f)) == S.loop_constant_bytes(f, loops_max)

            sp = IdDict{Any, Int}()
            st = ModelState(with_loops(m, loops_max), recorder(sp); nctx, chunk)
            @test sum(recurrent) == AnviLLM.trail_bytes((st.states, st.aux), 1)
            kv = sum(c -> sizeof(c.k) + sizeof(c.v), keys(caches!(IdDict{Any, Nothing}(), st.states)))
            pp, _ = S.state_layout(attention, recurrent, chunk, 1)
            # `state_layout` counts the attention scores scratch as `slope` per position and `T` more.
            a = attention[1]
            T = S.scores_bytes(a, 2AnviLLM.ATTN_CHUNK) - S.scores_bytes(a, AnviLLM.ATTN_CHUNK)
            slope = cld(T, AnviLLM.ATTN_CHUNK)
            @test kv == nctx * (pp - slope)
            scores = sizeof(st.buf.ia_scores)
            @test scores <= nctx * slope + T
            # Every other buffer the state places is within the scratch estimate.
            @test S.scratch_bytes(md, chunk, 0) >= sum(values(sp)) - kv - sum(recurrent) - scores
            release!(st)
            release!(m)
        end
    end
end

@testitem "--loops, --loops-max and --loop-kv parse, default from the file, and are refused for other architectures" setup = [RouterFiles] begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer
    using .RouterFiles: qwen_file, write_toml

    _, o = S.parse_serve_args(["m.gguf", "--loops", "2", "--loops-max=3", "--loop-kv", "last_loop"])
    @test (o[:loops], o[:loops_max], o[:loop_kv]) == (2, 3, :last_loop)
    @test !any(k -> haskey(S.parse_serve_args(["m.gguf"])[2], k), (:loops, :loops_max, :loop_kv))
    @test_throws "--loops needs a positive integer" S.parse_serve_args(["m.gguf", "--loops", "0"])
    @test_throws "--loops-max needs a positive integer" S.parse_serve_args(["m.gguf", "--loops-max", "two"])
    @test_throws "--loop-kv needs per_loop or last_loop" S.parse_serve_args(["m.gguf", "--loop-kv", "every_loop"])
    for flag in ("--loops", "--loops-max", "--loop-kv")
        @test_throws "$flag applies to one model" S.parse_serve_args(["--models-dir", "d", flag, flag == "--loop-kv" ? "per_loop" : "2"])
    end

    # The defaults: the file's num_loops, then --loops, then the file's recurrent_kv_cache_mode.
    g = AnviLLM.dory2_synthetic_gguf(; loops = 3, kv_mode = "last_loop")
    md = g.metadata
    @test S.loop_settings(md, nothing, nothing, nothing) == (3, 3, :last_loop)
    @test S.loop_settings(md, 2, nothing, nothing) == (2, 2, :last_loop)
    @test S.loop_settings(md, nothing, 4, :per_loop) == (3, 4, :per_loop)
    # A message names what was given, and where a defaulted value comes from.
    @test_throws "loops = 3 (the file's dory2.num_loops) exceeds loops_max = 2" S.loop_settings(md, nothing, 2, nothing)
    @test_throws "loops = 3 exceeds loops_max = 2" S.loop_settings(md, 3, 2, nothing)
    @test_throws "loops = 5 is outside 1:4 (dory2.loop_conditioning.max_loops)" S.loop_settings(md, 5, nothing, nothing)
    @test_throws "loops = 0 is outside 1:4" S.loop_settings(md, 0, 1, nothing)
    @test_throws "loops_max = 0 is outside 1:4" S.loop_settings(md, 1, 0, nothing)
    @test_throws "loops_max = 5 is outside 1:4 (dory2.loop_conditioning.max_loops)" S.loop_settings(md, 1, 5, nothing)
    # Without the keywords, a layout is sized as `load_model` loads: for the file's max_loops and recurrent_kv_cache_mode.
    g.metadata["tokenizer.ggml.tokens"] = fill("t", 512)
    @test S.layer_shapes(md) == S.layer_shapes(md; loops_max = 4, loop_kv = :last_loop)
    @test S.memory_layout(g) == S.memory_layout(g; loops_max = 4, loop_kv = :last_loop)
    @test_throws "loop_kv must be per_loop or last_loop" S.loop_settings(md, nothing, nothing, :every_loop)
    q = AnviLLM.qwen4exp_synthetic()
    q.metadata["tokenizer.ggml.tokens"] = fill("t", 512)
    @test S.loop_settings(q.metadata, nothing, nothing, nothing) === (nothing, nothing, nothing)
    for (loops, loops_max, loop_kv) in ((2, nothing, nothing), (nothing, 2, nothing), (nothing, nothing, :per_loop))
        @test_throws "apply to dory2 models; the architecture is qwen4exp" S.loop_settings(q.metadata, loops, loops_max, loop_kv)
    end
    @test_throws "apply to dory2 models" S.memory_layout(q; loops_max = 2)
    @test_throws "apply to dory2 models" S.memory_layout(q; loop_kv = :per_loop)

    mktempdir() do dir
        # serve's engine refuses them before it loads the model.
        qwen_file(joinpath(dir, "Q.gguf"))
        saved = S.DEVICE[]
        try
            S.DEVICE[] = Array
            @test_throws "apply to dory2 models; the architecture is qwen35" S.Engine(joinpath(dir, "Q.gguf"); loops = 2)
        finally
            S.DEVICE[] = saved
        end

        # Override files: the keys of a dory2 model reach its entry and its layout; on another model they are an error.
        g.metadata["tokenizer.ggml.tokens"] = fill("t", 512)
        g.metadata["tokenizer.chat_template"] = "{{ messages }}"
        for name in ("D", "E", "F", "G", "L", "P", "R", "S", "U")
            AnviLLM.write_synthetic_gguf(joinpath(dir, "$name.gguf"), g)
        end
        write_toml(joinpath(dir, "D.anvillm.toml"), Dict("loops" => 2, "loops_max" => 4, "loop_kv" => "per_loop"))
        write_toml(joinpath(dir, "F.anvillm.toml"), Dict("loops" => 0))
        write_toml(joinpath(dir, "G.anvillm.toml"), Dict("loop_kv" => "every_loop"))
        write_toml(joinpath(dir, "Q.anvillm.toml"), Dict("loops_max" => 2))
        # Speculation under last_loop is refused at discovery, as `serve` refuses it.
        write_toml(joinpath(dir, "L.anvillm.toml"), Dict("loop_kv" => "last_loop", "spec_type" => "ngram-simple"))
        write_toml(joinpath(dir, "P.anvillm.toml"), Dict("loop_kv" => "per_loop", "spec_type" => "ngram-simple"))
        # `draft-loop` needs no draft file: `draft_max` is its drafts per step, and last_loop refuses it too.
        write_toml(joinpath(dir, "R.anvillm.toml"), Dict("loop_kv" => "per_loop", "spec_type" => "draft-loop", "draft_max" => 3))
        write_toml(joinpath(dir, "S.anvillm.toml"), Dict("loop_kv" => "last_loop", "spec_type" => "draft-loop"))
        write_toml(joinpath(dir, "U.anvillm.toml"), Dict("loop_kv" => "per_loop", "loops" => 1, "loops_max" => 1, "spec_type" => "draft-loop"))
        qwen_file(joinpath(dir, "T.gguf"))
        write_toml(joinpath(dir, "T.anvillm.toml"), Dict("spec_type" => "draft-loop"))
        # A file whose metadata asks for input mixing but which lacks its tensors is skipped, naming the tensor.
        h = AnviLLM.dory2_synthetic_gguf(; input_mixing = false)
        h.metadata["dory2.loop_input_mixing"] = true
        @test_throws "the file lacks the tensor loop_input_mix.weight" S.dory2_host_bytes(h)
        merge!(h.metadata, Dict("tokenizer.ggml.tokens" => fill("t", 512), "tokenizer.chat_template" => "{{ messages }}"))
        AnviLLM.write_synthetic_gguf(joinpath(dir, "H.gguf"), h)
        log = IOBuffer()
        entries = Dict(e.id => e for e in S.discover_models(dir; log))
        @test !haskey(entries, "H") && occursin("the file lacks the tensor loop_input_mix.weight", String(take!(log)))
        d, e = entries["D"], entries["E"]
        @test (d.loops, d.loops_max, d.loop_kv) == (2, 4, :per_loop) && isnothing(d.error)
        @test d.layout == S.memory_layout(g; loops_max = 4, loop_kv = :per_loop)
        @test (e.loops, e.loops_max, e.loop_kv) == (3, 3, :last_loop) && isnothing(e.error)
        @test e.layout == S.memory_layout(g; loops_max = 3, loop_kv = :last_loop)
        @test occursin("loops must be a positive integer", entries["F"].error)
        @test occursin("loop_kv must be \"per_loop\" or \"last_loop\"", entries["G"].error)
        @test occursin("apply to dory2 models; the architecture is qwen35", entries["Q"].error)
        @test isnothing(entries["Q"].loops)
        @test entries["L"].error == "speculative decoding needs --loop-kv per_loop for dory2"
        @test isnothing(entries["P"].error)
        r = entries["R"]
        @test isnothing(r.error) && isnothing(r.draft) && r.draft_max == 3
        @test r.layout == S.memory_layout(g; draft_max = 3, head = false, r.loops_max, loop_kv = :per_loop)
        @test entries["S"].error == "speculative decoding needs --loop-kv per_loop for dory2"
        @test occursin("spec_type draft-loop applies to dory2 models; the architecture of", entries["T"].error)
        @test entries["U"].error == "--spec-type draft-loop drafts with one loop and needs loops_max of at least 2, not 1"
        # The host budget does not count --cache-ram for a last_loop model (E), which keeps no prompt cache.
        small = Dict(e.id => e.error for e in S.discover_models(dir; log = devnull, host_budget_mib = 4096))
        @test isnothing(small["E"]) && occursin("over host_budget_mib = 4096", small["D"])
        # /models lists a dory2 model's loop settings with its args.
        listed = Dict(m["id"] => m["status"]["args"] for m in S.router_models_json(S.Router(collect(values(entries)), identity; log = devnull))["data"])
        @test ["--loops", "2", "--loops-max", "4", "--loop-kv", "per_loop"] ⊆ listed["D"]
        @test ["--loops", "3", "--loops-max", "3", "--loop-kv", "last_loop"] ⊆ listed["E"]
        @test !("--loops" in listed["Q"])
    end
end

# Engines on the synthetic dory2 model, on the device ANVILLM_TEST_BACKEND names ("cpu" runs them on the host).
@testmodule Dory2Engine begin
    using AnviLLM, AnviLLMServer, JSON
    const S = AnviLLMServer

    const BACKEND = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu")
    BACKEND == "cpu" ? (S.DEVICE[] = Array) : withenv(S.load_device_package, "ANVILLM_DEVICE" => BACKEND)

    # `g` with GPT-2's byte alphabet as its vocabulary (token `b` is byte `b`) and 256 control tokens, and a chat template
    # that writes the messages' contents, so that a prompt of letters is those letters' tokens.
    function byte_tokenizer!(g)
        md = g.metadata
        md["tokenizer.ggml.model"] = "gpt2"
        md["tokenizer.ggml.pre"] = "qwen35"
        md["tokenizer.ggml.tokens"] = [string.(AnviLLM.BYTE_CHARS); ["<|f$i|>" for i in 256:511]]
        md["tokenizer.ggml.token_type"] = Int32[fill(1, 256); fill(3, 256)]
        md["tokenizer.ggml.merges"] = ["<|f256|> <|f257|>"]
        md["tokenizer.ggml.eos_token_id"] = UInt32(510)
        md["tokenizer.chat_template"] = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
        return g
    end

    # The synthetic dory2 model with random weights and the KV mode `kv_mode`, written in `dir`.
    file(dir; kv_mode = "per_loop") =
        AnviLLM.write_synthetic_gguf(joinpath(dir, "dory2-$kv_mode.gguf"), byte_tokenizer!(AnviLLM.dory2_synthetic_gguf(; seed = 1, kv_mode)))

    engine(path; kw...) = S.Engine(path; ctx = 256, chunk = 8, fit_ctx = () -> 256, kw...)

    # A greedy request for `text`; with `probs`, it asks for the probabilities of its tokens.
    request(text; probs = true, kw...) = Dict{String, Any}(
        "messages" => [Dict("role" => "user", "content" => text)], "max_tokens" => 4, "temperature" => 0,
        (probs ? ("logprobs" => true, "top_logprobs" => 5) : ())..., (String(k) => v for (k, v) in kw)...,
    )

    # The reply's tokens and their probabilities and candidates, as values that compare bit for bit.
    function run!(e, body)
        c = S.complete(e, body, S.gen_spec(body))
        return [(p.id, p.prob, [(t.id, t.prob) for t in p.top]) for p in c.probs]
    end

    # Collects what an endpoint sends in place of an HTTP stream: JSON bodies, parsed, and event-stream text.
    struct Sent
        out::Vector{Any}
    end
    S.send_json!(r::Sent, status, data) = (push!(r.out, JSON.parse(JSON.json(data))); nothing)
    S.start_sse!(::Sent) = nothing
    S.sse!(r::Sent, text::AbstractString) = (push!(r.out, text); nothing)

    # The status and message of the `ApiError` that `f()` throws.
    function api_error(f)
        try
            f()
        catch err
            err isa S.ApiError && return err.status, err.message
            rethrow()
        end
        return error("no ApiError was thrown")
    end
end

@testitem "num_loops outside 1:loops_max, of the wrong type or on another architecture is a 400 naming the range" setup = [Dory2Engine] begin
    using AnviLLM, AnviLLMServer, JSON
    const S = AnviLLMServer
    D = Dory2Engine
    for (body, loops_max) in (
            """{"num_loops":0}""" => 4, """{"num_loops":5}""" => 4, """{"num_loops":3}""" => 2, """{"num_loops":2.5}""" => 4,
            """{"num_loops":"2"}""" => 4, """{"num_loops":2,"vllm_xargs":{"num_loops":3}}""" => 4,
            """{"num_loops":true}""" => 4, """{"num_loops":2.0}""" => 4, """{"vllm_xargs":{"num_loops":true}}""" => 4,
            # Each field is checked, not only the one that is used: `1 == true` and `2 == 2.0`.
            """{"num_loops":1,"vllm_xargs":{"num_loops":true}}""" => 4, """{"num_loops":2,"vllm_xargs":{"num_loops":2.0}}""" => 4,
        )
        status, message = D.api_error(() -> S.loops_field(JSON.parse(body), 1, loops_max))
        @test status == 400 && occursin("1:$loops_max", message)
    end
    for body in ("""{"vllm_xargs":"num_loops=3"}""", """{"vllm_xargs":[3]}""")
        @test D.api_error(() -> S.loops_field(JSON.parse(body), 1, 4)) == (400, "'vllm_xargs' must be an object, not $(JSON.json(JSON.parse(body)["vllm_xargs"]))")
    end
    @test D.api_error(() -> S.loops_field(JSON.parse("""{"num_loops":2}"""), 0, 0)) == (400, "'num_loops' applies to dory2 models only")
    @test S.loops_field(JSON.parse("{}"), 2, 4) == 2
    @test S.loops_field(JSON.parse("""{"num_loops":3}"""), 2, 4) == 3
    @test S.loops_field(JSON.parse("""{"vllm_xargs":{"num_loops":4}}"""), 2, 4) == 4
    @test S.loops_field(JSON.parse("""{"vllm_xargs":{"seed":4}}"""), 2, 4) == 2
    @test S.loops_field(JSON.parse("""{"num_loops":1,"vllm_xargs":{"num_loops":1}}"""), 2, 4) == 1
    @test S.loops_field(JSON.parse("{}"), 0, 0) == 0

    # An engine refuses them before it runs anything: what the state holds stays.
    dir = mktempdir()
    path = D.file(dir)
    e = D.engine(path; loops = 2, loops_max = 2)
    D.run!(e, D.request("abc"; num_loops = 1))
    held = copy(e.held)
    @test !isempty(held) && e.loops == 1
    status, message = D.api_error(() -> D.run!(e, D.request("abc"; num_loops = 3)))
    @test status == 400 && occursin("1:2", message) && e.held == held && e.loops == 1
    @test !haskey(S.chat_response("id", "m", S.ParsedReply("", "x", S.ToolCall[]), String[], :stop, 3, 4)["usage"], "num_loops")
    # Every reply path reports the count, the Anthropic API's included: chat and messages, whole and streamed. The count
    # asked for differs from the engine's default.
    function sent(endpoint, body)
        r = D.Sent(Any[])
        endpoint(e, r, body)
        return r.out
    end
    chat = D.request("abc"; probs = false, num_loops = 1)
    @test only(sent(S.chat_completions, chat))["usage"]["num_loops"] == 1
    stream = join(sent(S.chat_completions, merge(chat, Dict("stream" => true, "stream_options" => Dict("include_usage" => true)))))
    chunks = [JSON.parse(m[1]) for m in eachmatch(r"^data: (\{.*\})$"m, stream)]
    @test only(c["usage"]["num_loops"] for c in chunks if haskey(c, "usage")) == 1
    anthropic = Dict{String, Any}("messages" => [Dict("role" => "user", "content" => "abc")], "max_tokens" => 4, "temperature" => 0, "num_loops" => 1)
    @test only(sent(S.messages, anthropic))["usage"]["num_loops"] == 1
    events = join(sent(S.messages, merge(anthropic, Dict("stream" => true))))
    @test JSON.parse(only(eachmatch(r"event: message_delta\ndata: (.*)\n", events))[1])["usage"]["num_loops"] == 1
    xargs = merge(anthropic, Dict("vllm_xargs" => Dict("num_loops" => 1)))
    delete!(xargs, "num_loops")
    @test only(sent(S.messages, xargs))["usage"]["num_loops"] == 1
    close(e)
    e = D.engine(path)
    status, message = D.api_error(() -> D.run!(e, D.request("abc"; num_loops = 5)))
    @test status == 400 && occursin("1:4", message)
    close(e)
    q = D.byte_tokenizer!(first(AnviLLM.synthetic_ggufs(Val(:qwen35))))
    e = D.engine(AnviLLM.write_synthetic_gguf(joinpath(dir, "qwen35.gguf"), q))
    for body in (D.request("abc"; num_loops = 2), D.request("abc"; vllm_xargs = Dict("num_loops" => 2)))
        status, message = D.api_error(() -> D.run!(e, body))
        @test status == 400 && occursin("dory2", message)
    end
    @test iszero(S.complete(e, D.request("abc"), S.gen_spec(D.request("abc"))).loops)
    @test !haskey(only(sent(S.chat_completions, D.request("abc"; probs = false)))["usage"], "num_loops")
    close(e)
end

@testitem "a request with another num_loops recomputes its prompt and equals a fresh run" setup = [Dory2Engine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = Dory2Engine
    path = D.file(mktempdir())
    text = "the quick brown fox jumps"
    e = D.engine(path)
    a = D.run!(e, D.request(text; num_loops = 2))
    b = D.run!(e, D.request(text; num_loops = 3))
    @test e.loops == 3 && e.resumed == (:none, 0)
    fresh = D.engine(path; loops = 3)
    @test fresh.loops == 3
    @test b == D.run!(fresh, D.request(text))
    close(fresh)
    @test a != b
    # The prompt cache keeps the loop count of what it holds: B's prompt is not one of 2 loops.
    S.park!(e, e.prompt_cache)
    ids = first(S.prompt_ids(e, D.request(text)))
    @test !isnothing(S.best_cached(e.prompt_cache, ids, 0, 0; loops = 3))
    @test isnothing(S.best_cached(e.prompt_cache, ids, 0, 0; loops = 2))
    @test D.run!(e, D.request(text; num_loops = 2)) == a
    @test e.loops == 2 && e.resumed == (:none, 0)
    close(e)
    # A view's snapshot is refreshed in place: with one snapshot, the second prompt reuses the first's.
    e = D.engine(path; snapshots = 1)
    D.run!(e, D.request("zzzz yyyy"; num_loops = 2))
    @test e.state.aux isa AnviLLM.LoopView
    @test D.run!(e, D.request(text; num_loops = 2)) == a
    close(e)
    # A view's prompt is parked in the prompt cache and restored from it.
    e = D.engine(path)
    for t in (text, "zzzz yyyy", text * " over")
        D.run!(e, D.request(t; num_loops = 2, probs = false))
    end
    @test e.state.aux isa AnviLLM.LoopView && e.resumed != (:none, 0)
    close(e)
    # Checkpoints keep their loop count too.
    points = [S.Checkpoint(nothing, 16, 1, Float32[], 3)]
    @test isnothing(S.best_checkpoint(points, 0, 20, 2))
    @test S.best_checkpoint(points, 0, 20, 3) === only(points)
end

@testitem "under last_loop a request's result does not depend on earlier requests" setup = [Dory2Engine] begin
    using AnviLLMServer
    const S = AnviLLMServer
    D = Dory2Engine
    dir = mktempdir()
    p = "the quick brown fox jumps over"
    pq = p * " the lazy dog"
    other = "zzzz yyyy xxxx"
    for mode in ("last_loop", "per_loop")
        path = D.file(dir; kv_mode = mode)
        fresh = D.engine(path)
        want = D.run!(fresh, D.request(pq))
        close(fresh)
        e, startup = mktemp() do p, io
            engine = redirect_stderr(() -> D.engine(path), io)
            close(io)
            engine, read(p, String)
        end
        last_loop = mode == "last_loop"
        # The startup line says what last_loop keeps, not a cache-ram budget it never uses.
        @test occursin("loop_kv last_loop: no snapshots, ctx checkpoints or prompt cache", startup) == last_loop
        @test occursin("within cache-ram", startup) != last_loop
        @test S.is_last_loop(e) == last_loop
        # P, then P + Q: the state holds P, and under per_loop a snapshot one token before its end.
        D.run!(e, D.request(p))
        got = D.run!(e, D.request(pq))
        @test (e.resumed == (:none, 0)) == last_loop
        last_loop && @test got == want
        # P, another prompt, then P + Q.
        S.invalidate!(e)
        D.run!(e, D.request(p))
        D.run!(e, D.request(other))
        if last_loop
            # Nothing a later request could reuse is kept: no snapshots, checkpoints or prompt cache.
            @test iszero(e.max_snapshots) && isempty(e.saved) && iszero(e.max_checkpoints) && isnothing(e.prompt_cache)
        else
            # The prompt cache holds P, and `best_cached` offers it, but never under last_loop.
            @test !isempty(e.saved)
            ids = first(S.prompt_ids(e, D.request(pq)))
            args = (e.prompt_cache, ids, S.shared_prefix(e.held, ids), length(e.held))
            @test !isnothing(S.best_cached(args...; e.loops))
            @test isnothing(S.best_cached(args...; e.loops, last_loop = true))
        end
        got = D.run!(e, D.request(pq))
        @test (e.resumed == (:none, 0)) == last_loop
        last_loop && @test got == want
        close(e)
    end
end

@testitem "a warmed-up engine replies as a fresh one, at every loop count" setup = [Dory2Engine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = Dory2Engine
    dir = mktempdir()
    q = D.byte_tokenizer!(first(AnviLLM.synthetic_ggufs(Val(:qwen35))))
    paths = [AnviLLM.write_synthetic_gguf(joinpath(dir, "qwen35.gguf"), q); [D.file(dir; kv_mode) for kv_mode in ("per_loop", "last_loop")]]
    counts(e) = iszero(S.loop_limit(e)) ? [nothing] : [nothing; 1:S.loop_limit(e)]
    request(text, k) = isnothing(k) ? D.request(text) : D.request(text; num_loops = k)
    # A request whose prompt extends what the warm-up's requests leave held, so that held tokens whose state is gone
    # would be continued from.
    function extending_text(path)
        probe = D.engine(path)
        for k in (iszero(S.loop_limit(probe)) ? (nothing,) : 1:S.loop_limit(probe))
            S.complete(probe, S.warm_request(k), S.gen_spec(S.warm_request(k)))
        end
        held = copy(probe.held)
        text = String(AnviLLM.detokenize(probe.tokenizer, held; special = true)) * " there"
        @test first(S.prompt_ids(probe, D.request(text)))[eachindex(held)] == held
        close(probe)
        return text
    end
    for path in paths, text in ("Hi there, quick brown fox", extending_text(path))
        ks = let e = D.engine(path)
            c = counts(e)
            close(e)
            c
        end
        for k in ks
            fresh = D.engine(path)
            want = D.run!(fresh, request(text, k))
            close(fresh)
            e = D.engine(path)
            @test S.warm!(e) === e
            @test isempty(e.held) && isempty(e.saved) && isempty(e.checkpoints) && e.loops == e.default_loops
            @test D.run!(e, request(text, k)) == want
            close(e)
        end
    end
    # The fields of a lookup's drafters, as values that compare with `==`.
    plain(x::Union{Number, Symbol, AbstractString, Nothing}) = x
    plain(x::Union{AbstractArray, Tuple}) = map(plain, x)
    plain(x) = map(n -> plain(getfield(x, n)), fieldnames(typeof(x)))
    lookup() = AnviLLM.Lookup(
        ["ngram-map-k4v", "ngram-mod"]; spec_ngram_map_k4v_size_n = 1, spec_ngram_map_k4v_size_m = 2,
        spec_ngram_mod_n_match = 1, spec_ngram_mod_n_min = 1, spec_ngram_mod_n_max = 2,
    )
    for path in paths[1:2]
        fresh = D.engine(path; lookup = lookup())
        e = S.warm!(D.engine(path; lookup = lookup()))
        # The warm-up does not draft, so its prompts are in no n-gram table.
        @test plain(e.draft.speculator.lookup) == plain(fresh.draft.speculator.lookup)
        body = D.request("abcabcabcabcabcabc"; probs = false, max_tokens = 24)
        said(e) = (r = S.complete(e, body, S.gen_spec(body)).reply; (r.content, r.reasoning))
        @test said(e) == said(fresh)
        @test e.draft.speculator.drafted == fresh.draft.speculator.drafted > 0
        close(e)
        close(fresh)
    end
end

@testitem "a warm-up runs to its end in a job whose client has gone" setup = [Dory2Engine] begin
    using AnviLLMServer
    const S = AnviLLMServer
    D = Dory2Engine
    # Stands in for the worker: `progress!` stamps it for the watchdog.
    mutable struct Watched
        @atomic stamp::UInt64
    end
    w = Watched(0)
    job = S.Job(identity, "POST /v1/chat/completions")
    S.cancel!(job)
    e = D.engine(D.file(mktempdir()))
    Base.ScopedValues.with(S.RUNNING => (w, job)) do
        # A request in the job ends at its first step, ...
        @test_throws S.Cancelled S.complete(e, D.request("abc"), S.gen_spec(D.request("abc")))
        # ... but the warm-up, like the rest of a load, runs to its end and still reports progress.
        @test S.warm!(e) === e
    end
    @test (@atomic w.stamp) > 0
    @test isempty(e.held) && e.loops == e.default_loops
    @test !isempty(D.run!(e, D.request("abc")))
    close(e)
end

@testitem "under last_loop lookup drafting is refused" setup = [Dory2Engine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = Dory2Engine
    path = D.file(mktempdir())
    lookup_options = (; spec_ngram_simple_size_n = 2, spec_ngram_simple_size_m = 4)
    @test_throws "speculative decoding needs --loop-kv per_loop for dory2" S.serve(path; ctx = 256, chunk = 8, port = 0, spec_type = "ngram-simple", lookup_options, loop_kv = :last_loop)
    # A last_loop model keeps no prompt cache or checkpoints, so --cache-ram counts against no host budget: the
    # last_loop serve fails on the speculation, after the budget check, and the per_loop one on the budget.
    @test_throws "speculative decoding needs --loop-kv per_loop for dory2" S.serve(path; ctx = 256, chunk = 8, port = 0, spec_type = "ngram-simple", lookup_options, loop_kv = :last_loop, host_budget_mib = 4096)
    @test_throws "over host_budget_mib = 4096" S.serve(path; ctx = 256, chunk = 8, port = 0, loop_kv = :per_loop, host_budget_mib = 4096)
    @test_throws "dory2 has no draft head; n-gram lookup is supported with --loop-kv per_loop" D.engine(path; draft = path)
    shift = "context shift is not supported for dory2: its recurrent (delta product) layers' state summarizes the discarded tokens"
    @test_throws shift D.engine(path; context_shift = true)
    # Before the context is known (a router model without a ctx), the architecture alone is refused.
    @test S.shift_unsupported(AnviLLM.read_split_gguf(path).metadata, nothing, 8) == shift
    # `serve` builds its engine only after checking the device's free memory, which the CPU backend does not report, so
    # the per_loop half builds the Engine directly, with the lookup `serve` makes of the same options.
    e = D.engine(path; lookup = S.spec_lookup("ngram-simple", nothing, lookup_options), loop_kv = :per_loop)
    @test !isnothing(e.draft) && all(!isnothing, e.drafts)
    # `memory_layout` counts the buffers of each count's speculator below loops_max as the speculator allocates them.
    f = AnviLLM.read_split_gguf(path)
    md, n, chunk = f.metadata, e.draft.speculator.nmax, e.state.pre.chunk
    layout = S.memory_layout(f; chunk, snapshots = 4, draft_max = n, head = false, loops_max = 4, loop_kv = :per_loop)
    attention, recurrent = S.layer_shapes(md; loops_max = 4, loop_kv = :per_loop)
    others = S.state_layout(attention, recurrent, chunk, 1 + 4 + n + 1; reach = S.dense_reach(md))[2] + S.scratch_bytes(md, chunk, n)
    buffers(sp) = sum(sizeof, (sp.logits, sp.hidden, sp.pending, sp.next, sp.drafts))
    @test layout.fixed - others == sum(k -> buffers(e.drafts[k].speculator), 1:3)
    # Under last_loop it counts no snapshots or checkpoints.
    last_loop = S.memory_layout(f; chunk, snapshots = 4, loops_max = 4, loop_kv = :last_loop)
    @test last_loop == S.memory_layout(f; chunk, snapshots = 0, loops_max = 4, loop_kv = :last_loop) && iszero(last_loop.snapshot)
    # Each loop count decodes with its own speculator.
    D.run!(e, D.request("abcabcabcabc"; num_loops = 2, probs = false))
    @test e.loops == 2 && e.draft === e.drafts[2]
    @test e.draft.speculator.cycles > 0 && iszero(e.drafts[4].speculator.cycles)
    close(e)
end

@testitem "draft-loop decodes each count above one loop with the model's own drafts, alone and after a lookup, and replies as an engine without it" setup = [Dory2Engine, RouterFiles] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = Dory2Engine
    path = D.file(mktempdir())
    @test AnviLLM.spec_loop_draft("ngram-mod, draft-loop") && !AnviLLM.spec_loop_draft("ngram-mod,draft-mtp")
    @test AnviLLM.spec_types_from_names("draft-loop,ngram-mod") == (["ngram-mod"], false, nothing)
    @test isnothing(S.spec_lookup("draft-loop", nothing, (;)))
    @test_throws "speculative decoding needs --loop-kv per_loop for dory2" D.engine(path; loop_draft = true, loop_kv = :last_loop)
    @test_throws "--spec-type draft-loop drafts with one loop and needs loops_max of at least 2, not 1" D.engine(path; loop_draft = true, loops = 1, loops_max = 1, loop_kv = :per_loop)
    @test_throws "draft_max = 8 must be less than chunk = 8" D.engine(path; loop_draft = true, draft_max = 8, loop_kv = :per_loop)
    qwen = joinpath(dirname(path), "qwen.gguf")
    RouterFiles.qwen_file(qwen)
    @test_throws "--spec-type draft-loop applies to dory2 models; the architecture is qwen35" D.engine(qwen; loop_draft = true)
    # The command line takes --draft-max for the loop draft without --draft: the model's architecture is what it refuses.
    rc, said_cli = mktemp() do file, io
        rc = redirect_stderr(() -> S.run_cli(["serve", "--spec-type", "draft-loop", "--draft-max", "2", qwen]), io)
        flush(io)
        rc, read(file, String)
    end
    @test rc == 2 && occursin("anvillm: --spec-type draft-loop applies to dory2 models; the architecture is qwen35", said_cli)
    plain = D.engine(path; loop_kv = :per_loop)
    e = D.engine(path; loop_draft = true, draft_max = 3, loop_kv = :per_loop)
    # One loop is the drafter's own count: it has no speculator.
    @test isnothing(e.drafts[1]) && all(k -> e.drafts[k].speculator.head isa AnviLLM.LoopDraft, 2:4)
    # The state of one loop is the drafter's view.
    @test e.states[1] === e.drafts[4].speculator.head.st && e.models[1] === e.drafts[4].speculator.head.model
    said(e, body) = (r = S.complete(e, body, S.gen_spec(body)).reply; (r.content, r.reasoning))
    for num_loops in 1:4
        # A request for probabilities decodes without drafts, the other with them.
        body = D.request("abcabcabc"; num_loops, max_tokens = 12)
        @test D.run!(e, body) == D.run!(plain, body)
        body = D.request("abcabcabc"; num_loops, max_tokens = 12, probs = false)
        @test said(e, body) == said(plain, body)
    end
    @test all(k -> e.drafts[k].speculator.drafted > 0, 2:4)
    close(e)

    # With a lookup, a repeated n-gram's continuation is the draft and the one-loop model drafts the other cycles;
    # one loop drafts from the lookup alone.
    lookup_options = (; spec_ngram_simple_size_n = 2, spec_ngram_simple_size_m = 4)
    e = D.engine(path; loop_draft = true, draft_max = 3, lookup = S.spec_lookup("ngram-simple,draft-loop", nothing, lookup_options), loop_kv = :per_loop)
    @test isnothing(e.drafts[1].speculator.head) && all(k -> e.drafts[k].speculator.head isa AnviLLM.LoopDraft, 2:4)
    for num_loops in 1:4
        body = D.request("abababababababab"; num_loops, max_tokens = 40, probs = false)
        @test said(e, body) == said(plain, body)
        sp = e.drafts[num_loops].speculator
        @test sp.lookup_cycles > 0 && (num_loops == 1 ? sp.drafted == sp.lookup_drafted : sp.drafted > sp.lookup_drafted)
    end
    close(e)
    close(plain)
end

@testitem "Mistral's [THINK] reasoning is split from content as llama.cpp does" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    none = Dict{String, Any}()
    mistral = S.MistralReply()

    # The format is found from the chat template, as llama.cpp's ministral3 handler is.
    source = read(joinpath(@__DIR__, "chat_templates", "nemochonk.jinja"), String)
    @test S.reply_format(source) isa S.MistralReply
    @test S.reply_format(source, S.ChatTemplate(source)) isa S.MistralReply
    @test S.reasoning_effort_levels(S.ChatTemplate(source))[1] == ["low", "high", "max"]
    @test S.reply_format(replace(source, "[ARGS]" => "[ARGUMENTS]")) isa S.PlainReply
    @test S.reply_format(source * "[CALL_ID]") isa S.PlainReply
    @test S.reply_format(replace(source, "[TOOL_CALLS]" => "[CALLS]")) isa S.PlainReply
    @test S.reply_format(replace(source, "[SYSTEM_PROMPT]" => "[SYS]")) isa S.PlainReply

    # The template writes no generation prompt: the model opens its own block.
    r = S.parse_reply(mistral, "", "[THINK]I should write code.[/THINK]```julia\nf() = 1\n```", none, false)
    @test (r.reasoning, r.content) == ("I should write code.", "```julia\nf() = 1\n```")
    # Whitespace after the closing tag is dropped; whitespace inside the reasoning is kept.
    r = S.parse_reply(mistral, "", "[THINK] a\nb\n[/THINK]\n\n  Answer.\n", none, false)
    @test (r.reasoning, r.content) == (" a\nb\n", "Answer.\n")
    # No block: the whole text is content, without its leading whitespace.
    r = S.parse_reply(mistral, "", "\n Hello [THINK]x", none, false)
    @test (r.reasoning, r.content) == ("", "Hello [THINK]x")
    # A whitespace-only block is no reasoning.
    r = S.parse_reply(mistral, "", "[THINK]\n[/THINK]Hi", none, false)
    @test (r.reasoning, r.content) == ("", "Hi")
    # A call that opens before the block closes ends the reasoning and is left in the content.
    r = S.parse_reply(mistral, "", "[THINK]call it[TOOL_CALLS]f[ARGS]{}", none, false)
    @test (r.reasoning, r.content) == ("call it", "[TOOL_CALLS]f[ARGS]{}")
    # Whitespace-only means space, newline, carriage return and tab; other Unicode spaces are reasoning.
    r = S.parse_reply(mistral, "", "[THINK] \n\r\t[/THINK]Hi", none, false)
    @test (r.reasoning, r.content) == ("", "Hi")
    r = S.parse_reply(mistral, "", "[THINK]\u00a0[/THINK]Hi", none, false)
    @test (r.reasoning, r.content) == ("\u00a0", "Hi")
    # [THINK] opens a block only at the very start of the text.
    r = S.parse_reply(mistral, "", " [THINK]x[/THINK]y", none, false)
    @test (r.reasoning, r.content) == ("", "[THINK]x[/THINK]y")
    # A reply cut off inside the reasoning has reasoning and no content.
    r = S.parse_reply(mistral, "", "[THINK]still thinking", none, false)
    @test (r.reasoning, r.content) == ("still thinking", "")
    # A generation prompt that opened the block continues it.
    r = S.parse_reply(mistral, "[THINK]", "so far[/THINK]done", none, false)
    @test (r.reasoning, r.content) == ("so far", "done")

    # Streaming: a longer text only extends the results, and nothing of a tag leaks.
    full = "[THINK]plan\nit[/THINK]\n```julia\nx = 1\n```"
    function grows(text)
        prev = S.parse_reply(mistral, "", "", none, true)
        for k in 1:ncodeunits(text)
            cur = S.parse_reply(mistral, "", text[1:thisind(text, k)], none, true)
            @test startswith(cur.reasoning, prev.reasoning) && startswith(cur.content, prev.content)
            @test !occursin("[", cur.reasoning) && !occursin("THINK]", cur.content)
            prev = cur
        end
        return prev
    end
    prev = grows(full)
    @test (prev.reasoning, prev.content) == ("plan\nit", "```julia\nx = 1\n```")
    @test S.parse_reply(mistral, "", "[THI", none, true).content == ""
    @test S.parse_reply(mistral, "", "ab[/THI", none, true).content == "ab[/THI"
    @test S.parse_reply(mistral, "", "[THINK]ab[/THI", none, true).reasoning == "ab"
    @test S.parse_reply(mistral, "", "[THINK]ab[/THI", none, false).reasoning == "ab[/THI"
    # Part of the call tag that ends the reasoning is held back too.
    @test S.parse_reply(mistral, "", "[THINK]ab[TOOL_CALLS", none, true).reasoning == "ab"
    @test S.parse_reply(mistral, "", "[THINK]ab[TOOL_CALLS", none, false).reasoning == "ab[TOOL_CALLS"
    # Multibyte text split across chunks is released only whole.
    bytes = collect(codeunits("[THINK]é€ ok[/THINK]\n😀 x"))
    for cut in 1:(length(bytes) - 1)
        d = S.TextDecoder()
        text = S.decode!(d, bytes[1:cut])
        early = S.parse_reply(mistral, "", text, none, true)
        text *= S.decode!(d, bytes[(cut + 1):end])
        late = S.parse_reply(mistral, "", text, none, true)
        @test isvalid(early.reasoning) && isvalid(early.content)
        @test startswith(late.reasoning, early.reasoning) && startswith(late.content, early.content)
        @test (late.reasoning, late.content) == ("é€ ok", "😀 x")
    end

    # The template writes no generation prompt, so the reply starts at the text the model generates.
    template = S.ChatTemplate(source)
    engine = (; template, format = S.reply_format(source, template), defaults = Dict{String, Any}(), bos = "<s>", eos = "</s>")
    body = JSON.parse("{\"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}]}")
    prompt, genprompt = S.render_prompt(engine, body)
    @test genprompt == "" && endswith(prompt, "[/INST]")
end

@testitem "--override-kv: command line, override file, and the router entry's metadata" begin
    using AnviLLMServer, AnviLLM, GGUFForge, TOML
    const S = AnviLLMServer

    _, o = S.parse_serve_args(["m.gguf", "--override-kv", "tokenizer.ggml.pre=str:inkling2,a.n=int:3", "--override-kv=a.b=bool:true"])
    @test o[:override_kv] == ["tokenizer.ggml.pre" => "inkling2", "a.n" => 3, "a.b" => true]
    @test_throws "unknown type \"text\"" S.parse_serve_args(["m.gguf", "--override-kv", "k=text:x"])
    @test_throws "malformed metadata override \"k\"" S.parse_serve_args(["m.gguf", "--override-kv", "k"])
    @test_throws "--override-kv needs a value" S.parse_serve_args(["m.gguf", "--override-kv"])
    @test_throws "--override-kv applies to one model" S.parse_serve_args(["--models-dir", "/models", "--override-kv", "k=int:1"])
    @test occursin("--override-kv KEY=TYPE:VALUE", S.USAGE)

    f = first(AnviLLM.synthetic_ggufs(Val(:gemma4)))
    mktempdir() do dir
        file = joinpath(dir, "g.anvillm.toml")
        write_toml(t) = open(io -> TOML.print(io, t), file, "w")
        write_toml(Dict("override_kv" => "tokenizer.ggml.pre=str:inkling2"))
        @test S.read_override(file)["override_kv"] == ["tokenizer.ggml.pre" => "inkling2"]
        write_toml(Dict("override_kv" => ["a.n=int:1", "a.x=float:2.5,a.s=str:y"]))
        @test S.read_override(file)["override_kv"] == ["a.n" => 1, "a.x" => 2.5, "a.s" => "y"]
        write_toml(Dict("override_kv" => 3))
        @test_throws "override_kv must be a string or an array of strings" S.read_override(file)
        write_toml(Dict("override_kv" => "k=int:x"))
        @test_throws "override_kv: metadata override \"k=int:x\": \"x\" is not a valid int" S.read_override(file)

        # The router applies the file's overrides before it reads the metadata: here the training context.
        kvs = Pair{String, Any}[k => v for (k, v) in f.metadata]
        push!(kvs, "tokenizer.chat_template" => "{{ messages }}", "tokenizer.ggml.tokens" => ["t$i" for i in 1:8])
        GGUFForge.write_gguf(joinpath(dir, "g.gguf"), kvs, Pair{String, Any}["blk.0.attn_norm.weight" => ones(Float32, 8)])
        rm(file)
        @test only(S.discover_models(dir; chunk = 16)).trained == 4096
        write_toml(Dict("override_kv" => "gemma4.context_length=int:8192"))
        e = only(S.discover_models(dir; chunk = 16))
        @test isnothing(e.error)
        @test e.trained == 8192
        @test e.override_kv == ["gemma4.context_length" => 8192]
        write_toml(Dict("override_kv" => "gemma4.context_length=integer:8192"))
        @test occursin("unknown type \"integer\"", only(S.discover_models(dir; chunk = 16)).error)
        # An override of another kind than the file's value is the entry's error.
        write_toml(Dict("override_kv" => "gemma4.block_count=float:2"))
        @test occursin("metadata override of gemma4.block_count: the file's value is a UInt32 (int), the override a Float64 (float)", only(S.discover_models(dir; chunk = 16)).error)
    end
end

@testitem "--override-kv: a draft in the model file reads the model's overrides" begin
    using AnviLLMServer, AnviLLM, GGUFForge
    const S = AnviLLMServer

    mktempdir() do dir
        p = GGUFForge.write_gguf(joinpath(dir, "m.gguf"), Pair{String, Any}["general.architecture" => "test", "dflash.block_size" => UInt32(16)], Pair{String, AbstractArray}["a" => Float32[1]])
        other = cp(p, joinpath(dir, "d.gguf"))
        kv = parse_override_kv("general.architecture=str:dflash,dflash.block_size=int:8")
        @test S.same_file_overrides(p, p, kv) == kv
        @test S.same_file_overrides(other, p, kv) == ()
        @test S.same_file_overrides(nothing, p, kv) == ()
        @test S.draft_kind(p) === :mtp
        @test S.draft_kind(p; override_kv = kv) === :dflash
        @test S.clamp_draft_max(p, 12) == 12
        @test (@test_logs (:warn, r"does not fit the DFlash drafter's block of 8; using 7") S.clamp_draft_max(p, 12; override_kv = kv)) == 7
        @test_throws "--spec-type draft-mtp needs an MTP head" S.spec_lookup("draft-mtp", p, (;); override_kv = kv)
        @test isnothing(S.spec_lookup("draft-mtp", p, (;)))
    end
end
