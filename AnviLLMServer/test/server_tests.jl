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
    @test r.reasoning == "I should greet.\n" # reasoning keeps its trailing newline
    @test r.content == "Hello!" # whitespace after </think> is dropped
    @test isempty(r.calls)

    # Thinking off: the template wrote an empty closed block.
    off = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    r = S.parse_reply(S.QwenReply(), off, "Hello!", none, false)
    @test (r.reasoning, r.content) == ("", "Hello!")

    # A model that opens <think> itself, and one that never closes it.
    r = S.parse_reply(S.QwenReply(), "<|im_start|>assistant\n", "<think>\n  hmm\n</think>answer", none, false)
    @test (r.reasoning, r.content) == ("hmm\n", "answer")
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
    @test (last_reply.reasoning, last_reply.content) == ("plan it\n", "The result is ready.")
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
    @test r.reasoning == "Need both.\n"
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
    @test_throws "each tool needs a function with a name" S.gen_spec(JSON.parse("""{"tools":[{}]}"""))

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
    using AnviLLMServer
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
    @test_throws "--draft-max needs a positive integer" S.parse_serve_args(["m.gguf", "--draft-max", "0"])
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
        end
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
    S.model_info(::FakeEngine) = (; alias = "m", path = "/models/m.gguf", nctx = 4096, template = "{{ messages }}", bos = "<s>", eos = "</s>", speculative = true)

    p = JSON.parse(JSON.json(S.props_json(S.model_info(FakeEngine()), true)))
    @test p["role"] == "model" && p["model_alias"] == "m" && p["model_path"] == "/models/m.gguf"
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
        server = HTTP.serve!(h -> S.handle(FakeEngine(), "secret", root, h), "127.0.0.1", port; stream = true, verbose = -1)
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
        end
    end
end
