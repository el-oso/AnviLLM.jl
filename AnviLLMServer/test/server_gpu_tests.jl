@testitem "server on a real model: chat, streaming, tool calls, Anthropic" begin
    using AnviLLMServer, HTTP, JSON, AMDGPU, Sockets

    path = "/home/el_oso/Documents/claude/ornith15/models/Qwen3.8-27B-pi-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the server test: $path not found"
    else
        port = let l = Sockets.listen(IPv4("127.0.0.1"), 0)
            p = Int(getsockname(l)[2])
            close(l)
            p
        end
        url = "http://127.0.0.1:$port"
        vram_file = "/sys/class/drm/card1/device/mem_info_vram_used"
        vram_used() = isfile(vram_file) ? parse(Int, strip(read(vram_file, String))) : 0
        vram_before = vram_used()
        # The server and the model live only inside this call, so that they can be collected after it.
        function with_server(f)
            server = AnviLLMServer.serve(path; port, ctx = 4096, alias = "test-model", api_key = "secret")
            try
                f()
            finally
                close(server)
            end
        end
        with_server() do
            auth = ["Authorization" => "Bearer secret", "Content-Type" => "application/json"]
            post(endpoint, body; headers = auth) = (r = HTTP.post(url * endpoint, headers, body; status_exception = false); (r.status, JSON.parse(String(r.body))))
            # Server-sent events: the JSON of every `data:` line, and the lines' `event:` names.
            function events(body)
                text = String(body)
                data = [m[1] for m in eachmatch(r"data: (.*)\n\n", text)]
                return data, [m[1] for m in eachmatch(r"event: (\w+)\n", text)]
            end
            stream_post(endpoint, body; headers = auth) = events(HTTP.post(url * endpoint, headers, body).body)

            # Authorization and the plain endpoints.
            @test HTTP.get(url * "/health"; status_exception = false).status == 200
            r = HTTP.get(url * "/v1/models"; status_exception = false)
            @test r.status == 401
            @test JSON.parse(String(r.body))["error"]["type"] == "authentication_error"
            r = HTTP.get(url * "/v1/models", ["x-api-key" => "secret"])
            @test JSON.parse(String(r.body))["data"][1]["id"] == "test-model"
            @test post("/nowhere", "{}")[1] == 404

            # Non-streaming chat; greedy decoding repeats.
            chat = """{"messages":[{"role":"user","content":"Say hello in one short sentence."}],"max_tokens":300,"temperature":0}"""
            status, j = post("/v1/chat/completions", chat)
            @test status == 200 && j["object"] == "chat.completion" && j["model"] == "test-model"
            message = j["choices"][1]["message"]
            @test j["choices"][1]["finish_reason"] == "stop" && message["role"] == "assistant"
            @test !isempty(message["content"]) && !occursin("</think>", message["content"])
            @test !isempty(message["reasoning_content"])
            @test j["usage"]["prompt_tokens"] > 0 && j["usage"]["total_tokens"] == j["usage"]["prompt_tokens"] + j["usage"]["completion_tokens"]
            @test post("/v1/chat/completions", chat)[2]["choices"][1]["message"] == message

            # The stream carries the same message in deltas, then the finish reason and usage.
            streamed = replace(chat, "\"temperature\":0" => "\"temperature\":0,\"stream\":true,\"stream_options\":{\"include_usage\":true}")
            data, _ = stream_post("/v1/chat/completions", streamed)
            @test data[end] == "[DONE]"
            chunks = JSON.parse.(data[1:(end - 1)])
            @test chunks[1]["choices"][1]["delta"]["role"] == "assistant"
            deltas = [c["choices"][1]["delta"] for c in chunks if !isempty(c["choices"])]
            @test join(something(get(d, "content", nothing), "") for d in deltas) == message["content"]
            @test join(get(d, "reasoning_content", "") for d in deltas) == message["reasoning_content"]
            @test chunks[end - 1]["choices"][1]["finish_reason"] == "stop"
            @test chunks[end]["usage"]["completion_tokens"] == j["usage"]["completion_tokens"] && isempty(chunks[end]["choices"])

            # Limits and stop strings.
            status, j = post("/v1/chat/completions", """{"messages":[{"role":"user","content":"Count to 50."}],"max_tokens":4,"temperature":0}""")
            @test j["choices"][1]["finish_reason"] == "length" && j["usage"]["completion_tokens"] == 4
            status, j = post(
                "/v1/chat/completions",
                """{"messages":[{"role":"user","content":"Reply with exactly: alpha beta gamma"}],"max_tokens":300,"temperature":0,
                "chat_template_kwargs":{"enable_thinking":false},"stop":["beta"]}"""
            )
            @test j["choices"][1]["finish_reason"] == "stop" && !occursin("beta", j["choices"][1]["message"]["content"])
            @test !haskey(j["choices"][1]["message"], "reasoning_content")

            # A tool call, whole and streamed.
            tools = """[{"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"""
            ask = """{"messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],"tools":$tools,"max_tokens":500,"temperature":0"""
            status, j = post("/v1/chat/completions", ask * "}")
            @test status == 200 && j["choices"][1]["finish_reason"] == "tool_calls"
            call = j["choices"][1]["message"]["tool_calls"][1]
            @test call["type"] == "function" && call["function"]["name"] == "get_weather" && !isempty(call["id"])
            @test occursin("Paris", JSON.parse(call["function"]["arguments"])["city"])

            data, _ = stream_post("/v1/chat/completions", ask * ",\"stream\":true}")
            calls = [t for c in JSON.parse.(data[1:(end - 1)]) for t in get(c["choices"][1]["delta"], "tool_calls", [])]
            @test calls[1]["function"]["name"] == "get_weather" && calls[1]["type"] == "function"
            @test JSON.parse(join(t["function"]["arguments"] for t in calls))["city"] == JSON.parse(call["function"]["arguments"])["city"]
            @test JSON.parse(data[end - 1])["choices"][1]["finish_reason"] == "tool_calls"

            # The tool's result goes back through the template.
            followup = """{"messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."},
            {"role":"assistant","content":"","tool_calls":[$(JSON.json(call))]},
            {"role":"tool","tool_call_id":"$(call["id"])","content":"Sunny, 21 C"}],"tools":$tools,"max_tokens":500,"temperature":0}"""
            status, j = post("/v1/chat/completions", followup)
            @test status == 200 && j["choices"][1]["finish_reason"] == "stop" && occursin("21", j["choices"][1]["message"]["content"])

            # Anthropic Messages.
            anth = """{"model":"x","max_tokens":300,"temperature":0,"messages":[{"role":"user","content":"Say hello in one short sentence."}]"""
            status, j = post("/v1/messages", anth * "}")
            @test status == 200 && j["type"] == "message" && j["stop_reason"] == "end_turn"
            @test [b["type"] for b in j["content"]] == ["thinking", "text"] && !isempty(j["content"][2]["text"])
            @test j["usage"]["input_tokens"] > 0 && j["usage"]["output_tokens"] > 0
            data, names = stream_post("/v1/messages", anth * ",\"stream\":true}")
            @test names[1] == "message_start" && names[end] == "message_stop" && names[end - 1] == "message_delta"
            text = join(JSON.parse(d)["delta"]["text"] for d in data if occursin("text_delta", d))
            @test text == j["content"][2]["text"]
            status, j = post("/v1/messages", "{")
            @test status == 400 && j["type"] == "error" && j["error"]["type"] == "invalid_request_error"
            atool = """{"model":"x","max_tokens":500,"temperature":0,"messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],
            "tools":[{"name":"get_weather","description":"Get weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]}"""
            status, j = post("/v1/messages", atool)
            @test j["stop_reason"] == "tool_use" && j["content"][end]["type"] == "tool_use" && occursin("Paris", j["content"][end]["input"]["city"])

            # Errors are reported, not thrown through the server.
            @test post("/v1/chat/completions", "{")[1] == 400
            @test post("/v1/chat/completions", """{"messages":[{"role":"user"}]}""")[1] == 400
            status, j = post("/v1/chat/completions", """{"messages":[{"role":"user","content":"$("word "^6000)"}]}""")
            @test status == 400 && occursin("context", j["error"]["message"])
            @test post("/v1/chat/completions", chat)[1] == 200 # still serving
        end
        # The weights go back to the GPU once nothing refers to the engine.
        for _ in 1:20
            GC.gc(true)
            vram_used() < vram_before + 2^30 && break
            sleep(0.5)
        end
        @test vram_used() < vram_before + 2^30
    end
end

@testitem "a request that extends an earlier one skips the tokens already in the state (real GGUF)" begin
    using AnviLLMServer, JSON, AMDGPU

    path = "/home/el_oso/Documents/claude/ornith15/models/Qwen3.8-27B-pi-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the prefix reuse test: $path not found"
    else
        const S = AnviLLMServer
        engine = Engine(path; ctx = 4096, chunk = 512, alias = "test-model")
        try
            system = join(("Rule $i: answer in plain words and keep every reply under twenty words." for i in 1:60), " ")
            function body(messages)
                return JSON.parse(JSON.json(Dict("messages" => messages, "temperature" => 0, "max_tokens" => 24, "chat_template_kwargs" => Dict("enable_thinking" => false))))
            end
            ask(b) = complete(engine, b, S.gen_spec(b))
            same(a, b) = a.reply.reasoning == b.reply.reasoning && a.reply.content == b.reply.content && length(a.reply.calls) == length(b.reply.calls)
            # A request from scratch; the same one again re-runs only the last token.
            first_turn = [Dict("role" => "system", "content" => system), Dict("role" => "user", "content" => "Name a colour.")]
            c1 = ask(body(first_turn))
            @test c1.prefilled_tokens == c1.prompt_tokens > 500
            c1b = ask(body(first_turn))
            @test c1b.prefilled_tokens == 1 && same(c1b, c1)
            # Follow-ups that continue the conversation. `fresh` answers a request from an
            # empty state, as a new engine would.
            function fresh(b)
                lock(engine.lock) do
                    S.invalidate!(engine)
                end
                return ask(b)
            end
            answer = c1.reply.content
            followups = [
                vcat(first_turn, [Dict("role" => "assistant", "content" => answer), Dict("role" => "user", "content" => "And another one?")]),
                # The client's assistant message differs from what was generated: the state must go back.
                vcat(first_turn, [Dict("role" => "assistant", "content" => "Blue."), Dict("role" => "user", "content" => "And another one?")]),
            ]
            for messages in followups
                ask(body(first_turn))
                b = body(messages)
                reused = ask(b)
                @test reused.prefilled_tokens < reused.prompt_tokens - c1.prompt_tokens + 3
                baseline = fresh(b)
                @test baseline.prefilled_tokens == baseline.prompt_tokens
                @test same(reused, baseline)
            end
            # The number of snapshots is bounded.
            @test length(engine.saved) + length(engine.spare) <= engine.max_snapshots
        finally
            close(engine)
        end
        GC.gc(true)
    end
end
