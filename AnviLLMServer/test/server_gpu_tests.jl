@testitem "server on a real model: chat, streaming, tool calls, Anthropic" tags = [:real_model] begin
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
            @test HTTP.get(url * "/v1/models", ["Authorization" => "secret"]).status == 200
            @test HTTP.get(url * "/v1/models", ["Authorization" => "Bearer wrong"]; status_exception = false).status == 401
            props = JSON.parse(String(HTTP.get(url * "/props?autoload=false", ["Authorization" => "secret"]).body))
            @test props["role"] == "model" && props["model_alias"] == "test-model" && props["model_path"] == path
            @test props["default_generation_settings"]["n_ctx"] == 4096 && props["default_generation_settings"]["speculative"] === false
            @test !isempty(props["chat_template"]) && props["ui"] === false
            @test HTTP.get(url * "/props"; status_exception = false).status == 401
            @test HTTP.get(url * "/tools", ["Authorization" => "secret"]; status_exception = false).status == 403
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

@testitem "a request that extends an earlier one skips the tokens already in the state (real GGUF)" tags = [:real_model] begin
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

@testmodule DraftServer begin
    export MODEL, DRAFT, available, body, key, with_draft, draft_probe
    using AnviLLMServer, JSON, AMDGPU
    const S = AnviLLMServer

    const MODEL = "/home/el_oso/Documents/claude/ornith15/models/Qwen3.8-27B-pi-Q4_K_M.gguf"
    const DRAFT = "/home/el_oso/Documents/claude/ornith15/models/mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf"
    available() = isfile(MODEL) && isfile(DRAFT)

    # A greedy request body; thinking is off unless `think`.
    function body(messages; max_tokens = 100, think = false, extra...)
        d = Dict{String, Any}(
            "messages" => messages, "temperature" => 0, "max_tokens" => max_tokens,
            "chat_template_kwargs" => Dict("enable_thinking" => think),
        )
        for (k, v) in extra
            d[String(k)] = v
        end
        return JSON.parse(JSON.json(d))
    end

    key(c) = (c.reply.content, c.reply.reasoning, length(c.reply.calls), c.finish, c.stop_string, c.completion_tokens)

    # The draft head's logits for one more token after the tokens the engine holds: they depend on
    # its whole cache and on the output pending before that token.
    function draft_probe(engine)
        sp = engine.draft.speculator
        S.AnviLLM.draft_rows!(engine.draft.state, sp.head, Int32[1000], sp.pending, length(engine.held))
        return Array(engine.draft.state.st.logits)
    end

    # Runs `f` with the engine using its draft head (`on`) or not, from an empty state. The state
    # of a run without the head is dropped afterwards and the head is back on.
    function with_draft(f, engine, drafting, on)
        lock(engine.lock) do
            engine.draft = on ? drafting : nothing
            S.invalidate!(engine)
        end
        try
            return f()
        finally
            on || lock(engine.lock) do
                engine.draft = drafting
                S.invalidate!(engine)
            end
        end
    end
end

@testitem "draft head: greedy replies, limits and stop strings equal decoding without it (real GGUF)" tags = [:real_model] setup = [DraftServer] begin
    using AnviLLMServer, AnviLLM, AMDGPU, JSON
    const S = AnviLLMServer

    if !DraftServer.available()
        @info "skipping the draft head server test: model files not found"
    else
        engine = Engine(DraftServer.MODEL; ctx = 4096, chunk = 512, alias = "test-model", draft = DraftServer.DRAFT, draft_max = 2)
        try
            drafting = engine.draft
            sp = drafting.speculator
            user(text) = [Dict("role" => "user", "content" => text)]
            fib = user("Write a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.")
            # The reply and the tokens the state holds afterwards, with and without the draft head.
            function both(b)
                outs = map((false, true)) do on
                    with_draft(engine, drafting, on) do
                        c = complete(engine, b, S.gen_spec(b))
                        held = copy(engine.held)
                        # The state itself, seen through the logits of one more token after it.
                        S.AnviLLM.prefill!(engine.state, engine.model, Int32[1000], length(held))
                        (c, held, Array(engine.state.logits))
                    end
                end
                return outs[1][1:2], outs[2][1:2], maximum(abs, outs[1][3] .- outs[2][3]) / maximum(abs, outs[1][3])
            end
            function agree(b)
                (ref, held_ref), (got, held_got), logit_gap = both(b)
                @test key(got) == key(ref)
                @test held_got == held_ref
                @test logit_gap < 2.0e-2
                @test got.prefilled_tokens == ref.prefilled_tokens
                return ref, got
            end

            # Whole replies: plain text, with thinking, and a tool call.
            plain, _ = agree(body(fib; max_tokens = 160))
            @test plain.completion_tokens == 160 && plain.finish == :length
            @test sp.cycles > 0 && sp.accepted > 0.7 * sp.drafted
            agree(body(user("List the planets of the solar system in order from the sun."); max_tokens = 200, think = true))
            tools = [Dict("type" => "function", "function" => Dict("name" => "get_weather", "description" => "Get the current weather for a city.", "parameters" => Dict("type" => "object", "properties" => Dict("city" => Dict("type" => "string")), "required" => ["city"])))]
            # Under a constraint the head proposes freely and the target takes the tokens the constraint allows, so the
            # reply and the state afterwards are those of decoding without the head: a lazy tool grammar whose tool is
            # not called, one that is, `required`, a named function (read as `auto`) and a JSON schema.
            no_call, _ = agree(body(user("Say hello in one short sentence."); max_tokens = 300, tools))
            @test isempty(no_call.reply.calls) && no_call.finish == :stop
            weather = user("What is the weather in Paris? Use the tool.")
            tool_plain, _ = agree(body(weather; max_tokens = 400, tools))
            @test length(tool_plain.reply.calls) == 1
            required, _ = agree(body(weather; max_tokens = 400, tools, tool_choice = "required"))
            @test length(required.reply.calls) >= 1
            named = Dict("type" => "function", "function" => Dict("name" => "get_weather"))
            agree(body(weather; max_tokens = 400, tools, tool_choice = named))
            schema = Dict("type" => "object", "properties" => Dict("city" => Dict("type" => "string"), "days" => Dict("type" => "integer", "minimum" => 1, "maximum" => 5)), "required" => ["city", "days"])
            json_reply, _ = agree(body(user("Invent a trip to a city."); max_tokens = 200, json_schema = schema))
            @test haskey(JSON.parse(json_reply.reply.content), "days")
            short, _ = agree(body(user("Say hello in one short sentence."); max_tokens = 300))
            @test short.finish == :stop

            # max_tokens at every offset inside a cycle.
            for max_tokens in 1:9
                agree(body(fib; max_tokens))
            end

            # Stop strings that fall at many offsets: nothing past one is emitted or kept.
            text = length(plain.reply.content) > length(plain.reply.reasoning) ? plain.reply.content : plain.reply.reasoning
            @test ncodeunits(text) > 150
            for at in (3, 11, 24, 38, 57, 80, 111, 140)
                i = nextind(text, 0, at)
                stop = text[i:nextind(text, i, 2)]
                seen = []
                b = body(fib; max_tokens = 160, stop = [stop])
                _, s = agree(b)
                @test s.stop_string == stop && !occursin(stop, s.reply.content) && !occursin(stop, s.reply.reasoning)
                # Streamed text never contains the stop string either.
                with_draft(engine, drafting, true) do
                    complete(engine, b, S.gen_spec(b); on_reply = r -> push!(seen, r))
                end
                @test !any(occursin(stop, t.content) || occursin(stop, t.reasoning) for t in seen)
            end

            # Sampling: reproducible from the seed, ends at limits and stop strings.
            sampled = body(fib; max_tokens = 60, temperature = 0.8, top_p = 0.95, seed = 7)
            a = with_draft(() -> complete(engine, sampled, S.gen_spec(sampled)), engine, drafting, true)
            b = with_draft(() -> complete(engine, sampled, S.gen_spec(sampled)), engine, drafting, true)
            @test key(a) == key(b) && a.completion_tokens == 60
            sampled_stop = body(fib; max_tokens = 200, temperature = 0.8, seed = 7, stop = ["."])
            c = with_draft(() -> complete(engine, sampled_stop, S.gen_spec(sampled_stop)), engine, drafting, true)
            @test c.stop_string == "." && !occursin(".", c.reply.content)
        finally
            close(engine)
        end
        GC.gc(true)
    end
end

@testitem "draft head: a request that extends an earlier one continues from the saved state (real GGUF)" tags = [:real_model] setup = [DraftServer] begin
    using AnviLLMServer, AnviLLM, AMDGPU
    const S = AnviLLMServer

    if !DraftServer.available()
        @info "skipping the draft head prefix reuse test: model files not found"
    else
        engine = Engine(DraftServer.MODEL; ctx = 4096, chunk = 512, alias = "test-model", draft = DraftServer.DRAFT, draft_max = 2)
        try
            drafting = engine.draft
            system = join(("Rule $i: answer in plain words and keep every reply under forty words." for i in 1:40), " ")
            ask(b) = complete(engine, b, S.gen_spec(b))
            # A fresh server answers from an empty state, with the draft head or without it.
            fresh(b, on) = with_draft(() -> ask(b), engine, drafting, on)
            first_turn = [Dict("role" => "system", "content" => system), Dict("role" => "user", "content" => "Name three colours and say something about each.")]
            for (label, stops) in (("to the end", String[]), ("at a stop string", [" and"]))
                b1 = body(first_turn; max_tokens = 70, stop = stops)
                c1 = fresh(b1, true)
                @test c1.prefilled_tokens == c1.prompt_tokens > 400
                @test key(c1) == key(fresh(b1, false))
                answer = c1.reply.content
                followups = [
                    # What the client sends back is what was generated.
                    vcat(first_turn, [Dict("role" => "assistant", "content" => answer), Dict("role" => "user", "content" => "And another one?")]),
                    # The client's assistant message differs: the state goes back to the shared prefix.
                    vcat(first_turn, [Dict("role" => "assistant", "content" => "Red, green and blue."), Dict("role" => "user", "content" => "And another one?")]),
                ]
                for (i, messages) in enumerate(followups)
                    b2 = body(messages; max_tokens = 60)
                    ask(b1)
                    reused = ask(b2)
                    probe_reused = draft_probe(engine)
                    @test reused.prefilled_tokens < reused.prompt_tokens - c1.prompt_tokens + 5
                    baseline = fresh(b2, true)
                    probe_fresh = draft_probe(engine)
                    # After the answer's own tokens the head's cache holds rows computed beside the
                    # verification chunks, which round differently from a prompt's; after the shared
                    # prefix it is the same computation as a fresh run's.
                    gap = maximum(abs, probe_reused .- probe_fresh) / maximum(abs, probe_fresh)
                    @test gap < (i == 1 ? 2.0e-2 : 1.0e-6)
                    @test baseline.prefilled_tokens == baseline.prompt_tokens
                    @test key(reused) == key(baseline)
                    @test key(reused) == key(fresh(b2, false))
                    # A third turn on top of the reused one.
                    b3 = body(vcat(messages, [Dict("role" => "assistant", "content" => reused.reply.content), Dict("role" => "user", "content" => "Thanks. One more.")]); max_tokens = 40)
                    ask(b2)
                    @test key(ask(b3)) == key(fresh(b3, true))
                end
            end
            @test length(engine.saved) + length(engine.spare) <= engine.max_snapshots
        finally
            close(engine)
        end
        GC.gc(true)
    end
end

@testitem "draft head: a cancelled request leaves the state at its latest snapshot (real GGUF)" tags = [:real_model] setup = [DraftServer] begin
    using AnviLLMServer, AnviLLM, AMDGPU
    const S = AnviLLMServer
    # What `progress!` needs of a worker.
    mutable struct Running
        @atomic stamp::UInt64
    end

    if !DraftServer.available()
        @info "skipping the cancelled request test: model files not found"
    else
        engine = Engine(DraftServer.MODEL; ctx = 4096, chunk = 512, alias = "test-model", draft = DraftServer.DRAFT, draft_max = 2)
        try
            drafting = engine.draft
            system = join(("Rule $i: answer in plain words and keep every reply under forty words." for i in 1:40), " ")
            ask(b; kw...) = complete(engine, b, S.gen_spec(b); kw...)
            fresh(b) = with_draft(() -> ask(b), engine, drafting, true)
            # A job that is cancelled before it runs.
            job = S.Job(identity, "cancelled")
            S.cancel!(job)
            in_cancelled_job(f) = Base.ScopedValues.with(f, S.RUNNING => (Running(0), job))
            first_turn = [Dict("role" => "system", "content" => system), Dict("role" => "user", "content" => "Name three colours.")]
            b1 = body(first_turn; max_tokens = 30)
            c1 = fresh(b1)
            followup(text) = body(vcat(first_turn, [Dict("role" => "assistant", "content" => c1.reply.content), Dict("role" => "user", "content" => text)]); max_tokens = 40)
            # Cancelled while it replies, and while its prompt runs (a prompt longer than a chunk).
            long_question = join(("Point $i: say which colour you like best and why." for i in 1:80), " ")
            @testset "cancelled $label" for (label, b2, cancelled) in (
                    ("during the reply", followup("And another one?"), b -> ask(b; on_reply = _ -> throw(S.Cancelled()))),
                    ("during the prompt", followup(long_question), b -> in_cancelled_job(() -> ask(b))),
                )
                ask(b1)
                @test_throws S.Cancelled cancelled(b2)
                @test !isempty(engine.saved)
                reused = ask(b2)
                @test reused.prefilled_tokens < reused.prompt_tokens - c1.prompt_tokens + 5
                @test key(reused) == key(fresh(b2))
            end
            @test length(engine.saved) + length(engine.spare) <= engine.max_snapshots
        finally
            close(engine)
        end
        GC.gc(true)
    end
end

@testitem "router: contexts computed for the service models stay within the measured peaks (model files)" tags = [:real_model] begin
    using AnviLLMServer
    const S = AnviLLMServer

    M = "/home/el_oso/Documents/claude/ornith15/models"
    GiB = 2^30
    # Measured on the R9700 (31.86 GiB, 31.51 free before loading, needle requests of 32K and
    # 105K–189K tokens, bench/remeasure/fit_probe.jl): the free device memory once the weights
    # and the draft head were loaded, the context the states were measured at, the most device
    # memory the process took beyond its weights there, and the context fit_context chooses.
    cases = [
        ("$M/davidau/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf", "self", 3, 14.18, 131072, 11.81, 131072),
        ("$M/Qwen3.8-27B-pi-Q4_K_M.gguf", "$M/mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf", 3, 13.05, 131072, 11.38, 114688),
        ("$M/Ornith-1.5-35B-Q4_K_M.gguf", "self", 1, 10.72, 262144, 7.19, 262144),
        ("$M/muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf", nothing, 0, 15.61, 131072, 2.93, 131072),
    ]
    if !all(c -> isfile(c[1]), cases)
        @info "skipping: the service models are not on this machine"
    else
        for (path, draft, nd, free, measured, used, fit) in cases
            f = S.read_gguf(path)
            l = S.memory_layout(f; draft = draft in (nothing, "self") ? nothing : S.read_gguf(draft), draft_max = nd)
            trained = Int(S.arch_key(f.metadata, "context_length"))
            # Beyond its states the process took at most STATE_SLACK.
            @test used * GiB - S.state_bytes(l, measured) <= S.STATE_SLACK
            ctx = S.fit_context(round(Int, free * GiB), l; margin = S.MARGIN, trained, loaded = true)
            @test ctx == fit
            # At the chosen context, DEVICE_RESERVE stays unused even at the measured slack.
            @test round(Int, free * GiB) - S.state_bytes(l, ctx) - (used * GiB - S.state_bytes(l, measured)) >= S.DEVICE_RESERVE
        end
    end
end

@testitem "router: switching between two real models through the API (real GGUF)" tags = [:real_model] begin
    using AnviLLMServer, HTTP, JSON, AMDGPU, Sockets, TOML
    const S = AnviLLMServer

    M = "/home/el_oso/Documents/claude/ornith15/models"
    A = "$M/hf/Qwen3.5-4B/gguf/Qwen3.5-4B-Q4_K_M.gguf"
    B = "$M/Ornith-1.5-9B-Q4_K_M.gguf"
    if !(isfile(A) && isfile(B))
        @info "skipping the router test: $A or $B not found"
    else
        mktempdir() do dir
            symlink(A, joinpath(dir, basename(A)))
            symlink(B, joinpath(dir, "Ornith-9B.gguf"))
            # A short context for both, so that the test does not tune attention for new sizes.
            open(io -> TOML.print(io, Dict("ctx" => 8192, "alias" => "small")), joinpath(dir, "Qwen3.5-4B-Q4_K_M.anvillm.toml"), "w")
            open(io -> TOML.print(io, Dict("ctx" => 8192)), joinpath(dir, "Ornith-9B.anvillm.toml"), "w")
            port = let l = Sockets.listen(IPv4("127.0.0.1"), 0)
                p = Int(getsockname(l)[2])
                close(l)
                p
            end
            url = "http://127.0.0.1:$port"
            auth = ["Authorization" => "Bearer secret"]
            body(model) = JSON.json(Dict("model" => model, "messages" => [Dict("role" => "user", "content" => "Name three colors.")], "max_tokens" => 40, "temperature" => 0, "chat_template_kwargs" => Dict("enable_thinking" => false)))
            chat(model) = JSON.parse(String(HTTP.post(url * "/v1/chat/completions", auth, body(model); retry = false).body))
            status(id) = only(m for m in JSON.parse(String(HTTP.get(url * "/models", auth).body))["data"] if m["id"] == id)["status"]["value"]

            free0 = S.device_free()
            server = S.serve_models(dir; port, api_key = "secret")
            replies = Dict{String, Any}()
            frees = Int[]
            try
                @test sort([m["id"] for m in JSON.parse(String(HTTP.get(url * "/v1/models", auth).body))["data"]]) == ["Ornith-9B", "small"]
                r1 = chat("small")
                @test r1["model"] == "small" && !isempty(r1["choices"][1]["message"]["content"])
                @test status("small") == "loaded" && status("Ornith-9B") == "unloaded"
                r2 = chat("Ornith-9B")
                @test r2["model"] == "Ornith-9B" && status("small") == "unloaded"
                # Back to the first model by its file name: the same reply.
                r3 = chat("Qwen3.5-4B-Q4_K_M")
                @test r3["choices"][1]["message"]["content"] == r1["choices"][1]["message"]["content"]
                replies["small"], replies["Ornith-9B"] = r1, r2
                # Unload, load again, unload: device memory returns to the same level each time.
                for _ in 1:2
                    @test HTTP.post(url * "/models/unload", auth, JSON.json(Dict("model" => "small")); retry = false).status == 200
                    for _ in 1:400
                        status("small") == "unloaded" && break
                        sleep(0.05)
                    end
                    @test status("small") == "unloaded"
                    push!(frees, S.device_free())
                    chat("small")
                end
            finally
                close(server)
            end
            free_end = S.device_free()
            @info "router test: free device memory" before = free0 after_unloads = frees at_end = free_end
            # The first load keeps some memory for the process (compiled kernels); later ones do not.
            @test abs(frees[2] - frees[1]) <= 64 * 2^20
            @test abs(free_end - frees[1]) <= 64 * 2^20
            @test free0 - frees[1] <= 2^30

            # The replies are those of single-model mode.
            for (id, path) in (("small", A), ("Ornith-9B", B))
                e = S.Engine(path; ctx = 8192, alias = id)
                try
                    c = S.complete(e, JSON.parse(body(id)), S.gen_spec(JSON.parse(body(id))))
                    @test c.reply.content == replies[id]["choices"][1]["message"]["content"]
                finally
                    close(e)
                end
            end
        end
    end
end

@testitem "token counts equal the prompt tokens the generation routes prefill (real GGUF)" tags = [:real_model] begin
    using AnviLLMServer, HTTP, JSON, AMDGPU, Sockets

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the token count test: $path not found"
    else
        port = let l = Sockets.listen(IPv4("127.0.0.1"), 0)
            p = Int(getsockname(l)[2])
            close(l)
            p
        end
        server = AnviLLMServer.serve(path; port, ctx = 4096, alias = "test-model")
        try
            headers = ["Content-Type" => "application/json"]
            post(endpoint, body) = (r = HTTP.post("http://127.0.0.1:$port$endpoint", headers, JSON.json(body); status_exception = false); (r.status, JSON.parse(String(r.body))))
            weather = Dict("name" => "get_weather", "description" => "Current weather", "input_schema" => Dict("type" => "object", "properties" => Dict("city" => Dict("type" => "string"))))
            messages = [
                Dict("role" => "user", "content" => "Weather in Paris? 😀"),
                Dict("role" => "assistant", "content" => [Dict("type" => "text", "text" => "Checking."), Dict("type" => "tool_use", "id" => "t1", "name" => "get_weather", "input" => Dict("city" => "Paris"))]),
                Dict("role" => "user", "content" => [Dict("type" => "tool_result", "tool_use_id" => "t1", "content" => "Sunny")]),
            ]
            system = "x-anthropic-billing-header: cc_version=1; cch=a5145;Be brief."
            anthropic = Dict("model" => "test-model", "max_tokens" => 1, "system" => system, "tools" => [weather], "messages" => messages)
            s, counted = post("/v1/messages/count_tokens", Dict(k => v for (k, v) in anthropic if k != "max_tokens"))
            @test s == 200 && keys(counted) == Set(["input_tokens"])
            s, reply = post("/v1/messages", anthropic)
            @test s == 200 && counted["input_tokens"] == reply["usage"]["input_tokens"] > 20

            chat = Dict("model" => "test-model", "max_tokens" => 1, "messages" => [Dict("role" => "system", "content" => "Be brief."), Dict("role" => "user", "content" => "Hello")])
            s, counted = post("/v1/chat/completions/input_tokens", chat)
            @test s == 200 && counted["object"] == "response.input_tokens"
            s, reply = post("/v1/chat/completions", chat)
            @test counted["input_tokens"] == reply["usage"]["prompt_tokens"]
            s, viaresponses = post("/v1/responses/input_tokens", Dict("model" => "test-model", "instructions" => "Be brief.", "input" => "Hello"))
            @test s == 200 && viaresponses["input_tokens"] == counted["input_tokens"]
        finally
            close(server)
        end
    end
end

@testitem "router: a model with offloaded experts loads, unloads and loads again, after a failed load and between models (real GGUF)" tags = [:real_model] setup = [FakeRouter] skip = Threads.nthreads() < 2 begin
    using AnviLLMServer, AnviLLM, GGUFForge, AMDGPU
    const S = AnviLLMServer
    using .FakeRouter: entry

    # What a router that offloads experts would hold: the model, which `close` releases.
    struct OffloadEngine
        model::Any
        nctx::Int
    end
    # A cache format with no methods: the load fails once the weights are on the device.
    struct NoCacheFormat <: AnviLLM.AbstractQuantFormat end
    Base.close(e::OffloadEngine) = release!(e.model)
    S.model_info(e::OffloadEngine) = (; nctx = e.nctx)

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the offload router test: $path not found"
    else
        mktempdir() do dir
            # The same file under two names.
            link = joinpath(dir, "again.gguf")
            symlink(path, link)
            # One mapping per file, kept for the whole test: a second mapping of a file cannot be registered while
            # the first exists, and a released model's mapping is not unmapped until a collection outside the
            # router's lock.
            files = Dict{String, Any}()
            fail_next = Ref(false)
            loads = String[]
            function load(e)
                push!(loads, e.id)
                f = get!(() -> read_gguf(e.path), files, realpath(e.path))
                cache_k = fail_next[] ? NoCacheFormat() : AnviLLM.F16Format()
                fail_next[] = false
                return OffloadEngine(load_model(f, S.DEVICE[]; nctx = 256, cache_k, expert_cache_mib = 6000), 256)
            end
            es = [entry("a"), entry("b")]
            es = [S.ModelEntry(e.id, e.aliases, e.id == "a" ? path : link, e.arch, e.draft, e.draft_max, e.ctx, e.trained, e.layout, e.sampling, e.error, e.cache_k, e.cache_v, e.draft_vocab, e.context_shift, e.keep, e.expert_cache_mib, e.rope, e.spec_type, e.lookup_options, e.ctx_checkpoints, e.checkpoint_min_step, e.cache_ram_mib, e.expert_static_mib, e.expert_host_mib, e.expert_calibration) for e in es]
            r = S.Router(es, load; free = S.device_free, log = devnull)

            # One decoded token proves the offloaded experts are readable.
            function decode(engine)
                st = ModelState(engine.model, S.DEVICE[]; nctx = 256)
                forward!(st, engine.model, Int32(1), 0)
                greedy!(st)
                ok = all(isfinite, Array(st.logits))
                release!(st)
                return ok
            end
            free0 = S.device_free()
            @test S.with_model(decode, r, "a")
            S.unload!(r)
            @test S.with_model(decode, r, "a")          # unload, then the same model again
            @test S.with_model(decode, r, "b")          # switch to the same file under another name
            @test S.with_model(decode, r, "a")          # and back
            fail_next[] = true
            @test_throws Exception S.with_model(decode, r, "b") # a failed load...
            @test S.with_model(decode, r, "b")          # ...and its retry
            close(r)
            @test isempty(AnviLLM.REGISTERED)
            @test abs(S.device_free() - free0) <= 2^30
            @test loads == ["a", "a", "b", "a", "b", "b"]
        end
    end
end

@testmodule OffloadServing begin
    using AnviLLMServer, JSON, Sockets
    const S = AnviLLMServer

    const M = "/home/el_oso/Documents/claude/ornith15/models"
    const ORNITH = "$M/Ornith-1.5-35B-Q4_K_M.gguf"
    const GEMMA = "$M/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
    const CACHE_MIB = 6000

    free_port() = (l = Sockets.listen(IPv4("127.0.0.1"), 0); p = Int(getsockname(l)[2]); close(l); p)

    body(model) = JSON.json(
        Dict(
            "model" => model, "messages" => [Dict("role" => "user", "content" => "Name three colors.")], "max_tokens" => 24,
            "temperature" => 0, "chat_template_kwargs" => Dict("enable_thinking" => false)
        )
    )

    # The text of the greedy reply with every expert on the device, by file.
    const REFERENCE = Dict{String, String}()
    function reference(path)
        return get!(REFERENCE, path) do
            e = S.Engine(path; ctx = 4096, alias = "ref")
            try
                S.complete(e, JSON.parse(body("ref")), S.gen_spec(JSON.parse(body("ref")))).reply.content
            finally
                close(e)
            end
        end
    end
    # The number of mappings of the file at `path` in this process (lines of /proc/self/maps; a mapping
    # that was unmapped and made again counts once, which an address range would not show).
    function mappings(path)
        file = realpath(path)
        return count(line -> (f = split(line); length(f) >= 6 && f[6] == file), eachline("/proc/self/maps"))
    end

    # The mappings of `path` that remain once the garbage collector has run: the reference run's.
    function baseline(path)
        GC.gc(true)
        return mappings(path)
    end
end

@testitem "server: offloaded experts give the device's reply and are unmapped on close (real GGUF)" tags = [:real_model] setup = [OffloadServing] skip = Threads.nthreads() < 2 begin
    using AnviLLMServer, AnviLLM, HTTP, JSON
    const S = AnviLLMServer
    using .OffloadServing: ORNITH, GEMMA, CACHE_MIB, free_port, body, reference, mappings, baseline

    for path in (ORNITH, GEMMA)
        if !isfile(path)
            @info "skipping the offload server test: $path not found"
            continue
        end
        expected = reference(path)
        @test !isempty(expected)
        before = baseline(path)
        port = free_port()
        server = S.serve(path; port, ctx = 4096, alias = "off", expert_cache_mib = CACHE_MIB)
        engine = server.engine
        during = 0
        try
            during = mappings(path)
            @test !isempty(AnviLLM.REGISTERED) && length(engine.offloaded) == 1
            r = HTTP.post("http://127.0.0.1:$port/v1/chat/completions", ["Content-Type" => "application/json"], body("off"); retry = false)
            @test JSON.parse(String(r.body))["choices"][1]["message"]["content"] == expected
        finally
            close(server)
        end
        # The engine's mapping is gone without a collection, and nothing is registered for device copies.
        after = mappings(path)
        @test during > after
        @test after <= before
        @test isempty(engine.offloaded)
        @test isempty(AnviLLM.REGISTERED)
    end
end

@testitem "router: one offloaded file under two names, A to B to A, a failed load and a reload (real GGUF)" tags = [:real_model] setup = [OffloadServing] skip = Threads.nthreads() < 2 begin
    using AnviLLMServer, AnviLLM, HTTP, JSON, TOML
    const S = AnviLLMServer
    using .OffloadServing: ORNITH, CACHE_MIB, free_port, body, reference, mappings, baseline

    if !isfile(ORNITH)
        @info "skipping the offload router test: $ORNITH not found"
    else
        expected = reference(ORNITH)
        mktempdir() do dir
            # One file under three names; `small` has a cache too small for a prompt chunk, so its load fails.
            for (name, mib) in (("a", CACHE_MIB), ("b", CACHE_MIB), ("small", 1))
                symlink(ORNITH, joinpath(dir, "$name.gguf"))
                open(io -> TOML.print(io, Dict("ctx" => 4096, "draft" => false, "expert_cache_mib" => mib)), joinpath(dir, "$name.anvillm.toml"), "w")
            end
            before = baseline(ORNITH)
            port = free_port()
            url = "http://127.0.0.1:$port"
            server = S.serve_models(dir; port)
            router = server.engine
            # Discovery leaves no mapping behind.
            @test mappings(ORNITH) <= before
            chat(model) = HTTP.post(url * "/v1/chat/completions", ["Content-Type" => "application/json"], body(model); retry = false, status_exception = false)
            reply(model) = (r = chat(model); r.status == 200 ? JSON.parse(String(r.body))["choices"][1]["message"]["content"] : nothing)
            try
                models = JSON.parse(String(HTTP.get(url * "/v1/models").body))["data"]
                @test ["--expert-cache-mib", string(CACHE_MIB)] ⊆ only(m for m in models if m["id"] == "a")["status"]["args"]
                @test reply("a") == expected
                one = mappings(ORNITH)
                @test one > before
                # The same file under another name, and back: each switch unmaps the old engine's file before
                # the new one is mapped and registered, so a mapping is never left over.
                @test reply("b") == expected
                @test mappings(ORNITH) <= one
                @test reply("a") == expected
                @test mappings(ORNITH) <= one
                # A failed load leaves nothing mapped or registered, and the file can be loaded again.
                @test isnothing(reply("small"))
                @test isnothing(router.current) && isempty(AnviLLM.REGISTERED)
                @test mappings(ORNITH) <= before
                @test reply("b") == expected
            finally
                close(server)
            end
            @test isempty(AnviLLM.REGISTERED)
            @test mappings(ORNITH) <= before
        end
    end
end

@testitem "request fields: logit_bias, ignore_eos, max_tokens = 0 and repeat_last_n change the reply (real GGUF)" tags = [:real_model] begin
    using AnviLLMServer, AnviLLM, JSON

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the request field test: $path not found"
    else
        const S = AnviLLMServer
        engine = Engine(path; ctx = 2048, chunk = 512, alias = "test-model")
        try
            tok = engine.tokenizer
            function ask(; prompt = "Say OK and nothing else.", kw...)
                b = JSON.parse(JSON.json(Dict("messages" => [Dict("role" => "user", "content" => prompt)], "temperature" => 0, "chat_template_kwargs" => Dict("enable_thinking" => false), kw...)))
                return complete(engine, b, S.gen_spec(b; tokenizer = tok, suppress = engine.suppress))
            end
            plain = ask(max_tokens = 40)
            @test plain.finish === :stop && 0 < plain.completion_tokens < 40
            first_token = AnviLLM.tokenize(tok, plain.reply.content; parse_special = false, add_special = false)[1]

            # A banned token is not sampled: the reply no longer starts with it.
            banned = ask(max_tokens = 40, logit_bias = [Any[Int(first_token), false]])
            @test AnviLLM.tokenize(tok, banned.reply.content; parse_special = false, add_special = false)[1] != first_token
            # The object form with a string key does the same.
            same = ask(max_tokens = 40, logit_bias = Dict(string(first_token) => false))
            @test same.reply.content == banned.reply.content
            # A bias of zero changes nothing.
            @test ask(max_tokens = 40, logit_bias = Dict(string(first_token) => 0)).reply.content == plain.reply.content

            # Without the end-of-generation tokens the reply runs to the limit.
            ignoring = ask(max_tokens = 40, ignore_eos = true)
            @test ignoring.finish === :length && ignoring.completion_tokens == 40

            # llama-server generates one token for a limit of 0.
            one = ask(max_tokens = 0)
            @test one.completion_tokens == 1 && one.finish === :length
            @test ask(prompt = "Count from one to ten in words.", n_predict = 3, max_tokens = 40).completion_tokens == 3

            # Penalties apply to a greedy reply: a harsh repetition penalty over the whole prompt changes it.
            penalized = ask(max_tokens = 40, repeat_penalty = 100, repeat_last_n = 4096)
            @test penalized.reply.content != plain.reply.content
            @test ask(max_tokens = 40, repeat_penalty = 100, repeat_last_n = 0).reply.content == plain.reply.content
        finally
            close(engine)
        end
        GC.gc(true)
    end
end

@testitem "request samplers: DRY, typical-p, top-n-sigma, XTC, dynamic temperature, Mirostat and the sampler order (real GGUF)" tags = [:real_model] begin
    using AnviLLMServer, AnviLLM, JSON

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the request sampler test: $path not found"
    else
        const S = AnviLLMServer
        engine = Engine(path; ctx = 2048, chunk = 512, alias = "test-model")
        try
            function ask(; prompt = "Write two sentences about the sea.", kw...)
                b = JSON.parse(JSON.json(Dict("messages" => [Dict("role" => "user", "content" => prompt)], "max_tokens" => 30, "chat_template_kwargs" => Dict("enable_thinking" => false), kw...)))
                return complete(engine, b, S.gen_spec(b; tokenizer = engine.tokenizer, suppress = engine.suppress, breakers = engine.breakers))
            end
            # Each configuration draws on the host, reproducibly from the seed.
            configs = [
                (typical_p = 0.6,), (top_n_sigma = 1.0,), (xtc_probability = 0.8, xtc_threshold = 0.1), (dynatemp_range = 0.5,),
                (dry_multiplier = 0.8,), (mirostat = 1,), (mirostat = 2,), (samplers = ["top_k", "temperature"],), (top_k = 3000,),
                (min_keep = 2,), (samplers = "tkp",),
            ]
            for c in configs
                a = ask(; seed = 11, temperature = 0.9, c...)
                b = ask(; seed = 11, temperature = 0.9, c...)
                @test a.completion_tokens > 0 && a.reply.content == b.reply.content
            end
            # Another seed draws other text.
            @test ask(; seed = 11, temperature = 0.9, typical_p = 0.6).reply.content != ask(; seed = 12, temperature = 0.9, typical_p = 0.6).reply.content

            # Greedy: the other samplers do not change the largest token, the order and DRY can.
            greedy(; kw...) = ask(; temperature = 0, kw...).reply.content
            plain = greedy()
            @test greedy(top_n_sigma = 1.0) == plain && greedy(samplers = ["temperature"]) == plain && greedy(top_k = 5000) == plain
            repeating = "Repeat the words 'red blue' as many times as you can."
            base = greedy(; prompt = repeating)
            @test greedy(; prompt = repeating, dry_multiplier = 50, dry_allowed_length = 1, dry_penalty_last_n = 512) != base
            # A zero multiplier, a base below one and a zero window leave DRY off.
            @test greedy(; prompt = repeating, dry_multiplier = 0) == base
            @test greedy(; prompt = repeating, dry_multiplier = 50, dry_penalty_last_n = 0) == base
        finally
            close(engine)
        end
        GC.gc(true)
    end
end

@testitem "draft head: requests the rejection rule cannot reproduce are decoded without it (real GGUF)" tags = [:real_model] setup = [DraftServer] begin
    using AnviLLMServer, AnviLLM, AMDGPU
    const S = AnviLLMServer

    if !DraftServer.available()
        @info "skipping the draft head sampler test: model files not found"
    else
        engine = Engine(DraftServer.MODEL; ctx = 4096, chunk = 512, alias = "test-model", draft = DraftServer.DRAFT, draft_max = 2)
        try
            drafting = engine.draft
            sp = drafting.speculator
            fib = [Dict("role" => "user", "content" => "Write a Julia function that computes the n-th Fibonacci number iteratively.")]
            spec(b) = S.gen_spec(b; tokenizer = engine.tokenizer, suppress = engine.suppress, breakers = engine.breakers)
            run(b, on) = DraftServer.with_draft(() -> complete(engine, b, spec(b)), engine, drafting, on)
            first_cycles = (run(DraftServer.body(fib; max_tokens = 40), true); sp.cycles)
            @test first_cycles > 0
            for extra in (
                    (; repeat_penalty = 1.3), (; typical_p = 0.7, temperature = 0.8, seed = 3),
                    (; dry_multiplier = 0.8, temperature = 0.8, seed = 3), (; mirostat = 2, temperature = 0.8, seed = 3), (; samplers = ["top_k", "temperature"], temperature = 0.8, seed = 3),
                )
                b = DraftServer.body(fib; max_tokens = 40, extra...)
                got = run(b, true)
                # The head did not run: the speculator's counters are those of the earlier request.
                @test sp.cycles == first_cycles
                @test DraftServer.key(got) == DraftServer.key(run(b, false))
            end
            # A greedy request with a logit bias still drafts: the head adds the bias, and the reply is the one without the head.
            plain = run(DraftServer.body(fib; max_tokens = 40), false)
            first_token = AnviLLM.tokenize(engine.tokenizer, plain.reply.content; parse_special = false, add_special = false)[1]
            biased = DraftServer.body(fib; max_tokens = 40, logit_bias = Dict(string(first_token) => false))
            sp.cycles = -1
            got = run(biased, true)
            @test sp.cycles > 0
            @test DraftServer.key(got) == DraftServer.key(run(biased, false))
            @test DraftServer.key(got) != DraftServer.key(plain)
            # A request it can reproduce drafts again, from a state the host-decoded requests left usable.
            sp.cycles = 0
            run(DraftServer.body(fib; max_tokens = 40), true)
            @test sp.cycles > 0
        finally
            close(engine)
        end
        GC.gc(true)
    end
end

@testitem "tool_choice, parallel_tool_calls and grammar-constrained tool calls on a real model (real GGUF)" tags = [:real_model] begin
    using AnviLLMServer, HTTP, JSON, AMDGPU, Sockets
    const S = AnviLLMServer

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the tool choice test: $path not found"
    else
        port = let l = Sockets.listen(IPv4("127.0.0.1"), 0)
            p = Int(getsockname(l)[2])
            close(l)
            p
        end
        url = "http://127.0.0.1:$port"
        engine = S.Engine(path; ctx = 4096, alias = "tools-model")
        server = S.serve(engine; port)
        try
            headers = ["Content-Type" => "application/json"]
            post(endpoint, body) = (r = HTTP.post(url * endpoint, headers, JSON.json(body); status_exception = false); (r.status, JSON.parse(String(r.body))))
            obj(pairs...) = JSON.Object{String, Any}(pairs...)
            weather = obj(
                "type" => "function", "function" => obj(
                    "name" => "get_weather", "description" => "Get the weather in a city",
                    "parameters" => obj(
                        "type" => "object", "required" => ["city", "unit", "days"], "properties" => obj(
                            "city" => obj("type" => "string"), "unit" => obj("type" => "string", "enum" => ["celsius", "fahrenheit"]),
                            "days" => obj("type" => "integer", "minimum" => 1, "maximum" => 3),
                        ),
                    ),
                ),
            )
            function ask(prompt; thinking = false, extra...)
                body = obj(
                    "messages" => [obj("role" => "user", "content" => prompt)], "temperature" => 0, "max_tokens" => thinking ? 2000 : 600,
                    "tools" => [weather], "chat_template_kwargs" => obj("enable_thinking" => thinking),
                )
                for (k, v) in extra
                    body[string(k)] = v
                end
                return body
            end
            message(j) = j["choices"][1]["message"]
            calls(j) = get(message(j), "tool_calls", [])
            # What the grammar of `weather` guarantees of every call.
            function valid_call(call)
                call["function"]["name"] == "get_weather" || return false
                args = JSON.parse(call["function"]["arguments"])
                return args isa AbstractDict && Set(keys(args)) == Set(["city", "unit", "days"]) && args["city"] isa AbstractString &&
                    args["unit"] in ("celsius", "fahrenheit") && args["days"] isa Integer && 1 <= args["days"] <= 3
            end

            # The arguments follow the tool's schema whatever the prompt asks for: Kelvin is no unit and five days is too many.
            provoking = "What is the weather in Paris in kelvin for the next 5 days? Use the tool."
            status, j = post("/v1/chat/completions", ask(provoking; tool_choice = "required"))
            @test status == 200 && !isempty(calls(j)) && all(valid_call, calls(j)) && j["choices"][1]["finish_reason"] == "tool_calls"
            # With thinking on, the grammar lets the reply reason first.
            status, j = post("/v1/chat/completions", ask(provoking; thinking = true, tool_choice = "required"))
            @test status == 200 && !isempty(calls(j)) && all(valid_call, calls(j))
            @test !isempty(message(j)["reasoning_content"])
            # `auto` leaves the choice to the model, whose call is still constrained by the schema.
            status, j = post("/v1/chat/completions", ask(provoking; tool_choice = "auto"))
            @test status == 200 && !isempty(calls(j)) && all(valid_call, calls(j))
            auto = j
            # A named function is read as `auto`, as llama-server does.
            named = obj("type" => "function", "function" => obj("name" => "get_weather"))
            status, j = post("/v1/chat/completions", ask(provoking; tool_choice = named))
            summary(r) = (message(r)["content"], [(c["function"]["name"], c["function"]["arguments"]) for c in calls(r)])
            @test status == 200 && summary(j) == summary(auto)
            # `none` makes no call.
            status, j = post("/v1/chat/completions", ask(provoking; tool_choice = "none"))
            @test status == 200 && isempty(calls(j)) && j["choices"][1]["finish_reason"] != "tool_calls"
            # One call at most with `parallel_tool_calls` false.
            two = "Get the weather in Paris and the weather in Rome for 1 day each, with one call per city."
            status, j = post("/v1/chat/completions", ask(two; tool_choice = "required", parallel_tool_calls = false))
            @test status == 200 && length(calls(j)) == 1 && valid_call(only(calls(j)))
            status, j = post("/v1/chat/completions", ask(two; tool_choice = "required", parallel_tool_calls = true))
            @test status == 200 && length(calls(j)) >= 1 && all(valid_call, calls(j))
            # The streamed calls add up to the whole ones.
            body = ask(provoking; tool_choice = "required", stream = true)
            r = HTTP.post(url * "/v1/chat/completions", headers, JSON.json(body))
            chunks = [JSON.parse(m[1]) for m in eachmatch(r"data: (\{.*\})\n\n", String(r.body))]
            names = String[]
            args = ""
            for ch in chunks, d in get(ch["choices"][1]["delta"], "tool_calls", [])
                haskey(d["function"], "name") && push!(names, d["function"]["name"])
                args *= get(d["function"], "arguments", "")
            end
            @test names == ["get_weather"] && JSON.parse(args)["unit"] in ("celsius", "fahrenheit")
            @test chunks[end]["choices"][1]["finish_reason"] == "tool_calls"
            # Anthropic's `any` is `required`.
            status, j = post(
                "/v1/messages", obj(
                    "max_tokens" => 300, "temperature" => 0, "messages" => [obj("role" => "user", "content" => provoking)],
                    "chat_template_kwargs" => obj("enable_thinking" => false), "tool_choice" => obj("type" => "any"),
                    "tools" => [obj("name" => "get_weather", "description" => "Get the weather", "input_schema" => weather["function"]["parameters"])],
                ),
            )
            @test status == 200 && j["stop_reason"] == "tool_use" && j["content"][end]["type"] == "tool_use"

            # Refusals, as llama-server's.
            status, j = post("/v1/chat/completions", ask("hi"; tool_choice = "sometimes"))
            @test status == 400 && j["error"]["message"] == "Invalid tool_choice: sometimes"
            status, j = post("/v1/chat/completions", ask("hi"; tools = [obj("type" => "function")]))
            @test status == 500 && startswith(j["error"]["message"], "Failed to parse tools: Missing tool function: ")
            bad = obj("type" => "function", "function" => obj("name" => "broken", "parameters" => obj("type" => "nope")))
            status, j = post("/v1/chat/completions", ask("hi"; tools = [bad], tool_choice = "required"))
            @test status == 500 && j["error"]["message"] == "JSON schema error at #: unrecognized type nope"
            status, j = post("/v1/chat/completions", ask("hi"; tool_choice = "required", grammar = "root ::= \"a\""))
            @test status == 400 && j["error"]["message"] == "Cannot use custom grammar constraints with tools."
            # A trailing assistant message is continued: the reply holds it, the stream only what follows.
            cont(; extra...) = merge(obj("messages" => [obj("role" => "user", "content" => "Name a capital."), obj("role" => "assistant", "content" => "The capital of France is")], "temperature" => 0, "max_tokens" => 30, "chat_template_kwargs" => obj("enable_thinking" => false)), obj((string(k) => v for (k, v) in extra)...))
            status, j = post("/v1/chat/completions", cont())
            @test status == 200 && startswith(message(j)["content"], "The capital of France is")
            r = HTTP.post(url * "/v1/chat/completions", headers, JSON.json(cont(; stream = true)))
            streamed = join(something(get(JSON.parse(mm[1])["choices"][1]["delta"], "content", nothing), "") for mm in eachmatch(r"data: (\{.*\})\n\n", String(r.body)))
            @test "The capital of France is" * streamed == message(j)["content"]
            @test post("/v1/chat/completions", ask("hi"))[1] == 200 # still serving
        finally
            close(server)
            close(engine)
        end
        GC.gc(true)
    end
end

@testitem "draft head under a constraint: speculative sampling takes the tokens a constraint allows, with llama.cpp's rule" skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, AMDGPU
    const A = AnviLLM

    # A constraint that allows the even tokens only, as llama.cpp's grammar sampler would for a grammar of even tokens.
    struct EvenTokens
        words::ROCVector{UInt32}
        taken::Vector{Int}
    end
    A.constrained_now(::EvenTokens) = true
    A.token_allowed(::EvenTokens, token) = iseven(token)
    A.token_mask(c::EvenTokens) = (c.words, 0, 32)
    A.take_token!(c::EvenTokens, token) = (push!(c.taken, token); false)

    V = 64
    target = Float32[sin(0.7i) * 2 for i in 1:V] # one position's logits, repeated for the position after the proposal
    draft = Float32[cos(1.3i) * 2 for i in 1:V]
    params = A.SamplingParams(temperature = 1.0, top_k = 0, top_p = 1.0, min_p = 0.0)
    logits = ROCArray(vcat(target, target))
    dlogits = ROCArray(draft)
    out = ROCArray(zeros(Int32, 1))
    r = A.Rejection(params, ROCArray(target), 1; seed = 7)
    constraint = EvenTokens(ROCArray(fill(0x55555555, 2)), Int[])

    # The first token chosen, over many draws.
    n = 6000
    function draws(constraint)
        counts = zeros(Int, V)
        kept = 0
        for _ in 1:n
            A.propose!(out, r, 1, copy(dlogits), ())
            d = Int(Array(out)[1])
            k, token = A.verify!(out, r, copy(logits), [d], (); constraint)
            kept += k
            counts[(k == 1 ? d : token) + 1] += 1
        end
        return counts, kept
    end
    near(counts, p) = all(abs.(counts ./ n .- p) .< 5 .* sqrt.(p .* (1 .- p) ./ n) .+ 1.0e-3)

    # With the constraint: the target's distribution with the odd tokens removed and the rest rescaled.
    counts, kept = draws(constraint)
    @test all(iseven, constraint.taken) && !isempty(constraint.taken)
    @test all(iszero, counts[2:2:end]) # token 0 is counts[1]: the odd ids are the even positions
    @test kept > 0 # some proposals are kept
    p = exp.(target[1:2:end])
    p ./= sum(p)
    @test near(counts[1:2:end], p)

    # Without one: the target's own distribution.
    counts, _ = draws(nothing)
    p = exp.(target)
    p ./= sum(p)
    @test near(counts, p)
end

@testitem "draft head under a constraint: sampled replies follow the grammar and the head still drafts (real GGUF)" tags = [:real_model] setup = [DraftServer] begin
    using AnviLLMServer, AnviLLM, AMDGPU, JSON
    const S = AnviLLMServer

    if !DraftServer.available()
        @info "skipping: model files not found"
    else
        engine = Engine(DraftServer.MODEL; ctx = 4096, chunk = 512, alias = "test-model", draft = DraftServer.DRAFT, draft_max = 2)
        try
            sp = engine.draft.speculator
            user(text) = [Dict("role" => "user", "content" => text)]
            schema = Dict("type" => "object", "properties" => Dict("city" => Dict("type" => "string"), "days" => Dict("type" => "integer", "minimum" => 1, "maximum" => 5)), "required" => ["city", "days"])
            for seed in 1:4
                b = DraftServer.body(user("Invent a trip to a city."); max_tokens = 150, json_schema = schema, temperature = 0.8, seed)
                sp.cycles = sp.accepted = 0
                c = complete(engine, b, S.gen_spec(b))
                reply = JSON.parse(c.reply.content)
                @test reply["city"] isa AbstractString && reply["days"] isa Integer && 1 <= reply["days"] <= 5
                @test sp.cycles > 0 && sp.accepted > 0
            end
            tools = [Dict("type" => "function", "function" => Dict("name" => "get_weather", "parameters" => Dict("type" => "object", "properties" => Dict("city" => Dict("type" => "string")), "required" => ["city"])))]
            for seed in 1:3
                b = DraftServer.body(user("What is the weather in Paris? Use the tool."); max_tokens = 200, tools, tool_choice = "required", temperature = 0.8, seed)
                c = complete(engine, b, S.gen_spec(b))
                @test length(c.reply.calls) >= 1 && all(call -> call.name == "get_weather" && haskey(JSON.parse(call.arguments), "city"), c.reply.calls)
            end
            # The request's statistics count the tokens the reply took, with and without the head.
            drafting = engine.draft
            b = DraftServer.body(user("Invent a trip to a city."); max_tokens = 150, json_schema = schema)
            counted = map((false, true)) do on
                DraftServer.with_draft(engine, drafting, on) do
                    c = complete(engine, b, S.gen_spec(b))
                    st = engine.constrained.stats
                    (st.tokens, c.completion_tokens + (c.finish === :stop ? 1 : 0), st.check_ns > 0)
                end
            end
            @test counted[1][1] == counted[1][2] && counted[2][1] == counted[2][2] && counted[1][1] == counted[2][1] && counted[2][3]
        finally
            close(engine)
        end
        GC.gc(true)
    end
end

@testitem "draft head under a constraint: filters, a trigger inside a cycle, an end token among the proposals, q = 0" skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, AMDGPU
    const A = AnviLLM

    # Allows the tokens in `allowed` once `on`; takes `trigger` to switch `on`, and `eog` ends generation.
    mutable struct Gate
        words::ROCVector{UInt32}
        allowed::Vector{Int}
        on::Bool
        trigger::Int
        eog::Int
        taken::Vector{Int}
    end
    function Gate(allowed; on = true, trigger = -1, eog = -1)
        bits = zeros(UInt32, 2)
        for t in allowed
            bits[(t >> 5) + 1] |= UInt32(1) << (t & 31)
        end
        return Gate(ROCArray(bits), collect(allowed), on, trigger, eog, Int[])
    end
    A.constrained_now(c::Gate) = c.on
    A.token_allowed(c::Gate, token) = token in c.allowed
    A.token_mask(c::Gate) = (c.words, 0, length(c.allowed))
    function A.take_token!(c::Gate, token)
        push!(c.taken, token)
        token == c.trigger && (c.on = true)
        return token == c.eog
    end

    V = 64
    target = Float32[sin(0.7i) * 2 for i in 1:V]
    draft = Float32[cos(1.3i) * 2 for i in 1:V]
    out = ROCArray(zeros(Int32, 1))
    n = 8000
    # The largest deviation of the counts from the probabilities, in standard deviations.
    deviation(counts, p) = maximum(abs.(counts ./ n .- p) ./ (sqrt.(p .* (1 .- p) ./ n) .+ 1.0e-3))

    # Filters that cut the distribution: top-k 4, top-p 0.9 and min-p 0.02. The allowed set holds tokens inside and
    # outside the sampler's own top-k.
    params = A.SamplingParams(temperature = 1.0, top_k = 4, top_p = 0.9, min_p = 0.02)
    function probs(logits; allowed = typemax(Int))
        lg = ROCArray(copy(logits))
        return Array(A.sample_probs!(fill!(similar(lg, Float32), 0), lg, A.Sampler(params, lg; seed = 1), (); allowed))
    end
    p_all = Float64.(probs(target))
    top = findall(>(0), p_all) .- 1
    @test length(top) <= 4
    outside = [t for t in 0:(V - 1) if p_all[t + 1] == 0]
    allowed = vcat(top[1:min(2, end)], outside[1:6]) # two of the sampler's own tokens, and six it never draws
    gate_bits = Gate(allowed)
    valid = falses(V)
    valid[allowed .+ 1] .= true
    masked = Float32[valid[i] ? target[i] : -Inf32 for i in 1:V]
    G = Float64.(probs(masked; allowed = length(allowed)))
    A_mass = sum(p_all[valid])
    # What llama.cpp's sampler chooses, and so what decoding without the head does: the draw when allowed, else a redraw
    # with the constraint first. In closed form: p_all on the allowed tokens plus the redrawn mass.
    mixture = [valid[i] ? p_all[i] : 0.0 for i in 1:V] .+ (1 - A_mass) .* G
    @test sum(mixture) ≈ 1 && A_mass < 1 && any(G .> 0 .&& p_all .== 0) # allowed tokens outside the top-k have mass

    r = A.Rejection(params, ROCArray(target), 2; seed = 11)
    function first_tokens(constraint_for, proposals_for)
        counts = zeros(Int, V)
        for _ in 1:n
            c = constraint_for()
            A.propose!(out, r, 1, ROCArray(copy(draft)), ())
            d1 = Int(Array(out)[1])
            A.propose!(out, r, 2, ROCArray(copy(draft)), ())
            d2 = Int(Array(out)[1])
            k, token = A.verify!(out, r, ROCArray(vcat(target, target, target)), [d1, d2][1:proposals_for], (); constraint = c)
            counts[(k >= 1 ? d1 : token) + 1] += 1
        end
        return counts
    end
    # The head-on distribution of the first token is that mixture, with one and with two proposals.
    @test deviation(first_tokens(() -> Gate(allowed), 1), mixture) < 5
    @test deviation(first_tokens(() -> Gate(allowed), 2), mixture) < 5
    # And the head-off path, `sample!` and `resample!`, makes the same one.
    s = A.Sampler(params, ROCArray(target); seed = 5)
    counts = zeros(Int, V)
    for _ in 1:n
        lg = ROCArray(copy(target))
        A.sample!(out, lg, s, ())
        t = Int(Array(out)[1])
        if !(t in allowed)
            A.resample!(out, lg, s, gate_bits.words, 0, length(allowed))
            t = Int(Array(out)[1])
        end
        counts[t + 1] += 1
    end
    @test deviation(counts, mixture) < 5

    # A lazy constraint whose trigger is taken inside the cycle: the position after it is constrained, the one before is not.
    lazy_params = A.SamplingParams(temperature = 1.0, top_k = 0, top_p = 1.0, min_p = 0.0)
    r1 = A.Rejection(lazy_params, ROCArray(target), 2; seed = 3)
    row = Float32[i == 12 ? 30.0f0 : 0.0f0 for i in 1:V] # token 11, odd: a constraint of even tokens would refuse it
    taken_after = Int[]
    for _ in 1:200
        c = Gate(0:2:(V - 2); on = false, trigger = 11)
        A.propose!(out, r1, 1, ROCArray(copy(row)), ())
        d1 = Int(Array(out)[1])
        A.propose!(out, r1, 2, ROCArray(copy(row)), ())
        d2 = Int(Array(out)[1])
        k, token = A.verify!(out, r1, ROCArray(vcat(row, target, target)), [d1, d2], (); constraint = c)
        @test d1 == 11 && k >= 1 && c.taken[1] == 11 && c.on
        k == 1 && push!(taken_after, token)
        @test all(iseven, c.taken[2:end])
    end
    @test !isempty(taken_after) && all(iseven, taken_after)

    # An end token among the proposals is the last token taken: the proposals after it are not kept or passed on.
    eogs = Float32[i == 61 ? 30.0f0 : 0.0f0 for i in 1:V] # token 60
    for _ in 1:50
        c = Gate(0:2:(V - 2); eog = 60)
        A.propose!(out, r1, 1, ROCArray(copy(eogs)), ())
        d1 = Int(Array(out)[1])
        A.propose!(out, r1, 2, ROCArray(copy(eogs)), ())
        d2 = Int(Array(out)[1])
        k, token = A.verify!(out, r1, ROCArray(vcat(eogs, eogs, eogs)), [d1, d2], (); constraint = c)
        @test (k, token) == (0, 60) && c.taken == [60]
    end

    # A proposal the head could not have drawn (its probability is 0) is never kept.
    narrow = A.SamplingParams(temperature = 1.0, top_k = 3, top_p = 1.0, min_p = 0.0)
    r2 = A.Rejection(narrow, ROCArray(target), 1; seed = 9)
    A.propose!(out, r2, 1, ROCArray(copy(draft)), ())
    impossible = argmin(draft) - 1 # not among the head's three most likely tokens
    kept(n) = sum(A.verify!(out, r2, ROCArray(vcat(target, target)), [impossible], ())[1] for _ in 1:n)
    @test iszero(kept(300))
end

@testitem "constraint statistics under the head, and a grammar error that is a 400" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    WORDS = ["ab"]
    piece(id) = id < 256 ? UInt8[id] : collect(codeunits(WORDS[id - 255]))
    nvocab = 256 + length(WORDS)
    trie = S.TokenTrie(piece, falses(nvocab), nvocab + 3)
    g = S.Grammar(S.parse_gbnf("root ::= [a-c]+\n"; token_id = _ -> nothing))
    pool = S.MaskPool(zeros(UInt32, 1), S.nwords(nvocab + 3))
    c = S.ActiveConstraint(g, trie, pool, S.ConstraintStats(), g.initial)
    @test AnviLLM.token_allowed(c, Int('a')) && c.stats.rejected == 0
    @test !AnviLLM.token_allowed(c, Int('z')) && c.stats.rejected == 1
    @test c.stats.check_ns > 0
    words, offset, allowed = AnviLLM.token_mask(c)
    @test allowed == 4 && c.stats.mask_ns > 0 # a, b, c and "ab"
    @test !AnviLLM.take_token!(c, Int('a')) && c.stats.tokens == 0 # tokens are counted by the engine

    # An automaton past its state limit is the request's error.
    g = S.Grammar(S.parse_gbnf("root ::= \"abc\"\n"; token_id = _ -> nothing))
    c = S.ActiveConstraint(g, trie, pool, S.ConstraintStats(), g.initial)
    for _ in 1:(8 * S.MAX_STATES)
        push!(g.state_stacks, Int32[])
    end
    err = try
        AnviLLM.token_allowed(c, Int('a'))
        nothing
    catch e
        e
    end
    @test err isa S.ApiError
    @test err.status == 400 && occursin("too many states", err.message)
end
