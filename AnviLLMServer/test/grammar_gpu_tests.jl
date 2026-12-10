@testitem "constrained output on a real model: grammar, json_schema, response_format (real GGUF)" tags = [:real_model] begin
    using AnviLLMServer, HTTP, JSON, AMDGPU, Sockets
    const S = AnviLLMServer

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the constrained output test: $path not found"
    else
        port = let l = Sockets.listen(IPv4("127.0.0.1"), 0)
            p = Int(getsockname(l)[2])
            close(l)
            p
        end
        url = "http://127.0.0.1:$port"
        engine = S.Engine(path; ctx = 4096, alias = "grammar-model")
        server = S.serve(engine; port)
        try
            headers = ["Content-Type" => "application/json"]
            post(body) = (r = HTTP.post(url * "/v1/chat/completions", headers, JSON.json(body); status_exception = false); (r.status, JSON.parse(String(r.body))))
            no_think = JSON.Object("enable_thinking" => false)
            function ask(prompt; extra...)
                body = JSON.Object{String, Any}(
                    "messages" => [JSON.Object("role" => "user", "content" => prompt)], "temperature" => 0, "max_tokens" => 200,
                    "chat_template_kwargs" => no_think,
                )
                for (k, v) in extra
                    body[string(k)] = v
                end
                return body
            end
            content(j) = j["choices"][1]["message"]["content"]

            # The automaton of a grammar over the engine's vocabulary, to check outputs against.
            function walk(text, gbnf)
                g = S.Grammar(S.parse_gbnf(gbnf; token_id = _ -> 0))
                st = g.initial
                for b in codeunits(text)
                    st = S.step_byte!(g, st, b)
                    st == S.DEAD && return :dead
                end
                return S.accepting(g, st) ? :accepted : :prefix
            end

            # A grammar: greedy output matches it, and the end token comes only once it is complete.
            gbnf = "root ::= [0-9]{3} \"-\" [a-f]{2}"
            status, j = post(ask("Write any code."; grammar = gbnf))
            @test status == 200
            @test occursin(r"^[0-9]{3}-[a-f]{2}$", content(j))
            @test j["choices"][1]["finish_reason"] == "stop"
            @test j["usage"]["completion_tokens"] >= 3

            # A choice the model would not make unprompted.
            status, j = post(ask("What is the capital of France? Answer in one word."; grammar = "root ::= \"Berlin\" | \"Madrid\""))
            @test status == 200 && content(j) in ("Berlin", "Madrid")

            # llama.cpp's example grammars: every prefix of the output is valid, and a complete output is accepted.
            for name in ("json.gbnf", "list.gbnf", "arithmetic.gbnf", "json_arr.gbnf", "chess.gbnf")
                text = read(joinpath(@__DIR__, "grammars", name), String)
                prompt = name == "chess.gbnf" ? "Play a game of chess." : name == "arithmetic.gbnf" ? "Write some arithmetic." : "Describe a cat as data."
                status, j = post(ask(prompt; grammar = text, max_tokens = 120))
                @test status == 200
                out = content(j)
                verdict = walk(out, text)
                @test (name, verdict in (:prefix, :accepted)) == (name, true)
                j["choices"][1]["finish_reason"] == "stop" && @test (name, verdict) == (name, :accepted)
            end

            # Sampled output follows the grammar as well.
            for seed in 1:3
                status, j = post(ask("Write any code."; grammar = gbnf, temperature = 1.5, seed))
                @test status == 200 && occursin(r"^[0-9]{3}-[a-f]{2}$", content(j))
            end

            # Streaming gives the same text.
            body = ask("Write any code."; grammar = gbnf, stream = true)
            r = HTTP.post(url * "/v1/chat/completions", headers, JSON.json(body))
            deltas = [JSON.parse(m[1]) for m in eachmatch(r"data: (\{.*\})\n\n", String(r.body))]
            @test join(something(get(get(first(d["choices"]), "delta", Dict()), "content", nothing), "") for d in deltas if !isempty(d["choices"])) == content(post(ask("Write any code."; grammar = gbnf))[2])

            # json_schema, and response_format in both forms: the reply validates against the schema.
            schema = JSON.parse(
                """{"type": "object", "properties": {"name": {"type": "string", "maxLength": 12}, "age": {"type": "integer", "minimum": 0, "maximum": 120}, "tags": {"type": "array", "items": {"enum": ["a", "b", "c"]}, "maxItems": 3}}, "required": ["name", "age"], "additionalProperties": false}""",
            )
            function check(text)
                v = JSON.parse(text)
                v isa AbstractDict && Set(keys(v)) <= Set(["name", "age", "tags"]) && haskey(v, "name") && haskey(v, "age") &&
                    v["name"] isa AbstractString && length(v["name"]) <= 12 && v["age"] isa Integer && 0 <= v["age"] <= 120 &&
                    (!haskey(v, "tags") || (length(v["tags"]) <= 3 && all(in(["a", "b", "c"]), v["tags"])))
            end
            for extra in (
                    (; json_schema = schema),
                    (; response_format = JSON.Object("type" => "json_object", "schema" => schema)),
                    (; response_format = JSON.Object("type" => "json_schema", "json_schema" => JSON.Object("name" => "person", "strict" => true, "schema" => schema))),
                )
                status, j = post(ask("Invent a person and describe them."; extra..., temperature = 0.7))
                @test status == 200
                @test check(content(j))
            end
            # A streamed reply holds the same JSON, whatever fence the model wrote it in.
            plain_j = post(ask("Invent a person and describe them."; json_schema = schema))[2]
            r = HTTP.post(url * "/v1/chat/completions", headers, JSON.json(ask("Invent a person and describe them."; json_schema = schema, stream = true)))
            deltas = [JSON.parse(m[1]) for m in eachmatch(r"data: (\{.*\})\n\n", String(r.body))]
            streamed = join(something(get(get(first(d["choices"]), "delta", Dict()), "content", nothing), "") for d in deltas if !isempty(d["choices"]))
            @test streamed == content(plain_j) && check(streamed)

            # A pattern, an enum, bounded arrays and numbers.
            schema2 = JSON.parse(
                """{"type": "object", "properties": {"id": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]{4}\$"}, "kind": {"enum": ["a", "b"]}, "scores": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 3}, "ok": {"type": "boolean"}}, "required": ["id", "kind", "scores", "ok"], "additionalProperties": false}""",
            )
            for seed in 1:3
                status, j = post(ask("Make up a record."; json_schema = schema2, temperature = 0.8, seed))
                @test status == 200
                v = JSON.parse(content(j))
                @test occursin(r"^[A-Z]{2}-[0-9]{4}$", v["id"]) && v["kind"] in ("a", "b") && 2 <= length(v["scores"]) <= 3 &&
                    all(x -> x isa Real, v["scores"]) && v["ok"] isa Bool && length(v) == 4
            end
            # Any JSON object.
            status, j = post(ask("Describe a cat."; response_format = JSON.Object("type" => "json_object")))
            @test status == 200 && JSON.parse(content(j)) isa AbstractDict

            # With thinking on, the reply may reason first; the content is still the JSON.
            body = ask("Invent a person."; json_schema = schema, max_tokens = 1500)
            delete!(body, "chat_template_kwargs")
            status, j = post(body)
            @test status == 200
            @test check(content(j))

            # Tools and a grammar are an error, as in llama.cpp; a schema wins over tools.
            tool = JSON.Object("type" => "function", "function" => JSON.Object("name" => "f", "parameters" => JSON.Object("type" => "object")))
            status, j = post(ask("hi"; tools = [tool], grammar = gbnf))
            @test status == 400 && occursin("Cannot use custom grammar constraints with tools.", j["error"]["message"])
            status, j = post(ask("hi"; tools = [tool], tool_choice = "none", grammar = gbnf))
            @test status == 200 && occursin(r"^[0-9]{3}-[a-f]{2}$", content(j))
            status, j = post(ask("Invent a person."; tools = [tool], json_schema = schema))
            @test status == 200 && check(content(j)) && !haskey(j["choices"][1]["message"], "tool_calls")

            # Other errors are 400s with the reason.
            status, j = post(ask("hi"; grammar = gbnf, json_schema = schema))
            @test status == 400 && occursin("Cannot use both json_schema and grammar", j["error"]["message"])
            status, j = post(ask("hi"; grammar = "root ::= undefined-rule"))
            @test status == 400 && occursin("failed to parse grammar: Undefined rule identifier 'undefined-rule'", j["error"]["message"])
            status, j = post(ask("hi"; grammar = "root ::= root \"a\""))
            @test status == 400 && occursin("left recursion", j["error"]["message"])
            status, j = post(ask("hi"; json_schema = JSON.parse("""{"type": "nope"}""")))
            @test status == 400 && occursin("unrecognized type nope", j["error"]["message"])
            status, j = post(ask("hi"; response_format = JSON.Object("type" => "xml")))
            @test status == 400 && occursin("response_format type must be one of", j["error"]["message"])
            # A grammar that no token can continue ends the request with a 400 when it gets there.
            status, j = post(ask("hi"; grammar = "root ::= \"a\" <[99999999]>"))
            @test status == 400 && occursin("allows no token", j["error"]["message"])
            # The failed requests left the engine usable.
            status, j = post(ask("Write any code."; grammar = gbnf))
            @test status == 200 && occursin(r"^[0-9]{3}-[a-f]{2}$", content(j))

            # The server's own constraint applies to requests that name none, and not to the others.
            engine.constraint = S.Constraint("root ::= \"ok\"")
            status, j = post(ask("Say anything."))
            @test status == 200 && content(j) == "ok"
            status, j = post(ask("Say anything."; grammar = "root ::= \"fine\""))
            @test status == 200 && content(j) == "fine"
            status, j = post(ask("Say anything."; tools = [tool]))
            @test status == 200 && content(j) != "ok"
            engine.constraint = nothing

            # A request without a constraint is unaffected by the earlier ones.
            status, j = post(ask("Say hello."))
            @test status == 200 && !isempty(content(j))
        finally
            close(server)
        end
    end
end

@testitem "a constrained request on an engine with a draft head is decoded without it (real GGUF)" tags = [:real_model] setup = [DraftServer] begin
    using AnviLLMServer
    const S = AnviLLMServer
    if !DraftServer.available()
        @info "skipping the draft head and grammar test: model or draft file not found"
    else
        engine = S.Engine(DraftServer.MODEL; ctx = 4096, chunk = 512, alias = "test-model", draft = DraftServer.DRAFT, draft_max = 2)
        try
            msgs = [Dict("role" => "user", "content" => "Count from one to five in words.")]
            ask(; extra...) = DraftServer.body(msgs; max_tokens = 60, extra...)
            run(b) = S.complete(engine, b, S.gen_spec(b))
            before = run(ask())
            grammar = "root ::= [0-9]{3} \"-\" [a-f]{2}"
            c = run(ask(; grammar))
            @test occursin(r"^[0-9]{3}-[a-f]{2}$", c.reply.content) && c.finish === :stop
            # The head is out of sync after the reply: the engine returns to its latest snapshot, so the prefix is kept and the next request agrees with the first.
            @test !isempty(engine.held)
            @test DraftServer.key(run(ask())) == DraftServer.key(before)
            # Another constrained request, with a schema, then the same again.
            schema = Dict("type" => "object", "properties" => Dict("n" => Dict("type" => "integer", "minimum" => 1, "maximum" => 5)), "required" => ["n"], "additionalProperties" => false)
            c = run(ask(; json_schema = schema))
            @test haskey(S.JSON.parse(c.reply.content), "n")
            @test DraftServer.key(run(ask())) == DraftServer.key(before)
        finally
            close(engine)
        end
    end
end
