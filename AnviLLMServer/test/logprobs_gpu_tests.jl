@testitem "logprobs: llama-server's replies, a reference on the same logits, and sampling that does not change (real GGUF)" tags = [:real_model] setup = [LogprobsFixtures] begin
    using AnviLLMServer, AnviLLM, AMDGPU, HTTP, JSON, Sockets
    const S = AnviLLMServer
    using .LogprobsFixtures: CASES, logprobs_of

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the logprobs test: $path not found"
    else
        engine = Engine(path; ctx = 4096, alias = "test-model")
        port = let l = Sockets.listen(IPv4("127.0.0.1"), 0)
            p = Int(getsockname(l)[2])
            close(l)
            p
        end
        server = serve(engine; port)
        try
            url = "http://127.0.0.1:$port/v1/chat/completions"
            post(body) = HTTP.post(url, ["Content-Type" => "application/json"], JSON.json(body); status_exception = false)
            ask(body) = (r = post(body); (r.status, JSON.parse(String(r.body))))
            events(body) = [JSON.parse(m[1]) for m in eachmatch(r"data: (\{.*\})\n\n", String(post(body).body))]

            # The values differ from the CPU run's by the forward pass's rounding (the two run different kernels on Q4_K_M
            # weights): by up to 0.3 for the likely tokens and by a few percent for the improbable ones, whose order among
            # themselves (ranks beyond `exact`) the rounding can change.
            exact = 1
            # Probabilities after sampling are within 0.05 of each other here (0.92 against 0.95, 0.67 against 0.72).
            near(a, b, value) = value == "prob" ? abs(a - b) <= 0.08 : abs(a - b) <= 0.5 + 0.1 * abs(b)
            function same(ours, theirs; strict = true)
                @test collect(keys(ours)) == collect(keys(theirs))
                value = haskey(theirs, "logprob") ? "logprob" : "prob"
                top = haskey(theirs, "top_logprobs") ? "top_logprobs" : "top_probs"
                if strict
                    @test ours["id"] == theirs["id"] && ours["token"] == theirs["token"] && ours["bytes"] == theirs["bytes"]
                    @test near(ours[value], theirs[value], value)
                end
                @test length(ours[top]) == length(theirs[top])
                for (rank, (a, b)) in enumerate(zip(ours[top], theirs[top]))
                    @test collect(keys(a)) == collect(keys(b))
                    if rank <= exact
                        @test a["id"] == b["id"] && a["token"] == b["token"] && a["bytes"] == b["bytes"]
                        @test near(a[value], b[value], value)
                    end
                end
                return nothing
            end

            for (name, case) in sort!(collect(CASES); by = first)
                request = JSON.parse(JSON.json(case["request"]))
                get(request, "temperature", 0.8) == 0 || name in ("p1", "p2", "p3") || continue # sampled replies differ from run to run
                sampled = get(request, "temperature", 0.8) != 0
                if haskey(case, "chunks")
                    chunks = events(request)
                    theirs = [c for c in case["chunks"] if !isempty(c["choices"])]
                    ours = [c for c in chunks if !isempty(c["choices"])]
                    @test length(ours) == length(theirs)
                    for (a, b) in zip(ours, theirs)
                        @test Set(keys(a["choices"][1])) == Set(keys(b["choices"][1]))
                        @test Set(keys(a["choices"][1]["delta"])) == Set(keys(b["choices"][1]["delta"]))
                        @test haskey(a["choices"][1], "logprobs") == haskey(b["choices"][1], "logprobs")
                        haskey(b["choices"][1], "logprobs") || continue
                        @test length(a["choices"][1]["logprobs"]["content"]) == length(b["choices"][1]["logprobs"]["content"]) == 1
                        same(a["choices"][1]["logprobs"]["content"][1], b["choices"][1]["logprobs"]["content"][1])
                    end
                    continue
                end
                status, j = ask(request)
                @test status == case["status"]
                theirs = case["response"]
                if status != 200
                    @test j["error"] == theirs["error"]
                    continue
                end
                @test Set(keys(j["choices"][1])) == Set(keys(theirs["choices"][1]))
                @test isnothing(get(j["choices"][1], "logprobs", nothing)) == isempty(logprobs_of(case))
                isempty(logprobs_of(case)) && continue
                ours, wanted = j["choices"][1]["logprobs"]["content"], theirs["choices"][1]["logprobs"]["content"]
                @test collect(keys(j["choices"][1]["logprobs"])) == ["content"]
                @test length(ours) == length(wanted)
                for (a, b) in zip(ours, wanted)
                    same(a, b; strict = !sampled)
                end
            end

            # The probabilities are the softmax of the logits the model gave, which a CPU computation from the same logits
            # reproduces: the first token of a reply, and the reply's tokens are those a request without probabilities gives.
            body = JSON.parse(JSON.json(CASES["a_basic"]["request"]))
            with_probs = S.complete(engine, body, S.gen_spec(body; tokenizer = engine.tokenizer))
            plain_body = copy(body)
            delete!(plain_body, "logprobs")
            delete!(plain_body, "top_logprobs")
            plain = S.complete(engine, plain_body, S.gen_spec(plain_body; tokenizer = engine.tokenizer))
            @test isempty(plain.probs) && (plain.reply.content, plain.reply.reasoning) == (with_probs.reply.content, with_probs.reply.reasoning)
            @test length(with_probs.probs) == with_probs.completion_tokens == 8
            tokens, _ = S.prompt_ids(engine, body)
            raw = lock(engine.lock) do
                S.run_prompt!(engine, tokens, S.resume!(engine, tokens))
                x = Array(engine.state.logits)
                S.invalidate!(engine)
                x
            end
            x = Float64.(raw[1:engine.tokenizer.nvocab])
            ref = exp.(x .- maximum(x)) ./ sum(exp.(x .- maximum(x)))
            first_token = with_probs.probs[1]
            @test first_token.id == argmax(ref) - 1
            @test isapprox(first_token.prob, ref[first_token.id + 1]; rtol = 1.0e-4)
            @test [t.id for t in first_token.top] == sortperm(ref; rev = true, alg = MergeSort)[1:3] .- 1
            @test all(t -> isapprox(t.prob, ref[t.id + 1]; rtol = 1.0e-4), first_token.top)

            # Sampling with probabilities asked for before sampling draws the same tokens as without; after sampling it draws
            # from the chain, whose candidates are the distribution that was drawn from.
            sampled = Dict{String, Any}(
                "messages" => [Dict("role" => "user", "content" => "Write two sentences about a lighthouse.")], "max_tokens" => 24,
                "seed" => 11, "temperature" => 0.9, "chat_template_kwargs" => Dict("enable_thinking" => false),
            )
            run(extra) = (b = merge(sampled, extra); S.complete(engine, b, S.gen_spec(b; tokenizer = engine.tokenizer)))
            a, b = run(Dict()), run(Dict("logprobs" => true, "top_logprobs" => 2))
            @test (a.reply.content, a.reply.reasoning) == (b.reply.content, b.reply.reasoning) && !isempty(b.probs)
            c = run(Dict("logprobs" => true, "top_logprobs" => 100000, "post_sampling_probs" => true))
            @test !isempty(c.probs)
            for t in c.probs
                @test sum(x.prob for x in t.top) ≈ 1 atol = 1.0e-4
                @test issorted([x.prob for x in t.top]; rev = true) && all(x -> x.prob > 0, t.top)
                @test any(x -> x.id == t.id, t.top) && t.prob == t.top[findfirst(x -> x.id == t.id, t.top)].prob
            end
            # The probabilities are the model's: a logit bias that removes the likeliest token changes the draw and not them.
            biased = merge(body, Dict("logit_bias" => Dict(string(with_probs.probs[1].id) => false), "max_tokens" => 1))
            b = S.complete(engine, biased, S.gen_spec(biased; tokenizer = engine.tokenizer))
            b.probs[1].id != with_probs.probs[1].id
            b.probs[1].top == with_probs.probs[1].top

            # A request with stop strings: the stop string's tokens are not reported for a whole reply, and a limit that
            # ends the reply reports every token.
            stopped = merge(body, Dict("stop" => ["primary"], "max_tokens" => 20))
            r = S.complete(engine, stopped, S.gen_spec(stopped; tokenizer = engine.tokenizer))
            @test r.stop_string == "primary" && [t.id for t in r.probs] == [760, 2250] && r.reply.content == "The three "
        finally
            close(server)
            close(engine)
        end
        GC.gc(true)
    end
end

@testitem "logprobs: a request for probabilities is decoded without the draft head (real GGUF)" tags = [:real_model] setup = [DraftServer] begin
    using AnviLLMServer, AnviLLM, AMDGPU
    const S = AnviLLMServer

    if !DraftServer.available()
        @info "skipping the draft head logprobs test: model files not found"
    else
        engine = Engine(DraftServer.MODEL; ctx = 4096, chunk = 512, alias = "test-model", draft = DraftServer.DRAFT, draft_max = 2)
        try
            drafting = engine.draft
            sp = drafting.speculator
            fib = [Dict("role" => "user", "content" => "Write a Julia function that computes the n-th Fibonacci number iteratively.")]
            spec(b) = S.gen_spec(b; tokenizer = engine.tokenizer, suppress = engine.suppress, breakers = engine.breakers)
            run(b, on) = DraftServer.with_draft(() -> complete(engine, b, spec(b)), engine, drafting, on)
            plain = DraftServer.body(fib; max_tokens = 40)
            sp.cycles = 0
            run(plain, true)
            @test sp.cycles > 0
            # Asked for probabilities, the head does not run, and the reply is the one without it.
            for extra in ((; logprobs = true, top_logprobs = 3), (; logprobs = true, top_logprobs = 3, post_sampling_probs = true))
                b = DraftServer.body(fib; max_tokens = 40, extra...)
                sp.cycles = 0
                got = run(b, true)
                @test sp.cycles == 0
                @test DraftServer.key(got) == DraftServer.key(run(plain, false))
                @test length(got.probs) == got.completion_tokens + (got.finish === :stop)
                @test [t.id for t in got.probs] == [t.top[1].id for t in got.probs]
            end
            # The head runs again for the next request without them.
            sp.cycles = 0
            run(plain, true)
            @test sp.cycles > 0
        finally
            close(engine)
        end
        GC.gc(true)
    end
end
