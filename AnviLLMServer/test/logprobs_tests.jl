@testmodule LogprobsFixtures begin
    using JSON
    # Requests and the replies llama-server (b1b770d, `tools/server`) gave on Ornith-1.5-9B-Q4_K_M, run on the CPU: a
    # `response` object, or for a stream the `chunks` of its events.
    const CASES = Dict{String, Any}(c["name"] => c for c in JSON.parsefile(joinpath(@__DIR__, "data", "logprobs_llamacpp.json")))

    # The `logprobs` objects of a reply, in order: one for a response, one per chunk that has it for a stream.
    function logprobs_of(case)
        haskey(case, "chunks") && return [c["choices"][1]["logprobs"] for c in case["chunks"] if !isempty(c["choices"]) && haskey(c["choices"][1], "logprobs")]
        haskey(case["response"], "choices") || return Any[]
        lp = get(case["response"]["choices"][1], "logprobs", nothing)
        return isnothing(lp) ? Any[] : Any[lp]
    end

    # The number of candidates llama-server reported per token: zero when the reply has no `logprobs`.
    function reported(case)
        lps = logprobs_of(case)
        isempty(lps) && return 0
        e = lps[1]["content"][1]
        return length(get(e, "top_logprobs", get(e, "top_probs", [])))
    end
end

@testitem "logprobs: request fields are read as llama-server reads them" setup = [LogprobsFixtures] begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    using .LogprobsFixtures: CASES, reported, logprobs_of

    for (name, case) in CASES
        request = JSON.parse(JSON.json(case["request"]))
        if case["status"] == 400
            err = try
                S.gen_spec(request)
                nothing
            catch e
                e
            end
            @test err isa S.ApiError
            err isa S.ApiError || continue
            @test err.status == 400 && err.type == case["response"]["error"]["type"]
            @test err.message == case["response"]["error"]["message"]
        else
            spec = S.gen_spec(request)
            # After sampling, fewer candidates than asked for may remain.
            @test (spec.post_sampling_probs ? reported(case) <= max(spec.n_probs, 0) : max(spec.n_probs, 0) == reported(case))
            for lp in logprobs_of(case), e in lp["content"]
                @test haskey(e, "top_probs") == spec.post_sampling_probs
                @test haskey(e, "prob") == spec.post_sampling_probs && haskey(e, "logprob") != spec.post_sampling_probs
            end
        end
    end

    # What llama-server's replies do not show: the count a field reads as, and the errors.
    n(body) = S.gen_spec(JSON.parse(body)).n_probs
    @test n("""{"logprobs":true,"top_logprobs":3000000000}""") == 3_000_000_000 - 2^32 # an `int` wraps
    @test n("""{"logprobs":true}""") == 20 && n("""{"logprobs":true,"top_logprobs":300000}""") == 300000
    @test n("""{"n_probs":true}""") == 1 && n("""{"n_probs":2.9}""") == 2 && n("""{"logprobs":false}""") == 0 && n("""{}""") == 0
    @test n("""{"n_probs":1e30}""") == typemin(Int32)
    @test_throws "Field 'n_probs': [json.exception.type_error.302] type must be number, but is string" S.gen_spec(JSON.parse("""{"n_probs":"3"}"""))
    @test_throws "type must be number, but is array" S.gen_spec(JSON.parse("""{"logprobs":[1]}"""))
    @test_throws "type must be number, but is object" S.gen_spec(JSON.parse("""{"n_probs":{}}"""))
    @test_throws "Field 'post_sampling_probs': [json.exception.type_error.302] type must be boolean, but is array" S.gen_spec(JSON.parse("""{"post_sampling_probs":[]}"""))
    tool = """{"type":"function","function":{"name":"f","parameters":{}}}"""
    @test n("""{"logprobs":true,"tools":[$tool],"stream":false}""") == 20
    @test n("""{"logprobs":true,"tools":[],"stream":true}""") == 20
    @test n("""{"logprobs":false,"tools":[$tool],"stream":true}""") == 0
    @test_throws "logprobs is not supported with tools + stream" S.gen_spec(JSON.parse("""{"logprobs":true,"tools":[$tool],"stream":true}"""))
end

@testitem "logprobs: the model's probabilities against a reference, ties and limits" begin
    using AnviLLMServer
    const S = AnviLLMServer

    piece(id) = "t$id"
    for V in (12, 1000, 20000)
        logits = Float32.(4 .* sin.((1:V) .^ 2 .* 0.37))
        logits[3] = logits[7] = maximum(logits) + 1 # a tie for the largest
        token = 11
        prob, top = S.pre_sampling_probs(logits, token, 8, piece)
        x = Float64.(logits)
        ref = exp.(x .- maximum(x)) ./ sum(exp.(x .- maximum(x)))
        @test length(top) == min(8, V)
        @test [t.id for t in top[1:2]] == [2, 6] # equal logits: the lower id first (0-based ids)
        order = sortperm(x; rev = true, alg = MergeSort)
        @test [t.id for t in top] == order[1:length(top)] .- 1
        @test all(t -> isapprox(t.prob, ref[t.id + 1]; rtol = 1.0e-5), top)
        @test all(t -> t.text == "t$(t.id)", top)
        @test isapprox(prob, ref[token + 1]; rtol = 1.0e-5)
        @test issorted([t.prob for t in top]; rev = true)
    end
    # More candidates than tokens: all of them. A probability that is not a number is not hidden.
    _, top = S.pre_sampling_probs(Float32[1, 2, 3], 0, 10, piece)
    @test [t.id for t in top] == [2, 1, 0] && sum(t.prob for t in top) ≈ 1
    # The logits are not changed, and a view with other axes works as an array does.
    logits = Float32[3, 1, 2]
    S.pre_sampling_probs(logits, 1, 2, piece)
    @test logits == Float32[3, 1, 2]
    prob, top = S.pre_sampling_probs(view(Float32[9, 3, 1, 2], 2:4), 2, 1, piece)
    @test top[1].id == 0 && prob ≈ exp(2 - 3) / (1 + exp(1 - 3) + exp(2 - 3))
end

@testitem "logprobs: the probabilities after sampling come from the chain's candidates" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer
    const AL = AnviLLM

    piece(id) = "t$id"
    logits = Float32[1, 5, 5, 2, -3, 0]
    # Temperature 0: one candidate with probability 1, as llama-server reports it.
    ch = AL.SamplerChain(SamplingParams(temperature = 0), 6; seed = 1, probs = true)
    token = AL.chain_sample!(ch, logits, Int32[])
    prob, top = S.post_sampling_probs(ch, token, 5, piece)
    @test token == 1 && prob == 1 && [(t.id, t.prob) for t in top] == [(1, 1.0f0)]
    # Top-k 3 of the default chain: the three largest, renormalized, most probable first (ties in chain order).
    p = SamplingParams(temperature = 1, top_k = 3, top_p = 1, min_p = 0)
    ch = AL.SamplerChain(p, 6; seed = 1, probs = true)
    token = AL.chain_sample!(ch, logits, Int32[])
    prob, top = S.post_sampling_probs(ch, token, 10, piece)
    z = 2 + exp(-3)
    @test [t.id for t in top] == [1, 2, 3] && [t.prob for t in top] ≈ [1 / z, 1 / z, exp(-3) / z]
    @test prob ≈ top[findfirst(t -> t.id == token, top)].prob
    @test length(last(S.post_sampling_probs(ch, token, 2, piece))) == 2
    # A token that is not among the candidates has probability 1; zero-probability candidates are left out.
    @test first(S.post_sampling_probs(ch, 5, 10, piece)) == 1
    p = SamplingParams(temperature = 1, top_k = 0, top_p = 1, min_p = 0.5)
    ch = AL.SamplerChain(p, 6; seed = 1, probs = true)
    AL.chain_sample!(ch, logits, Int32[])
    @test all(t -> t.prob > 0, last(S.post_sampling_probs(ch, 1, 10, piece)))
end

@testitem "logprobs: JSON as llama-server writes it" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    top = [S.TokenProb(5, "é", 0.5f0), S.TokenProb(6, "\xe2\x82", 0.25f0), S.TokenProb(7, "", 0.0f0)]
    entry = S.TokenProbs(5, "é", 0.5f0, top)
    j = S.probs_json([entry], false)
    @test collect(keys(j)) == ["content"]
    e = j["content"][1]
    @test collect(keys(e)) == ["id", "token", "bytes", "logprob", "top_logprobs"]
    @test e["id"] == 5 && e["token"] == "é" && e["bytes"] == [0xc3, 0xa9] && e["logprob"] ≈ log(0.5)
    t = e["top_logprobs"]
    @test collect(keys(t[1])) == ["id", "token", "bytes", "logprob"]
    # A character cut off at the end is left out of the text but not of the bytes; JSON has no -Inf.
    @test t[2]["token"] == "" && t[2]["bytes"] == [0xe2, 0x82]
    @test t[3]["logprob"] == -Float64(floatmax(Float32)) && t[3]["bytes"] == []
    @test JSON.parse(JSON.json(j))["content"][1]["top_logprobs"][3]["logprob"] == t[3]["logprob"]
    p = S.probs_json([entry], true)["content"][1]
    @test collect(keys(p)) == ["id", "token", "bytes", "prob", "top_probs"] && p["prob"] == 0.5 && p["top_probs"][2]["prob"] == 0.25
    @test S.utf8_prefix_length("ab\xf0\x9f\x98") == 2 && S.utf8_prefix_length("ab\xf0\x9f\x98\x80") == 6 && S.utf8_prefix_length("") == 0

    reply = S.ParsedReply("", "Hi", S.ToolCall[])
    r = S.chat_response("id", "m", reply, String[], :stop, 1, 1; logprobs = j)
    @test r["choices"][1]["logprobs"] === j
    @test !haskey(S.chat_response("id", "m", reply, String[], :stop, 1, 1)["choices"][1], "logprobs")
    c = S.chunk_json("id", "m", S.ReplyDelta("", "Hi", []); logprobs = j)
    @test c["choices"][1]["logprobs"] === j && !haskey(S.chunk_json("id", "m", S.ReplyDelta("", "Hi", []))["choices"][1], "logprobs")
end

@testmodule ProbsEngine begin
    using AnviLLMServer
    const S = AnviLLMServer

    # A stand-in engine that generates `script`, a vector of `(piece, released)` per token: `released` is the text the
    # reply gains with the token (empty for a held-back or unfinished piece).
    struct Scripted
        alias::String
        defaults::Dict{String, Any}
        script::Vector{Tuple{String, String}}
    end
    Scripted(script) = Scripted("m", Dict{String, Any}(), script)

    entry(i, text) = S.TokenProbs(100 + i, text, 0.5f0, [S.TokenProb(100 + i, text, 0.5f0), S.TokenProb(200 + i, "x", 0.25f0)])

    function S.complete(e::Scripted, body, spec; on_start = identity, on_reply = identity, on_token = identity)
        on_start(3)
        text, entries = "", S.TokenProbs[]
        for (i, (_, released)) in enumerate(e.script)
            t = entry(i, released)
            push!(entries, t)
            spec.n_probs > 0 && on_token(t)
            if !isempty(released)
                text *= released
                on_reply(S.parse_reply(S.PlainReply(), "", text, spec.tools, true))
            end
        end
        reply = S.parse_reply(S.PlainReply(), "", text, spec.tools, false)
        return S.Completion(reply, :stop, nothing, 3, length(e.script), 3, spec.n_probs > 0 ? entries : S.TokenProbs[])
    end

    mutable struct Recorder
        status::Int
        body::Any
        events::Vector{String}
    end
    Recorder() = Recorder(0, nothing, String[])
    S.send_json!(r::Recorder, status, data) = (r.status = status; r.body = data; nothing)
    S.start_sse!(r::Recorder) = nothing
    S.sse!(r::Recorder, text::AbstractString) = (isempty(text) || push!(r.events, text); nothing)
end

@testitem "logprobs: replies and streams carry each token's probabilities" setup = [ProbsEngine] begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    using .ProbsEngine: Scripted, Recorder

    engine = Scripted([("Hel", "Hel"), ("l", ""), ("o", "lo"), ("!", "!")])
    ask(extra) = (r = Recorder(); S.chat_completions(engine, r, JSON.parse("""{"messages":[{"role":"user","content":"hi"}],$extra}""")); r)

    # Whole: every token, in the choice's `logprobs`; nothing without the request.
    r = ask(""" "logprobs":true,"top_logprobs":2 """)
    content = r.body["choices"][1]["logprobs"]["content"]
    @test [e["id"] for e in content] == [101, 102, 103, 104] && [e["token"] for e in content] == ["Hel", "", "lo", "!"]
    @test all(e -> length(e["top_logprobs"]) == 2, content)
    @test !haskey(ask(""" "max_tokens":3 """).body["choices"][1], "logprobs")

    # Streamed: a chunk with text has the probabilities of the token that produced it, and one without has none, so the
    # held-back token's are not sent.
    r = ask(""" "logprobs":true,"top_logprobs":2,"stream":true """)
    chunks = [JSON.parse(m[1]) for m in eachmatch(r"data: (\{.*\})\n\n", join(r.events))]
    withtext = [c for c in chunks if haskey(c["choices"][1]["delta"], "content") && !isnothing(c["choices"][1]["delta"]["content"])]
    @test [c["choices"][1]["delta"]["content"] for c in withtext] == ["Hel", "lo", "!"]
    @test [[e["id"] for e in c["choices"][1]["logprobs"]["content"]] for c in withtext] == [[101], [103], [104]]
    others = [c for c in chunks if !(c in withtext)]
    @test !isempty(others) && all(c -> !haskey(c["choices"][1], "logprobs"), others)
    @test all(c -> length(c["choices"][1]["logprobs"]["content"][1]["top_logprobs"]) == 2, withtext)
    # After sampling: `prob` and `top_probs`.
    r = ask(""" "logprobs":true,"top_logprobs":2,"post_sampling_probs":true """)
    e = r.body["choices"][1]["logprobs"]["content"][1]
    @test e["prob"] == 0.5 && length(e["top_probs"]) == 2 && !haskey(e, "logprob")
end
