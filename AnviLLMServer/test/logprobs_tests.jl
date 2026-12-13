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

    # A stand-in engine that generates the tokens of `script`, each the bytes of its text, with the reply's text
    # split among them as `Engine` splits it; the reply ends with an end-of-generation token when `eog`, else at the
    # token limit. Token `i` has the id `100 + i`.
    struct Scripted
        alias::String
        defaults::Dict{String, Any}
        script::Vector{Vector{UInt8}}
        eog::Bool
    end
    Scripted(script; eog = false) = Scripted("m", Dict{String, Any}(), [Vector{UInt8}(codeunits(s)) for s in script], eog)

    entry(i, text) = S.TokenProbs(100 + i, text, 0.5f0, [S.TokenProb(100 + i, text, 0.5f0), S.TokenProb(200 + i, "x", 0.25f0)])

    function S.complete(e::Scripted, body, spec; on_start = identity, on_prefill = identity, on_reply = identity, on_token = identity, on_chunk = identity)
        on_start(3)
        tt = S.TokenText(spec.stops)
        text, entries = "", S.TokenProbs[]
        record!(i, sent) = spec.n_probs > 0 && (t = entry(i, sent); push!(entries, t); on_token(t))
        for (i, bytes) in enumerate(e.script)
            released, complete = S.release_token!(tt, bytes)
            complete && record!(i, released)
            if !isempty(released)
                text *= released
                on_reply(S.parse_reply(S.PlainReply(), "", text, spec.tools, true))
            end
            isnothing(tt.stopper.hit) || break
        end
        eog = e.eog && isnothing(tt.stopper.hit)
        eog && S.at_boundary(tt) && record!(length(e.script) + 1, "")
        text *= S.finish_text!(tt, entries, eog ? 100 + length(e.script) + 1 : nothing)
        reply = S.parse_reply(S.PlainReply(), "", text, spec.tools, false)
        return S.Completion(reply, eog || !isnothing(tt.stopper.hit) ? :stop : :length, tt.stopper.hit, 3, length(e.script), 3, entries)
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

@testitem "logprobs: a token's text is what the reply gains with it, as llama-server splits it" begin
    using AnviLLMServer
    const S = AnviLLMServer

    release(t, s) = S.release_token!(t, Vector{UInt8}(codeunits(s)))
    # A token that ends inside a character releases nothing; the one that completes it releases the text since the last release.
    t = S.TokenText(String[])
    @test release(t, "ab\xe2") == ("", false) && !S.at_boundary(t)
    @test release(t, "\x82\xac") == ("ab€", true) && S.at_boundary(t)
    @test release(t, "c") == ("c", true)
    # The stop filter sees the carried text too.
    t = S.TokenText(["b€"])
    @test release(t, "ab\xe2") == ("", false)
    @test release(t, "\x82\xac") == ("a", true) && t.stopper.hit == "b€"

    # Held text at the end: with the end-of-generation token it belongs to that token's entry, after a limit to none.
    function ending(eog)
        t = S.TokenText(["primary colors are blue"])
        @test release(t, "The ") == ("The ", true) && release(t, "primary colors") == ("", true)
        entries = [S.TokenProbs(1, "The ", 0.5f0, S.TokenProb[]), S.TokenProbs(2, "", 0.5f0, S.TokenProb[])]
        return S.finish_text!(t, entries, eog ? 2 : nothing), entries
    end
    rest, entries = ending(false)
    @test rest == "primary colors" && [e.text for e in entries] == ["The ", ""]
    rest, entries = ending(true)
    @test rest == "primary colors" && [e.text for e in entries] == ["The ", "primary colors"]
    # A stop string drops the held text.
    t = S.TokenText(["ab"])
    release(t, "xa")
    release(t, "b")
    @test S.finish_text!(t, S.TokenProbs[], nothing) == "" && t.stopper.hit == "ab"
    # An unfinished character at the end becomes U+FFFD in the reply and in no entry.
    t = S.TokenText(String[])
    release(t, "a\xe2")
    @test S.finish_text!(t, S.TokenProbs[], nothing) == "a�"

    # Candidates beyond the vocabulary (the logits can be longer) have no text rather than an error.
    @test S.token_piece(i -> "t$i", 4, 3) == "t3" && S.token_piece(i -> error("no piece"), 4, 4) == ""
end

@testitem "logprobs: replies and streams carry each token's probabilities" setup = [ProbsEngine] begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    using .ProbsEngine: Scripted, Recorder

    ask(engine, extra) = (r = Recorder(); S.chat_completions(engine, r, JSON.parse("""{"messages":[{"role":"user","content":"hi"}],$extra}""")); r)
    chunks(r) = [JSON.parse(m[1]) for m in eachmatch(r"data: (\{.*\})\n\n", join(r.events))]
    delta(c) = c["choices"][1]["delta"]
    ids(c) = haskey(c["choices"][1], "logprobs") ? [e["id"] for e in c["choices"][1]["logprobs"]["content"]] : nothing
    asked = """ "logprobs":true,"top_logprobs":2 """

    # Whole: every token, in the choice's `logprobs`; nothing without the request.
    engine = Scripted(["Hel", "l", "o", "!"])
    r = ask(engine, asked)
    content = r.body["choices"][1]["logprobs"]["content"]
    @test [e["id"] for e in content] == [101, 102, 103, 104] && [e["token"] for e in content] == ["Hel", "l", "o", "!"]
    @test all(e -> length(e["top_logprobs"]) == 2, content)
    @test !haskey(ask(engine, """ "max_tokens":3 """).body["choices"][1], "logprobs")
    r = ask(engine, """ "logprobs":true,"top_logprobs":2,"post_sampling_probs":true """)
    e = r.body["choices"][1]["logprobs"]["content"][1]
    @test e["prob"] == 0.5 && length(e["top_probs"]) == 2 && !haskey(e, "logprob")

    # Streamed: a token's entry is on the chunk its text causes and on no other.
    cs = chunks(ask(engine, asked * ",\"stream\":true"))
    @test delta(cs[1]) == Dict("role" => "assistant", "content" => nothing) && isnothing(ids(cs[1]))
    @test [(get(delta(c), "content", nothing), ids(c)) for c in cs[2:(end - 1)]] == [("Hel", [101]), ("l", [102]), ("o", [103]), ("!", [104])]
    @test isempty(delta(cs[end])) && isnothing(ids(cs[end]))

    # A character split over two tokens: one chunk and one entry, with the bytes of both.
    cs = chunks(ask(Scripted(["ab\xe2", "\x82\xac"]), asked * ",\"stream\":true"))
    text = [c for c in cs[2:(end - 1)]]
    @test length(text) == 1 && delta(text[1])["content"] == "ab€" && ids(text[1]) == [102]
    @test text[1]["choices"][1]["logprobs"]["content"][1]["bytes"] == [97, 98, 226, 130, 172]
    content = ask(Scripted(["ab\xe2", "\x82\xac"]), asked).body["choices"][1]["logprobs"]["content"]
    @test [(e["id"], e["token"]) for e in content] == [(102, "ab€")]

    # A first token without text puts its entry on the role chunk; a later one without text loses it.
    cs = chunks(ask(Scripted(["", "Hi", "", "!"]), asked * ",\"stream\":true"))
    @test ids(cs[1]) == [101] && delta(cs[1])["role"] == "assistant"
    @test [(get(delta(c), "content", nothing), ids(c)) for c in cs[2:(end - 1)]] == [("Hi", [102]), ("!", [104])]
    # A first token with text leaves the role chunk bare.
    cs = chunks(ask(Scripted(["Hi", "!"]), asked * ",\"stream\":true"))
    @test isnothing(ids(cs[1])) && ids(cs[2]) == [101]
    # Without probabilities the role chunk comes first as always.
    cs = chunks(ask(Scripted(["Hi"]), """ "stream":true """))
    @test delta(cs[1])["role"] == "assistant" && all(c -> isnothing(ids(c)), cs)

    # Text held for a stop string when a limit ends the reply is in the content but in no entry, and no chunk carries the
    # last token's entry; with the end-of-generation token the held text goes with that token's entry.
    stop = asked * ",\"stop\":[\"primary colors are blue\"]"
    limited = Scripted(["The ", "primary colors"])
    content = ask(limited, stop).body
    @test content["choices"][1]["message"]["content"] == "The primary colors"
    @test [e["token"] for e in content["choices"][1]["logprobs"]["content"]] == ["The ", ""]
    cs = chunks(ask(limited, stop * ",\"stream\":true"))
    @test [(get(delta(c), "content", nothing), ids(c)) for c in cs[2:(end - 1)]] == [("The ", [101]), ("primary colors", nothing)]
    ended = Scripted(["The ", "primary colors"]; eog = true)
    @test [e["token"] for e in ask(ended, stop).body["choices"][1]["logprobs"]["content"]] == ["The ", "", "primary colors"]
    cs = chunks(ask(ended, stop * ",\"stream\":true"))
    @test [(get(delta(c), "content", nothing), ids(c)) for c in cs[2:(end - 1)]] == [("The ", [101]), ("primary colors", [103])]
    # A stop string ends the reply: its text is not sent.
    cs = chunks(ask(Scripted(["The ", "primary", " colors"]), asked * ",\"stop\":[\"primary\"],\"stream\":true"))
    @test [(get(delta(c), "content", nothing), ids(c)) for c in cs[2:(end - 1)]] == [("The ", [101])]
end

@testitem "logprobs: probabilities after sampling against a Float64 reference" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer
    const AL = AnviLLM

    # llama.cpp's chain: top-k keeps the k largest, top-p the smallest set whose probabilities reach p (softmax of the
    # kept logits), then the temperature and the last softmax.
    function reference(logits, k, p, temperature)
        order = sortperm(logits; rev = true, alg = MergeSort)[1:k]
        x = Float64.(logits[order])
        probs = exp.(x .- maximum(x)) ./ sum(exp.(x .- maximum(x)))
        keep = something(findfirst(>=(p), cumsum(probs)), k)
        x = x[1:keep] ./ temperature
        return order[1:keep] .- 1, exp.(x .- maximum(x)) ./ sum(exp.(x .- maximum(x)))
    end
    logits = Float32[2.0, 4.0, 3.5, -1.0, 3.9, 0.5, 3.0, 1.0]
    for (k, p, temperature) in ((5, 0.8, 0.7), (3, 1.0, 1.3), (8, 0.5, 1.0), (2, 0.99, 0.2))
        params = SamplingParams(; temperature = Float32(temperature), top_k = k, top_p = Float32(p), min_p = 0.0f0)
        ch = AL.SamplerChain(params, length(logits); seed = 7, probs = true)
        token = AL.chain_sample!(ch, logits, Int32[])
        prob, top = S.post_sampling_probs(ch, token, 100, id -> "t$id")
        want_ids, want = reference(logits, k, p, temperature)
        @test [t.id for t in top] == want_ids
        @test all(i -> isapprox(top[i].prob, want[i]; rtol = 1.0e-5), eachindex(want))
        @test sum(t.prob for t in top) ≈ 1 atol = 1.0e-6
        @test isapprox(prob, want[findfirst(==(token), want_ids)]; rtol = 1.0e-5)
        # Asked for fewer, the first are the most probable.
        @test [t.id for t in last(S.post_sampling_probs(ch, token, 2, id -> "t$id"))] == want_ids[1:min(2, end)]
    end
end

@testitem "logprobs: the model's probabilities ignore the logit bias and the penalties" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer
    const AL = AnviLLM

    logits = Float32[1.0, 4.0, 3.0, 0.0, 2.0, 3.5]
    x = Float64.(logits)
    ref = exp.(x .- maximum(x)) ./ sum(exp.(x .- maximum(x)))
    # The token with the largest logit is biased out and the second largest penalized: the draw is another token.
    params = SamplingParams(temperature = 0, logit_bias = [Int32(1) => -Inf32], repeat_penalty = 3.0f0, penalty_last_n = 8)
    ch = AL.SamplerChain(params, 6; seed = 1)
    raw = copy(logits)
    token = AL.chain_sample!(ch, logits, Int32[5])
    @test token == 2
    prob, top = S.draw_probs((; host = ch), raw, token, 3, 6, id -> "t$id")
    @test [t.id for t in top] == [1, 5, 2]
    @test top[1].prob ≈ ref[2] rtol = 1.0e-5
    @test isapprox(prob, ref[3]; rtol = 1.0e-5)
    @test all(t -> isapprox(t.prob, ref[t.id + 1]; rtol = 1.0e-5), top)
    # The logits the vocabulary does not cover are not part of the distribution.
    padded = Float32[1.0, 4.0, 3.0, 100.0]
    prob, top = S.draw_probs(nothing, padded, 2, 2, 3, id -> "t$id")
    @test [t.id for t in top] == [1, 2] && isapprox(prob, exp(3 - 4) / (1 + exp(-1) + exp(-3)); rtol = 1.0e-5)
end
