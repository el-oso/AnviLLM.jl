@testmodule BudgetSetup begin
    using AnviLLMServer
    const S = AnviLLMServer
    export S, one_gate, forced_masks

    # The one-token masks and device slots of a gate that forces `forced`, over `nvocab` tokens.
    function forced_masks(forced, nvocab)
        nw = S.nwords(nvocab)
        return S.MaskPool(zeros(UInt32, 1), nw), [S.one_token_mask(t, nw) for t in forced]
    end

    function one_gate(budget; start = Int32(1), ends = [[Int32(2)]], forced = Int32[2], whole = _ -> true, nvocab = 100)
        pool, masks = forced_masks(forced, nvocab)
        return S.ReasoningGate(S.TokenMatcher([[start]]), S.TokenMatcher(ends); budget, forced, whole, pool, masks)
    end
end

@testitem "a reasoning budget counts the block's tokens and forces its end" setup = [BudgetSetup] begin
    START, END, MSG, EOG = Int32(1), Int32(2), Int32(3), Int32(4)
    feed!(g, tokens...) = [S.gate_accept!(g, t) for t in tokens]

    # Tokens before the block are free; the budget counts from the start tag.
    g = one_gate(3)
    feed!(g, 10, 11)
    @test g.state === :idle && S.watching(g)
    feed!(g, START)
    @test g.state === :counting && !S.watching(g) && g.remaining == 3
    feed!(g, 10, 11)
    @test g.state === :counting && g.remaining == 1
    feed!(g, 12)
    @test S.forcing(g) && S.forced_token(g) == END && g.forced_at == 6
    # The forced end tag closes the block and is reported, for a grammar to replay.
    @test S.gate_accept!(g, END) == [END]
    @test g.state === :done && S.watching(g)

    # A block that ends by itself within the budget costs nothing; the end tag is not counted.
    g = one_gate(2)
    feed!(g, START, 10)
    @test S.gate_accept!(g, END) == [END] && g.state === :done
    @test all(isnothing, feed!(g, 10, 11, 12)) && g.state === :done && g.forced_at == -1

    # The message comes before the end tag, one forced token at a time.
    g = one_gate(1; forced = Int32[MSG, END])
    feed!(g, START, 10)
    @test S.forcing(g) && S.forced_token(g) == MSG
    @test isnothing(S.gate_accept!(g, MSG))
    @test S.forcing(g) && S.forced_token(g) == END
    @test S.gate_accept!(g, END) == [END] && g.state === :done

    # A budget of 0 forces as soon as the block opens.
    g = one_gate(0)
    feed!(g, START)
    @test S.forcing(g)
    # The end tag already in the prompt (an empty block) ends the forcing at once.
    @test S.gate_accept!(g, END) == [END] && g.state === :done

    # A budget spent in the middle of a character waits for the character to end.
    g = one_gate(2; whole = t -> t != 20)
    feed!(g, START, 10, 20)
    @test g.state === :utf8 && !S.forcing(g)
    feed!(g, 21)
    @test S.forcing(g)
    # A block that closes while the character is unfinished is done.
    g = one_gate(1; whole = t -> t != 20)
    feed!(g, START, 20)
    @test g.state === :utf8
    @test S.gate_accept!(g, END) == [END] && g.state === :done

    # Forced tokens that never match an end tag end the forcing when they run out.
    g = one_gate(1; forced = Int32[MSG, MSG])
    feed!(g, START, 10)
    @test isnothing(S.gate_accept!(g, MSG)) && S.forcing(g)
    @test isnothing(S.gate_accept!(g, MSG)) && g.state === :done

    # A second block gets a fresh budget.
    g = one_gate(1)
    feed!(g, START, 10, END)
    @test g.state === :done
    feed!(g, START)
    @test g.state === :counting && g.remaining == 1
    feed!(g, 10)
    @test S.forcing(g)

    # Several end tags: the longest sequence that ends at the latest token closes the block, and the replay is that one.
    g = one_gate(5; ends = [[END], [END, EOG]])
    feed!(g, START, 10)
    @test S.gate_accept!(g, END) == [END]
    g = one_gate(5; ends = [[10, END], [END]])
    feed!(g, START)
    @test isnothing(S.gate_accept!(g, 10))
    @test S.gate_accept!(g, END) == [10, END]

    # No limit: the block is never forced.
    g = one_gate(typemax(Int))
    feed!(g, START)
    foreach(_ -> S.gate_accept!(g, 10), 1:1000)
    @test g.state === :counting && !S.limited(g)

    @test S.utf8_complete(UInt8[]) && S.utf8_complete(codeunits("ab")) && S.utf8_complete(codeunits("é")) && S.utf8_complete(codeunits("日"))
    @test !S.utf8_complete(codeunits("日")[1:2]) && !S.utf8_complete(codeunits("é")[1:1]) && !S.utf8_complete(codeunits("😀")[1:3])
    @test S.utf8_complete(UInt8[0xa9, 0x41])
end

@testitem "a budget constraint forces the end of the reasoning through the decoder's interface" setup = [BudgetSetup] begin
    const A = AnviLLMServer.AnviLLM

    START, END, MSG = Int32(70), Int32(71), Int32(3)
    nvocab = 100
    nw = S.nwords(nvocab)
    # A tokenizer is only asked whether a token ends generation.
    tok = (; eog = Int32(99))
    A.is_eog(t::typeof(tok), id) = id == t.eog
    bit(words, offset, id) = (words[offset + (id >> 5) + 1] >> (id & 31)) & 1
    function budget(n, forced)
        g = one_gate(n; start = START, ends = [[END]], forced, nvocab)
        return S.BudgetConstraint(g, tok, S.ConstraintStats()), g
    end

    c, g = budget(2, Int32[MSG, END])
    # Outside a forcing the constraint does not restrict and the sampled token stands.
    @test !A.constrained_now(c)
    @test S.constrain!(c, nothing, nothing, 10) == 10
    @test S.constrain!(c, nothing, nothing, START) == START
    @test S.constrain!(c, nothing, nothing, 11) == 11
    @test !A.constrained_now(c)
    @test S.constrain!(c, nothing, nothing, 12) == 12
    # The budget is spent: the message token is the only one allowed, whatever the sampler drew.
    @test A.constrained_now(c)
    @test A.token_allowed(c, MSG) && !A.token_allowed(c, 5) && !A.token_allowed(c, END)
    words, offset, allowed = A.token_mask(c)
    @test allowed == 1 && words === g.pool.words
    @test sum(count_ones, view(words, (offset + 1):(offset + nw))) == 1 && bit(words, offset, MSG) == 1
    @test S.constrain!(c, nothing, nothing, 42) == MSG
    # Then the end tag; the mask follows the forced token.
    @test A.constrained_now(c) && A.token_allowed(c, END)
    words, offset, _ = A.token_mask(c)
    @test sum(count_ones, view(words, (offset + 1):(offset + nw))) == 1 && bit(words, offset, END) == 1
    @test S.constrain!(c, nothing, nothing, 43) == END
    @test !A.constrained_now(c) && g.state === :done
    @test S.constrain!(c, nothing, nothing, 44) == 44
    @test S.constraint_stats(c).tokens == 7
    @test S.budget_summary(c) == "reasoning budget 2: forced 2 tokens after 4 tokens"

    # The speculative decoder hands tokens over with take_token!, which moves the gate on the same way.
    c, g = budget(1, Int32[END])
    @test !A.take_token!(c, START) && !A.constrained_now(c) # a budget of 1 is spent by the next token
    @test !A.take_token!(c, 10) && A.constrained_now(c) && A.token_allowed(c, END)
    @test !A.take_token!(c, END) && !A.constrained_now(c)
    @test A.take_token!(c, tok.eog)

    # A budget that is never reached says so; a request without a limit has nothing to report.
    c, g = budget(5, Int32[END])
    S.constrain!(c, nothing, nothing, START)
    @test S.budget_summary(c) == "reasoning budget 5: not reached"
    @test isnothing(S.budget_summary(S.BudgetConstraint(one_gate(typemax(Int)), tok, S.ConstraintStats())))
    @test isnothing(S.budget_summary(nothing))
end

@testitem "a reasoning budget forces the end tag of a block a lazy tool grammar does not watch" setup = [BudgetSetup] begin
    const A = AnviLLMServer.AnviLLM

    WORDS = ["<tool_call>", "<think>", "</think>", "<eos>"]
    piece(id) = id < 256 ? UInt8[id] : collect(codeunits(WORDS[id - 255]))
    nvocab = 256 + length(WORDS)
    trie = S.TokenTrie(piece, Bool[i == nvocab for i in 1:nvocab], nvocab + 3)
    tid(w) = 255 + findfirst(==(w), WORDS)
    text = "root ::= call\ncall ::= \"<tool_call>\" \"{\" [a-z]+ \"}\"\n"
    function tool(budget)
        gr = S.Grammar(S.parse_gbnf(text; token_id = _ -> nothing))
        pool = S.MaskPool(zeros(UInt32, 1), S.nwords(nvocab + 3))
        inner = S.ActiveConstraint(gr, trie, pool, S.ConstraintStats(), gr.initial)
        end_tag = Int32(tid("</think>"))
        forced = Int32[UInt8('x'), end_tag]
        g = S.ReasoningGate(
            S.TokenMatcher([[Int32(tid("<think>"))]]), S.TokenMatcher([[end_tag], [Int32(tid("<tool_call>"))]]);
            budget, forced, pool, masks = [S.one_token_mask(t, S.nwords(nvocab + 3)) for t in forced]
        )
        S.gate_accept!(g, tid("<think>")) # in the generation prompt
        c = S.ToolConstraint(inner, true, Int32[tid("<tool_call>")], Pair{Symbol, Any}[], g, UInt8[], Tuple{Int32, Int, Int}[])
        return c, g
    end
    bit(words, offset, id) = (words[offset + (id >> 5) + 1] >> (id & 31)) & 1

    c, g = tool(2)
    @test !A.constrained_now(c)
    @test S.constrain!(c, nothing, nothing, UInt8('a')) == UInt8('a')
    @test S.constrain!(c, nothing, nothing, UInt8('b')) == UInt8('b')
    # The budget is spent: the grammar still waits, and the decoder is held to the forced tokens.
    @test c.awaiting && A.constrained_now(c)
    @test A.token_allowed(c, UInt8('x')) && !A.token_allowed(c, UInt8('a'))
    words, offset, allowed = A.token_mask(c)
    @test allowed == 1 && bit(words, offset, UInt8('x')) == 1 && sum(count_ones, view(words, (offset + 1):(offset + S.nwords(nvocab + 3)))) == 1
    @test S.constrain!(c, nothing, nothing, UInt8('q')) == UInt8('x')
    @test S.constrain!(c, nothing, nothing, UInt8('q')) == tid("</think>")
    @test g.state === :done && c.awaiting && !A.constrained_now(c)
    # The reasoning is over; a tool call now starts the grammar.
    for t in [tid("<tool_call>"), UInt8('{'), UInt8('a'), UInt8('}')]
        S.constrain!(c, nothing, nothing, t)
    end
    @test !c.awaiting && S.accepting(c.inner.grammar, c.inner.state)

    # The speculative decoder's calls reach the same state.
    c, g = tool(1)
    @test !A.take_token!(c, UInt8('a')) && A.constrained_now(c)
    @test !A.take_token!(c, UInt8('x')) && A.token_allowed(c, tid("</think>"))
    @test !A.take_token!(c, tid("</think>")) && g.state === :done && !A.constrained_now(c)

    # Without a finite budget nothing is forced.
    c, g = tool(typemax(Int))
    foreach(_ -> S.constrain!(c, nothing, nothing, UInt8('a')), 1:100)
    @test !A.constrained_now(c) && g.state === :counting

    # A tool call that starts inside the block closes it (Gemma's `<|tool_call>` is such an end tag) and starts the grammar.
    c, g = tool(100)
    foreach(t -> S.constrain!(c, nothing, nothing, t), [UInt8('a'), tid("<tool_call>")])
    @test g.state === :done && !c.awaiting
    foreach(t -> S.constrain!(c, nothing, nothing, t), [UInt8('{'), UInt8('a'), UInt8('}')])
    @test S.accepting(c.inner.grammar, c.inner.state)
end

@testitem "a reasoning budget under a grammar that covers the whole reply" setup = [BudgetSetup] begin
    const A = AnviLLMServer.AnviLLM

    WORDS = ["<think>", "</think>", "<eos>"]
    piece(id) = id < 256 ? UInt8[id] : collect(codeunits(WORDS[id - 255]))
    nvocab = 256 + length(WORDS)
    nlogits = nvocab + 3
    trie = S.TokenTrie(piece, Bool[i == nvocab for i in 1:nvocab], nlogits)
    tid(w) = 255 + findfirst(==(w), WORDS)
    # The grammar of a reply whose reasoning is open: free text, the end tag, then the answer.
    reasoning_then_answer = "root ::= [a-z ]* \"</think>\" \"{\" \"}\"\n"
    refusing = "root ::= \"{\" \"}\"\n"
    function active(grammar_text, budget)
        gr = S.Grammar(S.parse_gbnf(grammar_text; token_id = _ -> nothing))
        pool = S.MaskPool(zeros(UInt32, 1), S.nwords(nlogits))
        end_tag = Int32(tid("</think>"))
        forced = Int32[UInt8('o'), UInt8('k'), end_tag]
        g = S.ReasoningGate(
            S.TokenMatcher([[Int32(tid("<think>"))]]), S.TokenMatcher([[end_tag]]);
            budget, forced, pool, masks = [S.one_token_mask(t, S.nwords(nlogits)) for t in forced]
        )
        S.gate_accept!(g, tid("<think>"))
        return S.ActiveConstraint(gr, trie, pool, S.ConstraintStats(), gr.initial, g)
    end

    c = active(reasoning_then_answer, 2)
    @test S.constrain!(c, nothing, nothing, UInt8('a')) == UInt8('a')
    @test A.constrained_now(c)
    @test S.constrain!(c, nothing, nothing, UInt8('b')) == UInt8('b')
    # The forced tokens replace the draws, and the grammar accepts them as the reply.
    @test A.token_allowed(c, UInt8('o')) && !A.token_allowed(c, UInt8('b'))
    words, offset, allowed = A.token_mask(c)
    @test allowed == 1 && sum(count_ones, view(words, (offset + 1):(offset + S.nwords(nlogits)))) == 1
    @test S.constrain!(c, nothing, nothing, UInt8('z')) == UInt8('o')
    @test A.take_token!(c, UInt8('k')) == false
    @test A.token_allowed(c, tid("</think>"))
    @test A.take_token!(c, tid("</think>")) == false
    @test c.gate.state === :done
    # Then the grammar goes on with the answer.
    foreach(t -> S.constrain!(c, nothing, nothing, t), [UInt8('{'), UInt8('}')])
    @test S.accepting(c.grammar, c.state)

    # A grammar that does not allow the forced tokens is an error, not a reply that breaks it.
    c = active(refusing, 0)
    @test_throws "does not allow the end of the reasoning" S.constrain!(c, nothing, nothing, UInt8('{'))
    c = active(refusing, 0)
    @test_throws "does not allow the end of the reasoning" A.take_token!(c, UInt8('o'))
end

@testitem "reasoning budget: request fields, flags and override files" setup = [BudgetSetup] begin
    import TOML

    f = S.reasoning_budget_fields
    @test f(Dict()) == (-1, "")
    @test f(Dict("reasoning_budget_tokens" => 128)) == (128, "")
    @test f(Dict("thinking_budget_tokens" => 0, "reasoning_budget_message" => "Out of time.")) == (0, "Out of time.")
    # The first of the two names wins, as in llama-server.
    @test f(Dict("reasoning_budget_tokens" => 5, "thinking_budget_tokens" => 7))[1] == 5
    # -1 (or null) means the server's setting; a client cannot name the server's settings.
    server = (64, "Wrap up.")
    @test f(Dict("reasoning_budget_tokens" => -1), server) == (64, "Wrap up.")
    @test f(Dict("reasoning_budget_tokens" => nothing), server) == (64, "Wrap up.")
    @test f(Dict("reasoning_budget_tokens" => 0, "reasoning_budget_message" => ""), server) == (0, "")
    @test f(Dict(S.SERVER_BUDGET_KEY => 3, "server_reasoning_budget_message" => "x")) == (-1, "")
    @test_throws "'reasoning_budget_tokens' must be between -1" f(Dict("reasoning_budget_tokens" => -2))
    @test_throws "'thinking_budget_tokens' must be a number" f(Dict("thinking_budget_tokens" => "many"))
    @test_throws "'reasoning_budget_message' must be a string" f(Dict("reasoning_budget_message" => 3))

    # The server's setting reaches the request through the engine's defaults, not the body.
    e = (; defaults = Dict{String, Any}(S.SERVER_BUDGET_KEY => 32, S.SERVER_BUDGET_MESSAGE_KEY => "stop"))
    @test S.server_reasoning_budget(e) == (-1, "") # only an `Engine` has them
    d = Dict{String, Any}()
    S.reasoning_budget_defaults!(d, -1, "")
    @test isempty(d)
    S.reasoning_budget_defaults!(d, 32, "stop")
    @test d == e.defaults
    # A model's own setting stays.
    d = Dict{String, Any}(S.SERVER_BUDGET_KEY => 8)
    S.reasoning_budget_defaults!(d, 32, "")
    @test d[S.SERVER_BUDGET_KEY] == 8
    @test_throws "between -1 and 2147483647" S.reasoning_budget_defaults!(Dict{String, Any}(), -2, "")
    @test_throws "between -1 and 2147483647" S.reasoning_budget_defaults!(Dict{String, Any}(), 2^31, "")

    _, o = S.parse_serve_args(["m.gguf", "--reasoning-budget", "512", "--reasoning-budget-message=Time is up."])
    @test o[:reasoning_budget] == 512 && o[:reasoning_budget_message] == "Time is up."
    _, o = S.parse_serve_args(["--models-dir", "d", "--reasoning-budget", "-1"])
    @test o[:reasoning_budget] == -1
    @test_throws "needs an integer from -1 to 2147483647" S.parse_serve_args(["m.gguf", "--reasoning-budget", "-2"])
    @test_throws "needs an integer from -1 to 2147483647" S.parse_serve_args(["m.gguf", "--reasoning-budget", "lots"])
    @test_throws "needs an integer from -1 to 2147483647" S.parse_serve_args(["m.gguf", "--reasoning-budget", "2147483648"])

    mktempdir() do dir
        file = joinpath(dir, "m.anvillm.toml")
        put(d) = open(io -> TOML.print(io, d), file, "w")
        put(Dict("reasoning_budget" => 0, "reasoning_budget_message" => "Enough."))
        @test S.read_override(file) == Dict("reasoning_budget" => 0, "reasoning_budget_message" => "Enough.")
        put(Dict("reasoning_budget" => -1))
        @test S.read_override(file) == Dict("reasoning_budget" => -1)
        put(Dict("reasoning_budget" => -2))
        @test_throws "reasoning_budget must be an integer of at least -1" S.read_override(file)
        put(Dict("reasoning_budget" => "lots"))
        @test_throws "reasoning_budget must be an integer" S.read_override(file)
        put(Dict("reasoning_budget_message" => 3))
        @test_throws "reasoning_budget_message must be a string" S.read_override(file)
    end
end

@testitem "an Anthropic thinking request becomes thinking_budget_tokens" setup = [BudgetSetup] begin
    convert(extra) = S.anthropic_to_openai(merge(Dict("model" => "m", "max_tokens" => 10, "messages" => [Dict("role" => "user", "content" => "hi")]), extra))
    @test convert(Dict("thinking" => Dict("type" => "enabled", "budget_tokens" => 2048)))["thinking_budget_tokens"] == 2048
    # Without budget_tokens the default is 10000, as in llama-server.
    @test convert(Dict("thinking" => Dict("type" => "enabled")))["thinking_budget_tokens"] == 10000
    @test !haskey(convert(Dict("thinking" => Dict("type" => "disabled", "budget_tokens" => 5))), "thinking_budget_tokens")
    @test !haskey(convert(Dict()), "thinking_budget_tokens")
    # The converted request carries the budget to the generation settings.
    body = convert(Dict("thinking" => Dict("type" => "enabled", "budget_tokens" => 64)))
    @test S.gen_spec(body).reasoning_budget == 64
    @test_throws "'thinking_budget_tokens' must be a number" S.gen_spec(convert(Dict("thinking" => Dict("type" => "enabled", "budget_tokens" => "many"))))
end

@testitem "the reasoning tags of a reply format are those of its tool grammar" setup = [BudgetSetup] begin
    tools = [Dict("type" => "function", "function" => Dict("name" => "f", "parameters" => Dict("type" => "object", "properties" => Dict("a" => Dict("type" => "string")))))]
    for format in (S.QwenReply(true), S.QwenReply(true, true), S.GemmaReply(), S.MuseReply()), choice in (:auto, :required)
        g = S.tool_grammar(format, tools, choice, true)
        @test (g.thinking_start, g.thinking_ends) == S.thinking_tags(format)
    end
    @test S.thinking_tags(S.QwenReply(false)) == ("", String[])
    @test S.thinking_tags(S.PlainReply()) == ("", String[])
    # The first end tag is the one a spent budget forces; Gemma's tool call may open before its thought closes.
    @test first(S.thinking_tags(S.QwenReply(true, true))[2]) == "</think>"
    @test first(S.thinking_tags(S.QwenReply(true))[2]) == "\n</think>"
    @test S.thinking_tags(S.GemmaReply()) == ("<|channel>thought", ["<channel|>", "<|tool_call>"])
    # llama-server's reasoning_budget_start_tag and reasoning_budget_end_tags for Muse Glimmer 1.5.
    @test S.thinking_tags(S.MuseReply()) == ("<|start|>assistant to=self<|message|>", ["<|eom|>"])
    # llama.cpp's ministral3 handler: the block ends at its closing tag or at a tool call.
    @test S.thinking_tags(S.MistralReply()) == ("[THINK]", ["[/THINK]", "[TOOL_CALLS]"])
    @test S.reasoning_tags(S.MistralReply()) == ("[THINK]", "[/THINK]")
end

@testitem "a Muse reasoning budget counts each to=self message, whose start tag spans the generation prompt" setup = [BudgetSetup] begin
    # The tags as a vocabulary might split them: the generation prompt `<|start|>assistant` is two
    # tokens, and ` to=self<|message|>` two more.
    START, ASSISTANT, TO_SELF, MESSAGE, EOM, TO_COMMENTARY, TO_USER, MSG = Int32.(1:8)
    open_tag = [START, ASSISTANT, TO_SELF, MESSAGE]
    pool, masks = forced_masks(Int32[MSG, EOM], 100)
    g = S.ReasoningGate(S.TokenMatcher([open_tag]), S.TokenMatcher([[EOM]]); budget = 2, forced = Int32[MSG, EOM], pool, masks)
    feed!(tokens...) = [S.gate_accept!(g, t) for t in tokens]
    feed!(START, ASSISTANT) # the generation prompt
    @test g.state === :idle
    feed!(TO_SELF, MESSAGE)
    @test g.state === :counting && g.remaining == 2
    feed!(50, 51)
    @test S.forcing(g) && S.forced_token(g) == MSG
    @test isnothing(S.gate_accept!(g, MSG))
    @test S.gate_accept!(g, EOM) == [EOM] && g.state === :done
    # A commentary message is not reasoning, and its <|eom|> closes nothing.
    feed!(START, ASSISTANT, TO_COMMENTARY, MESSAGE, 50, 51, 52, EOM)
    @test g.state === :done && S.watching(g)
    # The next to=self message gets a fresh budget and may end by itself.
    feed!(START, ASSISTANT, TO_SELF, MESSAGE, 50)
    @test g.state === :counting && g.remaining == 1
    @test S.gate_accept!(g, EOM) == [EOM] && g.state === :done
    feed!(START, ASSISTANT, TO_USER, MESSAGE, 50, 51, 52)
    @test g.state === :done
end

@testitem "the reasoning gate and constraints of a request, with a real vocabulary" tags = [:real_model] setup = [BudgetSetup] begin
    using AnviLLM, GGUFForge, JSON
    const A = AnviLLMServer.AnviLLM

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the reasoning budget wiring test: $path not found"
    else
        tok = AnviLLM.GGUFTokenizer(read_gguf(path).metadata)
        nlogits = Int(tok.nvocab)
        format = S.QwenReply(true)
        genprompt = "<|im_start|>assistant\n<think>\n"
        e = (;
            tokenizer = tok, format, state = (; logits = zeros(Float32, nlogits)), constrained = S.ConstraintRuntime(),
            template = (; supports_parallel_tool_calls = true),
        )
        tokens(s) = S.plain_tokens(tok, s)
        filler = first(tokens(" the"))
        # The tokens the budget leaves, as ordinary reasoning text.
        spend!(c, gate) = foreach(_ -> S.constrain!(c, nothing, nothing, filler), 1:gate.remaining)
        spec(extra) = S.gen_spec(JSON.parse(JSON.json(merge(Dict("messages" => [Dict("role" => "user", "content" => "hi")]), extra))); tokenizer = tok)

        # The generation prompt opens the block; the forced tokens are the message and the end tag as the tokenizer splits them.
        s = spec(Dict("reasoning_budget_tokens" => 4, "reasoning_budget_message" => " Enough."))
        g = S.budget_gate(e, s, genprompt)
        # The prompt's own tokens after the start tag are the block's first.
        pre = S.prefill_tokens(tok, genprompt)
        after_start = length(pre) - findlast(==(first(tokens("<think>"))), pre)
        @test g.state === :counting && g.remaining == 4 - after_start && g.seen == 0
        @test g.forced == vcat(tokens(" Enough."), tokens("\n</think>"))
        @test length(g.masks) == length(g.forced)
        # The tags come from the format; a request without a budget has no gate to build.
        @test isnothing(S.budget_gate(e, spec(Dict()), genprompt))
        @test isnothing(S.budget_gate((; e..., format = S.PlainReply()), s, genprompt))
        # A prompt that wrote a whole block leaves the gate done.
        @test S.budget_gate(e, s, "<|im_start|>assistant\n<think>\n\n</think>\n\n").state === :done

        # No grammar: a BudgetConstraint forces the tokens after the budget.
        c = S.begin_constraint(e, s, genprompt)
        @test c isa S.BudgetConstraint
        for _ in 1:c.gate.remaining
            @test S.constrain!(c, nothing, nothing, filler) == filler
        end
        @test A.constrained_now(c)
        forced = Int32[]
        while A.constrained_now(c)
            push!(forced, S.constrain!(c, nothing, nothing, Int32(0)))
        end
        @test forced == g.forced && c.gate.state === :done

        # A JSON schema: the grammar's reasoning rule takes the forced text and the end tag.
        schema = Dict("response_format" => Dict("type" => "json_schema", "json_schema" => Dict("schema" => Dict("type" => "object", "properties" => Dict("a" => Dict("type" => "string"))))))
        c = S.begin_constraint(e, spec(merge(schema, Dict("reasoning_budget_tokens" => 10))), genprompt)
        @test c isa S.ActiveConstraint && !isnothing(c.gate) && c.gate.state === :counting
        spend!(c, c.gate)
        forced = Int32[]
        while !isnothing(c.gate) && S.forcing(c.gate)
            push!(forced, S.constrain!(c, nothing, nothing, Int32(0)))
        end
        @test forced == tokens("\n</think>") && c.gate.state === :done
        # Without a budget the grammar has no gate.
        @test isnothing(S.begin_constraint(e, spec(schema), genprompt).gate)

        # tool_choice "required": the grammar is not lazy and the gate sits in the grammar.
        tools = [Dict("type" => "function", "function" => Dict("name" => "f", "parameters" => Dict("type" => "object", "properties" => Dict("a" => Dict("type" => "string")))))]
        c = S.begin_constraint(e, spec(Dict("tools" => tools, "tool_choice" => "required", "reasoning_budget_tokens" => 10)), genprompt)
        @test c isa S.ToolConstraint && !c.awaiting && isnothing(c.gate) && c.inner.gate.state === :counting
        spend!(c, c.inner.gate)
        @test A.constrained_now(c) && A.token_allowed(c, first(tokens("\n</think>")))
        forced = Int32[]
        while S.forcing(c.inner.gate)
            push!(forced, S.constrain!(c, nothing, nothing, Int32(0)))
        end
        @test forced == tokens("\n</think>") && c.inner.gate.state === :done
        @test S.budget_summary(c) == "reasoning budget 10: forced $(length(forced)) tokens after $(10 - after_start) tokens"

        # tool_choice "auto": the grammar is lazy and the gate sits beside it.
        c = S.begin_constraint(e, spec(Dict("tools" => tools, "reasoning_budget_tokens" => 0)), genprompt)
        @test c isa S.ToolConstraint && c.awaiting && S.forcing(c.gate)
    end
end
