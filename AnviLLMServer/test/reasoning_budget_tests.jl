@testitem "a reasoning budget counts the block's tokens and forces its end" begin
    using AnviLLMServer
    const S = AnviLLMServer

    START, END, MSG, EOG = Int32(1), Int32(2), Int32(3), Int32(4)
    function gate(budget; forced = Int32[END], whole = _ -> true, ends = [[END]])
        g = S.ReasoningGate(S.TokenMatcher([[START]]), S.TokenMatcher(ends), budget, forced, whole, nothing, :idle, budget, 0)
        return g
    end
    feed!(g, tokens...) = [S.gate_accept!(g, t) for t in tokens]

    # Tokens before the block are free; the budget counts from the start tag.
    g = gate(3)
    feed!(g, 10, 11)
    @test g.state === :idle && S.watching(g)
    feed!(g, START)
    @test g.state === :counting && !S.watching(g) && g.remaining == 3
    feed!(g, 10, 11)
    @test g.state === :counting && g.remaining == 1
    feed!(g, 12)
    @test S.forcing(g) && S.forced_token(g) == END
    # The forced end tag closes the block and is reported, for a grammar to replay.
    @test S.gate_accept!(g, END) == [END]
    @test g.state === :done && S.watching(g)

    # A block that ends by itself within the budget costs nothing; the end tag is not counted.
    g = gate(2)
    feed!(g, START, 10)
    @test S.gate_accept!(g, END) == [END] && g.state === :done
    @test all(isnothing, feed!(g, 10, 11, 12)) && g.state === :done

    # The message comes before the end tag, one forced token at a time.
    g = gate(1; forced = Int32[MSG, END])
    feed!(g, START, 10)
    @test S.forcing(g) && S.forced_token(g) == MSG
    @test isnothing(S.gate_accept!(g, MSG))
    @test S.forcing(g) && S.forced_token(g) == END
    @test S.gate_accept!(g, END) == [END] && g.state === :done

    # A budget of 0 forces as soon as the block opens.
    g = gate(0)
    feed!(g, START)
    @test S.forcing(g)
    # The end tag already in the prompt (an empty block) ends the forcing at once.
    @test S.gate_accept!(g, END) == [END] && g.state === :done

    # A budget spent in the middle of a character waits for the character to end.
    g = gate(2; whole = t -> t != 20)
    feed!(g, START, 10, 20)
    @test g.state === :utf8 && !S.forcing(g)
    feed!(g, 21)
    @test S.forcing(g)
    # A block that closes while the character is unfinished is done.
    g = gate(1; whole = t -> t != 20)
    feed!(g, START, 20)
    @test g.state === :utf8
    @test S.gate_accept!(g, END) == [END] && g.state === :done

    # Forced tokens that never match an end tag end the forcing when they run out.
    g = gate(1; forced = Int32[MSG, MSG])
    feed!(g, START, 10)
    @test isnothing(S.gate_accept!(g, MSG)) && S.forcing(g)
    @test isnothing(S.gate_accept!(g, MSG)) && g.state === :done

    # A second block gets a fresh budget.
    g = gate(1)
    feed!(g, START, 10, END)
    @test g.state === :done
    feed!(g, START)
    @test g.state === :counting && g.remaining == 1
    feed!(g, 10)
    @test S.forcing(g)

    # Several end tags: the longest sequence that ends at the latest token closes the block, and the replay is that one.
    g = gate(5; ends = [[END], [END, EOG]])
    feed!(g, START, 10)
    @test S.gate_accept!(g, END) == [END] # the shorter one: the longer needs another token
    g = gate(5; ends = [[10, END], [END]])
    feed!(g, START)
    @test S.gate_accept!(g, 10) |> isnothing
    @test S.gate_accept!(g, END) == [10, END]

    # No limit: the block is never forced.
    g = gate(typemax(Int))
    feed!(g, START)
    foreach(_ -> S.gate_accept!(g, 10), 1:1000)
    @test g.state === :counting

    @test S.utf8_complete(UInt8[]) && S.utf8_complete(codeunits("ab")) && S.utf8_complete(codeunits("é")) && S.utf8_complete(codeunits("日"))
    @test !S.utf8_complete(codeunits("日")[1:2]) && !S.utf8_complete(codeunits("é")[1:1]) && !S.utf8_complete(codeunits("😀")[1:3])
    @test S.utf8_complete(UInt8[0xa9, 0x41])
end

@testitem "a budget constraint forces the end of the reasoning through the decoder's interface" begin
    using AnviLLMServer
    const S = AnviLLMServer
    const A = AnviLLMServer.AnviLLM

    START, END, MSG = Int32(70), Int32(71), Int32(3)
    nvocab = 100
    # A tokenizer is only asked whether a token ends generation.
    tok = (; eog = Int32(99))
    A.is_eog(t::typeof(tok), id) = id == t.eog
    mask = zeros(UInt32, S.nwords(nvocab))
    g = S.ReasoningGate(S.TokenMatcher([[START]]), S.TokenMatcher([[END]]), 2, Int32[MSG, END], _ -> true, mask, :idle, 2, 0)
    c = S.BudgetConstraint(g, tok, S.ConstraintStats())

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
    @test offset == 0 && allowed == 1 && words === mask
    @test count_ones.(words) |> sum == 1 && (words[(MSG >> 5) + 1] >> (MSG & 31)) & 1 == 1
    @test S.constrain!(c, nothing, nothing, 42) == MSG
    # Then the end tag; the mask follows the forced token.
    @test A.constrained_now(c) && A.token_allowed(c, END)
    words, _, _ = A.token_mask(c)
    @test sum(count_ones, words) == 1 && (words[(END >> 5) + 1] >> (END & 31)) & 1 == 1
    @test S.constrain!(c, nothing, nothing, 43) == END
    @test !A.constrained_now(c) && g.state === :done
    @test S.constrain!(c, nothing, nothing, 44) == 44
    @test S.constraint_stats(c).tokens == 7

    # The speculative decoder hands tokens over with take_token!, which moves the gate on the same way.
    g = S.ReasoningGate(S.TokenMatcher([[START]]), S.TokenMatcher([[END]]), 1, Int32[END], _ -> true, mask, :idle, 1, 0)
    c = S.BudgetConstraint(g, tok, S.ConstraintStats())
    @test !A.take_token!(c, START) && !A.constrained_now(c) # a budget of 1 is spent by the next token
    @test !A.take_token!(c, 10) && A.constrained_now(c) && A.token_allowed(c, END)
    @test !A.take_token!(c, END) && !A.constrained_now(c)
    @test A.take_token!(c, tok.eog)
end

@testitem "a reasoning budget forces the end tag of a block a lazy tool grammar does not watch" begin
    using AnviLLMServer
    const S = AnviLLMServer
    const A = AnviLLMServer.AnviLLM

    WORDS = ["<tool_call>", "<think>", "</think>", "<eos>"]
    piece(id) = id < 256 ? UInt8[id] : collect(codeunits(WORDS[id - 255]))
    nvocab = 256 + length(WORDS)
    trie = S.TokenTrie(piece, Bool[i == nvocab for i in 1:nvocab], nvocab + 3)
    tid(w) = 255 + findfirst(==(w), WORDS)
    text = "root ::= call\ncall ::= \"<tool_call>\" \"{\" [a-z]+ \"}\"\n"
    mask = zeros(UInt32, S.nwords(nvocab + 3))
    function tool(budget)
        gr = S.Grammar(S.parse_gbnf(text; token_id = _ -> nothing))
        pool = S.MaskPool(zeros(UInt32, 1), S.nwords(nvocab + 3))
        inner = S.ActiveConstraint(gr, trie, pool, S.ConstraintStats(), gr.initial)
        end_tag = Int32(tid("</think>"))
        g = S.ReasoningGate(
            S.TokenMatcher([[Int32(tid("<think>"))]]), S.TokenMatcher([[end_tag], [Int32(tid("<tool_call>"))]]),
            budget, Int32[UInt8('x'), end_tag], _ -> true, mask, :idle, budget, 0
        )
        S.gate_accept!(g, tid("<think>")) # in the generation prompt
        c = S.ToolConstraint(inner, true, Int32[tid("<tool_call>")], Pair{Symbol, Any}[], g, UInt8[], Tuple{Int32, Int, Int}[])
        return c, g
    end

    c, g = tool(2)
    @test !A.constrained_now(c)
    @test S.constrain!(c, nothing, nothing, UInt8('a')) == UInt8('a')
    @test S.constrain!(c, nothing, nothing, UInt8('b')) == UInt8('b')
    # The budget is spent: the grammar still waits, and the decoder is held to the forced tokens.
    @test c.awaiting && A.constrained_now(c)
    @test A.token_allowed(c, UInt8('x')) && !A.token_allowed(c, UInt8('a'))
    words, offset, allowed = A.token_mask(c)
    @test allowed == 1 && sum(count_ones, words) == 1 && (words[(UInt8('x') >> 5) + 1] >> (UInt8('x') & 31)) & 1 == 1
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
end

@testitem "reasoning budget: request fields, flags and override files" begin
    using AnviLLMServer
    import TOML
    const S = AnviLLMServer

    f = S.reasoning_budget_fields
    @test f(Dict()) == (-1, "")
    @test f(Dict("reasoning_budget_tokens" => 128)) == (128, "")
    @test f(Dict("thinking_budget_tokens" => 0, "reasoning_budget_message" => "Out of time.")) == (0, "Out of time.")
    # The first of the two names wins, as in llama-server.
    @test f(Dict("reasoning_budget_tokens" => 5, "thinking_budget_tokens" => 7))[1] == 5
    # -1 (or null) means the server's setting.
    server = Dict(S.DEFAULT_REASONING_BUDGET_KEY => 64, S.DEFAULT_REASONING_BUDGET_MESSAGE_KEY => "Wrap up.")
    @test f(merge(server, Dict("reasoning_budget_tokens" => -1))) == (64, "Wrap up.")
    @test f(merge(server, Dict("reasoning_budget_tokens" => nothing))) == (64, "Wrap up.")
    @test f(merge(server, Dict("reasoning_budget_tokens" => 0, "reasoning_budget_message" => ""))) == (0, "")
    @test_throws "must be between -1" f(Dict("reasoning_budget_tokens" => -2))
    @test_throws "must be a number" f(Dict("reasoning_budget_tokens" => "many"))
    @test_throws "must be a string" f(Dict("reasoning_budget_message" => 3))

    d = Dict{String, Any}()
    S.reasoning_budget_defaults!(d, -1, "")
    @test isempty(d)
    S.reasoning_budget_defaults!(d, 32, "stop")
    @test d == Dict(S.DEFAULT_REASONING_BUDGET_KEY => 32, S.DEFAULT_REASONING_BUDGET_MESSAGE_KEY => "stop")
    # A model's own setting stays.
    d = Dict{String, Any}(S.DEFAULT_REASONING_BUDGET_KEY => 8)
    S.reasoning_budget_defaults!(d, 32, "")
    @test d[S.DEFAULT_REASONING_BUDGET_KEY] == 8
    @test_throws "at least -1" S.reasoning_budget_defaults!(Dict{String, Any}(), -2, "")

    _, o = S.parse_serve_args(["m.gguf", "--reasoning-budget", "512", "--reasoning-budget-message=Time is up."])
    @test o[:reasoning_budget] == 512 && o[:reasoning_budget_message] == "Time is up."
    _, o = S.parse_serve_args(["--models-dir", "d", "--reasoning-budget", "-1"])
    @test o[:reasoning_budget] == -1
    @test_throws "needs an integer of at least -1" S.parse_serve_args(["m.gguf", "--reasoning-budget", "-2"])
    @test_throws "needs an integer of at least -1" S.parse_serve_args(["m.gguf", "--reasoning-budget", "lots"])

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

@testitem "the reasoning tags of a reply format are those of its tool grammar" begin
    using AnviLLMServer
    const S = AnviLLMServer

    tools = [Dict("type" => "function", "function" => Dict("name" => "f", "parameters" => Dict("type" => "object", "properties" => Dict("a" => Dict("type" => "string")))))]
    for format in (S.QwenReply(true), S.QwenReply(true, true), S.GemmaReply())
        g = S.tool_grammar(format, tools, :auto, true)
        @test (g.thinking_start, g.thinking_ends) == S.thinking_tags(format)
    end
    @test S.thinking_tags(S.QwenReply(false)) == ("", String[])
    @test S.thinking_tags(S.PlainReply()) == ("", String[])
    # The first end tag is the one a spent budget forces.
    @test first(S.thinking_tags(S.QwenReply(true, true))[2]) == "</think>"
    @test first(S.thinking_tags(S.QwenReply(true))[2]) == "\n</think>"
end
