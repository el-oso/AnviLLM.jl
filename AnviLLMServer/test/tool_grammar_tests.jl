@testitem "tool grammars equal llama.cpp's" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    # cases.json: the grammar, triggers and preserved tokens llama.cpp makes for each tool set,
    # tool choice and parallel setting (see tool_grammars/generate.jl).
    cases = JSON.parsefile(joinpath(@__DIR__, "tool_grammars", "cases.json"))
    formats = Dict("qwen35" => S.QwenReply(true), "qwen_coder" => S.QwenReply(false), "gemma4" => S.GemmaReply(), "muse" => S.MuseReply())
    kinds = Dict(1 => :word, 2 => :pattern)
    @test length(cases) > 100
    for c in cases
        label = (c["template"], c["set"], c["tool_choice"], c["parallel_tool_calls"])
        want = c["expected"]
        format = formats[c["template"]]
        choice = Symbol(c["tool_choice"])
        if haskey(want, "error")
            err = try
                S.tool_grammar(format, c["tools"], choice, c["parallel_tool_calls"])
                nothing
            catch e
                e
            end
            @test (label, err isa S.GrammarError ? err.message : err) == (label, want["error"])
            continue
        end
        got = S.tool_grammar(format, c["tools"], choice, c["parallel_tool_calls"])
        if isempty(want["grammar"])
            @test (label, got) == (label, nothing)
            continue
        end
        @test !isnothing(got)
        isnothing(got) && continue
        @test (label, got.text) == (label, want["grammar"])
        @test (label, got.lazy) == (label, want["grammar_lazy"])
        triggers = [(kinds[t["type"]], t["value"]) for t in want["grammar_triggers"]]
        thinking = (want["thinking_start_tag"], want["thinking_end_tags"])
        if format isa S.MuseReply
            # cases.json holds llama.cpp's lazy Muse grammar for Muse Glimmer, which has no commentary
            # recipient. The server's trigger also passes over `to=commentary` messages, and its reasoning
            # tags are those of llama.cpp's Muse parser for Muse Glimmer 1.5 (see muse_tests.jl).
            triggers = [(k, replace(v, "(?!user<" => "(?!commentary<\\|message\\|>)(?!user<")) for (k, v) in triggers]
            thinking = ("<|start|>assistant to=self<|message|>", ["<|eom|>"])
        end
        @test (label, [(k, v) for (k, v) in got.triggers]) == (label, triggers)
        @test (label, got.preserved) == (label, want["preserved_tokens"])
        @test (label, got.thinking_start) == (label, thinking[1])
        @test (label, got.thinking_ends) == (label, thinking[2])
    end
end

@testitem "a lazy tool grammar starts where its trigger does" begin
    using AnviLLMServer
    const S = AnviLLMServer

    # Single-byte tokens and a few words, one of them the end token.
    WORDS = ["<tool_call>", "x<tool", "_call>{", "<think>", "</think>", "ab", "<eos>"]
    piece(id) = id < 256 ? UInt8[id] : collect(codeunits(WORDS[id - 255]))
    nvocab = 256 + length(WORDS)
    trie = S.TokenTrie(piece, Bool[i == nvocab for i in 1:nvocab], nvocab + 3)
    tid(w) = 255 + findfirst(==(w), WORDS)
    ids(s) = Int[b for b in codeunits(s)]
    text = "root ::= call\ncall ::= \"<tool_call>\" \"{\" [a-z]+ \"}\"\n"
    function tool(; triggers = Pair{Symbol, Any}[], token_triggers = Int32[], gate = nothing)
        g = S.Grammar(S.parse_gbnf(text; token_id = _ -> nothing))
        pool = S.MaskPool(zeros(UInt32, 1), S.nwords(nvocab + 3))
        inner = S.ActiveConstraint(g, trie, pool, S.ConstraintStats(), g.initial)
        return S.ToolConstraint(inner, true, token_triggers, triggers, gate, UInt8[], Tuple{Int32, Int, Int}[])
    end
    feed!(c, tokens) = foreach(t -> S.constrain!(c, nothing, nothing, t), tokens)
    done(c) = !c.awaiting && S.accepting(c.inner.grammar, c.inner.state)
    word(s) = :word => Vector{UInt8}(codeunits(s))

    # Text that is not the trigger passes untouched, and the grammar waits.
    c = tool(; triggers = [word("<tool_call>")])
    feed!(c, ids("hello <tool_cal"))
    @test c.awaiting
    # A word trigger completed byte by byte: the grammar continues from the trigger's start.
    feed!(c, ids("l>{ab}"))
    @test done(c)
    # A trigger inside a token that starts earlier: only the part from the trigger is replayed.
    c = tool(; triggers = [word("<tool_call>")])
    feed!(c, [tid("x<tool"), tid("_call>{"), UInt8('a'), UInt8('b'), UInt8('}')])
    @test done(c)
    # A pattern: the grammar starts at its first non-empty group.
    c = tool(; triggers = [:pattern => Regex("(?:^|x)(<tool_call>)")])
    feed!(c, [tid("x<tool"), tid("_call>{"), UInt8('a'), UInt8('}')])
    @test done(c)
    # A trigger token starts the grammar with its whole text.
    c = tool(; token_triggers = Int32[tid("<tool_call>")])
    feed!(c, ids("hi"))
    @test c.awaiting
    feed!(c, [tid("<tool_call>"), UInt8('{'), UInt8('a'), UInt8('}')])
    @test done(c)
    # The grammar's end token is allowed once it is complete, not before.
    @test !iszero(S.accept_token(c.inner.grammar, trie, c.inner.state, nvocab - 1))
    c = tool(; token_triggers = Int32[tid("<tool_call>")])
    feed!(c, [tid("<tool_call>"), UInt8('{')])
    @test iszero(S.accept_token(c.inner.grammar, trie, c.inner.state, nvocab - 1))
    # A replay the grammar rejects is an error.
    c = tool(; triggers = [word("call")])
    @test_throws "Unexpected empty grammar stack" feed!(c, ids("call"))

    # A reasoning block is not watched, and its closing tag is replayed afterwards.
    gate() = S.ReasoningGate(S.TokenMatcher([[Int32(tid("<think>"))]]), S.TokenMatcher([[Int32(tid("</think>"))], [Int32(tid("<tool_call>"))]]))
    g = gate()
    S.gate_accept!(g, tid("<think>")) # in the generation prompt
    c = tool(; token_triggers = Int32[tid("<tool_call>")], gate = g)
    feed!(c, [UInt8('a'), tid("</think>")])
    @test g.state === :done && c.awaiting
    feed!(c, [tid("<tool_call>"), UInt8('{'), UInt8('a'), UInt8('}')])
    @test done(c)
    # a trigger that is what closes the block
    g = gate()
    S.gate_accept!(g, tid("<think>"))
    c = tool(; token_triggers = Int32[tid("<tool_call>")], gate = g)
    feed!(c, [UInt8('a'), tid("<tool_call>")])
    @test g.state === :done && !c.awaiting
    feed!(c, [UInt8('{'), UInt8('a'), UInt8('}')])
    @test done(c)
    # a trigger inside the block does not start the grammar
    g = gate()
    S.gate_accept!(g, tid("<think>"))
    c = tool(; token_triggers = Int32[tid("<tool_call>")], gate = g)
    feed!(c, [UInt8('a'), UInt8('b')])
    @test c.awaiting && g.state === :counting

    # Token matching takes the longest sequence that ends at the latest token.
    m = S.TokenMatcher([Int32[1, 2], Int32[2], Int32[3, 4, 5]])
    @test S.match_token!(m, 9) == 0 && S.match_token!(m, 1) == 0 && S.match_token!(m, 2) == 1
    @test S.match_token!(m, 2) == 2 && S.match_token!(m, 3) == 0 && S.match_token!(m, 4) == 0 && S.match_token!(m, 5) == 3
end

@testitem "the parallel tool call probe matches llama.cpp on its bundled templates" begin
    using AnviLLMServer
    # `supports_parallel_tool_calls` of every template in llama.cpp's models/templates, as its jinja
    # capability probe finds it (tool_grammars/parallel_caps.tsv).
    dir = "/home/el_oso/Documents/claude/llama.cpp-v1/models/templates"
    recorded = [split(l, '\t') for l in eachline(joinpath(@__DIR__, "tool_grammars", "parallel_caps.tsv"))]
    @test length(recorded) > 60
    if !isdir(dir)
        @info "skipping bundled templates: $dir not found"
    else
        # Templates the Jinja subset cannot run the probe render of (an undefined value in `not in`, `tojson` with
        # arguments, an integer mapping key, ...): the probe finds no second call, where llama.cpp's engine completes it.
        unrunnable = [
            "ByteDance-Seed-OSS.jinja", "CohereForAI-c4ai-command-r-plus-tool_use.jinja", "GLM-4.6.jinja", "GLM-4.7-Flash.jinja", "Kimi-K2-Instruct.jinja",
            "Kimi-K2-Thinking.jinja", "MiniMax-M2.jinja", "MiniMax-M3.jinja", "Mistral-Small-3.2-24B-Instruct-2506.jinja", "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.jinja",
            "Qwen3-Coder.jinja", "StepFun3.5-Flash.jinja", "llama-cpp-deepseek-r1.jinja", "meetkai-functionary-medium-v3.1.jinja", "meetkai-functionary-medium-v3.2.jinja",
            "mistralai-Mistral-Nemo-Instruct-2407.jinja", "muse-spark.jinja", "openbmb-MiniCPM5-1B.jinja", "tencent-Hy3.jinja", "unsloth-Apriel-1.5.jinja",
        ]
        n_checked = Ref(0)
        n_true = Ref(0)
        for (name, parallel) in recorded
            path = joinpath(dir, name)
            isfile(path) || continue
            template = try
                ChatTemplate(read(path, String))
            catch e
                e isa ChatTemplateError || rethrow()
                continue # a construct the Jinja subset does not parse
            end
            if name in unrunnable
                @test !template.supports_parallel_tool_calls
                continue
            end
            @test (name, template.supports_parallel_tool_calls) == (name, parallel == "true")
            n_checked[] += 1
            n_true[] += parallel == "true"
        end
        @test n_checked[] > 40
        @test 0 < n_true[] < n_checked[]
    end

    # A template that reads every call of a turn supports several; one that reads only the first does not.
    all_calls = "{% for m in messages %}{% for c in m.tool_calls or [] %}{{ c.function.name }};{% endfor %}{% endfor %}"
    first_call = "{% for m in messages %}{% if m.tool_calls %}{{ m.tool_calls[0].function.name }};{% endif %}{% endfor %}"
    @test ChatTemplate(all_calls).supports_parallel_tool_calls
    @test !ChatTemplate(first_call).supports_parallel_tool_calls
    @test ChatTemplate(all_calls).supports_object_arguments == false
    @test ChatTemplate("{% for m in messages %}{% for c in m.tool_calls or [] %}{% for k, v in c.function.arguments|items %}{{ k }}={{ v }};{% endfor %}{% endfor %}{% endfor %}").supports_object_arguments
end
