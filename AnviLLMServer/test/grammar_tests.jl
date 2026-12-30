@testmodule GrammarFixtures begin
    using AnviLLMServer
    const S = AnviLLMServer

    # A deterministic generator: `unit` is uniform in [0, 1) and `pick` takes an element of a collection.
    mutable struct Lcg
        state::UInt64
    end
    function next!(r::Lcg)
        r.state = r.state * 6364136223846793005 + 1442695040888963407
        return r.state >> 33
    end
    unit(r::Lcg) = (next!(r) % 16777216) / 16777216
    pick(r::Lcg, v) = v[firstindex(v) + Int(next!(r) % length(v))]

    # A vocabulary of the 256 single bytes, words, multi-byte characters split across tokens,
    # a special token with text, and an end-of-generation token.
    const WORDS = [
        "true", "false", "null", "{\"", "\":", "ab", "abc", " ", ", ", "\"}", "<think>", "</think>", "€", "\u00e2\u0082", "\u00ac", "é", "日本", "```json",
        "<eos>",
    ]
    function piece_bytes(id)
        id < 256 && return UInt8[id]
        w = WORDS[id - 255]
        w == "\u00e2\u0082" && return UInt8[0xe2, 0x82]
        w == "\u00ac" && return UInt8[0xac]
        return collect(codeunits(w))
    end
    const NVOCAB = 256 + length(WORDS)
    const EOS = NVOCAB - 1
    const EOG = Bool[i == NVOCAB for i in 1:NVOCAB]
    trie(nlogits = NVOCAB + 5) = S.TokenTrie(piece_bytes, EOG, nlogits)
    token_id(text) = (i = findfirst(==(text), WORDS); isnothing(i) ? nothing : 255 + i)

    compile(text) = S.Grammar(S.parse_gbnf(text; token_id))

    # Tokens a grammar allows from `state` by trying each one.
    allowed_by_trying(g, t, state) = Int[id for id in 0:(NVOCAB - 1) if !iszero(S.accept_token(g, t, state, id))]
    allowed_by_mask(g, t, state) = (m = S.compute_mask(g, t, state); Int[id for id in 0:(NVOCAB - 1) if S.testbit(m, id)])

    # Text a random walk through the grammar writes, ending with the end-of-generation token
    # when the grammar accepts it. `nothing` when the walk does not finish in `limit` tokens.
    function derive(g, t, rng; limit = 4000, stop = 0.5)
        state = g.initial
        out = UInt8[]
        for _ in 1:limit
            mask = S.compute_mask(g, t, state)
            ids = Int[id for id in 0:(NVOCAB - 1) if S.testbit(mask, id)]
            isempty(ids) && error("no token allowed after $(String(copy(out)))")
            if S.accepting(g, state) && unit(rng) < stop
                return String(out)
            end
            nonfinal = filter(!=(EOS), ids)
            isempty(nonfinal) && return String(out)
            # ASCII single-byte tokens reach every string the grammar accepts without writing invalid UTF-8.
            singles = filter(<(128), nonfinal)
            # Not the single bytes of a partial character: the grammar admits sequences that are not UTF-8.
            whole = filter(id -> id < 128 || id >= 256, nonfinal)
            id = unit(rng) < 0.8 && !isempty(singles) ? pick(rng, singles) : pick(rng, whole)
            append!(out, piece_bytes(id))
            state = S.accept_token(g, t, state, id)
        end
        return nothing
    end
end

@testitem "GBNF: llama.cpp's example grammars parse" setup = [GrammarFixtures] begin
    using AnviLLMServer
    const S = AnviLLMServer
    dir = joinpath(@__DIR__, "grammars")
    files = filter(endswith(".gbnf"), readdir(dir))
    @test length(files) >= 8
    for f in files
        g = S.parse_gbnf(read(joinpath(dir, f), String))
        @test haskey(g.names, "root")
        @test S.Grammar(g).initial > 0
    end
end

@testitem "GBNF: syntax, limits and errors follow llama.cpp" setup = [GrammarFixtures] begin
    using AnviLLMServer
    const S = AnviLLMServer
    parse = S.parse_gbnf
    # Accepted forms.
    for ok in (
            "root ::= \"a\"", "root ::= [a-z]+ # comment\n", "root ::= \"a\" | \"b\"\n\nx ::= .", "root ::= (\"a\" | \"b\"){2,3}",
            "root ::= [^\\n\\x41-\\u00e9\\U0001F600]* \"\\t\\r\\\\\\\"\"", "root ::= x?\nx ::= \"a\"{0,3}", "root ::= \"a\"{3,}",
            "root ::= <[1000]> !<[7]> \"x\"", "root ::= (\n  \"a\"\n  | \"b\"\n)", "root ::= \"é日本\" [é-日]",
        )
        @test parse(ok).root >= 0
    end
    # Rejected forms, with the messages that say why.
    bad(text, msg) = @test_throws msg parse(text)
    bad("root ::= x", "Undefined rule identifier 'x'")
    bad("rot ::= \"a\"", "grammar does not contain a 'root' symbol")
    bad("root ::= root \"a\"", "left recursion")
    bad("root ::= a\na ::= b\nb ::= a \"x\"", "left recursion")
    bad("root ::= \"a", "unexpected end of input")
    bad("root ::= [a", "unexpected end of input")
    bad("root ::= \"\\q\"", "unknown escape")
    bad("root ::= \"\\x4\"", "expecting 2 hex chars")
    bad("root ::= \"a\"{3000}", "number of repetitions exceeds sane defaults")
    bad("root ::= (\"a\"{1,60}){1,60}", "exceeds sane defaults")
    bad("root ::= \"a\"{2", "expecting")
    bad("root ::= *", "expecting preceding item")
    bad("root ::= <think>", "no vocab to parse token")
    bad("root ::= \"a\" )", "expecting newline or end")
    bad("root = \"a\"", "expecting ::=")
    bad("", "the grammar has no rules")
    bad("root ::= <[99999999999]>", "token id is too big")
    @test parse("root ::= <think> <[5]> !</think>"; token_id = t -> t == "<think>" ? 7 : t == "</think>" ? 8 : nothing).root >= 0
    @test_throws "invalid token '<nope>'" parse("root ::= <nope>"; token_id = _ -> nothing)
    # The nesting limit.
    deep(n) = "root ::= " * "("^n * "\"a\"" * ")"^n
    @test parse(deep(200)).root >= 0
    bad(deep(300), "recursion depth limit")
    # `x{2}` expands to two copies, `x{1,2}` to a copy and an optional one.
    g = parse("root ::= \"a\"{2}")
    @test count(e -> e.type == S.G_CHAR, g.rules[g.root + 1]) == 2
end

@testitem "grammar: acceptance follows the grammar, masks equal trying every token" setup = [GrammarFixtures] begin
    using AnviLLMServer
    const S = AnviLLMServer
    const F = GrammarFixtures
    t = F.trie()

    # Accepted and rejected texts, by bytes.
    function accepts(text, input)
        g = F.compile(text)
        st = g.initial
        for b in codeunits(input)
            st = S.accept_token(g, t, st, b)
            iszero(st) && return false
        end
        return S.accepting(g, st)
    end
    @test accepts("root ::= \"ab\" [0-9]+", "ab12")
    @test !accepts("root ::= \"ab\" [0-9]+", "ab")
    @test !accepts("root ::= \"ab\" [0-9]+", "abx")
    @test accepts("root ::= (\"a\" | \"b\"){2,3}", "aba")
    @test !accepts("root ::= (\"a\" | \"b\"){2,3}", "abab")
    @test !accepts("root ::= (\"a\" | \"b\"){2,3}", "a")
    @test accepts("root ::= [^x]* \"x\"", "h\u00e9llo\u20acx")
    @test accepts("root ::= \"\" ", "")
    @test accepts("root ::= \"a\" | ", "")
    @test accepts("root ::= .+", "any \u20ac text")
    @test accepts("root ::= [\\x00-\\x1F]", "\x01")
    @test accepts("root ::= [^\\x00-\\x1F]", "\u00e9")
    @test accepts("root ::= \"é\" | \"€\"", "€") && !accepts("root ::= \"é\"", "€")

    # A partial character is allowed exactly when it can still become one the grammar accepts.
    g = F.compile("root ::= \"€\"")
    m = S.compute_mask(g, t, g.initial)
    @test S.testbit(m, 0xe2) && !S.testbit(m, 0xe3) && !S.testbit(m, UInt8('a')) && !S.testbit(m, 0xc3)
    @test S.testbit(m, 256 + findfirst(==("€"), F.WORDS) - 1) # the whole character as one token
    half = 255 + findfirst(==("\u00e2\u0082"), F.WORDS)
    @test S.testbit(m, half)
    s = S.accept_token(g, t, g.initial, half)
    @test s != 0 && !S.accepting(g, s)
    m = S.compute_mask(g, t, s)
    @test S.testbit(m, 0xac) && !S.testbit(m, 0xad) && !S.testbit(m, UInt8('a'))
    # Overlong and invalid UTF-8 never match.
    g2 = F.compile("root ::= [\\x00-\\x7F]")
    @test iszero(S.accept_token(g2, t, g2.initial, 0xc0))

    # End of generation exactly when the grammar accepts.
    g = F.compile("root ::= \"ab\"")
    @test !S.testbit(S.compute_mask(g, t, g.initial), F.EOS)
    @test iszero(S.accept_token(g, t, g.initial, F.EOS))
    s = S.accept_token(g, t, g.initial, 255 + findfirst(==("ab"), F.WORDS))
    @test S.testbit(S.compute_mask(g, t, s), F.EOS)
    @test S.accept_token(g, t, s, F.EOS) == s
    # Once the grammar is complete only the end token is left.
    @test F.allowed_by_mask(g, t, s) == [F.EOS]

    # Tokens in the grammar.
    think = 255 + findfirst(==("<think>"), F.WORDS)
    g = F.compile("root ::= <think> [a-b]+ </think>")
    @test F.allowed_by_mask(g, t, g.initial) == F.allowed_by_trying(g, t, g.initial)
    s = S.accept_token(g, t, g.initial, think)
    @test s != 0
    ids = F.allowed_by_mask(g, t, s)
    @test ids == F.allowed_by_trying(g, t, s)
    closing = 255 + findfirst(==("</think>"), F.WORDS)
    @test UInt8('a') in ids && !(UInt8('c') in ids) && !(closing in ids) # at least one character first
    s = S.accept_token(g, t, s, UInt8('a'))
    ids = F.allowed_by_mask(g, t, s)
    @test ids == F.allowed_by_trying(g, t, s)
    @test UInt8('b') in ids && closing in ids # then characters or the closing token
    s = S.accept_token(g, t, s, closing)
    @test S.accepting(g, s) && F.allowed_by_mask(g, t, s) == [F.EOS]
    g = F.compile("root ::= !<think> \"x\"")
    @test iszero(S.accept_token(g, t, g.initial, think)) && !iszero(S.accept_token(g, t, g.initial, UInt8('y')))
    @test F.allowed_by_mask(g, t, g.initial) == F.allowed_by_trying(g, t, g.initial)
    @test !(F.EOS in F.allowed_by_mask(g, t, g.initial)) # an end token is never allowed outside accepting states

    # The mask of a state equals trying every token, over random walks of several grammars.
    texts = [
        read(joinpath(@__DIR__, "grammars", "json.gbnf"), String),
        read(joinpath(@__DIR__, "grammars", "arithmetic.gbnf"), String),
        read(joinpath(@__DIR__, "grammars", "list.gbnf"), String),
        "root ::= (\"ab\" | \"abc\" | \"a\" [bc] \"d\")+ \"€\"? ( \"é\" | [^a-z]){0,3}",
        "root ::= [^\"]* \"\\\"\" [\\u20ac-\\u2fff] .",
    ]
    rng = F.Lcg(1)
    for text in texts
        g = F.compile(text)
        for walk in 1:6
            state = g.initial
            for step in 1:60
                @test F.allowed_by_mask(g, t, state) == F.allowed_by_trying(g, t, state)
                ids = filter(!=(F.EOS), F.allowed_by_mask(g, t, state))
                isempty(ids) && break
                id = F.pick(rng, ids)
                state = S.accept_token(g, t, state, id)
            end
        end
    end
end

@testitem "grammar: the mask cache shares equal masks and evicts the least recently used" setup = [GrammarFixtures] begin
    using AnviLLMServer
    const S = AnviLLMServer
    const F = GrammarFixtures
    t = F.trie()
    g = F.compile("root ::= \"a\" \"b\" \"c\" \"d\"")
    states = Int32[g.initial]
    for b in "abc"
        push!(states, S.accept_token(g, t, states[end], UInt8(b)))
    end
    entries = [S.mask_for!(g, t, s) for s in states[1:3]]
    @test g.masks_built == 3
    @test S.mask_for!(g, t, g.initial) === entries[1] && g.masks_built == 3 # cached by state
    # States with the same allowed tokens share one entry: a loop over one character.
    g = F.compile("root ::= [a-c]+")
    s1 = S.accept_token(g, t, g.initial, UInt8('a'))
    s2 = S.accept_token(g, t, s1, UInt8('b'))
    e1, e2 = S.mask_for!(g, t, s1), S.mask_for!(g, t, s2)
    @test e1 === e2
    # No token allowed is an error.
    g = F.compile("root ::= <[99999]>")
    @test_throws "allows no token" S.mask_for!(g, t, g.initial)
end

@testitem "JSON schema to GBNF: llama.cpp's test cases" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    cases = JSON.parse(read(joinpath(@__DIR__, "data", "json_schema_cases.json"), String))
    @test length(cases) >= 80
    # llama.cpp's test normalization: trim, and drop the indentation of every line.
    norm(s) = replace(strip(s), r"(^|\n)[ \t]+" => s"\1")
    for c in cases
        schema = JSON.parse(c["schema"])
        if c["status"] == "failure"
            @test_throws S.GrammarError S.json_schema_to_gbnf(schema)
        else
            actual = S.json_schema_to_gbnf(schema)
            @test (c["name"], norm(actual)) == (c["name"], norm(c["expected"]))
            # The expectation is itself a grammar the parser accepts.
            @test haskey(S.parse_gbnf(actual).names, "root")
        end
    end
end

@testitem "JSON schema to GBNF: errors" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    conv(s) = S.json_schema_to_gbnf(JSON.parse(s))
    @test_throws "unrecognized type" conv("""{"type": "nope"}""")
    @test_throws "only references into the same document" conv("""{"\$ref": "http://x/y"}""")
    @test_throws "cannot resolve" conv("""{"\$ref": "#/\$defs/missing"}""")
    @test_throws "schema must be an object" conv("true")
    @test_throws "minItems must be a non-negative integer" conv("""{"type": "array", "minItems": -1}""")
    @test_throws "enum must be a non-empty array" conv("""{"enum": []}""")
    @test_throws "type must not be empty" conv("""{"type": []}""")
    @test_throws "nested more than 128 levels" conv(foldl((s, _) -> """{"type": "array", "items": $s}""", 1:200; init = """{"type": "string"}"""))
    # Keywords outside llama.cpp's subset are ignored.
    @test conv("""{"type": "string", "uniqueItems": true, "not": {"type": "null"}}""") == conv("""{"type": "string"}""")
end

@testitem "JSON schema to GBNF: derived texts validate against the schema" setup = [GrammarFixtures] begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    const F = GrammarFixtures
    t = F.trie()

    # A validator for the schema keywords the converter supports.
    function valid(schema, v, root)
        schema isa Bool && return schema
        haskey(schema, "\$ref") && return valid(resolve(root, schema["\$ref"]), v, root)
        haskey(schema, "anyOf") && return any(s -> valid(s, v, root), schema["anyOf"])
        haskey(schema, "oneOf") && return any(s -> valid(s, v, root), schema["oneOf"])
        haskey(schema, "allOf") && return all(s -> valid(s, v, root), schema["allOf"])
        haskey(schema, "const") && return v == schema["const"]
        haskey(schema, "enum") && return any(==(v), schema["enum"])
        ty = get(schema, "type", nothing)
        if ty isa AbstractVector
            return any(x -> valid(Dict{String, Any}(schema..., "type" => x), v, root), ty)
        end
        if ty == "object" || (isnothing(ty) && (haskey(schema, "properties")))
            v isa AbstractDict || return false
            props = get(schema, "properties", Dict())
            for r in get(schema, "required", String[])
                haskey(v, r) || return false
            end
            for (k, x) in v
                if haskey(props, k)
                    valid(props[k], x, root) || return false
                else
                    ap = get(schema, "additionalProperties", true)
                    ap === false && return false
                    ap isa AbstractDict && !valid(ap, x, root) && return false
                end
            end
            return true
        elseif ty == "array"
            v isa AbstractVector || return false
            length(v) >= get(schema, "minItems", 0) || return false
            length(v) <= get(schema, "maxItems", typemax(Int)) || return false
            items = get(schema, "items", nothing)
            items isa AbstractVector && return length(v) == length(items) && all(valid(items[i], v[i], root) for i in eachindex(v))
            return isnothing(items) || all(x -> valid(items, x, root), v)
        elseif ty == "string"
            v isa AbstractString || return false
            length(v) >= get(schema, "minLength", 0) || return false
            length(v) <= get(schema, "maxLength", typemax(Int)) || return false
            haskey(schema, "pattern") && return occursin(Regex(schema["pattern"]), v)
            return true
        elseif ty == "integer"
            (v isa Integer && !(v isa Bool)) || return false
            haskey(schema, "minimum") && v < schema["minimum"] && return false
            haskey(schema, "maximum") && v > schema["maximum"] && return false
            haskey(schema, "exclusiveMinimum") && v <= schema["exclusiveMinimum"] && return false
            haskey(schema, "exclusiveMaximum") && v >= schema["exclusiveMaximum"] && return false
            return true
        elseif ty == "number"
            return v isa Real && !(v isa Bool)
        elseif ty == "boolean"
            return v isa Bool
        elseif ty == "null"
            return isnothing(v)
        end
        return true
    end
    resolve(root, ref) = foldl((n, k) -> n[k], split(ref, "/")[2:end]; init = root)

    schemas = [
        """{"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0, "maximum": 120}, "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3}, "nick": {"type": "string"}}, "required": ["name", "age"], "additionalProperties": false}""",
        """{"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "ok": {"type": "boolean"}}, "required": ["id", "ok"]}, "minItems": 1, "maxItems": 3}""",
        """{"enum": ["red", "green", 3, null, {"a": 1}]}""",
        """{"type": "object", "properties": {"color": {"enum": ["red", "green"]}, "n": {"type": "number"}, "o": {"type": "object", "properties": {"x": {"type": "null"}, "y": {"const": "k"}}, "required": ["x", "y"], "additionalProperties": false}}, "required": ["color", "o"], "additionalProperties": false}""",
        """{"type": "string", "pattern": "^[a-z]{2,4}-[0-9]+\$"}""",
        """{"type": "string", "minLength": 2, "maxLength": 5}""",
        """{"type": "integer", "minimum": -20, "maximum": 130}""",
        """{"type": "integer", "exclusiveMinimum": 9}""",
        """{"anyOf": [{"type": "integer", "maximum": 5}, {"type": "string", "maxLength": 3}, {"type": "boolean"}]}""",
        """{"type": ["string", "null"], "maxLength": 4}""",
        """{"type": "array", "prefixItems": [{"type": "integer", "minimum": 0, "maximum": 9}, {"type": "string", "maxLength": 3}]}""",
        """{"\$ref": "#/\$defs/node", "\$defs": {"node": {"type": "object", "properties": {"v": {"type": "integer", "minimum": 0, "maximum": 9}, "next": {"anyOf": [{"type": "null"}, {"\$ref": "#/\$defs/node"}]}}, "required": ["v"], "additionalProperties": false}}}""",
        """{"type": "object", "additionalProperties": {"type": "boolean"}}""",
        """{"allOf": [{"type": "object", "properties": {"p": {"type": "integer", "minimum": 0, "maximum": 9}}, "required": ["p"]}, {"type": "object", "properties": {"q": {"type": "boolean"}}, "required": ["q"]}]}""",
        """{"type": "object"}""",
        """{}""",
    ]
    rng = F.Lcg(7)
    for text in schemas
        schema = JSON.parse(text)
        g = F.compile(S.json_schema_to_gbnf(schema))
        done = 0
        for k in 1:12
            out = F.derive(g, t, rng; stop = 0.7)
            isnothing(out) && continue
            done += 1
            v = try
                JSON.parse(out)
            catch err
                error("not JSON: $(repr(out)) for $text")
            end
            @test (text, out, valid(schema, v, schema)) == (text, out, true)
        end
        @test done >= 3
    end
end

@testitem "constraint: request fields resolve as llama.cpp's chat endpoint does" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    parse(s) = JSON.parse(s)
    rc(s; default = nothing) = S.request_constraint(parse(s), default)
    # Whether `f` throws an `ApiError` whose message holds `msg`.
    throws(msg, f) = try
        f()
        false
    catch err
        err isa S.ApiError && occursin(msg, err.message)
    end
    @test isnothing(rc("{}"))
    @test isnothing(rc("""{"grammar": ""}"""))
    @test isnothing(rc("""{"response_format": {"type": "text"}}"""))
    @test isnothing(rc("""{"response_format": {}}"""))
    @test rc("""{"grammar": "root ::= \\"a\\""}""").kind === :grammar
    @test rc("""{"grammar": "root ::= \\"a\\""}""").grammar == "root ::= \"a\""
    c = rc("""{"json_schema": {"type": "string"}}""")
    @test c.kind === :json_schema && c.schema == parse("""{"type": "string"}""")
    # An empty schema means any object.
    @test rc("""{"json_schema": {}}""").schema == parse("""{"type": "object"}""")
    @test rc("""{"response_format": {"type": "json_object"}}""").schema == parse("""{"type": "object"}""")
    @test rc("""{"response_format": {"type": "json_object", "schema": {"type": "array"}}}""").schema == parse("""{"type": "array"}""")
    @test rc("""{"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "integer"}}}}""").schema == parse("""{"type": "integer"}""")
    @test rc("""{"response_format": {"type": "json_schema", "schema": {"type": "integer"}}}""").schema == parse("""{"type": "integer"}""")
    @test rc("""{"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}}""").schema == parse("""{"type": "object"}""")
    # A schema in the body stays when json_object carries none.
    @test rc("""{"json_schema": {"type": "string"}, "response_format": {"type": "json_object"}}""").schema == parse("""{"type": "string"}""")
    @test rc("""{"json_schema": {"type": "string"}, "response_format": {"type": "json_object", "schema": {"type": "integer"}}}""").schema == parse("""{"type": "integer"}""")
    # The default applies when the request names nothing.
    d = S.Constraint("root ::= \"d\"")
    @test rc("{}"; default = d) === d
    @test rc("""{"grammar": "root ::= \\"a\\""}"""; default = d).grammar == "root ::= \"a\""
    @test rc("""{"response_format": {"type": "text"}}"""; default = d) === d
    # A response_format wins over a grammar, as in llama.cpp.
    @test rc("""{"response_format": {"type": "json_object"}, "grammar": "root ::= \\"a\\""}""").kind === :json_schema
    # Errors.
    @test throws("Cannot use both json_schema and grammar", () -> rc("""{"json_schema": {}, "grammar": "root ::= \\"a\\""}"""))
    @test throws("response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: xml", () -> rc("""{"response_format": {"type": "xml"}}"""))
    @test throws("'grammar' must be a string", () -> rc("""{"grammar": 3}"""))
    @test throws("'response_format' must be an object", () -> rc("""{"response_format": "json"}"""))
    # Tools and a grammar do not mix, unless the tools are off.
    body(extra) = """{"messages": [{"role": "user", "content": "hi"}], $extra}"""
    tool = """"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]"""
    @test throws("Cannot use custom grammar constraints with tools.", () -> S.gen_spec(parse(body("""$tool, "grammar": "root ::= \\"a\\"" """))))
    @test S.gen_spec(parse(body("""$tool, "tool_choice": "none", "grammar": "root ::= \\"a\\"" """))).constraint.kind === :grammar
    # A schema constrains the reply and the tools are not parsed from it.
    spec = S.gen_spec(parse(body("""$tool, "response_format": {"type": "json_object"} """)))
    @test spec.constraint.kind === :json_schema && isempty(spec.tools)
    # The default constraint does not apply to a request that can call tools.
    @test isnothing(S.gen_spec(parse(body(tool)); default_constraint = d).constraint)
    @test S.gen_spec(parse(body("\"stream\": false")); default_constraint = d).constraint === d
end

@testitem "constraint: a schema's grammar allows the model's reasoning first" setup = [GrammarFixtures] begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    const F = GrammarFixtures
    t = F.trie()
    c = S.Constraint(Val(:json_schema), JSON.parse("""{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false}"""))
    function accepts(text, input)
        g = F.compile(text)
        st = g.initial
        for b in codeunits(input)
            st = S.accept_token(g, t, st, b)
            iszero(st) && return false
        end
        return S.accepting(g, st)
    end
    json = "{\"a\": 12}"
    # Plain format: the JSON, or in a fence; nothing else.
    plain = S.constraint_grammar(c, S.PlainReply(), "")
    @test accepts(plain, json) && accepts(plain, "  " * json * "\n")
    @test accepts(plain, "```json\n" * json * "\n```")
    @test !accepts(plain, "<think>x</think>" * json) && !accepts(plain, "Sure: " * json) && !accepts(plain, "{\"a\": \"x\"}")
    # Qwen: the generation prompt opened the reasoning, so the reply is the rest of it, then the JSON.
    open = S.constraint_grammar(c, S.QwenReply(), "<|im_start|>assistant\n<think>\n")
    @test accepts(open, "I think <this> works.\n</think>\n\n" * json)
    @test accepts(open, "</think>" * json) && accepts(open, "\n</think>\n```json\n" * json * "\n```")
    @test !accepts(open, json) && !accepts(open, "a</thin</think>x" * json)
    @test !accepts(open, "a</think>" * json * "x")
    # Thinking off: the generation prompt wrote a whole block, so none follows.
    closed = S.constraint_grammar(c, S.QwenReply(), "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    @test accepts(closed, json) && accepts(closed, "\n" * json)
    @test !accepts(closed, "<think>again</think>\n" * json) && !accepts(closed, "thinking</think>" * json)
    # A template that writes no block leaves the model to open one.
    none = S.constraint_grammar(c, S.QwenReply(), "<|im_start|>assistant\n")
    @test accepts(none, json) && accepts(none, "<think>hm</think>\n" * json) && !accepts(none, "hm</think>" * json)
    # Gemma.
    g = S.constraint_grammar(c, S.GemmaReply(), "<|turn>model\n")
    @test accepts(g, json) && accepts(g, "<|channel>thought\nhm<channel|>" * json) && !accepts(g, "<|channel>thought\nhm" * json)
    # Mistral: the model opens its own block, or none.
    m = S.constraint_grammar(c, S.MistralReply(), "")
    @test accepts(m, json) && accepts(m, "[THINK]hm <this>[/THINK]" * json) && accepts(m, "[THINK]hm[/THINK]\n```json\n" * json * "\n```")
    @test !accepts(m, "hm[/THINK]" * json) && !accepts(m, "[THINK]hm" * json) && !accepts(m, "[THINK]a[/THINK]b[/THINK]" * json)
    # A user grammar is used as written.
    @test S.constraint_grammar(S.Constraint("root ::= \"a\""), S.QwenReply(), "<think>\n") == "root ::= \"a\""
    @test_throws "not supported with this model's reply format" S.constraint_grammar(c, S.MuseReply(), "")
    @test_throws "JSON schema conversion failed" S.constraint_grammar(S.Constraint(Val(:json_schema), JSON.parse("""{"type": "nope"}""")), S.PlainReply(), "")
end

@testitem "command line: grammar and JSON schema options" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer
    path, options = S.parse_serve_args(["model.gguf", "--grammar", "root ::= \"a\""])
    @test options[:constraint].kind === :grammar
    _, options = S.parse_serve_args(["model.gguf", "-j", """{"type": "object"}"""])
    @test options[:constraint].kind === :json_schema && options[:constraint].schema == JSON.parse("""{"type": "object"}""")
    mktempdir() do dir
        gf = joinpath(dir, "g.gbnf")
        write(gf, "root ::= [0-9]+\n")
        sf = joinpath(dir, "s.json")
        write(sf, """{"type": "integer"}""")
        _, options = S.parse_serve_args(["model.gguf", "--grammar-file", gf])
        @test options[:constraint].grammar == "root ::= [0-9]+\n"
        _, options = S.parse_serve_args(["model.gguf", "-jf", sf])
        @test options[:constraint].schema == JSON.parse("""{"type": "integer"}""")
        # The last one wins.
        _, options = S.parse_serve_args(["model.gguf", "--json-schema-file=$sf", "--grammar-file", gf])
        @test options[:constraint].kind === :grammar
        _, options = S.parse_serve_args(["model.gguf", "-jf=$sf"])
        @test options[:constraint].schema == JSON.parse("""{"type": "integer"}""")
        @test_throws "no such file" S.parse_serve_args(["model.gguf", "--grammar-file", joinpath(dir, "none")])
    end
    @test_throws "Undefined rule identifier" S.parse_serve_args(["model.gguf", "--grammar", "root ::= x"])
    @test_throws "not valid JSON" S.parse_serve_args(["model.gguf", "-j", "{"])
    _, options = S.parse_serve_args(["model.gguf", "-j={\"type\": \"integer\"}"])
    @test options[:constraint].schema == JSON.parse("""{"type": "integer"}""")
    @test_throws "unrecognized type" S.parse_serve_args(["model.gguf", "-j", """{"type": "nope"}"""])
    # A grammar that names tokens by text parses once the vocabulary is there.
    _, options = S.parse_serve_args(["model.gguf", "--grammar", "root ::= <think> \"a\""])
    @test options[:constraint].kind === :grammar
    @test occursin("-j, --json-schema", S.USAGE) && occursin("--grammar-file", S.USAGE)
end

@testitem "constraint: a schema's JSON is the reply content, without its fence or the space around it" begin
    using AnviLLMServer
    const S = AnviLLMServer
    for json in ("{\"a\": [1, 2]}", "{\"a\": \"x``y \"}", "[ ]", "\"` \"")
        for text in ("```json\n$json\n```", "  ```json $json ```  ", json, " $json \n", "```json\n$json", "```json$json```")
            @test S.unfence(text, false) == json
            # A longer text never takes back what a shorter one gave, and what it gives is the JSON's start.
            previous = ""
            for k in 0:ncodeunits(text)
                partial = S.unfence(text[1:k], true)
                @test startswith(partial, previous) && startswith(json, partial)
                previous = partial
            end
        end
    end
    @test S.unfence("", false) == "" && S.unfence("``", true) == ""
    spec = (; constraint = S.Constraint(Val(:json_schema), Dict("type" => "object")))
    reply = S.ParsedReply("thinking", "```json\n{}\n```", S.ToolCall[])
    @test S.constrained_reply(spec, reply, false).content == "{}" && S.constrained_reply(spec, reply, false).reasoning == "thinking"
    @test S.constrained_reply((; constraint = nothing), reply, false) === reply
    @test S.constrained_reply((; constraint = S.Constraint("root ::= \"a\"")), reply, false) === reply
end

@testitem "grammar: a negated class decides a complete character by its code point" setup = [GrammarFixtures] begin
    using AnviLLMServer
    const S = AnviLLMServer
    const F = GrammarFixtures
    t = F.trie()
    euro = F.token_id("€") # U+20AC, bytes E2 82 AC, shares its lead byte with U+20B0-U+2FFF
    split = F.token_id("â\u0082") # the first two bytes of the character
    g = F.compile("root ::= [^\\u20b0-\\u2fff]+")
    @test !iszero(S.accept_token(g, t, g.initial, euro))
    @test euro in F.allowed_by_mask(g, t, g.initial)
    # A token that ends inside the character is rejected when the class overlaps its completions, as in llama.cpp.
    @test iszero(S.accept_token(g, t, g.initial, split))
    @test !(split in F.allowed_by_mask(g, t, g.initial))
    @test F.allowed_by_mask(g, t, g.initial) == F.allowed_by_trying(g, t, g.initial)
    # The excluded characters stay excluded.
    g2 = F.compile("root ::= [^\\u20ac-\\u2fff]+")
    @test iszero(S.accept_token(g2, t, g2.initial, euro))
    # A positive class takes the same character.
    g3 = F.compile("root ::= [\\u2000-\\u20ff]")
    @test !iszero(S.accept_token(g3, t, g3.initial, euro))
end

@testitem "grammar: a token whose text begins with NUL is never allowed" setup = [GrammarFixtures] begin
    using AnviLLMServer
    const S = AnviLLMServer
    const F = GrammarFixtures
    t = F.trie()
    g = F.compile("root ::= .+")
    @test iszero(S.accept_token(g, t, g.initial, 0))
    @test !(0 in F.allowed_by_mask(g, t, g.initial))
    # A NUL ends a token's text: the bytes after it do not count.
    pieces(id) = id == 256 ? UInt8[0x61, 0x00, 0x62] : F.piece_bytes(id)
    t2 = S.TokenTrie(pieces, F.EOG, F.NVOCAB + 5)
    @test String(t2.bytes[S.piece_range(t2, 256)]) == "a"
end

@testitem "grammar: the mask cache stays within its bound and keeps the newest mask" setup = [GrammarFixtures] begin
    using AnviLLMServer
    const S = AnviLLMServer
    const F = GrammarFixtures
    t = F.trie()
    classes = String[]
    for lo in 1:3, hi in 3:127
        push!(classes, "[\\x0$lo-\\x" * string(hi; base = 16, pad = 2) * "]")
    end
    g = F.compile("root ::= " * join(classes, " "))
    state = Ref(g.initial)
    for _ in classes
        entry = S.mask_for!(g, t, state[])
        @test any(e -> e === entry, g.mask_by_content[S.content_hash(entry.words)])
        state[] = S.accept_token(g, t, state[], 3)
        iszero(state[]) && break
    end
    @test g.masks_built > S.MAX_MASKS
    @test sum(length, values(g.mask_by_content)) <= S.MAX_MASKS
    @test all(e -> any(x -> x === e, g.mask_by_content[S.content_hash(e.words)]), values(g.mask_of))
end
