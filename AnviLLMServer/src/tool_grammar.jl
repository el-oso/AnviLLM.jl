# The grammar that constrains a reply when a request offers tools: what llama.cpp's
# `common_chat_params_init_qwen3_coder`, `_gemma4` and `_muse_glimmer` (common/parsers/) produce
# for the same tools, together with the triggers that start it and the tokens the format keeps.
#
# `tool_choice` `auto` gives a lazy grammar: the reply is free until a trigger appears in it,
# and the grammar then takes over from the trigger's start. `required` gives a grammar that holds
# from the start of the reply. With `parallel_tool_calls` false the grammar allows a single call.

# --- what a schema accepts ------------------------------------------------------------------

const TYPE_NULL, TYPE_BOOLEAN, TYPE_NUMBER, TYPE_INTEGER, TYPE_STRING, TYPE_ARRAY, TYPE_OBJECT = UInt8.(1 .<< (0:6))
const ALL_TYPES = UInt8(0x7f)

function json_type(v)
    isnothing(v) && return TYPE_NULL
    v isa Bool && return TYPE_BOOLEAN
    v isa Integer && return TYPE_INTEGER
    v isa Real && return TYPE_NUMBER
    v isa AbstractString && return TYPE_STRING
    v isa AbstractVector && return TYPE_ARRAY
    return TYPE_OBJECT
end

# The JSON types a value matching `s` can have (`common_chat_schema::value_types`); a `$ref` back
# into a schema being visited contributes none.
value_types(s::SNode, visited = Base.IdSet{SNode}(), depth = 0) = value_types_of(s, visited, depth + 1)

function value_types_of(s::SNode, visited, depth)
    depth > SCHEMA_RECURSIVE_LIMIT && throw(GrammarError("JSON schema is nested more than $SCHEMA_RECURSIVE_LIMIT levels deep"))
    s isa AnyNode && return ALL_TYPES
    s isa NullNode && return TYPE_NULL
    s isa BoolNode && return TYPE_BOOLEAN
    s isa NumberNode && return TYPE_NUMBER | TYPE_INTEGER
    s isa IntegerNode && return TYPE_INTEGER
    s isa StringNode && return TYPE_STRING
    s isa Union{ArrayNode, TupleNode} && return TYPE_ARRAY
    s isa ObjectNode && return TYPE_OBJECT
    s isa ConstNode && return json_type(s.value)
    s isa EnumNode && return mapreduce(json_type, |, s.values; init = UInt8(0))
    if s isa RefNode
        t = s.target
        (isnothing(t) || t in visited) && return UInt8(0)
        push!(visited, t)
        types = value_types_of(t, visited, depth + 1)
        delete!(visited, t)
        return types
    end
    s isa AnyOfNode && return mapreduce(c -> value_types_of(c, visited, depth + 1), |, s.children; init = UInt8(0))
    return mapreduce(c -> value_types_of(c, visited, depth + 1), &, s.children; init = ALL_TYPES) # AllOfNode
end

# Whether a value matching `s` can be a string (`common_chat_schema::may_be_string`).
may_be_string(s::SNode, visited = Base.IdSet{SNode}(), depth = 0) = string_possible(s, visited, depth + 1)

function string_possible(s::SNode, visited, depth)
    depth > SCHEMA_RECURSIVE_LIMIT && throw(GrammarError("JSON schema is nested more than $SCHEMA_RECURSIVE_LIMIT levels deep"))
    s isa StringNode && return true
    s isa ConstNode && return s.value isa AbstractString
    s isa EnumNode && return any(v -> v isa AbstractString, s.values)
    if s isa RefNode
        t = s.target
        (isnothing(t) || t in visited) && return false
        push!(visited, t)
        found = string_possible(t, visited, depth + 1)
        delete!(visited, t)
        return found
    end
    s isa AnyOfNode && return any(c -> string_possible(c, visited, depth + 1), s.children)
    if s isa AllOfNode
        # every child must allow a string; a child that accepts anything constrains nothing
        constrained = false
        for c in s.children
            c isa AnyNode && continue
            string_possible(c, visited, depth + 1) || return false
            constrained = true
        end
        return constrained
    end
    return false
end

# --- the tools -------------------------------------------------------------------------------

# The function tools of `tools` with their 0-based positions in the list.
function tool_functions(tools)
    out = Tuple{Int, AbstractDict}[]
    for (i, tool) in enumerate(tools)
        tool isa AbstractDict && get(tool, "type", nothing) == "function" && haskey(tool, "function") || continue
        push!(out, (i - 1, tool["function"]))
    end
    return out
end

# A function's parameter schema; none, or an empty one, means an object without properties.
function tool_parameters(fn::AbstractDict)
    p = get(fn, "parameters", nothing)
    (isnothing(p) || (p isa AbstractDict && isempty(p))) && return JSON.Object{String, Any}("type" => "object", "properties" => JSON.Object{String, Any}())
    return p
end

# The properties of a function's parameters, in schema order, or nothing when they are not an object.
function tool_properties(fn::AbstractDict)
    root = build_schema(tool_parameters(fn))
    return root isa ObjectNode ? root.properties : SProperty[]
end

"""
    ToolGrammar

The constraint a request's tools put on the reply: the GBNF `text`, whether the grammar is `lazy`
(it starts at a trigger), the `triggers` (`:word` for text, `:pattern` for a regular expression),
the `preserved` tokens (texts that are single tokens of the vocabulary the reply parser relies on),
and the text that opens (`thinking_start`) and closes (`thinking_ends`) the reasoning, which a lazy
grammar leaves out.
"""
struct ToolGrammar
    text::String
    lazy::Bool
    triggers::Vector{Pair{Symbol, String}}
    preserved::Vector{String}
    thinking_start::String
    thinking_ends::Vector{String}
end

# Tags of the nodes llama.cpp's parsers mark; they do not appear in a grammar.
tool_open(a, p) = gp_atomic(a, gp_tag(a, "tool-open", p))
tool_close(a, p) = gp_atomic(a, gp_tag(a, "tool-close", p))
tool_name(a, p) = gp_atomic(a, gp_tag(a, "tool-name", p))
tool_args(a, p) = gp_tag(a, "tool-args", p)
tool_arg(a, p) = gp_tag(a, "tool-arg", p)
tool_arg_open(a, p) = gp_atomic(a, gp_tag(a, "tool-arg-open", p))
tool_arg_close(a, p) = gp_atomic(a, gp_tag(a, "tool-arg-close", p))
tool_arg_name(a, p) = gp_atomic(a, gp_tag(a, "tool-arg-name", p))
tool_arg_value(a, p) = gp_tag(a, "tool-arg-value", p)
tool_arg_string_value(a, p) = gp_tag(a, "tool-arg-string-value", p)
tool_node(a, p) = gp_tag(a, "tool", p)
content_node(a, p) = gp_tag(a, "content", p)
reasoning_node(a, p) = gp_tag(a, "reasoning", p)

# Every parser of `parsers` once, in any order (`common_chat_peg_builder::permute`).
function gp_permute(a, prefix, parsers::Vector{Int})
    isempty(parsers) && return gp_eps(a)
    (length(parsers) == 1 || length(parsers) > 6) && return gp_sequence(a, parsers)
    rules = Dict{UInt32, Int}()
    function remaining_of(remaining::UInt32)
        iszero(remaining) && return gp_eps(a)
        haskey(rules, remaining) && return rules[remaining]
        alternatives = gp_choice(a, Int[])
        for i in eachindex(parsers)
            bit = UInt32(1) << (i - 1)
            iszero(remaining & bit) && continue
            rest = remaining_of(remaining & ~bit)
            alternatives = gp_or(a, alternatives, gp_plus(a, parsers[i], rest))
        end
        return rules[remaining] = gp_rule(a, string(prefix, '-', remaining), alternatives)
    end
    return remaining_of(UInt32((1 << length(parsers)) - 1))
end

# --- Qwen3-Coder, Qwen3.5 -------------------------------------------------------------------

const QWEN_GENERATION_PREFIX = "<|im_start|>assistant\n"

function qwen_grammar(tools, choice::Symbol, parallel::Bool, thinking::Bool, compact::Bool = false)
    a = GpArena()
    is_coder = !thinking
    generation_prompt = gp_literal(a, QWEN_GENERATION_PREFIX)
    think_body = gp_until_one_of(a, ["\n</think>", "</think>", "<tool_call>"])
    close_a = gp_or(a, gp_literal(a, "\n</think>"), gp_literal(a, "</think>"))
    think_close = gp_or(a, close_a, gp_peek(a, gp_literal(a, "<tool_call>")))
    extracted = let s = gp_space(a)
        x = gp_lit_plus(a, "<think>", s)
        x = gp_plus(a, x, reasoning_node(a, think_body))
        gp_optional(a, gp_plus(a, x, think_close))
    end
    let s = gp_space(a)
        x = gp_lit_plus(a, "<think>", s)
        x = gp_plus(a, x, think_body)
        gp_optional(a, gp_plus(a, x, think_close))
    end
    reasoning = gp_eps(a)
    thinking && (reasoning = extracted)

    arg_close = tool_arg_close(a, gp_literal(a, "\n</parameter>\n"))
    arg_string = gp_rule(
        a, "xml-arg-string",
        gp_ac(a, gp_plus(a, tool_arg_string_value(a, gp_until(a, "\n</parameter>\n")), arg_close), ["\n</parameter>\n"]),
    )
    tool_choice = gp_choice(a, Int[])
    starts = ["<tool_call>"]
    for (i, fn) in tool_functions(tools)
        name = String(fn["name"])
        is_coder && push!(starts, "<function=$name>")
        required_args, optional_args = Int[], Int[]
        for (j, prop) in enumerate(tool_properties(fn))
            rule_name = "tool-$i-arg-$(j - 1)"
            nm = tool_arg_name(a, gp_literal(a, prop.name))
            arg_open = tool_arg_open(a, gp_plus_lit(a, gp_lit_plus(a, "<parameter=", nm), ">\n"))
            types = value_types(prop.schema)
            arg_value = gp_eps(a)
            if iszero(types & TYPE_STRING)
                json = gp_json(a)
                schema = gp_schema(a, json, rule_name * "-schema", prop.schema)
                arg_value = gp_plus(a, tool_arg_value(a, schema), arg_close)
            elseif types == TYPE_STRING
                arg_value = arg_string
            else
                json_value = gp_choice(a, Int[])
                iszero(types & TYPE_OBJECT) || (json_value = gp_or(a, json_value, gp_json_object(a)))
                iszero(types & TYPE_ARRAY) || (json_value = gp_or(a, json_value, gp_json_array(a)))
                iszero(types & (TYPE_NUMBER | TYPE_INTEGER)) || (json_value = gp_or(a, json_value, gp_json_number(a)))
                iszero(types & TYPE_BOOLEAN) || (json_value = gp_or(a, json_value, gp_json_bool(a)))
                iszero(types & TYPE_NULL) || (json_value = gp_or(a, json_value, gp_json_null(a)))
                typed = gp_atomic(a, gp_plus(a, tool_arg_value(a, json_value), arg_close))
                arg_value = gp_gbnf(a, gp_or(a, typed, arg_string), "xml-arg-string")
            end
            arg_rule = gp_rule(a, rule_name, tool_arg(a, gp_plus(a, arg_open, arg_value)))
            push!(prop.required ? required_args : optional_args, arg_rule)
        end
        args = gp_permute(a, "tool-$i-args", required_args)
        if !isempty(optional_args)
            args = gp_plus(a, args, gp_zero_or_more(a, gp_choice(a, optional_args)))
        end
        open = tool_open(a, gp_plus_lit(a, gp_lit_plus(a, "<function=", tool_name(a, gp_literal(a, name))), ">\n"))
        x = gp_plus(a, open, tool_args(a, args))
        x = gp_plus(a, x, tool_close(a, gp_literal(a, "</function>\n")))
        tool_choice = gp_or(a, tool_choice, gp_rule(a, "tool-$i", tool_node(a, x)))
    end
    min_calls = choice === :required ? 1 : 0
    body = gp_plus_lit(a, tool_choice, "</tool_call>")
    body = gp_plus(a, body, gp_space(a))
    tool_call = gp_rule(a, "tool-call", gp_lit_plus(a, "<tool_call>\n", body))
    tool_call_first = tool_call
    if is_coder
        optional_open = gp_optional(a, gp_literal(a, "<tool_call>\n"))
        tool_call_first = gp_rule(a, "tool-call-first", gp_plus(a, optional_open, body))
    end
    calls = parallel ? gp_plus(a, tool_call_first, gp_zero_or_more(a, tool_call)) : tool_call_first
    tool_calls = gp_trigger_rule(a, "tool-call-root", gp_repeat(a, calls, min_calls, 1))
    content_ends = String[]
    for start in starts
        append!(content_ends, ("\n\n" * start, "\n" * start, start))
    end
    content = content_node(a, gp_until_one_of(a, content_ends))
    x = gp_shift(a, reasoning, content)
    x = gp_shift(a, x, tool_calls)
    root = gp_plus(a, generation_prompt, x)
    gp_build!(a, root)
    lazy = choice === :auto
    text = gp_grammar(a, lazy)
    preserved = ["<tool_call>", "</tool_call>"]
    thinking && append!(preserved, ("<think>", "</think>"))
    return ToolGrammar(
        text, lazy, lazy ? Pair{Symbol, String}[:word => s for s in starts] : Pair{Symbol, String}[], preserved,
        thinking_tags(QwenReply(thinking, compact))...,
    )
end

# --- Gemma 4 --------------------------------------------------------------------------------

# The generic value rules of Gemma 4's argument syntax.
function gemma_value_rules!(a)
    function string_rule()
        q = gp_literal(a, "<|\"|>")
        body = gp_tag(a, "gemma4-string-content", gp_until(a, "<|\"|>"))
        x = gp_plus(a, q, body)
        return gp_rule(a, "gemma4-string", gp_tag(a, "gemma4-string", gp_plus(a, x, gp_literal(a, "<|\"|>"))))
    end
    string_rule()
    gp_rule(a, "gemma4-bool", gp_tag(a, "gemma4-bool", gp_json_bool(a)))
    gp_rule(a, "gemma4-null", gp_tag(a, "gemma4-null", gp_json_null(a)))
    gp_rule(a, "gemma4-number", gp_tag(a, "gemma4-number", gp_json_number(a)))
    key_name(p) = gp_tag(a, "gemma4-dict-key-name", p)
    function quoted(q, class)
        l = gp_literal(a, q)
        x = gp_plus(a, l, key_name(gp_chars(a, class, 1, -1)))
        return gp_plus(a, x, gp_literal(a, q))
    end
    let
        l = gp_literal(a, "<|\"|>")
        x = gp_plus(a, l, key_name(gp_until(a, "<|\"|>")))
        alt1 = gp_plus(a, x, gp_literal(a, "<|\"|>"))
        alt2 = quoted("\"", "[^\"]")
        alt3 = quoted("'", "[^']")
        alt4 = key_name(gp_chars(a, "[^:}]", 1, -1))
        alts = gp_choice(a, [alt1, alt2, alt3, alt4])
        gp_rule(a, "gemma4-dict-key", gp_tag(a, "gemma4-dict-key", gp_plus_lit(a, alts, ":")))
    end
    let
        k = gp_ref(a, "gemma4-dict-key")
        s = gp_space(a)
        x = gp_plus(a, k, s)
        x = gp_plus(a, x, gp_ref(a, "gemma4-value"))
        gp_rule(a, "gemma4-dict-kv", gp_tag(a, "gemma4-dict-kv", x))
    end
    gp_rule(a, "gemma4-dict") do
        ws = gp_space(a)
        member = gp_ref(a, "gemma4-dict-kv")
        rest = gp_zero_or_more(a, gp_sequence(a, [gp_literal(a, ","), ws, member]))
        members = gp_sequence(a, [member, rest])
        open = gp_literal(a, "{")
        close = gp_literal(a, "}")
        tail = gp_sequence(a, [members, ws, gp_literal(a, "}")])
        return gp_tag(a, "gemma4-dict", gp_sequence(a, [open, ws, gp_choice(a, [close, tail])]))
    end
    gp_rule(a, "gemma4-array") do
        ws = gp_space(a)
        value = gp_ref(a, "gemma4-value")
        rest = gp_zero_or_more(a, gp_sequence(a, [gp_literal(a, ","), ws, value]))
        elements = gp_sequence(a, [value, rest])
        open = gp_literal(a, "[")
        close = gp_literal(a, "]")
        tail = gp_sequence(a, [elements, ws, gp_literal(a, "]")])
        return gp_tag(a, "gemma4-array", gp_sequence(a, [open, ws, gp_choice(a, [close, tail])]))
    end
    gp_rule(a, "gemma4-value") do
        refs = [gp_ref(a, n) for n in ("gemma4-string", "gemma4-dict", "gemma4-array", "gemma4-number", "gemma4-bool", "gemma4-null")]
        return gp_choice(a, refs)
    end
    return nothing
end

# A parameter schema as arguments in Gemma 4's syntax (`gemma4_schema_parser`): the properties
# in the order the template writes them, nested values following their schemas.
mutable struct GemmaSchema
    const a::GpArena
    const root::String
    depth::Int
    const refs::IdDict{Any, String}
end
GemmaSchema(a, root) = GemmaSchema(a, root, 0, IdDict{Any, String}())

function gemma_shaped(s::SNode)
    s isa RefNode && return !isnothing(s.target)
    s isa AnyOfNode && return any(gemma_shaped, s.children)
    s isa AllOfNode && return length(s.children) == 1 && gemma_shaped(only(s.children))
    return s isa Union{ArrayNode, TupleNode, ObjectNode}
end

function gemma_visit!(g::GemmaSchema, s::SNode, name::String)
    g.depth += 1
    try
        g.depth > SCHEMA_RECURSIVE_LIMIT && throw(GrammarError("JSON schema is nested more than $SCHEMA_RECURSIVE_LIMIT levels deep"))
        s isa RefNode && return gemma_ref!(g, s)
        s isa AnyOfNode && return gemma_any_of!(g, s, name)
        s isa AllOfNode && return gemma_all_of!(g, s, name)
        s isa ArrayNode && return gemma_array!(g, s, name)
        s isa TupleNode && return gemma_tuple!(g, s, name)
        s isa ObjectNode && return gemma_object!(g, s, name)
        return gp_ref(g.a, "gemma4-value")
    finally
        g.depth -= 1
    end
end

# A key as the template writes it (bare), or quoted as the model may write it.
function gemma_key!(g::GemmaSchema, key::String)
    a = g.a
    name() = gp_tag(a, "gemma4-dict-key-name", gp_literal(a, key))
    identifier = !isempty(key) && !isdigit(first(key)) && all(c -> isascii(c) && (isletter(c) || isdigit(c) || c == '_'), key)
    if identifier
        n = name()
        return gp_tag(a, "gemma4-dict-key", gp_plus_lit(a, n, ":"))
    end
    alts = gp_choice(a, Int[])
    if !isempty(key) && !any(c -> c in ":}", key) && !(first(key) in "'\"<")
        alts = gp_or(a, alts, name())
    end
    quoted(q) = (l = gp_literal(a, q); x = gp_plus(a, l, name()); gp_plus(a, x, gp_literal(a, q)))
    alts = gp_or(a, alts, quoted("<|\"|>"))
    '\'' in key || (alts = gp_or(a, alts, quoted("'")))
    '"' in key || (alts = gp_or(a, alts, quoted("\"")))
    return gp_tag(a, "gemma4-dict-key", gp_plus_lit(a, alts, ":"))
end

function gemma_ref!(g::GemmaSchema, s::RefNode)
    a = g.a
    isnothing(s.target) && return gp_ref(a, "gemma4-value")
    haskey(g.refs, s.target) && return gp_ref(a, g.refs[s.target])
    rule = string(g.root, "-ref-", length(g.refs))
    g.refs[s.target] = rule
    return gp_rule(() -> gemma_visit!(g, s.target, rule * "-value"), a, rule)
end

function gemma_any_of!(g::GemmaSchema, s::AnyOfNode, name)
    a = g.a
    gemma_shaped(s) || return gp_ref(a, "gemma4-value")
    length(s.children) == 1 && return gemma_visit!(g, only(s.children), name)
    alts = gp_choice(a, Int[])
    loose = false
    for (i, child) in enumerate(s.children)
        if gemma_shaped(child)
            alts = gp_or(a, alts, gemma_visit!(g, child, string(name, '-', i - 1)))
        else
            loose = true
        end
    end
    loose && (alts = gp_or(a, alts, gp_ref(a, "gemma4-value")))
    return gp_rule(a, name, alts)
end

function gemma_all_of!(g::GemmaSchema, s::AllOfNode, name)
    length(s.children) == 1 && return gemma_visit!(g, only(s.children), name)
    return gp_ref(g.a, "gemma4-value")
end

function gemma_array!(g::GemmaSchema, s::ArrayNode, name)
    a = g.a
    ws = gp_space(a)
    item = gemma_shaped(s.items) ? gemma_visit!(g, s.items, name * "-item") : gp_ref(a, "gemma4-value")
    sep = gp_plus(a, gp_plus(a, gp_literal(a, ","), ws), item)
    elements = gp_plus(a, item, gp_zero_or_more(a, sep))
    open = gp_plus(a, gp_literal(a, "["), ws)
    close = gp_literal(a, "]")
    tail = gp_plus_lit(a, gp_plus(a, elements, ws), "]")
    return gp_rule(a, name, gp_tag(a, "gemma4-array", gp_plus(a, open, gp_or(a, close, tail))))
end

function gemma_tuple!(g::GemmaSchema, s::TupleNode, name)
    a = g.a
    ws = gp_space(a)
    items = gp_sequence(a, Int[])
    for (i, item) in enumerate(s.items)
        i > 1 && (items = gp_plus(a, gp_plus_lit(a, items, ","), ws))
        items = gp_plus(a, items, gemma_visit!(g, item, string(name, '-', i - 1)))
    end
    x = gp_plus(a, gp_plus(a, gp_literal(a, "["), ws), items)
    x = gp_plus(a, x, ws)
    x = gp_plus_lit(a, x, "]")
    return gp_rule(a, name, gp_tag(a, "gemma4-array", x))
end

# The template sorts properties by their names in lowercase ASCII.
ascii_lowercase(s) = String(UInt8[UInt8('A') <= b <= UInt8('Z') ? b + 0x20 : b for b in codeunits(s)])

function gemma_object!(g::GemmaSchema, s::ObjectNode, name)
    a = g.a
    ws = gp_space(a)
    props = sort(s.properties; by = p -> ascii_lowercase(p.name)) # the sort is stable
    if isempty(props)
        isnothing(s.additional) || return gp_ref(a, "gemma4-dict")
        x = gp_plus(a, gp_plus(a, gp_literal(a, "{"), ws), gp_literal(a, "}"))
        return gp_rule(a, name, gp_tag(a, "gemma4-dict", x))
    end
    rest_rule = nothing
    first_rule = nothing
    if !isnothing(s.additional)
        kv = gp_ref(a, "gemma4-dict-kv")
        sep = gp_plus(a, gp_plus(a, gp_literal(a, ","), ws), kv)
        rest_rule = gp_zero_or_more(a, sep)
        first_rule = gp_optional(a, gp_plus(a, kv, rest_rule))
    end
    then_rest(p) = isnothing(rest_rule) ? p : gp_plus(a, p, rest_rule)
    for i in length(props):-1:1
        prop = props[i]
        k = gemma_key!(g, prop.name)
        x = gp_plus(a, k, ws)
        v = gemma_visit!(g, prop.schema, string(name, '-', i - 1))
        kv = gp_tag(a, "gemma4-dict-kv", gp_plus(a, x, v))
        rest_i = then_rest(gp_plus(a, gp_plus(a, gp_literal(a, ","), ws), kv))
        first_i = then_rest(kv)
        if !prop.required
            inner = gp_plus(a, gp_plus(a, gp_literal(a, ","), ws), kv)
            rest_i = then_rest(gp_optional(a, inner))
            first_i = isnothing(first_rule) ? gp_optional(a, first_i) : gp_or(a, first_i, first_rule)
        end
        i > 1 && (rest_rule = gp_rule(a, string(name, "-rest-", i - 1), rest_i))
        first_rule = first_i
    end
    x = gp_plus(a, gp_plus(a, gp_literal(a, "{"), ws), first_rule)
    x = gp_plus(a, x, ws)
    x = gp_plus_lit(a, x, "}")
    return gp_rule(a, name, gp_tag(a, "gemma4-dict", x))
end

function gemma_grammar(tools, choice::Symbol, parallel::Bool)
    a = GpArena()
    start = gp_rule(a, "start", gp_optional(a, gp_literal(a, "<|turn>model\n")))
    let l = gp_literal(a, "<|channel>thought"), s = gp_space(a)
        x = gp_plus(a, l, s)
        x = gp_plus(a, x, reasoning_node(a, gp_until(a, "<channel|>")))
        gp_rule(a, "thought", gp_plus_lit(a, x, "<channel|>"))
    end
    consume_empty = let
        open = gp_literal(a, "<|channel>")
        x = gp_plus(a, open, gp_negate(a, gp_literal(a, "thought")))
        gp_gbnf(a, gp_zero_or_more(a, x), "")
    end
    thought = let
        x = gp_plus(a, gp_peek(a, gp_literal(a, "<|channel>")), consume_empty)
        x = gp_plus(a, x, gp_ref(a, "thought"))
        gp_or(a, x, gp_negate(a, gp_literal(a, "<|channel>")))
    end
    gemma_value_rules!(a)
    tool_choice = gp_choice(a, Int[])
    for (i, fn) in tool_functions(tools)
        name = String(fn["name"])
        args = gp_ref(a, "gemma4-dict")
        try
            root = build_schema(tool_parameters(fn))
            root isa ObjectNode && (args = gemma_visit!(GemmaSchema(a, "tool-$i-args"), root, "tool-$i-args"))
        catch err
            err isa GrammarError || rethrow()
            @warn "tool $name uses the generic argument parser: $(err.message)"
        end
        n = tool_name(a, gp_literal(a, name))
        o = tool_open(a, gp_plus(a, n, gp_peek(a, gp_literal(a, "{"))))
        x = gp_sequence(a, [o, tool_args(a, args)])
        tool_choice = gp_or(a, tool_choice, gp_rule(a, "tool-$i", tool_node(a, x)))
    end
    call = gp_plus_lit(a, gp_lit_plus(a, "<|tool_call>call:", tool_choice), "<tool_call|>")
    tool_call = gp_trigger_rule(a, "tool-call", gp_repeat(a, call, choice === :required ? 1 : 0, parallel ? -1 : 1))
    if choice === :required
        root = gp_plus(a, gp_plus(a, start, thought), tool_call)
    else
        scan = gp_rule(a, "scan-to-toolcall", gp_until(a, "<|tool_call>"))
        content = gp_rule(a, "content", content_node(a, gp_until_one_of(a, ["<|channel>", "<channel|>", "<|tool_call>"])))
        message = gp_rule(a, "message", gp_plus(a, thought, content))
        x = gp_plus(a, start, gp_zero_or_more(a, message))
        x = gp_plus(a, x, scan)
        root = gp_plus(a, x, tool_call)
    end
    gp_build!(a, root)
    lazy = choice === :auto
    return ToolGrammar(
        gp_grammar(a, lazy), lazy, Pair{Symbol, String}[:word => "<|tool_call>"],
        ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|turn>"], thinking_tags(GemmaReply())...,
    )
end

# --- Muse Glimmer ---------------------------------------------------------------------------

# llama.cpp's `muse_dialect::init` (common/parsers/muse.cpp). The grammar is not lazy: every
# message of the turn starts with a recipient, and the grammar allows only `self`, `commentary`,
# `user` and the request's tools. Without a vocabulary, `p.token` is a literal. The nodes are added
# in the order of llama.cpp's build with GCC, which evaluates the right operand of `+`, `<<` and `|`
# and the last argument of a call first.
function muse_tool_grammar(tools, choice::Symbol, parallel::Bool)
    a = GpArena()
    start_token = gp_literal(a, "<|start|>")
    message = gp_literal(a, "<|message|>")
    eom = gp_literal(a, "<|eom|>")
    start = gp_rule(a, "start", gp_plus(a, start_token, gp_literal(a, "assistant")))
    # `recipient + message + body + eom`
    function aside_message(recipient, body)
        body = body(a, gp_until_node(a, eom))
        x = gp_plus(a, gp_literal(a, recipient), message)
        return gp_plus(a, gp_plus(a, x, body), eom)
    end
    gp_rule(a, "analysis", aside_message(" to=self", reasoning_node))
    analysis = gp_ref(a, "analysis")
    preamble = gp_rule(a, "preamble", aside_message(" to=commentary", content_node))
    aside = gp_rule(a, "aside", gp_or(a, analysis, preamble))
    recipient = gp_optional(a, gp_literal(a, " to=user"))
    final_msg = let body = content_node(a, gp_until_node(a, eom))
        gp_rule(a, "final", gp_plus(a, gp_plus(a, recipient, message), body))
    end
    string_value = let close = tool_arg_close(a, gp_literal(a, "</atem:parameter>"))
        gp_through(a, tool_arg_string_value(a, gp_until_node(a, gp_literal(a, "</atem:parameter>"))), close)
    end
    tool_choice = gp_choice(a, Int[])
    for (i, fn) in tool_functions(tools)
        name = String(fn["name"])
        arg_rules = Int[]
        for (j, prop) in enumerate(tool_properties(fn))
            value_parser = gp_eps(a)
            if may_be_string(prop.schema)
                value_parser = string_value
            else
                close = tool_arg_close(a, gp_literal(a, "</atem:parameter>"))
                schema = gp_schema(a, gp_json(a), "tool-$i-arg-$(j - 1)-schema", prop.schema)
                value_parser = gp_plus(a, tool_arg_value(a, schema), close)
            end
            quote_close = gp_literal(a, "\">")
            key = tool_arg_name(a, gp_literal(a, prop.name))
            x = gp_plus(a, gp_plus(a, gp_literal(a, "<atem:parameter name=\""), key), quote_close)
            push!(arg_rules, tool_arg(a, gp_plus(a, tool_arg_open(a, x), value_parser)))
        end
        args = gp_eps(a)
        if !isempty(arg_rules)
            sp = gp_space(a)
            args = gp_zero_or_more(a, gp_plus(a, gp_choice(a, arg_rules), sp))
        end
        open = let n = tool_name(a, gp_literal(a, name))
            x = gp_plus(a, start_token, gp_literal(a, "assistant to="))
            tool_open(a, gp_plus(a, gp_plus(a, x, n), message))
        end
        close = let l = gp_literal(a, "</atem:function_calls>"), sp = gp_space(a)
            tool_close(a, gp_plus(a, gp_plus(a, gp_literal(a, "</atem:invoke>"), sp), l))
        end
        targs = tool_args(a, args)
        head = let sp2 = gp_space(a), inv = gp_literal(a, "<atem:invoke name=\"" * name * "\">"), sp = gp_space(a)
            gp_plus(a, gp_plus(a, gp_plus(a, gp_literal(a, "<atem:function_calls>"), sp), inv), sp2)
        end
        body = gp_rule(a, "tool-$i", gp_shift(a, gp_shift(a, head, targs), close))
        tool_choice = gp_or(a, tool_choice, gp_plus(a, open, body))
    end
    more = parallel ? gp_zero_or_more(a, gp_plus(a, eom, tool_choice)) : gp_eps(a)
    tool_calls = gp_rule(a, "tool-calls", gp_plus(a, tool_choice, more))
    root = if choice === :required
        # One reasoning message at most before the calls.
        gp_plus(a, gp_optional(a, gp_plus(a, start, analysis)), tool_calls)
    else
        trailing = gp_optional(a, gp_plus(a, eom, tool_calls))
        answer = gp_or(a, tool_calls, gp_plus(a, gp_plus(a, start, final_msg), trailing))
        gp_plus(a, gp_zero_or_more(a, gp_plus(a, start, aside)), answer)
    end
    gp_build!(a, root)
    return ToolGrammar(
        gp_grammar(a, false), false, Pair{Symbol, String}[],
        ["<|start|>", "<|message|>", "<|eom|>", "<atem:function_calls>", "<atem:invoke", "<atem:parameter", "</atem:parameter>", "</atem:invoke>", "</atem:function_calls>"],
        thinking_tags(MuseReply())...,
    )
end

"""
    tool_grammar(format, tools, choice, parallel) -> Union{Nothing, ToolGrammar}

The grammar, triggers and preserved tokens llama.cpp makes for a reply of `format` to a request
with `tools` (OpenAI tool objects), a `choice` of `:auto`, `:required` or `:none`, and
`parallel` calls allowed or not; `nothing` when no grammar applies: no tools, `:none`, or a
format whose calls the server does not constrain. Throws [`GrammarError`](@ref) for a tool
whose parameters are not a schema it can convert.
"""
function tool_grammar(format::ReplyFormat, tools, choice::Symbol, parallel::Bool)
    (isempty(tools) || choice === :none) && return nothing
    format isa QwenReply && return qwen_grammar(tools, choice, parallel, format.thinking, format.compact)
    format isa GemmaReply && return gemma_grammar(tools, choice, parallel)
    format isa MuseReply && return muse_tool_grammar(tools, choice, parallel)
    return nothing
end
