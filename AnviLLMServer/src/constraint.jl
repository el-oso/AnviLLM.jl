# Constrained output as a request asks for it: a GBNF `grammar`, a `json_schema`, or a
# `response_format`, resolved as llama-server's chat endpoint does (tools/server/server-common.cpp),
# and turned into the GBNF text the decoder runs.

"""
    Constraint

What constrains a reply: a GBNF grammar (`kind == :grammar`, `grammar` is its text) or a JSON
schema (`kind == :json_schema`, `schema` is the parsed schema).
"""
struct Constraint
    kind::Symbol
    grammar::String
    schema::Any
end

Constraint(grammar::AbstractString) = Constraint(:grammar, String(grammar), nothing)
Constraint(::Val{:json_schema}, schema) = Constraint(:json_schema, "", schema)

# An absent, null, empty-string or empty-object JSON value, as nlohmann's `empty()` sees it.
is_empty_json(v) = isnothing(v) || ((v isa AbstractString || v isa AbstractDict || v isa AbstractVector) && isempty(v))

"""
    request_constraint(body, default) -> Union{Nothing, Constraint}

The constraint a chat request's `grammar`, `json_schema` and `response_format` ask for, or
`default` when it asks for none. As in llama.cpp, `{"type": "json_object"}` constrains the
reply to a JSON object, or to the `schema` it carries; `{"type": "json_schema"}` to its
`json_schema.schema` (or `schema`); an empty schema means any object; `json_schema` with
`grammar` is an error, but a `response_format` wins over a `grammar`.
"""
function request_constraint(body::AbstractDict, default)
    schema = get(body, "json_schema", nothing)
    grammar = get(body, "grammar", "")
    grammar isa AbstractString || throw(bad_request("'grammar' must be a string"))
    !isnothing(schema) && !isempty(grammar) && throw(bad_request("Cannot use both json_schema and grammar"))
    format_schema = false
    rf = get(body, "response_format", nothing)
    if !isnothing(rf)
        rf isa AbstractDict || throw(bad_request("'response_format' must be an object"))
        type = get(rf, "type", "")
        type isa AbstractString || throw(bad_request("response_format type must be a string"))
        if type == "json_object"
            if haskey(rf, "schema") || is_empty_json(schema)
                schema = get(rf, "schema", obj())
                format_schema = true
            end
        elseif type == "json_schema"
            if haskey(rf, "json_schema")
                wrapper = rf["json_schema"]
                wrapper isa AbstractDict || throw(bad_request("response_format.json_schema must be an object"))
                schema = get(wrapper, "schema", obj())
            else
                schema = get(rf, "schema", obj())
            end
            format_schema = true
        elseif !isempty(type) && type != "text"
            throw(bad_request("response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: $type"))
        end
    end
    schema isa AbstractDict && isempty(schema) && (schema = obj("type" => "object"))
    isnothing(schema) || return Constraint(Val(:json_schema), schema)
    isempty(grammar) || return Constraint(grammar)
    return default
end

# --- the grammar text ---------------------------------------------------------------------

# The tags that open and close the reasoning of a reply format, or `nothing`.
reasoning_tags(::ReplyFormat) = nothing
reasoning_tags(::QwenReply) = ("<think>", "</think>")
reasoning_tags(::GemmaReply) = ("<|channel>thought", "<channel|>")
reasoning_tags(::MistralReply) = ("[THINK]", "[/THINK]")

# The text that opens the reasoning of a reply format and the texts that close it, which a tool grammar's
# reasoning gate and a reasoning budget watch for; the first end tag is the one a spent budget forces. Empty
# for a format without reasoning.
thinking_tags(::ReplyFormat) = ("", String[])
thinking_tags(f::QwenReply) = f.thinking ? ("<think>", f.compact ? ["</think>", "<tool_call>"] : ["\n</think>", "</think>", "<tool_call>"]) : ("", String[])
thinking_tags(::GemmaReply) = ("<|channel>thought", ["<channel|>", "<|tool_call>"])
thinking_tags(::MistralReply) = ("[THINK]", ["[/THINK]", "[TOOL_CALLS]"])
thinking_tags(::MuseReply) = ("<|start|>assistant to=self<|message|>", ["<|eom|>"])

# What the generation prompt did to the reasoning block: `:open` (it began one and left it
# unfinished, so the reply continues it), `:closed` (it wrote a whole one) or `:none`.
function reasoning_state(tags, genprompt::AbstractString)
    i = findlast(tags[1], genprompt)
    isnothing(i) && return :none
    return occursin(tags[2], genprompt[last(i):end]) ? :closed : :open
end

# `ch` as it can be written inside a GBNF character class.
function class_char(ch::Char)
    (isascii(ch) && (isletter(ch) || isdigit(ch))) && return string(ch)
    cp = UInt32(ch)
    cp < 0x80 && return string("\\x", uppercase(string(cp; base = 16, pad = 2)))
    cp < 0x00010000 && return string("\\u", uppercase(string(cp; base = 16, pad = 4)))
    return string("\\U", uppercase(string(cp; base = 16, pad = 8)))
end

# Rules, the first named `prefix`, for the strings that do not contain `s`: the automaton
# of the substring search, every state accepting, with no transition that completes `s`.
function excluding_rules!(c::SchemaConverter, prefix::String, s::String)
    cps = collect(s)
    n = length(cps)
    alphabet = sort!(unique(cps))
    function next(q, ch)
        t = vcat(cps[1:q], ch)
        for k in min(n, q + 1):-1:1
            cps[1:k] == t[(end - k + 1):end] && return k
        end
        return 0
    end
    name(q) = iszero(q) ? prefix : string(prefix, '-', lpad(q, 2, '0'))
    for q in 0:(n - 1)
        buckets = Dict{Int, Vector{Char}}()
        specific = Char[]
        for ch in alphabet
            d = next(q, ch)
            if d == n
                push!(specific, ch)
            elseif !iszero(d)
                push!(get!(() -> Char[], buckets, d), ch)
                push!(specific, ch)
            end
        end
        rhs = "|"
        for d in sort!(collect(keys(buckets)))
            rhs *= string(" [", join(class_char.(buckets[d])), "] ", name(d), " |")
        end
        rhs *= string(" [^", join(class_char.(specific)), "] ", name(0))
        add_rule!(c, name(q), rhs)
    end
    return prefix
end

"""
    constraint_grammar(c::Constraint, format::ReplyFormat, generation_prompt) -> String

The GBNF text that constrains the reply text generated after `generation_prompt`. A grammar
is used as given. A JSON schema becomes, as in llama.cpp, a reply that may open with the
model's reasoning (free text up to its closing tag; when the generation prompt has opened
a block, only the rest of it, and none when it wrote a whole block), then the schema's JSON,
optionally in a ```` ```json ```` fence.
Throws [`GrammarError`](@ref) for a schema that cannot be converted and for a reply format
whose reasoning and calls the grammar cannot place.
"""
function constraint_grammar(c::Constraint, format::ReplyFormat, genprompt::AbstractString)
    c.kind === :grammar && return c.grammar
    format isa MuseReply && throw(GrammarError("json_schema and response_format are not supported with this model's reply format"))
    root = try
        build_schema(c.schema)
    catch err
        err isa GrammarError && throw(GrammarError("JSON schema conversion failed:\n" * err.message))
        rethrow()
    end
    conv = SchemaConverter(false)
    response = visit!(conv, root, "response-format-schema")
    check_errors(conv)
    tags = reasoning_tags(format)
    reasoning = ""
    if !isnothing(tags)
        state = reasoning_state(tags, genprompt)
        if state !== :closed
            body = excluding_rules!(conv, "reasoning-text", tags[2])
            close = format_literal(tags[2])
            reasoning = state === :open ? string(body, ' ', close, ' ') : string('(', format_literal(tags[1]), ' ', body, ' ', close, ")? ")
        end
    end
    add_rule!(
        conv, "root",
        string(reasoning, "space ( \"```json\" space ", response, " space \"```\" | space ", response, " space )"),
    )
    return format_grammar(conv)
end

const JSON_FENCE = "```json"

"""
    unfence(content, partial) -> String

The JSON a schema-constrained reply holds: `content` without the whitespace around it and
without a ```` ```json ```` fence it came in. With `partial`, `content` is a reply still being
written: the text that may yet turn into the fence (or end it) is left out, so the result of
a longer text always starts with that of a shorter one.
"""
function unfence(content::AbstractString, partial::Bool)
    s = lstrip(content)
    if startswith(s, JSON_FENCE)
        s = lstrip(chop(s; head = ncodeunits(JSON_FENCE), tail = 0))
    elseif partial && startswith(JSON_FENCE, s)
        return ""
    end
    s = rstrip(s)
    if endswith(s, "```")
        s = rstrip(chop(s; tail = 3))
    elseif partial
        # One or two backticks may be the start of the closing fence.
        s = rstrip(chopsuffix(chopsuffix(s, "``"), "`"))
    end
    return String(s)
end

# The reply of a request constrained by a schema, without the fence the JSON may have been
# written in.
function constrained_reply(spec, reply::ParsedReply, partial::Bool)
    c = spec.constraint
    (isnothing(c) || c.kind !== :json_schema || isempty(reply.content)) && return reply
    return ParsedReply(reply.reasoning, unfence(reply.content, partial), reply.calls)
end
