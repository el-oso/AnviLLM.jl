# The Muse Glimmer reply format (`MuseReply`), parsed by the same grammar llama.cpp uses for it
# (`muse_dialect::init`, common/parsers/muse.cpp).
#
# An assistant turn is a run of messages, each `<|start|>assistant to=RECIPIENT<|message|>TEXT`
# closed by `<|eom|>` (more messages follow) or `<|eot|>` (end of turn, a stop token that the
# reply text does not hold). The generation prompt is `<|start|>assistant`; the model continues with
#
#   ( to=self<|message|>REASONING<|eom|><|start|>assistant)*      reasoning, and
#   ( to=commentary<|message|>CONTENT<|eom|><|start|>assistant)*  user-visible updates, in any order
#   ( to=user)?<|message|>CONTENT                                  the answer, up to <|eom|>
#   <|eom|><|start|>assistant to=NAME<|message|>CALLS              further calls after an answer
#
# or, instead of an answer, calls: ` to=NAME<|message|><atem:function_calls>` followed by
# `<atem:invoke name="NAME">`, one `<atem:parameter name="KEY">VALUE</atem:parameter>` per
# argument, `</atem:invoke>` and `</atem:function_calls>`. A string-typed parameter's value is the
# literal text; any other is JSON. Several calls are separated by `<|eom|><|start|>assistant`.
# Commentary is content: it is joined to the answer.
#
# The grammar is a small PEG interpreter (`peg_*`) with llama.cpp's three outcomes (match, no
# match, input ends before a decision) so that a text cut anywhere parses to what llama.cpp's
# streaming parser reports. Text that matches neither the answer nor a call of one of the
# request's tools does not parse: it raises an error, as llama-server does. With a vocabulary,
# llama.cpp matches `<|start|>`, `<|message|>` and `<|eom|>` by their special-token ids; this parser
# sees the text alone and matches their text.

struct MuseReply <: ReplyFormat end

# --- PEG interpreter ------------------------------------------------------------------------

struct PegNode
    tag::Symbol
    first::Int # byte range [first, stop) of the matched text
    stop::Int
    children::Vector{PegNode}
end

# `status` is :ok, :fail or :more (the text ended inside the match); `stop` is the index of
# the byte after the consumed text.
struct PegResult
    status::Symbol
    stop::Int
    nodes::Vector{PegNode}
end

const NO_NODES = PegNode[]

peg_fail(i) = PegResult(:fail, i, NO_NODES)
peg_ok(i, nodes = NO_NODES) = PegResult(:ok, i, nodes)
peg_more(i, nodes = NO_NODES) = PegResult(:more, i, nodes)

function peg_lit(text::String)
    return function (s, i)
        pos = i
        for k in 1:ncodeunits(text)
            pos > ncodeunits(s) && return peg_more(pos)
            codeunit(s, pos) == codeunit(text, k) || return peg_fail(i)
            pos += 1
        end
        return peg_ok(pos)
    end
end

function peg_seq(ps...)
    return function (s, i)
        pos = i
        nodes = PegNode[]
        for p in ps
            r = p(s, pos)
            r.status === :fail && return peg_fail(i)
            append!(nodes, r.nodes)
            r.status === :more && return peg_more(r.stop, nodes)
            pos = r.stop
        end
        return peg_ok(pos, nodes)
    end
end

function peg_choice(ps...)
    return function (s, i)
        for p in ps
            r = p(s, i)
            r.status === :fail || return r
        end
        return peg_fail(i)
    end
end

# `p` repeated between `lo` and `hi` times (`hi < 0`: without limit); no attempt is made at the
# end of the text, and a repetition that consumes nothing stops.
function peg_rep(p, lo, hi)
    return function (s, i)
        pos = i
        count = 0
        nodes = PegNode[]
        while hi < 0 || count < hi
            pos > ncodeunits(s) && break
            r = p(s, pos)
            if r.status === :ok
                r.stop == pos && break
                append!(nodes, r.nodes)
                pos = r.stop
                count += 1
            elseif r.status === :more
                append!(nodes, r.nodes)
                return peg_more(r.stop, nodes)
            else
                break
            end
        end
        if count < lo
            return pos > ncodeunits(s) ? peg_more(pos, nodes) : peg_fail(i)
        end
        return peg_ok(pos, nodes)
    end
end

peg_opt(p) = peg_rep(p, 0, 1)
peg_star(p) = peg_rep(p, 0, -1)

# Matches the empty text.
peg_eps(s, i) = peg_ok(i)

# Whitespace, possibly none.
function peg_space(s, i)
    return peg_ok(skip_space(s, i))
end

# Up to the first of `delims` (not consumed). Unless the text is `final`, a trailing piece of it
# that could still become a delimiter ends the match as well; without either the text ends inside
# the match.
function peg_until(delims...; final = false)
    return function (s, i)
        n = ncodeunits(s)
        hit = nothing
        for d in delims
            r = findnext(d, s, i)
            !isnothing(r) && (isnothing(hit) || first(r) < hit) && (hit = first(r))
        end
        isnothing(hit) || return peg_ok(hit)
        keep = final ? 0 : partial_suffix(slice(s, i, n), delims)
        return keep > 0 ? peg_ok(n - keep + 1) : peg_more(n + 1)
    end
end

# Between `lo` and `hi` characters of ASCII class `pred` (`hi < 0`: without limit).
function peg_chars(pred, lo, hi)
    return function (s, i)
        n = ncodeunits(s)
        pos = i
        count = 0
        while hi < 0 || count < hi
            if pos > n
                count >= lo && return peg_ok(pos)
                return peg_more(pos)
            end
            c = codeunit(s, pos)
            c < 0x80 && pred(Char(c)) || break
            pos += 1
            count += 1
        end
        count >= lo && return peg_ok(pos)
        return pos > n ? peg_more(pos) : peg_fail(i)
    end
end

function peg_not(p)
    return function (s, i)
        r = p(s, i)
        r.status === :ok && return peg_fail(i)
        r.status === :more && return peg_more(i)
        return peg_ok(i)
    end
end

function peg_tag(tag::Symbol, p)
    return function (s, i)
        r = p(s, i)
        r.status === :fail && return r
        return PegResult(r.status, r.stop, [PegNode(tag, i, r.stop, r.nodes)])
    end
end

# A match that is still open when the text ends leaves no nodes.
function peg_atomic(p)
    return function (s, i)
        r = p(s, i)
        return r.status === :more ? peg_more(r.stop) : r
    end
end

# --- JSON values, as llama.cpp's `json()` parser ---------------------------------------------

# The characters of a string up to the closing quote (not consumed).
function json_string_body(s, i)
    n = ncodeunits(s)
    pos = i
    while pos <= n
        c = codeunit(s, pos)
        if c == UInt8('"')
            return peg_ok(pos)
        elseif c == UInt8('\\')
            pos + 1 > n && return peg_more(pos)
            e = Char(codeunit(s, pos + 1))
            if e in ('"', '\\', '/', 'b', 'f', 'n', 'r', 't')
                pos += 2
            elseif e == 'u'
                for k in 1:4
                    pos + 1 + k > n && return peg_more(pos)
                    isxdigit(Char(codeunit(s, pos + 1 + k))) || return peg_fail(i)
                end
                pos += 6
            else
                return peg_fail(i)
            end
        else
            pos += c < 0x80 ? 1 : c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : 2
        end
    end
    return peg_more(n + 1)
end

const JSON_STRING = peg_seq(peg_lit("\""), json_string_body, peg_lit("\""))

const JSON_NUMBER = let digits = peg_chars(isdigit, 1, -1)
    int_part = peg_choice(peg_lit("0"), peg_seq(peg_chars(c -> '1' <= c <= '9', 1, 1), peg_chars(isdigit, 0, -1)))
    frac = peg_seq(peg_lit("."), digits)
    exponent = peg_seq(peg_choice(peg_lit("e"), peg_lit("E")), peg_opt(peg_chars(in("+-"), 1, 1)), digits)
    # The number is complete only once the next character cannot extend it.
    peg_seq(peg_opt(peg_lit("-")), int_part, peg_opt(frac), peg_opt(exponent), peg_not(peg_chars(in("0123456789.eE+-"), 1, 1)))
end

function json_value end

const JSON_OBJECT = let member = peg_seq(JSON_STRING, peg_space, peg_lit(":"), peg_space, json_value)
    members = peg_seq(member, peg_star(peg_seq(peg_space, peg_lit(","), peg_space, member)))
    peg_seq(peg_lit("{"), peg_space, peg_choice(peg_lit("}"), peg_seq(members, peg_space, peg_lit("}"))))
end

const JSON_ARRAY = let elements = peg_seq(json_value, peg_star(peg_seq(peg_space, peg_lit(","), peg_space, json_value)))
    peg_seq(peg_lit("["), peg_space, peg_choice(peg_lit("]"), peg_seq(elements, peg_space, peg_lit("]"))))
end

const JSON_VALUE = peg_choice(
    JSON_OBJECT, JSON_ARRAY, JSON_STRING, JSON_NUMBER, peg_choice(peg_lit("true"), peg_lit("false")), peg_lit("null"),
)

json_value(s, i) = JSON_VALUE(s, i)

# --- the grammar ------------------------------------------------------------------------------

# llama.cpp's `common_schema_info::resolves_to_string`: whether the schema admits a string,
# which then is taken as literal text. `$ref`s into the tool's own schema are followed.
function schema_resolves_to_string(schema, root, seen = String[])
    schema isa AbstractDict || return false
    if haskey(schema, "\$ref")
        ref = schema["\$ref"]
        (ref isa AbstractString && !(ref in seen) && startswith(ref, "#/")) || return false
        target = root
        for part in split(ref[3:end], '/')
            part = replace(replace(String(part), "~1" => "/"), "~0" => "~")
            target isa AbstractDict && haskey(target, part) || return false
            target = target[part]
        end
        return schema_resolves_to_string(target, root, [seen; ref])
    end
    t = get(schema, "type", nothing)
    (t == "string" || (t isa AbstractVector && "string" in t)) && return true
    for key in ("oneOf", "anyOf")
        alts = get(schema, key, nothing)
        alts isa AbstractVector && any(a -> schema_resolves_to_string(a, root, seen), alts) && return true
    end
    all_of = get(schema, "allOf", nothing)
    all_of isa AbstractVector && all(a -> schema_resolves_to_string(a, root, seen), all_of) && return true
    get(schema, "const", nothing) isa AbstractString && return true
    en = get(schema, "enum", nothing)
    en isa AbstractVector && any(x -> x isa AbstractString, en) && return true
    (haskey(schema, "pattern") || haskey(schema, "minLength") || haskey(schema, "maxLength")) && return true
    fmt = get(schema, "format", nothing)
    return fmt isa AbstractString && (fmt in ("date", "time", "date-time", "uri", "email", "hostname", "ipv4", "ipv6", "uuid") || startswith(fmt, "uuid"))
end

const MUSE_START = peg_lit("<|start|>assistant")
const MUSE_CLOSE_PARAM = peg_atomic(peg_tag(:arg_close, peg_lit("</atem:parameter>")))

# One parameter: `<atem:parameter name="KEY">VALUE</atem:parameter>`.
function muse_parameter(key, string_valued, final)
    open = peg_atomic(
        peg_tag(
            :arg_open, peg_seq(peg_lit("<atem:parameter name=\""), peg_atomic(peg_tag(:arg_name, peg_lit(key))), peg_lit("\">"))
        )
    )
    value = string_valued ? peg_tag(:arg_string, peg_until("</atem:parameter>"; final)) : peg_tag(:arg_value, json_value)
    return peg_tag(:arg, peg_seq(open, value, MUSE_CLOSE_PARAM))
end

# One call to the tool `name`: the message `<|start|>assistant to=NAME<|message|>` and the invocation.
function muse_call(name, schema, final)
    props = schema isa AbstractDict ? get(schema, "properties", nothing) : nothing
    args = peg_eps
    if props isa AbstractDict && !isempty(props)
        choices = [muse_parameter(String(k), schema_resolves_to_string(v, schema), final) for (k, v) in props]
        args = peg_star(peg_seq(peg_choice(choices...), peg_space))
    end
    open = peg_atomic(
        peg_tag(:tool_open, peg_seq(peg_lit("<|start|>assistant to="), peg_atomic(peg_tag(:tool_name, peg_lit(name))), peg_lit("<|message|>")))
    )
    invoke = peg_seq(peg_lit("<atem:function_calls>"), peg_space, peg_lit("<atem:invoke name=\"" * name * "\">"), peg_space)
    close = peg_atomic(peg_tag(:tool_close, peg_seq(peg_lit("</atem:invoke>"), peg_space, peg_lit("</atem:function_calls>"))))
    return peg_tag(:tool, peg_seq(open, invoke, peg_space, peg_tag(:tool_args, args), peg_space, close))
end

# `final`: the text is the whole reply, not a prefix of a streamed one.
function muse_grammar(tools::AbstractDict, final::Bool)
    analysis = peg_seq(peg_lit(" to=self<|message|>"), peg_tag(:reasoning, peg_until("<|eom|>"; final)), peg_lit("<|eom|>"))
    # A commentary message is content the user sees before the answer or between calls.
    preamble = peg_seq(peg_lit(" to=commentary<|message|>"), peg_tag(:content, peg_until("<|eom|>"; final)), peg_lit("<|eom|>"))
    asides = peg_star(peg_seq(MUSE_START, peg_choice(analysis, preamble)))
    answer = peg_seq(peg_opt(peg_lit(" to=user")), peg_lit("<|message|>"), peg_tag(:content, peg_until("<|eom|>"; final)))
    isempty(tools) && return peg_seq(asides, MUSE_START, answer)
    call = peg_choice((muse_call(String(name), schema, final) for (name, schema) in tools)...)
    calls = peg_seq(call, peg_star(peg_seq(peg_lit("<|eom|>"), call)))
    trailing = peg_opt(peg_seq(peg_lit("<|eom|>"), calls))
    return peg_seq(asides, peg_choice(calls, peg_seq(MUSE_START, answer, trailing)))
end

# The grammars (for a streamed prefix and for the whole reply) of the latest tool set; a request
# keeps the same `tools` object throughout.
const MUSE_GRAMMAR_CACHE = Ref{Any}((nothing, nothing))

function cached_muse_grammar(tools, final::Bool)
    cached_tools, grammars = MUSE_GRAMMAR_CACHE[]
    if cached_tools !== tools
        grammars = (muse_grammar(tools, false), muse_grammar(tools, true))
        MUSE_GRAMMAR_CACHE[] = (tools, grammars)
    end
    return grammars[final ? 2 : 1]
end

# --- from the matched nodes to a reply ----------------------------------------------------------

# How many `{` a JSON-like text leaves open, ignoring braces in strings.
function json_brace_depth(text)
    depth, in_string, escaped = 0, false, false
    for c in text
        if escaped
            escaped = false
        elseif c == '\\' && in_string
            escaped = true
        elseif c == '"'
            in_string = !in_string
        elseif !in_string
            c == '{' && (depth += 1)
            c == '}' && (depth -= 1)
        end
    end
    return depth
end

mutable struct MuseCall
    name::String
    arguments::String
end

# The text of `node` with at most one leading and all trailing whitespace dropped.
function trim_name(text)
    i = firstindex(text)
    !isempty(text) && isspace(text[i]) && (i = nextind(text, i))
    return rstrip(text[i:end])
end

# The reasoning, content and calls the nodes stand for, visited parents first.
function muse_reply(s::String, nodes)
    reasoning, content = IOBuffer(), IOBuffer()
    calls = MuseCall[]
    current = nothing
    arg_count, quote_open = 0, false
    function visit(node)
        text = slice(s, node.first, node.stop - 1)
        tag = node.tag
        if tag === :reasoning
            print(reasoning, text)
        elseif tag === :content
            print(content, text)
        elseif tag === :tool_open
            current = MuseCall("", "")
            arg_count, quote_open = 0, false
        elseif tag === :tool_name && !isnothing(current)
            current.name = rstrip(text)
            isempty(current.arguments) && (current.arguments = "{")
            push!(calls, current)
        elseif tag === :arg_open
            quote_open = false
        elseif tag === :arg_name && !isnothing(current)
            current.arguments *= (arg_count > 0 ? "," : "") * '"' * json_inner(trim_name(text)) * "\":"
            arg_count += 1
        elseif (tag === :arg_value || tag === :arg_string) && !isnothing(current)
            if tag === :arg_string
                if isempty(text)
                    current.arguments *= "\""
                    quote_open = true
                else
                    quote_open || (current.arguments *= "\"")
                    quote_open = true
                    current.arguments *= json_inner(text)
                end
            else
                current.arguments *= text
            end
        elseif tag === :arg_close && !isnothing(current)
            quote_open && (current.arguments *= "\"")
            quote_open = false
        elseif tag === :tool_close && !isnothing(current)
            quote_open && (current.arguments *= "\"")
            quote_open = false
            current.arguments *= "}"^max(json_brace_depth(current.arguments), 0)
        end
        foreach(visit, node.children)
        return
    end
    foreach(visit, nodes)
    thoughts = String(take!(reasoning))
    all(c -> c in (' ', '\n', '\r', '\t'), thoughts) && (thoughts = "")
    return ParsedReply(thoughts, String(take!(content)), [ToolCall(c.name, c.arguments) for c in calls])
end

function parse_reply(::MuseReply, genprompt, text, tools, partial)
    s = genprompt * text
    r = cached_muse_grammar(tools, !partial)(s, 1)
    if r.status === :fail
        unparsed = slice(s, 1, min(ncodeunits(s), 200))
        throw(ApiError(500, "server_error", "The model produced output that does not match the expected Muse Glimmer format: " * repr(unparsed)))
    end
    return muse_reply(s, r.nodes)
end
