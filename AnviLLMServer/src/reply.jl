# Parsing a model's reply into reasoning, content and tool calls, for the reply formats the
# supported chat templates define:
#
#  - `QwenReply` (Qwen3-Coder / Qwen3.5 / Ornith): `<think>` ... `</think>`, then content,
#    then calls written as
#    `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`;
#  - `GemmaReply` (Gemma 4): `<|channel>thought` ... `<channel|>`, then content, then calls
#    written as `<|tool_call>call:NAME{key:<|"|>text<|"|>,n:1}<tool_call|>`;
#  - `MuseReply` (Muse Glimmer): see muse_reply.jl;
#  - `MistralReply` (Mistral and Ministral templates): `[THINK]` ... `[/THINK]`, then content.
#
# The rules follow llama.cpp's parsers for the same formats. The parsed text is the template's
# generation prompt followed by the generated text, so a `<think>` the template already wrote
# opens the reasoning. `parse_reply` runs on the whole text so far; its results only grow as
# the text grows (a suffix that could still become a marker is left out while `partial`), so
# the difference between two results is the next stream delta.

"""
    ToolCall(name, arguments)

A parsed tool call; `arguments` is a JSON object as text (possibly unfinished while streaming).
"""
struct ToolCall
    name::String
    arguments::String
end

"""
    ParsedReply(reasoning, content, calls)

A reply split into its thinking text, its visible text and its tool calls.
"""
struct ParsedReply
    reasoning::String
    content::String
    calls::Vector{ToolCall}
end

abstract type ReplyFormat end
struct PlainReply <: ReplyFormat end
"""
    QwenReply(thinking, compact = false)

The Qwen reply format; `thinking` is whether the template opens a `<think>` block (Qwen3.5, Ornith)
rather than being Qwen3-Coder's, which does not think. With `compact`, the template writes
`<think>reasoning</think>content` with no newlines (Qwen4) rather than `<think>\nreasoning\n</think>\n\ncontent`.
"""
struct QwenReply <: ReplyFormat
    thinking::Bool
    compact::Bool
end
QwenReply(thinking::Bool) = QwenReply(thinking, false)
QwenReply() = QwenReply(true)
struct GemmaReply <: ReplyFormat end
"""
    MistralReply()

The reply format of Mistral templates that contain `[SYSTEM_PROMPT]`, `[TOOL_CALLS]` and `[ARGS]` but not `[CALL_ID]` (the
older Mistral Small templates, which are excluded and give plain content): an optional `[THINK]` ... `[/THINK]` block, then
content. Tool calls stay in the content.
"""
struct MistralReply <: ReplyFormat end

"""
    reply_format(template_source) -> ReplyFormat

The reply format a chat template defines, found the way llama.cpp finds it from the
template text; templates of other families give plain content.
"""
function reply_format(src::AbstractString)
    occursin("<atem:function_calls>", src) && occursin("<|eom|>", src) && return MuseReply()
    occursin("'<|tool_call>call:'", src) && return GemmaReply()
    all(m -> occursin(m, src), ("<tool_call>", "<function=", "<parameter=")) && return QwenReply(occursin("<think>", src))
    # llama.cpp's ministral3 handler: `[CALL_ID]` marks the older Mistral Small templates, which have no reasoning block.
    all(m -> occursin(m, src), ("[SYSTEM_PROMPT]", "[TOOL_CALLS]", "[ARGS]")) && !occursin("[CALL_ID]", src) && return MistralReply()
    return PlainReply()
end

"""
    reply_format(template_source, template::ChatTemplate) -> ReplyFormat

[`reply_format`](@ref) of the source, a Qwen format marked `compact` when `template` ends its generation prompt with
`<think></think>` for a conversation with thinking turned off, as llama.cpp's qwen3-coder parser tests.
"""
function reply_format(src::AbstractString, template::ChatTemplate)
    format = reply_format(src)
    format isa QwenReply && format.thinking || return format
    request = JSON.Object{String, Any}("messages" => Any[JSON.Object{String, Any}("role" => "user", "content" => "x")])
    compact = try
        endswith(render(template, template_context(request; enable_thinking = false, content_format = content_format(template))), "<think></think>")
    catch e
        e isa ChatTemplateError || rethrow()
        false # a template that cannot render without thinking keeps the default layout
    end
    return QwenReply(true, compact)
end

# The JSON text of a string, without the quotes.
function json_inner(s::AbstractString)
    j = JSON.json(String(s))
    return slice(j, 2, ncodeunits(j) - 1)
end

"""
    parse_reply(format, generation_prompt, text, tools, partial) -> ParsedReply

Parse the generated `text` that follows `generation_prompt`. `tools` maps the names of the
request's tools to their parameter schemas (empty: calls are not parsed and stay in the
content). With `partial`, text that may still turn into a marker is left out.
"""
parse_reply(::PlainReply, genprompt, text, tools, partial) = ParsedReply("", text, ToolCall[])

# --- Qwen ---------------------------------------------------------------------------------

const QWEN_ROLE = "<|im_start|>assistant\n"

function parse_reply(::QwenReply, genprompt, text, tools, partial)
    s = genprompt * text
    i = startswith(s, QWEN_ROLE) ? ncodeunits(QWEN_ROLE) + 1 : 1
    reasoning = ""
    if startswith_at(s, "<think>", i)
        # Whitespace after the opening tag is dropped; the text ends at `</think>` (the template writes a newline
        # before it, which is not reasoning), or at a `<tool_call>` that the model opens without closing the
        # reasoning: llama.cpp's `common/parsers/qwen3-coder.cpp`, `think_body` and `think_close`.
        reasoning, hit = take_until(s, skip_space(s, i + 7), ("\n</think>", "</think>", "<tool_call>"), partial)
        isnothing(hit) && return ParsedReply(reasoning, "", ToolCall[])
        i = hit.delimiter == "<tool_call>" ? hit.pos : hit.pos + ncodeunits(hit.delimiter)
    end
    i = skip_space(s, i) # whitespace between the reasoning and the content is dropped
    starts = isempty(tools) ? String[] : ["<tool_call>"; ["<function=$name>" for name in keys(tools)]]
    content, hit = take_until(s, i, starts, partial)
    calls = isnothing(hit) ? ToolCall[] : qwen_calls(s, hit.pos, tools, partial)
    return ParsedReply(reasoning, content, calls)
end

# --- Mistral --------------------------------------------------------------------------------

# llama.cpp's `common/parsers/ministral3.cpp`: an optional `[THINK]` at the very start, reasoning up to `[/THINK]`
# (consumed) or `[TOOL_CALLS]` (left for the content), whitespace dropped before the content, and a reasoning
# of whitespace only dropped.
function parse_reply(::MistralReply, genprompt, text, tools, partial)
    s = genprompt * text
    i = 1
    reasoning = ""
    if startswith_at(s, "[THINK]", 1)
        reasoning, hit = take_until(s, 8, ("[/THINK]", "[TOOL_CALLS]"), partial)
        all(in((' ', '\n', '\r', '\t')), reasoning) && (reasoning = "")
        isnothing(hit) && return ParsedReply(reasoning, "", ToolCall[])
        i = hit.delimiter == "[/THINK]" ? hit.pos + ncodeunits("[/THINK]") : hit.pos
    elseif partial && startswith("[THINK]", s)
        return ParsedReply("", "", ToolCall[]) # the text may still become the opening tag
    end
    return ParsedReply(reasoning, slice(s, skip_space(s, i), ncodeunits(s)), ToolCall[])
end

# Whether a parameter's schema makes its value a string, which is then taken literally
# rather than as JSON.
function string_typed(schema)
    schema isa AbstractDict || return false
    get(schema, "type", nothing) == "string" && return true
    enum = get(schema, "enum", nothing)
    enum isa AbstractVector && return !isempty(enum) && all(x -> x isa AbstractString, enum)
    for key in ("anyOf", "oneOf")
        alts = get(schema, key, nothing)
        alts isa AbstractVector && return !isempty(alts) && all(string_typed, alts)
    end
    return false
end

# A parameter value as JSON text: a string-typed parameter's text is a JSON string; any
# other value is kept as the JSON the model wrote, or becomes a JSON string when it is not.
function qwen_value(value::AbstractString, schema)
    if !string_typed(schema)
        try
            JSON.parse(value)
            return strip(value)
        catch
        end
    end
    return string('"', json_inner(value), '"')
end

function qwen_calls(s, i, tools, partial)
    calls = ToolCall[]
    while true
        startswith_at(s, "<tool_call>", i) && (i = skip_space(s, i + ncodeunits("<tool_call>")))
        startswith_at(s, "<function=", i) || break
        close = findnext('>', s, i)
        isnothing(close) && break # the name is not complete yet
        name = slice(s, i + ncodeunits("<function="), close - 1)
        props = get(get(tools, name, Dict{String, Any}()), "properties", Dict{String, Any}())
        args = IOBuffer()
        print(args, '{')
        nargs = 0
        i = skip_space(s, close + 1)
        finished = false
        while true
            if startswith_at(s, "<parameter=", i)
                close = findnext('>', s, i)
                isnothing(close) && break
                key = slice(s, i + ncodeunits("<parameter="), close - 1)
                i = close + 1
                i <= ncodeunits(s) && codeunit(s, i) == UInt8('\n') && (i += 1)
                nargs > 0 && print(args, ',')
                nargs += 1
                print(args, '"', json_inner(key), "\":")
                schema = get(props, key, nothing)
                value, hit = take_until(s, i, ("\n</parameter>",), partial)
                if isnothing(hit)
                    # Unfinished value: a string streams as far as it is known.
                    string_typed(schema) && print(args, '"', json_inner(value), partial ? "" : "\"")
                    break
                end
                print(args, qwen_value(value, schema))
                i = skip_space(s, hit.pos + ncodeunits("\n</parameter>"))
            elseif startswith_at(s, "</function>", i)
                print(args, '}')
                finished = true
                i = skip_space(s, i + ncodeunits("</function>"))
                startswith_at(s, "</tool_call>", i) && (i = skip_space(s, i + ncodeunits("</tool_call>")))
                break
            else
                break
            end
        end
        push!(calls, ToolCall(name, String(take!(args))))
        finished || break
    end
    return calls
end

# --- Gemma --------------------------------------------------------------------------------

const GEMMA_TURN = "<|turn>model\n"
const GEMMA_QUOTE = "<|\"|>"

function parse_reply(::GemmaReply, genprompt, text, tools, partial)
    s = genprompt * text
    i = startswith(s, GEMMA_TURN) ? ncodeunits(GEMMA_TURN) + 1 : 1
    reasoning, content, calls = "", "", ToolCall[]
    ends = isempty(tools) ? ("<|channel>", "<channel|>") : ("<|channel>", "<channel|>", "<|tool_call>")
    while true
        if startswith_at(s, "<|channel>", i)
            # A channel other than `thought` ends the reply.
            startswith_at(s, "<|channel>thought", i) || break
            r, hit = take_until(s, skip_space(s, i + ncodeunits("<|channel>thought")), ("<channel|>",), partial)
            reasoning *= r
            isnothing(hit) && break
            i = hit.pos + ncodeunits("<channel|>")
        end
        c, hit = take_until(s, i, ends, partial)
        content *= c
        isnothing(hit) && break
        hit.delimiter == "<|channel>" && (i = hit.pos; continue)
        hit.delimiter == "<|tool_call>" && (calls = gemma_calls(s, hit.pos, partial))
        break # a `<channel|>` with no open channel also ends the reply
    end
    return ParsedReply(reasoning, content, calls)
end

function gemma_calls(s, i, partial)
    calls = ToolCall[]
    while startswith_at(s, "<|tool_call>call:", i)
        start = i + ncodeunits("<|tool_call>call:")
        brace = findnext('{', s, start)
        isnothing(brace) && break # the name is not complete yet
        args = IOBuffer()
        i, status = gemma_value!(args, s, brace, partial)
        push!(calls, ToolCall(slice(s, start, brace - 1), String(take!(args))))
        status === :done || break
        i = skip_space(s, i)
        startswith_at(s, "<tool_call|>", i) || break
        i = skip_space(s, i + ncodeunits("<tool_call|>"))
    end
    return calls
end

# Writes the value at byte `i` as JSON and returns the next index and a status: `:done`,
# `:wait` (the text ends inside the value) or `:bad` (not a Gemma value). Numbers, booleans
# and null are written once the text shows where they end; strings stream.
function gemma_value!(io, s, i, partial)
    n = ncodeunits(s)
    i > n && return i, :wait
    if startswith_at(s, GEMMA_QUOTE, i)
        text, hit = take_until(s, i + ncodeunits(GEMMA_QUOTE), (GEMMA_QUOTE,), partial)
        print(io, '"', json_inner(text))
        isnothing(hit) && return n + 1, :wait
        print(io, '"')
        return hit.pos + ncodeunits(GEMMA_QUOTE), :done
    elseif codeunit(s, i) == UInt8('{')
        return gemma_sequence!(io, s, i, partial, '{', '}')
    elseif codeunit(s, i) == UInt8('[')
        return gemma_sequence!(io, s, i, partial, '[', ']')
    end
    j = i
    while j <= n && !(codeunit(s, j) in (UInt8(','), UInt8('}'), UInt8(']')) || isspace_byte(codeunit(s, j)))
        j += 1
    end
    j > n && return j, :wait
    token = slice(s, i, j - 1)
    if token in ("true", "false", "null") || occursin(r"^-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?$", token)
        print(io, token)
        return j, :done
    end
    return i, :bad
end

# A dictionary (`{key:value,...}`) or array (`[value,...]`) of Gemma values.
function gemma_sequence!(io, s, i, partial, open, close)
    n = ncodeunits(s)
    print(io, open)
    i = skip_space(s, i + 1)
    i > n && return i, :wait
    if codeunit(s, i) == UInt8(close)
        print(io, close)
        return i + 1, :done
    end
    first_item = true
    while true
        if open == '{'
            colon = i
            while colon <= n && !(codeunit(s, colon) in (UInt8(':'), UInt8('}')))
                colon += 1
            end
            colon > n && return colon, :wait
            (colon == i || codeunit(s, colon) == UInt8('}')) && return i, :bad
            first_item || print(io, ',')
            print(io, '"', json_inner(slice(s, i, colon - 1)), "\":")
            i = skip_space(s, colon + 1)
        else
            first_item || print(io, ',')
        end
        first_item = false
        i, status = gemma_value!(io, s, i, partial)
        status === :done || return i, status
        i = skip_space(s, i)
        i > n && return i, :wait
        c = codeunit(s, i)
        if c == UInt8(close)
            print(io, close)
            return i + 1, :done
        elseif c == UInt8(',')
            i = skip_space(s, i + 1)
            i > n && return i, :wait
        else
            return i, :bad
        end
    end
    return
end
