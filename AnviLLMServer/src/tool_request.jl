# The tool fields of a chat request, read as llama-server's `oaicompat_chat_params_parse` reads them
# (tools/server/server-common.cpp, `common_chat_tools_parse_oaicompat` in common/chat.cpp): the
# `tools`, the `tool_choice` and `parallel_tool_calls`, with its errors and their wording.

"""
    ToolSpec(tools, choice, parallel)

What a request says about tools: the validated `tools` (OpenAI tool objects), the `choice` of
`:auto`, `:none` or `:required` (`tool_choice`), and `parallel` (`parallel_tool_calls`), `nothing`
when the request leaves it to the template.
"""
struct ToolSpec
    tools::Vector{Any}
    choice::Symbol
    parallel::Union{Nothing, Bool}
end

# --- nlohmann::json's text ---------------------------------------------------------------------

json_type_name(v) =
    isnothing(v) ? "null" : v isa AbstractDict ? "object" : v isa AbstractVector ? "array" : v isa AbstractString ? "string" :
    v isa Bool ? "boolean" : "number"

# A float as nlohmann::json writes it: the shortest digits that read back, in decimal notation when
# the exponent is small and as `d.ddde+XX` otherwise, an integral value with ".0".
function json_float(x::AbstractFloat)
    iszero(x) && return signbit(x) ? "-0.0" : "0.0"
    s = string(abs(Float64(x)))
    mantissa, _, exponent = cut(s, "e")
    int_part, _, frac_part = cut(mantissa, ".")
    digits = lstrip(int_part * frac_part, '0')
    # The decimal point sits after `n` digits of `digits`.
    n = length(int_part) + (isempty(exponent) ? 0 : parse(Int, exponent))
    n -= length(int_part * frac_part) - length(lstrip(int_part * frac_part, '0'))
    digits = rstrip(digits, '0')
    k = length(digits)
    sign = x < 0 ? "-" : ""
    if k <= n <= 15
        return sign * digits * "0"^(n - k) * ".0"
    elseif 0 < n <= 15
        return sign * digits[1:n] * "." * digits[(n + 1):end]
    elseif -4 < n <= 0
        return sign * "0." * "0"^(-n) * digits
    end
    e = n - 1
    return string(sign, digits[1], k > 1 ? "." * digits[2:end] : "", 'e', e < 0 ? '-' : '+', lpad(abs(e), 2, '0'))
end

function cut(s, sep)
    r = findfirst(sep, s)
    isnothing(r) && return (s, "", "")
    return (s[1:(first(r) - 1)], sep, s[(last(r) + 1):end])
end

function json_text(s::AbstractString)
    out = IOBuffer()
    write(out, '"')
    for c in s
        if c == '"'
            write(out, "\\\"")
        elseif c == '\\'
            write(out, "\\\\")
        elseif c == '\n'
            write(out, "\\n")
        elseif c == '\r'
            write(out, "\\r")
        elseif c == '\t'
            write(out, "\\t")
        elseif c == '\b'
            write(out, "\\b")
        elseif c == '\f'
            write(out, "\\f")
        elseif c < ' '
            write(out, "\\u", lpad(string(UInt16(c); base = 16), 4, '0'))
        else
            write(out, c)
        end
    end
    write(out, '"')
    return String(take!(out))
end

"""
    json_dump(value, indent = -1) -> String

`value` as nlohmann::json's `dump(indent)` writes it: keys in order, no spaces when `indent` is
negative, `indent` spaces per level otherwise.
"""
function json_dump(v, indent::Int = -1, level::Int = 0)
    isnothing(v) && return "null"
    v isa Bool && return v ? "true" : "false"
    v isa Integer && return string(v)
    v isa AbstractFloat && return json_float(v)
    v isa AbstractString && return json_text(v)
    nl = indent < 0 ? "" : "\n" * " "^(indent * (level + 1))
    close = indent < 0 ? "" : "\n" * " "^(indent * level)
    sep = indent < 0 ? ":" : ": "
    if v isa AbstractVector
        isempty(v) && return "[]"
        return "[" * nl * join((json_dump(x, indent, level + 1) for x in v), "," * nl) * close * "]"
    end
    isempty(v) && return "{}"
    return "{" * nl * join((json_text(string(k)) * sep * json_dump(x, indent, level + 1) for (k, x) in v), "," * nl) * close * "}"
end

# --- tools --------------------------------------------------------------------------------------

# A failure of `common_chat_tools_parse_oaicompat`, with the text of the JSON error it comes from.
struct ToolsError <: Exception
    message::String
end

# `value[key]` as nlohmann's `at(key)` reads it.
function json_at(value, key)
    value isa AbstractDict || throw(ToolsError("[json.exception.type_error.304] cannot use at() with " * json_type_name(value)))
    haskey(value, key) || throw(ToolsError("[json.exception.out_of_range.403] key '$key' not found"))
    return value[key]
end

# `value.get<std::string>()`.
function json_string(value)
    value isa AbstractString || throw(ToolsError("[json.exception.type_error.302] type must be string, but is " * json_type_name(value)))
    return String(value)
end

function validate_tool(tool)
    tool isa AbstractDict && haskey(tool, "type") || throw(ToolsError("Missing tool type: " * json_dump(tool)))
    type = tool["type"]
    type isa AbstractString && type == "function" || throw(ToolsError("Unsupported tool type: " * json_dump(tool)))
    haskey(tool, "function") || throw(ToolsError("Missing tool function: " * json_dump(tool)))
    fn = tool["function"]
    defer = fn isa AbstractDict && haskey(fn, "defer_loading") ? fn["defer_loading"] : get(tool, "defer_loading", false)
    defer isa Bool || throw(ToolsError("Expected 'defer_loading' to be a boolean, got " * json_dump(defer)))
    json_string(json_at(fn, "name"))
    haskey(fn, "description") && json_string(fn["description"])
    return tool
end

"""
    parse_tools(tools) -> Vector{Any}

The tools of a request as `common_chat_tools_parse_oaicompat` accepts them: `nothing` is no tools,
anything else an array of `{"type": "function", "function": {"name": ...}}`. Throws an `ApiError` of
status 500, as llama-server answers, for anything else.
"""
function parse_tools(tools)
    isnothing(tools) && return Any[]
    try
        tools isa AbstractVector || throw(ToolsError("Expected 'tools' to be an array, got " * json_dump(tools)))
        return Any[validate_tool(t) for t in tools]
    catch err
        err isa ToolsError || rethrow()
        throw(ApiError(500, "server_error", "Failed to parse tools: " * err.message * "; tools = " * json_dump(tools, 2)))
    end
end

"""
    request_tool_choice(body) -> Symbol

The `tool_choice` of a chat request, `:auto`, `:none` or `:required`. As in llama-server a value that
is not a string (including the object that names a function) is ignored and means `:auto`; a string
other than those three is a 400 error.
"""
function request_tool_choice(body::AbstractDict)
    choice = get(body, "tool_choice", nothing)
    choice isa AbstractString || return :auto
    choice in ("auto", "none", "required") || throw(bad_request("Invalid tool_choice: $choice"))
    return Symbol(choice)
end

"""
    request_tools(body) -> ToolSpec

The tools, tool choice and parallel setting of a chat request, validated as llama-server does.
`parallel_tool_calls` that is not a boolean is ignored.
"""
function request_tools(body::AbstractDict)
    tools = parse_tools(get(body, "tools", nothing))
    choice = request_tool_choice(body)
    parallel = get(body, "parallel_tool_calls", nothing)
    return ToolSpec(tools, choice, parallel isa Bool ? parallel : nothing)
end
