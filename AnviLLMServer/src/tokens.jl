# The token endpoints: `/tokenize`, `/detokenize`, `/apply-template` and the input-token
# counts of the chat, Anthropic and Responses APIs. Each takes the engine and the parsed
# request body and returns the response body; they need the model's tokenizer and chat
# template, not its weights.

function flag(body, key, default)
    v = get(body, key, nothing)
    isnothing(v) && return default
    v isa Bool || throw(bad_request("'$key' must be a boolean"))
    return v
end

function token_id(x)
    x isa Integer && !(x isa Bool) && typemin(Int32) <= x <= typemax(Int32) || throw(bad_request("token ids must be 32-bit integers, not $(repr(x))"))
    return Int32(x)
end

# The ids of a string, or of an array of strings and token ids, as llama.cpp's
# `tokenize_mixed`: only the first element can add BOS and EOS.
function tokenize_mixed(tok, content; add_special::Bool, parse_special::Bool)
    content isa AbstractString && return AnviLLM.tokenize(tok, content; add_special, parse_special)
    content isa AbstractVector || throw(bad_request("'content' must be a string or an array of strings and token ids"))
    ids = Int32[]
    for (k, part) in enumerate(content)
        if part isa AbstractString
            append!(ids, AnviLLM.tokenize(tok, part; add_special = add_special && isone(k), parse_special))
        else
            push!(ids, token_id(part))
        end
    end
    return ids
end

# Byte length of the UTF-8 sequence a lead byte starts, as llama.cpp's `is_valid_utf8` reads
# it, or 0 for a byte that cannot lead.
function lead_length(b::UInt8)
    b <= 0x7f && return 1
    (b & 0xe0) == 0xc0 && return 2 # noidiom
    (b & 0xf0) == 0xe0 && return 3 # noidiom
    (b & 0xf8) == 0xf0 && return 4 # noidiom
    return 0
end

# llama.cpp's `is_valid_utf8`: lead bytes followed by the right number of continuation
# bytes. It accepts overlong forms and surrogates.
function structurally_utf8(bytes)
    i, n = firstindex(bytes), lastindex(bytes)
    while i <= n
        len = lead_length(bytes[i])
        (iszero(len) || i + len - 1 > n) && return false
        all(j -> (bytes[j] & 0xc0) == 0x80, (i + 1):(i + len - 1)) || return false # noidiom
        i += len
    end
    return true
end

# A token's piece as `/tokenize` shows it: a string, or the array of its bytes when they
# are not UTF-8.
function piece_json(tok, id)
    bytes = AnviLLM.detokenize!(UInt8[], tok, (id,); special = true)
    return structurally_utf8(bytes) ? scrub(String(bytes)) : Int.(bytes)
end

"""
    tokenize_response(engine, body) -> JSON.Object

The body of `POST /tokenize`: `{"tokens": [...]}` for the request's `content` (a string, or
an array of strings and token ids; without it, no tokens), with `add_special` (default
false) and `parse_special` (default true) as in llama.cpp. With `with_pieces`, each token is
`{"id", "piece"}`, the piece a string, or an array of bytes when they are not valid UTF-8.
"""
function tokenize_response(e, body)
    add_special, parse_special, with_pieces = flag(body, "add_special", false), flag(body, "parse_special", true), flag(body, "with_pieces", false)
    haskey(body, "content") || return obj("tokens" => Any[])
    tok = e.tokenizer
    ids = tokenize_mixed(tok, body["content"]; add_special, parse_special)
    with_pieces || return obj("tokens" => ids)
    return obj("tokens" => Any[obj("id" => id, "piece" => piece_json(tok, id)) for id in ids])
end

"""
    detokenize_response(engine, body) -> JSON.Object

The body of `POST /detokenize`: `{"content": text}` for the request's `tokens`, special
tokens included; without them, the empty string.
"""
function detokenize_response(e, body)
    tokens = get(body, "tokens", Any[])
    tokens isa AbstractVector || throw(bad_request("'tokens' must be an array of token ids"))
    bytes = AnviLLM.detokenize!(UInt8[], e.tokenizer, Int32[token_id(t) for t in tokens]; special = true)
    return obj("content" => scrub(String(bytes)))
end

"""
    apply_template_response(engine, body) -> JSON.Object

The body of `POST /apply-template`: `{"prompt": text}`, the chat template's rendering of the
chat-completions request `body`, without the BOS token the tokenizer adds itself.
"""
apply_template_response(e, body) = obj("prompt" => chat_prompt(e, body))

"""
    count_response(convert, object)

A function of the engine and a request body that answers `{"input_tokens": n}` with the
number of tokens the prompt of `convert(body)` (a chat-completions request) runs as when it
is generated from. `object` adds `"object": "response.input_tokens"`, as llama.cpp does for
the OpenAI endpoints.
"""
count_response(convert, object::Bool) = function (e, body)
    n = length(first(prompt_ids(e, convert(body))))
    return object ? obj("input_tokens" => n, "object" => "response.input_tokens") : obj("input_tokens" => n)
end

# --- the Responses API's request as a chat-completions request --------------------------------

is_array(d, key) = haskey(d, key) && d[key] isa AbstractVector
is_string(d, key) = haskey(d, key) && d[key] isa AbstractString

function response_content_part(part)
    part isa AbstractDict || throw(bad_request("a content part must be an object"))
    type = get(part, "type", "")
    if type == "input_text"
        haskey(part, "text") || throw(bad_request("'Input text' requires 'text'"))
        return obj("text" => part["text"], "type" => "text")
    elseif type == "input_image"
        haskey(part, "image_url") || throw(bad_request("'image_url' is required"))
        return obj("image_url" => obj("url" => part["image_url"]), "type" => "image_url")
    elseif type == "input_file"
        throw(bad_request("'input_file' is not supported"))
    end
    throw(bad_request("'type' must be one of 'input_text', 'input_image', or 'input_file'"))
end

function response_output_part(part)
    part isa AbstractDict || throw(bad_request("a content part must be an object"))
    type = get(part, "type", "")
    if type in ("output_text", "input_text")
        is_string(part, "text") || throw(bad_request("'Output text' requires 'text'"))
        return obj("text" => part["text"], "type" => "text")
    elseif type == "refusal"
        is_string(part, "refusal") || throw(bad_request("'Refusal' requires 'refusal'"))
        return obj("refusal" => part["refusal"], "type" => "refusal")
    end
    throw(bad_request("'type' must be one of 'output_text' or 'refusal'"))
end

function response_tool_output(output)
    output isa AbstractDict && haskey(output, "type") || throw(bad_request("Output of tool call missing 'type' field"))
    type = output["type"]
    type in ("input_text", "input_image") || throw(bad_request("Output of tool call should be 'Input text' or 'Input image'"))
    part = obj(output...)
    part["type"] = type == "input_text" ? "text" : "image_url"
    if type == "input_image"
        haskey(output, "image_url") || throw(bad_request("'image_url' is required"))
        part["image_url"] = obj("url" => output["image_url"])
    end
    return part
end

# Appends the Responses input `item` to the chat `messages`; an assistant item that follows
# an assistant message joins it.
function push_response_item!(messages, item)
    item isa AbstractDict || throw(bad_request("Cannot determine type of 'item'"))
    item = obj(item...)
    prev = isempty(messages) || get(messages[end], "role", "") != "assistant" ? nothing : messages[end]
    is_string(item, "content") && (item["content"] = Any[obj("text" => item["content"], "type" => "input_text")])
    type = get(item, "type", nothing)
    role = get(item, "role", nothing)
    if is_array(item, "content") && role in ("user", "system", "developer")
        content = Any[response_content_part(p) for p in item["content"]]
        delete!(item, "type")
        delete!(item, "status")
        item["content"] = content
        push!(messages, item)
    elseif role == "assistant" && type == "message"
        content = is_array(item, "content") ? Any[response_output_part(p) for p in item["content"]] : Any[]
        if isnothing(prev)
            delete!(item, "status")
            delete!(item, "type")
            item["content"] = content
            push!(messages, item)
        else
            is_array(prev, "content") || (prev["content"] = Any[])
            append!(prev["content"], content)
        end
    elseif type == "function_call" && is_string(item, "arguments") && is_string(item, "call_id") && is_string(item, "name")
        call = obj("function" => obj("arguments" => item["arguments"], "name" => item["name"]), "id" => item["call_id"], "type" => "function")
        if isnothing(prev)
            push!(messages, obj("role" => "assistant", "tool_calls" => Any[call]))
        else
            is_array(prev, "tool_calls") || (prev["tool_calls"] = Any[])
            push!(prev["tool_calls"], call)
        end
    elseif type == "function_call_output" && is_string(item, "call_id") && (is_string(item, "output") || is_array(item, "output"))
        output = item["output"]
        content = output isa AbstractString ? output : Any[response_tool_output(o) for o in output]
        push!(messages, obj("content" => content, "role" => "tool", "tool_call_id" => item["call_id"]))
    elseif type == "reasoning" && is_array(item, "summary")
        is_array(item, "content") || throw(bad_request("item['content'] is not an array"))
        isempty(item["content"]) && throw(bad_request("item['content'] is empty"))
        part = first(item["content"])
        part isa AbstractDict && is_string(part, "text") || throw(bad_request("item['content']['text'] is not a string"))
        if isnothing(prev)
            push!(messages, obj("role" => "assistant", "content" => Any[], "reasoning_content" => part["text"]))
        else
            prev["reasoning_content"] = part["text"]
        end
    else
        throw(bad_request("Cannot determine type of 'item'"))
    end
    return messages
end

"""
    responses_to_openai(body) -> JSON.Object

The chat-completions request equivalent to an OpenAI Responses request, as llama.cpp maps
it: `instructions` becomes a system message, `input` messages, `function_call` items
`tool_calls`, `function_call_output` items `tool` messages and `reasoning` items
`reasoning_content`; function `tools` are kept, other kinds dropped; `max_output_tokens`
becomes `max_tokens` and `reasoning.effort` `reasoning_effort`; the entries of
`extra_params` are merged into the request. Throws an `ApiError` for a request llama.cpp
rejects, including one with `previous_response_id`.
"""
function responses_to_openai(body::AbstractDict)
    haskey(body, "input") || throw(bad_request("'input' is required"))
    previous = get(body, "previous_response_id", nothing)
    isnothing(previous) || previous == "" || throw(bad_request("'previous_response_id' is not supported"))
    input = body["input"]
    out = obj(body...)
    delete!(out, "input")
    messages = Any[]
    if haskey(body, "instructions")
        instructions = body["instructions"]
        isnothing(instructions) || instructions isa AbstractString || throw(bad_request("'instructions' must be a string"))
        push!(messages, obj("role" => "system", "content" => something(instructions, "")))
        delete!(out, "instructions")
    end
    if input isa AbstractString
        push!(messages, obj("role" => "user", "content" => input))
    elseif input isa AbstractVector
        foreach(item -> push_response_item!(messages, item), input)
    else
        throw(bad_request("'input' must be a string or array of objects"))
    end
    out["messages"] = messages
    if haskey(body, "tools")
        tools = body["tools"]
        tools isa AbstractVector || throw(bad_request("'tools' must be an array of objects"))
        delete!(out, "tools")
        converted = Any[]
        for tool in tools
            tool isa AbstractDict && get(tool, "type", "") == "function" || continue
            fn = obj(tool...)
            delete!(fn, "type")
            haskey(fn, "strict") || (fn["strict"] = true)
            push!(converted, obj("type" => "function", "function" => fn))
        end
        isempty(converted) || (out["tools"] = converted)
    end
    if haskey(body, "max_output_tokens")
        delete!(out, "max_output_tokens")
        out["max_tokens"] = body["max_output_tokens"]
    end
    if haskey(body, "reasoning")
        reasoning = body["reasoning"]
        reasoning isa AbstractDict && haskey(reasoning, "effort") && (out["reasoning_effort"] = reasoning["effort"])
        delete!(out, "reasoning")
    end
    if haskey(body, "text")
        text = body["text"]
        text isa AbstractDict || throw(bad_request("'text' must be an object"))
        delete!(out, "text")
        if haskey(text, "format")
            format = text["format"]
            format isa AbstractDict || throw(bad_request("'text.format' must be an object"))
            get(format, "type", "") in ("", "text", "json_object", "json_schema") || throw(bad_request("'text.format.type' must be one of 'text', 'json_object', or 'json_schema'"))
        end
    end
    if haskey(body, "extra_params")
        extra = body["extra_params"]
        delete!(out, "extra_params")
        extra isa AbstractDict && merge!(out, extra)
    end
    return out
end

"""
    TOKEN_ROUTES

The POST routes that answer from the model's tokenizer and template, and the function of the
engine and request body that answers each.
"""
const TOKEN_ROUTES = Dict{String, Function}(
    "/tokenize" => tokenize_response,
    "/detokenize" => detokenize_response,
    "/apply-template" => apply_template_response,
    "/v1/messages/count_tokens" => count_response(anthropic_to_openai, false),
    "/chat/completions/input_tokens" => count_response(identity, true),
    "/v1/chat/completions/input_tokens" => count_response(identity, true),
    "/responses/input_tokens" => count_response(responses_to_openai, true),
    "/v1/responses/input_tokens" => count_response(responses_to_openai, true),
)
