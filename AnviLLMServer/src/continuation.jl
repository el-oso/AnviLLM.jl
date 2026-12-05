# Continuing the assistant's last message: what llama-server does with `continue_final_message`
# and, unless started with `--no-prefill-assistant`, with a request whose last message is the
# assistant's (tools/server/server-common.cpp, and the `continue_final_message` branches of
# `common_chat_params_init_qwen3_coder`, `_gemma4` and `_muse_glimmer`).
#
# The prompt is the template's rendering of the messages before the last one, without a generation
# prompt, followed by the model's turn as far as the last message wrote it: its reasoning, and with
# `content`, the end of the reasoning and the content. The reply continues from there; the reply
# parser takes the whole turn, so the message that results holds the prefill and the continuation.

"""
    Continuation(mode, message)

The assistant message a reply continues: `mode` is `:reasoning` (the reply goes on with the
reasoning) or `:content` (with the content, after the whole reasoning).
"""
struct Continuation
    mode::Symbol
    message::AbstractDict
end

# `common_chat_continuation_parse`: `:none`, `:auto`, `:reasoning` or `:content`.
function continuation_mode(value)
    isnothing(value) && return :none
    value isa Bool && return value ? :auto : :none
    value == "reasoning_content" && return :reasoning
    value == "content" && return :content
    throw(bad_request("Invalid continue_final_message: expected a boolean, \"content\" or \"reasoning_content\""))
end

role_of(message) = message isa AbstractDict ? get(message, "role", nothing) : nothing

# The text of a message's `content`: a string, or the text parts joined by a newline.
function content_text(message)
    content = get(message, "content", nothing)
    content isa AbstractString && return String(content)
    content isa AbstractVector || return ""
    parts = String[String(p["text"]) for p in content if p isa AbstractDict && get(p, "type", nothing) == "text" && get(p, "text", nothing) isa AbstractString]
    return join(parts, "\n")
end

function reasoning_text(message)
    r = get(message, "reasoning_content", nothing)
    return r isa AbstractString ? String(r) : ""
end

"""
    request_continuation(body, prefill_assistant) -> Union{Nothing, Continuation}

The message a chat request asks to continue, or `nothing`. A request continues its last message
when it says so (`continue_final_message`: `true`, `"content"` or `"reasoning_content"`), and with
`prefill_assistant` when that message is the assistant's. Throws the 400 errors llama-server answers
for two assistant messages at the end, for `add_generation_prompt` with a continuation, and for a
message that holds tool calls.
"""
function request_continuation(body::AbstractDict, prefill_assistant::Bool)
    messages = get(body, "messages", nothing)
    messages isa AbstractVector || return nothing
    mode = continuation_mode(get(body, "continue_final_message", nothing))
    generation_prompt = get(body, "add_generation_prompt", true)
    generation_prompt isa Bool || (generation_prompt = true)
    last_is_assistant = !isempty(messages) && role_of(last(messages)) == "assistant"
    if mode === :none && prefill_assistant && last_is_assistant
        length(messages) >= 2 && role_of(messages[end - 1]) == "assistant" &&
            throw(bad_request("Cannot have 2 or more assistant messages at the end of the list."))
        mode = :auto
        generation_prompt = false
    end
    mode === :none && return nothing
    generation_prompt && throw(bad_request("Cannot set both add_generation_prompt and continue_final_message to true."))
    isempty(messages) && return nothing
    message = last(messages)
    message isa AbstractDict || return nothing
    calls = get(message, "tool_calls", nothing)
    last_is_assistant && calls isa AbstractVector && !isempty(calls) &&
        throw(bad_request("Cannot continue an assistant message that contains tool calls."))
    if mode === :auto
        mode = !isempty(reasoning_text(message)) && isempty(content_text(message)) ? :reasoning : :content
    end
    return Continuation(mode, message)
end

"""
    continuation_prompt(format, rendered, c) -> Union{Nothing, String}

The start of the model's turn that continues `c`, which follows `rendered`, the template's rendering of
the messages before it; `nothing` for a reply format whose turn is not built (only Qwen, Gemma 4 and
Muse Glimmer have one).
"""
continuation_prompt(::ReplyFormat, rendered, c::Continuation) = nothing

function continuation_prompt(format::QwenReply, rendered, c::Continuation)
    turn = QWEN_GENERATION_PREFIX
    if format.thinking
        turn *= (format.compact ? "<think>" : "<think>\n") * reasoning_text(c.message)
        c.mode === :content && (turn *= format.compact ? "</think>" : "\n</think>\n\n")
    end
    c.mode === :content && (turn *= content_text(c.message))
    return turn
end

function continuation_prompt(::GemmaReply, rendered, c::Continuation)
    turn = endswith(rendered, "<turn|>\n") ? GEMMA_TURN : ""
    turn *= "<|channel>thought\n" * reasoning_text(c.message)
    c.mode === :content && (turn *= "<channel|>" * content_text(c.message))
    return turn
end

function continuation_prompt(::MuseReply, rendered, c::Continuation)
    turn = "<|start|>assistant to=self<|message|>" * reasoning_text(c.message)
    c.mode === :content && (turn *= "<|eom|><|start|>assistant to=user<|message|>" * content_text(c.message))
    return turn
end
