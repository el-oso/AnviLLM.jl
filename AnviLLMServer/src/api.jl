# The wire formats: request parsing, the Anthropic-to-OpenAI request mapping, response
# bodies, and the stream events of both APIs.

"""
    ApiError(status, type, message, extra = Pair{String, Any}[])

An error to report to the client as an HTTP `status` with an error body. `extra` are further
fields of the OpenAI error object (`"n_ctx" => 4096`).
"""
struct ApiError <: Exception
    status::Int
    type::String
    message::String
    extra::Vector{Pair{String, Any}}
end
ApiError(status, type, message) = ApiError(status, type, message, Pair{String, Any}[])

bad_request(message) = ApiError(400, "invalid_request_error", message)

obj(pairs...) = JSON.Object{String, Any}(pairs...)

# --- requests -------------------------------------------------------------------------------

"""
    GenSpec

What a request asks of the generation loop: sampling settings, seed, `max_tokens` (negative:
until the end token or a stop string, or the context is full when there is no context shift), stop
strings, the tools whose calls are parsed (name to parameter schema), the streaming options, the
context shift's `n_keep` and `n_discard`, the `constraint` on the reply text, if any, and the reasoning budget
(`reasoning_budget`, the tokens a reasoning block may hold, negative for no limit; `reasoning_budget_message`, text forced before the
end tag when it is spent; see [`reasoning_budget_fields`](@ref)).
"""
struct GenSpec
    sampling::SamplingParams
    seed::UInt64
    max_tokens::Int
    stops::Vector{String}
    tools::Dict{String, Any}
    stream::Bool
    include_usage::Bool
    n_keep::Union{Nothing, Int} # tokens a context shift keeps (`nothing`: the server's default; -1: the whole prompt)
    n_discard::Int # tokens a context shift discards after those (0: half of the rest)
    constraint::Union{Nothing, Constraint}
    n_probs::Int # candidate tokens reported per generated token (0: none), see `probs_fields`
    post_sampling_probs::Bool # report the probabilities after the sampler chain, not the model's
    tool_spec::ToolSpec # the request's `tools`, `tool_choice` and `parallel_tool_calls`
    reasoning_budget::Int
    reasoning_budget_message::String
end

# An integer-valued request field of at least `lo`.
function int_field(body, key, default, lo)
    v = number_field(body, key, default)
    isnothing(v) && return v
    isinteger(v) || throw(bad_request("'$key' must be an integer"))
    v >= lo || throw(bad_request("'$key' must be at least $lo"))
    v <= typemax(Int32) || throw(bad_request("'$key' must be at most $(typemax(Int32))"))
    return Int(v)
end

function number_field(body, key, default)
    v = get(body, key, nothing)
    isnothing(v) && return default
    v isa Real && !(v isa Bool) || throw(bad_request("'$key' must be a number"))
    return v
end

# An integer-valued request field in `lo:typemax(Int32)`, truncated toward zero as
# llama-server reads a JSON number into an `int`; an out-of-range value is an error.
function count_field(body, key, default, lo)
    v = number_field(body, key, default)
    isnothing(v) && return v
    isfinite(v) || throw(bad_request("'$key' must be a finite number"))
    # A value no `Int` holds is out of range whatever the range.
    abs(v) < 2.0^62 || throw(bad_request("'$key' must be between $lo and $(typemax(Int32)), but got $(v)"))
    t = trunc(Int, v)
    lo <= t <= typemax(Int32) || throw(bad_request("'$key' must be between $lo and $(typemax(Int32)), but got $t"))
    return t
end

"""
    loops_field(body, default, loops_max) -> Int

The loop count a request asks a dory2 model for: `num_loops`, or `vllm_xargs.num_loops` (the form the model card's clients
send), and `default` when it gives neither. A `vllm_xargs` that is not an object, a count that is not an integer in
`1:loops_max`, two that differ, or either field for a model without loops (`loops_max` 0) is a 400.
"""
function loops_field(body, default, loops_max)
    xargs = get(body, "vllm_xargs", nothing)
    isnothing(xargs) || xargs isa AbstractDict || throw(bad_request("'vllm_xargs' must be an object, not $(JSON.json(xargs))"))
    direct, nested = get(body, "num_loops", nothing), isnothing(xargs) ? nothing : get(xargs, "num_loops", nothing)
    isnothing(direct) && isnothing(nested) && return default
    iszero(loops_max) && throw(bad_request("'num_loops' applies to dory2 models only"))
    for (key, k) in (("num_loops", direct), ("vllm_xargs.num_loops", nested))
        isnothing(k) || k isa Integer && !(k isa Bool) && 1 <= k <= loops_max ||
            throw(bad_request("'$key' must be an integer in 1:$loops_max, not $(JSON.json(k))"))
    end
    isnothing(direct) || isnothing(nested) || direct == nested ||
        throw(bad_request("'num_loops' ($(JSON.json(direct))) and 'vllm_xargs.num_loops' ($(JSON.json(nested))) differ; give one loop count in 1:$loops_max"))
    return Int(something(direct, nested))
end

"""
    penalty_error(repeat, frequency, presence) -> Union{Nothing, String}

Why `common_sampler_init` refuses these penalties, or `nothing`: the repeat penalty must be finite and
positive with a finite inverse, the frequency and presence penalties finite (as `Float32`, which llama.cpp uses).
"""
function penalty_error(repeat, frequency, presence)
    r, f, p = Float32(repeat), Float32(frequency), Float32(presence)
    isfinite(r) && r > 0 && isfinite(1 / r) || return "penalty_repeat must be finite and greater than 0"
    isfinite(f) || return "penalty_freq must be finite"
    isfinite(p) || return "penalty_present must be finite"
    return nothing
end

# A number request field clamped to `lo:hi`, as llama-server limits it.
clamped_field(body, key, default, lo, hi) = (v = number_field(body, key, default); isnothing(v) ? v : clamp(v, lo, hi))

# An integer request field truncated toward zero and clamped to `lo:hi`.
clamped_count(body, key, default, lo, hi) = (v = number_field(body, key, default); isnothing(v) ? v : trunc(Int, clamp(v, lo, hi)))

# `strtol(s, &end, 10)` as llama-server reads a `logit_bias` key: the number, or `nothing`
# when the key does not end where the number does (then the key is token text). An empty key
# is the number 0. The value wraps to 32 bits like the assignment to a `llama_token`.
function key_token(key::AbstractString)
    m = match(r"^[ \t\n\x0b\f\r]*([+-]?[0-9]+)\z", key)
    isnothing(m) && return isempty(key) ? Int32(0) : nothing
    v = parse(BigInt, m.captures[1])
    v = clamp(v, typemin(Int64), typemax(Int64))
    return (v % Int32)
end

# The bias of a `logit_bias` entry: a number, or `false` for `-Inf`; `nothing` for any other value.
function bias_value(v)
    v isa Bool && return v ? nothing : -Inf32
    v isa Real && return Float32(v)
    return nothing
end

"""
    logit_bias_entries(value, tokenizer) -> Vector{Pair{Int32, Float32}}

The `token id => bias` pairs of a request's `logit_bias`, read as llama-server reads it:
an array of `[token, bias]` pairs or an object of `token => bias` (a key that is a whole
integer is a token id, any other is text whose tokens all get the bias), where a token is a
0-based id below the vocabulary's size or text, and a bias is a number or `false` (`-Inf`).
Entries of any other form are skipped, as are ids outside the vocabulary.
"""
function logit_bias_entries(value, tokenizer)
    entries = Pair{Int32, Float32}[]
    V = tokenizer.nvocab
    text_tokens(s) = AnviLLM.tokenize(tokenizer, String(s); parse_special = false, add_special = false)
    if value isa AbstractVector
        for el in value
            el isa AbstractVector && length(el) == 2 || continue
            b = bias_value(el[2])
            isnothing(b) && continue
            t = el[1]
            if t isa Integer && !(t isa Bool)
                0 <= t < V && push!(entries, Int32(t) => b)
            elseif t isa AbstractString
                for id in text_tokens(t)
                    push!(entries, id => b)
                end
            end
        end
    elseif value isa AbstractDict
        for (k, v) in value
            b = bias_value(v)
            isnothing(b) && continue
            t = key_token(k)
            if isnothing(t)
                for id in text_tokens(k)
                    push!(entries, id => b)
                end
            else
                0 <= t < V && push!(entries, t => b)
            end
        end
    end
    return entries
end

# `dry_base`: a value below 1 is replaced by the default, as llama-server does.
function dry_base_field(body, default)
    v = number_field(body, "dry_base", default)
    return v < 1 ? default : v
end

# `dry_sequence_breakers`: a non-empty array of strings, repeated ones dropped, at most `DRY_MAX_BREAKERS` distinct.
function breaker_texts(body, default)
    raw = get(body, "dry_sequence_breakers", nothing)
    isnothing(raw) && return default
    raw isa AbstractVector && all(x -> x isa AbstractString, raw) && !isempty(raw) || throw(bad_request("'dry_sequence_breakers' must be a non-empty array of strings"))
    texts = unique(String.(raw))
    length(texts) <= AnviLLM.DRY_MAX_BREAKERS || throw(bad_request("'dry_sequence_breakers' must contain at most $(AnviLLM.DRY_MAX_BREAKERS) distinct entries"))
    return texts
end

# `samplers`: an array of sampler names or a string of their one-letter names; any other value is
# ignored, as llama-server ignores it. Names that match no sampler are left out, as there.
function samplers_field(body, default)
    raw = get(body, "samplers", nothing)
    if raw isa AbstractVector
        all(x -> x isa AbstractString, raw) || throw(bad_request("'samplers' must be an array of strings or a string"))
        types, unknown = AnviLLM.sampler_types(raw)
    elseif raw isa AbstractString
        types, unknown = AnviLLM.sampler_types_from_chars(raw)
    else
        return default
    end
    isempty(unknown) || @warn "samplers: unable to match $(join(repr.(unknown), ", "))" maxlog = 1
    for t in types
        t in (:infill, :adaptive_p) && throw(bad_request("the $t sampler is not supported"))
    end
    return types
end

"""
    sampling_params(body; tokenizer = nothing, suppress = (), breakers = nothing) -> SamplingParams

The sampling settings of a request body, read as llama-server reads them (`server-schema.cpp`);
absent ones take llama-server's built-in defaults. Numbers that llama-server clamps are clamped,
`repeat_last_n`, `dry_allowed_length`, `dry_penalty_last_n` and `min_keep` outside `0:typemax(Int32)`
are errors, and `samplers` names the samplers in order. `logit_bias` ([`logit_bias_entries`](@ref))
and `ignore_eos` (the end-of-generation tokens get `-Inf`) need the model's `tokenizer`; `suppress`
are the model's own tokens to remove, which always get `-Inf`. With DRY on and a `tokenizer`,
`breakers(tokenizer, texts)` (`AnviLLM.dry_breakers` by default) turns the sequence breakers into tokens.
"""
function sampling_params(body::AbstractDict; tokenizer = nothing, suppress = (), breakers = nothing)
    d = SamplingParams()
    bias = Pair{Int32, Float32}[]
    raw = get(body, "logit_bias", nothing)
    ignore = get(body, "ignore_eos", nothing)
    isnothing(ignore) || ignore isa Bool || throw(bad_request("'ignore_eos' must be a boolean"))
    if !isnothing(raw) || ignore === true
        isnothing(tokenizer) && throw(bad_request("'logit_bias' and 'ignore_eos' need the model's vocabulary"))
        isnothing(raw) || append!(bias, logit_bias_entries(raw, tokenizer))
        ignore === true && append!(bias, (Int32(t) => -Inf32 for t in tokenizer.eog))
    end
    append!(bias, (Int32(t) => -Inf32 for t in suppress))
    dry_multiplier = number_field(body, "dry_multiplier", d.dry_multiplier)
    dry_base = dry_base_field(body, d.dry_base)
    dry_penalty_last_n = count_field(body, "dry_penalty_last_n", d.dry_penalty_last_n, 0)
    texts = breaker_texts(body, d.dry_sequence_breakers)
    dry_on = !iszero(dry_multiplier) && dry_base >= 1 && dry_penalty_last_n > 0
    tokens = Pair{Int32, Vector{Int32}}[]
    if dry_on && !isnothing(tokenizer)
        tokens = isnothing(breakers) ? AnviLLM.dry_breakers(tokenizer, texts) : breakers(tokenizer, texts)
    end
    repeat_penalty = number_field(body, "repeat_penalty", d.repeat_penalty)
    frequency_penalty = number_field(body, "frequency_penalty", d.frequency_penalty)
    presence_penalty = number_field(body, "presence_penalty", d.presence_penalty)
    msg = penalty_error(repeat_penalty, frequency_penalty, presence_penalty)
    isnothing(msg) || throw(bad_request("Failed to initialize samplers: $msg"))
    return SamplingParams(;
        temperature = clamped_field(body, "temperature", d.temperature, 0, Inf),
        top_k = clamped_count(body, "top_k", d.top_k, 0, typemax(Int32)),
        top_p = clamped_field(body, "top_p", d.top_p, 0, 1),
        min_p = clamped_field(body, "min_p", d.min_p, 0, 1),
        repeat_penalty, frequency_penalty, presence_penalty,
        penalty_last_n = count_field(body, "repeat_last_n", d.penalty_last_n, 0),
        logit_bias = bias,
        min_keep = count_field(body, "min_keep", d.min_keep, 0),
        typical_p = number_field(body, "typical_p", d.typical_p),
        top_n_sigma = number_field(body, "top_n_sigma", d.top_n_sigma),
        xtc_probability = clamped_field(body, "xtc_probability", d.xtc_probability, 0, 1),
        xtc_threshold = clamped_field(body, "xtc_threshold", d.xtc_threshold, 0, 1),
        dynatemp_range = number_field(body, "dynatemp_range", d.dynatemp_range),
        dynatemp_exponent = number_field(body, "dynatemp_exponent", d.dynatemp_exponent),
        dry_multiplier, dry_base,
        dry_allowed_length = count_field(body, "dry_allowed_length", d.dry_allowed_length, 0),
        dry_penalty_last_n,
        dry_sequence_breakers = texts,
        dry_breakers = tokens,
        mirostat = clamped_count(body, "mirostat", d.mirostat, 0, 2),
        mirostat_tau = number_field(body, "mirostat_tau", d.mirostat_tau),
        mirostat_eta = number_field(body, "mirostat_eta", d.mirostat_eta),
        samplers = samplers_field(body, d.samplers),
    )
end

# The fields that limit the reply's tokens, in the order llama-server looks for them.
const TOKEN_LIMIT_KEYS = ("n_predict", "max_completion_tokens", "max_tokens")

# The request fields of the reasoning budget, in the order llama-server looks for them.
const REASONING_BUDGET_KEYS = ("reasoning_budget_tokens", "thinking_budget_tokens")

"""
    reasoning_budget_fields(body, server = (-1, "")) -> (tokens, message)

The reasoning budget of a request, as llama-server reads it: `reasoning_budget_tokens` (or its alias
`thinking_budget_tokens`), an integer from -1, where -1 (or absent) means the `server`'s setting (a negative
setting means no limit), and `reasoning_budget_message`, the text forced before the end of the reasoning when
the budget is spent (absent: the server's, which is empty unless set).
"""
function reasoning_budget_fields(body, server = (-1, ""))
    key = findfirst(k -> !isnothing(get(body, k, nothing)), REASONING_BUDGET_KEYS)
    tokens = isnothing(key) ? -1 : count_field(body, REASONING_BUDGET_KEYS[key], nothing, -1)
    tokens == -1 && (tokens = server[1])
    message = get(body, "reasoning_budget_message", nothing)
    isnothing(message) && (message = server[2])
    message isa AbstractString || throw(bad_request("'reasoning_budget_message' must be a string"))
    return tokens, String(message)
end

"""
    gen_spec(body; default_constraint = nothing, tokenizer = nothing, suppress = ()) -> GenSpec

Read the generation settings of an OpenAI chat-completions request body. Absent sampling
settings take llama-server's built-in defaults ([`sampling_params`](@ref), which `tokenizer`
and `suppress` are passed to); a request without `seed` gets a random one. The reply's token
limit is the first present of `n_predict`, `max_completion_tokens` and `max_tokens` (an
integer from -1, which means no limit), as llama-server reads them. The `grammar`, `json_schema` and `response_format` fields
constrain the reply ([`request_constraint`](@ref)), or `default_constraint` does when they are
absent (and no tool can be called); a request with tools and a `grammar` is an error, as in
llama.cpp. A reply constrained by a schema is parsed without tools, as llama.cpp parses it.
"""
function gen_spec(body::AbstractDict; default_constraint = nothing, tokenizer = nothing, suppress = (), breakers = nothing, reasoning_budget = (-1, ""))
    sampling = sampling_params(body; tokenizer, suppress, breakers)
    AnviLLM.dry_enabled(sampling) && isnothing(tokenizer) && throw(bad_request("DRY needs the model's vocabulary"))
    seed = number_field(body, "seed", -1)
    seed = seed < 0 ? rand(UInt64) : UInt64(seed)
    limit = findfirst(k -> !isnothing(get(body, k, nothing)), TOKEN_LIMIT_KEYS)
    max_tokens = isnothing(limit) ? -1 : count_field(body, TOKEN_LIMIT_KEYS[limit], nothing, -1)
    stop = get(body, "stop", nothing)
    stops = stop isa AbstractString ? [String(stop)] : stop isa AbstractVector && all(x -> x isa AbstractString, stop) ? String.(stop) :
        isnothing(stop) ? String[] : throw(bad_request("'stop' must be a string or an array of strings"))
    tool_spec = request_tools(body)
    tools = Dict{String, Any}()
    if tool_spec.choice !== :none
        for tool in tool_spec.tools
            fn = tool["function"]
            tools[String(fn["name"])] = get(fn, "parameters", obj())
        end
    end
    options = get(body, "stream_options", nothing)
    include_usage = options isa AbstractDict && get(options, "include_usage", false) === true
    n_keep = int_field(body, "n_keep", nothing, -1)
    n_discard = int_field(body, "n_discard", 0, 0)
    tools_active = !isempty(tools)
    tools_active && haskey(body, "grammar") && throw(bad_request("Cannot use custom grammar constraints with tools."))
    constraint = request_constraint(body, tools_active ? nothing : default_constraint)
    isnothing(constraint) || constraint.kind !== :json_schema || empty!(tools)
    n_probs, post_sampling_probs = probs_fields(body)
    budget_tokens, budget_message = reasoning_budget_fields(body, reasoning_budget)
    return GenSpec(sampling, seed, max_tokens, stops, tools, get(body, "stream", false) === true, include_usage, n_keep, n_discard, constraint, n_probs, post_sampling_probs, tool_spec, budget_tokens, budget_message)
end

const BILLING_HEADER = "x-anthropic-billing-header:"

# A system prompt that starts with Claude Code's billing header has the 5-character `cch=` stamp
# in it, which changes with every request, set to `fffff`, so that the prompt's tokens stay the
# same and a request can continue from the previous one's. Any other text is unchanged.
function normalize_billing_header(text::String)
    startswith(text, BILLING_HEADER) || return text
    found = findnext("cch=", text, ncodeunits(BILLING_HEADER) + 1)
    isnothing(found) && return text
    stamp = first(found) + 4
    stamp + 5 <= ncodeunits(text) && codeunit(text, stamp + 5) == UInt8(';') || return text
    bytes = collect(codeunits(text))
    bytes[stamp:(stamp + 4)] .= UInt8('f')
    return String(bytes)
end

# The text of an Anthropic `system`: a string, or an array whose text blocks are joined.
function system_text(system)
    system isa AbstractString && return normalize_billing_header(String(system))
    system isa AbstractVector || return ""
    return join((normalize_billing_header(text_block(b)) for b in system if is_text_block(b)))
end

is_text_block(b) = b isa AbstractDict && get(b, "type", nothing) == "text"

# A text block's text; empty when the block has none or it is not a string.
text_block(b) = (t = get(b, "text", nothing); t isa AbstractString ? String(t) : "")

# Text of an Anthropic content that is a string or an array of text blocks.
function block_text(content)
    content isa AbstractString && return String(content)
    content isa AbstractVector || return ""
    return join((text_block(b) for b in content if is_text_block(b)))
end

"""
    anthropic_to_openai(body) -> JSON.Object

The OpenAI chat-completions request equivalent to an Anthropic Messages request, as
llama.cpp maps it: `system` becomes a system message; `text` blocks become content;
`thinking` blocks `reasoning_content`; `tool_use` blocks `tool_calls`; `tool_result` blocks
`tool` messages after the message that held them; `tools[].input_schema` becomes
`function.parameters`; `stop_sequences` becomes `stop`; `n_keep`, `n_discard` and a dory2 model's `num_loops` and `vllm_xargs` are copied; `thinking` of type `enabled` becomes
`thinking_budget_tokens` (its `budget_tokens`, 10000 when absent), and other types set nothing.
"""
function anthropic_to_openai(body::AbstractDict)
    messages = Any[]
    system = get(body, "system", nothing)
    isnothing(system) || push!(messages, obj("role" => "system", "content" => system_text(system)))
    msgs = get(body, "messages", nothing)
    msgs isa AbstractVector || throw(bad_request("'messages' is required"))
    for msg in msgs
        content = get(msg, "content", nothing)
        if !(content isa AbstractVector)
            push!(messages, msg)
            continue
        end
        parts, reasoning, calls, results = Any[], "", Any[], Any[]
        for block in content
            type = get(block, "type", "")
            if type == "text"
                push!(parts, block)
            elseif type == "thinking"
                reasoning *= String(get(block, "thinking", ""))
            elseif type == "tool_use"
                push!(
                    calls, obj(
                        "id" => get(block, "id", ""), "type" => "function",
                        "function" => obj("name" => get(block, "name", ""), "arguments" => JSON.json(get(block, "input", obj()))),
                    )
                )
            elseif type == "tool_result"
                push!(results, obj("role" => "tool", "tool_call_id" => get(block, "tool_use_id", ""), "content" => block_text(get(block, "content", ""))))
            end
        end
        if !isempty(parts) || !isempty(calls) || !isempty(reasoning)
            m = obj("role" => get(msg, "role", "user"), "content" => isempty(parts) ? "" : parts)
            isempty(calls) || (m["tool_calls"] = calls)
            isempty(reasoning) || (m["reasoning_content"] = reasoning)
            push!(messages, m)
        end
        append!(messages, results)
    end
    out = obj("messages" => messages, "max_tokens" => get(body, "max_tokens", 4096))
    for k in ("n_keep", "n_discard")
        haskey(body, k) && (out[k] = body[k])
    end
    tools = get(body, "tools", nothing)
    if tools isa AbstractVector
        out["tools"] = Any[
            obj(
                "type" => "function",
                "function" => obj(
                    "name" => get(t, "name", ""), "description" => get(t, "description", ""),
                    "parameters" => get(t, "input_schema", obj()),
                )
            ) for t in tools
        ]
    end
    choice = get(body, "tool_choice", nothing)
    if choice isa AbstractDict
        type = get(choice, "type", "")
        type == "auto" && (out["tool_choice"] = "auto")
        type in ("any", "tool") && (out["tool_choice"] = "required")
    end
    haskey(body, "stop_sequences") && (out["stop"] = body["stop_sequences"])
    for key in ("temperature", "top_p", "top_k", "stream", "chat_template_kwargs", "num_loops", "vllm_xargs")
        haskey(body, key) && (out[key] = body[key])
    end
    thinking = get(body, "thinking", nothing)
    if thinking isa AbstractDict && get(thinking, "type", "") == "enabled"
        out["thinking_budget_tokens"] = something(get(thinking, "budget_tokens", nothing), 10000)
    end
    return out
end

# --- replies as the streams see them -------------------------------------------------------

random_id(prefix) = prefix * join(rand("0123456789abcdefghijklmnopqrstuvwxyz", 24))

"""
    ReplyDelta

What a reply gained since the previous one: `reasoning` and `content` text, and for tool
calls `(index, id, name, arguments)` where `name` is empty after the call's first mention.
"""
struct ReplyDelta
    reasoning::String
    content::String
    calls::Vector{@NamedTuple{index::Int, id::String, name::String, arguments::String}}
end

Base.isempty(d::ReplyDelta) = isempty(d.reasoning) && isempty(d.content) && isempty(d.calls)

"""
    ReplyDiffer()

Turns the successive parses of a growing reply into [`ReplyDelta`](@ref)s and gives each
tool call an id.
"""
mutable struct ReplyDiffer
    prev::ParsedReply
    ids::Vector{String}
end
ReplyDiffer() = ReplyDiffer(ParsedReply("", "", ToolCall[]), String[])

function grown(old::String, new::String, what)
    startswith(new, old) || error("the reply's $what changed instead of growing")
    return slice(new, ncodeunits(old) + 1, ncodeunits(new))
end

"""
    advance!(d::ReplyDiffer, reply::ParsedReply) -> ReplyDelta

The change from the previous reply to `reply`, which becomes the previous reply.
"""
function advance!(d::ReplyDiffer, reply::ParsedReply)
    old = d.prev
    length(reply.calls) >= length(old.calls) || error("the reply lost a tool call")
    calls = @NamedTuple{index::Int, id::String, name::String, arguments::String}[]
    for (k, call) in pairs(reply.calls)
        if k > length(old.calls)
            push!(d.ids, random_id("call_"))
            push!(calls, (index = k, id = d.ids[k], name = call.name, arguments = call.arguments))
        else
            args = grown(old.calls[k].arguments, call.arguments, "tool call arguments")
            isempty(args) || push!(calls, (index = k, id = d.ids[k], name = "", arguments = args))
        end
    end
    delta = ReplyDelta(grown(old.reasoning, reply.reasoning, "reasoning"), grown(old.content, reply.content, "content"), calls)
    d.prev = reply
    return delta
end

# --- OpenAI -------------------------------------------------------------------------------

tool_call_json(id, call) = obj("id" => id, "type" => "function", "function" => obj("name" => call.name, "arguments" => call.arguments))

openai_finish(finish, reply) = finish === :length ? "length" : isempty(reply.calls) ? "stop" : "tool_calls"

usage_json(prompt, completion, loops = 0) = loops_usage!(obj("prompt_tokens" => prompt, "completion_tokens" => completion, "total_tokens" => prompt + completion), loops)

# `usage` with a dory2 reply's loop count, `num_loops`; unchanged for a model without loops (`loops` 0).
loops_usage!(usage, loops) = (iszero(loops) || (usage["num_loops"] = loops); usage)

"""
    chat_response(id, model, reply, ids, finish, prompt_tokens, completion_tokens; logprobs = nothing, loops = 0) -> JSON.Object

An OpenAI `chat.completion` object; `logprobs` ([`probs_json`](@ref)) is the choice's `logprobs`, and the usage has a dory2
reply's loop count `loops` as `num_loops`.
"""
function chat_response(id, model, reply::ParsedReply, ids, finish, prompt_tokens, completion_tokens; logprobs = nothing, loops = 0)
    message = obj("role" => "assistant", "content" => reply.content)
    isempty(reply.reasoning) || (message["reasoning_content"] = reply.reasoning)
    isempty(reply.calls) || (message["tool_calls"] = Any[tool_call_json(ids[k], c) for (k, c) in pairs(reply.calls)])
    choice = obj("index" => 0, "message" => message, "finish_reason" => openai_finish(finish, reply))
    isnothing(logprobs) || (choice["logprobs"] = logprobs)
    return obj(
        "id" => id, "object" => "chat.completion", "created" => round(Int, time()), "model" => model,
        "choices" => Any[choice], "usage" => usage_json(prompt_tokens, completion_tokens, loops),
    )
end

"""
    chunk_json(id, model, delta, finish = nothing; logprobs = nothing) -> JSON.Object

An OpenAI `chat.completion.chunk` object; `delta` is a [`ReplyDelta`](@ref) or an object, and
`logprobs` ([`probs_json`](@ref)) is the choice's `logprobs`.
"""
function chunk_json(id, model, delta::ReplyDelta, finish = nothing; logprobs = nothing)
    d = obj()
    isempty(delta.reasoning) || (d["reasoning_content"] = delta.reasoning)
    isempty(delta.content) || (d["content"] = delta.content)
    if !isempty(delta.calls)
        d["tool_calls"] = map(delta.calls) do c
            entry = obj("index" => c.index - 1)
            isempty(c.name) || (entry["id"] = c.id; entry["type"] = "function")
            fn = obj()
            isempty(c.name) || (fn["name"] = c.name)
            isempty(c.arguments) || (fn["arguments"] = c.arguments)
            isempty(fn) || (entry["function"] = fn)
            entry
        end
    end
    return chunk_json(id, model, d, finish; logprobs)
end

function chunk_json(id, model, delta::JSON.Object, finish = nothing; logprobs = nothing)
    choice = obj("index" => 0, "delta" => delta, "finish_reason" => finish)
    isnothing(logprobs) || (choice["logprobs"] = logprobs)
    return obj("id" => id, "object" => "chat.completion.chunk", "created" => round(Int, time()), "model" => model, "choices" => Any[choice])
end

usage_chunk_json(id, model, prompt, completion, loops = 0) = obj(
    "id" => id, "object" => "chat.completion.chunk", "created" => round(Int, time()), "model" => model,
    "choices" => Any[], "usage" => usage_json(prompt, completion, loops),
)

sse(data) = string("data: ", data isa AbstractString ? data : JSON.json(data), "\n\n")
sse(event, data) = string("event: ", event, "\ndata: ", JSON.json(data), "\n\n")

openai_error(e::ApiError) = obj("error" => obj("code" => e.status, "message" => e.message, "type" => e.type, e.extra...))

# --- Anthropic ----------------------------------------------------------------------------

function anthropic_stop_reason(finish, reply)
    finish === :length && return "max_tokens"
    return isempty(reply.calls) ? "end_turn" : "tool_use"
end

function parse_arguments(arguments)
    try
        return JSON.parse(arguments)
    catch
        return obj()
    end
end

"""
    message_response(id, model, reply, ids, finish, stop_string, prompt, completion; loops = 0)

An Anthropic `message` object: `thinking`, `text` and `tool_use` content blocks; the usage has a dory2 reply's loop
count `loops` as `num_loops`.
"""
function message_response(id, model, reply::ParsedReply, ids, finish, stop_string, prompt_tokens, completion_tokens; loops = 0)
    content = Any[]
    isempty(reply.reasoning) || push!(content, obj("type" => "thinking", "thinking" => reply.reasoning, "signature" => ""))
    isempty(reply.content) || push!(content, obj("type" => "text", "text" => reply.content))
    for (k, c) in pairs(reply.calls)
        push!(content, obj("type" => "tool_use", "id" => ids[k], "name" => c.name, "input" => parse_arguments(c.arguments)))
    end
    return obj(
        "id" => id, "type" => "message", "role" => "assistant", "content" => content, "model" => model,
        "stop_reason" => isnothing(stop_string) ? anthropic_stop_reason(finish, reply) : "stop_sequence",
        "stop_sequence" => stop_string,
        "usage" => loops_usage!(obj("input_tokens" => prompt_tokens, "output_tokens" => completion_tokens), loops),
    )
end

anthropic_error(e::ApiError) = obj("type" => "error", "error" => obj("type" => e.type, "message" => e.message))

"""
    AnthropicStream(id, model)

The state of an Anthropic Messages stream: which content block is open. Its methods return
the text of the events to send.
"""
mutable struct AnthropicStream
    id::String
    model::String
    kind::Symbol # open block: :none, :thinking, :text or :tool
    tool::Int # index of the open tool call
    nblocks::Int
end
AnthropicStream(id, model) = AnthropicStream(id, model, :none, 0, 0)

function message_start(s::AnthropicStream, prompt_tokens)
    message = obj(
        "id" => s.id, "type" => "message", "role" => "assistant", "content" => Any[], "model" => s.model,
        "stop_reason" => nothing, "stop_sequence" => nothing,
        "usage" => obj("input_tokens" => prompt_tokens, "output_tokens" => 0),
    )
    return sse("message_start", obj("type" => "message_start", "message" => message))
end

function close_block!(s::AnthropicStream)
    s.kind === :none && return ""
    out = ""
    if s.kind === :thinking
        delta = obj("type" => "signature_delta", "signature" => "")
        out *= sse("content_block_delta", obj("type" => "content_block_delta", "index" => s.nblocks - 1, "delta" => delta))
    end
    s.kind = :none
    return out * sse("content_block_stop", obj("type" => "content_block_stop", "index" => s.nblocks - 1))
end

function open_block!(s::AnthropicStream, kind, block; tool = 0)
    s.kind === kind && s.tool == tool && return ""
    out = close_block!(s)
    s.kind, s.tool = kind, tool
    s.nblocks += 1
    return out * sse("content_block_start", obj("type" => "content_block_start", "index" => s.nblocks - 1, "content_block" => block))
end

block_delta(s, delta) = sse("content_block_delta", obj("type" => "content_block_delta", "index" => s.nblocks - 1, "delta" => delta))

"""
    block_events!(s::AnthropicStream, delta::ReplyDelta) -> String

The events for a reply's growth: blocks open in the order their content first appears, and
close when another kind of content starts.
"""
function block_events!(s::AnthropicStream, d::ReplyDelta)
    out = ""
    if !isempty(d.reasoning)
        out *= open_block!(s, :thinking, obj("type" => "thinking", "thinking" => ""))
        out *= block_delta(s, obj("type" => "thinking_delta", "thinking" => d.reasoning))
    end
    if !isempty(d.content)
        out *= open_block!(s, :text, obj("type" => "text", "text" => ""))
        out *= block_delta(s, obj("type" => "text_delta", "text" => d.content))
    end
    for c in d.calls
        out *= open_block!(s, :tool, obj("type" => "tool_use", "id" => c.id, "name" => c.name, "input" => obj()); tool = c.index)
        isempty(c.arguments) || (out *= block_delta(s, obj("type" => "input_json_delta", "partial_json" => c.arguments)))
    end
    return out
end

"""
    message_stop(s::AnthropicStream, stop_reason, stop_string, completion_tokens; loops = 0) -> String

The events that close the open block and the message; the usage has a dory2 reply's loop count `loops` as `num_loops`.
"""
function message_stop(s::AnthropicStream, stop_reason, stop_string, completion_tokens; loops = 0)
    delta = obj("stop_reason" => stop_reason, "stop_sequence" => stop_string)
    return close_block!(s) *
        sse("message_delta", obj("type" => "message_delta", "delta" => delta, "usage" => loops_usage!(obj("output_tokens" => completion_tokens), loops))) *
        sse("message_stop", obj("type" => "message_stop"))
end
