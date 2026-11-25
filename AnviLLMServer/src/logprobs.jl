# Token probabilities, as llama-server reports them (`populate_token_probs` and
# `completion_token_output` in tools/server): the request fields, the probabilities of one
# generated token, and their JSON.

# The name nlohmann::json gives a value's type in its `type_error` messages.
json_type_name(v) = isnothing(v) ? "null" : v isa Bool ? "boolean" : v isa Real ? "number" : v isa AbstractString ? "string" : v isa AbstractVector ? "array" : "object"

# A JSON value as nlohmann's `get<int>()` reads it: a number (an integer wraps to 32 bits, a float is
# truncated, one out of range being x86's `INT_MIN`) or a boolean; `nothing` for any other type.
function json_int(v)
    v isa Bool && return Int32(v)
    v isa Integer && return v % Int32
    v isa AbstractFloat && return -2.0^31 - 1 < v < 2.0^31 ? Int32(trunc(v)) : typemin(Int32)
    return nothing
end

# The type error `field_num` and `field_bool` report for a field of the wrong type.
type_error(name, wanted, v) = bad_request("Field '$name': [json.exception.type_error.302] type must be $wanted, but is $(json_type_name(v))")

"""
    probs_fields(body) -> (n_probs, post_sampling_probs)

How many of the most probable tokens to report for each generated token (zero or less: none) and whether to
report the probabilities after the sampler chain, read from a chat request as llama-server reads it:
`logprobs: true` asks for `top_logprobs` of them (20 when it is absent or not a number), `top_logprobs` without
`logprobs: true` is an error, and otherwise the first present of `n_probs` and `logprobs` (a number) is the
count. With tools, `logprobs: true` is an error on a stream.
"""
function probs_fields(body::AbstractDict)
    n = nothing
    top = get(body, "top_logprobs", nothing)
    if get(body, "logprobs", nothing) === true
        tools = get(body, "tools", nothing)
        get(body, "stream", false) === true && tools isa AbstractVector && !isempty(tools) &&
            throw(bad_request("logprobs is not supported with tools + stream"))
        n = something(json_int(top), Int32(20))
    elseif !isnothing(top)
        throw(bad_request("top_logprobs requires logprobs to be set to true"))
    end
    if isnothing(n)
        for key in ("n_probs", "logprobs")
            v = get(body, key, nothing)
            isnothing(v) && continue
            n = json_int(v)
            isnothing(n) && throw(type_error(key, "number", v))
            break
        end
    end
    post = get(body, "post_sampling_probs", nothing)
    isnothing(post) || post isa Bool || throw(type_error("post_sampling_probs", "boolean", post))
    return Int(something(n, 0)), post === true
end

"""
    TokenProb(id, text, prob)

A candidate token: its 0-based `id`, its `text` (raw bytes; control tokens are empty) and probability.
"""
struct TokenProb
    id::Int32
    text::String
    prob::Float32
end

"""
    TokenProbs(id, text, prob, top)

A generated token: its `id`, the `text` the reply gained with it, its probability `prob` and the `top`
candidates, most probable first.
"""
struct TokenProbs
    id::Int32
    text::String
    prob::Float32
    top::Vector{TokenProb}
end

"""
    pre_sampling_probs(logits, token, n, piece) -> (prob, top)

The probability of `token` and the `n` most probable tokens (ties by ascending id) in the softmax of the
raw `logits`, before any sampler touched them, as `get_token_probabilities` computes them.
`piece(id)` is a token's text.
"""
function pre_sampling_probs(logits::AbstractVector{Float32}, token::Integer, n::Integer, piece)
    m = maximum(logits)
    z = sum(l -> exp(l - m), logits)
    prob(i) = exp(logits[i] - m) / z
    k = min(n, length(logits))
    ids = collect(eachindex(logits))
    partialsort!(ids, 1:k; lt = (a, b) -> logits[a] > logits[b] || (logits[a] == logits[b] && a < b))
    top = [TokenProb(i - firstindex(logits), piece(i - firstindex(logits)), prob(i)) for i in view(ids, 1:k)]
    return prob(token + firstindex(logits)), top
end

"""
    post_sampling_probs(chain, token, n, piece) -> (prob, top)

The probability of `token` and the `n` most probable candidates after the sampler `chain`'s latest draw, those
with probability zero left out, as `populate_token_probs` reports them (`prob` is 1 when `token` is not among
the candidates).
"""
function post_sampling_probs(chain, token::Integer, n::Integer, piece)
    candidates = AnviLLM.chain_candidates(chain)
    i = findfirst(c -> c.id == token, candidates)
    prob = isnothing(i) ? 1.0f0 : candidates[i].p
    top = TokenProb[]
    for c in view(candidates, 1:min(n, length(candidates)))
        iszero(c.p) && break
        push!(top, TokenProb(c.id, piece(c.id), c.p))
    end
    return prob, top
end

# The length of the longest prefix of `s` that does not end in the start of a UTF-8 character
# whose bytes are not all there (`validate_utf8`).
function utf8_prefix_length(s::String)
    b = codeunits(s)
    len = length(b)
    for i in 1:min(4, len)
        c = b[len - i + 1]
        if c & 0xe0 == 0xc0
            i < 2 && return len - i
        elseif c & 0xf0 == 0xe0
            i < 3 && return len - i
        elseif c & 0xf8 == 0xf0
            i < 4 && return len - i
        end
    end
    return len
end

# `completion_token_output::logarithm`: the logarithm, with the lowest float for zero (JSON has no `-Inf`).
log_prob(p::Float32) = iszero(p) ? Float64(-floatmax(Float32)) : Float64(log(p))

function candidate_json(id, text::String, value, post)
    return obj(
        "id" => id, "token" => scrub(String(codeunits(text)[1:utf8_prefix_length(text)])), "bytes" => Int.(codeunits(text)),
        (post ? "prob" : "logprob") => (post ? Float64(value) : log_prob(value)),
    )
end

"""
    probs_json(entries, post) -> JSON.Object

The `logprobs` object of a choice for the tokens `entries` (`TokenProbs`): `content` holds an object per
token with its `id`, `token` text, `bytes`, `logprob` (or `prob` with `post`, the probabilities after
sampling) and its candidates as `top_logprobs` (`top_probs`).
"""
function probs_json(entries, post::Bool)
    content = map(entries) do t
        j = candidate_json(t.id, t.text, t.prob, post)
        j[post ? "top_probs" : "top_logprobs"] = [candidate_json(c.id, c.text, c.prob, post) for c in t.top]
        j
    end
    return obj("content" => content)
end

"""
    TokenText(stops)

Splits a reply's text among its tokens as llama-server does (`process_token`): a token that ends inside a
character releases nothing and has no entry, and the token that completes the character releases the text
since the last release, the stop filter's decision included.
"""
mutable struct TokenText
    decoder::TextDecoder
    stopper::StopFilter
    carry::String # text decoded by tokens that ended inside a character, not yet passed to the stop filter
end
TokenText(stops) = TokenText(TextDecoder(), StopFilter(stops), "")

"""
    release_token!(t::TokenText, bytes) -> (text, complete)

The text a token with the given `bytes` adds to the reply, and whether it ends at a character boundary (if not, `text`
is empty and the token has no entry).
"""
function release_token!(t::TokenText, bytes)
    decoded = decode!(t.decoder, bytes)
    isempty(t.decoder.pending) || return (t.carry *= decoded; ("", false))
    text = feed!(t.stopper, t.carry * decoded)
    t.carry = ""
    return text, true
end

"""
    finish_text!(t::TokenText, entries, eog_token) -> String

The text a reply gains once its tokens have ended: what an unfinished character left and the stop filter's held
text. When the reply ended with the end-of-generation token `eog_token` (`nothing` otherwise), the held text also
belongs to that token's entry, the last of `entries`, as llama-server sends it; a reply that a limit ended keeps it
out of the entries.
"""
function finish_text!(t::TokenText, entries, eog_token)
    rest = feed!(t.stopper, t.carry * flush!(t.decoder))
    t.carry = ""
    isnothing(t.stopper.hit) || return rest
    held = finish!(t.stopper)
    if !isempty(held) && !isnothing(eog_token) && !isempty(entries) && last(entries).id == eog_token
        final = pop!(entries)
        push!(entries, TokenProbs(final.id, final.text * held, final.prob, final.top))
    end
    return rest * held
end

# A token's text with the control tokens left out, as llama-server names the candidates; ids beyond the
# vocabulary (the logits can be longer) have none.
token_piece(render, nvocab, id) = id < nvocab ? render(id) : ""

"""
    draw_probs(sampler, raw, token, n, nvocab, piece) -> (prob, top)

The probabilities of the token `sampler` drew: from the candidates of its chain's draw when `raw` is `nothing`, otherwise
from the `raw` logits copied before the draw (which changes the logits it is given by the logit bias and the penalties).
"""
function draw_probs(sampler, raw, token, n, nvocab, piece)
    isnothing(raw) && return post_sampling_probs(sampler.host, token, n, piece)
    return pre_sampling_probs(view(raw, 1:min(length(raw), nvocab)), token, n, piece)
end

"Whether the text so far ends at a character boundary, that is, whether a token that ends the reply has an entry."
at_boundary(t::TokenText) = isempty(t.decoder.pending)
