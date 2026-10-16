# The generation engine: one model, one sequence state, one request at a time.

"""
    Engine(path; ctx = 32768, chunk = 512, alias = nothing)

Load the GGUF file at `path` onto the GPU with a context of `ctx` tokens and prompts run
`chunk` tokens at a time. The chat template, tokenizer and reply format come from the
file. [`complete`](@ref) runs requests one at a time. `close(engine)` frees the state; the
weights go with the engine once nothing refers to it.
"""
mutable struct Engine
    model::Model
    state::ModelState
    tokenizer::GGUFTokenizer
    template::ChatTemplate
    format::ReplyFormat
    nctx::Int
    alias::String
    bos::String
    eos::String
    lock::ReentrantLock
end

function Engine(path::AbstractString; ctx::Integer = 32768, chunk::Integer = 512, alias = nothing)
    f = read_gguf(path)
    md = f.metadata
    haskey(md, "tokenizer.chat_template") || throw(ArgumentError("$path has no tokenizer.chat_template"))
    tokens = md["tokenizer.ggml.tokens"]
    token_text(key) = haskey(md, key) ? String(tokens[Int(md[key]) + 1]) : ""
    template_source = String(md["tokenizer.chat_template"])
    model = load_model(f, ROCArray; nctx = ctx)
    state = ModelState(model, ROCArray; nctx = ctx, chunk)
    return Engine(
        model, state, GGUFTokenizer(f), ChatTemplate(template_source), reply_format(template_source), ctx,
        something(alias, first(splitext(basename(path)))),
        token_text("tokenizer.ggml.bos_token_id"), token_text("tokenizer.ggml.eos_token_id"), ReentrantLock(),
    )
end

function Base.close(e::Engine)
    lock(e.lock) do
        release!(e.state)
        release!(e.tokenizer)
    end
    return nothing
end

# The prompt text for a request, and the part of it the template appends to open the reply
# (`<think>\n`, for instance), which the reply parser needs to see.
function render_prompt(e::Engine, body::AbstractDict)
    prompt = render(e.template, template_context(body; bos_token = e.bos, eos_token = e.eos))
    e.format isa PlainReply && return prompt, ""
    opening = copy(body)
    opening["add_generation_prompt"] = false
    without = render(e.template, template_context(opening; bos_token = e.bos, eos_token = e.eos))
    genprompt = startswith(prompt, without) ? slice(prompt, ncodeunits(without) + 1, ncodeunits(prompt)) : ""
    if e.format isa GemmaReply && endswith(prompt, "<turn|>\n")
        # A template that ends the prompt with a closed turn leaves the model's turn to us.
        prompt *= GEMMA_TURN
        genprompt = GEMMA_TURN
    end
    return prompt, genprompt
end

"""
    Completion

The result of [`complete`](@ref): the parsed `reply`, `finish` (`:stop` for an end-of-generation
token or a stop string, `:length` for the token limit or a full context), the `stop_string`
that ended it if any, and the token counts.
"""
struct Completion
    reply::ParsedReply
    finish::Symbol
    stop_string::Union{Nothing, String}
    prompt_tokens::Int
    completion_tokens::Int
end

"""
    complete(engine, body, spec; on_start, on_reply) -> Completion

Generate the reply to the OpenAI-style request `body` with the settings in `spec`. Waits
for earlier requests. `on_start(prompt_tokens)` is called once the prompt is ready, and
`on_reply(reply)` with the partly parsed reply whenever its text has grown.
"""
function complete(e::Engine, body::AbstractDict, spec::GenSpec; on_start = identity, on_reply = identity)
    prompt, genprompt = render_prompt(e, body)
    # The tokenizer adds BOS itself.
    e.tokenizer.add_bos && !isempty(e.bos) && startswith(prompt, e.bos) && (prompt = slice(prompt, ncodeunits(e.bos) + 1, ncodeunits(prompt)))
    tokens = AnviLLM.tokenize(e.tokenizer, prompt; parse_special = true)
    n = length(tokens)
    n < e.nctx || throw(ApiError(400, "invalid_request_error", "the prompt has $n tokens, the context holds $(e.nctx)"))
    return lock(e.lock) do
        on_start(n)
        st, m = e.state, e.model
        reset!(st)
        prefill!(st, m, tokens, 0)
        sampler = Sampler(spec.sampling, st.logits; seed = spec.seed)
        window = spec.sampling.penalty_last_n
        history = collect(Int32, tokens)
        decoder, stopper, bytes = TextDecoder(), StopFilter(spec.stops), UInt8[]
        text, generated, pos, finish = "", 0, n, :length
        while true
            sample!(st, sampler, view(history, max(firstindex(history), lastindex(history) - window + 1):lastindex(history)))
            token = only(Array(st.row))
            if is_eog(e.tokenizer, token)
                finish = :stop
                break
            end
            generated += 1
            push!(history, token)
            empty!(bytes)
            detokenize!(bytes, e.tokenizer, (token,); special = true)
            released = feed!(stopper, decode!(decoder, bytes))
            if !isempty(released)
                text *= released
                on_reply(parse_reply(e.format, genprompt, text, spec.tools, true))
            end
            if !isnothing(stopper.hit)
                finish = :stop
                break
            end
            (generated == spec.max_tokens || pos >= e.nctx) && break
            forward!(st, m, pos)
            pos += 1
        end
        text *= feed!(stopper, flush!(decoder))
        isnothing(stopper.hit) && (text *= finish!(stopper))
        Completion(parse_reply(e.format, genprompt, text, spec.tools, false), finish, stopper.hit, n, generated)
    end
end
