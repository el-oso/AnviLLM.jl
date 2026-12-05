# The generation engine: one model, one sequence state, one request at a time.

# A snapshot of the state after the first `pos` tokens of `Engine.held`; `stamp` is when it
# was last made or used. With a draft head, `pending` is the target's normalized output at
# position `pos - 1`, which the head needs to continue from there (its cache is rolled back
# by position and needs no copy).
mutable struct SavedState
    snap::Snapshot
    pos::Int
    stamp::Int
    pending::Vector{Float32}
end

# The draft head's state and the speculator that runs the engine's state with it. Between
# requests the head has seen exactly the tokens the state holds, and `speculator.pending` is
# the target's normalized output at the last of them.
struct Drafting
    state::AnviLLM.DraftState
    speculator::AnviLLM.Speculator
    nmax::Int
end

const GGUF_SAMPLING = (
    "general.sampling.temp" => "temperature", "general.sampling.top_k" => "top_k",
    "general.sampling.top_p" => "top_p", "general.sampling.min_p" => "min_p",
    "general.sampling.penalty_repeat" => "repeat_penalty", "general.sampling.penalty_last_n" => "repeat_last_n",
    "general.sampling.xtc_probability" => "xtc_probability", "general.sampling.xtc_threshold" => "xtc_threshold",
    "general.sampling.mirostat" => "mirostat", "general.sampling.mirostat_tau" => "mirostat_tau",
    "general.sampling.mirostat_eta" => "mirostat_eta",
)

"""
    gguf_sampling(metadata) -> Dict{String, Any}

The sampling settings a GGUF file's `metadata` recommends (its `general.sampling.*` keys),
as request fields. llama.cpp uses them in place of its built-in defaults. A negative
`penalty_last_n` is `0`, as llama.cpp's penalty sampler takes it, and `sequence`, the
sampler names separated by `;`, is the `samplers` field.
"""
function gguf_sampling(md)
    s = Dict{String, Any}(field => md[key] for (key, field) in GGUF_SAMPLING if haskey(md, key))
    haskey(s, "repeat_last_n") && (s["repeat_last_n"] = max(s["repeat_last_n"], 0))
    haskey(md, "general.sampling.sequence") && (s["samplers"] = String.(split(String(md["general.sampling.sequence"]), ';')))
    return s
end

# Sampling settings per architecture for replies without thinking.
const NON_THINKING_SAMPLING = Dict{String, Dict{String, Any}}(
    "qwen4exp" => Dict{String, Any}("temperature" => 0.7, "top_p" => 0.8, "top_k" => 20, "presence_penalty" => 1.5),
)

# The architecture's settings for replies without thinking, except those the operator's `defaults` set.
non_thinking_sampling(md, defaults) = filter(kv -> !haskey(defaults, first(kv)), get(NON_THINKING_SAMPLING, String(md["general.architecture"]), Dict{String, Any}()))

"""
    gguf_suppress_tokens(metadata) -> Vector{Int32}

The token ids in the `tokenizer.ggml.suppress_tokens` array of `metadata`, which are never
sampled; ids outside the vocabulary are dropped, as llama.cpp drops them.
"""
function gguf_suppress_tokens(md)
    haskey(md, "tokenizer.ggml.suppress_tokens") || return Int32[]
    V = length(md["tokenizer.ggml.tokens"])
    return Int32[t for t in md["tokenizer.ggml.suppress_tokens"] if 0 <= t < V]
end

"""
    BreakerCache()

DRY's sequence breakers as token sequences (`AnviLLM.dry_breakers`) for the latest breaker texts asked for.
Finding them scans the whole vocabulary, so the engine keeps the latest set, which is the model's default
when requests do not name breakers; a different set is found per request, outside the lock, as llama.cpp does.
"""
mutable struct BreakerCache
    lock::ReentrantLock
    texts::Vector{String}
    found::Vector{Pair{Int32, Vector{Int32}}}
end
BreakerCache() = BreakerCache(ReentrantLock(), String[], Pair{Int32, Vector{Int32}}[])

function (c::BreakerCache)(tokenizer, texts)
    hit = lock(() -> c.texts == texts ? c.found : nothing, c.lock)
    isnothing(hit) || return hit
    found = AnviLLM.dry_breakers(tokenizer, texts)
    lock(c.lock) do
        c.texts = copy(texts)
        c.found = found
    end
    return found
end

"""
    check_cache_format(fmt) -> fmt

`fmt` if key or value caches can be stored in it: any of llama.cpp's cache types but
`bf16`. Throws `ArgumentError` otherwise.
"""
check_cache_format(fmt::AnviLLM.KVFormat) =
    fmt isa Union{AnviLLM.F16Format, AnviLLM.F32Format, AnviLLM.KVBlockFormat} ? fmt :
    throw(ArgumentError("cache type $(cache_name(fmt)) is not supported (supported: $(join(sort!([k for (k, v) in CACHE_TYPES if v !== AnviLLM.BF16Format()]), ", ")))"))

cache_name(fmt) = only(k for (k, v) in CACHE_TYPES if v === fmt)

"""
    shift_unsupported(md, ctx, chunk) -> Union{Nothing, String}

Why a model with GGUF metadata `md` cannot use context shift, or `nothing` when it can, as
llama.cpp decides: llama-server turns the shift off for a model whose KV cache cannot shift.
qwen35 and qwen35moe use multi-section RoPE (several position components per token), which
llama.cpp's cache cannot shift; their recurrent layers' state summarizes the discarded tokens, which
this server cannot remove either. A sliding-window layer shifts only
when its cache holds every position of the context, which here is a ring of `window + chunk - 1`
positions at most; llama.cpp requires its window cache to be as large as the full one, whose sizes
it pads to multiples of 256 and bounds by `n_swa + n_ubatch`, so it accepts somewhat larger contexts. `ctx` is `nothing` when the context is not yet known: only the architecture is
checked.
"""
function shift_unsupported(md, ctx, chunk)
    arch = String(md["general.architecture"])
    arch in ("qwen35", "qwen35moe") &&
        return "context shift is not supported for $arch: it uses multi-section RoPE, which llama.cpp's KV cache cannot shift (llama-server turns context shift off for it), and its recurrent layers' state summarizes the discarded tokens"
    isnothing(ctx) && return nothing
    attention, recurrent = layer_shapes(md)
    isempty(recurrent) || return "context shift is not supported for $arch: it has recurrent layers"
    for a in attention
        a.window > 0 && a.window + chunk - 1 < ctx &&
            return "context shift is not supported at a context of $ctx for $arch: its sliding-window layers keep a ring of $(a.window + chunk - 1) positions, and a shift needs every layer to keep all positions (a context of at most $(a.window + chunk - 1) does)"
    end
    return nothing
end

"""
    sparse_cache_unsupported(md, ctx, cache_k, cache_v) -> Union{Nothing, String}

Why a model with GGUF metadata `md` cannot run a context of `ctx` positions with key and value
caches in formats `cache_k` and `cache_v`, or `nothing` when it can. The sparse attention (QSA) of a
model with an attention indexer reads plain values, so a position at or past its dense limit
(`top_k + ratio - 1` of the layer with the smallest) needs `f16` or `f32` caches.
"""
function sparse_cache_unsupported(md, ctx, cache_k, cache_v)
    arch = String(md["general.architecture"])
    haskey(md, "$arch.attention.indexer.top_k") || return nothing
    (cache_k isa Union{AnviLLM.F16Format, AnviLLM.F32Format} && cache_v isa Union{AnviLLM.F16Format, AnviLLM.F32Format}) && return nothing
    ratios = Int.(md["$arch.attention.compress_ratios"])
    recurrent = AnviLLM.qwen35_recurrent(md)
    layers = [r for (r, rec) in zip(ratios, recurrent) if r > 0 && !rec]
    isempty(layers) && return nothing
    limit = Int(md["$arch.attention.indexer.top_k"]) + minimum(layers) - 1
    ctx > limit || return nothing
    return "$arch uses sparse attention past $limit positions, which needs f16 or f32 key and value caches; the caches are $(cache_name(cache_k)) (keys) and $(cache_name(cache_v)) (values) and the context is $ctx: set cache_type_k and cache_type_v to f16 (or lower ctx to at most $limit)"
end

# Throws `ArgumentError` with the reason `sparse_cache_unsupported` gives.
function check_sparse_cache(md, ctx, cache_k, cache_v)
    reason = sparse_cache_unsupported(md, ctx, cache_k, cache_v)
    isnothing(reason) || throw(ArgumentError(reason))
    return nothing
end

"""
    Engine(path; ctx = 32768, chunk = 512, alias = nothing, snapshots = 4, draft = nothing, draft_max = 2,
           draft_vocab = nothing, defaults = Dict(), constraint = nothing, fit_ctx = nothing, cache_k = F16Format(), cache_v = F16Format(),
           context_shift = false, keep = 0, expert_cache_mib = nothing, rope = RopeScaling())

Load the GGUF file at `path` onto the GPU with a context of `ctx` tokens and prompts run
`chunk` tokens at a time. With `draft`, the path of a GGUF file holding the model's
next-token-prediction block, replies are decoded speculatively: the block proposes up to
`draft_max` tokens after each one and the model checks them in one pass
(`AnviLLM.Speculator`). Greedy replies are the same tokens as without it; sampled replies
follow the same distribution but not the same random stream. With `draft_vocab`, the path of a
token id list (`AnviLLM.read_draft_vocab`), the block scores and proposes only those tokens
(`AnviLLM.load_draft_head`'s `vocab`); the model still checks every proposal. The chat template, tokenizer and reply format come from the
file. [`complete`](@ref) runs requests one at a time. `close(engine)` frees the state and
the weights.

`defaults` holds request fields (sampling settings) that apply when a request leaves them
out; the file's own sampling settings ([`gguf_sampling`](@ref)) fill in those `defaults`
leaves out, as in llama.cpp. With `fit_ctx`, a function of no arguments, the context is `fit_ctx()`, called once the
weights and the draft head are on the device; `ctx` is then the context the weights are
loaded for (`load_model`'s `nctx`). Without it, `ctx` is checked against the free device
memory before the states are allocated ([`check_state_fits`](@ref)), so a context that does
not fit throws instead of over-subscribing the device. A load that fails frees what it had
allocated. The model's and the draft head's caches hold keys in format `cache_k` and values
in `cache_v` ([`check_cache_format`](@ref) says which are supported; others throw before loading).

With `expert_cache_mib`, a mixture-of-experts model's experts stay in host memory (the mapped
file) and the device holds that many MiB of expert slots (`AnviLLM.load_model`; Julia needs at
least 2 threads); replies are the same as with every expert on the device. The file's mapping is
unmapped when the engine is closed or its load fails: a second mapping of a file cannot be
registered for device copies while an earlier one exists, and the garbage collector unmaps a
dropped one only when it happens to run.

With `context_shift`, a reply that fills the context does not end: when the state holds `ctx - 1`
tokens, the engine discards half of those after the first `keep` (`-1`: the whole prompt; a
request's `n_keep` and `n_discard` override) and continues, as llama.cpp's `--context-shift`
and `--keep` do. The kept keys and values were computed with the discarded tokens in context, so a
reply after a shift is not the reply to the shortened conversation (the shift is exact only for
one-layer models; `AnviLLM.shift_context!`). Models whose caches cannot shift, which llama.cpp
also refuses (`shift_unsupported`), throw `ArgumentError` at construction; so does a draft head.
Without `context_shift` a reply ends with `finish_reason` `length` when the state holds `ctx - 1` tokens.

With `rope`, an `AnviLLM.RopeScaling`, the rotary embedding is scaled as llama.cpp's `--rope-scaling` and `--yarn-*`
options scale it (the model and its draft head). As in llama-server, a `ctx` above the training context
(`AnviLLM.rope_trained_ctx`, which YaRN with a custom scale raises) is capped to it, with a warning.

The engine remembers the tokens its state holds, and a request whose tokens start with
some of them continues from there instead of running them again. The caches that hold every
position roll back by position; the recurrent states and sliding-window rings do not, so
the engine keeps at most `snapshots` copies of them (`AnviLLM.Snapshot`), taken one token
before the end of each prompt and at the end of each answer. They take `snapshots` times the
device memory of one copy (150 MiB for Qwen3.8-27B, 300 MiB for gemma-4-26B-A4B, 1.2 GiB
for gemma-4-31B). When all are in use the least recently used is overwritten.

A request can constrain its reply with a `grammar`, a `json_schema` or a `response_format` (see
[`request_constraint`](@ref)); `constraint`, a [`Constraint`](@ref), constrains the replies to
requests that name none. With a draft head, the reply of a constrained request is decoded without it,
and the engine forgets the tokens its state holds afterwards. Compiled grammars, the vocabulary
trie and the masks stay with the engine between requests.
"""
mutable struct Engine
    model::Model
    state::ModelState
    tokenizer::GGUFTokenizer
    template::ChatTemplate
    format::ReplyFormat
    nctx::Int
    alias::String
    path::String # the GGUF file the model was loaded from
    cache_types::NTuple{2, String} # the key and value caches' types, llama.cpp's names
    bos::String
    eos::String
    lock::ReentrantLock
    # The tokens whose keys and values the position-indexed caches hold, at positions
    # 0:length(held)-1, and whose recurrent state and rings the state holds when it is
    # not being run. Every saved snapshot is of a prefix of them.
    held::Vector{Int32}
    saved::Vector{SavedState}
    spare::Vector{Snapshot}
    max_snapshots::Int
    tick::Int
    draft::Union{Nothing, Drafting}
    defaults::Dict{String, Any}
    non_thinking::Dict{String, Any} # sampling defaults of requests that turn thinking off, over `defaults`
    context_shift::Bool # discard old tokens when generation fills the context
    keep::Int # the default `n_keep`: tokens a context shift keeps from the start
    constraint::Union{Nothing, Constraint} # applies to requests that name none
    constrained::ConstraintRuntime
    # Files mapped for offloaded experts, unmapped by `close`.
    offloaded::Vector{GGUFForge.GGUFFile}
    suppress::Vector{Int32} # tokens the model never samples (`tokenizer.ggml.suppress_tokens`)
    breakers::BreakerCache # DRY's sequence breakers as tokens, by their texts
end

# The memory object whose finalizer unmaps the file `f` was read from (`Mmap.mmap` attaches it
# to the array's memory, not to the array).
# Unmaps the file of `f` now. Nothing may read `f`'s tensors afterwards.
unmap!(f::GGUFForge.GGUFFile) = unmap_data!(f.data)
unmap_data!(data::AbstractVector{UInt8}) = finalize(parent(data).ref.mem)
unmap_data!(data::AnviLLM.ShardedBytes) = foreach(unmap_data!, data.shards)

function Engine(
        path::AbstractString; ctx::Integer = 32768, chunk::Integer = 512, alias = nothing, snapshots::Integer = 4,
        draft::Union{Nothing, AbstractString} = nothing, draft_max::Integer = 2, draft_vocab::Union{Nothing, AbstractString} = nothing,
        defaults::AbstractDict = Dict{String, Any}(), constraint::Union{Nothing, Constraint} = nothing,
        fit_ctx = nothing, cache_k::AnviLLM.KVFormat = AnviLLM.F16Format(),
        cache_v::AnviLLM.KVFormat = AnviLLM.F16Format(), context_shift::Bool = false, keep::Integer = 0,
        expert_cache_mib::Union{Nothing, Integer} = nothing, rope::AnviLLM.RopeScaling = AnviLLM.NO_ROPE_SCALING,
    )
    snapshots >= 0 || throw(ArgumentError(lazy"snapshots = $snapshots must not be negative"))
    draft_max >= 1 || throw(ArgumentError(lazy"draft_max = $draft_max must be at least 1"))
    check_cache_format(cache_k)
    check_cache_format(cache_v)
    keep >= -1 || throw(ArgumentError(lazy"keep = $keep must be at least -1 (-1 keeps the whole prompt)"))
    f = AnviLLM.read_split_gguf(path)
    md = f.metadata
    ctx = slot_ctx(md, ctx, rope)
    isnothing(fit_ctx) && check_sparse_cache(md, ctx, cache_k, cache_v)
    sampling_defaults = merge(gguf_sampling(md), defaults)
    msg = penalty_error(get(sampling_defaults, "repeat_penalty", 1), get(sampling_defaults, "frequency_penalty", 0), get(sampling_defaults, "presence_penalty", 0))
    isnothing(msg) || throw(ArgumentError("the sampling defaults are invalid: $msg"))
    if context_shift
        isnothing(draft) || throw(ArgumentError("context shift cannot be used with a draft head"))
        reason = shift_unsupported(md, isnothing(fit_ctx) ? ctx : nothing, chunk)
        isnothing(reason) || throw(ArgumentError(reason))
    end
    haskey(md, "tokenizer.chat_template") || throw(ArgumentError("$path has no tokenizer.chat_template"))
    tokens = md["tokenizer.ggml.tokens"]
    token_text(key) = haskey(md, key) ? String(tokens[Int(md[key]) + 1]) : ""
    template_source = String(md["tokenizer.chat_template"])
    template = ChatTemplate(template_source)
    offloaded = isnothing(expert_cache_mib) ? GGUFForge.GGUFFile[] : [f]
    model = try
        load_model(f, DEVICE[]; nctx = ctx, cache_k, cache_v, expert_cache_mib, rope)
    catch
        foreach(unmap!, offloaded)
        rethrow()
    end
    progress!(false)
    head = state = ds = nothing
    # A file that holds its own block shares its embedding and output with the model.
    own = !isnothing(draft) && samefile(draft, path)
    try
        if !isnothing(draft)
            vocab = isnothing(draft_vocab) ? nothing : AnviLLM.read_draft_vocab(draft_vocab)
            head = AnviLLM.load_draft_head(own ? f : AnviLLM.read_split_gguf(draft), DEVICE[], model; shared = own, vocab, rope, rope_md = md)
            progress!(false)
        end
        if isnothing(fit_ctx)
            layout = memory_layout(f; chunk, snapshots, draft = own || isnothing(draft) ? nothing : AnviLLM.read_split_gguf(draft), draft_max = isnothing(draft) ? 0 : draft_max, cache_k, cache_v)
            check_state_fits(layout, ctx, device_free(); margin = MARGIN)
        else
            ctx = slot_ctx(md, Int(fit_ctx()), rope)
            check_sparse_cache(md, ctx, cache_k, cache_v)
            reason = context_shift ? shift_unsupported(md, ctx, chunk) : nothing
            isnothing(reason) || throw(ArgumentError(reason))
        end
        state = ModelState(model, DEVICE[]; nctx = ctx, chunk, cache_k, cache_v)
        AnviLLM.warm_prompt!(state, model)
        progress!(false)
        reason = context_shift ? AnviLLM.shift_refusal(state, model) : nothing
        isnothing(reason) || throw(ArgumentError("context shift is not supported: " * reason))
        drafting = nothing
        if !isnothing(head)
            ds = AnviLLM.DraftState(head, DEVICE[]; nctx = ctx, chunk, cache_k, cache_v)
            drafting = Drafting(ds, AnviLLM.Speculator(model, head, state, ds; nmax = draft_max), draft_max)
        end
        return Engine(
            model, state, GGUFTokenizer(f), template, reply_format(template_source, template), ctx,
            something(alias, first(splitext(basename(path)))), String(path), (cache_name(cache_k), cache_name(cache_v)),
            token_text("tokenizer.ggml.bos_token_id"), token_text("tokenizer.ggml.eos_token_id"), ReentrantLock(),
            Int32[], SavedState[], Snapshot[], snapshots, 0, drafting, sampling_defaults, non_thinking_sampling(md, defaults), context_shift, Int(keep),
            constraint, ConstraintRuntime(), offloaded, gguf_suppress_tokens(md), BreakerCache(),
        )
    catch
        # Freed now: the next model loaded does not fit beside them.
        foreach(x -> isnothing(x) || release!(x), (ds, state, head))
        release!(model)
        foreach(unmap!, offloaded)
        rethrow()
    end
end

# Forgets what the state holds; the snapshots' memory is kept for later ones.
function invalidate!(e::Engine)
    empty!(e.held)
    for s in e.saved
        push!(e.spare, s.snap)
    end
    empty!(e.saved)
    return nothing
end

# Puts the state back to its latest snapshot after a request was cancelled. The snapshots stay
# valid: each is of a prefix of `e.held`, and a request writes only positions after them.
function fall_back!(e::Engine)
    isempty(e.saved) && return invalidate!(e)
    s = argmax(s -> s.pos, e.saved)
    restore!(e.state, s.snap)
    s.stamp = (e.tick += 1)
    isnothing(e.draft) || copyto!(e.draft.speculator.pending, s.pending)
    resize!(e.held, s.pos)
    return nothing
end

function Base.close(e::Engine)
    lock(e.lock) do
        invalidate!(e)
        foreach(release!, e.spare)
        empty!(e.spare)
        if !isnothing(e.draft)
            release!(e.draft.speculator)
            release!(e.draft.state)
            release!(e.draft.speculator.head)
        end
        release!(e.state)
        e.constrained.pool = nothing
        e.constrained.trie = nothing
        empty!(e.constrained.grammars)
        empty!(e.constrained.order)
        release!(e.tokenizer)
        # Freed now rather than by the garbage collector: another model loaded meanwhile
        # does not fit beside these weights, and a pool allocation that fails for lack of
        # memory corrupts HIP's runtime heap on ROCm 7.1 (ROCr warns "Can't find memory
        # handle", the process aborts at exit) unless HIP's memory-pool VM heap is off.
        release!(e.model)
        # After the weights: releasing the model unregisters the mapped ranges.
        foreach(unmap!, e.offloaded)
        empty!(e.offloaded)
    end
    return nothing
end

# `body` with the server's default `chat_template_kwargs` under the request's own, as llama-server merges
# them: a request's kwargs replace the default of the same name, and a request field of another type
# than an object is ignored.
function with_template_kwargs(e, body::AbstractDict)
    defaults = get(e.defaults, "chat_template_kwargs", nothing)
    isnothing(defaults) && return body
    request = get(body, "chat_template_kwargs", nothing)
    merged = request isa AbstractDict ? merge(defaults, request) : defaults
    return merge(body, obj("chat_template_kwargs" => merged))
end

# Whether `body` turns thinking off: a `reasoning_effort` of "none" or "off", or chat template variables (the request's over the server's)
# that set `enable_thinking` to false or `reasoning_effort` to "off".
function thinking_off(e, body::AbstractDict)
    effort = get(body, "reasoning_effort", nothing)
    effort in ("none", "off") && return true
    kwargs = get(with_template_kwargs(e, body), "chat_template_kwargs", nothing)
    kwargs isa AbstractDict || return false
    return get(kwargs, "enable_thinking", nothing) === false || (isnothing(effort) && get(kwargs, "reasoning_effort", nothing) == "off")
end

# The variables the engine's chat template renders `body` with.
function prompt_context(e, body::AbstractDict)
    effort = get(body, "reasoning_effort", nothing)
    levels = String[]
    if effort isa AbstractString && !isempty(effort)
        levels, rejected = reasoning_effort_levels(e.template)
        effort in rejected && throw(ChatTemplateError("reasoning_effort \"$effort\" is not supported by the chat template, supported levels: " * join(levels, ", ")))
    end
    ctx = template_context(with_template_kwargs(e, body); bos_token = e.bos, eos_token = e.eos, content_format = content_format(e.template))
    # A template that lists "none" among its levels is told so when thinking is turned off.
    effort in ("none", "off") && effort in levels && (ctx["reasoning_effort"] = ctx["reasoning_strength"] = effort)
    return ctx
end

# The prompt of a request that continues its last message and the turn it ends with, which the reply parser
# needs to see; `nothing` when the request continues no message, or the reply format has no turn to continue.
function continued_prompt(e, body::AbstractDict)
    c = request_continuation(body, get(e.defaults, "prefill_assistant", true))
    isnothing(c) && return nothing
    before = merge(body, obj("messages" => body["messages"][1:(end - 1)], "add_generation_prompt" => false))
    rendered = render(e.template, prompt_context(e, before))
    turn = continuation_prompt(e.format, rendered, c)
    return isnothing(turn) ? nothing : (rendered * turn, turn)
end

# The prompt text for a request, and the part of it the template appends to open the reply
# (`<think>\n`, for instance), which the reply parser needs to see.
function render_prompt(e, body::AbstractDict)
    continued = continued_prompt(e, body)
    isnothing(continued) || return continued
    now = time() # one instant for both renderings, so that they differ only in the generation prompt
    prompt = render(e.template, prompt_context(e, body); now)
    e.format isa PlainReply && return prompt, ""
    opening = copy(body)
    opening["add_generation_prompt"] = false
    without = render(e.template, prompt_context(e, opening); now)
    genprompt = startswith(prompt, without) ? slice(prompt, ncodeunits(without) + 1, ncodeunits(prompt)) : ""
    if e.format isa GemmaReply && endswith(prompt, "<turn|>\n")
        # A template that ends the prompt with a closed turn leaves the model's turn to us.
        prompt *= GEMMA_TURN
        genprompt = GEMMA_TURN
    end
    return prompt, genprompt
end

# `prompt` without the BOS token it starts with and the EOS token it ends with, for the ones
# the tokenizer adds itself.
function strip_specials(e, prompt)
    first_byte = e.tokenizer.add_bos && !isempty(e.bos) && startswith(prompt, e.bos) ? ncodeunits(e.bos) + 1 : 1
    last_byte = ncodeunits(prompt)
    e.tokenizer.add_eos && !isempty(e.eos) && endswith(prompt, e.eos) && (last_byte -= ncodeunits(e.eos))
    return slice(prompt, first_byte, last_byte)
end

# The chat template's rendering of a request, as `/apply-template` answers it.
function chat_prompt(e, body::AbstractDict)
    continued = continued_prompt(e, body)
    return strip_specials(e, isnothing(continued) ? render(e.template, prompt_context(e, body)) : first(continued))
end

# The token ids a request's prompt runs as, and the part of its text the template appends to
# open the reply (see `render_prompt`).
function prompt_ids(e, body::AbstractDict)
    prompt, genprompt = render_prompt(e, body)
    return AnviLLM.tokenize(e.tokenizer, strip_specials(e, prompt); parse_special = true), genprompt
end

"""
    Completion

The result of [`complete`](@ref): the parsed `reply`, `finish` (`:stop` for an end-of-generation
token or a stop string, `:length` for the token limit or a full context), the `stop_string`
that ended it if any, and the token counts, with `prefilled_tokens` the prompt tokens that were
run (the others were already in the state). `probs` holds the [`TokenProbs`](@ref) of the reply's
tokens when the request asked for probabilities.
"""
struct Completion
    reply::ParsedReply
    finish::Symbol
    stop_string::Union{Nothing, String}
    prompt_tokens::Int
    completion_tokens::Int
    prefilled_tokens::Int
    probs::Vector{TokenProbs}
end
Completion(reply, finish, stop_string, prompt_tokens, completion_tokens, prefilled_tokens) =
    Completion(reply, finish, stop_string, prompt_tokens, completion_tokens, prefilled_tokens, TokenProbs[])

# A request's steps go to stderr, the service's log; a request that stops showing them
# while its job runs is stuck inside a step.
log_request(parts...) = (println(stderr, "anvillm: ", parts...); flush(stderr); nothing)
seconds(t) = round(t; digits = 1)

"Seconds between log lines that report how far a long prompt has got."
const PROMPT_LOG_INTERVAL = 30

"""
    complete(engine, body, spec; on_start, on_reply, on_token) -> Completion

Generate the reply to the OpenAI-style request `body` with the settings in `spec`. Waits
for earlier requests. `on_start(prompt_tokens)` is called once the prompt is ready, and
`on_prefill(reply)` with the reply the prompt already holds (what a continued message wrote, nothing for other requests), and
`on_reply(reply)` with the partly parsed reply whenever its text has grown. When `spec` asks for
token probabilities (`spec.n_probs`), `on_token(probs)` is called with each token's
[`TokenProbs`](@ref) before the `on_reply` its text causes (a token that ends inside a character has
none), and the request is decoded without a draft head, which does not compute them. In a
[`Worker`](@ref)'s job, it calls [`progress!`](@ref) after each prompt chunk and for each
token, and so ends with [`Cancelled`](@ref) once the job is cancelled.
"""
function complete(e::Engine, body::AbstractDict, spec::GenSpec; on_start = identity, on_prefill = identity, on_reply = identity, on_token = identity)
    tokens, genprompt = prompt_ids(e, body)
    n = length(tokens)
    # A prompt that fills the context is refused whether or not the context shifts, as in llama.cpp.
    n < e.nctx || throw(
        ApiError(
            400, "exceed_context_size_error", "request ($n tokens) exceeds the available context size ($(e.nctx) tokens), try increasing it",
            Pair{String, Any}["n_prompt_tokens" => n, "n_ctx" => e.nctx],
        )
    )
    return lock(e.lock) do
        st, m = e.state, e.model
        # Before the reply starts, so that a grammar that does not parse is an error response.
        active = begin_constraint(e, spec, genprompt)
        # The draft head decodes only requests whose sampling the rejection rule reproduces. Under a constraint it
        # proposes freely and the target takes the tokens the constraint allows.
        wants_probs = spec.n_probs > 0
        heads = !isnothing(e.draft) && !wants_probs && AnviLLM.draft_compatible(spec.sampling)
        on_start(n)
        on_prefill(constrained_reply(spec, parse_reply(e.format, genprompt, "", spec.tools, true), true))
        t0 = time()
        start = resume!(e, tokens)
        log_request("request: ", n, " prompt tokens, ", start, " of them already in the state")
        try
            run_prompt!(e, tokens, start)
            t1 = time()
            log_request("prompt: ", n - start, " tokens in ", seconds(t1 - t0), " s")
            tt, bytes = TokenText(spec.stops), UInt8[]
            stopper = tt.stopper
            eog_token = nothing
            text, generated, finish = "", 0, :length
            entries = TokenProbs[]
            piece(id) = token_piece(i -> String(detokenize!(UInt8[], e.tokenizer, (i,); special = false)), e.tokenizer.nvocab, id)
            # Keeps the probabilities `probs = (prob, top)` of `token`, which added `sent` to the reply.
            function record!(token, probs, sent)
                isnothing(probs) && return nothing
                entry = TokenProbs(token, sent, probs...)
                push!(entries, entry)
                return on_token(entry)
            end
            # Takes the next token of the reply, with its probabilities if asked for; true when the reply ends with it.
            taken = 0
            function consume(token, probs = nothing)
                taken += 1
                progress!()
                if is_eog(e.tokenizer, token)
                    finish = :stop
                    eog_token = token
                    at_boundary(tt) && record!(token, probs, piece(token))
                    return true
                end
                generated += 1
                empty!(bytes)
                detokenize!(bytes, e.tokenizer, (token,); special = true)
                released, complete = release_token!(tt, bytes)
                complete && record!(token, probs, released)
                if !isempty(released)
                    text *= released
                    on_reply(constrained_reply(spec, parse_reply(e.format, genprompt, text, spec.tools, true), true))
                end
                if !isnothing(stopper.hit)
                    finish = :stop
                    return true
                end
                # Without a context shift the reply ends when the state holds `nctx - 1` tokens, as in llama.cpp.
                return spec.max_tokens >= 0 && generated >= max(spec.max_tokens, 1) || !e.context_shift && n + generated >= e.nctx
            end
            # Decodes the rest of the reply without the draft head, from the state after `history` (its length is `pos`).
            function decode_plain!(history, pos)
                post = wants_probs && spec.post_sampling_probs
                sampler = Sampler(spec.sampling, st.logits; seed = spec.seed, probs = post)
                window = AnviLLM.history_window(spec.sampling)
                while true
                    # The model's own distribution: the sampler changes the logits in place.
                    raw = wants_probs && !post ? Array(st.logits) : nothing
                    sample!(st, sampler, view(history, max(firstindex(history), lastindex(history) - window + 1):lastindex(history)))
                    token = only(Array(st.row))
                    isnothing(active) || (token = constrain!(active, st, sampler, token))
                    probs = wants_probs ? draw_probs(sampler, raw, token, spec.n_probs, e.tokenizer.nvocab, piece) : nothing
                    consume(token, probs) && break
                    push!(history, token)
                    if e.context_shift && length(e.held) + 1 >= e.nctx
                        shift!(e, n, something(spec.n_keep, e.keep), spec.n_discard)
                        pos = length(e.held)
                    end
                    forward!(st, m, pos)
                    push!(e.held, token)
                    pos += 1
                end
                return nothing
            end
            if heads
                speculate!(e, consume, tokens, spec; constraint = active)
                # The tokens the constraint was passed beyond those the reply took (a stop inside a cycle) do not count.
                isnothing(active) || (constraint_stats(active).tokens = taken)
                keep!(e, length(e.held))
            else
                decode_plain!(collect(Int32, tokens), n)
                isnothing(e.draft) ? keep!(e, length(e.held)) : fall_back!(e)
            end
            if !isnothing(active)
                s = finish_constraint!(active)
                log_request(
                    "constraint: ", s.rejected, " of ", s.tokens, " tokens redrawn, ", s.masks_built, " masks built, ", s.uploads,
                    " uploaded; check ", round(s.check_ns / 1.0e6; digits = 2), " ms, masks ", round(s.mask_ns / 1.0e6; digits = 2),
                    heads ? " ms (redraws are part of the head's cycles)" : " ms, redraws " * string(round(s.redraw_ns / 1.0e6; digits = 2)) * " ms",
                )
            end
            log_request("reply: ", generated, " tokens in ", seconds(time() - t1), " s, ", finish)
            text *= finish_text!(tt, entries, eog_token)
            if !isnothing(stopper.hit) && !spec.stream && !isempty(entries)
                # A reply that ends at a stop string reports without as many tokens as the string has, as llama-server does.
                stop_tokens = AnviLLM.tokenize(e.tokenizer, stopper.hit; parse_special = false, add_special = false)
                resize!(entries, length(entries) - min(length(stop_tokens), length(entries)))
            end
            Completion(constrained_reply(spec, parse_reply(e.format, genprompt, text, spec.tools, false), false), finish, stopper.hit, n, generated, n - start, entries)
        catch err
            log_request("request ended after ", seconds(time() - t0), " s: ", sprint(showerror, err))
            # `Cancelled` comes between steps; any other error may leave the snapshots unknown.
            err isa Cancelled ? fall_back!(e) : invalidate!(e)
            rethrow()
        end
    end
end

# Makes the state hold the longest usable prefix of `tokens` and returns its length `start`:
# the state continues from the tokens it holds, or from the latest snapshot of a prefix, and
# the later positions are overwritten by what runs next. At least one token is left to run,
# for the logits after the prompt.
function resume!(e::Engine, tokens)
    st = e.state
    n = length(tokens)
    shared = 0
    while shared < min(n, length(e.held)) && e.held[shared + 1] == tokens[shared + 1]
        shared += 1
    end
    limit = min(shared, n - 1)
    # The state itself, when what it holds is all a prefix of the request.
    start = shared == length(e.held) && length(e.held) <= n - 1 ? length(e.held) : 0
    best = nothing
    for s in e.saved
        if start < s.pos <= limit
            start = s.pos
            best = s
        end
    end
    if !isnothing(best)
        restore!(st, best.snap)
        best.stamp = (e.tick += 1)
        isnothing(e.draft) || copyto!(e.draft.speculator.pending, best.pending)
    elseif iszero(start)
        reset!(st)
        isnothing(e.draft) || fill!(e.draft.speculator.pending, 0)
    end
    # Snapshots after `start` describe positions that are about to be overwritten.
    filter!(e.saved) do s
        s.pos <= start || (push!(e.spare, s.snap); false)
    end
    resize!(e.held, start)
    return start
end

# Keeps the state after the first `pos` tokens of `e.held` as a snapshot.
function keep!(e::Engine, pos::Integer)
    e.max_snapshots > 0 || return nothing
    i = findfirst(s -> s.pos == pos, e.saved)
    if isnothing(i)
        if !isempty(e.spare)
            snap = snapshot!(pop!(e.spare), e.state)
        elseif length(e.saved) < e.max_snapshots
            snap = snapshot(e.state)
        else
            _, j = findmin(s -> s.stamp, e.saved)
            snap = snapshot!(e.saved[j].snap, e.state)
            deleteat!(e.saved, j)
        end
        push!(e.saved, SavedState(snap, pos, 0, isnothing(e.draft) ? Float32[] : Array(e.draft.speculator.pending)))
        i = lastindex(e.saved)
    end
    e.saved[i].stamp = (e.tick += 1)
    return nothing
end

# Discards tokens from the state when it holds `nctx - 1` of them, as llama.cpp does: the
# `n_discard` tokens after the first `n_keep` of `e.held` (`n_keep` counts the tokens of the
# prompt of `n` tokens when it is negative, and the BOS token the tokenizer adds; `n_discard`
# is half of the tokens after those when it is 0), then the tokens after them move down. The
# snapshots of longer prefixes describe tokens that are gone.
function shift!(e::Engine, n::Integer, n_keep::Integer, n_discard::Integer)
    len = length(e.held)
    keep = n_keep < 0 ? n : n_keep
    e.tokenizer.add_bos && (keep += 1)
    keep = min(e.nctx - 4, keep)
    left = len - keep
    discard = clamp(iszero(n_discard) ? left ÷ 2 : n_discard, 0, max(0, left - 1))
    log_request("context shift: keeping ", keep, " tokens, discarding ", discard, " of the ", left, " after them")
    AnviLLM.shift_context!(e.state, e.model, keep, discard, len)
    deleteat!(e.held, (keep + 1):(keep + discard))
    filter!(e.saved) do s
        s.pos <= keep || (push!(e.spare, s.snap); false)
    end
    return nothing
end

# Runs `tokens` after the first `start`, with a snapshot of the state one token before the
# end: a later prompt that extends this one, or repeats it, continues from there.
function run_prompt!(e::Engine, tokens, start)
    st, m = e.state, e.model
    n = length(tokens)
    t0 = shown = time()
    # After each chunk, ending before position `reached`: `progress!`, and a log line every
    # `PROMPT_LOG_INTERVAL` seconds.
    function chunk_done(reached)
        progress!()
        now = time()
        if now - shown >= PROMPT_LOG_INTERVAL
            shown = now
            log_request("prompt: at ", reached, " of ", n, " tokens after ", seconds(now - t0), " s")
        end
        return nothing
    end
    # With a draft head, the head runs the same positions right after the state does.
    # `prefill_prompt!` takes no callback, so it gets the chunks one call each.
    function run(ts, pos)
        isnothing(e.draft) && return prefill!(st, m, ts, pos; on_chunk = (_, c) -> chunk_done(pos + last(c) - firstindex(ts) + 1))
        for c in Iterators.partition(eachindex(ts), st.pre.chunk)
            AnviLLM.prefill_prompt!(e.draft.speculator, view(ts, c), pos + first(c) - firstindex(ts))
            chunk_done(pos + last(c) - firstindex(ts) + 1)
        end
        return nothing
    end
    start < n - 1 && run(view(tokens, (start + 1):(n - 1)), start)
    append!(e.held, view(tokens, (length(e.held) + 1):(n - 1)))
    n > 1 && keep!(e, n - 1)
    run(view(tokens, n:n), n - 1)
    push!(e.held, tokens[n])
    return nothing
end

# Decodes the reply with the draft head: `consume` takes each token the speculator chooses
# and says whether the reply ends with it. Cycles are sized so that the tokens they choose
# stay within `max_tokens` and the context; a stop string or end-of-generation token can
# fall inside a cycle, and `settle!` then leaves the state as plain decoding would.
function speculate!(e::Engine, consume, tokens, spec::GenSpec; constraint = nothing)
    sp = e.draft.speculator
    n = length(tokens)
    AnviLLM.configure!(sp, spec.sampling, spec.seed)
    new = [AnviLLM.first_token!(sp, tokens; constraint)]
    consumed = 0
    done = false
    while !done
        for token in new
            consumed += 1
            if consume(token)
                done = true
                break
            end
        end
        done && break
        remaining = spec.max_tokens < 0 ? typemax(Int) : spec.max_tokens - consumed - 1
        new = AnviLLM.cycle!(sp; nmax = max(0, min(e.draft.nmax, remaining, e.nctx - 1 - sp.n)), constraint)
    end
    # Plain decoding leaves the last token chosen, an end-of-generation token included, unrun.
    len = n + consumed - 1
    AnviLLM.settle!(sp, len)
    append!(e.held, view(sp.history, (length(e.held) + 1):len))
    return nothing
end

# llama-server's slot context: `ctx` capped at the training context (`n_ctx_slot` in
# tools/server/server-context.cpp), with a warning; `ctx` when the file has no context length.
function slot_ctx(md, ctx::Integer, rope::AnviLLM.RopeScaling)
    trained = AnviLLM.rope_trained_ctx(md, rope)
    if !isnothing(trained) && ctx > trained
        @warn "the slot context ($ctx) exceeds the training context of the model ($trained) - capping"
        return trained
    end
    return ctx
end
