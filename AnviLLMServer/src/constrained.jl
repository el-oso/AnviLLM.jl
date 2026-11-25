# Running a grammar beside the device sampler.
#
# A token is drawn as for any request, on the device, and its id is read back as always. The
# host then checks that token against the grammar, which costs a few byte transitions. When
# the grammar allows it, nothing else happens; llama.cpp samples the same way. When it does
# not, the allowed-token mask of the grammar's state is found (cached by state), put in a
# device slot, and the token is drawn again from the logits without the tokens it leaves out
# (`AnviLLM.resample!`). Requests without a constraint never reach this code.

"Device slots for allowed-token masks."
const MASK_SLOTS = 64

"Grammars an engine keeps compiled, with their caches."
const MAX_GRAMMARS = 8

# Device memory for the masks in use: `MASK_SLOTS` consecutive bitsets of `nwords` words, the
# mask (by `MaskEntry.uid`) each slot holds, and when each was last used.
mutable struct MaskPool
    const words::Any # device vector
    const nwords::Int
    const uids::Vector{Int}
    const stamps::Vector{Int}
    clock::Int
    uploads::Int
end

function MaskPool(like, nwords)
    words = similar(like, UInt32, nwords * MASK_SLOTS)
    return MaskPool(words, nwords, zeros(Int, MASK_SLOTS), zeros(Int, MASK_SLOTS), 0, 0)
end

# The offset in the pool's words of `entry`'s mask, uploading it into the least recently used slot if it is
# not in one.
function slot_for!(pool::MaskPool, entry::MaskEntry)
    pool.clock += 1
    slot = findfirst(==(entry.uid), pool.uids)
    if isnothing(slot)
        slot = argmin(pool.stamps)
        n = length(entry.words)
        copyto!(pool.words, (slot - 1) * n + 1, entry.words, 1, n)
        pool.uids[slot] = entry.uid
        pool.uploads += 1
    end
    pool.stamps[slot] = pool.clock
    return (slot - 1) * pool.nwords
end

"""
    ConstraintStats

What a constrained request cost: the tokens drawn, how many the grammar rejected, the masks
computed and uploaded, and the host time (nanoseconds) in checking tokens, computing masks and
redrawing.
"""
mutable struct ConstraintStats
    tokens::Int
    rejected::Int
    masks_built::Int
    uploads::Int
    check_ns::Int
    mask_ns::Int
    redraw_ns::Int
end
ConstraintStats() = ConstraintStats(0, 0, 0, 0, 0, 0, 0)

# The compiled grammars, the vocabulary trie and the mask slots of an engine.
mutable struct ConstraintRuntime
    trie::Union{Nothing, TokenTrie}
    const grammars::Dict{String, Grammar}
    const order::Vector{String} # least recently used first
    pool::Union{Nothing, MaskPool}
    stats::ConstraintStats # of the latest request
end
ConstraintRuntime() = ConstraintRuntime(nothing, Dict{String, Grammar}(), String[], nothing, ConstraintStats())

"""
    ActiveConstraint

The state of one request's constraint: the grammar, its current state, and what is needed to
redraw a rejected token.
"""
mutable struct ActiveConstraint
    const grammar::Grammar
    const trie::TokenTrie
    const pool::MaskPool
    const stats::ConstraintStats
    state::Int32
end

# The id of the vocabulary token whose text is `text`, or `nothing`.
function single_token(tok, text)
    ids = AnviLLM.tokenize(tok, String(text); parse_special = true)
    tok.add_bos && !isempty(ids) && first(ids) == tok.bos && popfirst!(ids)
    tok.add_eos && !isempty(ids) && last(ids) == tok.eos && pop!(ids)
    return length(ids) == 1 ? Int(ids[1]) : nothing
end

function build_trie(tok, nlogits)
    nvocab = min(Int(tok.nvocab), nlogits)
    buf = UInt8[]
    pieces(id) = (empty!(buf); AnviLLM.detokenize!(buf, tok, (Int32(id),); special = true))
    eog = Bool[AnviLLM.is_eog(tok, Int32(id)) for id in 0:(nvocab - 1)]
    return TokenTrie(pieces, eog, nlogits)
end

# The compiled grammar for `text`, from the engine's cache or parsed. Throws `ApiError` (400)
# for a grammar that does not parse.
function compiled_grammar!(rt::ConstraintRuntime, tok, text::String)
    g = get(rt.grammars, text, nothing)
    if isnothing(g)
        g = try
            Grammar(parse_gbnf(text; token_id = t -> single_token(tok, t)))
        catch err
            err isa GrammarError && throw(bad_request("failed to parse grammar: " * err.message))
            rethrow()
        end
        rt.grammars[text] = g
        push!(rt.order, text)
        while length(rt.order) > MAX_GRAMMARS
            delete!(rt.grammars, popfirst!(rt.order))
        end
    else
        filter!(!=(text), rt.order)
        push!(rt.order, text)
        length(g.state_stacks) > MAX_STATES && reset_states!(g)
    end
    return g
end

"""
    start_constraint!(rt::ConstraintRuntime, tok, like, grammar_text) -> ActiveConstraint

Begin a request constrained by the GBNF `grammar_text`. `like` is a device array of the
logits' kind and length, which the mask slots are allocated like. The vocabulary trie and
the mask slots are made on first use.
"""
function start_constraint!(rt::ConstraintRuntime, tok, like, text::String)
    nlogits = length(like)
    if isnothing(rt.trie) || rt.trie.nlogits != nlogits
        rt.trie = build_trie(tok, nlogits)
        empty!(rt.grammars)
        empty!(rt.order)
    end
    g = compiled_grammar!(rt, tok, text)
    if isnothing(rt.pool) || rt.pool.nwords != nwords(nlogits)
        rt.pool = MaskPool(like, nwords(nlogits))
    end
    rt.stats = ConstraintStats()
    built0 = g.masks_built
    c = ActiveConstraint(g, rt.trie, rt.pool, rt.stats, g.initial)
    c.stats.masks_built = -built0 # the request's share is what the grammar builds from here
    c.stats.uploads = -rt.pool.uploads
    return c
end

"""
    constrain!(c::ActiveConstraint, st, sampler, token) -> token

The token to use after `AnviLLM.sample!` drew `token` from `st`'s logits: `token` when the
grammar allows it, otherwise one drawn again from the tokens it allows. The grammar moves on
by the token returned. Throws `ApiError` (400) when the grammar allows no token, or its automaton
grows beyond its limit.
"""
function constrain!(c::ActiveConstraint, st, sampler, token)
    return try
        constrain_token!(c, st, sampler, token)
    catch err
        err isa GrammarError && throw(bad_request(err.message))
        rethrow()
    end
end

function constrain_token!(c::ActiveConstraint, st, sampler, token)
    st_stats = c.stats
    t0 = time_ns()
    next = accept_token(c.grammar, c.trie, c.state, token)
    st_stats.check_ns += time_ns() - t0
    st_stats.tokens += 1
    if iszero(next)
        t1 = time_ns()
        entry = mask_for!(c.grammar, c.trie, c.state)
        offset = slot_for!(c.pool, entry)
        t2 = time_ns()
        AnviLLM.resample!(st.row, st.logits, sampler, c.pool.words, offset, entry.allowed)
        token = only(Array(st.row))
        t3 = time_ns()
        next = accept_token(c.grammar, c.trie, c.state, token)
        iszero(next) && error("the token drawn from the grammar's allowed tokens was not accepted by it")
        st_stats.rejected += 1
        st_stats.mask_ns += t2 - t1
        st_stats.redraw_ns += t3 - t2
    end
    c.state = next
    return token
end

# The totals of the request, once it has ended.
function finish_constraint!(c::ActiveConstraint)
    c.stats.masks_built += c.grammar.masks_built
    c.stats.uploads += c.pool.uploads
    return c.stats
end

# The constraint of a request for `e`, started, or `nothing` for a request without one.
# Throws `ApiError` (400) when the grammar or schema cannot be used.
function begin_constraint(e, spec, genprompt)
    isnothing(spec.constraint) && return begin_tool_constraint(e, spec, genprompt)
    text = try
        constraint_grammar(spec.constraint, e.format, genprompt)
    catch err
        err isa GrammarError && throw(bad_request(err.message))
        rethrow()
    end
    return start_constraint!(e.constrained, e.tokenizer, e.state.logits, text)
end

# --- tool-call grammars -------------------------------------------------------------------------
#
# A lazy tool-call grammar leaves the reply free until a trigger appears in it (llama.cpp's lazy
# grammar sampler, `llama_grammar_accept_impl`): a trigger token, or text that a trigger word or
# pattern finds in what the reply has said since the grammar began to watch. The grammar then takes
# over from where the trigger starts, and the tokens that overlap it are replayed into the grammar.
# While a reasoning block is open the grammar does not watch (`common_reasoning_budget`); the
# tokens that close the block are replayed into it once the block is over, as one of them may be
# the trigger.

# The tokens of `text`, as `common_tokenize(vocab, text, false, true)` finds them.
plain_tokens(tok, text) = Int32.(AnviLLM.tokenize(tok, String(text); parse_special = true, add_special = false))

# Finds which of a set of token sequences has just been completed: the longest one that ends at the
# latest token, among the tokens seen since the last match.
mutable struct TokenMatcher
    const seqs::Vector{Vector{Int32}}
    const seen::Vector{Int32}
end

TokenMatcher(seqs) = TokenMatcher(unique!(filter(!isempty, collect(Vector{Int32}, seqs))), Int32[])

# The index in `seqs` of the sequence `token` completes, or 0.
function match_token!(m::TokenMatcher, token)
    push!(m.seen, token)
    best = 0
    for (i, s) in enumerate(m.seqs)
        n = length(s)
        n <= length(m.seen) && view(m.seen, (length(m.seen) - n + 1):length(m.seen)) == s || continue
        (iszero(best) || n > length(m.seqs[best])) && (best = i)
    end
    if !iszero(best)
        empty!(m.seen)
    else
        longest = maximum(length, m.seqs; init = 1)
        length(m.seen) >= longest && deleteat!(m.seen, 1:(length(m.seen) - longest + 1))
    end
    return best
end

clear_matcher!(m::TokenMatcher) = (empty!(m.seen); m)

# Whether the reply is inside a reasoning block, which a lazy grammar does not watch: `:idle`
# before one, `:counting` inside, `:done` after.
mutable struct ReasoningGate
    const start::TokenMatcher
    const ends::TokenMatcher
    state::Symbol
end

watching(g::ReasoningGate) = g.state !== :counting

# Takes `token` into the gate; the tokens of the end tag when `token` closes the block.
function gate_accept!(g::ReasoningGate, token)
    if g.state === :idle
        iszero(match_token!(g.start, token)) || (g.state = :counting)
    elseif g.state === :counting
        i = match_token!(g.ends, token)
        if !iszero(i)
            g.state = :done
            return g.ends.seqs[i]
        end
    elseif !iszero(match_token!(g.start, token))
        g.state = :counting
        clear_matcher!(g.ends)
    end
    return nothing
end

"""
    ToolConstraint

The state of a request whose tools constrain the reply: the grammar (`inner`), and for a lazy one the
triggers it waits for. `awaiting` is true until a trigger has been seen.
"""
mutable struct ToolConstraint
    const inner::ActiveConstraint
    awaiting::Bool
    const token_triggers::Vector{Int32}
    const triggers::Vector{Pair{Symbol, Any}} # `:word` => bytes, `:pattern` => Regex
    const gate::Union{Nothing, ReasoningGate}
    const buffer::Vector{UInt8} # what the reply has said while awaiting
    const pieces::Vector{Tuple{Int32, Int, Int}} # token, and where its text starts and ends in `buffer`
end

# The state after the bytes `bytes` from `state`, or 0 when the grammar does not accept them.
function accept_bytes(g::Grammar, state::Int32, bytes)
    s = state
    for b in bytes
        s = step_byte!(g, s, b)
        s == DEAD && return Int32(0)
    end
    return s
end

token_bytes(trie::TokenTrie, id) = (0 <= id < trie.nvocab ? trie.bytes[piece_range(trie, id)] : UInt8[])

# The 0-based offset in `buffer` where the earliest match of `bytes` starts, or `nothing`.
function find_bytes(buffer::Vector{UInt8}, bytes)
    n = length(bytes)
    for i in 1:(length(buffer) - n + 1)
        view(buffer, i:(i + n - 1)) == bytes && return i - 1
    end
    return nothing
end

# The start of the text a pattern matches in `buffer`: that of its first non-empty group, or of the match.
function pattern_start(re::Regex, buffer::Vector{UInt8})
    # An incomplete character at the end cannot be part of a match of a pattern about ASCII text.
    s = ""
    for cut in 0:3
        length(buffer) >= cut || break
        candidate = String(buffer[1:(end - cut)])
        isvalid(candidate) && (s = candidate; break)
    end
    m = match(re, s)
    isnothing(m) && return nothing
    for (i, c) in enumerate(m.captures)
        !isnothing(c) && !isempty(c) && return m.offsets[i] - 1
    end
    return m.offset - 1
end

# Feeds `bytes` of token `token` to the grammar; throws when it does not accept them.
function feed_grammar!(c::ToolConstraint, bytes)
    next = accept_bytes(c.inner.grammar, c.inner.state, bytes)
    iszero(next) && throw(ApiError(500, "server_error", "Unexpected empty grammar stack after accepting piece: " * String(copy(bytes))))
    c.inner.state = next
    return nothing
end

# Takes a token the reply said into the lazy grammar: it starts the grammar when it is a trigger or
# completes one in what has been said since.
function watch!(c::ToolConstraint, token)
    trie = c.inner.trie
    if !c.awaiting
        feed_grammar!(c, token_bytes(trie, token))
        return nothing
    end
    if token in c.token_triggers
        c.awaiting = false
        empty!(c.buffer)
        empty!(c.pieces)
        feed_grammar!(c, token_bytes(trie, token))
        return nothing
    end
    piece = token_bytes(trie, token)
    push!(c.pieces, (Int32(token), length(c.buffer), length(c.buffer) + length(piece)))
    append!(c.buffer, piece)
    for (kind, trigger) in c.triggers
        start = kind === :word ? find_bytes(c.buffer, trigger) : pattern_start(trigger, c.buffer)
        isnothing(start) && continue
        c.awaiting = false
        for (_, lo, hi) in c.pieces
            hi <= start && continue
            feed_grammar!(c, view(c.buffer, (max(lo, start) + 1):hi))
        end
        empty!(c.buffer)
        empty!(c.pieces)
        return nothing
    end
    return nothing
end

"""
    constrain!(c::ToolConstraint, st, sampler, token) -> token

As for a grammar, once the tool grammar is running; before it starts (a lazy grammar) and while a
reasoning block is open, the sampled `token` stands and only feeds the triggers.
"""
function constrain!(c::ToolConstraint, st, sampler, token)
    gate = c.gate
    applies = isnothing(gate) || watching(gate)
    if applies && !c.awaiting
        token = constrain!(c.inner, st, sampler, token)
        isnothing(gate) || gate_accept!(gate, token)
        return token
    end
    closing = isnothing(gate) ? nothing : gate_accept!(gate, token)
    c.inner.stats.tokens += 1
    if applies
        watch!(c, token)
    elseif !isnothing(closing)
        foreach(t -> watch!(c, t), closing)
    end
    return token
end

finish_constraint!(c::ToolConstraint) = finish_constraint!(c.inner)

# The tokens of the generation prompt as the sampler takes them in (`common_sampler_init`): the
# tokenization, without a first token that is whitespace the prompt does not start with.
function prefill_tokens(tok, genprompt::AbstractString)
    ids = plain_tokens(tok, genprompt)
    if !isempty(ids)
        piece = AnviLLM.detokenize!(UInt8[], tok, (ids[1],); special = true)
        !isempty(piece) && isspace(Char(piece[1])) && !isspace(first(genprompt)) && popfirst!(ids)
    end
    return ids
end

# The error response for a tool set the grammar cannot be made for: llama-server answers 500 for an
# error of the schema's reader, 400 for one of its converter.
function tool_grammar_error(err::GrammarError)
    m = err.message
    invalid = startswith(m, "JSON schema is nested") || startswith(m, "JSON schema conversion failed")
    return invalid ? bad_request(m) : ApiError(500, "server_error", m)
end

# The tool-call constraint of a request for `e`, started, or `nothing` when the request's tools do
# not constrain the reply. Throws `ApiError` when the tools cannot be used.
function begin_tool_constraint(e, spec, genprompt)
    ts = spec.tool_spec
    (isempty(spec.tools) || ts.choice === :none) && return nothing
    parallel = something(ts.parallel, e.template.supports_parallel_tool_calls)
    g = try
        tool_grammar(e.format, ts.tools, ts.choice, parallel)
    catch err
        err isa GrammarError && throw(tool_grammar_error(err))
        rethrow()
    end
    isnothing(g) && return nothing
    tok = e.tokenizer
    inner = start_constraint!(e.constrained, tok, e.state.logits, g.text)
    prefill = prefill_tokens(tok, genprompt)
    if !g.lazy
        for t in prefill
            next = accept_token(inner.grammar, inner.trie, inner.state, t)
            iszero(next) && throw(ApiError(500, "server_error", "Unexpected empty grammar stack after accepting the generation prompt " * repr(genprompt)))
            inner.state = next
        end
        return ToolConstraint(inner, false, Int32[], Pair{Symbol, Any}[], nothing, UInt8[], Tuple{Int32, Int, Int}[])
    end
    preserved = Set{Int32}()
    for text in g.preserved
        id = single_token(tok, text)
        isnothing(id) || push!(preserved, id)
    end
    token_triggers, triggers = Int32[], Pair{Symbol, Any}[]
    for (kind, value) in g.triggers
        if kind === :pattern
            push!(triggers, :pattern => Regex(value))
            continue
        end
        id = single_token(tok, value)
        if isnothing(id)
            push!(triggers, :word => Vector{UInt8}(codeunits(value)))
        elseif id in preserved
            push!(token_triggers, id)
        else
            throw(ApiError(500, "server_error", "Grammar trigger word should be marked as preserved token: " * value))
        end
    end
    isempty(token_triggers) && isempty(triggers) && throw(ApiError(500, "server_error", "Error: no triggers set for lazy grammar!"))
    gate = nothing
    if !isempty(g.thinking_start) && !isempty(g.thinking_ends)
        gate = ReasoningGate(TokenMatcher([plain_tokens(tok, g.thinking_start)]), TokenMatcher([plain_tokens(tok, t) for t in g.thinking_ends if !isempty(t)]), :idle)
        foreach(t -> gate_accept!(gate, t), prefill)
    end
    return ToolConstraint(inner, true, token_triggers, triggers, gate, UInt8[], Tuple{Int32, Int, Int}[])
end

# --- the constraint as the draft head's decoder takes it (`AnviLLM.constrained_now` and the functions after it) ---

AnviLLM.constrained_now(::ActiveConstraint) = true
# Whether the grammar allows `token` now; a refusal is a redrawn token in the request's statistics.
function AnviLLM.token_allowed(c::ActiveConstraint, token)
    t0 = time_ns()
    next = try
        accept_token(c.grammar, c.trie, c.state, token)
    catch err
        err isa GrammarError && throw(bad_request(err.message))
        rethrow()
    end
    c.stats.check_ns += time_ns() - t0
    iszero(next) && (c.stats.rejected += 1)
    return !iszero(next)
end
AnviLLM.constrained_now(c::ToolConstraint) = !c.awaiting && (isnothing(c.gate) || watching(c.gate))
AnviLLM.token_allowed(c::ToolConstraint, token) = AnviLLM.token_allowed(c.inner, token)

function AnviLLM.token_mask(c::ActiveConstraint)
    t0 = time_ns()
    entry = try
        mask_for!(c.grammar, c.trie, c.state)
    catch err
        err isa GrammarError && throw(bad_request(err.message))
        rethrow()
    end
    offset = slot_for!(c.pool, entry)
    c.stats.mask_ns += time_ns() - t0
    return c.pool.words, offset, entry.allowed
end
AnviLLM.token_mask(c::ToolConstraint) = AnviLLM.token_mask(c.inner)

# Moves the grammar past `token`, which it allows; true for a token that ends generation.
function AnviLLM.take_token!(c::ActiveConstraint, token)
    next = try
        accept_token(c.grammar, c.trie, c.state, token)
    catch err
        err isa GrammarError && throw(bad_request(err.message))
        rethrow()
    end
    iszero(next) && error("the token ", token, " was not accepted by the grammar that chose it")
    c.state = next
    return insorted(Int32(token), c.trie.eog_ids)
end

function AnviLLM.take_token!(c::ToolConstraint, token)
    gate = c.gate
    applies = isnothing(gate) || watching(gate)
    if applies && !c.awaiting
        ended = AnviLLM.take_token!(c.inner, token)
        isnothing(gate) || gate_accept!(gate, token)
        return ended
    end
    closing = isnothing(gate) ? nothing : gate_accept!(gate, token)
    if applies
        watch!(c, token)
    elseif !isnothing(closing)
        foreach(t -> watch!(c, t), closing)
    end
    return insorted(Int32(token), c.inner.trie.eog_ids)
end

# The statistics of a constraint's request.
constraint_stats(c::ActiveConstraint) = c.stats
constraint_stats(c::ToolConstraint) = c.inner.stats
