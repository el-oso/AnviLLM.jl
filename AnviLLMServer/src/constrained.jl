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
    isnothing(spec.constraint) && return nothing
    text = try
        constraint_grammar(spec.constraint, e.format, genprompt)
    catch err
        err isa GrammarError && throw(bad_request(err.message))
        rethrow()
    end
    return start_constraint!(e.constrained, e.tokenizer, e.state.logits, text)
end
