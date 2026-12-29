# Greedy speculative decoding: per cycle the draft head proposes up to `nmax` tokens after
# the last one, the target runs the last token and the proposals as one chunk (`prefill!`
# with every position's logits), and the longest prefix of proposals that equal the target's
# own argmax is kept, followed by the target's argmax after it. Its output is that of
# running the target alone, token for token, wherever the chunk's logits equal those of the
# target's own steps.
#
# The target's attention caches need no rollback (a position is rewritten before anything
# reads it); the recurrent state does: the chunk pass leaves the state after each of its
# positions in the state's trail ([`enable_trail!`](@ref)), and a cycle that keeps a shorter
# prefix puts the state after that prefix back ([`rollback!`](@ref)).

"""
    Speculator(m, head, st, ds; nmax = 2, mtp_max = nmax, lookup = nothing, sampling = nothing, seed = 0)

Speculative decoding for target model `m` and its [`DraftHead`](@ref) `head`, with the
target's state `st` (made with `chunk >= nmax + 1`) and the head's `ds` (a
[`DraftState`](@ref) with `chunk >= st`'s). [`generate!`](@ref) runs it. It decodes greedily
unless `sampling` is a [`SamplingParams`](@ref) with a temperature above zero, in which case
the tokens are draws from `sample!`'s distribution for the target, by the rule of
[`verify!`](@ref), reproducible from `seed`. The constructor runs every chunk size a cycle
takes once, so that decoding does not wait for their kernels' compilation; this clears
`st`'s recurrent state and overwrites `nmax + 2` positions of both caches. When less than
`DEVICE_RESERVE` of the device memory is free after that, it frees its own buffers and throws;
the trail it gave `st` stays with `st`.

A cycle proposes at most `nmax` tokens. With a [`Lookup`](@ref) as `lookup`, a cycle takes
the draft the lookup makes from the token history when it has one, as llama.cpp's n-gram
types come before its model drafts, and otherwise the head's chain of at most `mtp_max`
tokens. A lookup draft may be longer than the chain: `nmax` is the longer of the two.
`Speculator(m, st; nmax, lookup, ...)` has no draft head: every draft comes from `lookup`, and no
hidden states are kept. `Speculator(m, head::DFlashHead, st, ds::DFlashState; ...)` drafts with a
DFlash drafter (see its method). `Speculator(m, head::LoopDraft, st; nmax, draft_max = nmax, lookup, ...)` drafts a dory2
model's tokens with the model itself at one loop ([`LoopDraft`](@ref)), at most `draft_max` per cycle.
"""
mutable struct Speculator{M <: Model, H, S <: ModelState, D, V, I}
    m::M
    head::H
    st::S
    ds::D
    nmax::Int
    logits::V        # (nmax + 1) positions' logits of the target's chunk
    hidden::V        # their hidden states, `hidden_width(m)` values each
    pending::V       # the hidden state before the first of `rows`
    next::I          # argmax of each position's logits
    drafts::I
    rows::Vector{Int}   # tokens the draft head has not yet seen
    n::Int           # position of the last token, which the target has not yet run
    cycles::Int
    drafted::Int
    accepted::Int
    rejection::Union{Nothing, Rejection}   # `nothing` for greedy decoding
    history::Vector{Int}   # the prompt and the tokens chosen so far, for the penalties
    bias::Union{Nothing, Sampler}   # adds the logit bias to the logits greedy decoding takes the largest of
    lookup::Union{Nothing, Lookup}   # drafts from the token history, tried before the head
    mtp_max::Int     # the longest chain the head proposes; for DFlash, the masks of its block
    lookup_cycles::Int   # cycles that checked a lookup draft
    lookup_drafted::Int
    lookup_accepted::Int
    n_min::Int       # a DFlash walk shorter than this (at most the block's drafts) is dropped
    p_min::Float64   # a DFlash walk stops before a token less likely than this
    p_cum::Float64   # ... or before the token that takes the product of the walk's probabilities below this
    probabilistic::Bool   # a DFlash draft is sampled from the selector's scores, not walked greedily
    prefilled::Bool  # `st.logits` are those of the last position `prefill_prompt!` ran
end

function Speculator(m::Model, head::Union{Nothing, DraftHead}, st::ModelState, ds::Union{Nothing, DraftState}; nmax::Integer = 2, mtp_max::Integer = isnothing(head) ? 0 : nmax, lookup::Union{Nothing, Lookup} = nothing, sampling::Union{Nothing, SamplingParams} = nothing, seed::Integer = 0)
    nmax >= 0 || throw(ArgumentError(lazy"nmax = $nmax must not be negative"))
    0 <= mtp_max <= nmax || throw(ArgumentError(lazy"mtp_max = $mtp_max must be between 0 and nmax = $nmax"))
    nmax < st.pre.chunk || throw(ArgumentError(lazy"nmax = $nmax drafts and the last token do not fit the state's chunk of $(st.pre.chunk)"))
    isnothing(head) == isnothing(ds) || throw(ArgumentError("the draft head and its state go together"))
    isnothing(head) && (isnothing(lookup) ? throw(ArgumentError("a speculator without a draft head needs a lookup")) : iszero(mtp_max) || throw(ArgumentError("mtp_max must be 0 without a draft head")))
    isnothing(head) || ds.chunk >= st.pre.chunk || throw(ArgumentError(lazy"the draft state's chunk ($(ds.chunk)) is smaller than the target's ($(st.pre.chunk))"))
    # A cycle that keeps all `nmax` drafts hands the head `nmax + 2` rows (`drafter_kept!`).
    isnothing(head) || ds.chunk >= nmax + 2 || throw(ArgumentError(lazy"nmax = $nmax drafts need $(nmax + 2) rows of the draft state, which holds a chunk of $(ds.chunk); without has_chunk_matmul a chunk is capped at SHORT_MAX = $SHORT_MAX, or COLS_MAX = $COLS_MAX with offloaded experts, so nmax is at most $(ds.chunk - 2) for this state"))
    isnothing(head) || hidden_width(m) == hidden_width(head.model) || throw(DimensionMismatch("the draft head and the target have different hidden sizes"))
    isnothing(head) || length(ds.logits) == m.output.w.M || throw(DimensionMismatch(lazy"the draft head's logits have $(length(ds.logits)) values, the target's $(m.output.w.M)"))
    z(T, len) = fill!(similar(st.x, T, len), zero(T))
    # Without a head nothing reads the hidden states.
    hw = isnothing(head) ? 0 : hidden_width(m)
    check_speculator_fits(st, m.output.w.M, hw, nmax)
    enable_trail!(st, nmax + 1)
    sp = Speculator(
        m, head, st, ds, Int(nmax), z(Float32, m.output.w.M * (nmax + 1)), z(Float32, hw * (nmax + 1)), z(Float32, hw),
        z(Int32, nmax + 1), z(Int32, max(nmax, 1)), Int[], 0, 0, 0, 0, nothing, Int[], nothing, lookup, Int(mtp_max), 0, 0, 0, 0, 0.0, 0.0, false, false,
    )
    try
        warm_chunks!(sp)
        check_reserve(get_backend(st.x), "the speculator's warm-up")
    catch
        release!(sp)
        settle_frees!(get_backend(st.x))
        rethrow()
    end
    return configure!(sp, sampling, seed)
end

# Throws before anything is allocated when the speculator's buffers (logits, hidden states, token rows) and the
# `nmax + 1` slots of the target's trail leave less than `DEVICE_RESERVE` free.
function check_speculator_fits(st::ModelState, vocab, hw, nmax)
    buffers = speculator_buffer_bytes(vocab, hw, nmax)
    trail = trail_bytes((st.states, st.aux), nmax + 1)
    fits, free = fits_with_reserve(get_backend(st.x), buffers + trail)
    fits && return nothing
    gib(x) = round(x / 2^30; digits = 2)
    error(
        lazy"the speculator needs $(gib(buffers + trail)) GiB (logits and token rows $(gib(buffers)) GiB, trail of $(nmax + 1) slots $(gib(trail)) GiB); ",
        lazy"$(gib(free)) GiB of device memory are free and $(gib(DEVICE_RESERVE)) GiB must stay free",
    )
end

# The bytes of a speculator's logits, hidden states and token rows (the arrays the constructor makes), for a vocabulary of
# `vocab` tokens, hidden states of `hw` values and `nmax` drafts.
speculator_buffer_bytes(vocab, hw, nmax) = sizeof(Float32) * ((vocab + hw) * (nmax + 1) + hw) + sizeof(Int32) * (nmax + 1 + max(nmax, 1))

# Without a draft head: the drafts come from `lookup` alone.
Speculator(m::Model, st::ModelState; kwargs...) = Speculator(m, nothing, st, nothing; kwargs...)

# Runs every chunk size a cycle can take once, so that their kernels are compiled before
# decoding starts: the target's checks of 1 to `nmax + 1` tokens and the head's runs of 1 to
# `nmax + 2` rows. They run from position `ATTN_CHUNK`, where attention spans more than one
# chunk of the cache and takes the kernels of later positions, and (for sparse attention) from past its dense limit. Overwrites those positions of
# both caches and clears the target's recurrent state.
function warm_chunks!(sp::Speculator)
    (; m, head, st, nmax) = sp
    last = min(st.nctx, drafter_nctx(sp, head)) - nmax - 2
    positions = [clamp(ATTN_CHUNK, 0, last)]
    # A model with sparse attention runs other kernels past its dense limit.
    sparse = max(something(sparse_start(st, m), 0), drafter_sparse_start(sp, head))
    sparse > 0 && sparse + 8 <= last && push!(positions, sparse + 8)
    for p in positions
        sparse > 0 && warm_prefix!(sp, p)
        for T in 1:(nmax + 1)
            prefill!(st, m, warm_tokens(T), p; logits = sp.logits)
        end
        warm_drafter!(sp, head, p)
    end
    reset!(st)
    return sp
end

# `p` positions of a sequence through the target and the head, from the start: sparse attention reads the keys of
# the positions before the one it runs.
function warm_prefix!(sp::Speculator, p::Integer)
    (; m, head, st) = sp
    reset!(st)
    tokens = warm_tokens(p)
    prefill!(st, m, tokens)
    warm_drafter_prefix!(sp, head, tokens)
    return nothing
end

# The drafter hooks. A cycle's draft, the drafter's view of the target's chunks, and the start
# and end of decoding are methods of these functions on the type of `sp.head`: `Nothing` for
# drafts from the lookup alone, `DraftHead` for an MTP head, `DFlashHead` (in dflash.jl) for a DFlash
# drafter, `LoopDraft` (in loop_draft.jl) for a looped model at one loop. A drafter type adds a method of each.
#
#     drafter_nctx(sp, head)                    positions the drafter's cache holds
#     drafter_sparse_start(sp, head)            where its sparse attention starts, 0 for none
#     warm_drafter!(sp, head, p)                runs the drafter's chunk sizes from position `p`
#     warm_drafter_prefix!(sp, head, tokens)    runs `tokens` through the drafter from position 0
#     drafter_on_chunk(sp, head, tokens, pos)   `prefill!`'s `on_chunk` for a prompt, or `nothing`
#     drafter_begin!(sp, head)                  at `first_token!`, after the prompt
#     drafter_catch_up!(sp, head)               at a cycle's start: the drafter sees `sp.rows`
#     drafter_propose!(sp, head, nmax)          the drafter's tokens (at most `nmax`) when no lookup draft is taken
#     drafter_checked!(sp, head, T)             after the target's chunk of `T` positions in a cycle,
#                                               while the chunk's outputs (`chunk_hidden`, `captured`) are those of it
#     drafter_kept!(sp, head, a)                after the cycle kept `a` drafts
#     drafter_settle!(sp, head, first_row, k)   at `settle!`, which keeps `k` rows from `first_row`

drafter_nctx(sp::Speculator, ::Nothing) = sp.st.nctx
drafter_nctx(sp::Speculator, ::DraftHead) = sp.ds.st.nctx

drafter_sparse_start(::Speculator, ::Nothing) = 0
drafter_sparse_start(sp::Speculator, head::DraftHead) = something(sparse_start(sp.ds.st, head.model), 0)

warm_drafter!(::Speculator, ::Nothing, p) = nothing
function warm_drafter!(sp::Speculator, head::DraftHead, p)
    (; m, ds, nmax) = sp
    reset_draft_overflow!(ds)
    for T in 1:min(nmax + 2, ds.chunk)
        draft_rows!(ds, head, warm_tokens(T), ds.hs, p)
    end
    check_draft_overflow!(ds)
    draft_step!(ds, head, view(ds.hs, 1:hidden_width(m)), p + 1; token = 0)
    return nothing
end

warm_drafter_prefix!(::Speculator, ::Nothing, tokens) = nothing
function warm_drafter_prefix!(sp::Speculator, head::DraftHead, tokens)
    ds = sp.ds
    reset_draft_overflow!(ds)
    for r in Iterators.partition(eachindex(tokens), ds.chunk)
        draft_rows!(ds, head, view(tokens, r), ds.hs, first(r) - firstindex(tokens))
    end
    check_draft_overflow!(ds)
    return nothing
end

"""
    constrained_now(c) -> Bool
    token_allowed(c, token) -> Bool
    token_mask(c) -> (words, offset, allowed)
    take_token!(c, token) -> Bool

What a decoder asks of a constraint on the tokens it chooses (a grammar, for the server): whether the
constraint restricts the next token at all, whether a token is allowed by it, the bitset of the allowed tokens
(`words` a device vector of `UInt32` and the `offset` of its words in it, `allowed` their number, as
[`resample!`](@ref) takes them), and passing a chosen token to it, which moves it on; that returns true for a token that
ends generation. [`first_token!`](@ref) and [`cycle!`](@ref) choose among the allowed tokens only, as
llama.cpp's `common_sampler_sample_and_accept_n` does: the sampler's own choice when it is allowed, else a
choice made with the disallowed tokens removed first.
"""
function constrained_now end
function token_allowed end
function token_mask end
function take_token! end

"""
    configure!(sp::Speculator, sampling, seed = 0) -> sp

Sets how `sp` chooses tokens from now on: greedily for `sampling = nothing` or a temperature
of zero, else by the rejection rule for `sampling`, reproducible from `seed`.
"""
function configure!(sp::Speculator, sampling::Union{Nothing, SamplingParams}, seed::Integer = 0)
    sp.rejection = isnothing(sampling) || sampling.temperature <= 0 ? nothing : Rejection(sampling, sp.st.logits, sp.nmax; seed)
    sp.bias = !isnothing(sampling) && sampling.temperature <= 0 && !isempty(sampling.logit_bias) ? Sampler(sampling, sp.st.logits; seed) : nothing
    return sp
end

function release!(sp::Speculator)
    foreach(free_arrays!, (sp.logits, sp.hidden, sp.pending, sp.next, sp.drafts))
    return nothing
end

# Runs `tokens` at positions `pos` on through the target and the draft head, which sees each
# position with the target's output before it (`sp.pending` for the first); `sp.pending` is
# left as the output at the last position.
function prefill_prompt!(sp::Speculator, tokens::AbstractVector{<:Integer}, pos::Integer)
    sp.head isa DraftHead && reset_draft_overflow!(sp.ds)
    prefill!(sp.st, sp.m, tokens, pos; on_chunk = drafter_on_chunk(sp, sp.head, tokens, pos))
    sp.head isa DraftHead && check_draft_overflow!(sp.ds)
    sp.prefilled = true
    return nothing
end

drafter_on_chunk(::Speculator, ::Nothing, tokens, pos) = nothing
function drafter_on_chunk(sp::Speculator, head::DraftHead, tokens, pos)
    (; m, ds) = sp
    n = hidden_width(m)
    return function (st, c)
        T = length(c)
        hs = view(ds.hs, 1:(n * T))
        H = chunk_hidden(st, m, T)
        copyto!(view(hs, 1:n), sp.pending)
        T > 1 && copyto!(view(hs, (n + 1):(n * T)), view(H, 1:(n * (T - 1))))
        copyto!(sp.pending, view(H, (n * (T - 1) + 1):(n * T)))
        return draft_rows!(ds, head, view(tokens, c), hs, pos + first(c) - firstindex(tokens))
    end
end

# Runs the prompt through the target and the draft head, and returns the first token the
# target chooses.
function start!(sp::Speculator, prompt::AbstractVector{<:Integer})
    reset!(sp.st)
    fill!(sp.pending, 0)
    prefill_prompt!(sp, prompt, 0)
    return first_token!(sp, prompt)
end

"""
    first_token!(sp, prompt) -> first_token

Starts decoding after `prompt`, which the target and the draft head have run (the target's
state and the head's cache hold all of it, `sp.pending` is the target's output at its last
position); returns the first token the target chooses, among those a `constraint` allows. `cycle!` continues.
The prompt's last position must have been run by [`prefill_prompt!`](@ref) since the last `settle!` or
`first_token!`, which reads the logits it left; otherwise it throws.
"""
function first_token!(sp::Speculator, prompt::AbstractVector{<:Integer}; constraint = nothing)
    st = sp.st
    sp.prefilled || throw(ArgumentError("first_token! needs the prompt's last position run by prefill_prompt! since the last settle! or first_token!: the target's logits are those of another position"))
    sp.prefilled = false
    isnothing(sp.rejection) ? (add_bias!(sp, st.logits); greedy!(st)) : sample!(st.row, st.logits, sp.rejection.target, prompt)
    first_token = Int(only(Array(st.row)))
    if !isnothing(constraint)
        if constrained_now(constraint) && !token_allowed(constraint, first_token)
            words, offset, allowed = token_mask(constraint)
            if isnothing(sp.rejection)
                apply_token_mask!(st.logits, words, offset)
                greedy!(st)
            else
                resample!(st.row, st.logits, sp.rejection.target, words, offset, allowed)
            end
            first_token = Int(only(Array(st.row)))
        end
        take_token!(constraint, first_token)
    end
    sp.history = [Int.(prompt); first_token]
    sp.n = length(prompt)
    sp.rows = [first_token]
    drafter_begin!(sp, sp.head)
    sp.cycles = sp.drafted = sp.accepted = sp.lookup_cycles = sp.lookup_drafted = sp.lookup_accepted = 0
    isnothing(sp.lookup) || lookup_begin!(sp.lookup, Int.(prompt))
    return first_token
end

drafter_begin!(::Speculator, ::Nothing) = nothing
drafter_begin!(sp::Speculator, ::DraftHead) = (copyto!(view(sp.ds.hs, 1:hidden_width(sp.m)), sp.pending); nothing)

"""
    settle!(sp, len)

Ends decoding with the target's state holding exactly the first `len` tokens of
`sp.history` (the prompt and the tokens chosen so far) and the draft head's cache holding
them too, `sp.pending` being the target's output at the last of them. `len` must be at least
the position the last `cycle!` started at. The state is then as plain decoding
leaves it after the same tokens: a cycle that ran past `len` is rolled back to it.
"""
function settle!(sp::Speculator, len::Integer)
    first_row = sp.n + 1 - length(sp.rows)   # the position the last cycle started at
    first_row <= len <= sp.n || throw(ArgumentError(lazy"cannot settle at $len tokens: the last cycle ran $first_row to $(sp.n)"))
    k = len - first_row
    len < sp.n && rollback!(sp.st, k)
    sp.prefilled = false
    drafter_settle!(sp, sp.head, first_row, k)
    return nothing
end

drafter_settle!(::Speculator, ::Nothing, first_row, k) = nothing
function drafter_settle!(sp::Speculator, head::DraftHead, first_row, k)
    k > 0 || return nothing
    (; m, ds) = sp
    n = hidden_width(m)
    hs = view(ds.hs, 1:(n * k))
    copyto!(view(hs, 1:n), sp.pending)
    k > 1 && copyto!(view(hs, (n + 1):(n * k)), view(sp.hidden, 1:(n * (k - 1))))
    draft_rows!(ds, head, view(sp.rows, 1:k), hs, first_row)
    k > SHORT_MAX && check_draft_overflow!(ds)
    copyto!(sp.pending, view(sp.hidden, (n * (k - 1) + 1):(n * k)))
    return nothing
end

# One cycle after `first_token!`: the tokens the target chooses next (one more than the drafts
# kept), the last of which has not yet been run through the target. At most `nmax` drafts.
function cycle!(sp::Speculator; nmax::Integer = sp.nmax, constraint = nothing)
    (; m, head, st) = sp
    nmax <= sp.nmax || throw(ArgumentError(lazy"nmax = $nmax exceeds the speculator's $(sp.nmax)"))
    V = m.output.w.M
    last_token = sp.rows[end]
    # Draft: the drafter sees the tokens it has not seen, then proposes.
    drafter_catch_up!(sp, head)
    # A draft copied from the token history comes first; the drafter's only when there is none.
    lookup_draft = isnothing(sp.lookup) ? Int[] : lookup_draft!(sp.lookup, sp.history, nmax)
    if !isempty(lookup_draft)
        drafts = copy(lookup_draft)
        if !isnothing(sp.rejection)
            for (i, t) in enumerate(drafts)
                propose_point!(sp.rejection, i, t)
            end
        end
    else
        drafts = drafter_propose!(sp, head, nmax)
    end
    k = length(drafts)
    # Check: the target on the last token and the proposals.
    chunk = [last_token; drafts]
    prefill!(st, m, chunk, sp.n; logits = sp.logits)
    drafter_checked!(sp, head, k + 1)
    if isnothing(sp.rejection)
        for j in 1:(k + 1)
            row = view(sp.logits, ((j - 1) * V + 1):(j * V))
            add_bias!(sp, row)
            greedy!(view(sp.next, j:j), row, st.bestv, st.besti)
        end
        chosen = Int.(Array(sp.next))
        a = 0
        while a < k && chosen[a + 1] == drafts[a + 1]
            a += 1
        end
        if isnothing(constraint)
            extra = chosen[a + 1]
        else
            # The same proposals, taken in order while the constraint allows what the target chose.
            a = 0
            extra = 0
            for j in 1:(k + 1)
                t = chosen[j]
                if constrained_now(constraint) && !token_allowed(constraint, t)
                    words, offset, _ = token_mask(constraint)
                    r = view(sp.logits, ((j - 1) * V + 1):(j * V))
                    apply_token_mask!(r, words, offset)
                    greedy!(view(sp.next, j:j), r, st.bestv, st.besti)
                    t = Int(Array(view(sp.next, j:j))[1])
                end
                ended = take_token!(constraint, t)
                if j <= k && !ended && t == drafts[j]
                    a += 1
                else
                    extra = t
                    break
                end
            end
        end
    else
        a, extra = verify!(sp.next, sp.rejection, sp.logits, drafts, sp.history; constraint)
    end
    a < k && rollback!(st, a + 1)
    sp.cycles += 1
    sp.drafted += k
    sp.accepted += a
    if !isempty(lookup_draft)
        sp.lookup_cycles += 1
        sp.lookup_drafted += k
        sp.lookup_accepted += a
        lookup_accept!(sp.lookup, a)
    end
    drafter_kept!(sp, head, a)
    new_tokens = [drafts[1:a]; extra]
    append!(sp.history, new_tokens)
    sp.rows = [chunk[1:(a + 1)]; extra]
    sp.n += a + 1
    return new_tokens
end

drafter_catch_up!(::Speculator, ::Nothing) = nothing
function drafter_catch_up!(sp::Speculator, head::DraftHead)
    draft_rows!(sp.ds, head, sp.rows, sp.ds.hs, sp.n + 1 - length(sp.rows))
    # Only chunks of more than SHORT_MAX rows take `tensor_chunk_attention!`.
    length(sp.rows) > SHORT_MAX && check_draft_overflow!(sp.ds)
    return nothing
end

drafter_propose!(::Speculator, ::Nothing, nmax) = Int[]
# The head's chain of at most `sp.mtp_max` tokens, each step fed the hidden state of the one before.
function drafter_propose!(sp::Speculator, head::DraftHead, nmax)
    nmax > 0 && sp.mtp_max > 0 || return Int[]
    ds = sp.ds
    proposed = Int[]
    nchain = min(nmax, sp.mtp_max)
    h = last_hidden(ds, head, length(sp.rows))
    for i in 1:nchain
        i > 1 && draft_step!(ds, head, h, sp.n + i - 1)
        if isnothing(sp.rejection)
            add_bias!(sp, ds.logits)
            greedy!(ds.st.row, ds.logits, ds.st.bestv, ds.st.besti)
        else
            propose!(ds.st.row, sp.rejection, i, ds.logits, penalty_history(sp, proposed))
            push!(proposed, Int(only(Array(ds.st.row))))
        end
        copyto!(view(sp.drafts, i:i), ds.st.row)
        i > 1 && (h = step_hidden(ds.st, head.model))
    end
    return isnothing(sp.rejection) ? Int.(Array(sp.drafts)[1:nchain]) : proposed
end

drafter_checked!(::Speculator, ::Nothing, T) = nothing
function drafter_checked!(sp::Speculator, ::DraftHead, T)
    n = hidden_width(sp.m)
    copyto!(sp.hidden, 1, chunk_hidden(sp.st, sp.m, T), 1, n * T)
    return nothing
end

drafter_kept!(::Speculator, ::Nothing, a) = nothing
# The head will see the tokens kept and the new one, each with the target's output before it.
function drafter_kept!(sp::Speculator, ::DraftHead, a)
    n = hidden_width(sp.m)
    nrows = a + 2
    hs = view(sp.ds.hs, 1:(n * nrows))
    copyto!(view(hs, 1:n), sp.pending)
    copyto!(view(hs, (n + 1):(n * nrows)), view(sp.hidden, 1:(n * (a + 1))))
    copyto!(sp.pending, view(sp.hidden, (n * a + 1):(n * (a + 1))))
    return nothing
end

# The ids the penalties see when the next token follows `proposed` after the history.
penalty_history(sp::Speculator, proposed) = has_penalties(sp.rejection.target.params) ? vcat(sp.history, proposed) : sp.history

"""
    generate!(sp::Speculator, prompt, ntokens; eog = Returns(false)) -> Vector{Int}

Decoding of `ntokens` tokens (fewer after a token `eog` accepts, which is included)
after `prompt`. Statistics of the run are `sp.cycles`, `sp.drafted` and `sp.accepted`, and, of the
cycles that took a lookup draft, `sp.lookup_cycles`, `sp.lookup_drafted` and `sp.lookup_accepted`.
"""
function generate!(sp::Speculator, prompt::AbstractVector{<:Integer}, ntokens::Integer; eog = Returns(false))
    out = [start!(sp, prompt)]
    while length(out) < ntokens && !eog(last(out))
        for t in cycle!(sp)
            push!(out, t)
            eog(t) && break
        end
    end
    resize!(out, min(length(out), ntokens))
    return out
end

# Adds the logit bias, if greedy decoding has one, to `logits` in place.
add_bias!(sp::Speculator, logits) = (isnothing(sp.bias) || adjust_logits!(sp.bias, logits, ()); nothing)
