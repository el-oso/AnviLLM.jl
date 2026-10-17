# Greedy speculative decoding: per cycle the draft head proposes up to `nmax` tokens after
# the last one, the target runs the last token and the proposals as one chunk (`prefill!`
# with every position's logits), and the longest prefix of proposals that equal the target's
# own argmax is kept, followed by the target's argmax after it. Its output is that of
# running the target alone, token for token, wherever the chunk's logits equal those of the
# target's own steps.
#
# The target's attention caches need no rollback (a position is rewritten before anything
# reads it); the recurrent state does, so a cycle that keeps a shorter prefix restores the
# [`snapshot`](@ref) taken before the chunk and runs the kept tokens again.

"""
    Speculator(m, head, st, ds; nmax = 2)

Greedy speculative decoding for target model `m` and its [`DraftHead`](@ref) `head`, with
the target's state `st` (made with `chunk >= nmax + 1`) and the head's `ds` (a
[`DraftState`](@ref) with `chunk >= st`'s). [`generate!`](@ref) runs it.
"""
mutable struct Speculator{M <: Model, H <: DraftHead, S <: ModelState, D <: DraftState, N, V, I}
    m::M
    head::H
    st::S
    ds::D
    snap::N
    nmax::Int
    logits::V        # (nmax + 1) positions' logits of the target's chunk
    hidden::V        # their normalized outputs, `m.nembd` values each
    pending::V       # the normalized output before the first of `rows`
    next::I          # argmax of each position's logits
    drafts::I
    rows::Vector{Int}   # tokens the draft head has not yet seen
    n::Int           # position of the last token, which the target has not yet run
    cycles::Int
    drafted::Int
    accepted::Int
end

function Speculator(m::Model, head::DraftHead, st::ModelState, ds::DraftState; nmax::Integer = 2)
    nmax >= 0 || throw(ArgumentError(lazy"nmax = $nmax must not be negative"))
    nmax < st.pre.chunk || throw(ArgumentError(lazy"nmax = $nmax drafts and the last token do not fit the state's chunk of $(st.pre.chunk)"))
    ds.chunk >= st.pre.chunk || throw(ArgumentError(lazy"the draft state's chunk ($(ds.chunk)) is smaller than the target's ($(st.pre.chunk))"))
    m.nembd == head.model.nembd || throw(DimensionMismatch("the draft head and the target have different hidden sizes"))
    z(T, len) = fill!(similar(st.x, T, len), zero(T))
    n = m.nembd
    return Speculator(
        m, head, st, ds, snapshot(st), Int(nmax), z(Float32, m.output.w.M * (nmax + 1)), z(Float32, n * (nmax + 1)), z(Float32, n),
        z(Int32, nmax + 1), z(Int32, max(nmax, 1)), Int[], 0, 0, 0, 0,
    )
end

function release!(sp::Speculator)
    release!(sp.snap)
    foreach(free_arrays!, (sp.logits, sp.hidden, sp.pending, sp.next, sp.drafts))
    return nothing
end

# Runs the prompt through the target and the draft head (which sees every position with the
# target's output before it), and returns the first token the target chooses.
function start!(sp::Speculator, prompt::AbstractVector{<:Integer})
    (; m, head, st, ds) = sp
    n = m.nembd
    reset!(st)
    fill!(sp.pending, 0)
    prefill!(
        st, m, prompt, 0; on_chunk = function (st, c)
            T = length(c)
            hs = view(ds.hs, 1:(n * T))
            H = view(st.pre.h, 1:(n * T))
            copyto!(view(hs, 1:n), sp.pending)
            T > 1 && copyto!(view(hs, (n + 1):(n * T)), view(H, 1:(n * (T - 1))))
            copyto!(sp.pending, view(H, (n * (T - 1) + 1):(n * T)))
            return draft_rows!(ds, head, view(prompt, c), hs, first(c) - firstindex(prompt))
        end
    )
    greedy!(st)
    first_token = Int(only(Array(st.row)))
    sp.n = length(prompt)
    sp.rows = [first_token]
    copyto!(view(ds.hs, 1:n), sp.pending)
    sp.cycles = sp.drafted = sp.accepted = 0
    return first_token
end

# One cycle after `start!`: the tokens the target chooses next (one more than the drafts
# kept), the last of which has not yet been run through the target.
function cycle!(sp::Speculator)
    (; m, head, st, ds, nmax) = sp
    n = m.nembd
    V = m.output.w.M
    last_token = sp.rows[end]
    # Draft: the head runs the tokens it has not seen, then its own proposals.
    drafts = Int[]
    if nmax > 0
        draft_rows!(ds, head, sp.rows, ds.hs, sp.n + 1 - length(sp.rows))
        greedy!(ds.st)
        copyto!(view(sp.drafts, 1:1), ds.st.row)
        h = last_hidden(ds, head, length(sp.rows))
        for i in 2:nmax
            draft_step!(ds, head, h, sp.n + i - 1)
            greedy!(ds.st)
            copyto!(view(sp.drafts, i:i), ds.st.row)
            h = view(ds.st.h, 1:n)
        end
        drafts = Int.(Array(sp.drafts)[1:nmax])
    end
    k = length(drafts)
    # Check: the target on the last token and the proposals.
    chunk = [last_token; drafts]
    snapshot!(sp.snap, st)
    prefill!(st, m, chunk, sp.n; logits = sp.logits)
    copyto!(sp.hidden, 1, st.pre.h, 1, n * (k + 1))
    for j in 1:(k + 1)
        greedy!(view(sp.next, j:j), view(sp.logits, ((j - 1) * V + 1):(j * V)), st.bestv, st.besti)
    end
    chosen = Int.(Array(sp.next))
    a = 0
    while a < k && chosen[a + 1] == drafts[a + 1]
        a += 1
    end
    if a < k
        restore!(st, sp.snap)
        prefill!(st, m, view(chunk, 1:(a + 1)), sp.n)
    end
    sp.cycles += 1
    sp.drafted += k
    sp.accepted += a
    # The head will see the tokens kept and the new one, each with the target's output before it.
    nrows = a + 2
    hs = view(ds.hs, 1:(n * nrows))
    if nmax > 0
        copyto!(view(hs, 1:n), sp.pending)
        copyto!(view(hs, (n + 1):(n * nrows)), view(sp.hidden, 1:(n * (a + 1))))
        copyto!(sp.pending, view(sp.hidden, (n * a + 1):(n * (a + 1))))
    end
    new_tokens = [drafts[1:a]; chosen[a + 1]]
    sp.rows = [chunk[1:(a + 1)]; chosen[a + 1]]
    sp.n += a + 1
    return new_tokens
end

"""
    generate!(sp::Speculator, prompt, ntokens; eog = Returns(false)) -> Vector{Int}

Greedy decoding of `ntokens` tokens (fewer after a token `eog` accepts, which is included)
after `prompt`. Statistics of the run are `sp.cycles`, `sp.drafted` and `sp.accepted`.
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
