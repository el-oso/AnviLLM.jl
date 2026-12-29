# Self-speculation of a looped (dory2) model: a cycle's drafts are the tokens the same weights choose when the
# recurrent blocks run once, and the target, the model at its own loop count, checks them in one chunk as it checks any
# other draft.
#
# The one-loop model steps on a view of the target's state (`loop_state`), so it has no caches of its own: it reads the
# input and output blocks' states, and those of the first loop, as the target left them, and writes its own values at
# the positions it drafts. Before the target's chunk runs, the recurrent states the drafts changed are put back
# (`save_trail!`, `rollback!`); the chunk then rewrites every attention position the drafts wrote before a query reads
# it. Under `:last_loop` a chunk's result depends on how the positions are grouped, so a cycle would not give the
# target's own tokens: the drafter needs `:per_loop`.

const LOOP_DRAFT_KV = "a loop draft needs loop_kv = :per_loop: under :last_loop a chunk does not compute what the model's steps compute"

"""
    LoopDraft(m, st; nmax = 2)

The drafter of a dory2 model's self-speculation: the model `m` with one loop ([`with_loops`](@ref)) on a view
([`loop_state`](@ref)) of `st`, the state built for `m`. It gives `st` a trail of `nmax + 1` slots
([`enable_trail!`](@ref AnviLLM.enable_trail!)) before it makes the view, so views of `st` made earlier must be made again.
`Speculator(mt, head, stt; nmax)` then decodes the target `mt`, which is `m` or a `with_loops` model of it with more
than one loop, on `stt`, which is `st` or its view for `mt`. `m` must keep a cache per loop
(`loop_kv(m) === :per_loop`). `release!` on it frees the view's recorded steps; release it before `st`.
"""
struct LoopDraft{M <: Model, S <: ModelState}
    model::M
    st::S
    LoopDraft{M, S}(model, st) where {M <: Model, S <: ModelState} = new{M, S}(model, st)
end

function LoopDraft(m::Model, st::ModelState; nmax::Integer = 2)
    loop_kv(m) === :per_loop || throw(ArgumentError(LOOP_DRAFT_KV))
    nmax >= 1 || throw(ArgumentError(lazy"nmax = $nmax must be at least 1"))
    mk = with_loops(m, 1)
    # Throws for a view and for a state of another model before the trail is grown.
    release!(loop_state(st, m, mk))
    check_speculator_fits(st, m.output.w.M, 0, nmax)
    enable_trail!(st, nmax + 1)
    view = loop_state(st, m, mk)
    return LoopDraft{typeof(mk), typeof(view)}(mk, view)
end

release!(head::LoopDraft) = release!(head.st)

# Every block state of `st`, by identity.
function state_set(st::ModelState)
    found = Base.IdSet{Any}()
    for layers in st.states, layer in layers, x in layer
        isnothing(x) || push!(found, x)
    end
    return found
end

function Speculator(
        m::Model, head::LoopDraft, st::ModelState, ::Nothing = nothing; nmax::Integer = 2, draft_max::Integer = nmax,
        lookup::Union{Nothing, Lookup} = nothing, sampling::Union{Nothing, SamplingParams} = nothing, seed::Integer = 0,
    )
    nmax >= 0 || throw(ArgumentError(lazy"nmax = $nmax must not be negative"))
    0 <= draft_max <= nmax || throw(ArgumentError(lazy"draft_max = $draft_max must be between 0 and nmax = $nmax"))
    isnothing(st.pre) && throw(ArgumentError("the target's state has no chunk buffers: make it with ModelState(m, to_device; chunk)"))
    nmax < st.pre.chunk || throw(ArgumentError(lazy"nmax = $nmax drafts and the last token do not fit the state's chunk of $(st.pre.chunk)"))
    h, hd = dory_loops(m), dory_loops(head.model)
    h.layers === hd.layers || throw(ArgumentError("the loop draft was made for another model"))
    h.kv_mode === :per_loop || throw(ArgumentError(LOOP_DRAFT_KV))
    h.loops > 1 || throw(ArgumentError("the target runs one loop, as the loop draft does: there is nothing to speculate"))
    base = st.aux isa LoopView ? st.aux.base : st
    held = state_set(base)
    head.st.aux isa LoopView && head.st.aux.base === base && all(in(held), state_set(head.st)) ||
        throw(ArgumentError("the loop draft's state is not a view of the target's state as it is now: make the LoopDraft after the last enable_trail! on that state"))
    iszero(trail_bytes(head.st.states, nmax + 1)) ||
        throw(ArgumentError(lazy"the loop draft's trail is shorter than nmax + 1 = $(nmax + 1) slots: make it with LoopDraft(m, st; nmax = $nmax)"))
    z(T, len) = fill!(similar(st.x, T, len), zero(T))
    check_speculator_fits(st, m.output.w.M, 0, nmax)
    enable_trail!(st, nmax + 1)
    sp = Speculator(
        m, head, st, nothing, Int(nmax), z(Float32, m.output.w.M * (nmax + 1)), z(Float32, 0), z(Float32, 0), z(Int32, nmax + 1), z(Int32, max(nmax, 1)),
        Int[], 0, 0, 0, 0, nothing, Int[], nothing, lookup, Int(draft_max), 0, 0, 0, 0, 0.0, 0.0, false, false,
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

drafter_nctx(sp::Speculator, ::LoopDraft) = sp.st.nctx
drafter_sparse_start(::Speculator, ::LoopDraft) = 0

# One draft step at `p` with the save and the rollback around it.
function warm_drafter!(sp::Speculator, head::LoopDraft, p)
    save_trail!(head.st, 0)
    forward!(head.st, head.model, 0, p)
    rollback!(head.st, 0)
    return nothing
end

# The drafter keeps nothing of its own: its state is the target's.
warm_drafter_prefix!(::Speculator, ::LoopDraft, tokens) = nothing
drafter_on_chunk(::Speculator, ::LoopDraft, tokens, pos) = nothing
drafter_begin!(::Speculator, ::LoopDraft) = nothing
drafter_catch_up!(::Speculator, ::LoopDraft) = nothing
drafter_checked!(::Speculator, ::LoopDraft, T) = nothing
drafter_kept!(::Speculator, ::LoopDraft, a) = nothing
drafter_settle!(::Speculator, ::LoopDraft, first_row, k) = nothing

# At most `sp.mtp_max` steps of the drafter's model from the last token, each fed the token the one before chose; the
# recurrent states the steps change are those of slot 0 again when it returns.
function drafter_propose!(sp::Speculator, head::LoopDraft, nmax)
    (; st, model) = head
    n = min(nmax, sp.mtp_max, sp.st.nctx - 1 - sp.n)
    n > 0 || return Int[]
    proposed = Int[]
    save_trail!(st, 0)
    for i in 1:n
        # After the first step the token is the one `greedy!` or `propose!` left in `st.row`.
        isone(i) ? forward!(st, model, sp.rows[end], sp.n) : forward!(st, model, sp.n + i - 1)
        if isnothing(sp.rejection)
            add_bias!(sp, st.logits)
            greedy!(st)
        else
            propose!(st.row, sp.rejection, i, st.logits, penalty_history(sp, proposed))
            push!(proposed, Int(only(Array(st.row))))
        end
        copyto!(view(sp.drafts, i:i), st.row)
    end
    rollback!(st, 0)
    return isnothing(sp.rejection) ? Int.(Array(sp.drafts)[1:n]) : proposed
end
