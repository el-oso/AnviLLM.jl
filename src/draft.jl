# Speculative decoding with a model's own next-token-prediction block (qwen35's
# `nextn_predict_layers`): the block reads a token and the target's normalized output at the
# position before it, and predicts the token after. Drafts come from running it on the last
# token and chaining on its own output; the target checks them in one chunk pass.

"""
    DraftHead(model, enorm, hnorm, eh)

A next-token-prediction block: `model` holds its one layer, its token embedding and its output
head; for a token `t` at position `p` and the target's normalized output `h` at `p - 1`, the
residual stream entering the layer is `eh * [rmsnorm(embed(t)) .* enorm; rmsnorm(h) .* hnorm]`
(`eh` takes `2n` values). The layer's output through the head gives the logits for position
`p + 1`; its normalized output is the `h` of the next draft. Built by [`load_draft_head`](@ref).
"""
struct DraftHead{M <: Model, V, E <: QWeight}
    model::M
    enorm::V
    hnorm::V
    eh::E
end

"""
    load_draft_head(f::GGUFForge.GGUFFile, to_device, target = nothing; shared = false) -> DraftHead

The next-token-prediction block in `f` (for qwen35, a separate file holding block
`block_count - 1`), its weights on the device. The embedding and output weights come from `f`
when it has them, else from the `Model` `target`; with `shared` (`f` is the file `target` was
loaded from), always from `target`, so they are on the device once. Throws `ArgumentError`
for an architecture without a `draft_recipe`, a file without such a block, or a file without
the weights `target` should supply when none is given.
"""
function load_draft_head(f::GGUFForge.GGUFFile, to_device, target = nothing; shared::Bool = false)
    shared && isnothing(target) && throw(ArgumentError("shared = true needs the target model"))
    arch = get(f.metadata, "general.architecture", nothing)
    arch isa AbstractString || throw(ArgumentError(lazy"the GGUF has no general.architecture: $(repr(arch))"))
    settle_frees!(get_backend(to_device(UInt8[])))
    return draft_recipe(Val(Symbol(arch)), f, to_device, target, shared)
end

draft_recipe(::Val{A}, f, to_device, target, shared) where {A} = throw(ArgumentError(lazy"no draft head recipe for architecture $A"))

# Always throws (`Union{}`), which StrictMode reports as not concrete (el-oso/StrictMode.jl#36).
@strict_exempt :typestable from_target(::Nothing, field::Symbol) = throw(ArgumentError(lazy"the file has no $field of its own and no target model was given"))
from_target(target::Model, field::Symbol) = getfield(target, field)

"""
    DraftState(head::DraftHead, to_device; nctx = 4096, cache_k = F16Format(), cache_v = F16Format(), chunk = 64)

The draft head's sequence state: its layer's key/value cache for positions `0:nctx-1` and the
buffers for `chunk` rows at once ([`draft_rows!`](@ref)) or one ([`draft_step!`](@ref)).
"""
struct DraftState{S <: ModelState, V, P}
    st::S
    emb::V
    en::V
    hn::V
    cat::V
    hs::V
    packed::P
    chunk::Int
end

function DraftState(
        head::DraftHead, to_device; nctx::Integer = 4096, cache_k::AbstractQuantFormat = F16Format(),
        cache_v::AbstractQuantFormat = F16Format(), chunk::Integer = 64,
    )
    st = ModelState(head.model, to_device; nctx, cache_k, cache_v, chunk, graphs = false)
    n = head.model.nembd
    z(len) = to_device(zeros(Float32, len))
    packed = to_device(zeros(Float16, matmul_scratch_length(head.eh.fmt, head.eh.K, chunk; parts = st.pre.parts)))
    return DraftState(st, z(n * chunk), z(n * chunk), z(n * chunk), z(2n * chunk), z(n * chunk), packed, Int(chunk))
end

"""
    release!(head::DraftHead) -> nothing

Frees the device memory of the head's weights now, including any it took from its target
model; neither may be used afterwards.
"""
function release!(head::DraftHead)
    free_reachable!(head, IdSet{Any}())
    settle_frees!(get_backend(head.eh.data))
    return nothing
end

function release!(ds::DraftState)
    release!(ds.st)
    foreach(free_arrays!, (ds.emb, ds.en, ds.hn, ds.cat, ds.hs, ds.packed))
    return nothing
end

# The residual stream entering the head's layer for tokens `rows` (device ids) and the
# normalized target outputs `h` before them (`n` values per token), into `x`.
function draft_input!(matmul, x, ds::DraftState, head::DraftHead, rows, h, T)
    m = head.model
    n = m.nembd
    emb = view(ds.emb, 1:(n * T))
    en = view(ds.en, 1:(n * T))
    hn = view(ds.hn, 1:(n * T))
    launch_dequant_rows!(m.embed.fmt, emb, m.embed.data, rows, n)
    rmsnorm!(en, emb, head.enorm, m.eps, n)
    rmsnorm!(hn, view(h, 1:(n * T)), head.hnorm, m.eps, n)
    cat = reshape(view(ds.cat, 1:(2n * T)), 2n, T)
    cat[1:n, :] .= reshape(en, n, T)
    cat[(n + 1):(2n), :] .= reshape(hn, n, T)
    matmul(x, head.eh, view(ds.cat, 1:(2n * T)))
    return x
end

"""
    draft_rows!(ds, head, tokens, h, pos) -> logits

Runs the head on `tokens` (a host vector of at most `ds.chunk`) at positions `pos .+ (0:length(tokens)-1)`,
adding their keys and values to its cache; `h` holds the target's normalized output before each
token, `n` values per token. Returns the last row's logits (`ds.st.logits`); that row's
normalized output is `last_hidden(ds, head, length(tokens))`.
"""
function draft_rows!(ds::DraftState, head::DraftHead, tokens::AbstractVector{<:Integer}, h, pos::Integer)
    st = ds.st
    pre = st.pre
    m = head.model
    T = length(tokens)
    0 < T <= ds.chunk || throw(ArgumentError(lazy"$T rows do not fit a chunk of $(ds.chunk)"))
    0 <= pos && pos + T <= st.nctx || throw(ArgumentError(lazy"positions $pos:$(pos + T - 1) outside the state's 0:$(st.nctx - 1)"))
    all(t -> 0 <= t < m.embed.M, tokens) || throw(ArgumentError(lazy"tokens outside the vocabulary 0:$(m.embed.M - 1)"))
    copyto!(pre.rows, 1, Int32.(tokens), 1, T)
    draft_input!(view(pre.x, 1:(m.nembd * T)), ds, head, view(pre.rows, 1:T), h, T) do y, w, x
        T <= COLS_MAX ? matvec_cols!(y, w, x, T) : matmul!(y, w.data, x, w.fmt, w.K, w.M; pre.parts, ds.packed)
    end
    prefill_layers!(st, m, pos, T)
    return st.logits
end

last_hidden(ds::DraftState, head::DraftHead, T::Integer) = view(ds.st.pre.h, ((T - 1) * head.model.nembd + 1):(T * head.model.nembd))

"""
    draft_step!(ds, head, h, pos; token = nothing) -> logits

Runs the head on one token at position `pos` with the target's (or the previous draft's)
normalized output `h` before it: `token`, or the token in `ds.st.row`, which `greedy!(ds.st)`
sets from the logits on the device. The step's normalized output is `view(ds.st.h, 1:n)`.
"""
function draft_step!(ds::DraftState, head::DraftHead, h, pos::Integer; token::Union{Nothing, Integer} = nothing)
    st = ds.st
    m = head.model
    0 <= pos < st.nctx || throw(ArgumentError(lazy"position $pos outside the state's 0:$(st.nctx - 1)"))
    isnothing(token) || (0 <= token < m.embed.M ? fill!(st.row, token) : throw(ArgumentError(lazy"token $token outside the vocabulary 0:$(m.embed.M - 1)")))
    fill!(st.pos, pos)
    draft_input!(st.x, ds, head, st.row, h, 1) do y, w, x
        matvec!(y, w, x, m.ids0)
    end
    launch_layers!(st, m, pos, no_observe)
    return st.logits
end
