# Speculative decoding with a model's own next-token-prediction block (qwen35's
# `nextn_predict_layers`): the block reads a token and the target's normalized output at the
# position before it, and predicts the token after. Drafts come from running it on the last
# token and chaining on its own output; the target checks them in one chunk pass.

"""
    DraftHead(model, enorm, hnorm, eh, vocab = nothing)

A next-token-prediction block: `model` holds its one layer, its token embedding and its output
head; for a token `t` at position `p` and the target's normalized output `h` at `p - 1`, the
residual stream entering the layer is `eh * [rmsnorm(embed(t)) .* enorm; rmsnorm(h) .* hnorm]`
(`eh` takes `2n` values). The layer's output through the head gives the logits for position
`p + 1`; its normalized output is the `h` of the next draft. With `vocab`, a device vector of
sorted 0-based token ids, the output head holds only those tokens' rows, one per id in that
order, and the head scores no other token. Built by [`load_draft_head`](@ref), which records in `owned` the
device arrays it allocated for the head: [`release!`](@ref) frees those and nothing the head shares with its target.
A head built by hand has `owned = nothing`, and `release!` frees every array reachable from it.
"""
struct DraftHead{M <: Model, V, E <: QWeight, I}
    model::M
    enorm::V
    hnorm::V
    eh::E
    vocab::I
    owned::Union{Nothing, Vector{Any}}
end
DraftHead(model, enorm, hnorm, eh, vocab = nothing) = DraftHead(model, enorm, hnorm, eh, vocab, nothing)

"""
    load_draft_head(f::GGUFForge.GGUFFile, to_device, target = nothing; shared = false, vocab = nothing, rope = RopeScaling(), rope_md = nothing) -> DraftHead

The next-token-prediction block in `f` (for qwen35, a separate file holding block
`block_count - 1`), its weights on the device. The embedding and output weights come from `f`
when it has them, else from the `Model` `target`; with `shared` (`f` is the file `target` was
loaded from), always from `target`, so they are on the device once. With `vocab`, a
collection of 0-based token ids ([`read_draft_vocab`](@ref)), the head's output weight is only
those tokens' rows, copied from the output weight it would otherwise use, in that weight's
format: the head then proposes only those tokens. The head's own experts (a mixture-of-experts
architecture) are always on the device, whether or not `target`'s are offloaded, except for nemochonk: the experts of its head are
a layer of `target`'s offload, which `target` reserves with `load_model(...; expert_mtp = true)` (a head of an offloaded
`target` loaded without it is an `ArgumentError`). The head's tensors must fit in the free device memory; if not, nothing is uploaded
and an `ErrorException` says how much it needs.
Throws `ArgumentError` for an architecture
without a `draft_recipe`, a file without such a block, the file without the weights `target`
should supply when none is given, and a `vocab` that is empty, repeats an id or holds one
outside the vocabulary.
"""
function load_draft_head(f::GGUFForge.GGUFFile, to_device, target = nothing; shared::Bool = false, vocab = nothing, rope::RopeScaling = NO_ROPE_SCALING, rope_md = nothing)
    shared && isnothing(target) && throw(ArgumentError("shared = true needs the target model"))
    arch = get(f.metadata, "general.architecture", nothing)
    arch isa AbstractString || throw(ArgumentError(lazy"the GGUF has no general.architecture: $(repr(arch))"))
    ids = isnothing(vocab) ? nothing : sort!(Int32.(collect(vocab)))
    if !isnothing(ids)
        isempty(ids) && throw(ArgumentError("the draft vocabulary is empty"))
        allunique(ids) || throw(ArgumentError("the draft vocabulary repeats a token id"))
    end
    backend = get_backend(to_device(UInt8[]))
    settle_frees!(backend)
    nall = get(f.metadata, "$arch.block_count", nothing)
    # A file may hold the trunk too: only its last block is the head's, and its embedding and output unless `target` supplies them.
    own = if isnothing(nall)
        Returns(true)
    else
        name -> (m = match(r"^blk\.(\d+)\.", name); isnothing(m) ? !shared : parse(Int, m[1]) == Int(nall) - 1)
    end
    nheads = head_layer_count(target)
    check_fits(
        f, backend; select = own, what = "the draft head's tensors",
        expert_bytes = draft_experts_in_store(Val(Symbol(arch)), target) ? (; lru = 0, static = 0, spare = 0) : nothing,
    )
    loader = WeightLoader(to_device; rope, rope_md)
    try
        h = draft_recipe(Val(Symbol(arch)), f, loader, target, shared, ids)
        return DraftHead(h.model, h.enorm, h.hnorm, h.eh, h.vocab, loader.allocated)
    catch
        # What the recipe allocated before it failed. Arrays shared with `target` are not the loader's.
        foreach(free_arrays!, loader.allocated)
        drop_head_layers!(target, nheads)
        rethrow()
    end
end

draft_recipe(::Val{A}, f, to_device, target, shared, vocab) where {A} = throw(ArgumentError(lazy"no draft head recipe for architecture $A"))

# The number of draft-head layers in `target`'s expert offload, and dropping those after the first `n` (a head that failed to load).
head_layer_count(target) = 0
head_layer_count(target::Model) = isnothing(target.offload) ? 0 : length(target.offload.heads)
drop_head_layers!(target, n) = nothing
function drop_head_layers!(target::Model, n)
    isnothing(target.offload) || resize!(target.offload.heads, n)
    return nothing
end

# Whether the head's routed experts are a layer of `target`'s expert offload, and so take no device memory of their own.
draft_experts_in_store(::Val, target) = false

# Whether the expert store can serve the head's experts of architecture `A` (`load_model`'s `expert_mtp`).
store_serves_head(::Val) = false

"""
    mtp_device_bytes(f, backend; nmax, nctx, chunk, cache_k, cache_v, npred, vocab = nothing) -> (; weights, vocab, buffers, trail, state)

The device bytes on `backend` that a draft head of `f`, its experts served by the store, takes beside its target's: the
head's own tensors (`weights`) and, for a draft `vocab`, its copy of those rows of the output weight and their ids
(`vocab`), the buffers of a
[`Speculator`](@ref) of up to `nmax` drafts per cycle and the trail of `nmax + 1` copies of the target's recurrent states
(what `check_speculator_fits` counts), and the head's [`DraftState`](@ref) of `nctx` positions with prompt chunks of
`chunk`, caches in `cache_k` and `cache_v`, beside an offload whose layers predict `npred` experts (`state`). Allocations a
first run makes (compiled kernels, the runtime's own) are not known before it and are not included.
"""
mtp_device_bytes(f::GGUFForge.GGUFFile, backend; nmax::Integer, nctx::Integer, chunk::Integer, cache_k::KVFormat, cache_v::KVFormat, npred::Integer, vocab = nothing) =
    mtp_device_bytes(Val(Symbol(get(f.metadata, "general.architecture", ""))), f, backend; nmax = Int(nmax), nctx = Int(nctx), chunk = Int(chunk), cache_k, cache_v, npred = Int(npred), vocab)::@NamedTuple{weights::Int, vocab::Int, buffers::Int, trail::Int, state::Int}
mtp_device_bytes(::Val{A}, f, backend; kwargs...) where {A} = throw(ArgumentError(lazy"no estimate of the draft head's device memory for architecture $A"))
"""
    mtp_in_store(f) -> Bool

Whether the head of the file `f` has its experts in its target's expert offload when that has one: `load_model` reserves the
layer for it with `expert_mtp = true`.
"""
mtp_in_store(f::GGUFForge.GGUFFile) = store_serves_head(Val(Symbol(get(f.metadata, "general.architecture", ""))))

"""
    read_draft_vocab(path) -> Vector{Int32}

The token ids in the text file `path`, one decimal 0-based id per line (blank lines are
skipped): a vocabulary for [`load_draft_head`](@ref).
"""
read_draft_vocab(path::AbstractString) = Int32[parse(Int32, l) for l in eachline(path) if !isempty(strip(l))]

# Rows `ids` (sorted, 0-based) of an `M`-row output weight as a weight of their own, on the
# device: of tensor `name` of `f`, or of the device weight `w`.
function output_rows(f::GGUFForge.GGUFFile, name::AbstractString, ids, to_device)
    raw, _, fmt, K, M = tensor_layout(f, name)
    check_vocab(ids, M)
    check_bf16_product(raw, fmt, name, to_device)
    return QWeight(upload(to_device, weight_eltype(fmt), row_pieces(raw, M, ids)), fmt, K, length(ids))
end
function output_rows(w::QWeight, ids, to_device)
    check_vocab(ids, w.M)
    raw = reinterpret(UInt8, Array(w.data))
    return QWeight(upload(to_device, eltype(w.data), row_pieces(raw, w.M, ids)), w.fmt, w.K, length(ids))
end
check_vocab(ids, M) = 0 <= first(ids) && last(ids) < M || throw(ArgumentError(lazy"draft vocabulary ids $(first(ids)):$(last(ids)) outside the vocabulary 0:$(M - 1)"))

# Always throws (`Union{}`), which StrictMode reports as not concrete (el-oso/StrictMode.jl#36).
@strict_exempt :typestable from_target(::Nothing, field::Symbol) = throw(ArgumentError(lazy"the file has no $field of its own and no target model was given"))
from_target(target::Model, field::Symbol) = getfield(target, field)

"""
    DraftState(head::DraftHead, to_device; nctx = 4096, cache_k = F16Format(), cache_v = F16Format(), chunk = 64)

The draft head's sequence state: its layer's key/value cache for positions `0:nctx-1` and the
buffers for `chunk` rows at once ([`draft_rows!`](@ref)) or one ([`draft_step!`](@ref)).
`logits` holds the logits of the head's last run over the whole vocabulary: `st.logits` itself,
or for a head with a `vocab`, a vector whose entries outside it stay `-Inf`.
"""
struct DraftState{S <: ModelState, V, P}
    st::S
    logits::V
    emb::V
    en::V
    hn::V
    cat::V
    hs::V
    packed::P
    chunk::Int
end

function DraftState(
        head::DraftHead, to_device; nctx::Integer = 4096, cache_k::KVFormat = F16Format(),
        cache_v::KVFormat = F16Format(), chunk::Integer = 64,
    )
    # `Float16` products: the draft's logits decide what the target accepts.
    st = ModelState(head.model, to_device; nctx, cache_k, cache_v, chunk, graphs = false, prefill_int8 = false)
    try
        chunk = st.pre.chunk    # the state's chunk, capped on a backend without `has_chunk_matmul`
        return freeing_on_error(to_device) do td
            count_device_memory!(td)
            n = head.model.nembd
            S = head.model.streams
            z(len) = td(zeros(Float32, len))
            packed = td(zeros(Float16, matmul_scratch_length(head.eh.fmt, head.eh.K, S * chunk; parts = st.pre.parts)))
            logits = isnothing(head.vocab) ? st.logits : td(fill(-Inf32, head.model.embed.M))
            return DraftState(st, logits, z(n * chunk), z(n * chunk), z(S * n * chunk), z(2n * S * chunk), z(S * n * chunk), packed, Int(chunk))
        end
    catch
        release!(st)
        rethrow()
    end
end

"""
    release!(head::DraftHead) -> nothing

Frees the device memory of the head's weights now. What it shares with its target model (the embedding, the output head, the
slots of the experts in the target's offload) stays the target's, which the head does not outlive. A head whose experts are a layer of its target's offload gives the layer up, so
another head can be loaded.
"""
function release!(head::DraftHead)
    if !isnothing(head.owned)
        foreach(free_arrays!, head.owned)
        foreach(b -> b.offload isa ExpertLayer && filter!(!=(b.offload), b.offload.off.heads), moe_blocks(head.model))
        settle_frees!(get_backend(head.eh.data))
        return nothing
    end
    seen = IdSet{Any}()
    # The slots of the head's experts belong to the target's offload, which frees them with the target.
    for b in moe_blocks(head.model)
        b.offload isa ExpertLayer || continue
        push!(seen, b.offload.pool.gu, b.offload.pool.down)
        filter!(!=(b.offload), b.offload.off.heads)
    end
    free_reachable!(head, seen)
    settle_frees!(get_backend(head.eh.data))
    return nothing
end

function release!(ds::DraftState)
    release!(ds.st)
    ds.logits === ds.st.logits || free_arrays!(ds.logits)
    foreach(free_arrays!, (ds.emb, ds.en, ds.hn, ds.cat, ds.hs, ds.packed))
    return nothing
end

# The width of the hidden state a draft head reads at each position: the target's normalized
# output for a model with one residual stream or whose output head reads its streams itself
# (`HCHead`), else the residual streams after the last layer, before the output mixer.
reads_streams(m::Model) = m.streams > 1 && !(m.output.pre isa HCHead)
hidden_width(m::Model) = reads_streams(m) ? m.streams * m.nembd : m.nembd

# The hidden states of the `T` positions of the latest chunk `st` ran (`pre.x` holds the streams
# after the last layer, `pre.h` the normalized output), and of its latest step.
chunk_hidden(st::ModelState, m::Model, T::Integer) = reads_streams(m) ? view(st.pre.x, 1:(hidden_width(m) * T)) : view(st.pre.h, 1:(m.nembd * T))
step_hidden(st::ModelState, m::Model) = reads_streams(m) ? view(st.x, 1:hidden_width(m)) : view(st.h, 1:m.nembd)

# The residual streams entering the head's layer for tokens `rows` (device ids) and the hidden
# states `h` before them (`hidden_width` values per token), into `x`: each stream is `eh` on the
# token's normalized embedding and that stream's normalized hidden state. `matmul(y, w, x, c)` is
# the product of `w` with `c` columns of `x`.
function draft_input!(matmul, x, ds::DraftState, head::DraftHead, rows, h, T)
    m = head.model
    n = m.nembd
    S = m.streams
    emb = view(ds.emb, 1:(n * T))
    en = view(ds.en, 1:(n * T))
    hn = view(ds.hn, 1:(S * n * T))
    launch_dequant_rows!(m.embed.fmt, emb, m.embed.data, rows, n)
    rmsnorm!(en, emb, head.enorm, m.eps, n)
    if S == 1
        rmsnorm!(hn, view(h, 1:(n * T)), head.hnorm, m.eps, n)
    else
        hc_norm!(hn, view(h, 1:(S * n * T)), head.hnorm, m.eps, n)
    end
    cat = reshape(view(ds.cat, 1:(2n * S * T)), 2n, S, T)
    cat[1:n, :, :] .= reshape(en, n, 1, T)
    cat[(n + 1):(2n), :, :] .= reshape(hn, n, S, T)
    matmul(x, head.eh, view(ds.cat, 1:(2n * S * T)), S * T)
    return x
end

# The target's hidden states `h` must be on the head's device: a kernel cannot take arrays of two backends.
check_hidden_device(ds::DraftState, h) = get_backend(h) == get_backend(ds.st.x) || throw(ArgumentError("the hidden states `h` are not on the draft state's device: $(typeof(h))"))

"""
    draft_rows!(ds, head, tokens, h, pos) -> logits

Runs the head on `tokens` (a host vector of at most `ds.chunk`) at positions `pos .+ (0:length(tokens)-1)`,
adding their keys and values to its cache; `h` holds the target's hidden state before each
token, `hidden_width` values per token. Returns the last row's logits (`ds.logits`); that row's
hidden state is `last_hidden(ds, head, length(tokens))`.
"""
function draft_rows!(ds::DraftState, head::DraftHead, tokens::AbstractVector{<:Integer}, h, pos::Integer)
    st = ds.st
    pre = st.pre
    m = head.model
    T = length(tokens)
    0 < T <= ds.chunk || throw(ArgumentError(lazy"$T rows do not fit a chunk of $(ds.chunk)"))
    0 <= pos && pos + T <= st.nctx || throw(ArgumentError(lazy"positions $pos:$(pos + T - 1) outside the state's 0:$(st.nctx - 1)"))
    check_hidden_device(ds, h)
    all(t -> 0 <= t < m.embed.M, tokens) || throw(ArgumentError(lazy"tokens outside the vocabulary 0:$(m.embed.M - 1)"))
    copyto!(pre.rows, 1, Int32.(tokens), 1, T)
    draft_input!(view(pre.x, 1:(hidden_width(m) * T)), ds, head, view(pre.rows, 1:T), h, T) do y, w, x, c
        c <= COLS_MAX ? matvec_cols!(y, w, x, c) : matmul!(y, w.data, x, w.fmt, w.K, w.M; pre.parts, ds.packed)
    end
    prefill_layers!(st, m, pos, T)
    return spread_logits!(ds, head)
end

# Throws if `tensor_chunk_attention!` set the drafter's flag since it was last reset (see
# `check_chunk_overflow!`); `reset_draft_overflow!` clears it.
check_draft_overflow!(ds::DraftState) = (haskey(ds.st.pre.buf, :tc_overflow) && check_chunk_overflow!(ds.st.pre.buf.tc_overflow); nothing)
reset_draft_overflow!(ds::DraftState) = (haskey(ds.st.pre.buf, :tc_overflow) && fill!(ds.st.pre.buf.tc_overflow, 0); nothing)

last_hidden(ds::DraftState, head::DraftHead, T::Integer) = view(chunk_hidden(ds.st, head.model, T), ((T - 1) * hidden_width(head.model) + 1):(T * hidden_width(head.model)))

"""
    draft_step!(ds, head, h, pos; token = nothing) -> logits

Runs the head on one token at position `pos` with the target's (or the previous draft's)
hidden state `h` before it: `token`, or the token in `ds.st.row`, which `greedy!` sets
from the returned logits (`ds.logits`) on the device. The step's hidden state is
`step_hidden(ds.st, head.model)`.
"""
function draft_step!(ds::DraftState, head::DraftHead, h, pos::Integer; token::Union{Nothing, Integer} = nothing)
    st = ds.st
    m = head.model
    0 <= pos < st.nctx || throw(ArgumentError(lazy"position $pos outside the state's 0:$(st.nctx - 1)"))
    check_hidden_device(ds, h)
    isnothing(token) || (0 <= token < m.embed.M ? fill!(st.row, token) : throw(ArgumentError(lazy"token $token outside the vocabulary 0:$(m.embed.M - 1)")))
    fill!(st.pos, pos)
    draft_input!(st.x, ds, head, st.row, h, 1) do y, w, x, c
        isone(c) ? matvec!(y, w, x, m.ids0) : matvec_cols!(y, w, x, c)
    end
    launch_layers!(st, m, pos, no_observe)
    return spread_logits!(ds, head)
end

# `ds.logits` from the head's logits: for a head with a `vocab`, each of its tokens' entries.
function spread_logits!(ds::DraftState, head::DraftHead)
    isnothing(head.vocab) && return ds.logits
    spread_kernel!(get_backend(ds.logits), 256)(ds.logits, ds.st.logits, head.vocab; ndrange = length(head.vocab))
    return ds.logits
end

@kernel function spread_kernel!(full, logits, ids)
    i = @index(Global, Linear)
    full[ids[i] + 1] = logits[i]
end
