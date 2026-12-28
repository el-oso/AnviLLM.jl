# An `NCBlock` (src/hcstatic.jl) with the blocks of nemochonk: a layer's mixer is a
# `HouseholderDeltaNet` (src/householder_dn.jl) or an `IndexedAttention` (src/token_indexer.jl), its FFN a
# `ReluSqFFN` or a `LatentMoE` (src/latent_moe.jl). The block's state is its mixer's. The scratch of the
# mixer and of the FFN, named as their `buffers` do, are part of the block's own.

# --- One position ----------------------------------------------------------------------------

nc_state(d::Union{HouseholderDeltaNet, IndexedAttention}, nctx, cache, to_device, chunk) = state_for(d, nctx, cache, to_device, chunk)

nc_buffers(d::HouseholderDeltaNet, state, tokens) = hdn_buffers(d; tokens)
nc_buffers(ia::IndexedAttention, s::IndexedState, tokens) = buffers(ia, s; tokens)
nc_buffers(f::Union{ReluSqFFN, LatentMoE}, ::Nothing, tokens) = buffers(f, nothing; tokens)

nc_mixer!(u, d::HouseholderDeltaNet, r, h, st, m, pos) = householder_mix!(u, d, r, h, 1; work = st.buf)
nc_mixer!(u, ia::IndexedAttention, s, h, st, m, pos) = indexed_attention!(u, ia, s, h, st.pos, pos, 1; work = st.buf)

nc_ffn!(u, f::ReluSqFFN, h, shortcut, st, m) =
    relusq_ffn!(u, f, h, view(st.buf.lm_sact, 1:(f.up.M)), (y, w, x) -> matvec!(y, w, x, m.ids0))
function nc_ffn!(u, f::LatentMoE, h, shortcut, st, m)
    isnothing(shortcut) && throw(ArgumentError("a LatentMoE reads the layer's moe_read: the block has none"))
    latent_moe!(u, f, h, shortcut, st.x, st.buf, m.eps, m.ids0, 1, (y, w, x) -> matvec!(y, w, x, m.ids0))
    if !isnothing(f.counts[])
        isnothing(st.graphs) || throw(ArgumentError(COUNTING_NEEDS_NO_GRAPHS))
        tally_experts!(f, view(st.buf.lm_ids, 1:(f.k)))
    end
    return u
end

# --- A chunk ---------------------------------------------------------------------------------
# The layer runs on the chunk's `T` positions at once, as `middle!` does on one: the streams of every position are
# in `pre.x` (`streams * n` values each), and the reads and writes take a column per position.

chunk_rows(::NCBlock) = 0
chunk_att(::NCBlock) = 0
chunk_experts(b::NCBlock) = nc_experts(b.ffn)
nc_experts(::Any) = (0, 0)
nc_experts(moe::LatentMoE) = (moe.router.M, moe.k)

# The `(weight, columns, parts)` of the products of a chunk of `chunk` positions that `matmul!` runs; the router's take
# two parts whatever the state's: they choose the experts.
nc_products(::Nothing, chunk, parts) = ()
nc_products(f::ReluSqFFN, chunk, parts) = ((f.up, chunk, parts), (f.down, chunk, parts))
nc_products(moe::LatentMoE, chunk, parts) = (
    (moe.router, chunk, 2), (moe.latent_down, chunk, parts), (moe.latent_up, chunk, parts),
    (moe.up_exps, moe.k * chunk, parts), (moe.down_exps, moe.k * chunk, parts), nc_products(moe.shared, chunk, parts)...,
)
# The weights of a mixer's chunk projections, which go through `chunk_matmul!`.
mixer_weights(a::Attention) = (a.proj..., a.wo)
mixer_weights(d::HouseholderDeltaNet) = (d.wq, d.wk, d.wv, d.wgate, d.walpha, d.wbeta, d.wo)
mixer_weights(ia::IndexedAttention) = (mixer_weights(ia.attn)..., ia.idx.wq_b, ia.idx.proj, ia.idx.wk)
mixer_weights(_) = ()
# The `packed` length the products `ws` (`(weight, columns, parts)` each) need.
products_packed(ws) = maximum(((w, cols, p),) -> matmul_scratch_length(w.fmt, w.K, cols; parts = p), ws; init = 0)
chunk_packed(b::NCBlock, chunk, parts) = products_packed((nc_products(b.ffn, chunk, parts)..., map(w -> (w, chunk, parts), mixer_weights(b.mixer))...))
few_weights(b::NCBlock) = (nc_few_weights(b.ffn)..., mixer_weights(b.mixer)...)
nc_few_weights(::Nothing) = ()
nc_few_weights(f::ReluSqFFN) = (f.up, f.down)
nc_few_weights(moe::LatentMoE) = (moe.router, moe.latent_down, moe.latent_up, nc_few_weights(moe.shared)...)

nc_chunk_buffers(d::HouseholderDeltaNet, chunk, nctx) = hdn_buffers(d; tokens = chunk)
nc_chunk_buffers(ia::IndexedAttention, chunk, nctx) = indexed_buffers(ia, nctx; tokens = chunk)
nc_chunk_buffers(f::Union{ReluSqFFN, LatentMoE}, chunk, nctx) = buffers(f, nothing; tokens = chunk)
nc_chunk_buffers(::Nothing, chunk, nctx) = (;)
nc_chunk_buffers(b, chunk, nctx) = throw(ArgumentError(lazy"prompt chunks are not implemented for a layer with a $(nameof(typeof(b)))"))

function chunk_buffers(b::NCBlock, chunk, nctx)
    n = nc_width(b)
    own = isnothing(b.moe_read) ? (nc_h = n * chunk, nc_u = n * chunk) : (nc_h = n * chunk, nc_u = n * chunk, nc_shortcut = n * chunk)
    return merge_buffers(merge_buffers(own, nc_chunk_buffers(b.mixer, chunk, nctx)), nc_chunk_buffers(b.ffn, chunk, nctx))
end

chunk_head!(::PrefillBuffers, ::NCBlock, T) = nothing
chunk_first_input!(st, m, ::Sublayer{<:NCBlock}, T) = nothing

# `trail` is always on: a chunk of one position still leaves the state it started from in slot 0 of an enabled trail.
nc_chunk_mixer!(u, d::HouseholderDeltaNet, r, h, st, m, p, T) = householder_mix!(u, d, r, h, T; trail = true, work = st.pre.buf, st.pre)
nc_chunk_mixer!(u, ia::IndexedAttention, s, h, st, m, p, T) = indexed_attention!(u, ia, s, h, view(st.pre.pos, 1:T), p, T; work = st.pre.buf, st.pre)

nc_chunk_ffn!(u, f::ReluSqFFN, h, shortcut, st, m, T) =
    relusq_ffn!(u, f, h, view(st.pre.buf.lm_sact, 1:(f.up.M * T)), (y, w, x) -> chunk_matmul!(st.pre, y, w, x, T))
function nc_chunk_ffn!(u, f::LatentMoE, h, shortcut, st, m, T)
    isnothing(shortcut) && throw(ArgumentError("a LatentMoE reads the layer's moe_read: the block has none"))
    isnothing(f.counts[]) || isnothing(st.graphs) || throw(ArgumentError(COUNTING_NEEDS_NO_GRAPHS))
    return chunk_latent_moe!(u, f, h, shortcut, st, m, T)
end

function chunk_middle!(b::NCBlock, state, st, m, p, T)
    pre = st.pre
    n = nc_width(b)
    S = nstreams(b.attn_read)
    n == m.nembd && S == m.streams ||
        throw(DimensionMismatch(lazy"the block has $S streams of $n values; the model has $(m.streams) of $(m.nembd)"))
    x = view(pre.x, 1:(S * n * T))
    h = view(pre.buf.nc_h, 1:(n * T))
    u = view(pre.buf.nc_u, 1:(n * T))
    read!(h, b.attn_read, x, n; tokens = T)
    shortcut = nothing
    if !isnothing(b.moe_read)
        shortcut = view(pre.buf.nc_shortcut, 1:(n * T))
        read!(shortcut, b.moe_read, x, n; tokens = T)
    end
    nc_chunk_mixer!(u, b.mixer, state, h, st, m, p, T)
    write!(x, b.attn_write, u, n; tokens = T)
    isnothing(b.ffn) && return nothing
    read!(h, b.ffn_read, x, n; tokens = T)
    nc_chunk_ffn!(u, b.ffn, h, shortcut, st, m, T)
    write!(x, b.ffn_write, u, n; tokens = T)
    return nothing
end

# The layers write the streams themselves: all that is left of the junction is the output head's read.
chunk_head_read!(st, m, ::Sublayer, T) = nothing
function chunk_head_read!(st, m, nxt::OutputHead, T)
    pre = st.pre
    n = m.nembd
    read!(view(pre.h, 1:(n * T)), nxt.pre, view(pre.x, 1:(m.streams * n * T)), n; tokens = T)
    return nothing
end

function chunk_junction!(st, m, s::Sublayer{<:NCBlock}, a, nxt, T, head)
    chunk_head_read!(st, m, nxt, T)
    chunk_next!(st, m, nxt, T, head)
    return nothing
end

# The streams of every position start as its embedding.
chunk_embedding(st, m::Model{<:Any, <:Any, <:OutputHead{<:Any, <:HCHead}}, T) = view(st.pre.o, 1:(m.nembd * T))

function chunk_embed!(st, m::Model{<:Any, <:Any, <:OutputHead{<:Any, <:HCHead}}, T)
    pre = st.pre
    n = m.nembd
    o = view(pre.o, 1:(n * T))
    embed_launch!(m.embed, o, view(pre.rows, 1:T), n)
    m.embed_norm && rmsnorm!(o, o, nothing, m.eps, n)
    o .*= m.embed_scale
    hc_spread_kernel!(get_backend(o), 256)(pre.x, o, n, m.streams; ndrange = m.streams * n * T)
    return nothing
end

# The products `mm!(y, w, x)` of the chunk's `T` columns.
chunk_products(pre, T) = (y, w, x) -> chunk_matmul!(pre, y, w, x, T)

# The latent mixture of experts over the chunk into `out`: the chunk's positions routed together, their assignments
# grouped by expert (`expert_slots!`) and multiplied per expert (`matmul_experts!`); for at most `COLS_MAX` positions,
# `latent_moe!` over all of them, and without the tile multiplies `latent_moe!` one position at a time.
function chunk_latent_moe!(out, moe::LatentMoE, h, shortcut, st, m, T)
    pre = st.pre
    b = pre.buf
    E, n, d, F, k = moe.router.M, moe.router.K, latent_size(moe), moe.up_exps.M, moe.k
    if T > COLS_MAX && !mma_products(get_backend(out)) && !isnothing(moe.offload)
        throw(ArgumentError("prompt chunks of more than $COLS_MAX positions with offloaded experts need the tile multiplies"))
    end
    if T <= COLS_MAX || !mma_products(get_backend(out))
        if T <= COLS_MAX
            latent_moe!(out, moe, h, shortcut, pre.x, b, m.eps, m.ids0, T, chunk_products(pre, T))
            tally_positions!(moe, b.lm_ids, T)
            return out
        end
        for t in 0:(T - 1)
            col = (t * n + 1):((t + 1) * n)
            latent_moe!(view(out, col), moe, view(h, col), view(shortcut, col), nothing, b, m.eps, m.ids0, 1, (y, w, x) -> matvec!(y, w, x, m.ids0))
            tally_experts!(moe, view(b.lm_ids, 1:k))
        end
        return out
    end
    S = k * T
    logits = view(b.lm_logits, 1:(E * T))
    matmul!(logits, moe.router.data, shortcut, moe.router.fmt, n, E; parts = 2, packed = pre.packed)
    ids = view(b.lm_ids, 1:S)
    rw = view(b.lm_rw, 1:S)
    route_sigmoid_topk!(ids, rw, logits, moe.bias, moe.scale; n = E)
    tally_positions!(moe, ids, T)
    isnothing(moe.offload) || start_break!(moe.offload, (; ids = b.lm_ids, e2s = b.lm_e2s), T)
    latent = view(b.lm_latent, 1:(d * T))
    chunk_matmul!(pre, latent, moe.latent_down, shortcut, T)
    shared = view(b.lm_shared, 1:(n * T))
    relusq_ffn!(shared, moe.shared, h, view(b.lm_sact, 1:(moe.shared.up.M * T)), (y, w, x) -> chunk_matmul!(pre, y, w, x, T))
    isnothing(moe.offload) || finish_break!(moe.offload, (; ids = b.lm_ids, e2s = b.lm_e2s), T)
    slots = expert_slots!(pre.slots, ids, E, k, T)
    isnothing(moe.offload) || remap_tiles!(slots, b.lm_e2s)
    act = view(b.lm_act, 1:(F * S))
    matmul_experts!(act, moe.up_exps.data, latent, moe.up_exps.fmt, d, F, slots; gather = true, pre.parts, pre.packed)
    act .= relusq_clamp.(act)
    ys = view(b.lm_stage, 1:(d * S))
    matmul_experts!(ys, moe.down_exps.data, act, moe.down_exps.fmt, F, d, slots; pre.parts, pre.packed)
    acc = view(b.lm_acc, 1:(d * T))
    moe_combine!(acc, ys, rw, slots, d)
    rmsnorm!(acc, acc, moe.routed_norm, m.eps, d)
    chunk_matmul!(pre, out, moe.latent_up, acc, T)
    out .+= shared
    return out
end
