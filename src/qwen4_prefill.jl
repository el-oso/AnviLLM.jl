# Prompt chunks for the blocks of `qwen4exp` (src/hyperconn.jl, src/qsa.jl): a chunk of `T` positions
# holds each position's residual streams in `pre.x` (`streams * n` values per position), and the
# junctions combine and mix them over all of the chunk's positions at once.

# --- Hyper-connected blocks ---------------------------------------------------------------

chunk_rows(h::HCBlock) = chunk_rows(h.inner)
chunk_att(h::HCBlock) = chunk_att(h.inner)
chunk_experts(h::HCBlock) = chunk_experts(h.inner)
chunk_weights(h::HCBlock) = chunk_weights(h.inner)
attention_specs(h::HCBlock) = attention_specs(h.inner)
chunk_head!(pre::PrefillBuffers, h::HCBlock, T) = chunk_head!(pre, h.inner, T)
chunk_middle!(h::HCBlock, state, st, m, p, T) = chunk_middle!(h.inner, state, st, m, p, T)

mix_weights(mix::HCMix) = (mix.down, mix.up)
mix_weights(p::PLEBlock) = (p.key, p.value)
mix_weights(::Nothing) = ()
function chunk_packed(h::HCBlock, chunk, parts)
    own = (mix_weights(h.mix)..., mix_weights(h.ple)...)
    return max(chunk_packed(h.inner, chunk, parts), maximum(w -> matmul_scratch_length(w.fmt, w.K, chunk; parts), own))
end
head_packed(mix::HCMix, chunk, parts) = maximum(w -> matmul_scratch_length(w.fmt, w.K, chunk; parts), mix_weights(mix))
few_weights(h::HCBlock) = (few_weights(h.inner)..., mix_weights(h.mix)..., mix_weights(h.ple)...)
head_few_weights(mix::HCMix) = mix_weights(mix)

ple_chunk_buffers(::Nothing, chunk) = (;)
ple_chunk_buffers(p::PLEBlock, chunk) = map(n -> n * chunk, ple_buffers(p))

function chunk_buffers(h::HCBlock, chunk, nctx)
    return merge_buffers(merge_buffers(chunk_buffers(h.inner, chunk, nctx), hc_chunk_buffers(h.mix, chunk)), ple_chunk_buffers(h.ple, chunk))
end

# The streams of every position start as its embedding.
@kernel function hc_spread_kernel!(x, o, n, S)
    j = @index(Global, Linear)
    t, r = divrem(j - 1, S * n)
    x[j] = o[t * n + r % n + 1]
end

chunk_embedding(st, m::Model{<:Any, <:Any, <:OutputHead{<:Any, <:HCMix}}, T) = view(st.pre.o, 1:(m.nembd * T))

function chunk_embed!(st, m::Model{<:Any, <:Any, <:OutputHead{<:Any, <:HCMix}}, T)
    pre = st.pre
    n = m.nembd
    o = view(pre.o, 1:(n * T))
    embed_launch!(m.embed, o, view(pre.rows, 1:T), n)
    m.embed_norm && rmsnorm!(o, o, nothing, m.eps, n)
    o .*= m.embed_scale
    S = m.streams
    hc_spread_kernel!(get_backend(o), 256)(pre.x, o, n, S; ndrange = S * n * T)
    return nothing
end

# The next sublayer's input (or the output head's) for every position of the chunk, after its layer's
# per-layer embedding.
function hc_chunk_input!(st, m, nxt, T)
    pre = st.pre
    mm!(y, w, x) = chunk_matmul!(pre, y, w, x, T)
    ple = ple_of(nxt)
    isnothing(ple) || ple_core!(pre.x, pre.buf, st.aux, m.eps, ple, T, mm!; trail = isempty(st.aux.hist_trail) ? st.aux.hist : st.aux.hist_trail)
    hc_pre_core!(pre.x, pre.h, pre.buf, m.eps, hc_mix_of(nxt), T, mm!)
    return nothing
end

chunk_first_input!(st, m, s::Sublayer{<:HCBlock}, T) = hc_chunk_input!(st, m, s, T)

function chunk_junction!(st, m, s::Sublayer{<:HCBlock}, a, nxt, T, head)
    pre = st.pre
    n = m.nembd
    isnothing(a) || chunk_matmul!(pre, view(pre.o, 1:(n * T)), tail_weight(s.block), a, T)
    hc_combine_core!(pre.x, pre.o, pre.buf, s.block.mix, T)
    hc_chunk_input!(st, m, nxt, T)
    chunk_next!(st, m, nxt, T, head)
    return nothing
end

# --- QSA ----------------------------------------------------------------------------------

chunk_rows(q::QSAttention) = chunk_rows(q.attn)
chunk_att(q::QSAttention) = chunk_att(q.attn)
chunk_weights(q::QSAttention) = (chunk_weights(q.attn)..., q.idx.q_proj, q.idx.k_proj)
chunk_head!(pre::PrefillBuffers, q::QSAttention, T) = chunk_head!(pre, q.attn, T)
chunk_buffers(q::QSAttention, chunk, nctx) = merge_buffers(chunk_buffers(q.attn, chunk), qsa_buffers(q.attn, q.idx, nctx, chunk))

function chunk_middle!(q::QSAttention, s::QSAState, st, m, p, T)
    a, i = q.attn, q.idx
    pre = st.pre
    sp = spec(a)
    c = s.kv
    R = projection_rows(sp)
    chunk_rest_projections!(pre, a, T)
    kraw = view(pre.buf.idx_k, 1:(i.dim * T))
    chunk_matmul!(pre, kraw, i.k_proj, pre.h, T)
    nq = sp.hd * sp.nh
    nk = sp.hd * sp.nkv
    ko = sp.gated ? 2nq : nq
    vo = sp.values_are_keys ? ko : ko + nk
    y = view(pre.y, 1:(R * T))
    positions = view(pre.pos, 1:T)
    attn_heads!(
        y, R, 0, ko, vo, c.k, c.v, a.q_norm, a.k_norm, a.factors, positions, sp.rope_base, m.eps, sp.hd, sp.nh, sp.nkv;
        rot = sp.rot, vnorm = sp.vnorm, qscale = sp.scale, mscale = sp.rope_mscale,
    )
    qsa_index_keys!(s, i, pre.buf, kraw, positions, T, m.eps)
    att = view(pre.att, 1:(nq * T))
    if p + T - 1 < dense_until(i)
        chunk_dense_attention!(att, a, c, st, m, p, T, y, R)
    else
        qraw = view(pre.buf.idx_q, 1:(i.nh * i.dim * T))
        chunk_matmul!(pre, qraw, i.q_proj, pre.h, T)
        qsa_choose!(s, i, pre.buf, qraw, positions, T, qsa_njmax(i, p + T - 1), Float32(m.eps))
        qsa_attend!(att, y, R, s, i, sp, pre.buf, positions, T)
    end
    if sp.gated
        ar = reshape(att, nq, T)
        ar .*= sigmoid.(view(reshape(y, R, T), (nq + 1):(2nq), :))
    end
    return att
end
