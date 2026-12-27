# The `NCBlock` (src/hcstatic.jl) methods of Dory2's attention mixer: an `Attention` without rotation, window, gate or
# norms, over every earlier position, run by `projected_attention!` (src/token_indexer.jl). Its state is its
# `KVCache`, and its scratch the buffers `projected_attention!` names.

nc_state(a::Attention, nctx, cache, to_device, chunk) = state_for(a, nctx, cache, to_device, chunk)

nc_buffers(a::Attention, c::KVCache, tokens) = projected_buffers(spec(a), c.nslots; tokens)

nc_mixer!(u, a::Attention, c::KVCache, h, st, m, pos) = projected_attention!(u, a, c, h, st.pos, pos, 1; work = st.buf)

# A chunk keeps its projections and attention output in the prefill scratch; `chunk_dense_attention!` reads the
# decode scratch's `ia_scores`.
nc_chunk_buffers(a::Attention, chunk, nctx) = (ia_y = projection_rows(spec(a)) * chunk, ia_att = spec(a).hd * spec(a).nh * chunk)

function nc_chunk_mixer!(u, a::Attention, c::KVCache, h, st, m, p, T)
    pre = st.pre
    sp = spec(a)
    nq = sp.hd * sp.nh
    length(pre.buf.ia_att) >= nq * T || throw(ArgumentError(lazy"the prefill scratch holds fewer than $T tokens"))
    y = projected_heads!(pre.buf.ia_y, a, c, u, h, view(pre.pos, 1:T), p, T)
    att = chunk_dense_attention!(view(pre.buf.ia_att, 1:(nq * T)), a, c, st, m, p, T, y, projection_rows(sp); scores = st.buf.ia_scores)
    return cols_project!(u, a.wo, att, T; ldy = a.wo.M, yoff = 0)
end
