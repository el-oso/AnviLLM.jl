# Quantized sparse attention (QSA), as llama.cpp's `qwen4exp` builds it (`build_qsa_sel`,
# `build_attn_qsa` in `src/models/qwen4exp.cpp`, the k-pool state in `src/llama-memory-hybrid-idx.cpp`).
#
# An indexer scores blocks of `kpool` consecutive cells and a position attends to the cells of the
# `top` best blocks among the complete ones before it, and to the cells of its own incomplete
# block (the `kpool - 1` cells or fewer that end at it). Each cell's indexer key is
# `index_k_proj h`, kept as `Float16`; a complete block's key is the mean of its cells' keys,
# RMS-normalized with `index_k_norm`, with its first `rot` values rotated for the position of the
# block's first cell, kept as `Float16`. A position's query is `index_q_proj h` as `nh` heads,
# each RMS-normalized with `index_q_norm` and rotated for the position. A block's score is
# `sum over the heads of relu(q_h . key) / sqrt(dim)`, and the best `top` are taken (ties: the
# lower block number first; llama.cpp's choice between equal scores is not specified).
#
# With at most `top` complete blocks before a position every one of them is chosen, so the
# position attends to every cell up to itself: ordinary causal attention, which `QSAttention`
# computes with the dense kernels for such positions (`dense_until`).

"""
    QSAIndexer(q_proj, k_proj, q_norm, k_norm, nh, dim, kpool, top, rot, rope_base)

The indexer of a QSA layer: `q_proj` (`nh * dim` rows on the sublayer input) and `k_proj`
(`dim` rows), the norm weights of one head, the block size `kpool`, the number of blocks
chosen `top`, the rotated size `rot` of an indexer head and its rope base.
"""
struct QSAIndexer{Q <: QWeight, K <: QWeight, V}
    q_proj::Q
    k_proj::K
    q_norm::V
    k_norm::V
    nh::Int
    dim::Int
    kpool::Int
    top::Int
    rot::Int
    rope_base::Float32
end

# The positions below this one are attended densely.
dense_until(i::QSAIndexer) = i.kpool * (i.top + 1) - 1
# The cells one position attends to, at most.
qsa_slots(i::QSAIndexer) = i.kpool * i.top + i.kpool - 1
# The most blocks the cache of `nctx` positions can hold complete, plus one.
qsa_pools(i::QSAIndexer, nctx) = nctx ÷ i.kpool + 1

"""
    QSAttention(attn, indexer)

An [`Attention`](@ref) block whose positions past `dense_until(indexer)` attend as QSA says.
Its state is a [`QSAState`](@ref); the caches must hold every position (`nctx` slots).
"""
struct QSAttention{A <: Attention, I <: QSAIndexer}
    attn::A
    idx::I
end

"""
    QSAState(kv, ik, pk)

A QSA layer's per-sequence state: the key/value cache `kv`, and the indexer's keys `ik` (`dim`
values per position) and block keys `pk` (`dim` values per block), both rows of the key cache's format (`BlockRows` for
a block format).
"""
struct QSAState{C <: KVCache, F}
    kv::C
    ik::F
    pk::F
end

free_arrays!(s::QSAState) = (free_arrays!(s.kv); free_arrays!(s.ik); free_arrays!(s.pk))
# Like a cache that holds every position, the state is not part of a snapshot: rerunning the
# sequence from the snapshot's position rewrites it.
saved_state(::QSAState, nctx) = nothing
transfer_state!(::QSAState, ::Nothing) = nothing
transfer_state!(::Nothing, ::QSAState) = nothing

spec(q::QSAttention) = spec(q.attn)
head(q::QSAttention) = head(q.attn)
tail_weight(q::QSAttention) = tail_weight(q.attn)
middle_name(q::QSAttention) = middle_name(q.attn)
residual_name(q::QSAttention) = residual_name(q.attn)
attention_specs(q::QSAttention) = attention_specs(q.attn)

function state_for(q::QSAttention, nctx::Int, cache, to_device, chunk::Int = 1)
    i = q.idx
    kv = state_for(q.attn, nctx, cache, to_device, chunk)
    kv.nslots == nctx || throw(ArgumentError("a QSA layer keeps every position"))
    return QSAState(kv, kv_array(to_device, cache.k, i.dim, nctx), kv_array(to_device, cache.k, i.dim, qsa_pools(i, nctx)))
end

# Grids of the sparse path follow the number of blocks, in steps of `QSA_STEP`; below `dense_until` all is dense.
const QSA_STEP = 1024
struct QSAGrid
    until::Int
    kpool::Int
end
grid_keys(q::QSAttention) = (grid_keys(q.attn)..., QSAGrid(dense_until(q.idx), q.idx.kpool))
grid_key(k::QSAGrid, pos) = pos < k.until ? 0 : 1 + cld((pos + 1) ÷ k.kpool, QSA_STEP)

# The parts the cells of a token are split into, each attended by one workgroup: a few tokens have
# too few workgroups otherwise.
qsa_split(T) = T <= 4 ? 16 : 4

# The most (position, part) pairs a step of up to `T` positions has: fewer positions take more parts each.
qsa_parts(T) = max(16 * min(T, 4), 4 * T)

# Scratch of a sparse step of `T` positions in a cache of `nctx`.
function qsa_buffers(a::Attention, i::QSAIndexer, nctx, T)
    s = spec(a)
    return (
        idx_k = i.dim * T, idx_q = i.nh * i.dim * T, idx_qn = i.nh * i.dim * T, idx_pool = i.dim * (cld(T, i.kpool) + 1),
        idx_sc = qsa_pools(i, nctx) * T, idx_sel = (Int32, i.top * T),
        qsa_m = s.nh * qsa_parts(T), qsa_l = s.nh * qsa_parts(T), qsa_acc = s.nh * qsa_parts(T) * s.hd,
    )
end

buffers(q::QSAttention, s::QSAState) = merge_buffers(buffers(q.attn, s.kv), qsa_buffers(q.attn, q.idx, s.kv.nslots, 1))

# --- Kernels -----------------------------------------------------------------------------

# `accs[h] += q[h][d] * k` for each head `h` of a key/value head, and `accs[h] += p[h][i] * v`.
@inline fma_heads(accs::NTuple{G, Float32}, qs, d, k, ::Val{HD}) where {G, HD} = ntuple(h -> muladd(qs[(h - 1) * HD + d], k, accs[h]), Val(G))
@inline fma_probs(accs::NTuple{G, Float32}, sc, i, v, ::Val{CH}) where {G, CH} = ntuple(h -> muladd(sc[(h - 1) * CH + i + 1], v, accs[h]), Val(G))

# The values one thread of a store kernel writes: a block of `fmt`, or one value of a plain cache.
store_unit(::Nothing) = 1
store_unit(fmt) = block_elems(fmt)
@inline put_unit!(c, ::Nothing, o, x, xo) = (c[o + 1] = eltype(c)(x[xo + 1]))
@inline put_unit!(c, fmt, o, x, xo) = quantize_cache_block!(c, o ÷ block_elems(fmt) * block_bytes(fmt), fmt, x, xo)

# ik[position * dim + d] = the raw indexer key of token t, in the cache's format.
@kernel function qsa_store_keys_kernel!(ik, ikfmt, kraw, positions, ::Val{D}) where {D}
    i = @index(Global, Linear) - 1
    n = store_unit(ikfmt)
    t, u = divrem(i, D ÷ n)
    put_unit!(ik, ikfmt, Int(positions[t + 1]) * D + u * n, kraw, t * D + u * n)
end

# The blocks that complete within the `T` positions from `positions[1]`: the first has number
# `j0`, there are `nact` of them.
@inline qsa_new_blocks(p0, T, KP) = (j0 = cld(p0 + 1, KP) - 1; (j0, (p0 + T) ÷ KP - j0))

# scratch[b * D + d] = the mean over the cells of new block b of their raw keys.
@kernel function qsa_pool_mean_kernel!(scratch, ik, ikfmt, positions, T, ::Val{D}, ::Val{KP}) where {D, KP}
    i = @index(Global, Linear)
    b, d = divrem(i - 1, D)
    j0, nact = qsa_new_blocks(Int(positions[1]), T, KP)
    if b < nact
        j = j0 + b
        acc = 0.0f0
        for c in 0:(KP - 1)
            acc += cache_value(ik, ikfmt, (j * KP + c) * D + d + 1)
        end
        scratch[i] = acc * (1.0f0 / KP)
    end
end

# pk[j * D .+ (1:D)] = the normalized, rotated key of new block j.
@kernel function qsa_pool_key_kernel!(pk, pkfmt, scratch, w, positions, T, base, eps, ::Val{D}, ::Val{KP}, ::Val{ROT}, ::Val{WG}, ::Val{W}, backend) where {D, KP, ROT, WG, W}
    li = @index(Local, Linear)
    b = @index(Group, Linear) - 1
    hv = @localmem Float32 (D,)
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    j0, nact = qsa_new_blocks(Int(positions[1]), T, KP)
    if b < nact
        j = j0 + b
        cache_head!(pk, pkfmt, j, scratch, b * D, w, true, true, 1.0f0, nothing, j * KP, base, eps, hv, buf, part, li, Val(D), Val(ROT), Val(WG), Val(W), backend)
    end
end

# qn[(t * NH + h) * D .+ (1:D)] = head h of token t's query, normalized and rotated.
@kernel function qsa_query_kernel!(qn, qraw, w, positions, base, eps, ::Val{NH}, ::Val{D}, ::Val{ROT}, ::Val{WG}, ::Val{W}, backend) where {NH, D, ROT, WG, W}
    li = @index(Local, Linear)
    g = @index(Group, Linear) - 1
    hv = @localmem Float32 (D,)
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    pos = Int(positions[g ÷ NH + 1])
    norm_rope_head!(qn, g * D, qraw, g * D, w, true, true, 1.0f0, 1.0f0, nothing, pos, base, eps, hv, buf, part, li, Val(D), Val(ROT), Val(WG), Val(W), backend)
end

# scores[t * LD + j] = sum over heads of relu(q . pk[j]) * scale, for the blocks j below `NJ` that are
# complete before token t. A workgroup takes `WG` blocks of one token; each thread reads its block's key once.
@kernel function qsa_score_kernel!(scores, qn, pk, pkfmt, positions, scale, LD, NJ, ::Val{NH}, ::Val{D}, ::Val{KP}, ::Val{WG}) where {NH, D, KP, WG}
    li = @index(Local, Linear)
    gi = @index(Group, Linear) - 1
    t, tile = divrem(gi, cld(NJ, WG))
    qs = @localmem Float32 (NH * D,)
    for i in li:WG:(NH * D)
        qs[i] = qn[t * NH * D + i]
    end
    @synchronize
    j = tile * WG + li - 1
    nv = (Int(positions[t + 1]) + 1) ÷ KP
    if j < nv && j < NJ
        accs = ntuple(_ -> 0.0f0, Val(NH))
        for d in 1:D
            accs = fma_heads(accs, qs, d, cache_value(pk, pkfmt, j * D + d), Val(D))
        end
        s = 0.0f0
        for h in 1:NH
            s += max(accs[h], 0.0f0) * scale
        end
        scores[t * LD + j + 1] = s
    end
end

# sel[t * TOP .+ (1:min(nv, TOP))] = the blocks token t attends to among the `nv` complete ones: all of
# them, or the `TOP` best by score, the lower block number first among equal scores.
@kernel function qsa_select_kernel!(sel, scores, positions, LD, ::Val{KP}, ::Val{TOP}, ::Val{WG}, ::Val{W}, backend) where {KP, TOP, WG, W}
    li = @index(Local, Linear)
    t = @index(Group, Linear) - 1
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    pg = @localmem Int32 (WG + 1,)
    pe = @localmem Int32 (WG + 1,)
    nv = (Int(positions[t + 1]) + 1) ÷ KP
    base = t * LD
    if nv <= TOP
        for j in (li - 1):WG:(nv - 1)
            sel[t * TOP + j + 1] = Int32(j)
        end
    else
        # The TOP-th largest score: scores are not negative, so their bit patterns order like the values.
        lo = UInt32(0)
        hi = UInt32(0x7f800000)
        while hi - lo > UInt32(1)
            mid = lo + (hi - lo) ÷ UInt32(2)
            c = 0.0f0
            for j in (li - 1):WG:(nv - 1)
                reinterpret(UInt32, scores[base + j + 1]) >= mid && (c += 1.0f0)
            end
            if group_sum!(buf, part, li, c, Val(WG), Val(W), backend) >= TOP
                lo = mid
            else
                hi = mid
            end
        end
        csz = cld(nv, WG)
        j0 = (li - 1) * csz
        j1 = min(j0 + csz, nv)
        ngt = Int32(0)
        neq = Int32(0)
        for j in j0:(j1 - 1)
            b = reinterpret(UInt32, scores[base + j + 1])
            ngt += b > lo
            neq += b == lo
        end
        pg[li] = ngt
        pe[li] = neq
        @synchronize
        if li == 1
            a = Int32(0)
            e = Int32(0)
            for l in 1:WG
                x = pg[l]
                y = pe[l]
                pg[l] = a
                pe[l] = e
                a += x
                e += y
            end
            pg[WG + 1] = a
        end
        @synchronize
        total_gt = pg[WG + 1]
        quota = Int32(TOP) - total_gt
        ig = pg[li]
        ie = pe[li]
        for j in j0:(j1 - 1)
            b = reinterpret(UInt32, scores[base + j + 1])
            if b > lo
                sel[t * TOP + ig + 1] = Int32(j)
                ig += Int32(1)
            elseif b == lo
                if ie < quota
                    sel[t * TOP + total_gt + ie + 1] = Int32(j)
                end
                ie += Int32(1)
            end
        end
    end
end

# The `s`-th cell (0-based) token with position `r` attends to: those of the chosen blocks, then its
# incomplete block's.
@inline function qsa_cell(sel, t, s, cnt, nv, ::Val{KP}, ::Val{TOP}) where {KP, TOP}
    return s < KP * cnt ? Int(sel[t * TOP + s ÷ KP + 1]) * KP + s % KP : nv * KP + (s - KP * cnt)
end
@inline qsa_valid(r, ::Val{KP}, ::Val{TOP}) where {KP, TOP} = (nv = (r + 1) ÷ KP; cnt = min(nv, TOP); (nv, cnt, KP * cnt + (r + 1) % KP))

# Token `t`'s query heads of key/value head `kvh` (`G` of them) against the cells `sp * CH` on of its `nvalid`:
# for each head the part's largest score `pm`, the sum `pl` of the exponentials of the scores less it, and
# `pacc`, the values weighted by those exponentials. One workgroup per (token, kvh, part); a cell's key and
# value are read once for all `G` heads.
@kernel function qsa_attn_part_kernel!(
        pm, pl, pacc, q, kc, vc, kfmt, vfmt, sel, positions, qstride, ::Val{G}, ::Val{NKV}, ::Val{HD}, ::Val{NS}, ::Val{CH}, ::Val{SPLIT}, ::Val{KP}, ::Val{TOP}, ::Val{WG}, ::Val{W}, backend
    ) where {G, NKV, HD, NS, CH, SPLIT, KP, TOP, WG, W}
    li = @index(Local, Linear)
    gi = @index(Group, Linear) - 1
    sp = gi % SPLIT
    tk = gi ÷ SPLIT
    kvh = tk % NKV
    t = tk ÷ NKV
    NH = G * NKV
    qs = @localmem Float32 (G * HD,)
    sc = @localmem Float32 (G * CH,)
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    nv, cnt, nvalid = qsa_valid(Int(positions[t + 1]), Val(KP), Val(TOP))
    s0 = sp * CH
    nloc = clamp(nvalid - s0, 0, CH)
    for i in li:WG:(G * HD)
        h, d = divrem(i - 1, HD)
        qs[i] = q[t * qstride + (kvh * G + h) * HD + d + 1]
    end
    @synchronize
    for i in (li - 1):WG:(nloc - 1)
        pos = qsa_cell(sel, t, s0 + i, cnt, nv, Val(KP), Val(TOP))
        row = ((pos % NS) * NKV + kvh) * HD
        accs = ntuple(_ -> 0.0f0, Val(G))
        for d in 1:HD
            kv = cache_value(kc, kfmt, row + d)
            accs = fma_heads(accs, qs, d, kv, Val(HD))
        end
        for h in 1:G
            sc[(h - 1) * CH + i + 1] = accs[h]
        end
    end
    @synchronize
    for h in 1:G
        m = -Inf32
        for i in (li - 1):WG:(nloc - 1)
            m = max(m, sc[(h - 1) * CH + i + 1])
        end
        m = group_max!(buf, li, m, Val(WG))
        l = 0.0f0
        for i in (li - 1):WG:(nloc - 1)
            e = exp(sc[(h - 1) * CH + i + 1] - m)
            sc[(h - 1) * CH + i + 1] = e
            l += e
        end
        l = group_sum!(buf, part, li, l, Val(WG), Val(W), backend)
        if li == 1
            o = ((t * NH + kvh * G + h - 1) * SPLIT + sp) + 1
            pm[o] = m
            pl[o] = l
        end
    end
    for d in li:WG:HD
        accs = ntuple(_ -> 0.0f0, Val(G))
        for i in 0:(nloc - 1)
            pos = qsa_cell(sel, t, s0 + i, cnt, nv, Val(KP), Val(TOP))
            vv = cache_value(vc, vfmt, ((pos % NS) * NKV + kvh) * HD + d)
            accs = fma_probs(accs, sc, i, vv, Val(CH))
        end
        for h in 1:G
            pacc[(((t * NH + kvh * G + h - 1) * SPLIT + sp) * HD) + d] = accs[h]
        end
    end
end

# out[(t * NH + h) * HD + d] = the parts of (t, h) combined.
@kernel function qsa_attn_combine_kernel!(out, pm, pl, pacc, ::Val{HD}, ::Val{SPLIT}) where {HD, SPLIT}
    i = @index(Global, Linear)
    th, d = divrem(i - 1, HD)
    M = -Inf32
    for sp in 0:(SPLIT - 1)
        M = max(M, pm[th * SPLIT + sp + 1])
    end
    L = 0.0f0
    acc = 0.0f0
    for sp in 0:(SPLIT - 1)
        w = exp(pm[th * SPLIT + sp + 1] - M)
        L = muladd(pl[th * SPLIT + sp + 1], w, L)
        acc = muladd(pacc[(th * SPLIT + sp) * HD + d + 1], w, acc)
    end
    out[i] = acc / L
end

# --- Host side ---------------------------------------------------------------------------

# Stores the raw indexer keys `kraw` of the `T` tokens at `positions` and pools the blocks they complete.
function qsa_index_keys!(s::QSAState, i::QSAIndexer, b, kraw, positions, T, eps)
    backend = get_backend(kraw)
    D = i.dim
    qsa_store_keys_kernel!(backend, 256)(cache_data(s.ik), cache_block_format(s.ik), kraw, positions, Val(D); ndrange = T * D ÷ store_unit(cache_block_format(s.ik)))
    nbmax = cld(T, i.kpool) + 1
    qsa_pool_mean_kernel!(backend, 256)(b.idx_pool, cache_data(s.ik), cache_block_format(s.ik), positions, T, Val(D), Val(i.kpool); ndrange = nbmax * D)
    W = default_reduction_width(backend)
    qsa_pool_key_kernel!(backend, 128)(cache_data(s.pk), cache_block_format(s.pk), b.idx_pool, i.k_norm, positions, T, i.rope_base, Float32(eps), Val(D), Val(i.kpool), Val(i.rot), Val(128), Val(W), backend; ndrange = 128 * nbmax)
    return nothing
end

# Chooses the blocks each of the `T` tokens at `positions` attends to: `b.idx_sel`. `njmax` bounds the
# number of complete blocks of any of them (a multiple of `QSA_STEP` or the cache's).
function qsa_choose!(s::QSAState, i::QSAIndexer, b, qraw, positions, T, njmax, eps)
    backend = get_backend(qraw)
    D, NH = i.dim, i.nh
    W = default_reduction_width(backend)
    qsa_query_kernel!(backend, 128)(b.idx_qn, qraw, i.q_norm, positions, i.rope_base, Float32(eps), Val(NH), Val(D), Val(i.rot), Val(128), Val(W), backend; ndrange = 128 * NH * T)
    LD = cache_length(s.pk) ÷ D
    nj = min(njmax, LD)
    qsa_score_kernel!(backend, 128)(b.idx_sc, b.idx_qn, cache_data(s.pk), cache_block_format(s.pk), positions, 1.0f0 / sqrt(Float32(D)), LD, nj, Val(NH), Val(D), Val(i.kpool), Val(128); ndrange = 128 * T * cld(nj, 128))
    qsa_select_kernel!(backend, 256)(b.idx_sel, b.idx_sc, positions, LD, Val(i.kpool), Val(i.top), Val(256), Val(W), backend; ndrange = 256 * T)
    return nothing
end

# Attention of the `T` tokens at `positions` over their chosen cells: `att[(t * nh + h) * hd .+ (1:hd)]`;
# `q` holds each token's scaled query heads from `q[t * qstride + 1]`.
function qsa_attend!(att, q, qstride, s::QSAState, i::QSAIndexer, sp::AttentionSpec, b, positions, T)
    c = s.kv
    backend = get_backend(att)
    W = default_reduction_width(backend)
    NH, NKV, HD = sp.nh, sp.nkv, sp.hd
    SPLIT = qsa_split(T)
    CH = cld(qsa_slots(i), SPLIT)
    qsa_attn_part_kernel!(backend, 256)(
        b.qsa_m, b.qsa_l, b.qsa_acc, q, cache_data(c.k), cache_data(c.v), cache_block_format(c.k), cache_block_format(c.v), b.idx_sel, positions, qstride, Val(NH ÷ NKV), Val(NKV), Val(HD), Val(c.nslots), Val(CH), Val(SPLIT), Val(i.kpool), Val(i.top), Val(256), Val(W), backend;
        ndrange = 256 * T * NKV * SPLIT,
    )
    qsa_attn_combine_kernel!(backend, 256)(att, b.qsa_m, b.qsa_l, b.qsa_acc, Val(HD), Val(SPLIT); ndrange = T * NH * HD)
    return att
end

# The step's bound on complete blocks for the sparse grids: a multiple of `QSA_STEP` above the last position's.
qsa_njmax(i::QSAIndexer, last) = cld((last + 1) ÷ i.kpool, QSA_STEP) * QSA_STEP

function middle!(q::QSAttention, s::QSAState, st, m, pos)
    a, i = q.attn, q.idx
    buf = st.buf
    sp = spec(a)
    rest_projections!(buf.y, a.proj, st, m)
    h = view(st.h, 1:(first(a.proj)).K)
    kraw = view(buf.idx_k, 1:i.dim)
    matvec!(kraw, i.k_proj, h, m.ids0)
    nq = sp.hd * sp.nh
    nk = sp.hd * sp.nkv
    ko = sp.gated ? 2nq : nq
    qv = view(buf.y, 1:nq)
    kv = view(buf.y, (ko + 1):(ko + nk))
    vv = sp.values_are_keys ? kv : view(buf.y, (ko + nk + 1):(ko + 2nk))
    c = s.kv
    attn_heads!(
        qv, kv, vv, c.k, c.v, a.q_norm, a.k_norm, a.factors, st.pos, sp.rope_base, m.eps, sp.hd, sp.nh, sp.nkv;
        rot = sp.rot, vnorm = sp.vnorm, qscale = sp.scale, mscale = sp.rope_mscale,
    )
    qsa_index_keys!(s, i, buf, kraw, st.pos, 1, m.eps)
    att = view(buf.att, 1:nq)
    if pos < dense_until(i)
        attention!(att, qv, c.k, c.v, buf.scores, 0, pos, sp.hd, sp.nh, sp.nkv, c.nslots; last_from = st.pos, sp.window)
    else
        qraw = view(buf.idx_q, 1:(i.nh * i.dim))
        matvec!(qraw, i.q_proj, h, m.ids0)
        qsa_choose!(s, i, buf, qraw, st.pos, 1, qsa_njmax(i, pos), Float32(m.eps))
        qsa_attend!(att, qv, nq, s, i, sp, buf, st.pos, 1)
    end
    sp.gated && (att .*= sigmoid.(view(buf.y, (nq + 1):(2nq))))
    return att
end

qsa_of(::Any) = nothing
qsa_of(s::Sublayer) = qsa_of(s.block)
qsa_of(h::HCBlock) = qsa_of(h.inner)
qsa_of(q::QSAttention) = q

"""
    sparse_start(st::ModelState, m::Model) -> Union{Nothing, Int}

The first position at which a QSA layer of `m` attends sparsely and `st`'s caches can serve it, or
`nothing` for a model without QSA layers.
"""
function sparse_start(st::ModelState, m::Model)
    start = nothing
    for (kind, states) in zip(m.kinds, st.states), (layer, ls) in zip(kind, states), (sub, s) in zip(layer, ls)
        q = qsa_of(sub)
        isnothing(q) && continue
        s isa QSAState || return nothing
        start = min(something(start, typemax(Int)), dense_until(q.idx))
    end
    return start
end

"""
    warm_prompt!(st::ModelState, m::Model) -> st

Runs a prompt and a step past the start of sparse attention (`sparse_start`) through `st`, which compiles
the kernels of those paths, then resets the state. It does nothing for a model without QSA layers, a state
without prompt chunks or a context too short to reach them.
"""
function warm_prompt!(st::ModelState, m::Model)
    start = sparse_start(st, m)
    (isnothing(start) || isnothing(st.pre) || start + 9 >= st.nctx) && return st
    prefill!(st, m, warm_tokens(start + 8))
    forward!(st, m, Int32(0), start + 8)
    reset!(st)
    return st
end

# Token ids for warm-up runs: varied ones, so that the indexer scores differ.
warm_tokens(n::Integer) = mod.(7 .* (1:n) .+ 3, 100)
