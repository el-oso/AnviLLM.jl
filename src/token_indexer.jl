# Multi-query attention with a per-token sparse-attention indexer, as llama.cpp's `nemochonk` builds it
# (`build_mqa` and `build_indexer_mask` in `src/models/nemochonk.cpp`, the `GGML_OP_LIGHTNING_INDEXER` op).
#
# The attention layer has no rotation, no q/k norm and no gate; its scores are scaled by `1 / sqrt(hd)`
# and a position attends to every cell up to itself. Each cell also holds an indexer key,
# `LayerNorm(wk x)`, stored without pooling or rotation. Once a position has more than `top` cells
# before and including it, it attends only to the `top` cells of best indexer score
#
#     sum over the heads h of relu(q_h . k_j) * w_h,
#     q = wq_b LayerNorm(x) (`heads` heads of `dim` values),  w = proj x / sqrt(dim * heads),
#
# and to every cell up to itself otherwise. Equal scores resolve to the lower cell: llama.cpp's
# `std::partial_sort` leaves the choice between equal scores open, so no particular order is expected
# of it.

"""
    TokenIndexer(wk, k_norm_w, k_norm_b, q_norm_w, q_norm_b, wq_b, proj; heads = 4, dim = 128, top = 2048, eps)

The indexer of an [`IndexedAttention`](@ref): `wk` (`dim` rows) gives a cell's key before its layer norm
(`k_norm_w`, `k_norm_b`: `dim` values each), `wq_b` (`heads * dim` rows) the queries from the layer-normalized
input (`q_norm_w`, `q_norm_b`: one value per input), and `proj` (`heads` rows) the head weights; `top` cells are
attended once there are more; `eps` is the layer norms' epsilon.
"""
struct TokenIndexer{K <: QWeight, B <: QWeight, P <: QWeight, V}
    wk::K
    k_norm_w::V
    k_norm_b::V
    q_norm_w::V
    q_norm_b::V
    wq_b::B
    proj::P
    heads::Int
    dim::Int
    top::Int
    eps::Float32
    function TokenIndexer(wk::K, k_norm_w::V, k_norm_b::V, q_norm_w::V, q_norm_b::V, wq_b::B, proj::P; heads = 4, dim = 128, top = 2048, eps) where {K <: QWeight, B <: QWeight, P <: QWeight, V}
        n = wk.K
        wk.M == dim || throw(DimensionMismatch(lazy"wk gives $(wk.M) values; the key size is $dim"))
        wq_b.K == n && wq_b.M == heads * dim || throw(DimensionMismatch(lazy"wq_b is $(wq_b.M) × $(wq_b.K); $heads heads of $dim from $n inputs need $(heads * dim) × $n"))
        proj.K == n && proj.M == heads || throw(DimensionMismatch(lazy"proj is $(proj.M) × $(proj.K); it needs $heads × $n"))
        length(k_norm_w) == dim && length(k_norm_b) == dim || throw(DimensionMismatch(lazy"the key norm needs $dim values"))
        length(q_norm_w) == n && length(q_norm_b) == n || throw(DimensionMismatch(lazy"the query norm needs $n values"))
        top >= 1 || throw(ArgumentError(lazy"top = $top must be positive"))
        return new{K, B, P, V}(wk, k_norm_w, k_norm_b, q_norm_w, q_norm_b, wq_b, proj, heads, dim, top, eps)
    end
end

"""
    IndexedAttention(attn::Attention, idx::TokenIndexer)

An [`Attention`](@ref) over every position, without window, gate or value sharing, whose positions past `idx.top`
cells attend to the cells `idx` chooses. [`indexed_attention!`](@ref) runs it over `T` consecutive positions
(one for a decode step); its state is an [`IndexedState`](@ref), and the caches must hold every position.
"""
struct IndexedAttention{A <: Attention, I <: TokenIndexer}
    attn::A
    idx::I
    function IndexedAttention(attn::A, idx::I) where {A <: Attention, I <: TokenIndexer}
        s = spec(attn)
        iszero(s.window) && !s.gated && !s.values_are_keys ||
            throw(ArgumentError("indexed attention reads every earlier position and has its own value projection, without a gate"))
        isnothing(attn.q_norm) && isnothing(attn.k_norm) && !s.vnorm ||
            throw(ArgumentError("indexed attention has no query, key or value norm: the indexer's epsilon would be applied to it"))
        first(attn.proj).K == idx.wk.K || throw(DimensionMismatch(lazy"the attention reads $(first(attn.proj).K) inputs, the indexer $(idx.wk.K)"))
        return new{A, I}(attn, idx)
    end
end

spec(ia::IndexedAttention) = spec(ia.attn)

"""
    IndexedState(kv, ik)

An indexed layer's per-sequence state: the key/value cache `kv` and the indexer keys `ik` (`dim` values per
position, rows of the key cache's format).
"""
struct IndexedState{C <: KVCache, F}
    kv::C
    ik::F
end

function state_for(ia::IndexedAttention, nctx::Int, cache, to_device, chunk::Int = 1)
    kv = state_for(ia.attn, nctx, cache, to_device, chunk)
    kv.nslots == nctx || throw(ArgumentError("an indexed attention layer keeps every position"))
    return IndexedState(kv, kv_array(to_device, cache.k, ia.idx.dim, nctx))
end

free_arrays!(s::IndexedState) = (free_arrays!(s.kv); free_arrays!(s.ik))
# Like a cache that holds every position, the state is not part of a snapshot: rerunning the sequence
# from the snapshot's position rewrites it.
saved_state(::IndexedState, nctx, dup) = nothing
transfer_state!(::IndexedState, ::Nothing) = nothing
transfer_state!(::Nothing, ::IndexedState) = nothing

# The indexer keys of the first `len` positions.
sequence_state(s::IndexedState, nctx, len, take) =
    IndexedState(sequence_state(s.kv, nctx, len, take), rewrap(s.ik, take(cache_data(s.ik), len * position_units(s.ik, nctx))))
function restore_sequence!(dst::IndexedState, src::IndexedState)
    restore_sequence!(dst.kv, src.kv)
    copyto!(cache_data(dst.ik), 1, cache_data(src.ik), 1, length(cache_data(src.ik)))
    return nothing
end
tree_nbytes(s::IndexedState) = tree_nbytes(s.kv) + tree_nbytes(cache_data(s.ik))

# Positions below `top` attend densely; the grids of the sparse path follow the number of cells.
grid_keys(ia::IndexedAttention) = (grid_keys(ia.attn)..., QSAGrid(ia.idx.top, 1))

# --- Kernels -----------------------------------------------------------------------------

# y[t * N .+ (1:N)] = (x - mean) / sqrt(var + eps) * w + b for each column t of x; `y` may be `x`.
@kernel function ti_layernorm_kernel!(y, x, w, b, eps, ::Val{N}, ::Val{WG}, ::Val{W}, backend) where {N, WG, W}
    li = @index(Local, Linear)
    t = @index(Group, Linear) - 1
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    acc = 0.0f0
    for i in li:WG:N
        acc += x[t * N + i]
    end
    mean = group_sum!(buf, part, li, acc, Val(WG), Val(W), backend) / N
    acc = 0.0f0
    for i in li:WG:N
        d = x[t * N + i] - mean
        acc = muladd(d, d, acc)
    end
    s = 1.0f0 / sqrt(group_sum!(buf, part, li, acc, Val(WG), Val(W), backend) / N + eps)
    for i in li:WG:N
        y[t * N + i] = (x[t * N + i] - mean) * s * w[i] + b[i]
    end
end

function ti_layernorm!(y, x, w, b, eps, n)
    backend = get_backend(x)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, 256)
    ti_layernorm_kernel!(backend, wg)(y, x, w, b, Float32(eps), Val(Int(n)), Val(wg), Val(W), backend; ndrange = wg * (length(x) ÷ n))
    return y
end

# keys[t * LD + j + 1] = the score of cell j for token t, as an Int32 that orders like the score: the select
# kernels of QSA compare the bit patterns of non-negative scores, and these scores may be negative (`w` has
# either sign). A workgroup takes `WG` cells of one token; cells past the token's position are not written.
@kernel function ti_score_kernel!(keys, qi, w, ik, ikfmt, positions, scale, LD, NJ, ::Val{NH}, ::Val{D}, ::Val{WG}) where {NH, D, WG}
    li = @index(Local, Linear)
    gi = @index(Group, Linear) - 1
    t, tile = divrem(gi, cld(NJ, WG))
    qs = @localmem Float32 (NH * D,)
    ws = @localmem Float32 (NH,)
    for i in li:WG:(NH * D)
        qs[i] = qi[t * NH * D + i]
    end
    for h in li:WG:NH
        ws[h] = w[t * NH + h] * scale
    end
    @synchronize
    j = tile * WG + li - 1
    if j <= Int(positions[t + 1]) && j < NJ
        accs = ntuple(_ -> 0.0f0, Val(NH))
        for d in 1:D
            accs = fma_heads(accs, qs, d, cache_value(ik, ikfmt, j * D + d), Val(D))
        end
        s = 0.0f0
        for h in 1:NH
            s += max(accs[h], 0.0f0) * ws[h]
        end
        # -0 and +0 are equal scores.
        iszero(s) && (s = 0.0f0)
        b = reinterpret(UInt32, s)
        keys[t * LD + j + 1] = reinterpret(Int32, (b & 0x80000000) != 0 ? ~b : b | 0x80000000)
    end
end

# --- Host side ---------------------------------------------------------------------------

# Scores of at most this many (token, cell) pairs are held at once.
const TI_SCORE_BUDGET = 1 << 24

# The tokens of a chunk of `T` whose scores are held at once in a cache of `nctx` cells, at most `budget` pairs.
ti_group(nctx, T, budget = TI_SCORE_BUDGET) = clamp(budget ÷ nctx, 1, T)

# The bound on cells of the sparse grids for positions up to `last`: a multiple of `QSA_STEP`.
ti_njmax(last) = cld(last + 1, QSA_STEP) * QSA_STEP

"""
    buffers(ia::IndexedAttention, s::IndexedState; tokens = 1, budget = TI_SCORE_BUDGET) -> NamedTuple

The scratch [`indexed_attention!`](@ref) needs for up to `tokens` positions per call, by name: a length of
`Float32`s or `(eltype, length)`, as every block's `buffers` gives them.
"""
buffers(ia::IndexedAttention, s::IndexedState; tokens::Int = 1, budget::Int = TI_SCORE_BUDGET) = indexed_buffers(ia, s.kv.nslots; tokens, budget)

# `buffers` for a state of `nctx` positions.
indexed_buffers(ia::IndexedAttention, nctx::Int; tokens::Int = 1, budget::Int = TI_SCORE_BUDGET) =
    indexed_buffers(spec(ia), first(ia.attn.proj).K, ia.idx, nctx; tokens, budget)

# `buffers` of a layer of attention spec `sp` on inputs of `n` values with an indexer `i` (or anything with its `heads`,
# `dim` and `top`).
function indexed_buffers(sp::AttentionSpec, n::Integer, i, nctx::Integer; tokens::Integer = 1, budget::Integer = TI_SCORE_BUDGET)
    G = ti_group(nctx, tokens, budget)
    M = min(G, QSA_MULTI_T)
    parts = qsa_parts(G)
    return (;
        projected_buffers(sp, min(nctx, i.top); tokens)..., ia_kraw = i.dim * tokens,
        ia_xn = n * G, ia_qi = i.heads * i.dim * G, ia_w = i.heads * G, ia_sc = (Int32, nctx * G), ia_sel = (Int32, i.top * G),
        ia_ph = (Int32, 4 * M * QSA_MULTI_G * 256), ia_st = (Int32, 8 * M), ia_cnt = (Int32, 2 * M * QSA_MULTI_G),
        ia_m = sp.nh * parts, ia_l = sp.nh * parts, ia_acc = sp.nh * parts * sp.hd,
    )
end

"""
    indexed_work(ia::IndexedAttention, s::IndexedState, like; tokens = 1, budget = TI_SCORE_BUDGET) -> NamedTuple

The scratch arrays of `buffers(ia, s; tokens, budget)`, allocated like `like`: pass them as `work` to every call of
[`indexed_attention!`](@ref) with up to `tokens` positions, which then allocates nothing on the device.
"""
function indexed_work(ia::IndexedAttention, s::IndexedState, like; tokens::Int = 1, budget::Int = TI_SCORE_BUDGET)
    alloc(len::Integer) = fill!(similar(like, Float32, len), 0)
    alloc((T, len)) = fill!(similar(like, T, len), zero(T))
    return map(alloc, buffers(ia, s; tokens, budget))
end

# Chooses the cells each of the `n` tokens at `positions` (inputs `x`, `n` columns) attends to: `work.ia_sel`,
# `top` cells per token (the first `min(position + 1, top)` of them are the ones chosen).
function ti_choose!(s::IndexedState, idx::TokenIndexer, work, x, positions, n, njmax; pre = nothing)
    backend = get_backend(x)
    D, NH, TOP = idx.dim, idx.heads, idx.top
    nin = idx.wk.K
    W = default_reduction_width(backend)
    xn = view(work.ia_xn, 1:(nin * n))
    ti_layernorm!(xn, x, idx.q_norm_w, idx.q_norm_b, idx.eps, nin)
    qi = view(work.ia_qi, 1:(NH * D * n))
    chunk_project!(pre, qi, idx.wq_b, xn, n; ldy = NH * D)
    w = view(work.ia_w, 1:(NH * n))
    chunk_project!(pre, w, idx.proj, x, n; ldy = NH)
    LD = cache_length(s.ik) ÷ D
    nj = min(njmax, LD)
    check_workgroup_memory("ti_score_kernel!", 4 * (NH * D + NH), backend)
    ti_score_kernel!(backend, 128)(
        work.ia_sc, qi, w, cache_data(s.ik), cache_block_format(s.ik), positions, 1.0f0 / sqrt(Float32(D * NH)), LD, nj, Val(NH), Val(D), Val(128);
        ndrange = 128 * n * cld(nj, 128),
    )
    if n <= QSA_MULTI_T && nj >= QSA_MULTI_NJ
        G = nj >= 2 * QSA_MULTI_NJ ? QSA_MULTI_G : QSA_MULTI_G ÷ 2
        qsa_select_multi!(work.ia_sel, work.ia_sc, positions, LD, n, G, work.ia_ph, work.ia_st, work.ia_cnt, Val(1), Val(TOP), Val(W))
    else
        qsa_select_kernel!(backend, 256)(work.ia_sel, work.ia_sc, positions, LD, Val(1), Val(TOP), Val(256), Val(W), backend; ndrange = 256 * n)
    end
    return nothing
end

"""
    indexed_attention!(y, ia::IndexedAttention, s::IndexedState, x, positions, p0, T; work, budget = TI_SCORE_BUDGET, pre = nothing) -> y

Runs `ia` over `T` consecutive positions `p0:(p0 + T - 1)`, which are also `positions` (a device vector of
`T` positions): `x` holds the `T` columns of normalized inputs, `y` receives `T` columns of outputs, and the
caches of `s` take the positions' keys and values. A decode step is `T = 1`. `work` is
[`indexed_work`](@ref)`(ia, s, y; tokens, budget)` for at least `T` tokens, with the same `budget`: the most (token, cell) pairs whose scores are held at once.
With `pre`, the `PrefillBuffers` of a prompt chunk, the projections go through `chunk_matmul!`; without it they are
column products (`cols_project!`).

Positions that have at most `idx.top` cells attend to all of them with the dense kernels of
[`projected_attention!`](@ref), and the indexer only stores their keys. A chunk with any position past that runs
the sparse path for all of its positions; a position that has at most `top` cells attends to every one of them there too.
"""
function indexed_attention!(y, ia::IndexedAttention, s::IndexedState, x, positions, p0::Integer, T::Integer; work, budget::Int = TI_SCORE_BUDGET, pre = nothing)
    a, idx = ia.attn, ia.idx
    sp = spec(ia)
    c = s.kv
    n = first(a.proj).K
    nq = sp.hd * sp.nh
    R = projection_rows(sp)
    length(work.ia_kraw) >= idx.dim * T || throw(ArgumentError(lazy"work holds fewer than $T tokens"))
    if p0 + T - 1 < idx.top
        projected_attention!(y, a, c, x, positions, p0, T; work, pre)
        ti_store_keys!(s, idx, work, x, positions, T; pre)
        return y
    end
    yy = projected_heads!(work.ia_y, a, c, y, x, positions, p0, T; pre)
    ti_store_keys!(s, idx, work, x, positions, T; pre)
    att = view(work.ia_att, 1:(nq * T))
    G = ti_group(c.nslots, T, budget)
    for t0 in 0:G:(T - 1)
        m = min(G, T - t0)
        gpos = view(positions, (t0 + 1):(t0 + m))
        ti_choose!(s, idx, work, view(x, (t0 * n + 1):((t0 + m) * n)), gpos, m, ti_njmax(p0 + t0 + m - 1); pre)
        qsa_attend!(
            view(att, (t0 * nq + 1):((t0 + m) * nq)), view(yy, (t0 * R + 1):(R * T)), R, c, 1, idx.top, sp,
            work.ia_sel, work.ia_m, work.ia_l, work.ia_acc, gpos, m,
        )
    end
    chunk_project!(pre, y, a.wo, att, T)
    return y
end

# The indexer keys of the `T` columns of `x` into `s.ik` at `positions`.
function ti_store_keys!(s::IndexedState, idx::TokenIndexer, work, x, positions, T; pre = nothing)
    kraw = view(work.ia_kraw, 1:(idx.dim * T))
    chunk_project!(pre, kraw, idx.wk, x, T; ldy = idx.dim)
    ti_layernorm!(kraw, kraw, idx.k_norm_w, idx.k_norm_b, idx.eps, idx.dim)
    backend = get_backend(kraw)
    qsa_store_keys_kernel!(backend, 256)(cache_data(s.ik), cache_block_format(s.ik), kraw, positions, Val(idx.dim); ndrange = T * idx.dim ÷ store_unit(cache_block_format(s.ik)))
    return nothing
end

# The scratch `projected_attention!` reads from its `work`, for up to `tokens` positions over at most `nctx` cells: a length
# of `Float32`s by name.
projected_buffers(sp::AttentionSpec, nctx::Integer; tokens::Integer = 1) = (
    ia_y = projection_rows(sp) * tokens, ia_att = sp.hd * sp.nh * tokens,
    ia_scores = attention_scratch_length(nctx, sp.nh, sp.hd; tokens = COLS_MAX),
)

# Checks a call of `a` on the `T` columns of `x` at positions `p0:(p0 + T - 1)` with outputs `y`, projects the columns
# into `buf` (`projection_rows` values each: queries, keys, values), scales the queries in place and writes the keys
# and values to `c`. Returns the projected columns, a view of `buf`. With a prompt chunk's `pre` the projections go
# through `chunk_matmul!`.
function projected_heads!(buf, a::Attention, c::KVCache, y, x, positions, p0::Integer, T::Integer; pre = nothing)
    sp = spec(a)
    iszero(sp.window) && !sp.gated && !sp.values_are_keys && isnothing(a.q_norm) && isnothing(a.k_norm) && !sp.vnorm ||
        throw(ArgumentError("projected attention reads every earlier position and has its own value projection, without a gate or a query, key or value norm"))
    n = first(a.proj).K
    nq = sp.hd * sp.nh
    nk = sp.hd * sp.nkv
    R = projection_rows(sp)
    T >= 1 || throw(ArgumentError(lazy"T = $T must be positive"))
    length(x) == n * T || throw(DimensionMismatch(lazy"x has $(length(x)) values; $T columns of $n need $(n * T)"))
    length(y) == a.wo.M * T || throw(DimensionMismatch(lazy"y has $(length(y)) values; $T columns of $(a.wo.M) need $(a.wo.M * T)"))
    length(positions) == T || throw(DimensionMismatch(lazy"positions has $(length(positions)) values for $T tokens"))
    p0 >= 0 && p0 + T <= c.nslots || throw(ArgumentError(lazy"positions $p0:$(p0 + T - 1) do not fit the $(c.nslots) cells of the cache"))
    length(buf) >= R * T || throw(ArgumentError(lazy"work holds fewer than $T tokens"))

    yy = view(buf, 1:(R * T))
    off = 0
    for w in a.proj
        chunk_project!(pre, yy, w, x, T; ldy = R, yoff = off)
        off += w.M
    end
    # Without norms the epsilon is unused.
    attn_heads!(
        yy, R, 0, nq, nq + nk, c.k, c.v, nothing, nothing, a.factors, positions, sp.rope_base, 0, sp.hd, sp.nh, sp.nkv;
        rot = sp.rot, vnorm = false, qscale = sp.scale, mscale = sp.rope_mscale,
    )
    return yy
end

"""
    projected_attention!(y, a::Attention, c::KVCache, x, positions, p0, T; work, pre = nothing) -> y

Runs `a` over `T` consecutive positions `p0:(p0 + T - 1)`, which are also `positions` (a device vector of `T`
positions), each attending to every position up to its own: `x` holds the `T` columns of inputs, `y` receives `T`
columns of outputs, and `c` takes the positions' keys and values. A decode step is `T = 1`. `a` has no window, gate,
shared values or query, key or value norm. `work` holds the buffers `ia_y`, `ia_att` and `ia_scores` for at least `T`
tokens: an `NCBlock`'s buffers cover the cache's cells, and [`indexed_work`](@ref)'s at most the indexer's `top` cells.
With `pre`, the `PrefillBuffers` of a prompt chunk, the projections go through `chunk_matmul!`; without it they are
column products (`cols_project!`).
"""
function projected_attention!(y, a::Attention, c::KVCache, x, positions, p0::Integer, T::Integer; work, pre = nothing)
    sp = spec(a)
    nq = sp.hd * sp.nh
    R = projection_rows(sp)
    length(work.ia_att) >= nq * T || throw(ArgumentError(lazy"work holds fewer than $T tokens"))
    yy = projected_heads!(work.ia_y, a, c, y, x, positions, p0, T; pre)
    att = view(work.ia_att, 1:(nq * T))
    for t0 in 0:COLS_MAX:(T - 1)
        m = min(COLS_MAX, T - t0)
        attention!(
            view(att, (t0 * nq + 1):((t0 + m) * nq)), view(yy, (t0 * R + 1):(R * T)), c.k, c.v, work.ia_scores,
            0, p0 + t0 + m - 1, sp.hd, sp.nh, sp.nkv, c.nslots;
            last_from = view(positions, (t0 + 1):(t0 + m)), sp.window, tokens = m, qstride = R,
        )
    end
    chunk_project!(pre, y, a.wo, att, T)
    return y
end
