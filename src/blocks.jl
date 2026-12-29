# Blocks: what a sublayer computes from its normalized input (`ModelState.h`, one copy
# per norm weight of the sublayer). Every block is a first operation on the first copy
# (`head`, writing `buf.y`; `nothing` if it has none), a middle
# (`middle!(block, state, st, m, pos)`, returning the input of the last matvec, or
# `nothing` when it has written the block's output to `st.o` itself, or a `BranchSum` the
# residual step forms the output from), and a last matvec
# (`tail_weight`, or `nothing`) whose output is the sublayer's output. The forward pass
# joins each block's last matvec, the residual step and the next block's first operation
# (`junction!`), the same way for any pair of blocks.
#
# A block also declares its per-sequence state (`state_for`: a key/value cache, or
# `nothing`) and the scratch buffers it needs (`buffers`: by name, a length of Float32s or
# `(eltype, length)`, merged by name across the model into `ModelState.buf`).
# Its launch grids may depend on the position only through `grid_keys`: objects `k` whose
# `grid_key(k, pos)` changes whenever such a grid does (none for most blocks), so that a
# recorded step (`ModelState`'s `graphs`) can be replayed while every key stays the same.

grid_keys(::Any) = ()

"""
    AttentionSpec(hd, nh, nkv, window, values_are_keys, rope_base;
                  rot = hd, vnorm = true, scale = 1, gated = false, mscale = 1)

The shape and options of an attention block: `nh` query heads and `nkv` key/value heads
of `hd` values; `window` positions attended (0: every earlier position); `values_are_keys`
when the values are the keys before their norm and rotation (no value projection); NEOX
rotation of each head's first `rot` values with base `rope_base` (none with `rot = 0`); the rotated
values multiplied by `mscale` (RoPE's attention factor); values normalized
(without a weight) when `vnorm`; scores scaled by `scale`; with `gated`, the output
multiplied by `sigmoid` of a gate that the projections give after the queries.
"""
struct AttentionSpec
    hd::Int
    nh::Int
    nkv::Int
    window::Int
    values_are_keys::Bool
    rope_base::Float32
    rot::Int
    vnorm::Bool
    scale::Float32
    gated::Bool
    rope_mscale::Float32
end
AttentionSpec(hd, nh, nkv, window, values_are_keys, rope_base; rot = hd, vnorm = true, scale = 1, gated = false, mscale = 1) =
    AttentionSpec(hd, nh, nkv, window, values_are_keys, rope_base, rot, vnorm, scale, gated, mscale)

# Rows the projections give: queries, the gate (if any), keys, values (unless they are the keys).
projection_rows(s::AttentionSpec) = s.hd * (s.nh * (s.gated ? 2 : 1) + s.nkv * (s.values_are_keys ? 1 : 2))

"""
    Attention{S}(proj, wo, q_norm, k_norm, factors)

Grouped-query attention of one position over a key/value cache, with spec `S` (an
[`AttentionSpec`](@ref)) as a type parameter. `proj` is a weight or a tuple of weights
whose outputs, one after another, are the queries, the gate (with `S.gated`), the keys
and the values (unless `S.values_are_keys`); q and k are normalized per head with
weights `q_norm`/`k_norm` (not at all where a weight is `nothing`) and rotated, scaled by `factors` (or `nothing`).
"""
struct Attention{S, P <: Tuple, W <: QWeight, V, F}
    proj::P
    wo::W
    q_norm::V
    k_norm::V
    factors::F
    function Attention{S}(proj::P, wo::W, q_norm::V, k_norm::V, factors::F) where {S, P <: Tuple, W <: QWeight, V, F}
        S isa AttentionSpec || throw(ArgumentError(lazy"the spec must be an AttentionSpec, got $(typeof(S))"))
        rows = sum(w -> w.M, proj)
        rows == projection_rows(S) ||
            throw(DimensionMismatch(lazy"the projections give $rows rows; the spec needs $(projection_rows(S))"))
        wo.K == S.hd * S.nh || throw(DimensionMismatch(lazy"wo takes $(wo.K) values, the heads give $(S.hd * S.nh)"))
        return new{S, P, W, V, F}(proj, wo, q_norm, k_norm, factors)
    end
end
Attention{S}(proj::QWeight, wo, q_norm, k_norm, factors) where {S} = Attention{S}((proj,), wo, q_norm, k_norm, factors)

spec(::Attention{S}) where {S} = S
head(a::Attention) = Matvec(first(a.proj))
tail_weight(a::Attention) = a.wo
middle_name(::Attention) = "kqv_out"
residual_name(::Attention) = "attn_out"

# The projections after the first (which the junction ran as the block's first operation),
# each on the first normalized copy of the input, into `y` after the ones before.
function rest_projections!(y, proj::Tuple, st, m)
    off = first(proj).M
    n = first(proj).K
    for w in Base.tail(proj)
        matvec!(view(y, (off + 1):(off + w.M)), w, view(st.h, 1:n), m.ids0)
        off += w.M
    end
    return y
end

"""
    KVCache(k, v, nslots)

Keys and values of `nslots` positions, as rings: position `p` in slot `p % nslots`.
"""
struct KVCache{K, V}
    k::K
    v::V
    nslots::Int
end

free_arrays!(c::KVCache) = (free_arrays!(c.k); free_arrays!(c.v))

# `len` zeros of `T` for a cache's keys or values, placed on the device by `cache_array`.
function kv_array(to_device, ::Type{T}, len) where {T}
    backend = get_backend(untracked(to_device)(T[]))
    charge_cache!(to_device, cache_alloc_len(backend, T, len) * sizeof(T))
    return note!(to_device, cache_array(backend, untracked(to_device), T, len))
end
# `nrows` zero rows of `hd` values stored in `fmt`, for a cache's keys or values.
kv_array(to_device, ::F16Format, hd, nrows) = kv_array(to_device, Float16, hd * nrows)
kv_array(to_device, ::F32Format, hd, nrows) = kv_array(to_device, Float32, hd * nrows)
kv_array(to_device, fmt::KVBlockFormat, hd, nrows) = BlockRows(fmt, kv_array(to_device, UInt8, kv_row_bytes(fmt, hd) * nrows))
kv_array(to_device, fmt::KVFormat, hd, nrows) =
    throw(ArgumentError(lazy"$(typeof(fmt)) is not a cache format: caches hold F16Format, F32Format or one of $KVBlockFormat"))

# The device bytes `kv_array` takes on `backend` for `nrows` rows of `hd` values in `fmt`.
kv_array_bytes(backend, ::F16Format, hd, nrows) = cache_alloc_len(backend, Float16, hd * nrows) * sizeof(Float16)
kv_array_bytes(backend, ::F32Format, hd, nrows) = cache_alloc_len(backend, Float32, hd * nrows) * sizeof(Float32)
kv_array_bytes(backend, fmt::KVBlockFormat, hd, nrows) = cache_alloc_len(backend, UInt8, kv_row_bytes(fmt, hd) * nrows)

# Where a cache array starts decides how fast `attention!` reads it on some devices (see the
# AMD method); the default places nothing.
cache_array(::KernelAbstractions.Backend, to_device, ::Type{T}, len) where {T} = to_device(zeros(T, len))
# The elements `cache_array` allocates to return `len` of them.
cache_alloc_len(::KernelAbstractions.Backend, ::Type, len) = len

# A sliding window's ring holds `window + chunk - 1` positions: a chunk of `chunk` positions
# writes all its keys before its first position's attention reads the window before it.
function state_for(a::Attention, nctx::Int, cache, to_device, chunk::Int = 1)
    s = spec(a)
    ns = iszero(s.window) ? nctx : min(nctx, s.window + chunk - 1)
    c = KVCache(kv_array(to_device, cache.k, s.hd, s.nkv * ns), kv_array(to_device, cache.v, s.hd, s.nkv * ns), ns)
    tune_attention!(c.k, c.v, s.hd, s.nh, s.nkv, ns, s.window)
    return c
end

# `reach` bounds the span the dense path attends (the whole cache by default).
buffers(a::Attention, c::KVCache; reach::Int = c.nslots) =
    (y = projection_rows(spec(a)), att = spec(a).hd * spec(a).nh, scores = attention_scratch_length(min(c.nslots, reach), spec(a).nh, spec(a).hd; tokens = COLS_MAX))

# Attention's grids follow its number of position chunks.
struct AttentionWindow
    window::Int
end
grid_keys(a::Attention) = (AttentionWindow(spec(a).window),)
grid_key(k::AttentionWindow, pos) = attention_chunks(pos, k.window)

function middle!(a::Attention, c::KVCache, st, m, pos)
    buf = st.buf
    s = spec(a)
    rest_projections!(buf.y, a.proj, st, m)
    nq = s.hd * s.nh
    nk = s.hd * s.nkv
    ko = s.gated ? 2nq : nq
    q = view(buf.y, 1:nq)
    k = view(buf.y, (ko + 1):(ko + nk))
    v = s.values_are_keys ? k : view(buf.y, (ko + nk + 1):(ko + 2nk))
    attn_heads!(
        q, k, v, c.k, c.v, a.q_norm, a.k_norm, a.factors, st.pos, s.rope_base, m.eps, s.hd, s.nh, s.nkv;
        rot = s.rot, vnorm = s.vnorm, qscale = s.scale, mscale = s.rope_mscale,
    )
    att = view(buf.att, 1:nq)
    first = iszero(s.window) ? 0 : max(0, pos - s.window + 1)
    attention!(att, q, c.k, c.v, buf.scores, first, pos, s.hd, s.nh, s.nkv, c.nslots; last_from = st.pos, s.window)
    s.gated && (att .*= sigmoid.(view(buf.y, (nq + 1):(2nq))))
    return att
end

"""
    GLU(gate, up, down, act)

A gated feed-forward block: `down (act.(gate h, up h))`. With `gate` and `up` in the same
format the first two products run in one launch; otherwise `up` runs in the block's middle.
"""
struct GLU{G <: QWeight, U <: QWeight, D <: QWeight, A}
    gate::G
    up::U
    down::D
    act::A
    function GLU(gate::G, up::U, down::D, act::A) where {G <: QWeight, U <: QWeight, D <: QWeight, A}
        gate.K == up.K && gate.M == up.M ||
            throw(DimensionMismatch(lazy"gate is $(gate.M)×$(gate.K), up $(up.M)×$(up.K)"))
        down.K == gate.M || throw(DimensionMismatch(lazy"down takes $(down.K) values, gate gives $(gate.M)"))
        return new{G, U, D, A}(gate, up, down, act)
    end
end

# Whether gate and up can share one launch.
paired(g::GLU) = typeof(g.gate) === typeof(g.up)

head(g::GLU) = paired(g) ? GatedMatvec(g.gate, g.up, g.act) : Matvec(g.gate)
tail_weight(g::GLU) = g.down
middle_name(::GLU) = "ffn_act"
residual_name(::GLU) = "l_out"
state_for(::GLU, nctx::Int, cache, to_device, chunk::Int = 1) = nothing
buffers(g::GLU, ::Nothing) = (y = (paired(g) ? 1 : 2) * g.gate.M,)

function middle!(g::GLU, ::Nothing, st, m, pos)
    M = g.gate.M
    y = view(st.buf.y, 1:M)
    if !paired(g)
        u = view(st.buf.y, (M + 1):2M)
        matvec!(u, g.up, view(st.h, 1:g.up.K), m.ids0)
        y .= g.act.(y, u)
    end
    return y
end

@inline gelu_tanh(x::Float32) = 0.5f0 * x * (1.0f0 + tanh(0.7978845608f0 * x * (1.0f0 + 0.044715f0 * x * x)))
@inline gelu_glu(g, u) = gelu_tanh(g) * u

"""
    MoE(router, gate_up, down, escale, act, k, x_copy, r_copy; offload = nothing)

A mixture of experts on one position. The router (`router.M` experts) maps the sublayer's
normalized copy `r_copy` to logits; the `k` largest are taken, weighted by their softmax
renormalized over those `k` (`route_topk!`). Each selected expert `e` computes
`escale[e] * down_e(act.(g, u))` where `[g; u] = gate_up_e h` (`h` the normalized copy
`x_copy`; `escale` may be `nothing`), and the weighted outputs are summed. `gate_up` and
`down` hold every expert's matrix one after another; they may differ in format. With `offload` (an
[`ExpertLayer`](@ref)), they are the slots of the layer's pool instead, and the block gives the
experts' kernels slot numbers after a break (`moe_offloaded!`).
"""
struct MoE{R <: QWeight, G <: QWeight, D <: QWeight, S, A, O}
    router::R
    gate_up::G
    down::D
    escale::S
    act::A
    k::Int
    x_copy::Int
    r_copy::Int
    offload::O
    function MoE(router::R, gate_up::G, down::D, escale::S, act::A, k::Integer, x_copy::Integer, r_copy::Integer; offload = nothing) where {R <: QWeight, G <: QWeight, D <: QWeight, S, A}
        E = router.M
        n = router.K
        gate_up.K == n && down.M == n ||
            throw(DimensionMismatch(lazy"router takes $n values, gate_up $(gate_up.K), down gives $(down.M)"))
        gate_up.M == 2 * down.K || throw(DimensionMismatch(lazy"gate_up gives $(gate_up.M) values per expert, down takes 2 × $(down.K)"))
        for (name, w) in (("gate_up", gate_up), ("down", down))
            ne = n_experts(w.fmt, w.data, w.K, w.M)
            ne == E || !isnothing(offload) && ne >= E ||
                throw(DimensionMismatch(lazy"$name holds $ne experts, the router scores $E"))
        end
        isnothing(escale) || length(escale) == E || throw(DimensionMismatch(lazy"escale has $(length(escale)) values for $E experts"))
        1 <= k <= E || throw(ArgumentError(lazy"cannot route to $k of $E experts"))
        return new{R, G, D, S, A, typeof(offload)}(router, gate_up, down, escale, act, k, x_copy, r_copy, offload)
    end
end

head(::MoE) = nothing
tail_weight(::MoE) = nothing
middle_name(::MoE) = "ffn_moe_out"
residual_name(::MoE) = "l_out"
state_for(::MoE, nctx::Int, cache, to_device, chunk::Int = 1) = nothing

function buffers(moe::MoE, ::Nothing)
    E, n, F, k = moe.router.M, moe.router.K, moe.down.K, moe.k
    base = (logits = E, ids = (Int32, k), rw = k, gu = 2F * k, act = F * k, stage = n * k)
    isnothing(moe.offload) && return base
    return merge(base, (sids = (Int32, k), pred = (Int32, moe.offload.npred), pred_rw = moe.offload.npred, pred_x = n))
end

# The block's output into `out`.
moe!(out, moe::MoE, st, m) = moe!(out, moe, st, m, moe.offload)
moe!(out, moe::MoE, st, m, ::Nothing) = moe_column!(out, moe, j -> view(st.h, ((j - 1) * moe.router.K + 1):(j * moe.router.K)), st.buf, m.ids0)
function moe!(out, moe::MoE, st, m, ::ExpertLayer)
    n = moe.router.K
    return moe_offloaded!(out, moe, (_, j) -> view(st.h, ((j - 1) * n + 1):(j * n)), st.buf, m, 1, st.x)
end

# The block's output for one position into `out`, its `j`-th normalized copy `copy_view(j)`,
# with the scratch vectors of `buf` (as `buffers` names them).
function moe_column!(out, moe::MoE, copy_view, buf, ids0)
    E, n, F, k = moe.router.M, moe.router.K, moe.down.K, moe.k
    logits = view(buf.logits, 1:E)
    ids = view(buf.ids, 1:k)
    rw = view(buf.rw, 1:k)
    matvec!(logits, moe.router, copy_view(moe.r_copy), ids0)
    route_topk!(ids, rw, logits, moe.escale)
    a = view(buf.act, 1:(F * k))
    glu_gather!(a, moe.gate_up, copy_view(moe.x_copy), ids, moe.act)
    matvec_gather_routed!(moe.down.fmt, view(buf.stage, 1:(n * k)), out, moe.down.data, a, ids, rw, F, n, F)
    return out
end

# The output of a block with offloaded experts for `T` positions (at most `COLS_MAX`) into `out`,
# column `t`'s `j`-th normalized copy `copy_view(t, j)`, as `moe_column!` computes each: the
# routers first, then the break (src/offload.jl), which leaves the experts' slot numbers in
# `buf.sids`, then each position's experts. `x` holds the residual stream entering the block, `n`
# values per position, to which the next layer's router is applied to predict its experts.
# `overlap()` runs between the point a recorded step publishes the router's choice and the point it
# waits for the experts, when the device would otherwise wait for uploads (in a direct step, before
# `run_break!`): it may compute whatever does not use this block's `buf` entries
# (`OFFLOAD_BUFFERS`, which `buffers` of a `Parallel` checks).
function moe_offloaded!(out, moe::MoE, copy_view, buf, m, T, x, overlap = Returns(nothing))
    E, n, F, k = moe.router.M, moe.router.K, moe.down.K, moe.k
    layer = moe.offload
    logits = view(buf.logits, 1:E)
    columns(v, t) = view(v, ((t - 1) * k + 1):(t * k))
    for t in 1:T
        matvec!(logits, moe.router, copy_view(t, moe.r_copy), m.ids0)
        route_topk!(columns(buf.ids, t), columns(buf.rw, t), logits, moe.escale)
    end
    offload_publish!(layer, buf, T)
    for t in 1:predicted_positions(layer, T)
        xn = view(buf.pred_x, 1:n)
        rmsnorm!(xn, view(x, ((t - 1) * n + 1):(t * n)), layer.next_prenorm, m.eps, n)
        matvec!(logits, layer.next_router, xn, m.ids0)
        route_topk!(view(buf.pred, ((t - 1) * layer.npred + 1):(t * layer.npred)), view(buf.pred_rw, ((t - 1) * layer.npred + 1):(t * layer.npred)), logits, layer.next_escale)
    end
    overlap()
    offload_break!(layer, buf, T)
    for t in 1:T
        a = view(buf.act, 1:(F * k))
        sids = columns(buf.sids, t)
        glu_gather!(a, moe.gate_up, copy_view(t, moe.x_copy), sids, moe.act)
        matvec_gather_routed!(moe.down.fmt, view(buf.stage, 1:(n * k)), view(out, ((t - 1) * n + 1):(t * n)), moe.down.data, a, sids, columns(buf.rw, t), F, n, F)
    end
    return out
end

middle!(moe::MoE, ::Nothing, st, m, pos) = (moe!(st.o, moe, st, m); nothing)

"""
    Parallel(a, b, post_a, post_b; gate = nothing)

Two blocks on the same sublayer input, their outputs normalized and summed:
`rmsnorm(a(h)) .* post_a .+ rmsnorm(b(h)) .* post_b`, where a weight `NoNorm()` leaves its
branch unnormalized. With `gate`, a weight of one row on the first normalized copy, the
first branch's term is also multiplied by `sigmoid(gate h)`. The first operation of `a` is
the first operation of the whole block; `b` has none of its own (it reads the normalized
copies it names, as `MoE` does).
"""
struct Parallel{A, B, V, G}
    a::A
    b::B
    post_a::V
    post_b::V
    gate::G
    n::Int
    function Parallel(a::A, b::B, post_a::V, post_b::V; gate::G = nothing) where {A, B, V, G}
        isnothing(head(b)) || throw(ArgumentError("the second block of a Parallel must not have a first operation of its own"))
        n = output_length(a)
        output_length(b) == n || throw(DimensionMismatch(lazy"the branches give $n and $(output_length(b)) values"))
        for w in (post_a, post_b)
            w isa NoNorm || isnothing(w) || length(w) == n || throw(DimensionMismatch(lazy"a branch weight has $(length(w)) values for $n"))
        end
        isnothing(gate) || gate isa QWeight && gate.M == 1 ||
            throw(ArgumentError("the gate of a Parallel must be a weight of one row"))
        return new{A, B, V, G}(a, b, post_a, post_b, gate, n)
    end
end

# The number of values a block outputs.
output_length(b) = tail_weight(b).M
output_length(moe::MoE) = moe.down.M

head(p::Parallel) = head(p.a)
tail_weight(::Parallel) = nothing
middle_name(::Parallel) = "ffn_moe_combined"
residual_name(::Parallel) = "l_out"
state_for(p::Parallel, nctx::Int, cache, to_device, chunk::Int = 1) =
    (state_for(p.a, nctx, cache, to_device, chunk), state_for(p.b, nctx, cache, to_device, chunk))

# The `buf` entries of an offloaded `MoE` that its first branch must not use, since that branch runs
# while the break is under way (`moe_offloaded!`).
const OFFLOAD_BUFFERS = (:logits, :ids, :rw, :gu, :act, :stage, :sids, :pred, :pred_rw, :pred_x)

function buffers(p::Parallel, (sa, sb))
    n = p.n
    if p.b isa MoE && !isnothing(p.b.offload)
        shared = intersect(keys(buffers(p.a, sa)), OFFLOAD_BUFFERS)
        isempty(shared) || throw(ArgumentError(lazy"the first branch of a Parallel uses buffers $shared of its offloaded experts, which it runs beside"))
    end
    own = isnothing(p.gate) ? (branch_a = n, branch_b = n) : (branch_a = n, branch_b = n, branch_gate = 1)
    return merge_buffers(merge_buffers(buffers(p.a, sa), buffers(p.b, sb)), own)
end

# Buffer requests by name; a name in both keeps the larger length.
function merge_buffers(x::NamedTuple, y::NamedTuple)
    spec(s) = s isa Integer ? (Float32, Int(s)) : (s[1], Int(s[2]))
    names = Tuple(union(keys(x), keys(y)))
    vals = map(names) do k
        haskey(x, k) || return y[k]
        haskey(y, k) || return x[k]
        (Tx, nx), (Ty, ny) = spec(x[k]), spec(y[k])
        Tx === Ty || throw(ArgumentError(lazy"buffer $k is asked for as $Tx and as $Ty"))
        (Tx, max(nx, ny))
    end
    return NamedTuple{names}(vals)
end

# Both branches' outputs into `ya` and `yb`. With offloaded experts the first branch, which does not
# need them, is computed while the device waits for them (`moe_offloaded!`).
function branches!(ya, yb, a, sa, b, sb, st, m, pos)
    branch!(ya, a, sa, st, m, pos)
    branch!(yb, b, sb, st, m, pos)
    return nothing
end
function branches!(ya, yb, a, sa, moe::MoE{<:Any, <:Any, <:Any, <:Any, <:Any, <:ExpertLayer}, ::Nothing, st, m, pos)
    n = moe.router.K
    moe_offloaded!(yb, moe, (_, j) -> view(st.h, ((j - 1) * n + 1):(j * n)), st.buf, m, 1, st.x, () -> branch!(ya, a, sa, st, m, pos))
    return nothing
end

# A branch's output into `y`: its middle, then its last matvec.
function branch!(y, blk, s, st, m, pos)
    a = middle!(blk, s, st, m, pos)
    matvec!(y, tail_weight(blk), a, m.ids0)
    return y
end
branch!(y, moe::MoE, ::Nothing, st, m, pos) = moe!(y, moe, st, m)

grid_keys(p::Parallel) = (grid_keys(p.a)..., grid_keys(p.b)...)

function middle!(p::Parallel, (sa, sb), st, m, pos)
    n = p.n
    ya = view(st.buf.branch_a, 1:n)
    yb = view(st.buf.branch_b, 1:n)
    branches!(ya, yb, p.a, sa, p.b, sb, st, m, pos)
    return BranchSum(ya, p.post_a, yb, p.post_b, gate_logit!(p.gate, st, m))
end

# The gate's logit (`gate h`) in a vector of one value, or `nothing` without a gate.
gate_logit!(::Nothing, st, m) = nothing
function gate_logit!(w::QWeight, st, m)
    g = view(st.buf.branch_gate, 1:1)
    matvec!(g, w, view(st.h, 1:w.K), m.ids0)
    return g
end

# The output `rmsnorm(a) .* wa .* sigmoid(g[1]) .+ rmsnorm(b) .* wb` of a block with two
# branches (no norm for a weight `NoNorm()`, no `sigmoid` factor for `g = nothing`), which
# the residual step forms itself (`residual!`) rather than reading it from `st.o`.
struct BranchSum{A, W, G}
    a::A
    wa::W
    b::A
    wb::W
    g::G
end

residual!(st::ModelState, m::Model, s::Sublayer, nxt, a::BranchSum) =
    residual_norm_add!(st.x, st.h, a.a, a.wa, a.b, a.wb, s.post, nxt.pre, s.scale, m.eps; gate = a.g, post_eps = post_norm_eps(s, m))
# Formed into `st.o` only for an observer.
observe_middle(observe, name, i, a::BranchSum, st, m) =
    observe === no_observe || observe(name, i, norm_add!(view(st.o, eachindex(a.a)), a.a, a.wa, a.b, a.wb, m.eps; gate = a.g))

"""
    DeltaNetSpec(nk, nv, dk, dv, kw; sigmoid_gate = false)

The shape of a gated delta-net mixer: `nk` key heads of `dk` values (queries alike), `nv`
value heads of `dv` values (value head `h` reads key head `h % nk`), and a causal
convolution of width `kw` over the queries, keys and values. The output gate is `silu`
of the projection `z`, or with `sigmoid_gate` its `sigmoid`.
"""
struct DeltaNetSpec
    nk::Int
    nv::Int
    dk::Int
    dv::Int
    kw::Int
    sigmoid_gate::Bool
end
DeltaNetSpec(nk, nv, dk, dv, kw; sigmoid_gate = false) = DeltaNetSpec(nk, nv, dk, dv, kw, sigmoid_gate)

conv_channels(s::DeltaNetSpec) = 2 * s.nk * s.dk + s.nv * s.dv
projection_rows(s::DeltaNetSpec) = conv_channels(s) + s.nv * s.dv + 2 * s.nv

"""
    GatedDeltaNet{S}(proj, conv, dt_bias, a, norm, out)

A recurrent mixer (the gated delta rule, one position at a time), with spec `S` (a
[`DeltaNetSpec`](@ref)) as a type parameter. `proj` is a weight or a tuple of weights whose
outputs, one after another, are the queries, keys and values (`conv_channels(S)`), the
output gate `z` (`nv × dv`), and the per-head `beta` and `alpha` (`nv` each). The queries,
keys and values go through the causal convolution `conv` (`kw` taps per channel) and
SiLU; queries and keys are L2-normalized per head; `delta_step!` updates the state with
decay `exp(softplus(alpha + dt_bias) * a)` and `sigmoid(beta)`; its output is normalized
per value head times `norm`, times `silu(z)`, and projected by `out`.
"""
struct GatedDeltaNet{S, P <: Tuple, W <: QWeight, V}
    proj::P
    conv::V
    dt_bias::V
    a::V
    norm::V
    out::W
    function GatedDeltaNet{S}(proj::P, conv::V, dt_bias::V, a::V, norm::V, out::W) where {S, P <: Tuple, W <: QWeight, V}
        S isa DeltaNetSpec || throw(ArgumentError(lazy"the spec must be a DeltaNetSpec, got $(typeof(S))"))
        iszero(S.nv % S.nk) || throw(ArgumentError(lazy"$(S.nv) value heads do not share $(S.nk) key heads evenly"))
        rows = sum(w -> w.M, proj)
        rows == projection_rows(S) || throw(DimensionMismatch(lazy"the projections give $rows rows; the spec needs $(projection_rows(S))"))
        length(conv) == S.kw * conv_channels(S) || throw(DimensionMismatch(lazy"conv has $(length(conv)) taps; $(conv_channels(S)) channels of $(S.kw) need $(S.kw * conv_channels(S))"))
        length(dt_bias) == length(a) == S.nv || throw(DimensionMismatch(lazy"dt_bias and a need $(S.nv) values"))
        length(norm) == S.dv || throw(DimensionMismatch(lazy"norm needs $(S.dv) values"))
        out.K == S.nv * S.dv || throw(DimensionMismatch(lazy"out takes $(out.K) values, the heads give $(S.nv * S.dv)"))
        return new{S, P, W, V}(proj, conv, dt_bias, a, norm, out)
    end
end
GatedDeltaNet{S}(proj::QWeight, args...) where {S} = GatedDeltaNet{S}((proj,), args...)

spec(::GatedDeltaNet{S}) where {S} = S
head(d::GatedDeltaNet) = Matvec(first(d.proj))
tail_weight(d::GatedDeltaNet) = d.out
middle_name(::GatedDeltaNet) = "final_output"
residual_name(::GatedDeltaNet) = "attn_residual"

"""
    RecurrentState(conv, s)

A recurrent mixer's per-sequence state: the convolution's previous inputs and the delta
rule's matrices. `conv_trail` and `s_trail` hold `n` further copies of each, slot `j` (from
0) being the state after the first `j` tokens of the latest chunk (see [`enable_trail!`](@ref));
they are empty until then.
"""
struct RecurrentState{C}
    conv::C
    s::C
    conv_trail::C
    s_trail::C
end

RecurrentState(conv, s) = RecurrentState(conv, s, similar(conv, 0), similar(s, 0))

free_arrays!(r::RecurrentState) = foreach(free_arrays!, (r.conv, r.s, r.conv_trail, r.s_trail))

# The number of chunk positions whose states the trail holds.
trail_slots(r::RecurrentState) = length(r.s_trail) ÷ length(r.s)
clear_recurrent!(r::RecurrentState) = (fill!(r.conv, 0); fill!(r.s, 0); nothing)

state_for(d::GatedDeltaNet, nctx::Int, cache, to_device, chunk::Int = 1) =
let S = spec(d)
    RecurrentState(to_device(zeros(Float32, (S.kw - 1) * conv_channels(S))), to_device(zeros(Float32, S.nv * S.dk * S.dv)))
end

buffers(d::GatedDeltaNet, ::RecurrentState) =
let S = spec(d)
    (y = projection_rows(S), mix = conv_channels(S), att = S.nv * S.dv)
end

function middle!(d::GatedDeltaNet, r::RecurrentState, st, m, pos)
    S = spec(d)
    buf = st.buf
    rest_projections!(buf.y, d.proj, st, m)
    C = conv_channels(S)
    nq = S.nk * S.dk
    nvd = S.nv * S.dv
    mix = view(buf.mix, 1:C)
    conv_step!(mix, view(buf.y, 1:C), r.conv, d.conv, S.kw, silu)
    l2norm!(view(mix, 1:2nq), view(mix, 1:2nq), m.eps, S.dk)
    att = view(buf.att, 1:nvd)
    z = view(buf.y, (C + 1):(C + nvd))
    beta = view(buf.y, (C + nvd + 1):(C + nvd + S.nv))
    alpha = view(buf.y, (C + nvd + S.nv + 1):(C + nvd + 2S.nv))
    delta_step!(
        att, r.s, view(mix, 1:nq), view(mix, (nq + 1):2nq), view(mix, (2nq + 1):C),
        alpha, beta, d.dt_bias, d.a, S.nk, S.nv, S.dk, S.dv,
    )
    rmsnorm!(att, att, d.norm, m.eps, S.dv; gate = z, act = S.sigmoid_gate ? sigmoid : silu)
    return att
end

"""
    Snapshot

The part of a [`ModelState`](@ref)'s sequence state that cannot be rolled back by position,
copied on the device: every recurrent mixer's state (`RecurrentState`) and every sliding
window's ring of keys and values (a `KVCache` with fewer slots than the state's `nctx`,
whose old slots are overwritten as the sequence advances). It does not copy the caches that
hold every position (`nslots == nctx`): a position attends only to positions at or before
it, so they are rolled back by running the sequence again from the earlier position, as
long as nothing else has written the positions up to the snapshot's own. Make one with
[`snapshot`](@ref), refill it with [`snapshot!`](@ref), apply it with [`restore!`](@ref).
"""
struct Snapshot{S}
    saved::S
end

"""
    snapshot(st::ModelState; host = false) -> Snapshot

Copies the state's non-rollbackable parts (see [`Snapshot`](@ref)) as they are now, which
is the state after the tokens run so far. Allocates device memory for the copy, as much as
the recurrent states and sliding-window rings together; `release!` frees it. With `host`,
the copy is in host memory instead; [`snapshot!`](@ref) and [`restore!`](@ref) move it
to and from the device.
"""
snapshot(st::ModelState; host::Bool = false) = Snapshot(saved_state((st.states, st.aux), st.nctx, host ? Array : copy))

"""
    snapshot_nbytes(st::ModelState) -> Int

The bytes of one [`Snapshot`](@ref) of `st`; zero when every part of its state rolls back by position.
"""
function snapshot_nbytes(st::ModelState)
    n = Ref(0)
    saved_state((st.states, st.aux), st.nctx, a -> (n[] += sizeof(a); a))
    return n[]
end

"""
    snapshot!(snap::Snapshot, st::ModelState) -> snap

Overwrites `snap` with the state's current non-rollbackable parts; `snap` must come from a
state with the same model and `nctx`.
"""
snapshot!(snap::Snapshot, st::ModelState) = (transfer_state!(snap.saved, (st.states, st.aux)); snap)

"""
    restore!(st::ModelState, snap::Snapshot) -> st

Puts the non-rollbackable parts of `st` back as `snap` holds them. The state is then as
after the tokens that were run when `snap` was taken, provided the caches that hold every
position still hold those tokens' keys and values at their positions: run the next token
at the snapshot's position, which overwrites the later positions before anything reads them.
A snapshot of a state of another layout (another model, or a dory2 state of another loop count) is a
`DimensionMismatch`, as is refilling one from such a state with [`snapshot!`](@ref).
"""
restore!(st::ModelState, snap::Snapshot) = (transfer_state!((st.states, st.aux), snap.saved); st)

release!(snap::Snapshot) = (free_arrays!(snap.saved); nothing)

"""
    enable_trail!(st::ModelState, n) -> st

Makes every chunk run through `st` leave the recurrent states after each of its first `n`
positions' predecessors: slot `j` of a mixer's trail is its state after the chunk's first
`j` tokens (`j = 0` is the state the chunk started from), for `j < n`. [`rollback!`](@ref)
puts a slot back as the state. Allocates the slots (as much device memory as `n` copies of
the recurrent states); `release!(st)` frees them. A sliding-window ring of keys and values
needs no trail when `n` is at most the state's `chunk`: a chunk of at most `chunk` positions,
the most `prefill!` runs at once, never overwrites a key a later query reads. A larger `n`
on a state with such a ring throws `ArgumentError`. A state outside the blocks (`st.aux`) has its
own trail slots.
"""
function enable_trail!(st::ModelState, n::Integer)
    n > 0 || throw(ArgumentError(lazy"n = $n must be positive"))
    chunk = isnothing(st.pre) ? 1 : st.pre.chunk
    # A ring of `nslots = window + chunk - 1` cells holds position `p` in cell `p mod nslots`.
    # Verifying a chunk of `n` positions `p0:p0+n-1` writes them all; the rejected ones (all but
    # the first `j`, `j >= 0`) overwrite positions `p0+j-nslots : p0+n-1-nslots`. The next run
    # restarts at `p0+j`, whose query sees positions `p0+j-window+1 : p0+j`, and later queries
    # see only newer ones. No overwritten position is seen when `p0+n-1-nslots < p0+j-window+1`
    # for every `j >= 0`, that is `nslots >= window + n - 1`, i.e. `n <= chunk`. The restarted
    # run then rewrites the rejected positions' cells before any query reads them. A kernel may
    # load cells outside the window, but it masks them.
    n <= chunk || !has_ring(st.states, st.nctx) || throw(ArgumentError(lazy"a trail of n = $n positions exceeds the state's chunk of $chunk, but its sliding-window ring holds only window + $chunk - 1 positions: use a Snapshot or a state with a larger chunk"))
    foreach(v -> map!(x -> grow_trail(x, n), v, v), st.states)
    isnothing(st.aux) || grow_trail(st.aux, n)
    # Recorded chunks write the trail arrays they were recorded with.
    isnothing(st.graphs) || foreach(c -> c.exec = nothing, st.graphs.chunks)
    return st
end

# The device bytes `grow_trail(x, n)` adds to the trails in `x`.
trail_bytes(r::RecurrentState, n) = trail_slots(r) >= n ? 0 : n * (sizeof(r.conv) + sizeof(r.s)) - sizeof(r.conv_trail) - sizeof(r.s_trail)
trail_bytes(::AbstractArray{<:Number}, n) = 0
trail_bytes(t::Union{Tuple, AbstractArray}, n) = sum(x -> trail_bytes(x, n), t; init = 0)
trail_bytes(_, n) = 0

has_ring(c::KVCache, nctx) = c.nslots < nctx
has_ring(t::Union{Tuple, AbstractArray}, nctx) = any(s -> has_ring(s, nctx), t)
has_ring(_, nctx) = false

function grow_trail(r::RecurrentState, n)
    trail_slots(r) >= n && return r
    free_arrays!(r.conv_trail)
    free_arrays!(r.s_trail)
    return RecurrentState(r.conv, r.s, similar(r.conv, n * length(r.conv)), similar(r.s, n * length(r.s)))
end
grow_trail(t::Tuple, n) = map(x -> grow_trail(x, n), t)
grow_trail(s, n) = s

"""
    rollback!(st::ModelState, j) -> st

Puts the recurrent states back as they were after the first `j` tokens of the latest chunk
([`enable_trail!`](@ref)). The caches that hold every position need no rollback: running
the next token at the position after those `j` overwrites the later ones before anything
reads them.
"""
rollback!(st::ModelState, j::Integer) = (foreach(v -> foreach(x -> rollback_to!(x, j), v), st.states); isnothing(st.aux) || rollback_to!(st.aux, j); st)

function rollback_to!(r::RecurrentState, j)
    0 <= j < trail_slots(r) || throw(ArgumentError(lazy"no trail slot $j: the trail holds $(trail_slots(r)) slots"))
    for (state, trail) in ((r.conv, r.conv_trail), (r.s, r.s_trail))
        copyto!(state, 1, trail, j * length(state) + 1, length(state))
    end
    return nothing
end
rollback_to!(t::Tuple, j) = foreach(x -> rollback_to!(x, j), t)
rollback_to!(_, j) = nothing

"""
    save_trail!(st::ModelState, j) -> st

Copies the recurrent states as they are into slot `j` of their trails ([`enable_trail!`](@ref)), so that
[`rollback!`](@ref)`(st, j)` puts them back after steps have changed them. The next chunk run through `st` overwrites
the slots of its positions.
"""
save_trail!(st::ModelState, j::Integer) = (foreach(v -> foreach(x -> save_to!(x, j), v), st.states); isnothing(st.aux) || save_to!(st.aux, j); st)

function save_to!(r::RecurrentState, j)
    0 <= j < trail_slots(r) || throw(ArgumentError(lazy"no trail slot $j: the trail holds $(trail_slots(r)) slots"))
    for (state, trail) in ((r.conv, r.conv_trail), (r.s, r.s_trail))
        copyto!(trail, j * length(state) + 1, state, 1, length(state))
    end
    return nothing
end
save_to!(t::Tuple, j) = foreach(x -> save_to!(x, j), t)
save_to!(_, j) = nothing

saved_state(a::AbstractArray, nctx, dup) = eltype(a) <: Number ? throw(ArgumentError("unexpected device array in a block state")) : map(s -> saved_state(s, nctx, dup), a)
saved_state(t::Union{Tuple, NamedTuple}, nctx, dup) = map(s -> saved_state(s, nctx, dup), t)
saved_state(r::RecurrentState, nctx, dup) = RecurrentState(dup(r.conv), dup(r.s))
saved_state(c::KVCache, nctx, dup) = c.nslots < nctx ? KVCache(dup(c.k), dup(c.v), c.nslots) : nothing
saved_state(::Nothing, nctx, dup) = nothing
saved_state(s, nctx, dup) = throw(ArgumentError(lazy"no snapshot rule for a block state of type $(typeof(s))"))

# A state of another layout, such as a dory2 state of another loop count, has other numbers of layer states. The whole
# layout is checked before anything is copied, so a mismatch leaves the destination as it was.
const STATE_LAYOUT = "a snapshot holds the state of one model and loop count; it transfers only to and from a state of the same"
same_layout(a::AbstractArray, b::AbstractArray) = axes(a) == axes(b) && all(((x, y),) -> same_layout(x, y), zip(a, b))
same_layout(a::Union{Tuple, NamedTuple}, b::Union{Tuple, NamedTuple}) = length(a) == length(b) && all(((x, y),) -> same_layout(x, y), zip(a, b))
same_layout(a, b) = !(a isa Union{AbstractArray, Tuple, NamedTuple} || b isa Union{AbstractArray, Tuple, NamedTuple})
function transfer_state!(dst::AbstractArray, src::AbstractArray)
    same_layout(dst, src) || throw(DimensionMismatch(STATE_LAYOUT))
    foreach(transfer_state!, dst, src)
    return nothing
end
function transfer_state!(dst::Union{Tuple, NamedTuple}, src::Union{Tuple, NamedTuple})
    same_layout(dst, src) || throw(DimensionMismatch(STATE_LAYOUT))
    foreach(transfer_state!, dst, src)
    return nothing
end
transfer_state!(dst::RecurrentState, src::RecurrentState) = (copyto!(dst.conv, src.conv); copyto!(dst.s, src.s); nothing)
transfer_state!(dst::KVCache, src::KVCache) = (copyto!(dst.k, src.k); copyto!(dst.v, src.v); nothing)
# A cache that holds every position is not part of a snapshot.
transfer_state!(::KVCache, ::Nothing) = nothing
transfer_state!(::Nothing, ::KVCache) = nothing
transfer_state!(::Nothing, ::Nothing) = nothing

"""
    SequenceSave

The whole sequence state of a [`ModelState`](@ref) after its first `len` positions, copied to host
memory: what [`save_sequence`](@ref) returns and [`load_sequence!`](@ref) puts back. Unlike a [`Snapshot`](@ref),
it holds the caches that hold every position (their first `len` positions), so a state that
has since run other sequences can return to this one.
"""
struct SequenceSave{S}
    saved::S
    len::Int
end

# The host copy of the first `units` elements of `a`.
host_prefix(a::AbstractVector, units::Integer) = copyto!(Vector{eltype(a)}(undef, units), 1, a, 1, units)
# Counting copies: the elements are tallied and `a` returned.
struct ByteCount
    n::Base.RefValue{Int}
end
host_prefix(c::ByteCount, a::AbstractVector, units::Integer) = (c.n[] += units * sizeof(eltype(a)); a)

# Units of `cache_data(a)` per position of a cache of `nslots` positions.
position_units(a, nslots) = length(cache_data(a)) ÷ nslots

# `take(array, units)` returns a host copy of `array`'s first `units` elements (`host_prefix`), or counts them.
sequence_state(a::AbstractArray, nctx, len, take) = eltype(a) <: Number ? throw(ArgumentError("unexpected device array in a block state")) : map(s -> sequence_state(s, nctx, len, take), a)
sequence_state(t::Union{Tuple, NamedTuple}, nctx, len, take) = map(s -> sequence_state(s, nctx, len, take), t)
sequence_state(r::RecurrentState, nctx, len, take) = RecurrentState(take(r.conv, length(r.conv)), take(r.s, length(r.s)))
sequence_state(::Nothing, nctx, len, take) = nothing
sequence_state(s, nctx, len, take) = throw(ArgumentError(lazy"no sequence save rule for a block state of type $(typeof(s))"))
# A cache that holds every position saves the first `len`; a ring saves all its slots.
function sequence_state(c::KVCache, nctx, len, take)
    n = c.nslots < nctx ? c.nslots : len
    return KVCache(rewrap(c.k, take(cache_data(c.k), n * position_units(c.k, c.nslots))), rewrap(c.v, take(cache_data(c.v), n * position_units(c.v, c.nslots))), c.nslots)
end
rewrap(::AbstractVector, data) = data
rewrap(c::BlockRows, data) = BlockRows(c.fmt, data)

restore_sequence!(dst::AbstractArray, src::AbstractArray) = (foreach(restore_sequence!, dst, src); nothing)
restore_sequence!(dst::Union{Tuple, NamedTuple}, src::Union{Tuple, NamedTuple}) = (foreach(restore_sequence!, dst, src); nothing)
restore_sequence!(dst::RecurrentState, src::RecurrentState) = (copyto!(dst.conv, src.conv); copyto!(dst.s, src.s); nothing)
restore_sequence!(::Nothing, ::Nothing) = nothing
function restore_sequence!(dst::KVCache, src::KVCache)
    for (d, s) in ((dst.k, src.k), (dst.v, src.v))
        copyto!(cache_data(d), 1, cache_data(s), 1, length(cache_data(s)))
    end
    return nothing
end

"""
    save_sequence(st::ModelState, len) -> SequenceSave

Copies `st`'s sequence state after its first `len` positions to host memory. `st` must hold exactly
the sequence of those `len` tokens, as after running them.
"""
save_sequence(st::ModelState, len::Integer) = SequenceSave(sequence_state((st.states, st.aux), st.nctx, len, host_prefix), Int(len))

"""
    load_sequence!(st::ModelState, save::SequenceSave) -> st

Puts `st` back as it was when `save` was made, so that it can continue from position `save.len`.
`st` must come from the same model, `nctx` and cache formats.
"""
load_sequence!(st::ModelState, save::SequenceSave) = (restore_sequence!((st.states, st.aux), save.saved); st)

"""
    sequence_nbytes(st::ModelState, len) -> Int

The host bytes `save_sequence(st, len)` takes.
"""
function sequence_nbytes(st::ModelState, len::Integer)
    c = ByteCount(Ref(0))
    sequence_state((st.states, st.aux), st.nctx, len, (a, n) -> host_prefix(c, a, n))
    return c.n[]
end

"""
    host_snapshot(snap::Snapshot) -> Snapshot

A copy of `snap` in host memory.
"""
host_snapshot(snap::Snapshot) = Snapshot(saved_state(snap.saved, typemax(Int), Array))

"""
    save_nbytes(save) -> Int

The bytes of host memory a [`SequenceSave`](@ref) or a [`Snapshot`](@ref) takes.
"""
save_nbytes(s::Union{SequenceSave, Snapshot}) = tree_nbytes(s.saved)
tree_nbytes(a::AbstractArray) = isbitstype(eltype(a)) ? sizeof(a) : sum(tree_nbytes, a; init = 0)
tree_nbytes(t::Union{Tuple, NamedTuple}) = sum(tree_nbytes, t; init = 0)
tree_nbytes(r::RecurrentState) = tree_nbytes(r.conv) + tree_nbytes(r.s)
tree_nbytes(c::KVCache) = tree_nbytes(cache_data(c.k)) + tree_nbytes(cache_data(c.v))
tree_nbytes(::Nothing) = 0
