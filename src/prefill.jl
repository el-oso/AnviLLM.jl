# Prompt chunks: `prefill!` runs up to `chunk` positions through the model at once, with
# matrix products (`matmul!`) and chunk attention (`chunk_attention!`) in place of the
# per-position matvecs and attention, and leaves the sequence state as a run of `forward!`
# over the same tokens would: every position's keys and values in the caches and the last
# position's logits in `st.logits`.
#
# Each block with a chunk path has `chunk_rows` (the rows its first operations write per
# token into `y`), `chunk_packed` (the `packed` length its products need), `chunk_head!` (its
# first operations on the first normalized copy) and `chunk_middle!` (like `middle!`: the last
# product's input, or `nothing` when it has written the block's output to `o` itself); it may
# name scratch vectors (`chunk_buffers`, as `buffers` does) and expert routing (`chunk_experts`).

"""
    PrefillBuffers

A state's buffers for chunks of up to `chunk` positions: the residual stream `x`, its
normalized copies `h` and a block's output `o` (`chunk` columns of `n` values each), the
blocks' first outputs `y` and attention outputs `att`, the packed activations of
`matmul!` (`packed`), the chunk's token ids and positions on the device, the blocks' scratch
vectors by name (`buf`) and the slots of expert routing (`slots`, or `nothing`). `int8` is whether the chunk's
products take the int8 product where [`prompt_route`](@ref) gives it. With layers to
`capture` (0-based, ascending), `cap` holds `chunk` columns of `length(capture) * n` values:
the residual stream entering each of those layers, in `capture` order; else `cap` is `nothing`.
"""
struct PrefillBuffers{V, P, I, B <: NamedTuple, S, C}
    x::V
    h::V
    o::V
    y::V
    att::V
    packed::P
    rows::I
    pos::I
    buf::B
    slots::S
    chunk::Int
    parts::Int
    int8::Bool
    capture::Vector{Int}
    cap::C
end

function free_arrays!(p::PrefillBuffers)
    foreach(free_arrays!, (p.x, p.h, p.o, p.y, p.att, p.packed, p.rows, p.pos, p.cap, values(p.buf)...))
    isnothing(p.slots) || free_arrays!(p.slots)
    return nothing
end

chunk_rows(b) = throw(ArgumentError(lazy"prompt chunks are not implemented for $(nameof(typeof(b))) blocks"))
chunk_att(b) = 0
chunk_buffers(b, chunk) = (;)
# `chunk_buffers` of a block in a state of `nctx` positions.
chunk_buffers(b, chunk, nctx) = chunk_buffers(b, chunk)
chunk_experts(b) = (0, 0)
chunk_packed(b, chunk, parts) = maximum(w -> matmul_scratch_length(w.fmt, w.K, chunk; parts), chunk_weights(b))

chunk_rows(a::Attention) = projection_rows(spec(a))
chunk_att(a::Attention) = spec(a).hd * spec(a).nh
chunk_weights(a::Attention) = (a.proj..., a.wo)

chunk_rows(g::GLU) = 2 * g.gate.M
chunk_weights(g::GLU) = (g.gate, g.up, g.down)
# The activations `act.(gate, up)` of up to `COLS_MAX` tokens, formed apart for `matvec_cols!`.
chunk_buffers(g::GLU, chunk) = (glu_act = g.down.K * min(chunk, COLS_MAX),)

# The weights of a block that `chunk_matmul!` multiplies, and those of the output head's own products: the ones
# whose measured route can be `matmul_few!`, which needs the chunk's `few` scratch.
few_weights(b) = chunk_weights(b)
few_weights(::MoE) = ()
few_weights(p::Parallel) = (few_weights(p.a)..., few_weights(p.b)..., (isnothing(p.gate) ? () : (p.gate,))...)
head_few_weights(pre) = ()

# The router's products take two parts whatever the state's `parts`: they choose the experts.
chunk_rows(::MoE) = 0
chunk_experts(moe::MoE) = (moe.router.M, moe.k)
chunk_packed(moe::MoE, chunk, parts) = max(
    matmul_scratch_length(moe.router.fmt, moe.router.K, chunk; parts = 2),
    matmul_scratch_length(moe.gate_up.fmt, moe.gate_up.K, moe.k * chunk; parts),
    matmul_scratch_length(moe.down.fmt, moe.down.K, moe.k * chunk; parts),
)
function chunk_buffers(moe::MoE, chunk)
    E, n, F, S = moe.router.M, moe.router.K, moe.down.K, moe.k * chunk
    # `act` holds one position's activations: only the position-by-position paths use it (the tile path
    # fuses the activation into `matmul_experts!`).
    base = (logits = E * chunk, ids = (Int32, S), rw = S, gu = 2F * S, act = F * moe.k, stage = n * S)
    isnothing(moe.offload) && return base
    np = moe.offload.npred * min(chunk, COLS_MAX)
    return merge(base, (sids = (Int32, S), e2s = (Int32, E), pred = (Int32, np), pred_rw = np, pred_x = n))
end

chunk_rows(d::GatedDeltaNet) = projection_rows(spec(d))
chunk_att(d::GatedDeltaNet) = spec(d).nv * spec(d).dv
chunk_weights(d::GatedDeltaNet) = (d.proj..., d.out)
chunk_buffers(d::GatedDeltaNet, chunk) =
let S = spec(d)
    (qk = 2 * S.nk * S.dk * chunk, mixv = S.nv * S.dv * chunk, gates = 2 * S.nv * chunk)
end

chunk_rows(p::Parallel) = max(chunk_rows(p.a), chunk_rows(p.b))
chunk_att(p::Parallel) = max(chunk_att(p.a), chunk_att(p.b))
chunk_experts(p::Parallel) = max.(chunk_experts(p.a), chunk_experts(p.b))
chunk_packed(p::Parallel, chunk, parts) = max(
    chunk_packed(p.a, chunk, parts), chunk_packed(p.b, chunk, parts),
    isnothing(p.gate) ? 0 : matmul_scratch_length(p.gate.fmt, p.gate.K, chunk; parts),
)
function chunk_buffers(p::Parallel, chunk)
    own = (branch_a = p.n * chunk, branch_b = p.n * chunk)
    isnothing(p.gate) || (own = merge(own, (branch_gate = chunk,)))
    return merge_buffers(merge_buffers(chunk_buffers(p.a, chunk), chunk_buffers(p.b, chunk)), own)
end

# The attention shapes among a block's parts.
attention_specs(b) = ()
attention_specs(a::Attention) = (spec(a),)
attention_specs(p::Parallel) = (attention_specs(p.a)..., attention_specs(p.b)...)

# The attention buffers of chunks of more than `SHORT_MAX` positions: on a backend with
# `tensor_chunk_overflow`, the flag `tensor_chunk_attention!` sets for a value it cannot attend
# in Float16, which `prefill!` reads; for block caches read with one part on a backend with
# `mma_products`, the staging of `chunk_attention!` (`STAGE_POSITIONS` positions of the widest
# layer).
function chunk_staging(blocks, chunk, parts, cache_k, cache_v, backend)
    chunk > SHORT_MAX || return (;)
    flag = tensor_chunk_overflow(backend) ? (tc_overflow = (UInt32, 1),) : (;)
    parts == 1 && (cache_k isa KVBlockFormat || cache_v isa KVBlockFormat) || return flag
    specs = [s for b in blocks for s in attention_specs(b)]
    mma_products(backend) && !isempty(specs) || return flag
    W = maximum(s -> s.hd * s.nkv, specs)
    acc = maximum(s -> chunk_acc_length(chunk, s.nh, s.hd), specs)
    return merge(flag, (stage_k = (Float16, STAGE_POSITIONS * W), stage_v = (Float16, STAGE_POSITIONS * W), stage_acc = acc))
end

function prefill_buffers(m::Model, to_device, chunk::Int, parts::Int; int8::Bool = false, cache_k = F16Format(), cache_v = F16Format(), nctx::Int = 0, capture::Vector{Int} = Int[])
    blocks = [s.block for kind in m.kinds for layer in kind for s in layer]
    ncopies = max(1, maximum(s -> length(s.pre), (s for kind in m.kinds for layer in kind for s in layer)))
    rows = maximum(chunk_rows, blocks)
    att = maximum(chunk_att, blocks)
    # The output head's tile product takes `packed` for chunks of up to `SHORT_MAX` positions (`chunk_logits!`).
    out = matmul_scratch_length(m.output.w.fmt, m.output.w.K, min(chunk, SHORT_MAX); parts)
    packed = max(maximum(b -> chunk_packed(b, chunk, parts), blocks), head_packed(m.output.pre, chunk, parts), out)
    spec(s) = s isa Integer ? (Float32, Int(s)) : (s[1], Int(s[2]))
    named = foldl(merge_buffers, (chunk_buffers(b, chunk, nctx) for b in blocks); init = (;))
    backend, Tf = get_backend(m.ids0), min(chunk, SHORT_MAX)
    named = merge_buffers(named, chunk_staging(blocks, chunk, parts, cache_k, cache_v, backend))
    # A product of up to `SHORT_MAX` positions takes `matmul_few!` only as its measured route.
    few = max(
        maximum(b -> few_route_scratch(few_weights(b), Tf, backend), blocks),
        few_route_scratch((m.output.w, head_few_weights(m.output.pre)...), Tf, backend),
    )
    few > 0 && (named = merge(named, (few = (Int8, few),)))
    buf = map(s -> to_device(zeros(spec(s)...)), named)
    E, k = foldl((a, b) -> max.(a, b), (chunk_experts(b) for b in blocks); init = (0, 0))
    slots = iszero(E) ? nothing : ExpertSlots(to_device, E, k, chunk)
    n = m.nembd
    z(len) = to_device(zeros(Float32, len))
    return PrefillBuffers(
        z(m.streams * n * chunk), z(ncopies * n * chunk), z(n * chunk), z(max(rows, 1) * chunk), z(max(att, 1) * chunk),
        to_device(zeros(Float16, packed)), to_device(zeros(Int32, chunk)), to_device(zeros(Int32, chunk)), buf, slots, chunk, parts, int8,
        capture, isempty(capture) ? nothing : z(length(capture) * n * chunk),
    )
end

# The scratch the output head's own products need beyond the blocks'.
head_packed(pre, chunk, parts) = 0

"""
    prompt_route(pre, w::QWeight, T) -> Symbol

The path `chunk_matmul!` takes for the product of `w` with `T` columns of a prompt chunk whose scratch is `pre`:
`:cols` on a backend without `has_chunk_matmul`, the path [`product_route`](@ref) gives up to `SHORT_MAX` columns,
and beyond them `:tile8` (`matmul!` with `int8 = true`) when `pre.int8`, the backend has the int8 product of
`w.fmt` and [`int8_shape`](@ref) takes the shape, else `:tile`.
"""
function prompt_route(pre, w::QWeight, T::Integer)
    backend = get_backend(w.data)
    has_chunk_matmul(backend) || return :cols
    T <= SHORT_MAX && return product_route(w, T, backend)
    return pre.int8 && has_int8_matmul(w.fmt, backend) && int8_shape(backend, w.M, T) ? :tile8 : :tile
end

# `y[t * ldy + yoff .+ (1:w.M)] = w * x[t * w.K .+ (1:w.K)]` for the chunk's `T` tokens, with the scratch `pre` (the
# `packed`, `parts`, `int8` and `buf` of `PrefillBuffers`), by the path `prompt_route` gives (`stored` goes to
# `dflash_product!`).
chunk_matmul!(pre, y, w::QWeight, x, T; ldy = w.M, yoff = 0, stored = false) =
if !has_chunk_matmul(get_backend(y))
    cols_project!(y, w, view(x, 1:(w.K * T)), T; ldy, yoff)
elseif T <= SHORT_MAX
    dflash_product!(y, w, view(x, 1:(w.K * T)), T, (; packed = pre.packed, act = nothing, few = get(pre.buf, :few, nothing)); ldy, yoff, parts = pre.parts, stored)
else
    matmul!(y, w.data, view(x, 1:(w.K * T)), w.fmt, w.K, w.M; parts = pre.parts, packed = pre.packed, ldy, yoff, int8 = prompt_route(pre, w, T) === :tile8)
end

# A product of `T` columns through `chunk_matmul!` with a prompt chunk's scratch `pre`, and through `cols_project!`
# without one (a decode step).
chunk_project!(::Nothing, y, w::QWeight, x, T; ldy = w.M, yoff = 0) = cols_project!(y, w, x, T; ldy, yoff)
chunk_project!(pre, y, w::QWeight, x, T; ldy = w.M, yoff = 0) = chunk_matmul!(pre, y, w, x, T; ldy, yoff)

# A gated block's activations `act.(x, u)`, formed by the product that takes them.
struct Gated{V, A}
    x::V
    u::V
    act::A
end
function chunk_matmul!(pre::PrefillBuffers, y, w::QWeight, a::Gated, T; ldy = w.M, yoff = 0)
    x = view(a.x, 1:(w.K * T))
    u = view(a.u, 1:(w.K * T))
    if has_chunk_matmul(get_backend(y)) && T <= SHORT_MAX
        scratch = (; packed = pre.packed, act = pre.buf.glu_act, few = get(pre.buf, :few, nothing))
        return dflash_product!(y, w, x, T, scratch; ldy, yoff, parts = pre.parts, pair = (u, a.act))
    end
    if T <= COLS_MAX || !has_chunk_matmul(get_backend(y))
        for t0 in 0:COLS_MAX:(T - 1)
            nc = min(COLS_MAX, T - t0)
            cols = (t0 * w.K + 1):((t0 + nc) * w.K)
            act = view(pre.buf.glu_act, 1:(w.K * nc))
            act .= a.act.(view(x, cols), view(u, cols))
            matvec_cols!(view(y, (t0 * ldy + 1):length(y)), w, act, nc; ldy, yoff)
        end
        return y
    end
    return matmul!(y, w.data, x, w.fmt, w.K, w.M; parts = pre.parts, packed = pre.packed, ldy, yoff, pair = (u, a.act), int8 = prompt_route(pre, w, T) === :tile8)
end

# The first projection, into each token's column of `projection_rows` values.
# The first projection, into each token's column of `chunk_rows` values.
chunk_head!(pre::PrefillBuffers, b::Union{Attention, GatedDeltaNet}, T) = chunk_matmul!(pre, pre.y, first(b.proj), pre.h, T; ldy = chunk_rows(b))

# The projections after the first, into each token's column of `chunk_rows` values after it.
function chunk_rest_projections!(pre::PrefillBuffers, b, T)
    off = first(b.proj).M
    for w in Base.tail(b.proj)
        chunk_matmul!(pre, pre.y, w, pre.h, T; ldy = chunk_rows(b), yoff = off)
        off += w.M
    end
    return nothing
end

chunk_head!(pre::PrefillBuffers, p::Parallel, T) = chunk_head!(pre, p.a, T)

# `gate h` and `up h` into the first `2 gate.M * T` values of `y`. Up reads the activations gate's product stored.
function chunk_head!(pre::PrefillBuffers, g::GLU, T)
    M = g.gate.M
    chunk_matmul!(pre, view(pre.y, 1:(M * T)), g.gate, pre.h, T)
    chunk_matmul!(pre, view(pre.y, (M * T + 1):(2M * T)), g.up, pre.h, T; stored = few_stored(g.gate, g.up, T, get_backend(pre.y), nothing))
    return nothing
end

chunk_middle!(g::GLU, ::Nothing, st, m, p, T) =
    Gated(view(st.pre.y, 1:(g.gate.M * T)), view(st.pre.y, (g.gate.M * T + 1):(2g.gate.M * T)), g.act)

chunk_middle!(moe::MoE, ::Nothing, st, m, p, T) = (chunk_moe!(view(st.pre.o, 1:(moe.router.K * T)), moe, st, m, T); nothing)

function chunk_middle!(par::Parallel, (sa, sb), st, m, p, T)
    pre = st.pre
    n = par.n
    ya = view(pre.buf.branch_a, 1:(n * T))
    yb = view(pre.buf.branch_b, 1:(n * T))
    chunk_branches!(ya, yb, par.a, sa, par.b, sb, st, m, p, T)
    gate = chunk_gate_logits!(pre, par.gate, T)
    norm_add!(view(pre.o, 1:(n * T)), ya, par.post_a, yb, par.post_b, m.eps; n, gate)
    return nothing
end

# Both branches' outputs over the chunk; as for one position (`branches!`), the first overlaps the wait
# for offloaded experts.
function chunk_branches!(ya, yb, a, sa, b, sb, st, m, p, T)
    chunk_branch!(ya, a, sa, st, m, p, T)
    chunk_branch!(yb, b, sb, st, m, p, T)
    return nothing
end
function chunk_branches!(ya, yb, a, sa, moe::MoE{<:Any, <:Any, <:Any, <:Any, <:Any, <:ExpertLayer}, ::Nothing, st, m, p, T)
    if T <= COLS_MAX
        chunk_moe!(yb, moe, st, m, T, () -> chunk_branch!(ya, a, sa, st, m, p, T))
    else
        chunk_branch!(ya, a, sa, st, m, p, T)
        chunk_branch!(yb, moe, nothing, st, m, p, T)
    end
    return nothing
end

# A `Parallel`'s gate logits over the chunk, one per token, or `nothing` without a gate.
chunk_gate_logits!(pre::PrefillBuffers, ::Nothing, T) = nothing
function chunk_gate_logits!(pre::PrefillBuffers, w::QWeight, T)
    g = view(pre.buf.branch_gate, 1:T)
    chunk_matmul!(pre, g, w, pre.h, T)
    return g
end

# A recurrent state's trail, or the state itself (the kernels' mark for no trail) when it has none.
trail_or(trail, state) = isempty(trail) ? state : trail

# The delta net over the chunk, position by position within each kernel: the convolution
# (`conv_chunk!`, queries and keys apart from values), the queries' and keys' norms, the
# delta rule (`delta_chunk!`), and the gated norm.
function chunk_middle!(d::GatedDeltaNet, r::RecurrentState, st, m, p, T)
    S = spec(d)
    pre = st.pre
    chunk_rest_projections!(pre, d, T)
    R = projection_rows(S)
    C = conv_channels(S)
    nq = S.nk * S.dk
    nvd = S.nv * S.dv
    y = view(pre.y, 1:(R * T))
    qk = view(pre.buf.qk, 1:(2nq * T))
    v = view(pre.buf.mixv, 1:(nvd * T))
    conv_chunk!(qk, v, y, r.conv, d.conv, S.kw, silu, T; ldx = R, nqk = 2nq, trail = trail_or(r.conv_trail, r.conv))
    l2norm!(qk, qk, m.eps, S.dk)
    att = view(pre.att, 1:(nvd * T))
    delta_chunk!(att, r.s, qk, v, y, T, R, C + nvd + S.nv, C + nvd, d.dt_bias, d.a, S.nk, S.nv, S.dk, S.dv; trail = trail_or(r.s_trail, r.s), gates = view(pre.buf.gates, 1:(2S.nv * T)))
    rmsnorm!(att, att, d.norm, m.eps, S.dv; gate = y, act = S.sigmoid_gate ? sigmoid : silu, gate_cols = (R, C, S.nv))
    return att
end

# A branch's output over the chunk into `y`: its middle, then its last product.
chunk_branch!(y, blk, s, st, m, p, T) = chunk_matmul!(st.pre, y, tail_weight(blk), chunk_middle!(blk, s, st, m, p, T), T)
chunk_branch!(y, moe::MoE, ::Nothing, st, m, p, T) = chunk_moe!(y, moe, st, m, T)

# Whether `backend` runs `matmul!` and `matmul_experts!` on the tile multiplies.
mma_products(backend) = has_mma_tile(backend) && default_reduction_width(backend) == 32

# The experts' output over the chunk into `out`: the chunk's tokens routed together, their
# assignments grouped by expert (`expert_slots!`) and multiplied per expert
# (`matmul_experts!`); without the tile multiplies, or for at most `COLS_MAX` positions, one
# position at a time as `forward!` does. The latter keeps a few positions' choice of experts
# the one `forward!` makes, where `matmul_experts!`'s `Float16` parts could flip a near tie.
function chunk_moe!(out, moe::MoE, st, m, T, overlap = Returns(nothing))
    pre = st.pre
    b = pre.buf
    E, n, F, k = moe.router.M, moe.router.K, moe.down.K, moe.k
    hcopy(j) = view(pre.h, ((j - 1) * n * T + 1):(j * n * T))
    if T > COLS_MAX && !mma_products(get_backend(out)) && !isnothing(moe.offload)
        throw(ArgumentError("prompt chunks of more than $COLS_MAX positions with offloaded experts need the tile multiplies"))
    end
    if T <= COLS_MAX || !mma_products(get_backend(out))
        isnothing(moe.offload) || return moe_offloaded!(out, moe, (t, j) -> view(hcopy(j), ((t - 1) * n + 1):(t * n)), b, m, T, pre.x, overlap)
        for t in 0:(T - 1)
            col = (t * n + 1):((t + 1) * n)
            moe_column!(view(out, col), moe, j -> view(hcopy(j), col), b, m.ids0)
        end
        return out
    end
    S = k * T
    logits = view(b.logits, 1:(E * T))
    matmul!(logits, moe.router.data, hcopy(moe.r_copy), moe.router.fmt, n, E; parts = 2, packed = pre.packed)
    ids = view(b.ids, 1:S)
    rw = view(b.rw, 1:S)
    route_topk!(ids, rw, logits, moe.escale; n = E)
    isnothing(moe.offload) || offload_break!(moe.offload, b, T)
    slots = expert_slots!(pre.slots, ids, E, k, T)
    isnothing(moe.offload) || remap_tiles!(slots, b.e2s)
    gu = view(b.gu, 1:(2F * S))
    matmul_experts!(gu, moe.gate_up.data, hcopy(moe.x_copy), moe.gate_up.fmt, n, 2F, slots; gather = true, pre.parts, pre.packed)
    ys = view(b.stage, 1:(n * S))
    matmul_experts!(ys, moe.down.data, gu, moe.down.fmt, F, n, slots; glu = moe.act, pre.parts, pre.packed)
    moe_combine!(out, ys, rw, slots, n)
    return out
end

# The chunk's dense causal attention over the cache: `att` from the queries in the columns of `y`, with `scores` the
# scratch of `attention!`.
function chunk_dense_attention!(att, a::Attention, c::KVCache, st, m, p, T, y, R; scores = st.buf.scores)
    pre = st.pre
    s = spec(a)
    nq = s.hd * s.nh
    if T > SHORT_MAX && mma_products(get_backend(att))
        staging = haskey(pre.buf, :stage_k) ? (k = pre.buf.stage_k, v = pre.buf.stage_v, acc = pre.buf.stage_acc) : nothing
        chunk_attention!(att, y, R, 0, c.k, c.v, p, s.hd, s.nh, s.nkv; s.window, pre.parts, staging)
    elseif T > SHORT_MAX && tensor_chunk_attention(get_backend(att), c.k, c.v, s.window, s.hd, s.nh, s.nkv, pre.parts)
        tensor_chunk_attention!(att, y, R, 0, c.k, c.v, p, s.hd, s.nh, s.nkv, pre.parts, get_backend(att); overflow = get(pre.buf, :tc_overflow, nothing))
    else
        # Up to `COLS_MAX` positions per launch of `attention!` (its scratch holds that many),
        # or all of them where the backend attends them directly: the chunk kernel's grid
        # follows the number of positions, which for a few of them leaves most of the device
        # idle, and it needs `mma_tile`.
        group = T > COLS_MAX && direct_attention(get_backend(att), c.k, s.window, s.hd, s.nh, s.nkv) ? T : COLS_MAX
        for t0 in 0:group:(T - 1)
            n = min(group, T - t0)
            last = p + t0 + n - 1
            attention!(
                view(att, (t0 * nq + 1):((t0 + n) * nq)), view(y, (t0 * R + 1):(R * T)), c.k, c.v, scores,
                iszero(s.window) ? 0 : max(0, last - s.window + 1), last, s.hd, s.nh, s.nkv, c.nslots;
                last_from = view(pre.pos, (t0 + 1):(t0 + n)), s.window, tokens = n, qstride = R,
            )
        end
    end
    return att
end

function chunk_middle!(a::Attention, c::KVCache, st, m, p, T)
    pre = st.pre
    s = spec(a)
    R = projection_rows(s)
    chunk_rest_projections!(pre, a, T)
    nq = s.hd * s.nh
    nk = s.hd * s.nkv
    ko = s.gated ? 2nq : nq
    vo = s.values_are_keys ? ko : ko + nk
    y = view(pre.y, 1:(R * T))
    attn_heads!(
        y, R, 0, ko, vo, c.k, c.v, a.q_norm, a.k_norm, a.factors, view(pre.pos, 1:T), s.rope_base, m.eps, s.hd, s.nh, s.nkv;
        rot = s.rot, vnorm = s.vnorm, qscale = s.scale, mscale = s.rope_mscale,
    )
    att = view(pre.att, 1:(nq * T))
    chunk_dense_attention!(att, a, c, st, m, p, T, y, R)
    s.gated && sigmoid_gate!(att, y, nq, R, nq, T)
    return att
end

# The tail product of `s` on its input `a` (none when `a` is `nothing`: the block wrote `o`), the residual step over the chunk, and the
# first operations of the next sublayer `nxt` (for the output head: the last token only).
function chunk_junction!(st, m, s::Sublayer, a, nxt, T, head)
    pre = st.pre
    n = m.nembd
    x = view(pre.x, 1:(n * T))
    o = view(pre.o, 1:(n * T))
    isnothing(a) || chunk_matmul!(pre, o, tail_weight(s.block), a, T)
    residual_norm!(x, pre.h, o, s.post, nxt.pre, s.scale, m.eps; n, post_eps = post_norm_eps(s, m))
    chunk_next!(st, m, nxt, T, head)
    return nothing
end

chunk_next!(st, m, s::Sublayer, T, head) = chunk_head!(st.pre, s.block, T)
function chunk_next!(st, m, o::OutputHead, T, head)
    n = m.nembd
    head && matvec!(st.logits, o.w, view(st.pre.h, ((T - 1) * n + 1):(T * n)), m.ids0)
    return nothing
end

function chunk_sublayers!(st, m, subs::Tuple{Any, Any, Vararg}, ss::Tuple, i, p, T, head)
    s = first(subs)
    a = chunk_middle!(s.block, first(ss), st, m, p, T)
    chunk_junction!(st, m, s, a, subs[2], T, head)
    return chunk_sublayers!(st, m, Base.tail(subs), Base.tail(ss), i, p, T, head)
end

function chunk_sublayers!(st, m, subs::Tuple{Any}, ss::Tuple{Any}, i, p, T, head)
    s = only(subs)
    a = chunk_middle!(s.block, only(ss), st, m, p, T)
    if i < nlayers(m)
        with_layer((layer, _) -> chunk_junction!(st, m, s, a, first(layer), T, head), m, st.states, i + 1)
    else
        chunk_junction!(st, m, s, a, m.output, T, head)
    end
    return nothing
end

# Host-side inputs of a chunk that its launches read from the device.
before_chunk!(::Nothing, st, m, tokens, p) = nothing

function prefill_chunk!(st::ModelState, m::Model, tokens, p::Integer; logits = nothing)
    pre = st.pre
    T = length(tokens)
    copyto!(pre.rows, 1, Int32.(tokens), 1, T)
    view(pre.pos, 1:T) .= Int32(p):Int32(p + T - 1)
    # With a few positions' logits wanted, the product with every position's output gives the last one too.
    head = isnothing(logits) || T > SHORT_MAX
    before_chunk!(m.host, st, m, tokens, p)
    host_embed!(m.embed, chunk_embedding(st, m, T), tokens)
    stepping(() -> launch_chunk!(st.graphs, st, m, p, T, head), m.offload)
    isnothing(logits) || all_logits!(logits, st, m, T, head)
    return nothing
end

# The chunk's launches once its token ids and positions are on the device: for up to
# `SHORT_MAX` positions in a state with `graphs`, recorded and replayed while the chunk's
# size and `chunk_key` stay the same (see `StepGraphs`); its kernels read the positions from
# the device. A new recording follows a direct chunk. A chunk without a key, and with
# offloaded experts one of more than `COLS_MAX` positions (its breaks run on the host,
# `offload_break!`), is launched directly.
launch_chunk!(::Nothing, st, m, p, T, head) = chunk_launches!(st, m, p, T, head)
function launch_chunk!(g::StepGraphs, st, m, p, T, head)
    key = chunk_key(g.keys, p, T, head)
    (T > SHORT_MAX || T > COLS_MAX && !isnothing(m.offload) || isnothing(key)) && return chunk_launches!(st, m, p, T, head)
    backend = get_backend(m.ids0)
    c = g.chunks[T]
    if isnothing(c.exec) || key != c.key
        first_recording = isnothing(c.exec)
        chunk_launches!(st, m, p, T, head)
        c.key = map(_ -> -1, key)
        c.exec = record_step(() -> chunk_launches!(st, m, p, T, head), backend, m.offload, c.exec)
        c.key = key
        first_recording && check_recording(c, backend, "the state's first recorded chunk of $T positions")
    else
        replay_step!(c.exec, backend, m.offload, T)
    end
    return nothing
end

# The key of a recorded chunk of `T` positions from `p`: `head` and the last position's grid
# keys, or `nothing` where a grid key differs between the first position and the last. A
# chunk's launches take their grids from several of its positions (`attention!` of each group
# of `COLS_MAX` positions from the group's last, one position at a time from each, the
# indexer's groups from theirs), and grid keys never decrease with the position: with equal
# keys at both ends every position has the last one's.
function chunk_key(keys::Tuple, p, T, head)
    last = map(k -> grid_key(k, p + T - 1), keys)
    return map(k -> grid_key(k, p), keys) == last ? (Int(head), last...) : nothing
end

function chunk_launches!(st::ModelState, m::Model, p, T, head)
    pre = st.pre
    chunk_embed!(st, m, T)
    return chunk_layers!(st, m, p, T, head)
end

# Where `chunk_embed!` first writes the chunk's embeddings.
chunk_embedding(st, m, T) = view(st.pre.x, 1:(m.nembd * T))

# The chunk's embeddings into the residual `pre.x`.
function chunk_embed!(st, m, T)
    pre = st.pre
    n = m.nembd
    x = view(pre.x, 1:(n * T))
    embed_launch!(m.embed, x, view(pre.rows, 1:T), n)
    m.embed_norm && rmsnorm!(x, x, nothing, m.eps, n)
    x .*= m.embed_scale
    return nothing
end

# The normalized copies of the chunk's residual for the first sublayer.
function chunk_first_input!(st, m, s::Sublayer, T)
    pre = st.pre
    n = m.nembd
    x = view(pre.x, 1:(n * T))
    for (j, w) in enumerate(s.pre)
        rmsnorm!(view(pre.h, ((j - 1) * n * T + 1):(j * n * T)), x, w, m.eps, n)
    end
    return nothing
end

# A chunk of `T` positions from `p` after the embedding: `pre.x` holds their residual
# streams entering the first layer. The last position's logits are left in `st.logits`
# and every position's normalized output in `pre.h`, `n` values each.
function prefill_layers!(st::ModelState, m::Model, p::Integer, T::Integer; logits = nothing)
    view(st.pre.pos, 1:T) .= Int32(p):Int32(p + T - 1)
    head = isnothing(logits) || T > SHORT_MAX
    chunk_layers!(st, m, p, T, head)
    isnothing(logits) || all_logits!(logits, st, m, T, head)
    return nothing
end

# `prefill_layers!`'s launches with the positions on the device; the output head only when `head`.
function chunk_layers!(st::ModelState, m::Model, p, T, head)
    pre = st.pre
    n = m.nembd
    x = view(pre.x, 1:(n * T))
    with_layer(m, st.states, 1) do layer, _
        s = first(layer)
        chunk_first_input!(st, m, s, T)
        chunk_head!(pre, s.block, T)
    end
    for i in eachindex(m.order)
        capture_input!(pre, i - 1, T)
        with_layer((layer, ss) -> chunk_sublayers!(st, m, layer, ss, i, p, T, head), m, st.states, i)
    end
    c = m.output.softcap
    head && !iszero(c) && (st.logits .= c .* tanh.(st.logits ./ c))
    return nothing
end

# The chunk's residual stream `pre.x`, entering layer `L` (0-based), into that layer's rows of
# the captured columns when the state captures it.
capture_input!(pre::PrefillBuffers, L, T) = capture_input!(pre.cap, pre, L, T)
capture_input!(::Nothing, pre, L, T) = nothing
function capture_input!(_, pre, L, T)
    j = findfirst(==(L), pre.capture)
    isnothing(j) && return nothing
    n = length(pre.x) ÷ pre.chunk
    cols = reshape(pre.cap, length(pre.capture) * n, pre.chunk)
    view(cols, ((j - 1) * n + 1):(j * n), 1:T) .= view(reshape(pre.x, n, pre.chunk), :, 1:T)
    return nothing
end

"""
    captured(st::ModelState, T) -> AbstractMatrix

The layer inputs the state captures (`ModelState`'s `capture`) at the first `T` positions of
the last chunk `prefill!` ran: one column per position of `length(capture) * nembd` values,
the residual stream entering each captured layer before its first norm, one layer after
another in `capture` order (for layer 0, the embedding after the model's embedding norm and
scale). A `prefill!` of more than `chunk` tokens leaves its last chunk's; its `on_chunk`
sees each chunk's. The matrix shares the state's memory, so the next chunk overwrites it.
"""
function captured(st::ModelState, T::Integer)
    pre = st.pre
    (isnothing(pre) || isnothing(pre.cap)) && throw(ArgumentError("the state captures no layer inputs: make it with ModelState(m, to_device; chunk, capture)"))
    0 <= T <= pre.chunk || throw(ArgumentError(lazy"captured(st, $T): the state holds columns for chunks of at most $(pre.chunk) positions"))
    rows = length(pre.cap) ÷ pre.chunk
    return reshape(view(pre.cap, 1:(rows * T)), rows, T)
end

# The logits of a chunk of `T <= SHORT_MAX` positions: the measured route of the head's shape
# (`measured_route`), else `cols_project!`. An unmeasured head does not take the tile product's
# default: at `prefill_parts = 1` it keeps 11 bits of each value, and the logits decide acceptance.
function chunk_logits!(pre::PrefillBuffers, y, w::QWeight, x, T)
    backend = get_backend(y)
    route = has_chunk_matmul(backend) ? measured_route(w, T, backend) : nothing
    isnothing(route) && return cols_project!(y, w, x, T)
    return dflash_product!(y, w, x, T, (; packed = pre.packed, act = nothing, few = get(pre.buf, :few, nothing)); parts = pre.parts, prefer = route)
end

# Every one of the chunk's `T` positions' logits into `logits` (`vocabulary` values each,
# one after another), and the last into `st.logits`: all are products of `pre.h`'s columns, the
# last one already in `st.logits` when `head`.
function all_logits!(logits, st::ModelState, m::Model, T::Integer, head::Bool)
    n = m.nembd
    V = m.output.w.M
    length(logits) >= V * T || throw(DimensionMismatch(lazy"logits has $(length(logits)) values, $T positions need $(V * T)"))
    if T <= SHORT_MAX
        chunk_logits!(st.pre, view(logits, 1:(T * V)), m.output.w, view(st.pre.h, 1:(T * n)), T)
    else
        for t in 1:(T - 1)
            matvec!(view(logits, ((t - 1) * V + 1):(t * V)), m.output.w, view(st.pre.h, ((t - 1) * n + 1):(t * n)), m.ids0)
        end
    end
    c = m.output.softcap
    done = view(logits, 1:((head ? T - 1 : T) * V))
    iszero(c) || (done .= c .* tanh.(done ./ c))
    last = view(logits, ((T - 1) * V + 1):(T * V))
    head ? copyto!(last, st.logits) : copyto!(st.logits, last)
    return nothing
end

"""
    prefill!(st, m, tokens, pos = 0; logits = nothing, on_chunk = nothing) -> logits

Runs `tokens` at positions `pos .+ (0:length(tokens)-1)` through model `m` in chunks of the
state's `chunk` positions (see [`ModelState`](@ref)), and returns the last position's
logits (`st.logits`). The state then holds what `forward!` over the same tokens would have
left: the next `forward!` continues at position `pos + length(tokens)`. Throws
`ArgumentError` for a state made without `chunk`, positions past its `nctx`, or tokens
outside the vocabulary.

With a device vector `logits`, every position's logits go into it, `vocabulary` values
each one after another (at most `chunk` tokens); the last are still `st.logits`.
`on_chunk(st, range)` is called after each chunk with the indices of `tokens` it covered;
`st.pre.h` then holds the chunk's positions' normalized outputs, `m.nembd` values each (the
input of the output head).
"""
function prefill!(st::ModelState, m::Model, tokens::AbstractVector{<:Integer}, pos::Integer = 0; logits = nothing, on_chunk = nothing)
    pre = st.pre
    isnothing(pre) && throw(ArgumentError("the state has no chunk buffers: make it with ModelState(m, to_device; chunk)"))
    N = length(tokens)
    N > 0 || throw(ArgumentError("no tokens to run"))
    0 <= pos && pos + N <= st.nctx || throw(ArgumentError(lazy"positions $pos:$(pos + N - 1) outside the state's 0:$(st.nctx - 1)"))
    all(t -> 0 <= t < m.embed.M, tokens) || throw(ArgumentError(lazy"tokens outside the vocabulary 0:$(m.embed.M - 1)"))
    check_sync!(st.sync)
    isnothing(logits) || N <= pre.chunk || throw(ArgumentError(lazy"logits for every position need at most $(pre.chunk) tokens, got $N"))
    # Only a chunk of more than SHORT_MAX positions can take `tensor_chunk_attention!`, so shorter calls (a
    # speculative cycle's verify chunk) neither reset nor read the flag. A flag left set by a run that threw before
    # reading it does not belong to these tokens.
    tc = N > SHORT_MAX && haskey(pre.buf, :tc_overflow)
    tc && fill!(pre.buf.tc_overflow, 0)
    for c in Iterators.partition(eachindex(tokens), pre.chunk)
        prefill_chunk!(st, m, view(tokens, c), pos + (first(c) - firstindex(tokens)); logits)
        isnothing(on_chunk) || on_chunk(st, c)
    end
    tc && check_chunk_overflow!(pre.buf.tc_overflow)
    return st.logits
end

# Throws if `tensor_chunk_attention!` set the flag since it was last reset, after resetting it.
function check_chunk_overflow!(flag)
    iszero(only(Array(flag))) && return nothing
    fill!(flag, 0)
    throw(ArgumentError("prompt-chunk attention computes in Float16 and met a query or key past its range (65504) or a value that is not finite; the prompt's outputs and the state are not valid"))
end
