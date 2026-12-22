# The feed-forward blocks of nemochonk: a squared ReLU with a clamp (`ReluSqFFN`) and a mixture of
# experts that works in a latent space beside a shared block of the same kind (`LatentMoE`).
# Every expert is on the device.

"""
    relusq_clamp(x)

The activation of nemochonk's feed-forward blocks and experts: `relu(16 tanh(x / 16))²`
(llama.cpp's `build_relu_clamp` followed by `ggml_sqr`, clamp 16).
"""
@inline relusq_clamp(x) = (y = max(16.0f0 * tanh(x / 16.0f0), 0.0f0); y * y)

"""
    ReluSqFFN(up, down)

A feed-forward block without a gate: `down (relusq_clamp.(up h))`.
"""
struct ReluSqFFN{U <: QWeight, D <: QWeight}
    up::U
    down::D
    function ReluSqFFN(up::U, down::D) where {U <: QWeight, D <: QWeight}
        down.K == up.M || throw(DimensionMismatch(lazy"down takes $(down.K) values, up gives $(up.M)"))
        return new{U, D}(up, down)
    end
end

# `out = down (relusq_clamp.(up h))`; `act` holds the activations and `mm!(y, w, x)` the products of the columns.
function relusq_ffn!(out, f::ReluSqFFN, h, act, mm!)
    mm!(act, f.up, h)
    act .= relusq_clamp.(act)
    mm!(out, f.down, act)
    return out
end

# The smallest sum of the selected experts' probabilities that weights are divided by (the smallest
# normal `Float16`, as llama.cpp's `build_moe_ffn` clamps it).
const LATENT_MOE_SUM_MIN = 6.103515625f-5

# One workgroup per column `t` (logits `t * E .+ (1:E)`, selections `t * K .+ (1:K)`), one logit per
# lane: `K` rounds of a workgroup argmax (ties to the lower expert) of `sigmoid(logit) + bias`, each
# removing its winner; then lane 1 gives the weights `sigmoid(logit)` of the winners divided by their sum
# (at least `LATENT_MOE_SUM_MIN`) and times `scale`.
@kernel function route_sigmoid_kernel!(ids, rw, logits, bias, scale, ::Val{E}, ::Val{K}, ::Val{WG}) where {E, K, WG}
    li = @index(Local, Linear)
    t = @index(Group, Linear) - 1
    vals = @localmem Float32 (WG,)
    idxs = @localmem Int32 (WG,)
    seli = @localmem Int32 (K,)
    v = li <= E ? sigmoid(logits[t * E + li]) + bias[li] : -Inf32
    for r in 1:K
        vals[li] = v
        idxs[li] = li % Int32
        @synchronize
        s = WG ÷ 2
        while s >= 1
            if li <= s
                v2 = vals[li + s]
                i2 = idxs[li + s]
                if v2 > vals[li] || (v2 == vals[li] && i2 < idxs[li])
                    vals[li] = v2
                    idxs[li] = i2
                end
            end
            @synchronize
            s ÷= 2
        end
        win = idxs[1]
        li == 1 && (seli[r] = win)
        @synchronize
        li == win && (v = -Inf32)
    end
    if li == 1
        total = 0.0f0
        for j in 1:K
            total += sigmoid(logits[t * E + seli[j]])
        end
        total = max(total, LATENT_MOE_SUM_MIN)
        for j in 1:K
            e = seli[j]
            ids[t * K + j] = e - one(Int32)
            rw[t * K + j] = sigmoid(logits[t * E + e]) / total * scale
        end
    end
end

"""
    route_sigmoid_topk!(ids, rw, logits, bias, scale; n = length(logits)) -> ids

Expert routing on the device with sigmoid gating: with `p = sigmoid.(logits)`, the `k = length(ids)` experts of
largest `p .+ bias` (0-based ids into `ids`, largest first, the lower expert among equal scores), and their weights
`p[id] / max(Σ p[selected], 6.1035156f-5) * scale` into `rw`. The bias only chooses experts. At most 1024 experts. With
`n < length(logits)`, `logits` holds columns of `n` experts' logits, routed each on its own, and `ids` and `rw` hold `k`
values per column.
"""
function route_sigmoid_topk!(ids::DenseVec{Int32}, rw::DenseVec{Float32}, logits::DenseVec{Float32}, bias::DenseVec{Float32}, scale::Real; n::Integer = length(logits))
    E = Int(n)
    T, rem = divrem(length(logits), E)
    E > 0 && iszero(rem) || throw(ArgumentError(lazy"length(logits) = $(length(logits)) is not a multiple of n = $E"))
    k = length(ids) ÷ T
    1 <= k <= E || throw(ArgumentError(lazy"cannot select $k of $E experts"))
    E <= 1024 || throw(ArgumentError(lazy"$E experts; route_sigmoid_topk! takes at most 1024"))
    length(ids) == k * T || throw(DimensionMismatch(lazy"ids has $(length(ids)) values for $T columns"))
    length(rw) == k * T || throw(DimensionMismatch(lazy"rw has $(length(rw)) values for $k experts of $T columns"))
    length(bias) == E || throw(DimensionMismatch(lazy"bias has $(length(bias)) values for $E experts"))
    backend = get_backend(logits)
    wg = max(nextpow(2, E), default_reduction_width(backend))
    route_sigmoid_kernel!(backend, wg)(ids, rw, logits, bias, Float32(scale), Val(E), Val(k), Val(wg); ndrange = wg * T)
    return ids
end

"""
    LatentMoE(router, bias, latent_down, up_exps, down_exps, routed_norm, latent_up, shared::ReluSqFFN; k = 10, scale = 3.16f0)

A mixture of experts on a latent projection of the input, beside a shared feed-forward block, as llama.cpp's `nemochonk`
builds it (`build_moe`). The block reads two inputs: the `shortcut` (the layer's `moe_read`) gives the router's logits
(`router`, one row per expert) and the latent vector `latent_down shortcut`, and the normalized stream `h` is the input of
`shared`. The `k` experts of largest `sigmoid(logit) + bias` ([`route_sigmoid_topk!`](@ref), `scale` times the
weights normalized over them) each compute `down_e (relusq_clamp.(up_e latent))`; their weighted sum is
normalized by `routed_norm` (RMS) and projected back by `latent_up`, and added to `shared h`.
`up_exps` and `down_exps` hold every expert's matrix one after another; they may differ in format. With `offload` (an
`ExpertLayer`, src/offload.jl) they are the slots of its pool, and a block routes, breaks for the experts and then computes.
[`count_experts!`](@ref) switches on a tally of the experts the decode steps choose.
"""
struct LatentMoE{R <: QWeight, B, L <: QWeight, U <: QWeight, D <: QWeight, V, P <: QWeight, S <: ReluSqFFN, O}
    router::R
    bias::B
    latent_down::L
    up_exps::U
    down_exps::D
    routed_norm::V
    latent_up::P
    shared::S
    k::Int
    scale::Float32
    counts::Base.RefValue{Any}  # the device tally of `count_experts!`, or `nothing`
    offload::O                  # the block's `ExpertLayer` when its experts are offloaded, else `nothing`
    function LatentMoE(router::R, bias::B, latent_down::L, up_exps::U, down_exps::D, routed_norm::V, latent_up::P, shared::S; k::Integer = 10, scale::Real = 3.16f0, offload = nothing) where {R <: QWeight, B, L <: QWeight, U <: QWeight, D <: QWeight, V, P <: QWeight, S <: ReluSqFFN}
        E, n = router.M, router.K
        d, F = latent_down.M, up_exps.M
        latent_down.K == n || throw(DimensionMismatch(lazy"latent_down takes $(latent_down.K) values, the router $n"))
        up_exps.K == d || throw(DimensionMismatch(lazy"up_exps takes $(up_exps.K) values, the latent vector has $d"))
        down_exps.K == F && down_exps.M == d || throw(DimensionMismatch(lazy"down_exps is $(down_exps.M) × $(down_exps.K); $F values to $d are needed"))
        latent_up.K == d && latent_up.M == n || throw(DimensionMismatch(lazy"latent_up is $(latent_up.M) × $(latent_up.K); $d values to $n are needed"))
        shared.up.K == n && shared.down.M == n || throw(DimensionMismatch(lazy"the shared block maps $(shared.up.K) values to $(shared.down.M); $n to $n are needed"))
        length(routed_norm) == d || throw(DimensionMismatch(lazy"routed_norm has $(length(routed_norm)) values for $d"))
        length(bias) == E || throw(DimensionMismatch(lazy"bias has $(length(bias)) values for $E experts"))
        for (name, w) in (("up_exps", up_exps), ("down_exps", down_exps))
            ne = n_experts(w.fmt, w.data, w.K, w.M)
            ne == E || !isnothing(offload) && ne >= E || throw(DimensionMismatch(lazy"$name holds $ne experts, the router scores $E"))
        end
        1 <= k <= E || throw(ArgumentError(lazy"cannot route to $k of $E experts"))
        return new{R, B, L, U, D, V, P, S, typeof(offload)}(router, bias, latent_down, up_exps, down_exps, routed_norm, latent_up, shared, Int(k), Float32(scale), Ref{Any}(nothing), offload)
    end
end

latent_size(moe::LatentMoE) = moe.latent_down.M

# Scratch for `tokens` positions at once: the router's logits, the experts' choice, the latent vector, the
# experts' activations and outputs, their weighted sum, and the shared block's activations and output.
buffers(moe::LatentMoE, ::Nothing; tokens::Integer = 1) = latent_moe_buffers(
    moe.router.M, moe.router.K, latent_size(moe), moe.up_exps.M, moe.k, moe.shared.up.M,
    isnothing(moe.offload) ? nothing : moe.offload.npred; tokens,
)

# `buffers` of a layer of `E` experts of `F` rows, `k` of them routed, on streams of `n` values, latents of `d` and a shared
# block of `shared` rows; `npred` is the experts an offloaded layer predicts (`nothing`: the layer is on the device).
function latent_moe_buffers(E, n, d, F, k, shared, npred; tokens::Integer = 1)
    base = (
        lm_logits = E * tokens, lm_ids = (Int32, k * tokens), lm_rw = k * tokens, lm_latent = d * tokens, lm_act = F * k * tokens,
        lm_stage = d * k * tokens, lm_acc = d * tokens, lm_sact = shared * tokens, lm_shared = n * tokens,
    )
    isnothing(npred) && return base
    np = npred * min(tokens, COLS_MAX)
    return merge(base, (lm_sids = (Int32, k * tokens), lm_e2s = (Int32, E), lm_pred = (Int32, np), lm_pred_rw = np, lm_pred_x = n))
end

buffers(f::ReluSqFFN, ::Nothing; tokens::Integer = 1) = (lm_sact = f.up.M * tokens,)

# One position's output into `out` from the normalized stream `h` and the `shortcut`, with the scratch of `buffers`.
function latent_moe_column!(out, moe::LatentMoE, h, shortcut, buf, eps, ids0)
    E, d, F, k = moe.router.M, latent_size(moe), moe.up_exps.M, moe.k
    logits = view(buf.lm_logits, 1:E)
    ids = view(buf.lm_ids, 1:k)
    rw = view(buf.lm_rw, 1:k)
    matvec!(logits, moe.router, shortcut, ids0)
    route_sigmoid_topk!(ids, rw, logits, moe.bias, moe.scale)
    latent = view(buf.lm_latent, 1:d)
    matvec!(latent, moe.latent_down, shortcut, ids0)
    a = view(buf.lm_act, 1:(F * k))
    matvec_gather!(moe.up_exps.fmt, a, moe.up_exps.data, latent, ids, d, F, 0)
    a .= relusq_clamp.(a)
    acc = view(buf.lm_acc, 1:d)
    matvec_gather_routed!(moe.down_exps.fmt, view(buf.lm_stage, 1:(d * k)), acc, moe.down_exps.data, a, ids, rw, F, d, F)
    rmsnorm!(acc, acc, moe.routed_norm, eps, d)
    matvec!(out, moe.latent_up, acc, ids0)
    shared = view(buf.lm_shared, eachindex(out))
    relusq_ffn!(shared, moe.shared, h, view(buf.lm_sact, 1:(moe.shared.up.M)), (y, w, x) -> matvec!(y, w, x, ids0))
    out .+= shared
    return out
end

# The experts the next routed layer chooses, predicted for each of the first `P` positions from the residual streams `x`
# that enter this layer's FFN (`S * n` values per position, `S` the streams of `read`): the next layer's own read of the
# streams (`read`, its stream weights and norm) into `xn`, then its router (`router`, its sigmoid scores' `bias` and
# `scale`), `npred` experts per position into `pred`. `pred_rw` receives their weights, which only `route_sigmoid_topk!`
# needs: what is fetched ahead depends on the choice alone. `logits` holds one position's scores.
function predict_next!(pred, pred_rw, logits, xn, read, router, bias, scale, x, n, npred, P, ids0)
    w = nstreams(read) * n
    for t in 1:P
        r = ((t - 1) * npred + 1):(t * npred)
        read!(xn, read, view(x, ((t - 1) * w + 1):(t * w)), n)
        matvec!(logits, router, xn, ids0)
        route_sigmoid_topk!(view(pred, r), view(pred_rw, r), logits, bias, scale)
    end
    return pred
end

# The block's output for `T` positions (at most `COLS_MAX`) with offloaded experts into `out`, each as `latent_moe_column!`
# computes it: the routers first, then the break (src/offload.jl), which leaves the slots of the chosen experts in
# `buf.lm_sids`, then each position's experts. What does not depend on the experts (the latent vectors and the
# shared block) is computed between the point the break publishes the ids and the wait for the experts. A layer followed by
# another routed layer (`predicts`) also predicts that layer's experts there from the residual streams `x` (`predict_next!`),
# and the break fetches those it ranks best ahead (`buf.lm_pred`).
function latent_moe_offloaded!(out, moe::LatentMoE, h, shortcut, x, buf, eps, ids0, T)
    E, n, d, F, k = moe.router.M, moe.router.K, latent_size(moe), moe.up_exps.M, moe.k
    cols(v, w, t) = view(v, ((t - 1) * w + 1):(t * w))
    logits = view(buf.lm_logits, 1:E)
    for t in 1:T
        matvec!(logits, moe.router, cols(shortcut, n, t), ids0)
        route_sigmoid_topk!(cols(buf.lm_ids, k, t), cols(buf.lm_rw, k, t), logits, moe.bias, moe.scale)
    end
    ob = (; ids = buf.lm_ids, sids = buf.lm_sids, pred = buf.lm_pred, e2s = buf.lm_e2s)
    layer = moe.offload
    offload_publish!(layer, ob, T)
    predicts(layer, T) && predict_next!(
        buf.lm_pred, buf.lm_pred_rw, logits, view(buf.lm_pred_x, 1:n), layer.next_prenorm, layer.next_router, layer.next_bias, layer.next_escale,
        x, n, layer.npred, predicted_positions(layer, T), ids0,
    )
    for t in 1:T
        matvec!(cols(buf.lm_latent, d, t), moe.latent_down, cols(shortcut, n, t), ids0)
        relusq_ffn!(cols(buf.lm_shared, n, t), moe.shared, cols(h, n, t), view(buf.lm_sact, 1:(moe.shared.up.M)), (y, w, x) -> matvec!(y, w, x, ids0))
    end
    offload_break!(layer, ob, T)
    for t in 1:T
        a = view(buf.lm_act, 1:(F * k))
        sids = cols(buf.lm_sids, k, t)
        matvec_gather!(moe.up_exps.fmt, a, moe.up_exps.data, cols(buf.lm_latent, d, t), sids, d, F, 0)
        a .= relusq_clamp.(a)
        acc = cols(buf.lm_acc, d, t)
        matvec_gather_routed!(moe.down_exps.fmt, view(buf.lm_stage, 1:(d * k)), acc, moe.down_exps.data, a, sids, cols(buf.lm_rw, k, t), F, d, F)
        rmsnorm!(acc, acc, moe.routed_norm, eps, d)
        o = cols(out, n, t)
        matvec!(o, moe.latent_up, acc, ids0)
        o .+= cols(buf.lm_shared, n, t)
    end
    return out
end

@kernel function count_experts_kernel!(counts, ids)
    i = @index(Global)
    counts[ids[i] + 1] += 1
end

"""
    count_experts!(moe::LatentMoE, on::Bool) -> moe

With `on`, the block tallies the experts each decode step and each position of a chunk chooses, from a zeroed tally; without, it drops the tally. A
step with a tally makes one more small launch; a state with step graphs refuses to step while a block counts, so count with `graphs = false`.
"""
function count_experts!(moe::LatentMoE, on::Bool)
    if on
        c = similar(moe.bias, Int32, moe.router.M)
        fill!(c, 0)
        moe.counts[] = c
    else
        moe.counts[] = nothing
    end
    return moe
end

"""
    expert_counts(moe::LatentMoE) -> Vector{Int}

The tally of [`count_experts!`](@ref) on the host: how often each expert (1-based) was chosen.
"""
function expert_counts(moe::LatentMoE)
    c = moe.counts[]
    isnothing(c) && throw(ArgumentError("the block is not counting: call count_experts!(moe, true) first"))
    return Int.(Array(c))
end

counting_kind(v::AbstractVector{<:Tuple{Sublayer{<:NCBlock{<:Any, <:LatentMoE}}}}) = any(l -> !isnothing(only(l).block.ffn.counts[]), v)

# Adds the experts `ids` of one decode step to the tally, if there is one. The ids of one step are distinct, so the
# launch's items write distinct counters.
function tally_experts!(moe::LatentMoE, ids)
    c = moe.counts[]
    isnothing(c) && return nothing
    count_experts_kernel!(get_backend(c), length(ids))(c, ids; ndrange = length(ids))
    return nothing
end

# Adds the experts of `T` positions, `moe.k` ids each from the start of `ids`, one launch per position: an expert may
# recur across positions.
function tally_positions!(moe::LatentMoE, ids, T)
    isnothing(moe.counts[]) && return nothing
    k = moe.k
    for t in 0:(T - 1)
        tally_experts!(moe, view(ids, (t * k + 1):((t + 1) * k)))
    end
    return nothing
end
