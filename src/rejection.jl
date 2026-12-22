# Speculative sampling: a proposal `d` drawn from the draft distribution `q` is kept with
# probability `min(1, p(d) / q(d))` against the target's distribution `p` at its position; at
# the first proposal not kept, the token is drawn from `max(p - q, 0)` normalized instead, and
# when every proposal is kept, from the target's distribution after the last. The tokens so
# chosen are distributed as draws from `p` one position after another. Both distributions are
# those of `sample!` (`sample_probs!`): penalties, top-k, top-p, min-p and the temperature.

"""
    Rejection(params::SamplingParams, logits, nmax; seed)

The samplers and device buffers for `nmax` proposals: `target` for the target's
distributions (`nmax + 1` positions) and its draws, `draft` for the draft head's. `logits`
is a device vector of the vocabulary's length, used for its backend and size.
"""
struct Rejection{S <: Sampler, V}
    target::S
    draft::S
    p::V
    q::V
    scratch::V
    raw::V   # the target's logits before the penalties, for a redraw under a constraint
    redraw::V   # the distribution of that redraw
    nmax::Int
    vocab::Int
end

function Rejection(params::SamplingParams, logits::AbstractVector, nmax::Integer; seed::Integer)
    params.temperature > 0 || throw(ArgumentError("sampling needs a temperature above zero; decode greedily otherwise"))
    needs_chain(params) && throw(ArgumentError("the sampler runs on the host and has no distribution to reject against"))
    V = length(logits)
    f(n) = fill!(similar(logits, Float32, n), 0.0f0)
    # The draft's stream is another stream of the same seed.
    return Rejection(
        Sampler(params, logits; seed), Sampler(params, logits; seed = mix64(UInt64(seed) + 1)),
        f(V * (nmax + 1)), f(V * max(nmax, 1)), f(V), f(V), f(V), Int(nmax), V,
    )
end

row(r::Rejection, buf, j) = view(buf, ((j - 1) * r.vocab + 1):(j * r.vocab))

# A token drawn from the distribution `probs` (into `out[1]`) with the stream of `s`.
function draw_from_probs!(out, probs, scratch, s::Sampler)
    scratch .= log.(probs)
    step = s.step
    s.step += 1
    return draw!(out, scratch, s, false, -Inf32, step; inv_temp = 1.0f0)
end

"""
    propose!(out, r::Rejection, i, logits, history = ()) -> out

The draft head's distribution for proposal `i` from its `logits` (which the penalties
change), kept in `r`, and a token drawn from it into `out[1]`.
"""
function propose!(out, r::Rejection, i::Integer, logits, history = ())
    q = row(r, r.q, i)
    sample_probs!(q, logits, r.draft, history)
    return draw_from_probs!(out, q, r.scratch, r.draft)
end

"""
    propose_point!(r::Rejection, i, token)

Records `token` as proposal `i` of a drafter that has no distribution of its own (a lookup in
the token history): its distribution is the point mass at `token`, so [`verify!`](@ref) keeps
it with probability `p(token)` and otherwise draws from the target's distribution without it.
"""
function propose_point!(r::Rejection, i::Integer, token::Integer)
    q = row(r, r.q, i)
    fill!(q, 0.0f0)
    fill!(view(q, (token + 1):(token + 1)), 1.0f0)
    return nothing
end

"""
    propose_sparse!(r::Rejection, i, ids, probs)

Records proposal `i`'s distribution as one that is `probs[c]` at token `ids[c]` (0-based, device
vectors of equal length, the ids distinct) and zero at every other token: a drafter that
proposes from a few candidates, as DFlash's selector does.
"""
function propose_sparse!(r::Rejection, i::Integer, ids, probs)
    length(ids) == length(probs) || throw(DimensionMismatch(lazy"$(length(ids)) ids but $(length(probs)) probabilities"))
    q = row(r, r.q, i)
    fill!(q, 0.0f0)
    scatter_values!(q, ids, probs)
    return nothing
end

@kernel function scatter_kernel!(y, ids, vals)
    c = @index(Global, Linear)
    y[ids[c] + 1] = vals[c]
end

# `y[ids[c] + 1] = vals[c]` for every `c`, on the device.
scatter_values!(y, ids, vals) = (scatter_kernel!(get_backend(y), 64)(y, ids, vals; ndrange = length(ids)); y)

# A uniform number in [0, 1) from the stream of `s` (one per call).
function uniform!(s::Sampler)
    s.step += 1
    return Float64(mix64(mix64(s.seed ⊻ 0x5851f42d4c957f2d) + s.step) >> 11) * 2.0^-53
end

"""
    verify!(out, r::Rejection, logits, proposals, history = (); constraint = nothing) -> (kept, token)

Checks `proposals` (host ids; fewer than `r.nmax` is fine) made by [`propose!`](@ref)
against the target's `logits`, `length(proposals) + 1` positions of the vocabulary's length one after
another on the device: the first position follows the token before the first proposal. Returns
how many proposals are kept and the token that follows them (a draw from the target's
distribution, or the residual one). `history` holds the ids before the first proposal, for
the penalties. `out` is a device vector of at least one id, scratch for the draws.

With a `constraint` (see [`constrained_now`](@ref)) the tokens must be ones it allows, by the rule of
llama.cpp's `common_sampler_sample_and_accept_n_rejection`. At each position where the constraint holds, the
sampler first draws from its own distribution `p` over all tokens (the filters and temperature included).
If the draw is allowed, a proposal is checked against `p` with the disallowed tokens removed and the rest
rescaled; if not, against the distribution of a redraw that applies the constraint before the sampler's
filters, as the head-off path does with `resample!`. So a token the filters leave out of `p` can still be
chosen at a position whose draw was not allowed, and the tokens chosen follow the mixture of the two,
that of decoding without the head. A proposal is kept with probability `min(1, p(d) / q(d))`, never when
`q(d)` is 0; else the token comes from the residual `max(p - q, 0)`, or is the sampler's draw when the
residual is empty. The position after the last proposal takes the draw, redrawn when it is not allowed.
The random stream is used in this order at a position: the draw, the redraw if the draw was not allowed,
the acceptance number, the number for the residual. Every token returned is passed to
[`take_token!`](@ref) in order, and the proposals after one that ends generation are not kept.
"""
function verify!(out, r::Rejection, logits, proposals, history = (); constraint = nothing)
    k = length(proposals)
    k <= r.nmax || throw(ArgumentError(lazy"$k proposals but the Rejection holds $(r.nmax)"))
    length(logits) >= (k + 1) * r.vocab || throw(DimensionMismatch(lazy"logits has $(length(logits)) values, $(k + 1) positions need $((k + 1) * r.vocab)"))
    penalized = has_penalties(r.target.params)
    for j in 1:(k + 1)
        h = penalized ? vcat(history, proposals[1:(j - 1)]) : history
        pj = row(r, r.p, j)
        masked = !isnothing(constraint) && constrained_now(constraint)
        masked && copyto!(r.raw, row(r, logits, j))
        sample_probs!(pj, row(r, logits, j), r.target, h)
        # The token after the proposals, or the one a position falls back to, as the sampler would choose it.
        function target_token()
            token = draw_from_probs!(out, pj, r.scratch, r.target)
            token = Int(Array(view(out, 1:1))[1])
            masked && !token_allowed(constraint, token) && return redraw!(out, r, h, constraint)
            return token
        end
        if j > k
            token = target_token()
            isnothing(constraint) || take_token!(constraint, token)
            return k, token
        end
        d = proposals[j]
        # Under a constraint the distribution a proposal is checked against depends on the sampler's own draw first,
        # as in `common_sampler_sample`: when that draw from `p` is allowed, it is `p` with the disallowed tokens
        # removed and the rest rescaled; when it is not, it is the distribution of the redraw, which applies the
        # constraint before the sampler's filters. The draw is the token chosen if the proposal is not kept and the
        # residual is empty.
        chosen = -1
        if masked
            chosen = draw_from_probs!(out, pj, r.scratch, r.target)
            chosen = Int(Array(view(out, 1:1))[1])
            if token_allowed(constraint, chosen)
                words, offset, _ = token_mask(constraint)
                mask_probabilities!(pj, words, offset)
                pj ./= sum(pj)
            else
                chosen = redraw!(out, r, h, constraint)
                copyto!(pj, r.redraw)
            end
        end
        pd = Array(view(pj, (d + 1):(d + 1)))[1]
        qd = Array(view(row(r, r.q, j), (d + 1):(d + 1)))[1]
        # A proposal the head could not have drawn (q = 0) is never kept.
        if qd > 0 && uniform!(r.target) * qd < pd
            ended = isnothing(constraint) ? false : take_token!(constraint, d)
            ended && return j - 1, d
            continue
        end
        p = Array(pj)
        q = Array(row(r, r.q, j))
        residual = max.(Float64.(p) .- Float64.(q), 0.0)
        total = sum(residual)
        if total > 0
            target = uniform!(r.target) * total
            token = something(findfirst(>(target), cumsum(residual)), findlast(>(0), residual)) - 1
        elseif masked
            token = chosen
        else
            # Equal distributions keep every proposal; a total of zero is rounding.
            residual = Float64.(p)
            target = uniform!(r.target) * sum(residual)
            token = something(findfirst(>(target), cumsum(residual)), findlast(>(0), residual)) - 1
        end
        isnothing(constraint) || take_token!(constraint, token)
        return j - 1, token
    end
    error("unreachable")
end

# A token drawn from the target's logits (`r.raw`, before the penalties) with the constraint applied first and
# the sampler's filters after it, which is what the sampler falls back to when its own choice is not allowed.
function redraw!(out, r::Rejection, history, constraint)
    words, offset, allowed = token_mask(constraint)
    apply_token_mask!(r.raw, words, offset)
    sample_probs!(r.redraw, r.raw, r.target, history; allowed)
    draw_from_probs!(out, r.redraw, r.scratch, r.target)
    return Int(Array(view(out, 1:1))[1])
end
