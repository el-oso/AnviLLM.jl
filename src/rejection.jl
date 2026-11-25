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
llama.cpp's `common_sampler_sample_and_accept_n_rejection`: the target's distribution `p` is the
sampler's, over all tokens; where the constraint holds, the probabilities of the tokens it does not allow
are set to 0 and the rest rescaled, and a proposal is kept with probability `min(1, p(d) / q(d))` of that,
else the token comes from the residual. A position whose allowed tokens have no probability, and the
position after the last proposal, draw from `p` and take the constraint's own choice (the grammar
applied before the sampler) when the draw is not allowed. Every token returned is passed to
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
        total_p = 1.0f0
        if masked
            words, offset, _ = token_mask(constraint)
            mask_probabilities!(pj, words, offset)
            total_p = sum(pj)
            total_p > 0 && (pj ./= total_p)
        end
        if masked && !(total_p > 0)
            token = redraw!(out, r, h, constraint)
            take_token!(constraint, token)
            return j - 1, token
        end
        pd = Array(view(pj, (d + 1):(d + 1)))[1]
        qd = Array(view(row(r, r.q, j), (d + 1):(d + 1)))[1]
        if uniform!(r.target) * qd < pd
            ended = isnothing(constraint) ? false : take_token!(constraint, d)
            ended && return j - 1, d
            continue
        end
        p = Array(pj)
        q = Array(row(r, r.q, j))
        residual = max.(Float64.(p) .- Float64.(q), 0.0)
        total = sum(residual)
        # Equal distributions keep every proposal; a total of zero is rounding.
        iszero(total) && (residual = Float64.(p); total = sum(residual))
        target = uniform!(r.target) * total
        token = something(findfirst(>(target), cumsum(residual)), findlast(>(0), residual)) - 1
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
