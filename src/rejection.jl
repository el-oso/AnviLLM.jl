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
        f(V * (nmax + 1)), f(V * max(nmax, 1)), f(V), Int(nmax), V,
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
    verify!(out, r::Rejection, logits, proposals, history = ()) -> (kept, token)

Checks `proposals` (host ids; fewer than `r.nmax` is fine) made by [`propose!`](@ref)
against the target's `logits`, `length(proposals) + 1` positions of the vocabulary's length one after
another on the device: the first position follows the token before the first proposal. Returns
how many proposals are kept and the token that follows them (a draw from the target's
distribution, or the residual one). `history` holds the ids before the first proposal, for
the penalties. `out` is a device vector of at least one id, scratch for the draws.
"""
function verify!(out, r::Rejection, logits, proposals, history = ())
    k = length(proposals)
    k <= r.nmax || throw(ArgumentError(lazy"$k proposals but the Rejection holds $(r.nmax)"))
    length(logits) >= (k + 1) * r.vocab || throw(DimensionMismatch(lazy"logits has $(length(logits)) values, $(k + 1) positions need $((k + 1) * r.vocab)"))
    penalized = has_penalties(r.target.params)
    for j in 1:(k + 1)
        h = penalized ? vcat(history, proposals[1:(j - 1)]) : history
        sample_probs!(row(r, r.p, j), row(r, logits, j), r.target, h)
    end
    for j in 1:k
        d = proposals[j]
        pd = Array(view(row(r, r.p, j), (d + 1):(d + 1)))[1]
        qd = Array(view(row(r, r.q, j), (d + 1):(d + 1)))[1]
        uniform!(r.target) * qd < pd && continue
        p = Array(row(r, r.p, j))
        q = Array(row(r, r.q, j))
        residual = max.(Float64.(p) .- Float64.(q), 0.0)
        total = sum(residual)
        # Equal distributions keep every proposal; a total of zero is rounding.
        iszero(total) && (residual = Float64.(p); total = sum(residual))
        target = uniform!(r.target) * total
        token = something(findfirst(>(target), cumsum(residual)), findlast(>(0), residual))
        return j - 1, token - 1
    end
    draw_from_probs!(out, row(r, r.p, k + 1), r.scratch, r.target)
    return k, Int(Array(view(out, 1:1))[1])
end
