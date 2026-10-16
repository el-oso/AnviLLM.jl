# The gated delta rule block by block (the WY form), as `delta_chunk!`'s alternative measured
# in DESIGN.md ("Prompt chunks through delta nets"): within 3e-7 of `delta_step!`, 2.82 ms
# per Qwen3.8-27B layer against 1.17 for `delta_chunk!`. Loaded into the package to run:
#
#   Base.include(AnviLLM, "bench/remeasure/delta_block_form.jl")
#   AnviLLM.delta_block!(o, state, qk, v, y, T, ldy, ao, bo, dt_bias, a, nk, nv, dk, dv)
#
# with `delta_chunk!`'s arguments.

# Sum of `x[s + 1]` for `s` in `lo:hi` (0-based), read from local memory.
@inline function lds_sum(x, lo, hi)
    acc = 0.0f0
    for s in lo:hi
        acc += x[s + 1]
    end
    return acc
end
# This lane's partial dot products of its `R` state rows with each of the block's `L` rows
# of `xs` (rows `i0 .+ (1:R)` of position `t`'s `DK` values).
@inline block_dots(xs, s::NTuple{R}, i0, ::Val{DK}, ::Val{L}) where {R, DK, L} =
    ntuple(t -> pairwise_sum(ntuple(r -> @inbounds(xs[(t - 1) * (DK + 1) + i0 + r]) * s[r], Val(R))), Val(L))
@inline xor_sums(t::NTuple{N}, ic, backend) where {N} = ntuple(i -> xor_sum(t[i], ic, backend), Val(N))
# The state rows after the block: `exp(cL) s + Σ_t exp(cL - c_t) k_t u_t`, `cL - c_t` being the
# sum of the log decays after position `t`.
@inline function block_state(s::NTuple{R}, ks, ub, lgl, i0, jl, ::Val{DK}, ::Val{JB}, ::Val{L}) where {R, DK, JB, L}
    s = scale_state(s, exp(lds_sum(lgl, 0, L - 1)))
    for t in 0:(L - 1)
        wu = exp(lds_sum(lgl, t + 1, L - 1)) * ub[t * JB + jl + 1]
        s = update_state(s, rows_at(ks, t * (DK + 1) + i0, Val(R)), wu)
    end
    return s
end

# The right-hand sides `β_t (v_t - γ_t S₀ᵀk_t)` and the decayed `γ_t S₀ᵀq_t` of column `jl`.
@inline function block_rhs!(ub, qsg, v, lgl, bl, ksum::NTuple{L}, qsum::NTuple{L}, vbase, vstride, n, jl, ::Val{JB}) where {L, JB}
    ntuple(Val(L)) do t1
        t = t1 - 1
        gt = exp(lds_sum(lgl, 0, t))
        vt = t < n ? v[vbase + t * vstride] : 0.0f0
        ub[t * JB + jl + 1] = bl[t1] * (vt - gt * ksum[t1])
        qsg[t * JB + jl + 1] = gt * qsum[t1]
        nothing
    end
    return nothing
end

@kernel function delta_block_kernel!(
        o, state, qk, v, y, T, ldy, ao, bo, dt_bias, a, ::Val{NK}, ::Val{NV}, ::Val{DK}, ::Val{DV}, ::Val{JB}, ::Val{IC}, ::Val{L}, backend
    ) where {NK, NV, DK, DV, JB, IC, L}
    li = @index(Local, Linear)
    g = @index(Group, Linear) - 1
    WG = JB * IC
    # Rows of `DK + 1`: the lanes building a row of the matrices read rows of different banks.
    ks = @localmem Float32 (L * (DK + 1),)
    qs = @localmem Float32 (L * (DK + 1),)
    lgl = @localmem Float32 (L,)
    bl = @localmem Float32 (L,)
    amat = @localmem Float32 (L * L,)
    mq = @localmem Float32 (L * L,)
    ub = @localmem Float32 (L * JB,)
    qsg = @localmem Float32 (L * JB,)
    h, jb = divrem(g, DV ÷ JB)
    jl, ic = divrem(li - 1, IC)
    j = jb * JB + jl + 1
    R = DK ÷ IC
    i0 = ic * R
    sb = h * DK * DV + j
    qb = (h % NK) * DK
    s = load_rows(state, sb, i0, 1.0f0, Val(DV), Val(DK ÷ IC))
    for t0 in 0:L:(T - 1)
        n = min(L, T - t0)
        # Positions past the chunk's last are zero: no decay, no update, no output.
        for e in (li - 1):WG:(L * 2DK - 1)
            tt, rr = divrem(e, 2DK)
            half, i = divrem(rr, DK)
            val = tt < n ? qk[(t0 + tt) * 2NK * DK + half * NK * DK + qb + i + 1] : 0.0f0
            if iszero(half)
                qs[tt * (DK + 1) + i + 1] = val
            else
                ks[tt * (DK + 1) + i + 1] = val
            end
        end
        for e in (li - 1):WG:(L - 1)
            if e < n
                yt = (t0 + e) * ldy + h + 1
                lgl[e + 1] = softplus(y[yt + ao] + dt_bias[h + 1]) * a[h + 1]
                bl[e + 1] = sigmoid(y[yt + bo])
            else
                lgl[e + 1] = 0.0f0
                bl[e + 1] = 0.0f0
            end
        end
        @synchronize
        for e in (li - 1):WG:(L * L - 1)
            t, i = divrem(e, L)
            dec = exp(lds_sum(lgl, i + 1, t))
            kk = 0.0f0
            qq = 0.0f0
            for d in 1:DK
                kk = muladd(ks[t * (DK + 1) + d], ks[i * (DK + 1) + d], kk)
                qq = muladd(qs[t * (DK + 1) + d], ks[i * (DK + 1) + d], qq)
            end
            amat[e + 1] = i < t ? bl[t + 1] * dec * kk : 0.0f0
            mq[e + 1] = i <= t ? dec * qq : 0.0f0
        end
        ksum = xor_sums(block_dots(ks, s, i0, Val(DK), Val(L)), Val(IC), backend)
        qsum = xor_sums(block_dots(qs, s, i0, Val(DK), Val(L)), Val(IC), backend)
        if iszero(ic)
            block_rhs!(ub, qsg, v, lgl, bl, ksum, qsum, t0 * NV * DV + h * DV + j, NV * DV, n, jl, Val(JB))
        end
        @synchronize
        # u_t = rhs_t - Σ_{i<t} A[t, i] u_i, in place, one lane per column.
        if iszero(ic)
            for t in 1:(L - 1)
                acc = ub[t * JB + jl + 1]
                for i in 0:(t - 1)
                    acc = muladd(-amat[t * L + i + 1], ub[i * JB + jl + 1], acc)
                end
                ub[t * JB + jl + 1] = acc
            end
        end
        @synchronize
        for e in (li - 1):WG:(L * JB - 1)
            t, c = divrem(e, JB)
            if t < n
                acc = qsg[e + 1]
                for i in 0:t
                    acc = muladd(mq[t * L + i + 1], ub[i * JB + c + 1], acc)
                end
                o[(t0 + t) * NV * DV + h * DV + jb * JB + c + 1] = acc / sqrt(Float32(DK))
            end
        end
        s = block_state(s, ks, ub, lgl, i0, jl, Val(DK), Val(JB), Val(L))
        @synchronize
    end
    store_rows!(state, sb, i0, s, Val(DV))
end

function delta_block!(o, state, qk, v, y, T, ldy, ao, bo, dt_bias, a, nk, nv, dk, dv; L = 16)
    backend = get_backend(o)
    W = default_reduction_width(backend)
    ic = min(W, nextpow(2, cld(dk, 16)))
    jb = gcd(dv, 256 ÷ ic)
    delta_block_kernel!(backend, jb * ic)(
        o, state, qk, v, y, Int(T), Int(ldy), Int(ao), Int(bo), dt_bias, a,
        Val(Int(nk)), Val(Int(nv)), Val(Int(dk)), Val(Int(dv)), Val(jb), Val(ic), Val(L), backend;
        ndrange = jb * ic * nv * (dv ÷ jb)
    )
    return o
end
