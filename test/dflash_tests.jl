# A Float64 transcription of the DFlash2 drafter's graph and of its draft walk, in plain host
# Julia: weights are `M × K` matrices applied as `W * x`, tokens and positions are columns.
@testmodule DFlashRef begin
    export rmsnorm, conv, rope_neox, inject_kv, draft_block, selector_lattice, walk_drafts, topk_ids

    rmsnorm(x, w, eps) = x ./ sqrt(sum(abs2, x) / length(x) + eps) .* w
    rmsnorm(x, eps) = rmsnorm(x, 1, eps)
    silu(x) = x / (1 + exp(-x))

    # The depthwise causal convolution of one block. `x` is `E × T`; `dyn` is `2 * K * (E ÷ g) × T`
    # with the coefficient of group `gi`, tap `tap`, side `side` at row `gi + ng * (tap + K * side) + 1`;
    # `base` is `E × K × 2`. Output `t` takes `x[:, t - tap]` for the taps that stay inside the block,
    # with the weights `dyn + base` of token `t`.
    function conv(x, dyn, base, side, g)
        E, T = size(x)
        K = size(base, 2)
        ng = E ÷ g
        out = zeros(E, T)
        for t in 1:T, c in 1:E, tap in 0:(min(K, T) - 1)
            t - tap >= 1 || continue
            gi = (c - 1) ÷ g
            w = dyn[gi + ng * (tap + K * side) + 1, t] + base[c, tap + 1, side + 1]
            out[c, t] += w * x[c, t - tap]
        end
        return out
    end

    # NEOX rotation of the pairs `i`, `i + hd ÷ 2` of one head at position `pos`.
    function rope_neox(x, pos, base)
        hd = length(x)
        half = hd ÷ 2
        y = float.(x)
        for i in 0:(half - 1)
            θ = pos * base^(-2i / hd)
            a, b = x[i + 1], x[i + half + 1]
            y[i + 1] = a * cos(θ) - b * sin(θ)
            y[i + half + 1] = a * sin(θ) + b * cos(θ)
        end
        return y
    end

    headnorm(X, w, hd, eps) = reduce(hcat, rmsnorm(c, w, eps) for c in eachcol(reshape(X, hd, :)))

    # The injection of the target features of `P` positions (`feats`: `T * E × P`): per layer, the
    # keys `hd × nkv × P` (normed and rotated at `pos[p]`) and values of its `attn_k` and `attn_v`
    # applied to `rmsnorm(fc * feats) .* enc_norm`.
    function inject_kv(feats, pos, h, eps)
        map(h.layers) do L
            Ks = zeros(h.hd, h.nkv, size(feats, 2))
            Vs = zeros(h.hd, h.nkv, size(feats, 2))
            for p in axes(feats, 2)
                g = rmsnorm(h.fc * feats[:, p], h.enc_norm, eps)
                k = headnorm(L.k * g, L.k_norm, h.hd, eps)
                v = reshape(L.v * g, h.hd, h.nkv)
                for j in 1:h.nkv
                    Ks[:, j, p] = rope_neox(k[:, j], pos[p], h.rope_base)
                    Vs[:, j, p] = v[:, j]
                end
            end
            (; K = Ks, V = Vs, pos = collect(pos))
        end
    end

    # The block forward: `X` (`E × n+1`, the embeddings of `[anchor; mask × n]`) at positions
    # `pos0 .. pos0 + n`, attending to the injected cells `ctx` (from `inject_kv`) and to the whole
    # block, a key at `p0` being hidden from a query at `p1` when `p1 - p0 >= window` (a layer's `window`
    # of 0 hides nothing). Returns the block's final normed hidden rows `E × n+1`.
    function draft_block(X, pos0, ctx, h, eps)
        E, T = size(X)
        bpos = pos0 .+ (0:(T - 1))
        x = float.(X)
        for (il, L) in enumerate(h.layers)
            n = reduce(hcat, rmsnorm(c, L.attn_norm, eps) for c in eachcol(x))
            dyn_a = L.attn_conv_proj * n
            n = conv(n, dyn_a, L.attn_conv_base, 0, h.group)
            Q = L.q * n
            Kb = L.k * n
            Vb = L.v * n
            a = zeros(h.nh * h.hd, T)
            for t in 1:T
                q = headnorm(Q[:, t], L.q_norm, h.hd, eps)
                for hh in 1:h.nh
                    q[:, hh] = rope_neox(q[:, hh], bpos[t], h.rope_base)
                end
                Q[:, t] = vec(q)
            end
            Kn = zeros(h.hd, h.nkv, T)
            Vn = zeros(h.hd, h.nkv, T)
            for t in 1:T
                k = headnorm(Kb[:, t], L.k_norm, h.hd, eps)
                for j in 1:h.nkv
                    Kn[:, j, t] = rope_neox(k[:, j], bpos[t], h.rope_base)
                end
                Vn[:, :, t] = reshape(Vb[:, t], h.hd, h.nkv)
            end
            kpos = vcat(ctx[il].pos, collect(bpos))
            Kall = cat(ctx[il].K, Kn; dims = 3)
            Vall = cat(ctx[il].V, Vn; dims = 3)
            for t in 1:T, hh in 1:h.nh
                j = (hh - 1) ÷ (h.nh ÷ h.nkv) + 1
                q = Q[(hh - 1) * h.hd .+ (1:h.hd), t]
                keep = [!(L.window > 0 && bpos[t] - kp >= L.window) && (!h.causal || kp <= bpos[t]) for kp in kpos]
                s = [sum(q .* Kall[:, j, c]) / sqrt(h.hd) for c in eachindex(kpos)][keep]
                w = exp.(s .- maximum(s))
                w ./= sum(w)
                a[(hh - 1) * h.hd .+ (1:h.hd), t] = sum(w[i] * Vall[:, j, c] for (i, c) in enumerate(findall(keep)))
            end
            a = L.o * a
            a = conv(a, dyn_a, L.attn_conv_base, 1, h.group)
            hres = a + x
            m = reduce(hcat, rmsnorm(c, L.ffn_norm, eps) for c in eachcol(hres))
            dyn_f = L.ffn_conv_proj * m
            m = conv(m, dyn_f, L.ffn_conv_base, 0, h.group)
            m = L.down * (silu.(L.gate * m) .* (L.up * m))
            m = conv(m, dyn_f, L.ffn_conv_base, 1, h.group)
            x = m + hres
        end
        return reduce(hcat, rmsnorm(c, h.out_norm, eps) for c in eachcol(x))
    end

    # The `k` best token ids (0-based) of a logits column, best first, ties by the lower id.
    topk_ids(l, k) = sortperm(l; rev = true, alg = MergeSort)[1:k] .- 1

    # The selector's candidates and scores of block rows `1 .. n` (row 0 is the anchor): `cand[i]` the
    # `k` ids of row `i`, `score[i][j, k]` the score of successor `k` after predecessor `j` (an index into
    # `cand[i - 1]`; row 1 has the anchor as its only predecessor, repeated `k` times).
    # `logits` and `res` have a column per block row; the tables are `r × V`, and `Wh` is `r × E`.
    function selector_lattice(logits, res, anchor, Wh, pred, succ, k)
        n = size(logits, 2) - 1
        cand = Vector{Vector{Int}}(undef, n)
        score = Vector{Matrix{Float64}}(undef, n)
        for i in 1:n
            cand[i] = topk_ids(logits[:, i + 1], k)
            unary = logits[cand[i] .+ 1, i + 1]
            gate = Wh * res[:, i + 1]
            preds = i == 1 ? fill(anchor, k) : cand[i - 1]
            score[i] = [sum(succ[:, cand[i][c] + 1] .* (pred[:, preds[j] + 1] .* gate)) + unary[c] for j in 1:k, c in 1:k]
        end
        return cand, score
    end

    # The greedy walk: each position's best successor in the row of the token chosen just before, stopping
    # before a token whose probability `1 / sum(exp(score - best))` is below `p_min`; a draft shorter
    # than `n_min` is dropped.
    function walk_drafts(cand, score; p_min = 0.0, n_min = 0)
        drafts = Int[]
        pred = 1
        for i in eachindex(cand)
            s = score[i][pred, :]
            best = argmax(s)
            p_min > 0 && 1 / sum(exp.(s .- s[best])) < p_min && break
            push!(drafts, cand[i][best])
            pred = best
        end
        return length(drafts) < n_min ? Int[] : drafts
    end
end

# Running error bounds of one product of a weight with `T` columns, on the paths `dflash_product!` takes. Each bound is a host
# walk of the route's kernel in its own order of operations (the kernel's index helpers give the chunk, lane and pass
# layouts), carrying for every value the exact Float64 counterpart `z` and a bound `e` on the computed value's distance from it
# (Higham §3.3): each `Float32` rounding of a result adds `u32 (|a| + |b| + 2e)` for operands `a` and `b` of the rounded
# operation (so terms that cancel count by magnitude), and each loss on the inputs enters where the input does.
# `few_ref.jl`'s `few_bound` is the bound of `:few`. The `:tile` bound of a backend with `mma_tile` follows `mm_kernel!`
# and assumes of the tile multiply what `few_ref.jl` does: at most `4 u32 (|C| + Σ |a b|)` per multiply.
@testmodule ProductBound begin
    export product_bound, weight_tables, tile_bound
    using AnviLLM, LinearAlgebra
    include(joinpath(pkgdir(AnviLLM), "test", "few_ref.jl"))
    const A = AnviLLM

    const U32 = FEW_U
    const U16SQ = FEW_U16SQ
    const U16 = 2.0^-11
    const SUBNORMAL = 2.0^-25

    # A computed value's exact counterpart and a bound on their distance: arrays of the output's shape.
    rnd(operands, e) = e .+ U32 .* (operands .+ 2 .* e)
    function addb((za, ea), (zb, eb))
        e = ea .+ eb
        return za .+ zb, rnd(abs.(za) .+ abs.(zb), e)
    end
    # `c` times a value, `c` exact in `Float32`.
    mulb(c, (z, e)) = (c .* z, rnd(abs.(c .* z), abs.(c) .* e))

    """
        weight_tables(w::QWeight) -> NamedTuple

    The weights of `w` as the `matvec_cols!` and `matvec!` kernels decode them, read through the kernels' own chunk helpers
    (`chunk_at`, `chunk_fetch`, `group_word`, `gather_byte`): `M × K` arrays, indexed by row and position along `K`, of the
    raw value `Q`, its sub-group's `SC` and `MN`, its chunk's `D` and `DM`, the value `W = α Q + β` and the loss `Wd` of
    forming it in `Float32` (`u32 (|α Q| + |β|)`); and for each chunk `lane` of a row (0-based) the positions `ks[lane + 1]` it
    covers, in the order a lane multiplies them.
    """
    function weight_tables(w)
        fmt, K, M = w.fmt, w.K, w.M
        data = Array(w.data)
        NSB = K ÷ A.block_elems(fmt)
        L = A.chunks_per_block(fmt) * NSB
        rule = A.value_rule(fmt)
        nsub, nwp, epw, xs = A.nsubgroups(fmt), A.words_per_subgroup(fmt), A.elems_per_word(fmt), A.subgroup_xstride(fmt)
        T = () -> zeros(M, K)
        Q, SC, MN, D, DM, W, Wd = T(), T(), T(), T(), T(), T(), T()
        seen = zeros(Int, M, K)
        ks = [Int[] for _ in 1:L]
        for r in 0:(M - 1), lane in 0:(L - 1)
            base, j, xbase = A.chunk_at(fmt, 0, r, M, NSB, 0, 0, lane)
            (d, dmin), scmn, words = A.chunk_fetch(fmt, data, base, j)
            for s in 0:(nsub - 1)
                sc, mn = scmn[s + 1]
                α, β = A.value_affine(rule, d, dmin, sc, mn)
                for wi in 0:(nwp - 1), b in 0:(epw - 1)
                    k = xbase + s * xs + wi * epw + b + 1
                    q = A.raw_value(rule, A.gather_byte(fmt, A.group_word(fmt, words, s, wi), s, b))
                    Q[r + 1, k], SC[r + 1, k], MN[r + 1, k], D[r + 1, k], DM[r + 1, k] = q, sc, mn, d, dmin
                    W[r + 1, k] = Float64(α) * Float64(q) + Float64(β)
                    Wd[r + 1, k] = U32 * (abs(Float64(α) * Float64(q)) + abs(Float64(β)))
                    seen[r + 1, k] += 1
                    r == 0 && push!(ks[lane + 1], k)
                end
            end
        end
        all(isone, seen) || error("the chunk walk does not cover every weight once")
        return (; Q, SC, MN, D, DM, W, Wd, ks, L, nsub, gs = nwp * epw, rule, fmt, K, M)
    end

    """
        product_bound(route, tb, dec, backend, xv; parts = 2) -> e

    A bound on the distance of the device's `Float32` product `W * xv` on `route` from the Float64 product, with exactly `xv`
    (`K × T`) as the activations. `tb` is `weight_tables` of the weight; `dec` its `q4k_decode` for `:few`; `parts` the
    `Float16` parts the tile product (`matmul!`) takes.
    """
    function product_bound(route, tb, dec, backend, xv; parts = 2)
        (; fmt, K, M) = tb
        T = size(xv, 2)
        if route === :few
            return last(few_bound(Val(:f16x2), dec, Float32.(xv))) .+ U32 .* abs.(tb.W * xv)
        elseif route === :cols
            e = zeros(M, T)
            for t0 in 0:A.COLS_MAX:(T - 1)
                nc = min(A.COLS_MAX, T - t0)
                cols = (t0 + 1):(t0 + nc)
                e[:, cols] = cols_bound(tb, A.cols_schedule(fmt, K, M, nc, backend), xv[:, cols])
            end
            return e
        elseif A.has_mma_tile(backend) && A.default_reduction_width(backend) == 32
            return tile_bound(tb, xv; parts)
        elseif A.has_chunk_matmul(backend)
            throw(ArgumentError("no bound for `packed_matmul!` of $(nameof(typeof(backend)))"))
        end
        # `matmul!` without `mma_tile` runs `launch_mv_id!` with the columns as slots.
        return gather_bound(tb, A.mv_schedule(fmt, K, M, T, backend), xv)
    end

    # The sums of the lanes of one row segment after the kernel's reduction: `tree_reduce!`'s halving tree over the
    # `Lphys` lanes of each of `SK` segments, then `combine_segments!`'s left-to-right sum of the segments.
    function reduce_lanes(lanes, Lphys, SK)
        segs = map(0:(SK - 1)) do seg
            v = lanes[(seg * Lphys + 1):((seg + 1) * Lphys)]
            o = Lphys ÷ 2
            while o >= 1
                for p in 1:o
                    v[p] = addb(v[p], v[p + o])
                end
                o ÷= 2
            end
            first(v)
        end
        return foldl(addb, segs)
    end

    # `chunk_sums(acc, lane)` is a lane's pair after the chunk `lane`; lane `P` of the `Lphys * SK` takes chunks
    # `P, P + Lphys * SK, ...` below `L`, from zero.
    function row_bound(chunk_sums, zero_pair, L, Lphys, SK)
        lanes = map(0:(Lphys * SK - 1)) do P
            acc = zero_pair
            for lane in P:(Lphys * SK):(L - 1)
                acc = chunk_sums(acc, lane)
            end
            acc
        end
        return last(reduce_lanes(lanes, Lphys, SK))
    end

    # `mv_cols!`: per chunk, each value `α q + β` (formed in `Float32`, loss `Wd`) times the activation, added to the lane's
    # sum, or with `sums_apart` to the chunk's own sum that is then added to the lane's.
    function cols_bound(tb, sched, X)
        (; M) = tb
        T = size(X, 2)
        z0 = (zeros(M, T), zeros(M, T))
        apart = A.sums_apart(tb.fmt)
        function chunk(acc, lane)
            part = apart ? z0 : acc
            for k in tb.ks[lane + 1]
                xk = X[k:k, :]
                p = tb.W[:, k] .* xk
                part = addb(part, (p, rnd(abs.(p), tb.Wd[:, k] .* abs.(xk))))
            end
            return apart ? addb(acc, part) : part
        end
        return row_bound(chunk, z0, sched.L, sched.Lphys, sched.SK)
    end

    # `mv_id!` with `row_dot`'s chunk arithmetic: per sub-group the dot of raw values with the activations and the sum of the
    # activations, scaled and summed over the chunk's sub-groups, then combined with the chunk's scales into the lane's sum.
    function gather_bound(tb, sched, X)
        (; M, rule, gs) = tb
        T = size(X, 2)
        z0 = (zeros(M, T), zeros(M, T))
        affine = rule isa A.AffineMin
        function chunk(acc, lane)
            ks = tb.ks[lane + 1]
            sc_dot, mn_xs = z0, z0
            for s in 0:(tb.nsub - 1)
                sub = ks[(s * gs + 1):((s + 1) * gs)]
                dot, xsum = z0, z0
                for k in sub
                    xk = X[k:k, :] .* ones(M)
                    dot = addb(dot, mulb(tb.Q[:, k], (xk, zeros(M, T))))
                    xsum = addb(xsum, (xk, zeros(M, T)))
                end
                sc_dot = addb(sc_dot, mulb(tb.SC[:, sub[1]], dot))
                affine && (mn_xs = addb(mn_xs, mulb(tb.MN[:, sub[1]], xsum)))
            end
            d, dmin = tb.D[:, ks[1]], tb.DM[:, ks[1]]
            part = mulb(d, sc_dot)
            affine && (part = addb(part, mulb(-dmin, mn_xs)))
            return addb(acc, part)
        end
        return row_bound(chunk, z0, sched.L, sched.Lphys, sched.SK)
    end

    # `mm_kernel!` with `parts` `Float16` parts. The activations and the weights (formed in `Float32`) enter as one
    # `Float16` (`parts = 1`, losing at most `u16 = 2^-11` of the value and `2^-25`) or as `hi + lo` (`parts = 2`, losing at
    # most `u16²` and `2^-25` each, with the product of the `lo` parts left out). The values of a pass (`mm_kp(parts)`
    # positions in `mm_kpos`'s order) are multiplied 16 at a time by `mma_parts_sum`'s tile multiplies (1 with one part, 3
    # with two), each adding at most `4 u32 (|C| + Σ |a b|)`; the pass's sum starts from zero, and the passes are added in
    # order in `Float32`.
    function tile_bound(tb, X; parts = 2)
        (; fmt, K, M) = tb
        T = size(X, 2)
        P = parts
        P in (1, 2) || throw(ArgumentError("parts must be 1 or 2, got $P"))
        KP = A.mm_kp(P)
        nch = A.mm_chunks(fmt, K)
        KT = A.mm_packed_length(fmt, K, P)
        NP = KT ÷ KP
        tail = cld(nch * A.mm_chunk_values(fmt) % KP, 16)
        nmul = count(((i, j),) -> i + j <= P + 1, Iterators.product(1:P, 1:P))
        absW, absX = abs.(tb.W), abs.(X)
        rep = P == 1 ? U16 : U16SQ
        δW = tb.Wd .+ rep .* absW .+ SUBNORMAL
        δX = rep .* absX .+ SUBNORMAL
        inputs = δW * absX .+ absW * δX .+ δW * δX .+ (P == 2 ? U16SQ .* (absW * absX) : 0.0)
        acc = (zeros(M, T), zeros(M, T))
        for p in 0:(NP - 1)
            z, e = zeros(M, T), zeros(M, T)
            nslices = p == NP - 1 && !iszero(tail) ? tail : KP ÷ 16
            for s in 0:(nslices - 1)
                ks = Int[]
                for u in (16s):(16s + 15)
                    k, valid = A.mm_kpos(fmt, u, p, nch, KP)
                    valid && push!(ks, k + 1)
                end
                isempty(ks) && continue
                zs = tb.W[:, ks] * X[ks, :]
                S = (absW[:, ks] .+ δW[:, ks]) * (absX[ks, :] .+ δX[ks, :])
                # Each multiply takes the sum before the slice, which cancellation can leave as large as `|z| + S`.
                for _ in 1:nmul
                    e = e .+ 4 .* U32 .* (abs.(z) .+ e .+ S)
                end
                z = z .+ zs
            end
            acc = addb(acc, (z, e))
        end
        return last(acc) .+ inputs
    end
end

@testitem "the Float64 conv reference reproduces hand-computed values" setup = [DFlashRef] begin
    # Two channels, three tokens, kernel 2. Weights are `dyn + base` of the output token; tap 0 reads the
    # current token, tap 1 the previous one inside the block (0 before the first).
    x = [1.0 2.0 3.0; 10.0 20.0 30.0]
    # One group of both channels (g = 2, ng = 1): rows are tap 0 and tap 1 of side 0, then of side 1.
    dyn = [1.0 2.0 3.0; 0.5 1.0 2.0; 1.0 1.0 1.0; 2.0 2.0 2.0]
    base = zeros(2, 2, 2)
    base[:, :, 1] = [0.5 1.0; 0.0 -1.0]
    base[:, :, 2] = [0.0 0.0; 1.0 1.0]
    # side 0 weights: channel 1 tap 0 [1.5, 2.5, 3.5], tap 1 [1.5, 2, 3]; channel 2 tap 0 [1, 2, 3], tap 1 [-0.5, 0, 1]
    @test conv(x, dyn, base, 0, 2) == [1.5 7.0 16.5; 10.0 40.0 110.0]
    # side 1: channel 1 taps 1 and 2, channel 2 taps 2 and 3
    @test conv(x, dyn, base, 1, 2) == [1.0 4.0 7.0; 20.0 70.0 120.0]
    # One group per channel (g = 1, ng = 2): the group index is the fastest in a row, then the tap, then the side.
    dyn2 = [1.0 1.0 1.0; 2.0 2.0 2.0; 3.0 3.0 3.0; 4.0 4.0 4.0; zeros(4, 3)]
    @test conv(x, dyn2, zeros(2, 2, 2), 0, 1) == [1.0 5.0 9.0; 20.0 80.0 140.0]
    # A block of one token has no previous token: only tap 0.
    @test conv(x[:, 1:1], dyn2[:, 1:1], zeros(2, 2, 2), 0, 1) == [1.0; 20.0;;]
end

@testitem "the Float64 selector and walk reference reproduce a hand-computed 2 by 2 lattice" setup = [DFlashRef] begin
    # Vocabulary of four tokens, rank 2, width 1, top-2, a block of the anchor and two masks.
    logits = [0.0 0.1 0.2; 0.0 0.9 0.4; 0.0 0.5 0.8; 0.0 0.3 0.6]
    res = [1.0 2.0 3.0]
    Wh = [0.5; 1.0;;]
    pred = [1.0 2.0 0.0 1.0; 0.0 1.0 3.0 2.0]
    succ = [0.1 0.3 0.2 -0.2; 0.2 -0.1 0.4 0.5]
    @test topk_ids(logits[:, 2], 2) == [1, 2]
    @test topk_ids(logits[:, 3], 2) == [2, 3]
    cand, score = selector_lattice(logits, res, 0, Wh, pred, succ, 2)
    @test cand == [[1, 2], [2, 3]]
    # Row 1: gate [1, 2]; the anchor's predecessor [1, 0] gated is [1, 0]; the successors of tokens 1 and 2
    # give 0.3 + 0.9 and 0.2 + 0.5.
    @test score[1] ≈ [1.2 0.7; 1.2 0.7]
    # Row 2: gate [1.5, 3]; predecessor token 1 gated is [3, 3], token 2 is [0, 9]; the successors of tokens 2
    # and 3 are [0.2, 0.4] and [-0.2, 0.5]: 0.6 + 1.2 + 0.8, -0.6 + 1.5 + 0.6, 3.6 + 0.8, 4.5 + 0.6.
    @test score[2] ≈ [2.6 1.5; 4.4 5.1]
    # The walk takes token 1 (1.2 beats 0.7), then the best of the row of the chosen predecessor
    # (2.6 beats 1.5), not the largest score of the lattice (5.1).
    @test walk_drafts(cand, score) == [1, 2]
    # Exchanging the two tables changes the scores.
    _, swapped = selector_lattice(logits, res, 0, Wh, succ, pred, 2)
    @test !(swapped[1] ≈ score[1]) && !(swapped[2] ≈ score[2])

    # Scores with known probabilities: row 1 [0, ln 3] picks the second successor with probability 3/4;
    # row 2 after it [ln 2, 0] picks the first with 2/3.
    cand = [[10, 20], [30, 40]]
    score = [[0.0 log(3.0); 0.0 log(3.0)], [5.0 5.0; log(2.0) 0.0]]
    @test walk_drafts(cand, score) == [20, 30]
    @test walk_drafts(cand, score; p_min = 0.7) == [20]
    @test walk_drafts(cand, score; p_min = 0.8) == Int[]
    @test walk_drafts(cand, score; p_min = 0.5) == [20, 30]
    @test walk_drafts(cand, score; n_min = 3) == Int[]
end

@testitem "the Float64 inject and block references agree with a direct computation on a one-layer drafter" setup = [DFlashRef] begin
    using Random
    rng = Xoshiro(2)
    E, hd, nh, nkv, T = 8, 4, 2, 1, 3
    mat(m, k) = randn(rng, m, k) ./ sqrt(k)
    conv_base() = (b = 0.1 .* randn(rng, E, 2, 2); b[:, 1, :] .= 1; b)
    layer = (;
        attn_norm = 1 .+ 0.1 .* randn(rng, E), q = mat(nh * hd, E), k = mat(nkv * hd, E), v = mat(nkv * hd, E), o = mat(E, nh * hd),
        q_norm = 1 .+ 0.1 .* randn(rng, hd), k_norm = 1 .+ 0.1 .* randn(rng, hd), ffn_norm = 1 .+ 0.1 .* randn(rng, E),
        gate = mat(16, E), up = mat(16, E), down = mat(E, 16), attn_conv_proj = 0.3 .* mat(2 * 2 * (E ÷ 4), E), ffn_conv_proj = 0.3 .* mat(2 * 2 * (E ÷ 4), E),
        attn_conv_base = conv_base(), ffn_conv_base = conv_base(), window = 0,
    )
    h = (; layers = [layer], fc = mat(E, 2E), enc_norm = ones(E), out_norm = ones(E), hd, nh, nkv, rope_base = 1.0e4, group = 4, causal = false)
    feats = randn(rng, 2E, T)
    ctx = inject_kv(feats, 0:(T - 1), h, 1.0e-5)
    # Position 0 is not rotated: its key is the normed `attn_k` of the fused feature.
    g = rmsnorm(h.fc * feats[:, 1], 1.0e-5)
    @test ctx[1].K[:, 1, 1] ≈ rmsnorm(layer.k * g, layer.k_norm, 1.0e-5)
    @test ctx[1].V[:, 1, 1] ≈ layer.v * g
    @test sum(abs2, ctx[1].K[:, 1, 3]) ≈ sum(abs2, rmsnorm(layer.k * rmsnorm(h.fc * feats[:, 3], 1.0e-5), layer.k_norm, 1.0e-5))
    # The block of one token at position T, directly: the convolutions' weights are `1 + small` for
    # tap 0 plus a coefficient from the projection, so every sublayer contributes.
    eps = 1.0e-5
    X = randn(rng, E, 1)
    out = draft_block(X, T, ctx, h, eps)
    x = X[:, 1]
    @test size(out) == (E, 1) && all(isfinite, out)
    @test vec(out) != rmsnorm(x, ones(E), eps)
    silu(v) = v / (1 + exp(-v))
    # Tap 0 of side `side`: group `(c - 1) ÷ 4` of the 2 groups, 2 taps, so the row is `gi + 1 + 4 * side`.
    tap0(v, dyn, base, side) = [dyn[(c - 1) ÷ 4 + 1 + 4 * side] + base[c, 1, side + 1] for c in 1:E] .* v
    n0 = rmsnorm(x, layer.attn_norm, eps)
    dyn_a = layer.attn_conv_proj * n0
    n1 = tap0(n0, dyn_a, layer.attn_conv_base, 0)
    qs = reshape(layer.q * n1, hd, nh)
    k = rope_neox(rmsnorm(layer.k * n1, layer.k_norm, eps), T, h.rope_base)
    v = layer.v * n1
    heads = map(1:nh) do hh
        q = rope_neox(rmsnorm(qs[:, hh], layer.q_norm, eps), T, h.rope_base)
        s = [sum(q .* ctx[1].K[:, 1, c]) for c in 1:T]
        push!(s, sum(q .* k))
        w = exp.(s ./ sqrt(hd) .- maximum(s ./ sqrt(hd)))
        w ./= sum(w)
        sum(w[c] * ctx[1].V[:, 1, c] for c in 1:T) + w[T + 1] * v
    end
    a = tap0(layer.o * vcat(heads...), dyn_a, layer.attn_conv_base, 1)
    hres = a + x
    m0 = rmsnorm(hres, layer.ffn_norm, eps)
    dyn_f = layer.ffn_conv_proj * m0
    m = tap0(m0, dyn_f, layer.ffn_conv_base, 0)
    m = tap0(layer.down * (silu.(layer.gate * m) .* (layer.up * m)), dyn_f, layer.ffn_conv_base, 1)
    @test vec(out) ≈ rmsnorm(m + hres, ones(E), eps)
    # The injected context reaches the output.
    other = inject_kv(randn(rng, 2E, T), 0:(T - 1), h, eps)
    @test sum(abs2, draft_block(X, T, other, h, eps) - out) > 1.0e-6
end

@testitem "load_dflash reads the synthetic drafter and shares the target's embedding and output matrix" setup = [Dev] begin
    using AnviLLM, GGUFForge
    target = load_model(first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer")))), DevArray; warm = false, nctx = 32)
    f = only(AnviLLM.synthetic_ggufs(Val(:dflash)))
    h = load_dflash(f, DevArray, target)
    @test h isa DFlashHead
    @test h.embed === target.embed
    @test h.output === target.output.w
    @test h.target_layers == [0, 2, 3]
    @test (h.fc.K, h.fc.M) == (3 * target.nembd, target.nembd)
    @test [l.window for l in h.layers] == [6, 6]
    @test [l.window for l in load_dflash(AnviLLM.dflash_synthetic(; sliding = (true, false)), DevArray, target).layers] == [6, 0]
    @test (h.block_size, h.conv_kernel, h.conv_group, h.rank, h.topk, h.mask_token) == (8, 2, 4, 16, 4, 511)
    @test (h.selector.hidden.K, h.selector.hidden.M) == (target.nembd, 16)
    @test (h.selector.predecessor.K, h.selector.predecessor.M) == (16, target.output.w.M)
    @test length(h.layers[1].vecs.attn_conv_base) == target.nembd * 2 * 2
    release!(h)
    release!(target)
end

@testitem "load_dflash refuses a drafter the target cannot serve, with the numbers" setup = [Dev] begin
    using AnviLLM, GGUFForge
    target = load_model(first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer")))), DevArray; warm = false, nctx = 32)
    syn = AnviLLM.dflash_synthetic
    @test_throws "fc.weight is 768 by 256, but 2 target layers of width 256 need an input of 512" load_dflash(syn(; target_layers = Int32[0, 2], fc_layers = 3), DevArray, target)
    @test_throws "selector_predecessor.weight has 256 rows, the target's vocabulary has 512 tokens" load_dflash(syn(; vocab = 256), DevArray, target)
    @test_throws "the drafter has no tokenizer.ggml.mask_token_id" load_dflash(syn(; mask_token = nothing), DevArray, target)
    @test_throws "mask token id 600 is outside the vocabulary 0:511" load_dflash(syn(; mask_token = 600), DevArray, target)
    @test_throws "target_layers [0, 9] are not all in 0:4" load_dflash(syn(; target_layers = Int32[0, 9]), DevArray, target)
    # The target's embedding on the host.
    host = AnviLLM.QWeight(AnviLLM.HostRows(UInt8[]), Q8_0Format(), target.embed.K, target.embed.M)
    ht = AnviLLM.Model(target.kinds, target.order, host, target.embed_scale, target.embed_norm, target.output, target.nembd, target.eps, target.ids0, target.offload, target.streams, target.host)
    @test_throws "the target's embedding table (512 rows of 256) is kept on the host" load_dflash(syn(), DevArray, ht)
    # Other variants and backbones, by the tensors and keys llama.cpp detects them with.
    @test_throws "the drafter is the DSPARK variant; only DFLASH2 is supported" load_dflash(syn(; extra = (("markov_w1.weight", :Float32, [4, 4]),)), DevArray, target)
    f = syn(; selector = false)
    @test_throws "the drafter is the DFLASH variant; only DFLASH2 is supported" load_dflash(f, DevArray, target)
    f.metadata["lilicorr.hidden_size"] = UInt32(8)
    @test_throws "the drafter is the LILICORR variant; only DFLASH2 is supported" load_dflash(f, DevArray, target)
    f = syn()
    f.metadata["dflash.attention.kv_lora_rank"] = UInt32(8)
    @test_throws "only the BASE backbone is supported" load_dflash(f, DevArray, target)
    f = syn()
    f.metadata["dflash.hidden_activation"] = "gelu"
    @test_throws "dflash.hidden_activation is \"gelu\"; only \"silu\"" load_dflash(f, DevArray, target)
    for k in ("rope.dimension_sections", "attention.rope_pattern")
        fk = syn()
        fk.metadata["dflash." * k] = UInt32[1]
        @test_throws "the key dflash.$k, which is not supported" load_dflash(fk, DevArray, target)
    end
    f = syn()
    f.metadata["dflash.logit_scale"] = 0.2f0
    @test_throws "dflash.logit_scale is 0.2; only 1 (or 0, no scale) is supported" load_dflash(f, DevArray, target)
    for s in (1.0f0, 0.0f0)
        f.metadata["dflash.logit_scale"] = s
        release!(load_dflash(f, DevArray, target))
    end
    @test_throws "has tensor d2t, which is not supported" load_dflash(syn(; extra = (("d2t", :Float32, [8]),)), DevArray, target)
    f = syn()
    f.metadata["dflash.rope.scaling.factor"] = 2.0f0
    @test_throws "the key dflash.rope.scaling.factor, which is not supported" load_dflash(f, DevArray, target)
    @test_throws "has tensor rope_freqs.weight, which is not supported" load_dflash(syn(; extra = (("rope_freqs.weight", :Float32, [64]),)), DevArray, target)
    f = syn()
    f.metadata["general.architecture"] = "qwen35"
    @test_throws "general.architecture is \"qwen35\", not \"dflash\"" load_dflash(f, DevArray, target)
    release!(target)
end

@testitem "BF16 rows and matvecs, bf16_rows! at any rank, and matmul! at the width of fc" setup = [Dev] begin
    using AnviLLM, Random
    rng = Xoshiro(5)
    bf16(x) = UInt32(reinterpret(UInt32, x) >> 16)
    unbf16(b) = reinterpret(Float32, UInt32(b) << 16)
    words(v) = [bf16(v[2i - 1]) | (bf16(v[2i]) << 16) for i in 1:(length(v) ÷ 2)]
    # The quantized-row kernels: whole blocks of 32 values.
    K, M = 256, 8
    W = randn(rng, Float32, M, K)
    flat = vec(permutedims(W))
    w = DevArray(words(flat))
    ref = unbf16.(bf16.(flat))
    out = devzeros(Float32, 2K)
    AnviLLM.dequant_rows!(BF16Format(), out, w, DevArray(Int32[3, 0]), K)
    @test Array(out) == vcat(ref[(3K + 1):(4K)], ref[1:K])
    x = randn(rng, Float32, K)
    y = devzeros(Float32, M)
    AnviLLM.matvec_gather!(BF16Format(), y, w, DevArray(x), DevArray(Int32[0]), K, M, 0)
    @test Array(y) ≈ reshape(ref, K, M)' * x rtol = 1.0e-4
    # `bf16_rows!` for rows of 16 (the synthetic selector's rank) and of 7 (odd).
    for r in (16, 7, 256)
        V = 20
        t = randn(rng, Float32, r * V + (isodd(r * V) ? 1 : 0))
        tw = DevArray(words(t))
        rows = DevArray(Int32[19, 0, 5])
        o = devzeros(Float32, 3r)
        AnviLLM.bf16_rows!(o, tw, rows, r)
        tr = unbf16.(bf16.(t))
        @test Array(o) == vcat(tr[(19r + 1):(20r)], tr[1:r], tr[(5r + 1):(6r)])
        @test_throws "row indices must be in 0:" AnviLLM.bf16_rows!(o, tw, DevArray(Int32[V, 0, 0]), r)
        @test_throws "rows of $r need $(3r)" AnviLLM.bf16_rows!(devzeros(Float32, 3r - 1), tw, rows, r)
    end
    # `matmul!` takes the 5 * 6656 values of the real drafter's `fc` input, in the column-by-column order of `matvec_gather!`.
    K, M, T = 33280, 40, 3
    nb = K ÷ 256
    bytes = rand(rng, UInt8, M * nb * 144)
    for b in 0:(M * nb - 1)
        bytes[b * 144 .+ (1:4)] .= reinterpret(UInt8, [Float16(0.01), Float16(0.01)])
    end
    wq = DevArray(collect(reinterpret(UInt32, bytes)))
    xs = randn(rng, Float32, K * T)
    ym = devzeros(Float32, M * T)
    AnviLLM.matmul!(ym, wq, DevArray(xs), Q4KFormat(), K, M)
    yv = devzeros(Float32, M)
    for t in 1:T
        AnviLLM.matvec_gather!(Q4KFormat(), yv, wq, DevArray(xs[((t - 1) * K + 1):(t * K)]), DevArray(Int32[0]), K, M, 0)
        @test Array(ym)[((t - 1) * M + 1):(t * M)] ≈ Array(yv) rtol = 2.0e-3 atol = 1.0e-3 * maximum(abs, Array(yv))
    end
end

@testitem "inject writes the reference K/V for 20 positions starting past the window" setup = [Dev, DFlashRef, GGMLRef, DFlashDraftFixture] begin
    using AnviLLM, GGUFForge, Random
    rng = Xoshiro(11)
    target = load_model(first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer")))), DevArray; warm = false, nctx = 32)
    f = only(AnviLLM.synthetic_ggufs(Val(:dflash)))
    DFlashDraftFixture.randomize!(f, rng, [info.name for info in f.tensor_infos])
    head = load_dflash(f, DevArray, target)
    # Weight `name` of the file as a Float64 `M × K` matrix, from ggml's dequantizer.
    function weight(name)
        raw = GGUFForge.raw_tensor_bytes(f, name)
        meta = GGUFForge.tensor_meta(f, name)
        K, M = meta.dims[end], meta.dims[end - 1]
        fmt = AnviLLM.quant_format(meta.dtype)
        rowbytes = K ÷ AnviLLM.block_elems(fmt) * AnviLLM.block_bytes(fmt)
        return Float64.(reduce(hcat, ggml_row(raw, meta.dtype, r * rowbytes, K, rowbytes) for r in 0:(M - 1))')
    end
    vec32(name) = Float64.(vec(collect(GGUFForge.tensor_data(f, name))))
    E, hd, nkv = head.nembd, head.headdim, head.nkv
    ref = (;
        layers = [
            (; k = weight("blk.$L.attn_k.weight"), v = weight("blk.$L.attn_v.weight"), k_norm = vec32("blk.$L.attn_k_norm.weight")) for L in 0:1
        ],
        fc = weight("fc.weight"), enc_norm = vec32("enc.output_norm.weight"), hd, nkv, rope_base = Float64(head.rope_base),
    )
    T, p0, window = 20, 10, 6
    feats = randn(rng, Float32, head.fc.K, T)
    expected = inject_kv(Float64.(feats), p0:(p0 + T - 1), ref, Float64(head.eps))

    ds = DFlashState(head, target; ctx = 64, chunk = T, cache_k = F32Format(), cache_v = F32Format())
    @test [c.nslots for c in ds.caches] == [window + T - 1, window + T - 1]
    @test_throws "smaller than the drafter's block size" DFlashState(head, target; ctx = 64, chunk = 4)
    inject!(ds, head, DevArray(vec(feats)), p0, T)
    for (il, c) in enumerate(ds.caches)
        K = reshape(Array(c.k), hd, nkv, c.nslots)
        V = reshape(Array(c.v), hd, nkv, c.nslots)
        # The ring holds position `p` in slot `p % nslots`; positions 25..29 wrapped to slots 0..4.
        for p in p0:(p0 + T - 1)
            slot = p % c.nslots + 1
            @test K[:, :, slot] ≈ expected[il].K[:, :, p - p0 + 1] rtol = 1.0e-5 atol = 1.0e-5 * maximum(abs, expected[il].K)
            @test V[:, :, slot] ≈ expected[il].V[:, :, p - p0 + 1] rtol = 1.0e-5 atol = 1.0e-5 * maximum(abs, expected[il].V)
        end
    end
    @test p0 > window && (p0 + T - 1) % ds.caches[1].nslots < p0
    # An out-of-range or mis-sized call fails before anything is written.
    @test_throws "are not within the state's 64 positions" inject!(ds, head, DevArray(vec(feats)), 50, T)
    @test_throws "not 20 columns of" inject!(ds, head, DevArray(vec(feats)[1:(end - 1)]), p0, T)
    release!(ds)
    release!(head)
    release!(target)
end

@testitem "inject! continues across the ring wrap, leaves untouched slots zero and keeps a non-sliding layer whole" setup = [Dev, DFlashRef, GGMLRef, DFlashDraftFixture] begin
    using AnviLLM, GGUFForge, Random
    rng = Xoshiro(12)
    target = load_model(first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer")))), DevArray; warm = false, nctx = 32)
    f = AnviLLM.dflash_synthetic(; sliding = (true, false))
    DFlashDraftFixture.randomize!(f, rng, [info.name for info in f.tensor_infos])
    head = load_dflash(f, DevArray, target)
    function weight(name)
        raw = GGUFForge.raw_tensor_bytes(f, name)
        meta = GGUFForge.tensor_meta(f, name)
        K, M = meta.dims[end], meta.dims[end - 1]
        fmt = AnviLLM.quant_format(meta.dtype)
        rowbytes = K ÷ AnviLLM.block_elems(fmt) * AnviLLM.block_bytes(fmt)
        return Float64.(reduce(hcat, ggml_row(raw, meta.dtype, r * rowbytes, K, rowbytes) for r in 0:(M - 1))')
    end
    vec32(name) = Float64.(vec(collect(GGUFForge.tensor_data(f, name))))
    hd, nkv = head.headdim, head.nkv
    ref = (;
        layers = [(; k = weight("blk.$L.attn_k.weight"), v = weight("blk.$L.attn_v.weight"), k_norm = vec32("blk.$L.attn_k_norm.weight")) for L in 0:1],
        fc = weight("fc.weight"), enc_norm = vec32("enc.output_norm.weight"), hd, nkv, rope_base = Float64(head.rope_base),
    )
    chunk, ctx, window = 8, 64, 6
    ds = DFlashState(head, target; ctx, chunk, cache_k = F32Format(), cache_v = F32Format())
    @test [c.nslots for c in ds.caches] == [window + chunk - 1, ctx]
    # Three whole chunks at positions 3..26: the sliding ring (13 slots) wraps in the second and third.
    p0 = 3
    npart = 5
    feats = randn(rng, Float32, head.fc.K, 3chunk + npart)
    expected = inject_kv(Float64.(feats), p0:(p0 + 3chunk + npart - 1), ref, Float64(head.eps))
    cells(c, a) = reshape(Array(a), hd, nkv, c.nslots)
    for ic in 0:2
        cols = (ic * chunk + 1):((ic + 1) * chunk)
        inject!(ds, head, DevArray(vec(feats[:, cols])), p0 + ic * chunk, chunk)
        for (il, c) in enumerate(ds.caches), j in 1:((ic + 1) * chunk)
            p = p0 + j - 1
            # Only the last `nslots` positions written so far are in the ring; each holds its own K/V.
            p > p0 + (ic + 1) * chunk - 1 - c.nslots || continue
            @test cells(c, c.k)[:, :, p % c.nslots + 1] ≈ expected[il].K[:, :, j] rtol = 1.0e-5 atol = 1.0e-5 * maximum(abs, expected[il].K)
            @test cells(c, c.v)[:, :, p % c.nslots + 1] ≈ expected[il].V[:, :, j] rtol = 1.0e-5 atol = 1.0e-5 * maximum(abs, expected[il].V)
        end
    end
    # The non-sliding layer holds every position at its own slot; slots never written are zero.
    c = ds.caches[2]
    last = p0 + 3chunk - 1
    @test all(iszero, cells(c, c.k)[:, :, (last + 2):end]) && all(iszero, cells(c, c.v)[:, :, (last + 2):end])
    @test all(iszero, cells(c, c.k)[:, :, 1:p0]) && all(iszero, cells(c, c.v)[:, :, 1:p0])
    # A fresh state: the sliding ring's slots outside the first chunk's positions are zero.
    ds2 = DFlashState(head, target; ctx, chunk, cache_k = F32Format(), cache_v = F32Format())
    inject!(ds2, head, DevArray(vec(feats[:, 1:chunk])), p0, chunk)
    c = ds2.caches[1]
    used = [(p0 + j) % c.nslots + 1 for j in 0:(chunk - 1)]
    free = setdiff(1:c.nslots, used)
    @test !isempty(free) && all(iszero, cells(c, c.k)[:, :, free]) && all(iszero, cells(c, c.v)[:, :, free])
    # A partial chunk of `npart < chunk` positions after the whole ones writes the reference K/V as well.
    cols = (3chunk + 1):(3chunk + npart)
    inject!(ds, head, DevArray(vec(feats[:, cols])), p0 + 3chunk, npart)
    for (il, c) in enumerate(ds.caches), j in cols
        slot = (p0 + j - 1) % c.nslots + 1
        @test cells(c, c.k)[:, :, slot] ≈ expected[il].K[:, :, j] rtol = 1.0e-5 atol = 1.0e-5 * maximum(abs, expected[il].K)
        @test cells(c, c.v)[:, :, slot] ≈ expected[il].V[:, :, j] rtol = 1.0e-5 atol = 1.0e-5 * maximum(abs, expected[il].V)
    end
    # The non-sliding layer's slots past the injected positions are still zero.
    c = ds.caches[2]
    @test all(iszero, cells(c, c.k)[:, :, (last + npart + 2):end]) && all(iszero, cells(c, c.v)[:, :, (last + npart + 2):end])
    release!(ds)
    release!(ds2)
    release!(head)
    release!(target)
end

@testitem "DFlashState refuses a short k_norm and a drafter that does not fit in device memory" setup = [Dev, StubDevice] begin
    using AnviLLM, GGUFForge
    target = load_model(first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer")))), DevArray; warm = false, nctx = 32)
    head = load_dflash(only(AnviLLM.synthetic_ggufs(Val(:dflash))), DevArray, target)
    L = head.layers[1]
    short = AnviLLM.DFlashLayer(L.mats, merge(L.vecs, (; k_norm = L.vecs.k_norm[1:(end - 1)])), L.window)
    bad = AnviLLM.DFlashHead((short, head.layers[2]), (getfield(head, i) for i in 2:fieldcount(AnviLLM.DFlashHead))...)
    @test_throws "norm weights need hd = 128 values or nothing" DFlashState(bad, target; ctx = 64, chunk = 8)
    # The caches are counted against the free memory, which the host backend reports through HOSTFREE here.
    if DevArray === Array
        try
            HOSTFREE[] = 1000
            @test_throws "the state's arrays need at least" DFlashState(head, target; ctx = 64, chunk = 8)
            HOSTFREE[] = 1 << 40
            ds = DFlashState(head, target; ctx = 64, chunk = 8)
            @test ds isa DFlashState
            release!(ds)
        finally
            HOSTFREE[] = nothing
        end
    end
    release!(head)
    release!(target)
end

# A synthetic drafter on a synthetic target with the features of `pos0` positions injected, and the
# drafter's weights as Float64 matrices for `DFlashRef`.
@testmodule DFlashDraftFixture begin
    export draft_case, embedding_rows, glimmer_file, glimmer_layer_inputs, randomize!
    using AnviLLM, GGUFForge, Random
    include(joinpath(pkgdir(AnviLLM), "test", "ggml_ref.jl"))

    # Weight `name` of `f` as a Float64 `M × K` matrix, from ggml's dequantizer.
    function weight(f, name)
        raw = GGUFForge.raw_tensor_bytes(f, name)
        meta = GGUFForge.tensor_meta(f, name)
        K, M = meta.dims[end], meta.dims[end - 1]
        fmt = AnviLLM.quant_format(meta.dtype)
        # A BF16 row may be shorter than the format's block of 32 values (the selector tables' rank).
        rowbytes = meta.dtype === Symbol("Core.BFloat16") ? 2K : K ÷ AnviLLM.block_elems(fmt) * AnviLLM.block_bytes(fmt)
        return Float64.(reduce(hcat, ggml_row(raw, meta.dtype, r * rowbytes, K, rowbytes) for r in 0:(M - 1))')
    end
    vec64(f, name) = Float64.(vec(collect(GGUFForge.tensor_data(f, name))))
    # Columns `ids` (0-based) of the `M × K` table `name`, as a `K × length(ids)` matrix.
    embedding_rows(f, name, ids) = weight(f, name)[ids .+ 1, :]'

    # Per quantized format: the block's bytes, the offset of its Float16 scales and their values (the largest weights about
    # 0.1 to 0.4).
    const QSCALES = Dict(
        :Q4_0 => (18, 0, Float16[0.01]), :Q8_0 => (34, 0, Float16[5.0e-4]), :Q4_K => (144, 0, Float16[2.0e-4, 2.0e-4]),
        :Q5_K => (176, 0, Float16[2.0e-4, 2.0e-4]), :Q6_K => (210, 208, Float16[5.0e-5]), :Q2_K => (84, 80, Float16[5.0e-3, 5.0e-3]),
    )

    # Fills the tensors `names` of `f` (the synthetic files hold zeros in every quantized tensor) with random values of
    # magnitudes that keep every sublayer's output of order one: valid blocks (each block's scales small finite numbers,
    # `QSCALES`) for quantized tensors, `1 + 0.3 randn` for Float32 ones (2.5 times that for q/k norms), a normal distribution for BF16 ones.
    function randomize!(f, rng, names)
        for name in names
            meta = GGUFForge.tensor_meta(f, name)
            raw = GGUFForge.raw_tensor_bytes(f, name)
            if meta.dtype === :Float32
                # Large q/k norm weights make the attention scores spread, so that a key the window hides would change the output.
                s = occursin(r"_(q|k)_norm", name) ? 2.5f0 : 1.0f0
                reinterpret(Float32, raw) .= s .* (1 .+ 0.3f0 .* randn(rng, Float32, length(raw) ÷ 4))
            elseif haskey(QSCALES, meta.dtype)
                bytes, at, scales = QSCALES[meta.dtype]
                rand!(rng, raw)
                for b in 0:(length(raw) ÷ bytes - 1)
                    raw[b * bytes .+ at .+ (1:(2 * length(scales)))] .= reinterpret(UInt8, scales)
                end
            elseif meta.dtype === Symbol("Core.BFloat16")
                s = occursin("conv_proj", name) ? 0.02f0 : occursin("hidden", name) ? 0.05f0 : 0.5f0
                vals = s .* randn(rng, Float32, length(raw) ÷ 2)
                reinterpret(UInt16, raw) .= UInt16.(reinterpret.(UInt32, vals) .>> 16)
            else
                error("no random values for $(meta.dtype) tensor $name")
            end
        end
        return f
    end

    # The synthetic muse-glimmer file with every tensor filled by `randomize!`.
    glimmer_file(rng) = let f = first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer"))))
        randomize!(f, rng, [info.name for info in f.tensor_infos])
    end

    # The Float64 residual stream of the muse-glimmer file `f` entering each layer of `layers` (0-based, ascending) at
    # positions `0:length(ids)-1`: the `length(layers) * n` rows of each position's column, one layer after another.
    # Written from llama.cpp's `muse-glimmer.cpp` and the file's tensors (not the recipe): the embedding row RMS-normalized
    # without a weight; per layer, attention (q/k norms, NORM rotation of pairs `2i, 2i + 1` on sliding-window layers
    # only, a window of `sliding_window` keys there, output times `sigmoid(attn_gate x)`) and a SiLU-gated feed-forward
    # block, each between a norm before it and a norm after it with eps 1e-8, added to the stream.
    function glimmer_layer_inputs(f, ids, layers)
        md = f.metadata
        key(k) = md["muse-glimmer." * k]
        eps = Float64(key("attention.layer_norm_rms_epsilon"))
        hd, nh, nkv = Int(key("attention.key_length")), Int(key("attention.head_count")), Int(key("attention.head_count_kv"))
        window, base = Int(key("attention.sliding_window")), Float64(key("rope.freq_base"))
        rms(x, w, e) = x ./ sqrt.(sum(abs2, x; dims = 1) ./ size(x, 1) .+ e) .* w
        sigmoid(x) = 1 / (1 + exp(-x))
        function rope!(v, pos)
            for i in 0:(hd ÷ 2 - 1)
                s, c = sincos(pos * base^(-2i / hd))
                a, b = v[2i + 1], v[2i + 2]
                v[2i + 1], v[2i + 2] = a * c - b * s, a * s + b * c
            end
            return v
        end
        N = length(ids)
        X = rms(Matrix(embedding_rows(f, "token_embd.weight", ids)), 1.0, eps)
        out = Matrix{Float64}[]
        for L in 0:maximum(layers)
            L in layers && push!(out, copy(X))
            p = "blk.$L."
            W(s) = weight(f, p * s * ".weight")
            sliding = Bool(key("attention.sliding_window_pattern")[L + 1])
            H = rms(X, vec64(f, p * "attn_norm.weight"), eps)
            Q, G, K, V = W("attn_q") * H, W("attn_gate") * H, W("attn_k") * H, W("attn_v") * H
            qn, kn = vec64(f, p * "attn_q_norm.weight"), vec64(f, p * "attn_k_norm.weight")
            for t in 1:N
                for h in 0:(nh - 1)
                    q = view(Q, (h * hd + 1):((h + 1) * hd), t)
                    q .= rms(q, qn, eps) ./ sqrt(hd)
                    sliding && rope!(q, t - 1)
                end
                for h in 0:(nkv - 1)
                    k = view(K, (h * hd + 1):((h + 1) * hd), t)
                    k .= rms(k, kn, eps)
                    sliding && rope!(k, t - 1)
                end
            end
            O = zeros(nh * hd, N)
            for h in 0:(nh - 1), t in 1:N
                r = (h ÷ (nh ÷ nkv) * hd + 1):((h ÷ (nh ÷ nkv) + 1) * hd)
                lo = sliding ? max(1, t - window + 1) : 1
                sc = K[r, lo:t]' * Q[(h * hd + 1):((h + 1) * hd), t]
                w = exp.(sc .- maximum(sc))
                O[(h * hd + 1):((h + 1) * hd), t] = V[r, lo:t] * (w ./ sum(w))
            end
            O .*= sigmoid.(G)
            X = X .+ rms(W("attn_output") * O, vec64(f, p * "post_attention_norm.weight"), 1.0e-8)
            H = rms(X, vec64(f, p * "ffn_norm.weight"), eps)
            A = W("ffn_gate") * H
            Y = W("ffn_down") * (A .* sigmoid.(A) .* (W("ffn_up") * H))
            X = X .+ rms(Y, vec64(f, p * "post_ffw_norm.weight"), 1.0e-8)
        end
        return reduce(vcat, out)
    end

    # `block` sets the drafter's block size, `nheads` and `nkv` its head counts, `rank` and `types` its selector rank and
    # weight formats (`dflash_synthetic`), `cache` the format of its caches; positions before `from` are not injected.
    function draft_case(DevArray; sliding = (true, true), seed = 21, pos0 = 20, chunk = 10, block = nothing, nheads = 2, nkv = 1, rank = 16, types = nothing, cache = F32Format(), from = 0)
        rng = Xoshiro(seed)
        tf = randomize!(first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer")))), rng, ("token_embd.weight", "output.weight"))
        target = load_model(tf, DevArray; warm = false, nctx = 32)
        f = AnviLLM.dflash_synthetic(; sliding, nheads, nkv, rank, types)
        isnothing(block) || (f.metadata["dflash.block_size"] = UInt32(block))
        randomize!(f, rng, [info.name for info in f.tensor_infos])
        head = load_dflash(f, DevArray, target)
        layers = map(enumerate(head.layers)) do (i, L)
            p = "blk.$(i - 1)."
            (;
                (Symbol(s) => weight(f, p * "attn_$s.weight") for s in ("q", "k", "v"))..., o = weight(f, p * "attn_output.weight"),
                gate = weight(f, p * "ffn_gate.weight"), up = weight(f, p * "ffn_up.weight"), down = weight(f, p * "ffn_down.weight"),
                attn_conv_proj = weight(f, p * "attn_conv_proj.weight"), ffn_conv_proj = weight(f, p * "ffn_conv_proj.weight"),
                attn_norm = vec64(f, p * "attn_norm.weight"), ffn_norm = vec64(f, p * "ffn_norm.weight"),
                q_norm = vec64(f, p * "attn_q_norm.weight"), k_norm = vec64(f, p * "attn_k_norm.weight"),
                attn_conv_base = reshape(vec64(f, p * "attn_conv_base"), head.nembd, head.conv_kernel, 2),
                ffn_conv_base = reshape(vec64(f, p * "ffn_conv_base"), head.nembd, head.conv_kernel, 2), window = L.window,
            )
        end
        ref = (;
            layers, fc = weight(f, "fc.weight"), enc_norm = vec64(f, "enc.output_norm.weight"), out_norm = vec64(f, "output_norm.weight"),
            hd = head.headdim, nh = head.nheads, nkv = head.nkv, rope_base = Float64(head.rope_base), group = head.conv_group, causal = head.causal,
        )
        ds = DFlashState(head, target; ctx = 64, chunk, cache_k = cache, cache_v = cache)
        feats = randn(rng, Float32, head.fc.K, pos0)
        for c0 in from:chunk:(pos0 - chunk)
            inject!(ds, head, DevArray(vec(feats[:, (c0 + 1):(c0 + chunk)])), c0, chunk)
        end
        return (; target, head, ds, ref, feats, f, tf, pos0)
    end
end

@testitem "block hidden rows equal the reference at pos0 >= window" setup = [Dev, DFlashRef, DFlashDraftFixture] begin
    using AnviLLM
    # A block of 8, a block of 8 drafted for fewer positions, and a short one of 3, whose rows rely more on the injected context.
    for (block, n) in ((8, 7), (8, 4), (3, 2))
        c = draft_case(DevArray; block)
        anchor, pos0 = 300, c.pos0
        @test pos0 >= c.head.layers[1].window
        E = c.head.nembd
        eps = Float64(c.head.eps)
        X = embedding_rows(c.tf, "token_embd.weight", [anchor; fill(c.head.mask_token, n)])
        ctx = inject_kv(Float64.(c.feats), 0:(pos0 - 1), c.ref, eps)
        expected = draft_block(X, pos0, ctx, c.ref, eps)
        draft_block!(c.ds, c.head, anchor, pos0, n)
        got = reshape(Array(c.ds.blk.h)[1:(E * (n + 1))], E, n + 1)
        scale = maximum(abs, expected)
        @test got ≈ expected rtol = 5.0e-6 atol = 1.0e-6 * scale
        # A window one position wider or narrower moves the rows of the full block by far more than the tolerance
        # (observed 1.4e-4 and 1.7e-4 of the largest value, against a tolerance of 5e-6).
        for dw in (-1, 1)
            n == 7 || continue
            shifted = merge(c.ref, (; layers = [merge(L, (; window = L.window + dw)) for L in c.ref.layers]))
            other = draft_block(X, pos0, ctx, shifted, eps)
            @test maximum(abs, other - expected) > 10 * 5.0e-6 * scale
        end
        release!(c.ds)
        release!(c.head)
        release!(c.target)
    end
end

@testitem "dflash_product! on every route is within its running bound of the Float64 product, reaching 1% of it, T in 1, 4, 8, 9, 16" setup = [Dev, GGMLRef, DFlashDraftFixture, ProductBound] begin
    using AnviLLM, GGUFForge, KernelAbstractions
    bf16 = Symbol("Core.BFloat16")
    # Q4_K, Q8_0 and BF16 attention, feed-forward and fc weights, with BF16 convolution projections and selector.
    typesets = (
        (; attn = :Q4_K, ffn = :Q4_K, fc = :Q4_K, conv = bf16, hidden = bf16, tables = bf16),
        (; attn = :Q8_0, ffn = :Q8_0, fc = :Q8_0, conv = bf16, hidden = bf16, tables = bf16),
        (; attn = bf16, ffn = bf16, fc = bf16, conv = bf16, hidden = bf16, tables = bf16),
    )
    names = (q = "attn_q", k = "attn_k", v = "attn_v", o = "attn_output", gate = "ffn_gate", up = "ffn_up", down = "ffn_down", attn_conv_proj = "attn_conv_proj", ffn_conv_proj = "ffn_conv_proj")
    for types in typesets
        c = draft_case(DevArray; block = 16, chunk = 16, pos0 = 32, types, seed = 31)
        backend = get_backend(c.ds.g)
        mma = AnviLLM.has_mma_tile(backend) && AnviLLM.default_reduction_width(backend) == 32
        @test all(L -> L.gate != L.up, c.ref.layers)
        L1 = c.head.layers[1].mats
        products = [(string(s), getproperty(L1, s), c.ref.layers[1][s], "blk.0.$(names[s]).weight") for s in keys(names)]
        push!(products, ("fc", c.head.fc, c.ref.fc, "fc.weight"))
        # The first set takes every product; the others a plain, a gated and a wide-input weight, to keep the device
        # compiles few.
        types === first(typesets) || filter!(p -> p[1] in ("q", "down", "fc"), products)
        for (name, qw, W, tensor) in products
            dec = qw.fmt isa AnviLLM.Q4KFormat ? ProductBound.q4k_decode(reinterpret(UInt32, collect(GGUFForge.raw_tensor_bytes(c.f, tensor))), 1:qw.M, qw.K) : nothing
            K, M = qw.K, qw.M
            tb = ProductBound.weight_tables(qw)
            # The chunk walk reproduces the reference weights.
            @test maximum(abs, tb.W .- W) <= 1.0e-12 * maximum(abs, W)
            for T in (1, 4, 8, 9, 16)
                x = randn(Float32, K, T)
                u = randn(Float32, K, T)
                # The down product takes its activations as the gate and up values' `silu_glu`, which the device forms in `Float32`.
                gated = name == "down"
                act = gated ? (g -> g / (1 + exp(-g))).(Float64.(x)) .* Float64.(u) : Float64.(x)
                scratch = (;
                    packed = DevArray(zeros(Float16, AnviLLM.matmul_scratch_length(qw.fmt, K, T))), act = DevArray(zeros(Float32, K * T)),
                    few = DevArray(zeros(Int8, AnviLLM.few_scratch_length(qw, T, AnviLLM.FEW_VARIANT))),
                )
                for route in (:tile, :cols, :few)
                    AnviLLM.route_available(route, qw, T, backend) || continue
                    # Without `mma_tile`, a backend with `has_chunk_matmul` runs `:tile` as its own `packed_matmul!`, whose
                    # matrix operation has no documented order of operations: no bound exists for that path.
                    route === :tile && !mma && AnviLLM.has_chunk_matmul(backend) && continue
                    y = DevArray(zeros(Float32, M * T))
                    pair = gated ? (DevArray(vec(u)), AnviLLM.silu_glu) : nothing
                    AnviLLM.dflash_product!(y, qw, DevArray(vec(x)), T, scratch; pair, prefer = route)
                    ref = tb.W * act
                    # `act` is the exact `silu_glu` of the `Float32` inputs. The device forms `x * (1 / (1 + exp(-x))) * u` in `Float32`:
                    # with `exp` within 2 ulp (4 u32 relative), the sum 1 + exp adds u32 to the denominator, the reciprocal, the two
                    # products and their roundings one each: at most (4 + 1 + 1 + 1 + 1) u32 = 8 u32 of `act` per activation.
                    e = ProductBound.product_bound(route, tb, dec, backend, act) .+ abs.(W) * ((gated ? 8 * ProductBound.U32 : 0.0) .* abs.(act))
                    err = abs.(reshape(Array(y), M, T) .- ref)
                    @test all(err .<= e)
                    @test maximum(err ./ e) >= 0.01
                    # The tile bound of a backend with `mma_tile` can only be compared with a device product there; here it must
                    # at least be finite and positive for the same weight.
                    route === :tile && T == 4 && name == "q" && @test all(e -> isfinite(e) && e > 0, ProductBound.tile_bound(tb, act))
                end
            end
        end
        release!(c.ds)
        release!(c.head)
        release!(c.target)
    end
end

@testitem "draft_block! and inject! on every route equal the Float64 reference, T in 1, 4, 8, 9, 16" setup = [Dev, DFlashRef, GGMLRef, DFlashDraftFixture] begin
    using AnviLLM, KernelAbstractions, Random
    rng = Xoshiro(31)
    bf16 = Symbol("Core.BFloat16")
    typesets = (
        (; attn = :Q4_K, ffn = :Q4_K, fc = :Q4_K, conv = bf16, hidden = bf16, tables = bf16),
        (; attn = :Q8_0, ffn = :Q8_0, fc = :Q8_0, conv = bf16, hidden = bf16, tables = bf16),
        (; attn = bf16, ffn = bf16, fc = bf16, conv = bf16, hidden = bf16, tables = bf16),
    )
    # End-to-end agreement of the block's rows and the injected cells with the reference, by route, within fixed relative
    # limits (about 100 times the Float32 unit roundoff). They are a sanity check of the composition, not derived bounds:
    # the derived bounds are those of the products, in the item "dflash_product! on every route ...".
    block_rtol = (; tile = 2.0e-5, cols = 1.0e-5, few = 2.0e-5)
    inject_rtol = (; tile = 2.0e-5, cols = 1.0e-5, few = 2.0e-5)
    for types in typesets
        c = draft_case(DevArray; block = 16, chunk = 16, pos0 = 32, types, seed = 31)
        backend = get_backend(c.ds.g)
        eps = Float64(c.head.eps)
        E = c.head.nembd
        routes = [:tile, :cols]
        AnviLLM.has_few(backend, c.head.layers[1].mats.q.fmt) && push!(routes, :few)
        ctx = inject_kv(Float64.(c.feats), 0:(c.pos0 - 1), c.ref, eps)
        for T in (4, 8, 9, 16)
            n = T - 1
            X = embedding_rows(c.tf, "token_embd.weight", [301; fill(c.head.mask_token, n)])
            expected = draft_block(X, c.pos0, ctx, c.ref, eps)
            scale = maximum(abs, expected)
            for route in routes
                AnviLLM.route_available(route, c.head.layers[1].mats.q, T, backend) || continue
                draft_block!(c.ds, c.head, 301, c.pos0, n; prefer = route)
                got = reshape(Array(c.ds.blk.h)[1:(E * T)], E, T)
                @test got ≈ expected rtol = block_rtol[route] atol = block_rtol[route] * scale
            end
        end
        # Injection writes `T` positions from 10, past the window of 6, into a state of its own.
        ds = DFlashState(c.head, c.target; ctx = 64, chunk = 16, cache_k = F32Format(), cache_v = F32Format())
        hd, nkv, p0 = c.head.headdim, c.head.nkv, 10
        for T in (1, 4, 8, 9, 16)
            feats = randn(rng, Float32, c.head.fc.K, T)
            expected = inject_kv(Float64.(feats), p0:(p0 + T - 1), c.ref, eps)
            for route in routes
                AnviLLM.route_available(route, c.head.fc, T, backend) || continue
                inject!(ds, c.head, DevArray(vec(feats)), p0, T; prefer = route)
                for (il, cache) in enumerate(ds.caches)
                    K = reshape(Array(cache.k), hd, nkv, cache.nslots)
                    V = reshape(Array(cache.v), hd, nkv, cache.nslots)
                    for p in p0:(p0 + T - 1)
                        slot = p % cache.nslots + 1
                        r = inject_rtol[route]
                        @test K[:, :, slot] ≈ expected[il].K[:, :, p - p0 + 1] rtol = r atol = r * maximum(abs, expected[il].K)
                        @test V[:, :, slot] ≈ expected[il].V[:, :, p - p0 + 1] rtol = r atol = r * maximum(abs, expected[il].V)
                    end
                end
            end
        end
        release!(ds)
        release!(c.ds)
        release!(c.head)
        release!(c.target)
    end
end

@testitem "candidates equal the reference as sets by token id, and the lattice scores equal it" setup = [Dev, DFlashRef, DFlashDraftFixture] begin
    using AnviLLM
    # Blocks of the drafter's full size and a shorter one.
    for n in (7, 4)
        c = draft_case(DevArray; seed = 22)
        anchor, pos0 = 301, c.pos0
        k = c.head.topk
        eps = Float64(c.head.eps)
        X = embedding_rows(c.tf, "token_embd.weight", [anchor; fill(c.head.mask_token, n)])
        ctx = inject_kv(Float64.(c.feats), 0:(pos0 - 1), c.ref, eps)
        hid = draft_block(X, pos0, ctx, c.ref, eps)
        logits = embedding_rows(c.tf, "output.weight", 0:(c.target.output.w.M - 1))' * hid
        rank = c.head.rank
        Wh = DFlashDraftFixture.weight(c.f, "selector_hidden.weight")
        pred = embedding_rows(c.f, "selector_predecessor.weight", 0:(c.target.output.w.M - 1))
        succ = embedding_rows(c.f, "selector_successor.weight", 0:(c.target.output.w.M - 1))
        cand, score = selector_lattice(logits, hid, anchor, Wh, pred, succ, k)
        draft_block!(c.ds, c.head, anchor, pos0, n)
        lat = reshape(Array(c.ds.blk.lat)[1:((k + k^2) * n)], k + k^2, n)
        mine = [Int.(lat[1:k, i]) for i in 1:n]
        @test Int.(Array(c.ds.blk.cand))[1:(k * n)] == reduce(vcat, mine)
        scale = maximum(maximum(abs, s) for s in score)
        for i in 1:n
            @test Set(mine[i]) == Set(cand[i])
            for j in 1:k, cc in 1:k
                jr = i == 1 ? 1 : findfirst(==(mine[i - 1][j]), cand[i - 1])
                cr = findfirst(==(mine[i][cc]), cand[i])
                @test lat[k + (j - 1) * k + cc, i] ≈ score[i][jr, cr] rtol = 1.0e-4 atol = 1.0e-5 * scale
            end
        end
        release!(c.ds)
        release!(c.head)
        release!(c.target)
    end
end

@testitem "a drafter in Q2_K, Q4_0 and BF16 (Q4_0 convolutions and selector tables) drafts the reference block and lattice" setup = [Dev, DFlashRef, DFlashDraftFixture] begin
    using AnviLLM
    # The formats of a mixed-quantization drafter file: Q2_K feed-forward weights, Q4_0 attention, fc, convolution
    # projections and selector tables, a BF16 selector hidden matrix. Rank 32 is one Q4_0 block per table row, rank 256 eight.
    types = (; attn = :Q4_0, ffn = :Q2_K, fc = :Q4_0, conv = :Q4_0, hidden = Symbol("Core.BFloat16"), tables = :Q4_0)
    for rank in (32, 256)
        c = draft_case(DevArray; seed = 23, rank, types)
        @test (c.head.fc.fmt, c.head.layers[1].mats.up.fmt, c.head.layers[1].mats.q.fmt, c.head.layers[1].mats.attn_conv_proj.fmt) ==
            (Q4_0Format(), AnviLLM.Q2KFormat(), Q4_0Format(), Q4_0Format())
        @test (c.head.selector.hidden.fmt, c.head.selector.predecessor.fmt, c.head.rank) == (AnviLLM.BF16Format(), Q4_0Format(), rank)
        n, anchor, pos0, k = 7, 302, c.pos0, c.head.topk
        eps = Float64(c.head.eps)
        X = embedding_rows(c.tf, "token_embd.weight", [anchor; fill(c.head.mask_token, n)])
        ctx = inject_kv(Float64.(c.feats), 0:(pos0 - 1), c.ref, eps)
        hid = draft_block(X, pos0, ctx, c.ref, eps)
        draft_block!(c.ds, c.head, anchor, pos0, n)
        E = c.head.nembd
        got = reshape(Array(c.ds.blk.h)[1:(E * (n + 1))], E, n + 1)
        # The tolerances of the BF16 and K-quant drafter's items above.
        @test got ≈ hid rtol = 5.0e-6 atol = 1.0e-6 * maximum(abs, hid)
        V = c.target.output.w.M
        logits = embedding_rows(c.tf, "output.weight", 0:(V - 1))' * hid
        Wh = DFlashDraftFixture.weight(c.f, "selector_hidden.weight")
        pred = embedding_rows(c.f, "selector_predecessor.weight", 0:(V - 1))
        succ = embedding_rows(c.f, "selector_successor.weight", 0:(V - 1))
        cand, score = selector_lattice(logits, hid, anchor, Wh, pred, succ, k)
        lat = reshape(Array(c.ds.blk.lat)[1:((k + k^2) * n)], k + k^2, n)
        mine = [Int.(lat[1:k, i]) for i in 1:n]
        scale = maximum(maximum(abs, s) for s in score)
        for i in 1:n
            @test Set(mine[i]) == Set(cand[i])
            for j in 1:k, cc in 1:k
                jr = i == 1 ? 1 : findfirst(==(mine[i - 1][j]), cand[i - 1])
                cr = findfirst(==(mine[i][cc]), cand[i])
                @test lat[k + (j - 1) * k + cc, i] ≈ score[i][jr, cr] rtol = 1.0e-4 atol = 1.0e-5 * scale
            end
        end
        release!(c.ds)
        release!(c.head)
        release!(c.target)
    end
    # A quantized table whose rows are not whole blocks cannot be read by rows.
    f = AnviLLM.dflash_synthetic(; types)
    tf = first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer"))))
    target = load_model(tf, DevArray; warm = false, nctx = 32)
    @test_throws "selector_predecessor.weight is Q4_0Format, whose blocks of 32 values do not divide selector_rank = 16; such a table must be BF16" load_dflash(f, DevArray, target)
    release!(target)
end

@testitem "the walk, including p_min stopping, equals the reference walk" setup = [Dev, DFlashRef, DFlashDraftFixture] begin
    using AnviLLM
    # Blocks of the drafter's full size and a shorter one.
    for n in (7, 4)
        c = draft_case(DevArray; seed = 23)
        anchor, pos0 = 302, c.pos0
        k = c.head.topk
        eps = Float64(c.head.eps)
        X = embedding_rows(c.tf, "token_embd.weight", [anchor; fill(c.head.mask_token, n)])
        ctx = inject_kv(Float64.(c.feats), 0:(pos0 - 1), c.ref, eps)
        hid = draft_block(X, pos0, ctx, c.ref, eps)
        V = c.target.output.w.M
        logits = embedding_rows(c.tf, "output.weight", 0:(V - 1))' * hid
        Wh = DFlashDraftFixture.weight(c.f, "selector_hidden.weight")
        cand, score = selector_lattice(
            logits, hid, anchor, Wh, embedding_rows(c.f, "selector_predecessor.weight", 0:(V - 1)), embedding_rows(c.f, "selector_successor.weight", 0:(V - 1)), k,
        )
        draft_block!(c.ds, c.head, anchor, pos0, n)
        drafts = zeros(Int, n)
        @test select_drafts!(drafts, c.ds, n) == n
        @test drafts == walk_drafts(cand, score)
        # The probability of each step of the chain; a `p_min` just above the smallest stops before that step.
        probs = Float64[]
        let pred = 1
            for i in 1:n
                s = score[i][pred, :]
                best = argmax(s)
                push!(probs, 1 / sum(exp.(s .- s[best])))
                pred = best
            end
        end
        order = sortperm(probs)
        s = order[1]
        p_min = (probs[s] + probs[order[2]]) / 2
        @test probs[order[2]] - probs[s] > 1.0e-3
        fill!(drafts, 0)
        @test select_drafts!(drafts, c.ds, n; p_min) == s - 1
        @test drafts[1:(s - 1)] == walk_drafts(cand, score; p_min)
        @test walk_drafts(cand, score; p_min) == walk_drafts(cand, score)[1:(s - 1)]
        @test select_drafts!(drafts, c.ds, n; p_min = 1.01) == 0
        @test_throws "drafts holds 3 values" select_drafts!(zeros(Int, 3), c.ds, n)
        release!(c.ds)
        release!(c.head)
        release!(c.target)
    end
end

@testitem "draft_block! does not read cells above pos0 + n" setup = [Dev, DFlashRef, DFlashDraftFixture] begin
    using AnviLLM
    anchor, n = 303, 7
    clean = draft_case(DevArray; sliding = (true, false), seed = 24)
    dirty = draft_case(DevArray; sliding = (true, false), seed = 24)
    pos0 = clean.pos0
    # Cells of positions pos0 + n + 1 and above, as an earlier, longer block leaves them. In the ring of
    # 15 slots they share slots with positions before the window; the full-length layer holds them by position.
    for (c, positions) in zip(dirty.ds.caches, ((pos0 + n + 1):(pos0 + n + 2), (pos0 + n + 1):(pos0 + n + 5)))
        for a in (c.k, c.v)
            h = Array(a)
            for p in positions
                s = p % c.nslots
                h[(s * 128 + 1):((s + 1) * 128)] .= 1.0f3
            end
            copyto!(a, h)
        end
    end
    draft_block!(clean.ds, clean.head, anchor, pos0, n)
    draft_block!(dirty.ds, dirty.head, anchor, pos0, n)
    @test all(isfinite, Array(dirty.ds.blk.h))
    @test Array(dirty.ds.blk.h) == Array(clean.ds.blk.h)
    @test Array(dirty.ds.blk.lat) == Array(clean.ds.blk.lat)
    # The planted cells are still there.
    c = dirty.ds.caches[2]
    @test all(==(1.0f3), Array(c.k)[((pos0 + n + 1) * 128 + 1):((pos0 + n + 2) * 128)])
    # The block's own cells are written at its positions: the first layer's keys are the reference's.
    L, ref = dirty.ref.layers[1], dirty.ref
    eps = Float64(dirty.head.eps)
    X = embedding_rows(dirty.tf, "token_embd.weight", [anchor; fill(dirty.head.mask_token, n)])
    nrm = reduce(hcat, rmsnorm(col, L.attn_norm, eps) for col in eachcol(X))
    Kb = L.k * conv(nrm, L.attn_conv_proj * nrm, L.attn_conv_base, 0, ref.group)
    c1 = dirty.ds.caches[1]
    cells = reshape(Array(c1.k), ref.hd, ref.nkv, c1.nslots)
    for t in 0:n
        heads = reshape(Kb[:, t + 1], ref.hd, ref.nkv)
        expected = reduce(hcat, rope_neox(rmsnorm(heads[:, j], L.k_norm, eps), pos0 + t, ref.rope_base) for j in 1:(ref.nkv))
        @test cells[:, :, (pos0 + t) % c1.nslots + 1] ≈ expected rtol = 1.0e-5 atol = 1.0e-5 * maximum(abs, expected)
    end
    for x in (clean, dirty)
        release!(x.ds)
        release!(x.head)
        release!(x.target)
    end
end

@testitem "draft_block! refuses a block the state cannot hold" setup = [Dev, DFlashDraftFixture] begin
    using AnviLLM
    # A vector indexed from 0.
    struct ZeroBased <: AbstractVector{Int}
        v::Vector{Int}
    end
    Base.size(z::ZeroBased) = size(z.v)
    Base.axes(z::ZeroBased) = (0:(length(z.v) - 1),)
    Base.getindex(z::ZeroBased, i::Int) = z.v[i + 1]
    c = draft_case(DevArray)
    @test_throws "block of 9 positions" draft_block!(c.ds, c.head, 5, c.pos0, 8)
    @test_throws "positions 60:67 are not within the state's 64 positions" draft_block!(c.ds, c.head, 5, 60, 7)
    @test_throws "outside the vocabulary" draft_block!(c.ds, c.head, 512, c.pos0, 7)
    @test_throws "the last draft_block! drafted 0" select_drafts!(zeros(Int, 7), c.ds, 7)
    draft_block!(c.ds, c.head, 5, c.pos0, 7)
    @test_throws "n = 6 rows, but the last draft_block! drafted 7" select_drafts!(zeros(Int, 7), c.ds, 6)
    @test_throws ArgumentError select_drafts!(ZeroBased(zeros(Int, 7)), c.ds, 7)
    release!(c.ds)
    release!(c.head)
    release!(c.target)
    # Cells never injected are refused, not read as zeros: a full-length layer reaches back to position 0, a window to pos0 - 5.
    c = draft_case(DevArray; sliding = (true, false), from = 10)
    @test_throws "layer 2's ring does not hold position 0" draft_block!(c.ds, c.head, 5, c.pos0, 7)
    release!(c.ds)
    release!(c.head)
    release!(c.target)
    c = draft_case(DevArray; from = 10)
    @test draft_block!(c.ds, c.head, 5, c.pos0, 7) === c.ds
    @test_throws "layer 1's ring does not hold position 21" draft_block!(c.ds, c.head, 5, 26, 7)
    release!(c.ds)
    release!(c.head)
    release!(c.target)
end

@testitem "draft_block! equals the reference with grouped heads (4 query heads over 2 key/value heads)" setup = [Dev, DFlashRef, DFlashDraftFixture] begin
    using AnviLLM
    c = draft_case(DevArray; nheads = 4, nkv = 2, seed = 25)
    @test (c.head.nheads, c.head.nkv) == (4, 2)
    anchor, n, pos0 = 304, 7, c.pos0
    eps = Float64(c.head.eps)
    X = embedding_rows(c.tf, "token_embd.weight", [anchor; fill(c.head.mask_token, n)])
    ctx = inject_kv(Float64.(c.feats), 0:(pos0 - 1), c.ref, eps)
    expected = draft_block(X, pos0, ctx, c.ref, eps)
    draft_block!(c.ds, c.head, anchor, pos0, n)
    got = reshape(Array(c.ds.blk.h), c.head.nembd, n + 1)
    @test got ≈ expected rtol = 5.0e-6 atol = 1.0e-6 * maximum(abs, expected)
    release!(c.ds)
    release!(c.head)
    release!(c.target)
end

@testitem "draft_block! with the default Float16 caches equals the reference to Float16 rounding" setup = [Dev, DFlashRef, DFlashDraftFixture] begin
    using AnviLLM
    c = draft_case(DevArray; cache = F16Format(), seed = 26)
    anchor, n, pos0 = 305, 7, c.pos0
    eps = Float64(c.head.eps)
    X = embedding_rows(c.tf, "token_embd.weight", [anchor; fill(c.head.mask_token, n)])
    ctx = inject_kv(Float64.(c.feats), 0:(pos0 - 1), c.ref, eps)
    expected = draft_block(X, pos0, ctx, c.ref, eps)
    @test eltype(c.ds.caches[1].k) == Float16
    draft_block!(c.ds, c.head, anchor, pos0, n)
    got = reshape(Array(c.ds.blk.h), c.head.nembd, n + 1)
    @test got ≈ expected rtol = 5.0e-3 atol = 2.0e-3 * maximum(abs, expected)
    release!(c.ds)
    release!(c.head)
    release!(c.target)
end

@testitem "topk_rows! takes the k best of each column, the lower id first among equal values, at any V" setup = [Dev] begin
    using AnviLLM, Random
    rng = Xoshiro(31)
    for V in (300, 100, 512, 7), k in (1, 5)
        k <= V || continue
        # Few distinct values, so that every column has ties, also among the best.
        logits = Float32.(rand(rng, 0:6, V, 3))
        ids = devzeros(Int32, 3k)
        vals = devzeros(Float32, 3k)
        AnviLLM.topk_rows!(ids, vals, DevArray(vec(logits)), V, k)
        for col in 1:3
            expected = sortperm(logits[:, col]; rev = true, alg = MergeSort)[1:k] .- 1
            @test Array(ids)[((col - 1) * k + 1):(col * k)] == expected
            @test Array(vals)[((col - 1) * k + 1):(col * k)] == logits[expected .+ 1, col]
        end
    end
    # The drafter's vocabulary spans many partitions. Each column has a pair of equal best values in two
    # partitions and 2k equal values just below them, scattered over the row, so the cut falls inside a tie.
    # The synthetic drafter's head.topk, 8, and 16 as in the released drafter.
    head_k = Int(AnviLLM.dflash_synthetic().metadata["dflash.selector_top_k"])
    for V in (202048, 1000), n in (1, 3, 15), k in unique((8, 16, head_k))
        logits = randn(rng, Float32, V, n)
        for col in 1:n
            top = maximum(view(logits, :, col))
            spots = randperm(rng, V)[1:(2k + 2)]
            logits[spots[1:2], col] .= top + 2
            logits[spots[3:end], col] .= top + 1
        end
        if V > 4096
            # The best pair of column 1 at ids 5000 and 9 * 4096 + 1: the second partition and the tenth.
            logits[:, 1] .= min.(logits[:, 1], 0.0f0)
            logits[[5001, 9 * 4096 + 2], 1] .= 3.0f0
        end
        ids = devzeros(Int32, n * k)
        vals = devzeros(Float32, n * k)
        AnviLLM.topk_rows!(ids, vals, DevArray(vec(logits)), V, k)
        got_ids, got_vals = Array(ids), Array(vals)
        for col in 1:n
            expected = sortperm(view(logits, :, col); rev = true, alg = MergeSort)[1:k]
            r = ((col - 1) * k + 1):(col * k)
            @test got_ids[r] == expected .- 1
            @test reinterpret(UInt32, got_vals[r]) == reinterpret(UInt32, logits[expected, col])
        end
        V > 4096 && @test got_ids[1:2] == [5000, 9 * 4096 + 1]
    end
    @test_throws "cannot select 8 of 7 values" AnviLLM.topk_rows!(devzeros(Int32, 8), devzeros(Float32, 8), devzeros(Float32, 7), 7, 8)
end

@testitem "draft_block! refuses cells the ring no longer holds as injected, and inject then draft sequences match the reference" setup = [Dev, DFlashRef, DFlashDraftFixture] begin
    using AnviLLM, Random
    # A block's own cells take their slots: after a draft at 20, the injected cells of 20..27 are gone, so a block
    # that rewinds to 24 cannot read 20..23; one at the same position needs only what is before it.
    c = draft_case(DevArray; seed = 27)
    draft_block!(c.ds, c.head, 5, 20, 7)
    @test draft_block!(c.ds, c.head, 5, 20, 7) === c.ds
    @test_throws "layer 1's ring does not hold position 20" draft_block!(c.ds, c.head, 5, 24, 7)
    # Re-injecting the rewound positions makes the block possible again, and it matches the reference.
    rng = Xoshiro(99)
    more = randn(rng, Float32, c.head.fc.K, 10)
    inject!(c.ds, c.head, DevArray(vec(more)), 20, 10)
    eps = Float64(c.head.eps)
    feats = hcat(c.feats, more)
    ctx = inject_kv(Float64.(feats), 0:29, c.ref, eps)
    X = embedding_rows(c.tf, "token_embd.weight", [301; fill(c.head.mask_token, 7)])
    expected = draft_block(X, 30, ctx, c.ref, eps)
    draft_block!(c.ds, c.head, 301, 30, 7)
    got = reshape(Array(c.ds.blk.h), c.head.nembd, 8)
    @test got ≈ expected rtol = 5.0e-6 atol = 1.0e-6 * maximum(abs, expected)
    release!(c.ds)
    release!(c.head)
    release!(c.target)
    # A ring of 15 slots holding 25..39 has lost 15..19, which a block at 20 reads.
    c = draft_case(DevArray; pos0 = 40, seed = 28)
    @test_throws "layer 1's ring does not hold position 15" draft_block!(c.ds, c.head, 5, 20, 7)
    @test draft_block!(c.ds, c.head, 5, 40, 7) === c.ds
    release!(c.ds)
    release!(c.head)
    release!(c.target)
end

@testitem "load_dflash refuses a drafter that would leave less than the reserve free" setup = [StubDevice] begin
    using AnviLLM, GGUFForge
    target = load_model(first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer")))), Array; warm = false, nctx = 32)
    f = only(AnviLLM.synthetic_ggufs(Val(:dflash)))
    need = sum(t -> t.name == "per_layer_token_embd.weight" ? 0 : length(GGUFForge.raw_tensor_bytes(f, t.name)), f.tensor_infos)
    try
        HOSTFREE[] = need + AnviLLM.DEVICE_RESERVE - 1
        @test_throws "the DFlash drafter's tensors take" load_dflash(f, Array, target)
        HOSTFREE[] = need + AnviLLM.DEVICE_RESERVE
        h = load_dflash(f, Array, target)
        @test h isa DFlashHead
        release!(h)
    finally
        HOSTFREE[] = nothing
    end
    release!(target)
end

@testitem "captured layer inputs equal the Float64 residual stream of a synthetic muse-glimmer at layers [0, 2, 3] for chunks of 5 and 13" setup = [Dev, DFlashDraftFixture] begin
    using AnviLLM, Random
    tf = glimmer_file(Xoshiro(31))
    m = load_model(tf, DevArray; warm = false, nctx = 64)
    layers = [0, 2, 3]
    ids = rand(Xoshiro(32), 0:(m.embed.M - 1), 29)
    ref = glimmer_layer_inputs(tf, ids, layers)
    # The tolerance is an empirical margin, not a derived bound: on the CPU (chunk 5, Float32 products) the largest
    # difference measured 2.7e-6 of the stream's largest value 9.8, and the margin leaves room for the Float16 tile
    # parts of chunk 13. The error this test guards against is a wrong layer or column, which moves values by order
    # one: the inputs of layers 1, 2, 3 in place of 0, 2, 3 differ from the reference by more than ten times `tol`.
    tol = 1.0e-3 * maximum(abs, ref)
    @test maximum(abs, glimmer_layer_inputs(tf, ids, [1, 2, 3]) .- ref) > 10tol
    for chunk in (5, 13)
        if chunk > AnviLLM.COLS_MAX && !AnviLLM.has_chunk_matmul(DEV_BACKEND)
            @info "chunks of $chunk need has_chunk_matmul, which $DEV_BACKEND does not provide"
            continue
        end
        st = ModelState(m, DevArray; nctx = 64, chunk, prefill_parts = 2, cache_k = F32Format(), cache_v = F32Format(), capture = layers)
        got = fill(NaN32, size(ref))
        prefill!(st, m, ids; on_chunk = (s, c) -> (got[:, c] = Array(captured(s, length(c)))))
        err = maximum(abs, got .- ref)
        @info "chunk $chunk: largest difference from the Float64 stream $err, tolerance $tol"
        @test err <= tol
        release!(st)
    end
    release!(m)
end

@testitem "a replayed chunk graph still captures" setup = [Dev, DFlashDraftFixture] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, Random
    m = load_model(glimmer_file(Xoshiro(33)), DevArray; warm = false, nctx = 64)
    ids = rand(Xoshiro(34), 0:(m.embed.M - 1), 12)
    states = [ModelState(m, DevArray; nctx = 64, chunk = 8, graphs, capture = [0, 2, 3]) for graphs in (true, false)]
    sg, sd = states
    # Three chunks of 4 within attention's first 64 positions: one recording, then two replays with other tokens.
    keys = map(0:4:8) do p
        for s in states
            prefill!(s, m, view(ids, (p + 1):(p + 4)), p)
        end
        @test Array(captured(sg, 4)) == Array(captured(sd, 4))
        sg.graphs.chunks[4].key
    end
    @test !isnothing(sg.graphs.chunks[4].exec)
    @test allequal(keys)
    foreach(release!, states)
    release!(m)
end

@testitem "without capture the logits are bitwise unchanged and the state's buffers are the same sizes" setup = [Dev, DFlashDraftFixture] begin
    using AnviLLM, Random
    m = load_model(glimmer_file(Xoshiro(35)), DevArray; warm = false, nctx = 64)
    layers = [0, 2, 3]
    ids = rand(Xoshiro(36), 0:(m.embed.M - 1), 20)
    V = m.output.w.M
    for chunk in (5, 13)
        chunk > AnviLLM.COLS_MAX && !AnviLLM.has_chunk_matmul(DEV_BACKEND) && continue
        sizes = (Pair{String, Int}[], Pair{String, Int}[])
        states = map(sizes, (Int[], layers)) do placed, capture
            td(x) = (x isa AbstractArray && push!(placed, string(eltype(x)) => length(x)); DevArray(x))
            ModelState(m, td; nctx = 64, chunk, capture)
        end
        # The state with capture holds one more array, the captured columns; every other array is the same.
        @test sort(vcat(sizes[1], "Float32" => length(layers) * m.nembd * chunk)) == sort(sizes[2])
        @test isnothing(states[1].pre.cap)
        all_logits = map(states) do st
            L = DevArray(zeros(Float32, V * chunk))
            prefill!(st, m, view(ids, 1:chunk); logits = L)
            prefill!(st, m, view(ids, (chunk + 1):(length(ids) - 1)), chunk)
            forward!(st, m, last(ids), length(ids) - 1)
            (Array(L), Array(st.logits))
        end
        @test all_logits[1] == all_logits[2]
        foreach(release!, states)
    end
    release!(m)
end

@testitem "ModelState refuses a capture outside the chunk path or the model's layers" setup = [Dev] begin
    using AnviLLM
    m = load_model(first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer")))), DevArray; warm = false, nctx = 32)
    @test_throws "capture needs chunk > 0" ModelState(m, DevArray; nctx = 32, capture = [0])
    @test_throws "chunk = -1 must not be negative" ModelState(m, DevArray; nctx = 32, chunk = -1, capture = [0])
    @test_throws "capture = [2, 0] must be ascending" ModelState(m, DevArray; nctx = 32, chunk = 4, capture = [2, 0])
    @test_throws "capture = [1, 1] must be ascending" ModelState(m, DevArray; nctx = 32, chunk = 4, capture = [1, 1])
    @test_throws "capture = [0, 5] names layers outside 0:4" ModelState(m, DevArray; nctx = 32, chunk = 4, capture = [0, 5])
    @test_throws "capture = [-1] names layers outside 0:4" ModelState(m, DevArray; nctx = 32, chunk = 4, capture = [-1])
    m2 = AnviLLM.Model(m.kinds, m.order, m.embed, m.embed_scale, m.embed_norm, m.output, m.nembd, m.eps, m.ids0, m.offload, 2, m.host)
    @test_throws "capture needs a model with one residual stream, not 2" ModelState(m2, DevArray; nctx = 32, chunk = 4, capture = [0])
    st = ModelState(m, DevArray; nctx = 32, chunk = 4)
    @test_throws "the state captures no layer inputs" captured(st, 1)
    release!(st)
    st = ModelState(m, DevArray; nctx = 32, chunk = 4, capture = [1])
    @test_throws "captured(st, 5): the state holds columns for chunks of at most 4 positions" captured(st, 5)
    @test size(captured(st, 3)) == (m.nembd, 3)
    release!(st)
    release!(m)
end

# A synthetic target that is a bigram over 15 tokens and a drafter whose selector encodes it.
@testmodule DFlashSpecFixture begin
    export rigged_pair, tokens_agree, top2_margin, plain_greedy, walk_values, cut_threshold, stop_rule_decode
    using AnviLLM, GGUFForge, Random

    bf16(x) = UInt16(reinterpret(UInt32, Float32(x)) >> 16)

    # The synthetic muse-glimmer target with Float32 embedding and output matrices: its layers are zero, so the
    # stream is the normalized embedding row and the target is a bigram. Token `C[d]` has the embedding `e_d`, the
    # mask token 511 `e_16`; output row `f(C[d])` is `e_d` and every token of `C` has `e_16` too, so after `C[d]`
    # the target's logit is that of one product (16, times the logit scale) for `f(C[d])` and zero for every other token.
    function rigged_target(C, f)
        g = first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer"))))
        big = ("token_embd.weight", "output.weight")
        ts = [(i.name, i.name in big ? :Float32 : GGUFForge.tensor_meta(g, i.name).dtype, collect(Int, i.dims)) for i in g.tensor_infos]
        t = AnviLLM.synthetic_gguf(g.metadata, ts)
        E = reshape(reinterpret(Float32, GGUFForge.raw_tensor_bytes(t, "token_embd.weight")), 256, :)
        O = reshape(reinterpret(Float32, GGUFForge.raw_tensor_bytes(t, "output.weight")), 256, :)
        fill!(E, 0)
        fill!(O, 0)
        for (d, c) in enumerate(C)
            E[d, c + 1] = 1
            O[d, f[c] + 1] = 1
            O[16, c + 1] = 1
        end
        E[16, 511 + 1] = 1
        return t
    end

    # The synthetic drafter with top-k 15 and zero layers: every row of its block is the mask's embedding, so its
    # candidates are `C` (all with the same logit) in every row. Its selector's gate is 1 in each of the 16 ranks,
    # the predecessor row of `C[d]` is `e_d` and successor `f(C[d])` has `lift(C[d])` (4) in rank `d`: the score of
    # `f(c)` after `c` is `lift(c)` above the others, except after `wrong`, where `f(f(wrong))` has it instead.
    function rigged_drafter(C, f; wrong = nothing, lift = Returns(4), block_size = nothing, sliding = (true, true))
        df = AnviLLM.dflash_synthetic(; sliding)
        df.metadata["dflash.selector_top_k"] = UInt32(length(C))
        isnothing(block_size) || (df.metadata["dflash.block_size"] = UInt32(block_size))
        H = reshape(reinterpret(UInt16, GGUFForge.raw_tensor_bytes(df, "selector_hidden.weight")), 256, :)
        P = reshape(reinterpret(UInt16, GGUFForge.raw_tensor_bytes(df, "selector_predecessor.weight")), 16, :)
        S = reshape(reinterpret(UInt16, GGUFForge.raw_tensor_bytes(df, "selector_successor.weight")), 16, :)
        H[16, :] .= bf16(1 / 16)
        for (d, c) in enumerate(C)
            P[d, c + 1] = bf16(1)
            S[d, (c == wrong ? f[f[c]] : f[c]) + 1] = bf16(lift(c))
        end
        return df
    end

    # The target, the drafter, the 15 tokens `C`, the bigram `f` and the cycle `cyc` it runs through (`f(cyc[i]) = cyc[i + 1]`).
    # With `wrong`, the drafter's selector proposes `cyc[6]` after `cyc[4]`, where the target takes `cyc[5]`. With
    # `lifts`, the score of the drafter's choice after `cyc[i]` is `lifts[i]` above the others. `edit!` may change the
    # target's file before it is loaded; `block_size` and `sliding` set the drafter's.
    function rigged_pair(DevArray; seed = 1, nctx = 256, wrong = false, lifts = fill(4, 15), edit! = identity, block_size = nothing, sliding = (true, true))
        rng = Xoshiro(seed)
        C = randperm(rng, 500)[1:15] .- 1
        cyc = shuffle(rng, C)
        f = Dict(cyc[i] => cyc[mod1(i + 1, 15)] for i in 1:15)
        m = load_model(edit!(rigged_target(C, f)), DevArray; warm = false, nctx)
        bad = wrong ? cyc[4] : nothing
        lift = Dict(zip(cyc, lifts))
        head = load_dflash(rigged_drafter(C, f; wrong = bad, lift = c -> lift[c], block_size, sliding), DevArray, m)
        return (; m, head, C, f, cyc)
    end

    # Plain greedy decoding of `n` tokens after `prompt` with `forward!` steps, and each step's logits' top-2 gap over
    # its largest logit.
    function plain_greedy(m, DevArray, prompt, n; nctx)
        st = ModelState(m, DevArray; nctx, chunk = 8)
        prefill!(st, m, prompt)
        out, margins = Int[], Float64[]
        for p in length(prompt):(length(prompt) + n - 1)
            l = Array(st.logits)
            push!(margins, top2_margin(l) / maximum(abs, l))
            greedy!(st)
            push!(out, Int(only(Array(st.row))))
            p < length(prompt) + n - 1 && forward!(st, m, Int32(out[end]), p)
        end
        release!(st)
        return out, margins
    end

    # Gap between the largest and the second-largest value of `v`.
    function top2_margin(v)
        i = argmax(v)
        return v[i] - maximum(v[j] for j in eachindex(v) if j != i)
    end

    # Greedy token sequences from two paths whose logits each lie within `tol` (relative to the largest logit) of
    # the exact ones. The tokens differ legitimately only where the reference logits' top-2 gap, `margins[i]` over
    # the largest logit, is at most `2tol`: each path may be `tol` off in opposite directions. The first `min_agree`
    # tokens must agree whatever their gaps. Past a legitimate difference the sequences are different texts and are
    # not compared.
    function tokens_agree(got, want, margins, tol; min_agree)
        length(got) == length(want) || return false
        min_agree <= length(want) || throw(ArgumentError("min_agree = $min_agree exceeds the $(length(want)) tokens"))
        got[1:min_agree] == want[1:min_agree] || return false
        i = findfirst(i -> got[i] != want[i], eachindex(want))
        return isnothing(i) || margins[i] <= 2tol
    end

    # The greedy walk of the last `n`-row block of `ds`, read from its lattice on the host: per row the token and the
    # probability `1 / Σ exp(score - best)` of the chosen successor.
    function walk_values(ds, n)
        k = ds.topk
        row = k + k * k
        lat = Float64.(Array(ds.blk.lat)[1:(n * row)])
        tokens, probs = Int[], Float64[]
        pred = 0
        for i in 0:(n - 1)
            s = lat[(i * row + k + pred * k + 1):(i * row + k + pred * k + k)]
            best = argmax(s)
            push!(tokens, Int(lat[i * row + best]))
            push!(probs, 1 / sum(exp.(s .- s[best])))
            pred = best - 1
        end
        return tokens, probs
    end

    # A threshold that stops a walk whose row values are `vals` (each at most 1) before row `j + 1`, or `nothing`
    # when no threshold does: row `j + 1` must be below every row before it.
    function cut_threshold(vals, j)
        j == length(vals) && return minimum(vals) / 2
        head = iszero(j) ? 1.0 : minimum(vals[1:j])
        return vals[j + 1] < head ? (vals[j + 1] + head) / 2 : nothing
    end

    # Greedy decoding of `n` tokens with the rigged pair `r` and a block of 15 masks walked with `p_min`, and plain
    # decoding: `(got, want, margins, sp)`.
    function stop_rule_decode(DevArray, r, prompt, n, p_min; nctx)
        want, margins = plain_greedy(r.m, DevArray, prompt, n; nctx)
        st = ModelState(r.m, DevArray; nctx, chunk = 16, capture = r.head.target_layers)
        ds = DFlashState(r.head, r.m; ctx = nctx, chunk = 16)
        sp = Speculator(r.m, r.head, st, ds; nmax = 15, p_min)
        got = [AnviLLM.start!(sp, prompt)]
        while length(got) < n
            append!(got, AnviLLM.cycle!(sp))
        end
        return resize!(got, n), want, margins, sp
    end
end

@testitem "greedy DFlash speculation gives the target-alone tokens for 200 tokens with drafts accepted" setup = [Dev, DFlashSpecFixture] begin
    using AnviLLM
    # The drafter's layers are zero, so its drafts come from the selector tables alone: this checks the speculator's
    # plumbing (injection, block, walk, verification), not drafts that depend on the injected context.
    for wrong in (false, true)
        r = rigged_pair(DevArray; nctx = 256, wrong)
        prompt = [r.cyc[3], r.cyc[9]]
        want, margins = plain_greedy(r.m, DevArray, prompt, 200; nctx = 256)
        st = ModelState(r.m, DevArray; nctx = 256, chunk = 8, capture = r.head.target_layers)
        ds = DFlashState(r.head, r.m; ctx = 256, chunk = 8)
        sp = Speculator(r.m, r.head, st, ds; nmax = 7)
        blocks = Int[]
        got = [AnviLLM.start!(sp, prompt)]
        while length(got) < 200
            append!(got, AnviLLM.cycle!(sp))
            push!(blocks, ds.last_n[])
        end
        resize!(got, 200)
        # Each logit is one product of exact weights and a normalized one-hot row (a few Float32 roundings in the
        # norm, the scale and the soft cap), so both paths are within 1e-5 of the exact logits; every reference
        # gap is the whole largest logit, so no difference is a near-tie.
        tol = 1.0e-5
        @test minimum(margins) > 2tol
        @test tokens_agree(got, want, margins, tol; min_agree = 1)
        # The block is a full one (7 masks) in every cycle away from the context's end.
        @test all(==(7), blocks)
        if !wrong
            @test sp.drafted > 0 && sp.accepted == sp.drafted
        else
            # After `cyc[4]` the drafter proposes another token than the target's: some drafts are kept, some not.
            @test 0 < sp.accepted < sp.drafted
        end
        foreach(release!, (sp, st, ds))
        release!(r.head)
        release!(r.m)
    end
    # Sampled decoding with probabilistic drafts is reproducible from the seed.
    r = rigged_pair(DevArray; nctx = 256)
    st = ModelState(r.m, DevArray; nctx = 256, chunk = 8, capture = r.head.target_layers)
    ds = DFlashState(r.head, r.m; ctx = 256, chunk = 8)
    sampling = SamplingParams(temperature = 0.2, top_k = 0, top_p = 1, min_p = 0)
    sp = Speculator(r.m, r.head, st, ds; nmax = 7, sampling, seed = 5, draft_sampling = :probabilistic)
    runs = [(generate!(sp, [r.cyc[3], r.cyc[9]], 60), sp.drafted, sp.accepted) for _ in 1:2]
    @test runs[1] == runs[2]
    @test runs[1][3] > 0
    foreach(release!, (sp, st, ds))
    release!(r.head)
    release!(r.m)
end

@testitem "a walk cut at row j drafts exactly the first j tokens" setup = [Dev, DFlashSpecFixture] begin
    using AnviLLM
    n = 15
    r = rigged_pair(DevArray; nctx = 64, lifts = range(7, 0.1; length = 15), block_size = 16)
    st = ModelState(r.m, DevArray; nctx = 64, chunk = 16, capture = r.head.target_layers)
    ds = DFlashState(r.head, r.m; ctx = 64, chunk = 16)
    sp = Speculator(r.m, r.head, st, ds; nmax = n)
    # The prompt's next token is `cyc[1]`, so the walk runs through `cyc[1:15]` and its rows' values fall from the first
    # to the last: every length 0 to 15 has a threshold that cuts the walk there.
    AnviLLM.start!(sp, [r.cyc[3], r.cyc[15]])
    draft_block!(ds, r.head, sp.rows[end], sp.n, n)
    full, probs = walk_values(ds, n)
    drafts = zeros(Int, n)
    @test select_drafts!(drafts, ds, n) == n
    @test drafts == full
    @test issorted(probs; rev = true) && allunique(probs)
    for j in 0:n
        fill!(drafts, 0)
        count = select_drafts!(drafts, ds, n; p_min = cut_threshold(probs, j))
        @test count == j
        @test drafts[1:count] == full[1:j]
    end
    foreach(release!, (sp, st, ds))
    release!(r.head)
    release!(r.m)
end

@testitem "a cut draft verifies and rolls back like a short block" setup = [Dev, DFlashDraftFixture, DFlashSpecFixture] begin
    using AnviLLM, Random
    # The target's attention inputs are random and its attention output zero: its tokens stay the bigram's, and each
    # position's keys and values depend on its token and position.
    nctx, chunk, n = 512, 16, 15
    attention_inputs!(t) = randomize!(t, Xoshiro(3), [i.name for i in t.tensor_infos if occursin(r"\.attn_(norm|k|v|k_norm)\.weight$", i.name)])
    caches(s) = [c for kind in s.states for layer in kind for c in layer if c isa AnviLLM.KVCache]
    # Both states store Float16 keys and values computed in Float32 by paths that agree to a few Float32 roundings of
    # the position's largest value, which may move a stored value by one Float16 spacing at that largest value.
    near(x, y) = maximum(abs.(Float32.(x) .- Float32.(y))) <= eps(maximum(abs, y))
    # Positions before `sp.n` whose cells differ between the states, of those that no chunk of up to `chunk` positions
    # from `sp.n - 1` on has overwritten in a ring.
    function differing(sp, plain)
        bad = Tuple{Int, Int}[]
        for (l, (a, b)) in enumerate(zip(caches(sp.st), caches(plain)))
            E = length(a.k) ÷ a.nslots
            Ka, Va, Kb, Vb = Array(a.k), Array(a.v), Array(b.k), Array(b.v)
            for p in max(0, sp.n + chunk - 1 - a.nslots):(sp.n - 1)
                cells = ((p % a.nslots) * E + 1):((p % a.nslots + 1) * E)
                near(view(Ka, cells), view(Kb, cells)) && near(view(Va, cells), view(Vb, cells)) || push!(bad, (l, p))
            end
        end
        return bad
    end
    # With `wrong`, the drafter proposes a wrong token after `cyc[4]`, so a cycle whose walk passes it keeps part of its
    # draft and rolls the rest back. Its walk then skips `cyc[5]`, so its rows fall for at most 14 rows: no threshold
    # cuts it at 14.
    for (wrong, lengths) in ((false, 1:n), (true, [1:13; n]))
        r = rigged_pair(DevArray; nctx, wrong, lifts = range(7, 0.1; length = 15), block_size = 16, edit! = attention_inputs!)
        st = ModelState(r.m, DevArray; nctx, chunk, capture = r.head.target_layers)
        ds = DFlashState(r.head, r.m; ctx = nctx, chunk)
        sp = Speculator(r.m, r.head, st, ds; nmax = n)
        plain = ModelState(r.m, DevArray; nctx, chunk)
        prompt = [r.cyc[3], r.cyc[15]]
        AnviLLM.start!(sp, prompt)
        prefill!(plain, r.m, prompt)
        # Each length in turn: a cycle whose walk can be cut there is cut there by `p_min`, set from the walk's
        # probabilities read beforehand (the cycle drafts the same block again); any other cycle is cut to no draft.
        todo = collect(lengths)
        rolled = Ref(0)
        for _ in 1:300
            isempty(todo) && break
            sp.p_min = 0
            AnviLLM.drafter_propose!(sp, r.head, n)
            _, probs = walk_values(ds, n)
            θ = cut_threshold(probs, first(todo))
            j = isnothing(θ) ? 0 : popfirst!(todo)
            sp.p_min = something(θ, cut_threshold(probs, 0))
            pos0, d0, a0 = sp.n, sp.drafted, sp.accepted
            AnviLLM.cycle!(sp)
            k, a = sp.drafted - d0, sp.accepted - a0
            @test k == j
            @test sp.n == pos0 + a + 1
            @test ds.valid[] == sp.n
            for (i, t) in pairs(sp.history[(pos0 + 1):(pos0 + a + 1)])
                forward!(plain, r.m, Int32(t), pos0 + i - 1)
            end
            @test isempty(differing(sp, plain))
            0 < k && a < k && (rolled[] += 1)
        end
        @test isempty(todo)
        @test wrong == (rolled[] > 0)
        @test all(c -> maximum(abs, Array(c.k)) > 0 && maximum(abs, Array(c.v)) > 0, caches(st))
        # The drafter's sliding ring wrapped.
        @test sp.n > 2 * ds.caches[1].nslots
        foreach(release!, (sp, st, ds, plain))
        release!(r.head)
        release!(r.m)
    end
end

# 0.5 is the `p_min` that bench/dflash/stop_rule.jl chose on Muse Glimmer 1.5's recorded cycles, on a plateau where
# 0.45 and 0.55 score within 2%. The rigged drafter's rows have probabilities from 0.99 down to 0.07.
@testitem "greedy DFlash tokens equal plain decoding with the stop rule on" setup = [Dev, DFlashSpecFixture] begin
    using AnviLLM
    # Full-attention drafter layers: the drafter's cache does not wrap.
    r = rigged_pair(DevArray; nctx = 256, lifts = range(7, 0.1; length = 15), block_size = 16, sliding = (false, false))
    got, want, margins, sp = stop_rule_decode(DevArray, r, [r.cyc[3], r.cyc[9]], 200, 0.5; nctx = 256)
    tol = 1.0e-5
    @test minimum(margins) > 2tol
    @test tokens_agree(got, want, margins, tol; min_agree = 1)
    # The rule cut walks: the mean verify length is below the full block's 16.
    @test 0 < sp.accepted && 1 + sp.drafted / sp.cycles < 16
    @test all(c -> c.nslots == 256, sp.ds.caches)
    foreach(release!, (sp, sp.st, sp.ds))
    release!(r.head)
    release!(r.m)
end

@testitem "the stop rule changes no token across a ring wrap" setup = [Dev, DFlashSpecFixture] begin
    using AnviLLM
    r = rigged_pair(DevArray; nctx = 256, lifts = range(7, 0.1; length = 15), block_size = 16)
    got, want, margins, sp = stop_rule_decode(DevArray, r, [r.cyc[3], r.cyc[9]], 200, 0.5; nctx = 256)
    tol = 1.0e-5
    @test minimum(margins) > 2tol
    @test tokens_agree(got, want, margins, tol; min_agree = 1)
    @test 0 < sp.accepted && 1 + sp.drafted / sp.cycles < 16
    # The drafter's sliding rings wrapped several times.
    @test all(c -> sp.n > 4 * c.nslots, sp.ds.caches)
    foreach(release!, (sp, sp.st, sp.ds))
    release!(r.head)
    release!(r.m)
end

@testitem "drafts after a rejection equal those of a fresh state injected with only the committed positions" setup = [Dev, DFlashDraftFixture, DFlashSpecFixture] begin
    using AnviLLM, Random
    # The rigged bigram target with a drafter of random weights, a sliding layer and a full one: its drafts are
    # rejected at once, and its cells and lattice depend on the injected context. A lookup proposes from the
    # prompt's "y x f(x) f(f(x))" and then wrong tokens, so a cycle keeps part of its draft.
    r = rigged_pair(DevArray; nctx = 256)
    df = AnviLLM.dflash_synthetic(; sliding = (true, false))
    randomize!(df, Xoshiro(5), [i.name for i in df.tensor_infos])
    head = load_dflash(df, DevArray, r.m)
    nmax = 7
    x = r.cyc[1]
    y = r.cyc[15]
    prompt = [y, x, r.f[x], r.f[r.f[x]], 500, 501, 502, 503, 504, 505, 506, 507, y]
    lookup = AnviLLM.Lookup(["ngram-simple"]; spec_ngram_simple_size_n = 2, spec_ngram_simple_size_m = 7)
    st = ModelState(r.m, DevArray; nctx = 256, chunk = 8, capture = head.target_layers)
    ds = DFlashState(head, r.m; ctx = 256, chunk = 8)
    sp = Speculator(r.m, head, st, ds; nmax, lookup)
    # The fresh state gets the committed positions only, each from the same target inputs, at the same positions
    # and in inject calls of the same widths as the speculator's state got them: the prompt's chunks from a fresh
    # target state that runs the prompt in the same chunks, and each cycle's committed tokens run through that
    # state as one chunk of the kept `a + 1` positions. The rigged target's layers are zero, so a captured column
    # is its token's normalized embedding row whatever the chunk's width; the same kernels on the same inputs give
    # the same bits, so the cells are compared bit for bit, and a capture that holds other tokens' inputs, or
    # injects them at other positions, differs.
    fst = ModelState(r.m, DevArray; nctx = 256, chunk = 8, capture = head.target_layers)
    fds = DFlashState(head, r.m; ctx = 256, chunk = 8)
    prefill!(fst, r.m, prompt; on_chunk = (s, c) -> inject!(fds, head, AnviLLM.captured_columns(s, head, length(c)), first(c) - 1, length(c)))
    E = head.nkv * head.headdim
    # Positions of `0:n-1` whose cells differ between the two states, each layer's held by the speculator's ring.
    function differing(n)
        bad = Tuple{Int, Int}[]
        for (l, (a, b)) in enumerate(zip(ds.caches, fds.caches))
            Ka, Va, Kb, Vb = Array(a.k), Array(a.v), Array(b.k), Array(b.v)
            for p in 0:(n - 1)
                s = p % a.nslots
                ds.slot_pos[l][s + 1] == p || continue
                cells = (s * E + 1):((s + 1) * E)
                fds.slot_pos[l][s + 1] == p && view(Ka, cells) == view(Kb, cells) && view(Va, cells) == view(Vb, cells) || push!(bad, (l, p))
            end
        end
        return bad
    end
    AnviLLM.start!(sp, prompt)
    kept = Int[]
    for _ in 1:12
        n0, d0, a0 = sp.n, sp.drafted, sp.accepted
        AnviLLM.cycle!(sp)
        nd, a = sp.drafted - d0, sp.accepted - a0
        committed = sp.history[(n0 + 1):(n0 + a + 1)]
        prefill!(fst, r.m, committed, n0; on_chunk = (s, c) -> inject!(fds, head, AnviLLM.captured_columns(s, head, length(c)), n0 + first(c) - 1, length(c)))
        a < nd && push!(kept, a)
        @test isempty(differing(sp.n))
        # Every cell the next block attends is held by the speculator's ring.
        @test all(enumerate(zip(head.layers, ds.caches))) do (l, (L, c))
            all(p -> ds.slot_pos[l][p % c.nslots + 1] == p, AnviLLM.first_position(sp.n, L.window):(sp.n - 1))
        end
        drafts = AnviLLM.drafter_propose!(sp, head, nmax)
        draft_block!(fds, head, sp.rows[end], sp.n, nmax)
        want = zeros(Int, nmax)
        @test drafts == want[1:select_drafts!(want, fds, nmax)]
        @test Array(ds.blk.lat) == Array(fds.blk.lat)
    end
    # Both a whole rejection and a partial keep were compared.
    @test 0 in kept
    @test any(>(0), kept)
    # One wrong value in the cell of position 0, the farthest back, in the full layer, is found.
    v = Array(fds.caches[2].v)
    v[1] = nextfloat(v[1])
    copyto!(fds.caches[2].v, v)
    @test differing(sp.n) == [(2, 0)]
    foreach(release!, (sp, st, ds, fst, fds))
    release!(head)
    release!(r.head)
    release!(r.m)
end

@testitem "sparse-q verification accepts and replaces as `verify!`'s rule says" setup = [Dev, DFlashSpecFixture] begin
    using AnviLLM, Random
    r = rigged_pair(DevArray; nctx = 64)
    ds = DFlashState(r.head, r.m; ctx = 64, chunk = 8)
    k = ds.topk
    V = r.m.output.w.M
    row = k + k * k
    rng = MersenneTwister(4)
    # A hand-made lattice of two rows: distinct candidate ids per row, and scores per predecessor.
    n = 2
    cand = [randperm(rng, V)[1:k] .- 1 for _ in 1:n]
    lat = zeros(Float32, n * row)
    for i in 0:(n - 1)
        lat[(i * row + 1):(i * row + k)] .= cand[i + 1]
        lat[(i * row + k + 1):((i + 1) * row)] .= 1.5f0 .* randn(rng, Float32, k * k)
    end
    copyto!(ds.blk.lat, 1, DevArray(lat), 1, length(lat))
    copyto!(ds.blk.cand, 1, DevArray(Int32.(reduce(vcat, cand))), 1, n * k)
    ds.last_n[] = n
    temperature = 0.8
    params = SamplingParams(; temperature, top_k = 0, top_p = 1, min_p = 0)
    softmax(x) = (e = exp.(Float64.(x) .- maximum(x)); e ./ sum(e))
    target = [randn(rng, Float32, V) .* 1.5f0 for _ in 1:(n + 1)]
    # Put some of the target's mass on the candidates, so that proposals are kept and rejected.
    for i in 1:n
        target[i][cand[i][1:3] .+ 1] .+= 4.0f0
    end
    p = [softmax(t ./ temperature) for t in target]
    rj = Rejection(params, DevArray(target[1]), n; seed = 9)
    out = devzeros(Int32, 1)
    tdev = DevArray(reduce(vcat, target))
    drafts = zeros(Int, n)
    probs = zeros(k, n)
    q1 = softmax(lat[(k + 1):(2k)] ./ temperature)
    # The first row's q is the softmax at the temperature of the anchor's row (predecessor 0), on its candidates.
    @test sample_drafts!(drafts, probs, ds, n, temperature, Returns(0.3)) == n
    @test probs[:, 1] ≈ q1 rtol = 1.0e-12
    for i in 1:n
        AnviLLM.propose_sparse!(rj, i, DevArray(Int32.(cand[i])), DevArray(Float32.(probs[:, i])))
    end
    # Data movement: the row holds the probabilities at the candidates' ids and zero elsewhere.
    q = Array(AnviLLM.row(rj, rj.q, 1))
    @test q[cand[1] .+ 1] == Float32.(probs[:, 1])
    @test count(!iszero, q) == k
    N = 40_000
    urng = MersenneTwister(11)
    first_draft, first_token, second_token = zeros(Int, V), zeros(Int, V), zeros(Int, V)
    kept1 = Ref(0)
    for _ in 1:N
        sample_drafts!(drafts, probs, ds, n, temperature, () -> rand(urng))
        for i in 1:n
            AnviLLM.propose_sparse!(rj, i, DevArray(Int32.(cand[i])), DevArray(Float32.(probs[:, i])))
        end
        kept, token = verify!(out, rj, copy(tdev), drafts, Int[])
        tokens = [drafts[1:kept]; token]
        first_draft[drafts[1] + 1] += 1
        first_token[tokens[1] + 1] += 1
        kept1[] += kept >= 1
        length(tokens) >= 2 && (second_token[tokens[2] + 1] += 1)
    end
    # Pearson's statistic against the distribution, within five standard deviations of its mean.
    function agrees(pr, counts)
        e = pr .* sum(counts)
        used = e .> 5
        rest = sum(counts[.!used])
        df = count(used) - 1 + (iszero(rest) ? 0 : 1)
        stat = sum((counts[used] .- e[used]) .^ 2 ./ e[used]) + (iszero(rest) ? 0.0 : (rest - sum(e[.!used]))^2 / sum(e[.!used]))
        return stat < df + 5 * sqrt(2df)
    end
    qfull = zeros(V)
    qfull[cand[1] .+ 1] .= q1
    # The first draft follows q, the tokens chosen follow the target's p, and the first draft is kept with
    # probability sum(min(p, q)).
    @test agrees(qfull, first_draft)
    @test agrees(p[1], first_token)
    @test agrees(p[2], second_token)
    pk = sum(min.(p[1], qfull))
    @test abs(kept1[] / N - pk) < 5 * sqrt(pk * (1 - pk) / N)
    # At a very low temperature, a draw past the running sum (rounding) takes the best candidate, never one whose
    # probability is zero. Candidates in the lattice's order: seven of weight 1e-16, the best (the lowest id), seven
    # of weight zero (the highest ids). The sum in that order exceeds 1 while the running sum by id stays at 1, so
    # a uniform number just below 1 lands past the running sum.
    T = 0.01
    ids = [11:17; 10; 18:24]
    s = Float32[fill(T * log(1.0e-16), 7); 0; fill(-100, 7)]
    w = exp.((Float64.(s) .- maximum(s)) ./ T)
    u = prevfloat(1.0)
    @test u * sum(w) > foldl(+, w[sortperm(ids)])
    @test iszero(Float32(w[end] / sum(w)))
    low = zeros(Float32, row)
    low[1:k] .= ids
    low[(k + 1):(2k)] .= s
    copyto!(ds.blk.lat, 1, DevArray(low), 1, row)
    ds.last_n[] = 1
    @test sample_drafts!(drafts, probs, ds, 1, T, Returns(u)) == 1
    @test drafts[1] == 10
    @test probs[8, 1] > 0
    release!(ds)
    release!(r.head)
    release!(r.m)
end

@testitem "a block near the end of the context drafts fewer tokens and writes nothing past it" setup = [Dev, DFlashSpecFixture] begin
    using AnviLLM
    nctx, nmax = 40, 7
    r = rigged_pair(DevArray; nctx)
    st = ModelState(r.m, DevArray; nctx, chunk = 8, capture = r.head.target_layers)
    ds = DFlashState(r.head, r.m; ctx = nctx, chunk = 8)
    sp = Speculator(r.m, r.head, st, ds; nmax)
    AnviLLM.start!(sp, [r.cyc[2], r.cyc[5]])
    seen = Tuple{Int, Int, Int}[]   # position of the last token, drafts, masks of the cycle's block
    while sp.n < nctx
        n0, d0 = sp.n, sp.drafted
        ds.last_n[] = 0
        AnviLLM.cycle!(sp)
        push!(seen, (n0, sp.drafted - d0, ds.last_n[]))
    end
    @test all(((n0, nd, b),) -> nd == min(nmax, nctx - 1 - n0) && b == nd, seen)
    @test any(((n0, nd, b),) -> 0 < nd < nmax, seen)
    @test sp.accepted == sp.drafted
    # Every position was injected once kept, and no cell past the context was recorded.
    @test ds.valid[] == nctx
    @test maximum(maximum, ds.slot_pos) == nctx - 1
    release!(sp)
    # With n_min = 7 the whole walk is compared with it before it is cut to the cycle's nmax of 3: a full block's
    # walk gives 3 drafts, a shorter one at the end of the context none.
    sp = Speculator(r.m, r.head, st, ds; nmax, n_min = 7)
    AnviLLM.start!(sp, [r.cyc[2], r.cyc[5]])
    ended = Tuple{Int, Int}[]
    while sp.n < nctx
        n0, d0 = sp.n, sp.drafted
        AnviLLM.cycle!(sp; nmax = 3)
        push!(ended, (n0, sp.drafted - d0))
    end
    @test all(((n0, nd),) -> nd == (nctx - 1 - n0 >= nmax ? 3 : 0), ended)
    @test any(((n0, nd),) -> 0 < nctx - 1 - n0 < nmax, ended)
    foreach(release!, (sp, st, ds))
    release!(r.head)
    release!(r.m)
end

@testitem "settle! keeps the drafter's injected positions to the target's, and a cycle after uncaptured steps refuses" setup = [Dev, DFlashSpecFixture] begin
    using AnviLLM
    r = rigged_pair(DevArray; nctx = 128)
    st = ModelState(r.m, DevArray; nctx = 128, chunk = 8, capture = r.head.target_layers)
    ds = DFlashState(r.head, r.m; ctx = 128, chunk = 8)
    plain = ModelState(r.m, DevArray; nctx = 128, chunk = 8)
    @test_throws "the target's state captures no layer inputs" Speculator(r.m, r.head, plain, ds; nmax = 7)
    other = ModelState(r.m, DevArray; nctx = 128, chunk = 8, capture = [0, 1, 3])
    @test_throws "captures layers [0, 1, 3], the drafter reads [0, 2, 3]" Speculator(r.m, r.head, other, ds; nmax = 7)
    @test_throws "block_max = 8 drafts and the last token do not fit the drafter's block of 8" Speculator(r.m, r.head, st, ds; nmax = 7, block_max = 8)
    @test_throws "block_max = 3 must be between 0 and nmax = 2" Speculator(r.m, r.head, st, ds; nmax = 2, block_max = 3)
    small = DFlashState(r.head, r.m; ctx = 64, chunk = 8)
    @test_throws "longer than the drafter state's 64" Speculator(r.m, r.head, st, small; nmax = 7)
    foreach(release!, (plain, other, small))
    sp = Speculator(r.m, r.head, st, ds; nmax = 7)
    prompt = [r.cyc[2], r.cyc[5]]
    want, margins = plain_greedy(r.m, DevArray, prompt, 60; nctx = 128)
    AnviLLM.start!(sp, prompt)
    AnviLLM.cycle!(sp)
    AnviLLM.cycle!(sp)
    # Settling inside the last cycle forgets the injected positions after it.
    len = sp.n - 3
    AnviLLM.settle!(sp, len)
    @test ds.valid[] == len
    @test maximum(maximum, ds.slot_pos) == len - 1
    # The target's logits are not those of position `len - 1`: decoding cannot start before a prompt chunk runs.
    @test_throws "first_token! needs the prompt's last position run by prefill_prompt!" AnviLLM.first_token!(sp, sp.history[1:len])
    # The engine's next turn: the last token chosen runs as a prompt chunk from `len`, and decoding goes on.
    AnviLLM.prefill_prompt!(sp, sp.history[(len + 1):(len + 1)], len)
    @test ds.valid[] == len + 1
    out = sp.history[1:(len + 1)]
    push!(out, AnviLLM.first_token!(sp, out))
    while length(out) < length(prompt) + 40
        append!(out, AnviLLM.cycle!(sp))
    end
    # As in the 200-token item, no reference gap is a near-tie for these exact logits.
    @test tokens_agree(out[(length(prompt) + 1):(length(prompt) + 40)], want[1:40], margins[1:40], 1.0e-5; min_agree = 1)
    # Plain steps after settle! capture nothing: a cycle after the next prompt chunk refuses.
    AnviLLM.settle!(sp, sp.n)
    tokens = sp.history[1:(sp.n + 1)]
    v = sp.n
    for p in v:(v + 2)
        forward!(st, r.m, Int32(tokens[p + 1]), p)
        greedy!(st)
        push!(tokens, Int(only(Array(st.row))))
    end
    AnviLLM.prefill_prompt!(sp, tokens[(v + 4):(v + 4)], v + 3)
    @test ds.valid[] == v
    AnviLLM.first_token!(sp, tokens)
    @test_throws "holds the target's layer inputs of positions 0:$(v - 1), but the sequence has $(v + 4)" AnviLLM.cycle!(sp)
    foreach(release!, (sp, st, ds))
    release!(r.head)
    release!(r.m)
end

@testitem "a DFlash cycle makes no device allocations once warm" setup = [Dev, DFlashSpecFixture] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, AMDGPU
    r = rigged_pair(DevArray; nctx = 256, wrong = true)
    st = ModelState(r.m, DevArray; nctx = 256, chunk = 8, capture = r.head.target_layers)
    ds = DFlashState(r.head, r.m; ctx = 256, chunk = 8)
    allocations(f) = (n0 = AMDGPU.alloc_stats.alloc_count; f(); AMDGPU.synchronize(); AMDGPU.alloc_stats.alloc_count - n0)
    @test allocations(() -> DevArray(zeros(Float32, 1000))) > 0
    for (sampling, draft_sampling) in ((nothing, :greedy), (SamplingParams(temperature = 0.2, top_k = 0, top_p = 1, min_p = 0), :probabilistic))
        sp = Speculator(r.m, r.head, st, ds; nmax = 7, sampling, seed = 3, draft_sampling)
        AnviLLM.start!(sp, [r.cyc[2], r.cyc[5]])
        AnviLLM.cycle!(sp)
        @test all(iszero, [allocations(() -> AnviLLM.cycle!(sp)) for _ in 1:6])
        release!(sp)
    end
    foreach(release!, (st, ds))
    release!(r.head)
    release!(r.m)
end
