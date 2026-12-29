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

# Running error bounds of one product on the paths `dflash_product!` takes (test/product_bound.jl).
@testmodule ProductBound begin
    export product_bound, weight_tables, tile_bound
    using AnviLLM, LinearAlgebra, Random
    include(joinpath(pkgdir(AnviLLM), "test", "product_bound.jl"))
end

# The drafter's injection and first block keys as the device computes them, operation by operation, in the running bounds
# of test/path_bound.jl: each value a `V`, its Float64 counterpart and a bound on the device's distance from it. Each
# product's bound is that of the route `dflash_product!` resolves for it (`perturbed_bound`); the head's weights are
# read back from the device.
@testmodule DFlashBound begin
    export inject_v, context_v, first_keys_v, bound_ratio, clear_tables!, attend_mma_v, within
    using AnviLLM, LinearAlgebra, Random, Test
    include(joinpath(pkgdir(AnviLLM), "test", "product_bound.jl"))
    include(joinpath(pkgdir(AnviLLM), "test", "path_bound.jl"))

    # `weight_tables` of the weights an item has bounded; `clear_tables!` at the item's end lets released weights go.
    const TABLES = IdDict{Any, Any}()
    tables(w) = get!(() -> weight_tables(w), TABLES, w)
    clear_tables!() = (empty!(TABLES); nothing)
    columns(f, x, args...) = reduce(hcat, f(c, args...) for c in eachcol(x))

    # The largest `|got - z| / e` of the device's values `got` against their bounds `want`, after testing that `got` is
    # not all zero, that every bound is positive and finite, and that the Float64 reference `ref` of `DFlashRef`, an
    # independent transcription of the graph, is within `want` too.
    function bound_ratio(got, want, ref)
        @test any(!iszero, got)
        @test all(w -> isfinite(w.e) && w.e > 0, want)
        @test last(within(ref, want))
        return first(within(got, want))
    end

    # `w` times the columns of `X` (`V`s) as `dflash_product!` multiplies them with `prefer` (parts 2 on the tile).
    function product_v(w, X, prefer)
        backend = A.get_backend(w.data)
        route = A.resolve_route(w, size(X, 2), backend, prefer)
        tb = tables(w)
        return V.(tb.W * zs(X), perturbed_bound(route, tb, backend, zs(X), es(X)))
    end

    # `rmsnorm!` of one group, times `w` unless it is `nothing`.
    function rms_v(x, w, eps)
        s = val(1) / sqrt(dot_v(x, x) / val(length(x)) + val(eps))
        return isnothing(w) ? [v * s for v in x] : [x[i] * s * val(w[i]) for i in eachindex(x, w)]
    end

    # `norm_rope_head!`'s rotation of one head at `pos`: the angle `pos * base^(-2i / hd)`, whose exponent is exact for
    # `hd` a power of 2, through `pow` and one product; its sine and cosine (1-Lipschitz); the rotated pairs.
    function rope_v(x, pos, base)
        hd = length(x)
        ispow2(hd) || error("the exponent -2i / $hd is not exact in Float32")
        half = hd ÷ 2
        y = copy(x)
        for i in 0:(half - 1)
            p = Float64(-2.0f0 * i / hd)
            θ = val(pos) * fl(base^p, 0.0, 32)
            s, c = map_lip(sin, θ, 1, 8), map_lip(cos, θ, 1, 8)
            a, b = x[i + 1], x[i + half + 1]
            y[i + 1] = a * c - b * s
            y[i + half + 1] = a * s + b * c
        end
        return y
    end

    head_v(x, w, eps, pos, base) = rope_v(rms_v(x, w, eps), pos, base)

    # `inject!` of the features `feats` (`fc.K × T`) at `pos0`: per layer the keys and values, `hd × nkv × T`.
    function inject_v(head, feats, pos0; prefer = nothing)
        T = size(feats, 2)
        eps, base, hd, nkv = Float64(head.eps), Float64(head.rope_base), head.headdim, head.nkv
        g = columns(rms_v, product_v(head.fc, val.(feats), prefer), Array(head.enc_norm), eps)
        return map(head.layers) do L
            kb, vb = product_v(L.mats.k, g, prefer), product_v(L.mats.v, g, prefer)
            kn = Array(L.vecs.k_norm)
            K = Array{V}(undef, hd, nkv, T)
            for t in 1:T, j in 1:nkv
                K[:, j, t] = head_v(kb[((j - 1) * hd + 1):(j * hd), t], kn, eps, pos0 + t - 1, base)
            end
            # The values go to the cache as the product left them.
            (; K, V = reshape(vb, hd, nkv, T))
        end
    end

    # The cells of each layer after the injections `calls` (`(feats, pos0)` in order, a later one replacing the cells of
    # its positions): `cells[layer][p + 1] = (K, V)` of position `p`, `hd × nkv` each.
    function context_v(head, calls; prefer = nothing)
        cells = [Dict{Int, Any}() for _ in head.layers]
        for (feats, pos0) in calls
            for (il, kv) in enumerate(inject_v(head, feats, pos0; prefer)), t in axes(feats, 2)
                cells[il][pos0 + t] = (kv.K[:, :, t], kv.V[:, :, t])
            end
        end
        return cells
    end

    # `block_conv!`: output `t`'s channel `c` the dot product of the weights `dyn + base` of token `t` with the inputs of
    # `t - tap` inside the block.
    function conv_v(x, dyn, base, side, g)
        E, T = size(x)
        K = size(base, 2)
        ng = E ÷ g
        out = Matrix{V}(undef, E, T)
        for t in 1:T, c in 1:E
            taps = 0:(min(K, t) - 1)
            gi = (c - 1) ÷ g
            ws = [dyn[gi + ng * (tap + K * side) + 1, t] + val(base[c, tap + 1, side + 1]) for tap in taps]
            out[c, t] = dot_v(ws, [x[c, t - tap] for tap in taps])
        end
        return out
    end

    # The keys `draft_block!` writes for the first layer (`hd × nkv × T`) from the embeddings `X` (exact, `E × T`) at
    # `pos0`: the rows normed, convolved with the coefficients `attn_conv_proj` gives them, through `attn_k`, normed per
    # head and rotated.
    function first_keys_v(head, X, pos0; prefer = nothing)
        E, T = size(X)
        L = first(head.layers)
        eps, base, hd, nkv = Float64(head.eps), Float64(head.rope_base), head.headdim, head.nkv
        h = columns(rms_v, val.(X), Array(L.vecs.attn_norm), eps)
        cb = reshape(Array(L.vecs.attn_conv_base), E, head.conv_kernel, 2)
        kb = product_v(L.mats.k, conv_v(h, product_v(L.mats.attn_conv_proj, h, prefer), cb, 0, head.conv_group), prefer)
        kn = Array(L.vecs.k_norm)
        return [head_v(kb[((j - 1) * hd + 1):(j * hd), t], kn, eps, pos0 + t - 1, base)[d] for d in 1:hd, j in 1:nkv, t in 1:T]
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

@testitem "walk_length: the p_min and p_cum stopping rules" begin
    using AnviLLM: walk_length
    # Products of the probabilities, exact in Float64: 0.75, 0.375, 0.1875, 0.1875, 0.046875.
    p = [0.75, 0.5, 0.5, 1.0, 0.25]
    @test walk_length(p) == 5
    @test iszero(walk_length(Float64[]; p_min = 0.5, p_cum = 0.5))
    # p_min: a row exactly at the threshold is kept.
    @test walk_length(p; p_min = 0.5) == 4
    @test walk_length(p; p_min = 0.6) == 1
    @test iszero(walk_length(p; p_min = 0.8))
    # p_cum: the walk stops before the row that takes the product below it; a product equal to it is kept, and a
    # row of probability 1 does not lower it.
    @test walk_length(p; p_cum = 0.375) == 2
    @test walk_length(p; p_cum = 0.3) == 2
    @test walk_length(p; p_cum = 0.1875) == 4
    @test walk_length(p; p_cum = 0.1) == 4
    @test walk_length(p; p_cum = 0.04) == 5
    @test iszero(walk_length(p; p_cum = 0.8))
    # Both: the first row that fails either test stops the walk.
    @test walk_length(p; p_min = 0.3, p_cum = 0.2) == 2
    @test walk_length(p; p_min = 0.6, p_cum = 0.1) == 1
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
    # The convolution bases are loaded in the file's (ggml) order, channel fastest: distinct values make any other
    # order of the `E × kernel × 2` dimensions visible.
    names = ("blk.0.attn_conv_base", "blk.1.ffn_conv_base")
    for (i, name) in enumerate(names)
        @test GGUFForge.tensor_meta(f, name).dtype === :Float32
        raw = reinterpret(Float32, GGUFForge.raw_tensor_bytes(f, name))
        raw .= Float32.(i * 1000 .+ (0:(length(raw) - 1)))
    end
    h = load_dflash(f, DevArray, target)
    @test Array(h.layers[1].vecs.attn_conv_base) == reinterpret(Float32, GGUFForge.raw_tensor_bytes(f, names[1]))
    @test Array(h.layers[2].vecs.ffn_conv_base) == reinterpret(Float32, GGUFForge.raw_tensor_bytes(f, names[2]))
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
    # `check_bf16_range` refuses exactly the BF16 values whose magnitude is not below 65504, of either sign.
    below(b) = abs(reinterpret(Float32, UInt32(b) << 16)) < 65504
    bits = collect(0x0000:0xffff)
    @test isnothing(AnviLLM.check_bf16_range(filter(below, bits), "w"))
    @test all(filter(!below, bits)) do b
        try
            AnviLLM.check_bf16_range([b], "w")
            false
        catch e
            e isa ArgumentError
        end
    end
    # Where the tile products split each weight into `Float16` parts (`has_mma_tile`), a BF16 weight they take must
    # lie below 65504 in magnitude: 65536, the next BF16 value above 65280, and NaN are refused at load, through the
    # single, fused and stacked loaders; 65280 loads, and so does 65536 in a selector table, which is read by rows only.
    # Other backends load all of them.
    f = syn()
    conv = reinterpret(UInt16, GGUFForge.raw_tensor_bytes(f, "blk.0.attn_conv_proj.weight"))
    tiles = AnviLLM.has_mma_tile(AnviLLM.weight_backend(DevArray))
    pair = ["blk.1.attn_conv_proj.weight", "blk.0.attn_conv_proj.weight"]
    msg = "blk.0.attn_conv_proj.weight holds the BF16 value 65536.0 at value 2 (0-based); weights the tile products take must lie below 65504 in magnitude"
    conv[3] = 0x4780
    if tiles
        @test_throws msg load_dflash(f, DevArray, target)
        @test_throws msg AnviLLM.QWeight(f, pair, DevArray)
        @test_throws msg AnviLLM.projections(f, pair, DevArray)
        conv[3] = 0x7fc0
        @test_throws "blk.0.attn_conv_proj.weight holds the BF16 value NaN at value 2" load_dflash(f, DevArray, target)
    else
        release!(load_dflash(f, DevArray, target))
        @test AnviLLM.QWeight(f, pair, DevArray).M == 2 * AnviLLM.QWeight(f, pair[2], DevArray).M
        @test length(AnviLLM.projections(f, pair, DevArray)) == 1
    end
    conv[3] = 0x477f
    reinterpret(UInt16, GGUFForge.raw_tensor_bytes(f, "selector_predecessor.weight"))[1] = 0x4780
    release!(load_dflash(f, DevArray, target))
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
    @test_throws "has tensor fc.input_scale, which is not supported" load_dflash(syn(; extra = (("fc.input_scale", :Float32, [1]),)), DevArray, target)
    @test_throws "has tensor fc.scale, which is not supported" load_dflash(syn(; extra = (("fc.scale", :Float32, [1]),)), DevArray, target)
    @test_throws "has tensor blk.1.attn_q.input_scale, which is not supported" load_dflash(syn(; extra = (("blk.1.attn_q.input_scale", :Float32, [1]),)), DevArray, target)
    f = syn()
    f.metadata["dflash.rope.scaling.factor"] = 2.0f0
    @test_throws "the key dflash.rope.scaling.factor, which is not supported" load_dflash(f, DevArray, target)
    @test_throws "has tensor rope_freqs.weight, which is not supported" load_dflash(syn(; extra = (("rope_freqs.weight", :Float32, [64]),)), DevArray, target)
    f = syn()
    f.metadata["general.architecture"] = "qwen35"
    @test_throws "general.architecture is \"qwen35\", not \"dflash\"" load_dflash(f, DevArray, target)
    release!(target)
end

@testitem "a drafter loaded into one qkv buffer gives bitwise the products of separately loaded weights" setup = [Dev, DFlashDraftFixture] begin
    using AnviLLM, KernelAbstractions, Random
    rng = Xoshiro(41)
    bf16 = Symbol("Core.BFloat16")
    for attn in (:Q4_K, :Q8_0, bf16)
        types = (; attn, ffn = attn, fc = attn, conv = bf16, hidden = bf16, tables = bf16)
        c = draft_case(DevArray; block = 16, chunk = 16, pos0 = 32, types, seed = 31)
        backend = get_backend(c.ds.g)
        for (i, L) in enumerate(c.head.layers)
            m = L.mats
            @test !isnothing(m.qkv) && !isnothing(m.kv)
            # The products read the weights in 16-byte vector loads.
            @test all(w -> iszero(UInt(pointer(w.data)) % 16), (m.q, m.k, m.v, m.kv))
            sep = map(s -> AnviLLM.QWeight(c.f, "blk.$(i - 1).attn_$s.weight", DevArray), (; q = "q", k = "k", v = "v"))
            for T in (1, 4, 16), route in (:tile, :cols, :few)
                AnviLLM.route_available(route, m.q, T, backend) || continue
                x = DevArray(randn(rng, Float32, m.q.K * T))
                function product(w)
                    scratch = (;
                        packed = DevArray(zeros(Float16, AnviLLM.matmul_scratch_length(w.fmt, w.K, T))), act = nothing,
                        few = DevArray(zeros(Int8, AnviLLM.few_scratch_length(w, T, AnviLLM.FEW_VARIANT))),
                    )
                    return reinterpret(UInt32, Array(AnviLLM.dflash_product!(DevArray(zeros(Float32, w.M * T)), w, x, T, scratch; prefer = route)))
                end
                for s in (:q, :k, :v)
                    @test product(m[s]) == product(sep[s])
                end
                # `kv` is the key rows, then the value rows: each column the key column, then the value column.
                @test product(m.kv) == vec(vcat(reshape(product(sep.k), :, T), reshape(product(sep.v), :, T)))
            end
            foreach(w -> AnviLLM.free_arrays!(w.data), sep)
        end
        release!(c.ds)
        release!(c.head)
        release!(c.target)
    end
    # A Q8_0 row of 32 values is 34 bytes: the second row starts off the 16-byte grid.
    w = AnviLLM.QWeight(DevArray(zeros(UInt8, 68)), Q8_0Format(), 32, 2)
    @test_throws "row 1 of a Q8_0Format weight of 32 columns starts at byte 34, not a multiple of 16" AnviLLM.weight_rows(w, 1, 1)
    @test AnviLLM.weight_rows(w, 0, 2).M == 2
end

@testitem "a drafter whose q, k, v differ in format loads them apart and drafts as the stacked drafter does" setup = [Dev, DFlashRef, DFlashDraftFixture] begin
    using AnviLLM, GGUFForge
    bf16 = Symbol("Core.BFloat16")
    # Q8_0 values with Q4_K queries and keys: the three cannot share one buffer.
    types = (; attn = :Q4_K, attn_v = :Q8_0, ffn = :Q4_K, fc = :Q4_K, conv = bf16, hidden = bf16, tables = bf16)
    m = draft_case(DevArray; types)
    for (i, L) in enumerate(m.head.layers)
        @test isnothing(L.mats.qkv) && isnothing(L.mats.kv)
        @test L.mats.v.fmt isa Q8_0Format && L.mats.k.fmt isa Q4KFormat
        for s in (:q, :k, :v)
            @test reinterpret(UInt8, Array(L.mats[s].data)) == GGUFForge.raw_tensor_bytes(m.f, "blk.$(i - 1).attn_$s.weight")
        end
    end
    anchor, n, E, eps = 300, 7, m.head.nembd, Float64(m.head.eps)
    X = embedding_rows(m.tf, "token_embd.weight", [anchor; fill(m.head.mask_token, n)])
    expected = draft_block(X, m.pos0, inject_kv(Float64.(m.feats), 0:(m.pos0 - 1), m.ref, eps), m.ref, eps)
    draft_block!(m.ds, m.head, anchor, m.pos0, n)
    # The limit of "block hidden rows equal the reference at pos0 >= window".
    @test reshape(Array(m.ds.blk.h)[1:(E * (n + 1))], E, n + 1) ≈ expected rtol = 5.0e-6 atol = 1.0e-6 * maximum(abs, expected)
    foreach(release!, (m.ds, m.head, m.target))
    # The stacked drafter, and the same drafter with q, k, v loaded apart: bitwise the same caches and block rows.
    c = draft_case(DevArray)
    sep = [map(s -> AnviLLM.QWeight(c.f, "blk.$(i - 1).attn_$s.weight", DevArray), (; q = "q", k = "k", v = "v")) for i in eachindex(c.head.layers)]
    layers = map((L, w) -> AnviLLM.DFlashLayer(merge(L.mats, w, (; qkv = nothing, kv = nothing)), L.vecs, L.window), c.head.layers, Tuple(sep))
    apart = DFlashHead(layers, (getfield(c.head, k) for k in fieldnames(DFlashHead)[2:end])...)
    ds = DFlashState(apart, c.target; ctx = 64, chunk = 10, cache_k = F32Format(), cache_v = F32Format())
    for c0 in 0:10:(c.pos0 - 10)
        inject!(ds, apart, DevArray(vec(c.feats[:, (c0 + 1):(c0 + 10)])), c0, 10)
    end
    @test all(((a, b),) -> Array(a.k) == Array(b.k) && Array(a.v) == Array(b.v), zip(ds.caches, c.ds.caches))
    draft_block!(c.ds, c.head, anchor, c.pos0, n)
    draft_block!(ds, apart, anchor, c.pos0, n)
    @test reinterpret(UInt32, Array(ds.blk.h)) == reinterpret(UInt32, Array(c.ds.blk.h))
    release!(ds)
    foreach(w -> foreach(x -> AnviLLM.free_arrays!(x.data), w), sep)
    foreach(release!, (c.ds, c.head, c.target))
end

@testitem "BF16 rows and matvecs, bf16_rows! at any rank, and matmul! at the width of fc" setup = [Dev, ProductBound] begin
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
    # Within `mv_id!`'s bound (`gather_bound`) of the Float64 product of the BF16 values, which are exact in Float32.
    PB = ProductBound
    backend = AnviLLM.get_backend(w)
    tb = PB.weight_tables(AnviLLM.QWeight(w, BF16Format(), K, M))
    @test tb.W == Float64.(reshape(ref, K, M)')
    x64 = reshape(Float64.(x), K, 1)
    got = Float64.(Array(y))
    bound = vec(PB.gather_bound(tb, AnviLLM.mv_schedule(BF16Format(), K, M, 1, backend), x64))
    @test any(!iszero, got) && all(b -> isfinite(b) && b > 0, bound)
    r = maximum(abs.(got .- vec(tb.W * x64)) ./ bound)
    @info "largest error / bound: BF16 matvec_gather!" r
    @test r <= 1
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
    # `matmul!` within the bound of the route it takes (`product_bound` of `:tile`) and each column of `matvec_gather!`
    # within `mv_id!`'s (`gather_bound`) of the Float64 product of the decoded weights.
    tq = PB.weight_tables(AnviLLM.QWeight(wq, Q4KFormat(), K, M))
    # The kernels' decode equals the independent one (`q4k_decode`, ggml's): each weight `d sc q - dmin m`, exact in
    # Float64, and `d sc`, `dmin m` exact in Float32 too.
    @test tq.W == PB.q4k_weights(PB.q4k_decode(collect(reinterpret(UInt32, bytes)), 1:M, K))
    X = reshape(Float64.(xs), K, T)
    want = tq.W * X
    gm = reshape(Float64.(Array(ym)), M, T)
    bm = PB.product_bound(:tile, tq, nothing, backend, X)
    @test any(!iszero, gm) && all(b -> isfinite(b) && b > 0, bm)
    rmat = maximum(abs.(gm .- want) ./ bm)
    @test rmat <= 1
    sched = AnviLLM.mv_schedule(Q4KFormat(), K, M, 1, backend)
    yv = devzeros(Float32, M)
    rv = maximum(1:T) do t
        AnviLLM.matvec_gather!(Q4KFormat(), yv, wq, DevArray(xs[((t - 1) * K + 1):(t * K)]), DevArray(Int32[0]), K, M, 0)
        gv = Float64.(Array(yv))
        bv = vec(PB.gather_bound(tq, sched, X[:, t:t]))
        @test any(!iszero, gv) && all(b -> isfinite(b) && b > 0, bv)
        maximum(abs.(gv .- want[:, t]) ./ bv)
    end
    @info "largest error / bound: Q4_K matmul!, matvec_gather!" rmat rv
    @test rv <= 1
end

@testitem "inject writes the reference K/V for 20 positions starting past the window" setup = [Dev, DFlashRef, GGMLRef, DFlashDraftFixture, DFlashBound] begin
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
    want = inject_v(head, feats, p0)
    worst = Ref(0.0)
    for (il, c) in enumerate(ds.caches)
        K = reshape(Array(c.k), hd, nkv, c.nslots)
        V = reshape(Array(c.v), hd, nkv, c.nslots)
        # The ring holds position `p` in slot `p % nslots`; positions 25..29 wrapped to slots 0..4.
        for p in p0:(p0 + T - 1)
            slot, j = p % c.nslots + 1, p - p0 + 1
            for (got, w, e) in ((K[:, :, slot], want[il].K[:, :, j], expected[il].K[:, :, j]), (V[:, :, slot], want[il].V[:, :, j], expected[il].V[:, :, j]))
                r = bound_ratio(got, w, e)
                worst[] = max(worst[], r)
                @test r <= 1
            end
        end
    end
    @info "largest error / bound: injected keys and values" worst[]
    @test p0 > window && (p0 + T - 1) % ds.caches[1].nslots < p0
    # An out-of-range or mis-sized call fails before anything is written.
    @test_throws "are not within the state's 64 positions" inject!(ds, head, DevArray(vec(feats)), 50, T)
    @test_throws "not 20 columns of" inject!(ds, head, DevArray(vec(feats)[1:(end - 1)]), p0, T)
    clear_tables!()
    release!(ds)
    release!(head)
    release!(target)
end

@testitem "inject! continues across the ring wrap, leaves untouched slots zero and keeps a non-sliding layer whole" setup = [Dev, DFlashRef, GGMLRef, DFlashDraftFixture, DFlashBound] begin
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
    # The bounds of every injected position's cells, of the three chunks and the partial one below.
    want = context_v(head, [[(feats[:, (ic * chunk + 1):((ic + 1) * chunk)], p0 + ic * chunk) for ic in 0:2]; [(feats[:, (3chunk + 1):(3chunk + npart)], p0 + 3chunk)]])
    worst = Ref(0.0)
    # Slot `slot` of layer `il`'s cache `c` holds the cells of feature column `j`.
    function check(c, il, slot, j)
        wk, wv = want[il][p0 + j]
        for (got, w, e) in ((cells(c, c.k)[:, :, slot], wk, expected[il].K[:, :, j]), (cells(c, c.v)[:, :, slot], wv, expected[il].V[:, :, j]))
            r = bound_ratio(got, w, e)
            worst[] = max(worst[], r)
            @test r <= 1
        end
        return nothing
    end
    for ic in 0:2
        cols = (ic * chunk + 1):((ic + 1) * chunk)
        inject!(ds, head, DevArray(vec(feats[:, cols])), p0 + ic * chunk, chunk)
        for (il, c) in enumerate(ds.caches), j in 1:((ic + 1) * chunk)
            p = p0 + j - 1
            # Only the last `nslots` positions written so far are in the ring; each holds its own K/V.
            p > p0 + (ic + 1) * chunk - 1 - c.nslots || continue
            check(c, il, p % c.nslots + 1, j)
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
        check(c, il, (p0 + j - 1) % c.nslots + 1, j)
    end
    @info "largest error / bound: injected keys and values" worst[]
    # The non-sliding layer's slots past the injected positions are still zero.
    c = ds.caches[2]
    @test all(iszero, cells(c, c.k)[:, :, (last + npart + 2):end]) && all(iszero, cells(c, c.v)[:, :, (last + npart + 2):end])
    clear_tables!()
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

    # Weight `name` of `f` as a Float64 `M × K` matrix, from ggml's dequantizer; an FQ4_G256 weight, which ggml does not
    # read, from its bytes: `(q + o) * d` per 132-byte block of 256 values, value `2i` in the low nibble of code byte `i`.
    function weight(f, name)
        raw = GGUFForge.raw_tensor_bytes(f, name)
        meta = GGUFForge.tensor_meta(f, name)
        K, M = meta.dims[end], meta.dims[end - 1]
        fmt = AnviLLM.quant_format(meta.dtype)
        meta.dtype === :FQ4_G256 && return fq4_weight(raw, K, M)
        # A BF16 row may be shorter than the format's block of 32 values (the selector tables' rank).
        rowbytes = meta.dtype === Symbol("Core.BFloat16") ? 2K : K ÷ AnviLLM.block_elems(fmt) * AnviLLM.block_bytes(fmt)
        return Float64.(reduce(hcat, ggml_row(raw, meta.dtype, r * rowbytes, K, rowbytes) for r in 0:(M - 1))')
    end
    function fq4_weight(raw, K, M)
        f16(i) = Float64(reinterpret(Float16, UInt16(raw[i]) | (UInt16(raw[i + 1]) << 8)))
        W = zeros(Float64, M, K)
        for r in 0:(M - 1), b in 0:(K ÷ 256 - 1)
            base = (r * (K ÷ 256) + b) * 132
            d, o = f16(base + 1), f16(base + 3)
            for i in 0:127
                W[r + 1, 256b + 2i + 1] = ((raw[base + 5 + i] & 0x0f) + o) * d
                W[r + 1, 256b + 2i + 2] = ((raw[base + 5 + i] >> 4) + o) * d
            end
        end
        return W
    end
    vec64(f, name) = Float64.(vec(AnviLLM.ggml_order(GGUFForge.tensor_data(f, name))))
    # Columns `ids` (0-based) of the `M × K` table `name`, as a `K × length(ids)` matrix.
    embedding_rows(f, name, ids) = weight(f, name)[ids .+ 1, :]'

    # Per quantized format: the block's bytes, the offset of its Float16 scales and their values (the largest weights about
    # 0.1 to 0.4).
    const QSCALES = Dict(
        :Q4_0 => (18, 0, Float16[0.01]), :Q8_0 => (34, 0, Float16[5.0e-4]), :Q4_K => (144, 0, Float16[2.0e-4, 2.0e-4]),
        :Q5_K => (176, 0, Float16[2.0e-4, 2.0e-4]), :Q6_K => (210, 208, Float16[5.0e-5]), :Q2_K => (84, 80, Float16[5.0e-3, 5.0e-3]),
        :FQ4_G256 => (132, 0, Float16[0.02, -7.5]),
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
        # A fixed limit, not a derived bound: a bound carried through the drafter's two layers of attention exceeds the
        # values it bounds, since each score's bound enters its weight through `exp`.
        @test got ≈ expected rtol = 5.0e-6 atol = 1.0e-6 * scale
        # A window one position wider or narrower moves the rows of the full block by more than ten times that limit, so
        # the comparison tells a wrong window apart.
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
        @test all(L -> L.gate != L.up, c.ref.layers)
        L1 = c.head.layers[1].mats
        products = [(string(s), getproperty(L1, s), c.ref.layers[1][s], "blk.0.$(names[s]).weight") for s in keys(names)]
        push!(products, ("fc", c.head.fc, c.ref.fc, "fc.weight"))
        # The first set takes every product; the others a plain, a gated and a wide-input weight, to keep the device
        # compiles few.
        types === first(typesets) || filter!(p -> p[1] in ("q", "down", "fc"), products)
        for (name, qw, W, tensor) in products
            K, M = qw.K, qw.M
            tb = ProductBound.weight_tables(qw)
            dec = qw.fmt isa AnviLLM.Q4KFormat ? ProductBound.q4k_decode(reinterpret(UInt32, collect(GGUFForge.raw_tensor_bytes(c.f, tensor))), 1:qw.M, qw.K) :
                qw.fmt isa AnviLLM.BF16Format ? ProductBound.BF16Rows(tb.W) : nothing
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
                    # A backend with `has_chunk_matmul` but without a tile bound (`tile_products`) runs `:tile` as its own
                    # `packed_matmul!`, whose matrix operation has no documented order of operations.
                    route === :tile && AnviLLM.has_chunk_matmul(backend) && !ProductBound.tile_products(backend) && continue
                    y = DevArray(zeros(Float32, M * T))
                    pair = gated ? (DevArray(vec(u)), AnviLLM.silu_glu) : nothing
                    AnviLLM.dflash_product!(y, qw, DevArray(vec(x)), T, scratch; pair, prefer = route)
                    ref = tb.W * act
                    # `act` is the exact `silu_glu` of the `Float32` inputs, which the device forms within `GLU_LOSS` of each.
                    e = ProductBound.product_bound(route, tb, dec, backend, act) .+ abs.(W) * ((gated ? ProductBound.GLU_LOSS : 0.0) .* abs.(act))
                    err = abs.(reshape(Array(y), M, T) .- ref)
                    @test all(err .<= e)
                    # CUDA's tile bound takes γ_17(2^-23) per multiply (`tile_rule`), several times the error its tensor
                    # cores show on random tiles (under 8·2^-24), so it reaches less of its bound.
                    @test maximum(err ./ e) >= (route === :tile && nameof(typeof(backend)) === :CUDABackend ? 0.005 : 0.01)
                    # The tile bound of a backend with `mma_tile` can only be compared with a device product there; here it must
                    # at least be finite and positive for the same weight.
                    route === :tile && T == 4 && name == "q" && @test all(e -> isfinite(e) && e > 0, ProductBound.tile_bound(tb, act; backend, cols = T))
                end
            end
        end
        release!(c.ds)
        release!(c.head)
        release!(c.target)
    end
end

@testitem "draft_block! and inject! on every route equal the Float64 reference, T in 1, 4, 8, 9, 16" setup = [Dev, DFlashRef, GGMLRef, DFlashDraftFixture, ProductBound, DFlashBound] begin
    using AnviLLM, KernelAbstractions, Random
    rng = Xoshiro(31)
    # While `recording` is set, every product of the calls is recorded as `dflash_product!` ran it, launch layout and
    # activation pair included, for `product_check`.
    records, recording = Any[], Ref(false)
    hook(y, w, x, T, route, pair, ldy, yoff, parts) =
        (recording[] && push!(records, ProductBound.product_record(length(records) + 1, y, w, x, T, route, pair, ldy, yoff, parts)); nothing)
    function recorded(f)
        empty!(records)
        recording[] = true
        try
            f()
        finally
            recording[] = false
        end
        return copy(records)
    end
    # Every few product of a recorded call is within its derived bound of the Float64 product (test/product_bound.jl, as
    # bench/dflash/stepcheck.jl checks them), and reaches a share of it above 0.
    function few_within_bound(recs)
        few = filter(r -> r.route === :few, recs)
        @test !isempty(few)
        for r in few
            ratio = ProductBound.product_check(r)
            @test 0 < ratio <= 1
        end
        return nothing
    end
    ProductBound.with_product_hook(hook) do
        bf16 = Symbol("Core.BFloat16")
        typesets = (
            (; attn = :Q4_K, ffn = :Q4_K, fc = :Q4_K, conv = bf16, hidden = bf16, tables = bf16),
            (; attn = :Q8_0, ffn = :Q8_0, fc = :Q8_0, conv = bf16, hidden = bf16, tables = bf16),
            (; attn = bf16, ffn = bf16, fc = bf16, conv = bf16, hidden = bf16, tables = bf16),
        )
        # The injected cells on the tile and cols routes are within their derived bounds (`inject_v`). End-to-end agreement
        # of the block's rows with the reference, by route, is within fixed relative limits (about 170 and 335 times the
        # Float32 unit roundoff 2^-24): a sanity check of the composition, not derived bounds. A derived bound of the rows
        # through two layers of attention exceeds the values it bounds, since each score's bound enters its weight through
        # `exp`; the derived bounds are those of the products, in the item "dflash_product! on every route ...". The few route has
        # no fixed limit: each weight must take `matmul_few!`, every few product of the call, as the call wired it, must be
        # within its derived bound (`few_within_bound`), and two runs must agree bitwise.
        block_rtol = (; tile = 2.0e-5, cols = 1.0e-5)
        block_h(c, E, T) = copy(Array(c.ds.blk.h)[1:(E * T)])
        worst = Dict{Symbol, Float64}()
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
                    route === :few || AnviLLM.route_available(route, c.head.layers[1].mats.q, T, backend) || continue
                    recs = recorded(() -> draft_block!(c.ds, c.head, 301, c.pos0, n; prefer = route))
                    got = reshape(block_h(c, E, T), E, T)
                    if route === :few
                        few_within_bound(recs)
                        # `dflash_product!` falls back silently where the few route is unavailable: every Q4_K weight and the BF16
                        # convolution projections must resolve to it.
                        for L in c.head.layers, w in values(L.mats)
                            w.fmt isa AnviLLM.Q4KFormat && @test AnviLLM.resolve_route(w, T, backend, :few) === :few
                        end
                        for L in c.head.layers, w in (L.mats.attn_conv_proj, L.mats.ffn_conv_proj)
                            @test w.fmt isa AnviLLM.BF16Format
                            @test AnviLLM.resolve_route(w, T, backend, :few) === :few
                        end
                        draft_block!(c.ds, c.head, 301, c.pos0, n; prefer = route)
                        @test reinterpret(UInt32, vec(got)) == reinterpret(UInt32, block_h(c, E, T))
                    else
                        # A fixed limit (`block_rtol`): no derived bound of the rows stays below them.
                        @test got ≈ expected rtol = block_rtol[route] atol = block_rtol[route] * scale
                    end
                end
            end
            # The residual add folded into the convolution (`accumulate = true`, as `draft_block!` runs it) is bitwise the
            # convolution into a separate output followed by its own add: both form one `Float32` sum per value.
            for (Lv, base) in ((c.head.layers[1].vecs, :attn_conv_base), (c.head.layers[1].vecs, :ffn_conv_base))
                T = c.head.block_size
                xr, o = DevArray(randn(rng, Float32, E * T)), DevArray(randn(rng, Float32, E * T))
                dyn = DevArray(randn(rng, Float32, length(c.ds.blk.dyn)))
                conv = AnviLLM.block_conv!(similar(xr), o, dyn, getproperty(Lv, base), 1, c.head)
                want = Array(xr .+ conv)
                AnviLLM.block_conv!(xr, o, dyn, getproperty(Lv, base), 1, c.head; accumulate = true)
                @test reinterpret(UInt32, Array(xr)) == reinterpret(UInt32, want)
            end
            # Injection writes `T` positions from 10, past the window of 6, into a state of its own.
            ds = DFlashState(c.head, c.target; ctx = 64, chunk = 16, cache_k = F32Format(), cache_v = F32Format())
            hd, nkv, p0 = c.head.headdim, c.head.nkv, 10
            for T in (1, 4, 8, 9, 16)
                feats = randn(rng, Float32, c.head.fc.K, T)
                expected = inject_kv(Float64.(feats), p0:(p0 + T - 1), c.ref, eps)
                for route in routes
                    # T = 1 and 2 are outside the few-column range.
                    route === :few && !(T in AnviLLM.FEW_COLS) && continue
                    route === :few || AnviLLM.route_available(route, c.head.fc, T, backend) || continue
                    recs = recorded(() -> inject!(ds, c.head, DevArray(vec(feats)), p0, T; prefer = route))
                    if route === :few
                        few_within_bound(recs)
                        for w in (c.head.fc, (L.mats.k for L in c.head.layers)..., (L.mats.v for L in c.head.layers)...)
                            w.fmt isa AnviLLM.Q4KFormat && @test AnviLLM.resolve_route(w, T, backend, :few) === :few
                        end
                        first_run = [(copy(Array(cache.k)), copy(Array(cache.v))) for cache in ds.caches]
                        inject!(ds, c.head, DevArray(vec(feats)), p0, T; prefer = route)
                        @test all(((cache, (k, v)),) -> reinterpret(UInt32, vec(Array(cache.k))) == reinterpret(UInt32, vec(k)) && reinterpret(UInt32, vec(Array(cache.v))) == reinterpret(UInt32, vec(v)), zip(ds.caches, first_run))
                        continue
                    end
                    want = inject_v(c.head, feats, p0; prefer = route)
                    for (il, cache) in enumerate(ds.caches)
                        K = reshape(Array(cache.k), hd, nkv, cache.nslots)
                        V = reshape(Array(cache.v), hd, nkv, cache.nslots)
                        for p in p0:(p0 + T - 1)
                            slot, j = p % cache.nslots + 1, p - p0 + 1
                            for (got, w, e) in ((K[:, :, slot], want[il].K[:, :, j], expected[il].K[:, :, j]), (V[:, :, slot], want[il].V[:, :, j], expected[il].V[:, :, j]))
                                r = bound_ratio(got, w, e)
                                worst[route] = max(get(worst, route, 0.0), r)
                                @test r <= 1
                            end
                        end
                    end
                end
            end
            clear_tables!()
            release!(ds)
            release!(c.ds)
            release!(c.head)
            release!(c.target)
        end
        @info "largest error / bound: injected cells by route" worst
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
        # Fixed limits, not derived bounds: the scores are products of the block's rows, whose derived bound through two
        # layers of attention exceeds the rows themselves.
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
        # The fixed limits of the BF16 and K-quant drafter's items above: a derived bound of the rows through two layers of
        # attention exceeds the rows themselves.
        @test got ≈ hid rtol = 5.0e-6 atol = 1.0e-6 * maximum(abs, hid)
        V = c.target.output.w.M
        logits = embedding_rows(c.tf, "output.weight", 0:(V - 1))' * hid
        Wh = DFlashDraftFixture.weight(c.f, "selector_hidden.weight")
        pred = embedding_rows(c.f, "selector_predecessor.weight", 0:(V - 1))
        succ = embedding_rows(c.f, "selector_successor.weight", 0:(V - 1))
        cand, score = selector_lattice(logits, hid, anchor, Wh, pred, succ, k)
        lat = reshape(Array(c.ds.blk.lat)[1:((k + k^2) * n)], k + k^2, n)
        mine = [Int.(lat[1:k, i]) for i in 1:n]
        # Fixed limits, as for the lattice of the item above: the scores are products of rows that have no useful derived bound.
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
        c = draft_case(DevArray; seed = 31)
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
        # A `p_cum` between two consecutive products of the chain's probabilities stops after the first of them.
        cp = cumprod(probs)
        j = argmax(cp[1:(n - 1)] .- cp[2:n])
        p_cum = (cp[j] + cp[j + 1]) / 2
        @test cp[j] - cp[j + 1] > 1.0e-3
        fill!(drafts, 0)
        @test select_drafts!(drafts, c.ds, n; p_cum) == j == AnviLLM.walk_length(probs; p_cum)
        @test drafts[1:j] == walk_drafts(cand, score)[1:j]
        @test select_drafts!(drafts, c.ds, n; p_min = 1.01) == 0
        @test_throws "drafts holds 3 values" select_drafts!(zeros(Int, 3), c.ds, n)
        release!(c.ds)
        release!(c.head)
        release!(c.target)
    end
end

@testitem "draft_block! does not read cells above pos0 + n" setup = [Dev, DFlashRef, DFlashDraftFixture, DFlashBound] begin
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
    # `first_keys_v` takes the block's embedding rows as exact: the device's are `X`, bit for bit.
    emb = dirty.head.embed
    rows = devzeros(Float32, length(X))
    AnviLLM.dequant_rows!(emb.fmt, rows, emb.data, DevArray(Int32[anchor; fill(dirty.head.mask_token, n)]), emb.K)
    @test Float64.(Float32.(X)) == X && reinterpret(UInt32, Array(rows)) == reinterpret(UInt32, vec(Float32.(X)))
    nrm = reduce(hcat, rmsnorm(col, L.attn_norm, eps) for col in eachcol(X))
    Kb = L.k * conv(nrm, L.attn_conv_proj * nrm, L.attn_conv_base, 0, ref.group)
    c1 = dirty.ds.caches[1]
    cells = reshape(Array(c1.k), ref.hd, ref.nkv, c1.nslots)
    want = first_keys_v(dirty.head, X, pos0)
    worst = maximum(0:n) do t
        heads = reshape(Kb[:, t + 1], ref.hd, ref.nkv)
        expected = reduce(hcat, rope_neox(rmsnorm(heads[:, j], L.k_norm, eps), pos0 + t, ref.rope_base) for j in 1:(ref.nkv))
        r = bound_ratio(cells[:, :, (pos0 + t) % c1.nslots + 1], want[:, :, t + 1], expected)
        @test r <= 1
        r
    end
    @info "largest error / bound: the block's first-layer keys" worst
    clear_tables!()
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
    # A fixed limit, not a derived bound: a bound carried through the drafter's two layers of attention exceeds the
    # values it bounds.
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

@testitem "attend_mma_v holds the exact attention and rejects a value at twice its bound" setup = [DFlashBound] begin
    using Random
    rng = Xoshiro(54)
    for (kparts, vparts) in ((1, 1), (2, 2)), nsplits in (1, 3)
        K, Vs, q = randn(rng, 64, 64), randn(rng, 64, 64), randn(rng, Float32, 64) ./ 8
        want = attend_mma_v(K, Vs, q, nsplits, 64; kparts, vparts)
        w = exp.(K' * Float64.(q) .- maximum(K' * Float64.(q)))
        exact = Vs * w ./ sum(w)
        @test within(exact, want) == (0, true)
        off = copy(exact)
        off[5] += 2 * want[5].e
        r, ok = within(off, want)
        @test !ok
        @test r ≈ 2
    end
end

@testitem "block_attention! is within its derived bound of the Float64 softmax at every row's span" setup = [Dev, DFlashBound] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, Random
    rng = Xoshiro(53)
    # The stored values of key/value head `kvh` at the positions of `span`, as an `hd × length(span)` matrix.
    cells(X, cache, span, kvh, hd, nkv, ns) = reduce(hcat, [Float64.(cache.(X[((p % ns) * nkv + kvh) * hd .+ (1:hd)])) for p in span])
    # A `Ref`: a loop at an item's top level does not assign to an outer variable.
    worst = Ref(0.0)
    for (hd, nh, nkv, ns, window) in ((128, 32, 8, 2559, 2048), (64, 4, 2, 300, 200)), cache in (Float16, Float32)
        for (pos0, T, causal) in ((10, 16, false), (2 * ns - 5, 16, false), (ns + 900, 2, false), (3 * ns, 9, true))
            Kc, Vc = randn(rng, Float32, hd * nkv * ns), randn(rng, Float32, hd * nkv * ns)
            # Cells of the positions just above pos0 + n hold NaN: a read of one poisons its row.
            for p in (pos0 + T):(pos0 + T + 3)
                Kc[(p % ns) * nkv * hd .+ (1:(nkv * hd))] .= NaN32
            end
            kc, vc = DevArray(cache.(Kc)), DevArray(cache.(Vc))
            q = randn(rng, Float32, hd * nh * T) ./ sqrt(Float32(hd))
            out = DevArray(fill(NaN32, hd * nh * T))
            scratch = DevArray(zeros(Float32, AnviLLM.attention_scratch_length(ns, nh, hd; tokens = T)))
            positions = DevArray(Int32.(pos0:(pos0 + T - 1)))
            info = Ref(0)
            AnviLLM.block_attention!(out, DevArray(q), kc, vc, scratch, positions, pos0, T - 1, hd, nh, nkv, ns; window, causal, info)
            got = reshape(Array(out), hd, nh, T)
            for t in 0:(T - 1), h in 0:(nh - 1)
                lo, hi = AnviLLM.first_position(pos0 + t, window), causal ? pos0 + t : pos0 + T - 1
                K, Vs = cells(Kc, cache, lo:hi, h ÷ (nh ÷ nkv), hd, nkv, ns), cells(Vc, cache, lo:hi, h ÷ (nh ÷ nkv), hd, nkv, ns)
                want = attend_mma_v(K, Vs, q[(t * nh + h) * hd .+ (1:hd)], info[], AnviLLM.ATTN_CHUNK; kparts = cache === Float16 ? 1 : 2, vparts = cache === Float16 ? 1 : 2)
                r, ok = within(got[:, h + 1, t + 1], want)
                worst[] = max(worst[], r)
                @test ok
            end
        end
    end
    @test worst[] >= 0.01   # the bound is not vacuous
    @info "largest error / bound: block_attention!" worst[]
    # A non-causal block run causal: rows t < n miss positions pos0 + t + 1 : pos0 + n, so they leave the non-causal
    # bound.
    let hd = 64, nh = 4, nkv = 2, ns = 300, window = 200, pos0 = 595, T = 16
        Kc, Vc = randn(rng, Float32, hd * nkv * ns), randn(rng, Float32, hd * nkv * ns)
        q = randn(rng, Float32, hd * nh * T) ./ sqrt(Float32(hd))
        out = DevArray(fill(NaN32, hd * nh * T))
        scratch = DevArray(zeros(Float32, AnviLLM.attention_scratch_length(ns, nh, hd; tokens = T)))
        info = Ref(0)
        AnviLLM.block_attention!(out, DevArray(q), DevArray(Float16.(Kc)), DevArray(Float16.(Vc)), scratch, DevArray(Int32.(pos0:(pos0 + T - 1))), pos0, T - 1, hd, nh, nkv, ns; window, causal = true, info)
        got = reshape(Array(out), hd, nh, T)
        missed = minimum(Iterators.product(0:(T - 2), 0:(nh - 1))) do (t, h)
            span = AnviLLM.first_position(pos0 + t, window):(pos0 + T - 1)
            K, Vs = cells(Kc, Float16, span, h ÷ (nh ÷ nkv), hd, nkv, ns), cells(Vc, Float16, span, h ÷ (nh ÷ nkv), hd, nkv, ns)
            first(within(got[:, h + 1, t + 1], attend_mma_v(K, Vs, q[(t * nh + h) * hd .+ (1:hd)], info[], AnviLLM.ATTN_CHUNK; kparts = 1, vparts = 1)))
        end
        @test missed > 1
        @info "smallest error / bound of a row run causal against its non-causal span" missed
    end
    # A scratch of two splits launches two, within the bound for two.
    let hd = 128, nh = 32, nkv = 8, ns = 2559, window = 2048, pos0 = 3000, T = 16
        Kc, Vc = randn(rng, Float32, hd * nkv * ns), randn(rng, Float32, hd * nkv * ns)
        q = randn(rng, Float32, hd * nh * T) ./ sqrt(Float32(hd))
        out = DevArray(fill(NaN32, hd * nh * T))
        scratch = DevArray(zeros(Float32, 2 * AnviLLM.block_split_length(nh, hd, T)))
        info = Ref(0)
        AnviLLM.block_attention!(out, DevArray(q), DevArray(Float16.(Kc)), DevArray(Float16.(Vc)), scratch, DevArray(Int32.(pos0:(pos0 + T - 1))), pos0, T - 1, hd, nh, nkv, ns; window, causal = false, info)
        @test info[] == 2
        got = reshape(Array(out), hd, nh, T)
        for t in (0, T - 1), h in (0, nh - 1)
            span = AnviLLM.first_position(pos0 + t, window):(pos0 + T - 1)
            K, Vs = cells(Kc, Float16, span, h ÷ (nh ÷ nkv), hd, nkv, ns), cells(Vc, Float16, span, h ÷ (nh ÷ nkv), hd, nkv, ns)
            @test last(within(got[:, h + 1, t + 1], attend_mma_v(K, Vs, q[(t * nh + h) * hd .+ (1:hd)], 2, AnviLLM.ATTN_CHUNK; kparts = 1, vparts = 1)))
        end
    end
    # Arguments the kernel cannot take throw, naming the sizes.
    let hd = 64, nh = 4, nkv = 2, ns = 300, window = 200, pos0 = 595, T = 16
        cache(d = hd) = DevArray(zeros(Float16, d * nkv * ns))
        q, out, positions = DevArray(zeros(Float32, hd * nh * T)), DevArray(zeros(Float32, hd * nh * T)), DevArray(Int32.(pos0:(pos0 + T - 1)))
        scratch = DevArray(zeros(Float32, AnviLLM.block_split_length(nh, hd, T)))
        attend(q, k, v, scratch, hd) = AnviLLM.block_attention!(out, q, k, v, scratch, positions, pos0, T - 1, hd, nh, nkv, ns; window, causal = false)
        @test_throws "head size 80 is not a multiple of the reduction width 32" attend(DevArray(zeros(Float32, 80 * nh * T)), cache(80), cache(80), scratch, 80)
        @test_throws "6 query heads are not a multiple of 4 key/value heads" AnviLLM.block_attention!(out, q, cache(), cache(), scratch, positions, pos0, T - 1, hd, 6, 4, ns; window, causal = false)
        @test_throws "the caches have 38400 and 38400 values, hd * nkv * ns = 38528" AnviLLM.block_attention!(out, q, cache(), cache(), scratch, positions, pos0, T - 1, hd, nh, nkv, 301; window, causal = false)
        @test_throws "q has 4095 values, the block needs n * qstride + hd * nh = 4096" attend(DevArray(zeros(Float32, hd * nh * T - 1)), cache(), cache(), scratch, hd)
        @test_throws "scratch has 4223 values, one split of the block needs 4224" attend(q, cache(), cache(), DevArray(zeros(Float32, AnviLLM.block_split_length(nh, hd, T) - 1)), hd)
    end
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
    export rigged_pair, plain_greedy, walk_values, cut_threshold, stop_rule_decode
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

    # Greedy decoding of `n` tokens with the rigged pair `r` and a block of 15 masks walked with `p_min` and `p_cum`, and plain
    # decoding: `(got, want, margins, sp)`.
    function stop_rule_decode(DevArray, r, prompt, n, p_min; nctx, p_cum = 0)
        want, margins = plain_greedy(r.m, DevArray, prompt, n; nctx)
        st = ModelState(r.m, DevArray; nctx, chunk = 16, capture = r.head.target_layers)
        ds = DFlashState(r.head, r.m; ctx = nctx, chunk = 16)
        sp = Speculator(r.m, r.head, st, ds; nmax = 15, p_min, p_cum)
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
        # The rigged target gives every token a positive reference gap (no tie), and its tokens are plain decoding's.
        @test minimum(margins) > 0
        @test got == want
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

@testitem "a cut draft verifies and rolls back like a short block" setup = [Dev, DFlashDraftFixture, DFlashSpecFixture, DFlashBound] begin
    using AnviLLM, Random
    A, B = AnviLLM, DFlashBound
    # The target's attention inputs are random and its attention output zero: its tokens stay the bigram's, and each
    # position's keys and values depend on its token and position.
    nctx, chunk, n = 512, 16, 15
    attention_inputs!(t) = randomize!(t, Xoshiro(3), [i.name for i in t.tensor_infos if occursin(r"\.attn_(norm|k|v|k_norm)\.weight$", i.name)])
    caches(s) = [c for kind in s.states for layer in kind for c in layer if c isa AnviLLM.KVCache]
    # The cells of token `tok` at `pos`, column `t` of a verification block of `T` positions whose projections took
    # `route`, in the running bounds of test/path_bound.jl (`B.V`s, `hd × nkv` keys then values): every sublayer output
    # is exactly zero, so each layer's input is the token's embedding row RMS-normalized; its RMS norm times the
    # attention norm; the key and value rows of the projection (rows q, gate, k, v) on `route`, with the state's
    # `parts` on the tile; each key head's RMS norm times its weight, rotated in a sliding layer; the `Float16` rounding
    # of the cache (`u16` of the value, `2^-25` below the normal range).
    function cell_v(m, sub, tok, pos, T, t, route, parts, tabs)
        a = sub.block
        S = A.spec(a)
        hd, nkv, nh = S.hd, S.nkv, S.nh
        w = only(a.proj)
        S.rot in (0, hd) && S.rope_mscale == 1 && !S.vnorm && S.gated && w.M == 2nh * hd + 2nkv * hd ||
            error("no cell bound for $S and a projection of $(w.M) rows")
        m.embed_norm && m.embed_scale == 1 || error("no cell bound without the embedding norm or with a scale")
        eps = Float64(m.eps)
        e = B.weight_tables(m.embed; rows = [tok + 1]).W[1, :]
        xn = B.rms_v(B.rms_v(B.val.(e), nothing, eps), Array(only(sub.pre)), eps)
        backend = A.get_backend(w.data)
        tb = get!(() -> B.weight_tables(w; rows = (2nh * hd + 1):w.M), tabs, w)
        X, E = repeat(B.zs(xn), 1, T), repeat(B.es(xn), 1, T)
        y = B.V.(tb.W * X[:, t], B.perturbed_bound(route, tb, backend, X, E; parts)[:, t])
        kw = Array(a.k_norm)
        K = reduce(vcat, map(j -> B.rms_v(y[(j * hd + 1):((j + 1) * hd)], kw, eps), 0:(nkv - 1)))
        S.rot > 0 && (K = reduce(vcat, map(j -> B.rope_v(K[(j * hd + 1):((j + 1) * hd)], pos, Float64(S.rope_base)), 0:(nkv - 1))))
        f16(v) = B.V(v.z, v.e + 2.0^-11 * (abs(v.z) + v.e) + 2.0^-25)
        return f16.([K; y[(nkv * hd + 1):(2nkv * hd)]])
    end
    # Positions before `sp.n` whose cells are not bitwise equal between the states, of those that no chunk of up to
    # `chunk` positions from `sp.n - 1` on has overwritten in a ring.
    function differing(sp, ref)
        bad = Tuple{Int, Int}[]
        for (l, (a, b)) in enumerate(zip(caches(sp.st), caches(ref)))
            E = length(a.k) ÷ a.nslots
            Ka, Va, Kb, Vb = Array(a.k), Array(a.v), Array(b.k), Array(b.v)
            for p in max(0, sp.n + chunk - 1 - a.nslots):(sp.n - 1)
                cells = ((p % a.nslots) * E + 1):((p % a.nslots + 1) * E)
                view(Ka, cells) == view(Kb, cells) && view(Va, cells) == view(Vb, cells) || push!(bad, (l, p))
            end
        end
        return bad
    end
    # Position `p`'s keys then values in the host copies `Kc`, `Vc` of cache `c`.
    function cell_values(Kc, Vc, c, p)
        E = length(c.k) ÷ c.nslots
        cells = ((p % c.nslots) * E + 1):((p % c.nslots + 1) * E)
        return Float64.([view(Kc, cells); view(Vc, cells)])
    end
    # Raises `top[route]` to the largest `|cell - z| / e` of the cells `differing` compares, against `cell_v` of the
    # block that wrote each position (`blocks[p] = (T, t, route)`); `memo` keeps the bounds already formed.
    function cell_ratio!(top, sp, m, blocks, memo, tabs)
        subs = [first(layer) for kind in m.kinds for layer in kind]
        for (l, (c, sub)) in enumerate(zip(caches(sp.st), subs))
            Kc, Vc = Array(c.k), Array(c.v)
            for p in max(0, sp.n + chunk - 1 - c.nslots):(sp.n - 1)
                T, t, route = blocks[p]
                tok = sp.history[p + 1]
                want = get!(memo, (l, tok, p, T, t, route)) do
                    v = cell_v(m, sub, tok, p, T, t, route, sp.st.pre.parts, tabs)
                    @test all(w -> isfinite(w.e) && w.e > 0, v)
                    v
                end
                got = cell_values(Kc, Vc, c, p)
                @test any(!iszero, got)
                top[route] = max(get(top, route, 0.0), first(B.within(got, want)))
            end
        end
        return top
    end
    worst = Dict{Symbol, Float64}()
    # Every product `dflash_product!` runs: its weight, column count and route. A backend without chunk products runs
    # the target's chunks through `cols_project!`, which records nothing.
    routes = Tuple{Any, Int, Symbol}[]
    hook(y, w, x, T, route, pair, ldy, yoff, parts) = push!(routes, (w, T, route))
    # The route of the target's projections in a chunk of `T` positions: the one route `routes` records for them at
    # `T`, or `:cols` without chunk products. A chunk replayed from a recorded graph runs no host code, so the route
    # is the one recorded with the graph (the state records its chunks as it is made, or at their first run).
    function chunk_route(m, T)
        projections = [only(first(layer).block.proj) for kind in m.kinds for layer in kind]
        rs = unique(r for (w, Tw, r) in routes if Tw == T && any(p -> p === w, projections))
        A.has_chunk_matmul(A.get_backend(m.ids0)) || (isempty(rs) ? (return :cols) : error("cols_project! recorded $rs"))
        length(rs) == 1 || error("the target's projections at $T columns took the routes $rs")
        return only(rs)
    end
    # With `wrong`, the drafter proposes a wrong token after `cyc[4]`, so a cycle whose walk passes it keeps part of its
    # draft and rolls the rest back. Its walk then skips `cyc[5]`, so its rows fall for at most 14 rows: no threshold
    # cuts it at 14.
    seen = Set{Tuple{Int, Symbol}}()    # the column count and route of every verification block
    B.with_product_hook(hook) do
        for (wrong, lengths) in ((false, 1:n), (true, [1:13; n]))
            empty!(routes)
            r = rigged_pair(DevArray; nctx, wrong, lifts = range(7, 0.1; length = 15), block_size = 16, edit! = attention_inputs!)
            st = ModelState(r.m, DevArray; nctx, chunk, capture = r.head.target_layers)
            ds = DFlashState(r.head, r.m; ctx = nctx, chunk)
            sp = Speculator(r.m, r.head, st, ds; nmax = n)
            ref = ModelState(r.m, DevArray; nctx, chunk)
            prompt = [r.cyc[3], r.cyc[15]]
            AnviLLM.start!(sp, prompt)
            route0 = chunk_route(r.m, length(prompt))
            prefill!(ref, r.m, prompt)
            # Each length in turn: a cycle whose walk can be cut there is cut there by `p_min`, set from the walk's
            # probabilities read beforehand (the cycle drafts the same block again); any other cycle is cut to no draft.
            todo = collect(lengths)
            rolled = Ref(0)
            blocks = Dict(p => (length(prompt), p + 1, route0) for p in 0:(length(prompt) - 1))
            memo, tabs = Dict{Any, Any}(), IdDict{Any, Any}()
            last_block = (0, 0)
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
                route = chunk_route(r.m, j + 1)
                k, a = sp.drafted - d0, sp.accepted - a0
                @test k == j
                @test sp.n == pos0 + a + 1
                @test ds.valid[] == sp.n
                push!(seen, (k + 1, route))
                # A block of the verification's `k + 1` positions holding the kept tokens, then token 511 (in no draft)
                # at the rolled-back positions, which the next block writes again. A chunk's length picks its products'
                # route (on a GPU, the tile multiplies of `Float16` parts above `COLS_MAX` positions), so only a block of
                # the same length stores the same bits.
                prefill!(ref, r.m, [sp.history[(pos0 + 1):(pos0 + a + 1)]; fill(511, k - a)], pos0)
                @test isempty(differing(sp, ref))
                # Independently of `ref`, each cell lies within the bound of the route its own block took.
                for i in 0:a
                    blocks[pos0 + i] = (k + 1, i + 1, route)
                end
                cell_ratio!(worst, sp, r.m, blocks, memo, tabs)
                last_block = (pos0, a)
                0 < k && a < k && (rolled[] += 1)
            end
            @test isempty(todo)
            @test wrong == (rolled[] > 0)
            @test all(c -> maximum(abs, Array(c.k)) > 0 && maximum(abs, Array(c.v)) > 0, caches(st))
            # The drafter's sliding ring wrapped.
            @test sp.n > 2 * ds.caches[1].nslots
            # A key moved by twice its bound fails the bound check.
            p = sp.n - 1
            c = first(caches(st))
            want = memo[(1, sp.history[p + 1], p, blocks[p]...)]
            got = cell_values(Array(c.k), Array(c.v), c, p)
            @test last(B.within(got, want))
            got[1] += 2 * want[1].e
            @test !last(B.within(got, want))
            # The last block (16 columns) again, one position per chunk, fails the bitwise check where that takes
            # another route (the tile multiplies against `:cols`); without chunk products, a token changed at its
            # last kept position does.
            pos0, a = last_block
            @test blocks[pos0][1] == n + 1
            if A.has_chunk_matmul(A.get_backend(r.m.ids0))
                @test blocks[pos0][3] === :tile
                for i in 0:a
                    prefill!(ref, r.m, sp.history[(pos0 + i + 1):(pos0 + i + 1)], pos0 + i)
                end
            else
                prefill!(ref, r.m, [511], pos0 + a)
            end
            @test !isempty(differing(sp, ref))
            foreach(release!, (sp, st, ds, ref))
            release!(r.head)
            release!(r.m)
        end
    end
    @info "largest cell error / bound, by route" worst
    @test all(r -> 0 < r <= 1, values(worst))
    if A.has_chunk_matmul(DEV_BACKEND)
        long = [route for (T, route) in seen if T > A.COLS_MAX]
        @test !isempty(long) && all(==(:tile), long)
        @test haskey(worst, :tile)
    else
        @test keys(worst) == Set([:cols])
    end
    @test haskey(worst, :cols)
end

# The rigged drafter's rows have probabilities from 0.99 down to 0.07, so a `p_min` of 0.5 or a `p_cum` of 0.2 cuts its
# walks short of the block.
@testitem "greedy DFlash tokens equal plain decoding with the cumulative stop rule on" setup = [Dev, DFlashSpecFixture] begin
    using AnviLLM
    r = rigged_pair(DevArray; nctx = 256, lifts = range(7, 0.1; length = 15), block_size = 16, sliding = (false, false))
    got, want, margins, sp = stop_rule_decode(DevArray, r, [r.cyc[3], r.cyc[9]], 200, 0.0; nctx = 256, p_cum = 0.2)
    @test minimum(margins) > 0
    @test got == want
    # With p_min 0, only p_cum cuts walks: the mean verify length is below the full block's 16.
    @test 0 < sp.accepted && 1 + sp.drafted / sp.cycles < 16
    @test_throws "p_cum = 1.5 must be between 0 and 1" Speculator(r.m, r.head, sp.st, sp.ds; nmax = 15, p_cum = 1.5)
    @test_throws "p_min = -0.1 must be between 0 and 1" Speculator(r.m, r.head, sp.st, sp.ds; nmax = 15, p_min = -0.1)
    foreach(release!, (sp, sp.st, sp.ds))
    release!(r.head)
    release!(r.m)
end

@testitem "greedy DFlash tokens equal plain decoding with the stop rule on" setup = [Dev, DFlashSpecFixture] begin
    using AnviLLM
    # Full-attention drafter layers: the drafter's cache does not wrap.
    r = rigged_pair(DevArray; nctx = 256, lifts = range(7, 0.1; length = 15), block_size = 16, sliding = (false, false))
    got, want, margins, sp = stop_rule_decode(DevArray, r, [r.cyc[3], r.cyc[9]], 200, 0.5; nctx = 256)
    @test minimum(margins) > 0
    @test got == want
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
    @test minimum(margins) > 0
    @test got == want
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

@testitem "sample_drafts! stops by p_cum on the product of each drawn row's largest probability" setup = [Dev, DFlashSpecFixture] begin
    using AnviLLM, Random
    r = rigged_pair(DevArray; nctx = 64)
    ds = DFlashState(r.head, r.m; ctx = 64, chunk = 8)
    k = ds.topk
    V = r.m.output.w.M
    row = k + k * k
    rng = MersenneTwister(6)
    # A hand-made lattice of six rows: distinct candidate ids per row, and scores per predecessor.
    n = 6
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
    # The whole walk with fixed draws gives each drawn row's probabilities; the walk with `p_cum` between two
    # consecutive products of the rows' largest probabilities draws the same tokens and stops after the first of them.
    full, probs = zeros(Int, n), zeros(k, n)
    @test sample_drafts!(full, probs, ds, n, temperature, Returns(0.3)) == n
    cp = cumprod(vec(maximum(probs; dims = 1)))
    j = argmax(cp[1:(n - 1)] .- cp[2:n])
    @test cp[j] - cp[j + 1] > 1.0e-3
    drafts = zeros(Int, n)
    @test sample_drafts!(drafts, zeros(k, n), ds, n, temperature, Returns(0.3); p_cum = (cp[j] + cp[j + 1]) / 2) == j
    @test drafts[1:j] == full[1:j]
    @test iszero(sample_drafts!(drafts, zeros(k, n), ds, n, temperature, Returns(0.3); p_cum = (1 + cp[1]) / 2))
    release!(ds)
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
    # As in the 200-token item, no reference gap is a near tie: the tokens are plain decoding's.
    @test minimum(margins[1:40]) > 0
    @test out[(length(prompt) + 1):(length(prompt) + 40)] == want[1:40]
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
