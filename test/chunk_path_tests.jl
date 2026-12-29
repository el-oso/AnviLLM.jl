# A chunk kernel and its single-position twin, run on the same random inputs: each output is checked against a
# Float64 reference within a bound derived from the operations the kernel performs.

# Random weights of the block formats `Qwen4Random.fill_block!` fills, and the qwen4exp model and state whose prefill
# buffers the chunk paths take.
@testmodule ChunkPaths begin
    export random_weight, chunk_model, WEIGHT_FORMATS
    using AnviLLM, GGUFForge, Random

    const WEIGHT_FORMATS = (Q8_0Format(), Q4_0Format(), AnviLLM.IQ4_NLFormat(), AnviLLM.Q4KFormat(), AnviLLM.Q5KFormat(), AnviLLM.Q6KFormat())

    # A `K × M` weight of `fmt` with blocks from `fill_block!` (`Qwen4Random`'s), on the device `to_device` copies to.
    function random_weight(fill_block!, to_device, fmt, K, M, rng)
        bb = AnviLLM.block_bytes(fmt)
        bytes = zeros(UInt8, M * (K ÷ AnviLLM.block_elems(fmt)) * bb)
        foreach(b -> fill_block!(fmt, bytes, b * bb, rng), 0:(length(bytes) ÷ bb - 1))
        T = AnviLLM.weight_eltype(fmt)
        return AnviLLM.QWeight(to_device(collect(reinterpret(T, bytes))), fmt, K, M)
    end

    # The qwen4exp model (sparse attention past 19 positions) with weights from `randomize!` (`Qwen4Random`'s), and a
    # state with chunks of 16.
    function chunk_model(randomize!, to_device)
        f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))
        m = load_model(f, to_device; warm = false, nctx = 256)
        return m, ModelState(m, to_device; nctx = 256, chunk = 16)
    end
end

# Running error bounds of a kernel's Float32 arithmetic, independent of its order of operations (test/path_bound.jl).
@testmodule PathBound begin
    export V, val, γ, U, sum_v, dot_v, map_v, map_lip, max_eps, sigmoid_v, silu_v, softplus_v, within, attend_v
    using AnviLLM
    include(joinpath(pkgdir(AnviLLM), "test", "path_bound.jl"))
end

@testitem "a chunk kernel and its single-position twin: chunk_matmul! and matvec! are within their derived bounds of the Float64 product" setup = [Dev, Qwen4Random, ProductBound, ChunkPaths] begin
    using AnviLLM, Random
    A = AnviLLM
    PB = ProductBound
    rng = Xoshiro(41)
    m, st = chunk_model(randomize!, DevArray)
    K, M = m.nembd, 300
    worst = Dict{Symbol, Float64}(:chunk => 0.0, :single => 0.0)
    for fmt in WEIGHT_FORMATS
        w = random_weight(Qwen4Random.fill_block!, DevArray, fmt, K, M, rng)
        tb = PB.weight_tables(w)
        for T in (1, 3, 8, 16)
            x, u = randn(rng, Float32, K * T), randn(rng, Float32, K * T)
            # The exact activations of the gated product, `silu(x) u` in Float64.
            X = PB.silu64.(Float64.(reshape(x, K, T))) .* Float64.(reshape(u, K, T))
            want = tb.W * X
            act = A.Gated(DevArray(x), DevArray(u), A.silu_glu)
            # The chunk product as `chunk_matmul!` ran it (`dflash_product!` records its route), else `matvec_cols!`.
            y = DevArray(fill(NaN32, M * T))
            recs = Any[]
            PB.with_product_hook((y, w, x, T, route, pair, ldy, yoff, parts) -> push!(recs, PB.product_record(1, y, w, x, T, route, pair, ldy, yoff, parts))) do
                A.chunk_matmul!(st.pre, y, w, act, T)
            end
            rec = isempty(recs) ? PB.product_record(1, y, w, act.x, T, :cols, (act.u, A.silu_glu), M, 0, st.pre.parts) : only(recs)
            @test any(!iszero, rec.y)
            r = PB.product_check(rec; nrows = M)
            worst[:chunk] = max(worst[:chunk], r)
            @test r <= 1
            # One position at a time: `matvec!` of the activations formed in Float32, within `mv_id!`'s bound
            # (`gather_bound`) and the `GLU_LOSS` per activation of forming them that `product_check` allows.
            sched = A.mv_schedule(fmt, K, M, 1, A.get_backend(w.data))
            for t in 1:T
                cols = ((t - 1) * K + 1):(t * K)
                yt = DevArray(fill(NaN32, M))
                A.matvec!(yt, w, DevArray(A.silu_glu.(x[cols], u[cols])), m.ids0)
                got = Float64.(Array(yt))
                @test any(!iszero, got)
                bound = PB.gather_bound(tb, sched, X[:, t:t]) .+ abs.(tb.W) * (PB.GLU_LOSS .* abs.(X[:, t:t]))
                r1 = maximum(abs.(got .- want[:, t]) ./ vec(bound))
                worst[:single] = max(worst[:single], r1)
                @test r1 <= 1
            end
        end
    end
    @info "largest error / bound: chunk_matmul!, matvec!" worst[:chunk] worst[:single]
    release!(st)
    release!(m)
end

@testitem "a chunk kernel and its single-position twin: chunk_logits! and matvec! are within their derived bounds of the Float64 product" setup = [Dev, Qwen4Random, ProductBound, ChunkPaths] begin
    using AnviLLM, Random
    A = AnviLLM
    PB = ProductBound
    rng = Xoshiro(43)
    m, st = chunk_model(randomize!, DevArray)
    K = m.nembd
    worst = Dict{Symbol, Float64}(:chunk => 0.0, :single => 0.0)
    for w in (m.output.w, random_weight(Qwen4Random.fill_block!, DevArray, Q8_0Format(), K, 400, rng))
        M = w.M
        tb = PB.weight_tables(w)
        for T in (1, 5, 8, 16)
            x = randn(rng, Float32, K * T)
            X = Float64.(reshape(x, K, T))
            want = tb.W * X
            y = DevArray(fill(NaN32, M * T))
            recs = Any[]
            PB.with_product_hook((y, w, x, T, route, pair, ldy, yoff, parts) -> push!(recs, PB.product_record(1, y, w, x, T, route, pair, ldy, yoff, parts))) do
                A.chunk_logits!(st.pre, y, w, DevArray(x), T)
            end
            # Without a measured route the logits take `cols_project!`, `matvec_cols!` per 8 columns.
            rec = isempty(recs) ? PB.product_record(1, y, w, DevArray(x), T, :cols, nothing, M, 0, st.pre.parts) : only(recs)
            @test any(!iszero, rec.y)
            r = PB.product_check(rec; nrows = M)
            worst[:chunk] = max(worst[:chunk], r)
            @test r <= 1
            sched = A.mv_schedule(w.fmt, K, M, 1, A.get_backend(w.data))
            for t in 1:T
                yt = DevArray(fill(NaN32, M))
                A.matvec!(yt, w, DevArray(x[((t - 1) * K + 1):(t * K)]), m.ids0)
                got = Float64.(Array(yt))
                @test any(!iszero, got)
                r1 = maximum(abs.(got .- want[:, t]) ./ vec(PB.gather_bound(tb, sched, X[:, t:t])))
                worst[:single] = max(worst[:single], r1)
                @test r1 <= 1
            end
        end
    end
    @info "largest error / bound: chunk_logits!, matvec!" worst[:chunk] worst[:single]
    release!(st)
    release!(m)
end

@testitem "a chunk kernel and its single-position twin: chunk_dense_attention! and attention! are within their derived bounds of the Float64 softmax" setup = [Dev, Qwen4Random, ChunkPaths, PathBound] begin
    using AnviLLM, Random
    A = AnviLLM
    rng = Xoshiro(47)
    m, st = chunk_model(randomize!, DevArray)
    # A QSA layer's dense attention: positions up to its dense span, which its scratch covers.
    qsa = first(s.block.inner for layer in m.kinds for sub in layer for s in sub if s.block.inner isa A.QSAttention)
    a = qsa.attn
    (; hd, nh, nkv) = A.spec(a)
    ns = st.nctx
    nq = hd * nh
    R = nq + 8
    # The cache as stored and the values the kernels read from it: Float16; or ggml's blocks of 32 values, a Float16
    # scale `d` and the codes, `d q` for Q8_0's signed bytes and `d (q - 8)` for Q4_0's nibbles (the 16 low nibbles,
    # then the 16 high), each exact in Float32.
    f16(b, o) = Float64(reinterpret(Float16, UInt16(b[o + 1]) | UInt16(b[o + 2]) << 8))
    block(::Q8_0Format, b, o) = [f16(b, o) * reinterpret(Int8, b[o + 3 + j]) for j in 0:31]
    block(::Q4_0Format, b, o) = [f16(b, o) * (Int(j < 16 ? b[o + 3 + j] & 0x0f : b[o + 3 + j - 16] >> 4) - 8) for j in 0:31]
    function store(fmt, x)
        fmt isa F16Format && return DevArray(Float16.(vec(x))), Float64.(Float16.(x))
        bytes = reduce(vcat, [A.quantize_kv_row!(zeros(UInt8, A.kv_row_bytes(fmt, hd)), fmt, r) for r in eachcol(x)])
        bb = A.kv_row_bytes(fmt, hd) ÷ (hd ÷ 32)
        held = reshape(reduce(vcat, [block(fmt, bytes, o) for o in 0:bb:(length(bytes) - 1)]), hd, :)
        return A.BlockRows(fmt, DevArray(bytes)), held
    end
    # Head `h`'s output at the last position `P` (`softmax(K'q) V` over positions 0:P): the score of each position a dot
    # product of `hd` terms, the scores less their largest (whose computed value is within the largest score bound of
    # the exact one), `exp`, their sum, the weighted sum of values, and the division by the sum.
    function reference(kc, vc, q, P, h)
        kvh = h ÷ (nh ÷ nkv)
        rows = (kvh * hd + 1):((kvh + 1) * hd)
        qv = val.(q)
        s = [dot_v(val.(kc[rows, j + 1]), qv) for j in 0:P]
        c, E = maximum(x -> x.z, s), maximum(x -> x.e, s)
        # `- val(0)` rounds the difference once, as the kernel's subtraction does.
        p = [exp(V(x.z - c, x.e + E) - val(0)) for x in s]
        Z = sum_v(p)
        return [dot_v(p, val.(vc[rows[i], 1:(P + 1)])) / Z for i in 1:hd]
    end
    worst = Dict{Symbol, Float64}(:chunk => 0.0, :single => 0.0)
    for (fk, fv) in ((F16Format(), F16Format()), (Q8_0Format(), Q4_0Format()))
        kd, kc = store(fk, reshape(randn(rng, Float32, hd * nkv * ns), hd, :))
        vd, vc = store(fv, reshape(randn(rng, Float32, hd * nkv * ns), hd, :))
        kc, vc = reshape(kc, hd * nkv, ns), reshape(vc, hd * nkv, ns)
        c = A.KVCache(kd, vd, ns)
        for (p, T) in ((0, 1), (3, 5), (3, 16))
            last = p + T - 1
            @test last <= A.dense_until(qsa.idx)
            y = randn(rng, Float32, R * T) ./ 4
            copyto!(view(st.pre.pos, 1:T), DevArray(Int32.(p:last)))
            att = DevArray(fill(NaN32, nq * T))
            A.chunk_dense_attention!(att, a, c, st, m, p, T, DevArray(y), R)
            got = reshape(Array(att), nq, T)
            for t in 1:T
                P = p + t - 1
                q = y[((t - 1) * R + 1):((t - 1) * R + nq)]
                out = DevArray(fill(NaN32, nq))
                A.attention!(out, DevArray(q), c.k, c.v, st.buf.scores, 0, P, hd, nh, nkv, ns)
                one = Array(out)
                @test any(!iszero, got[:, t]) && any(!iszero, one)
                for h in 0:(nh - 1)
                    want = reference(kc, vc, q[(h * hd + 1):((h + 1) * hd)], P, h)
                    hs = (h * hd + 1):((h + 1) * hd)
                    r, ok = within(got[hs, t], want)
                    worst[:chunk] = max(worst[:chunk], r)
                    @test ok
                    r1, ok1 = within(one[hs], want)
                    worst[:single] = max(worst[:single], r1)
                    @test ok1
                end
            end
        end
    end
    @info "largest error / bound: chunk_dense_attention!, attention!" worst[:chunk] worst[:single]
    release!(st)
    release!(m)
end

@testitem "a chunk kernel and its single-position twin: the chunked delta net and the per-position one are within their derived bounds of the Float64 recurrence" setup = [Dev, Qwen4Random, ProductBound, ChunkPaths, PathBound] begin
    using AnviLLM, Random
    A = AnviLLM
    PB = ProductBound
    rng = Xoshiro(53)
    m, st = chunk_model(randomize!, DevArray)
    d, r = first((s.block.inner, rs) for (kind, sts) in zip(m.kinds, st.states) for (subs, ss) in zip(kind, sts) for (s, rs) in zip(subs, ss) if s.block.inner isa A.GatedDeltaNet)
    S = A.spec(d)
    (; nk, nv, dk, dv, kw) = S
    R, C = A.projection_rows(S), A.conv_channels(S)
    nq, nvd = nk * dk, nv * dv
    head_rows = first(d.proj).M
    convw, dtb, decay_a, normw = Array(d.conv), Array(d.dt_bias), Array(d.a), Array(d.norm)
    eps = Float64(m.eps)
    # The delta net over the positions of `y` (`R × T` `V`s, the projections) from the states `s0` and
    # `conv0`, operation by operation: the convolution (a dot product of `kw` terms) and SiLU, each query and key head's
    # L2 norm, the gates, the delta rule (each state value decayed, a column's dot product with the key, the correction,
    # each value updated, the dot product with the query over `sqrt(dk)`), and each head's RMS norm times its weight and
    # the sigmoid of its gate.
    function reference(y::Matrix{V}, s0, conv0)
        T = size(y, 2)
        hist = vcat(permutedims(val.(reshape(Float64.(conv0), C, kw - 1))), permutedims(y[1:C, :]))    # (kw - 1 + T) × C
        state = [[val(s0[h * dk * dv + (i - 1) * dv + j]) for i in 1:dk, j in 1:dv] for h in 0:(nv - 1)]
        out = Matrix{V}(undef, nvd, T)
        l2(x) = (s = val(1) / max_eps(sqrt(dot_v(x, x)), eps); [xi * s for xi in x])
        for t in 1:T
            mix = [silu_v(dot_v(hist[t:(t + kw - 1), c], val.(convw[((c - 1) * kw + 1):(c * kw)]))) for c in 1:C]
            q = [l2(mix[(h * dk + 1):((h + 1) * dk)]) for h in 0:(nk - 1)]
            k = [l2(mix[(nq + h * dk + 1):(nq + (h + 1) * dk)]) for h in 0:(nk - 1)]
            v = mix[(2nq + 1):C]
            for h in 0:(nv - 1)
                decay = exp(softplus_v(y[C + nvd + nv + h + 1, t] + val(dtb[h + 1])) * val(decay_a[h + 1]))
                b = sigmoid_v(y[C + nvd + h + 1, t])
                kh, qh, Sh = k[h % nk + 1], q[h % nk + 1], state[h + 1]
                Sh .= Sh .* Ref(decay)
                o = Vector{V}(undef, dv)
                for j in 1:dv
                    dj = (v[h * dv + j] - dot_v(Sh[:, j], kh)) * b
                    Sh[:, j] .= Sh[:, j] .+ kh .* Ref(dj)
                    o[j] = dot_v(Sh[:, j], qh) / sqrt(val(dk))
                end
                scale = val(1) / sqrt(dot_v(o, o) / val(dv) + val(eps))
                for i in 1:dv
                    out[h * dv + i, t] = o[i] * scale * val(normw[i]) * sigmoid_v(y[C + h * dv + i, t])
                end
            end
        end
        return out
    end
    @test length(d.proj) == 2 && head_rows + d.proj[2].M == R
    ba = PB.weight_tables(d.proj[2])
    # The projections of the `T` positions (`R × T` `V`s): the first projection's rows as given (`heads`), the second's
    # the product with `h`, in `Float32` dot products (`:cols`, and `matvec!`) or on the tile multiplies of `P` parts
    # within `tile_bound`.
    function projections(heads, h, (route, P))
        route === :tile || route === :cols || error("no bound for a $(nameof(typeof(ba.fmt))) product on :$route")
        T = size(heads, 2)
        y = Matrix{V}(undef, R, T)
        y[1:head_rows, :] .= val.(heads)
        for t in 1:T
            x = Float64.(h[((t - 1) * m.nembd + 1):(t * m.nembd)])
            y[(head_rows + 1):R, t] = route === :tile ? V.(ba.W * x, vec(PB.tile_bound(ba, reshape(x, :, 1); backend = DEV_BACKEND, parts = P, cols = T))) :
                [dot_v(val.(ba.W[i, :]), val.(x)) for i in axes(ba.W, 1)]
        end
        return y
    end
    worst = Dict{Symbol, Float64}(:chunk => 0.0, :single => 0.0)
    for (p, T) in ((0, 1), (5, 7), (20, 16))
        s0 = 0.1f0 .* randn(rng, Float32, length(r.s))
        conv0 = randn(rng, Float32, length(r.conv))
        h = randn(rng, Float32, m.nembd * T)
        heads = randn(rng, Float32, head_rows, T)
        # The chunk: its first projection's rows as given, the rest from `h`, the route as `dflash_product!` records it
        # (`matvec_cols!`, `:cols`, where it runs none).
        copyto!(r.s, DevArray(s0))
        copyto!(r.conv, DevArray(conv0))
        copyto!(st.pre.h, 1, DevArray(h), 1, m.nembd * T)
        yc = zeros(Float32, R, T)
        yc[1:head_rows, :] .= heads
        copyto!(st.pre.y, 1, DevArray(vec(yc)), 1, R * T)
        route = Ref((:cols, 2))
        att = PB.with_product_hook((y, w, x, T, rt, pair, ldy, yoff, parts) -> (w.M == d.proj[2].M && (route[] = (rt, parts)); nothing)) do
            A.chunk_middle!(d, r, st, m, p, T)
        end
        got = reshape(Array(att), nvd, T)
        want = reference(projections(heads, h, route[]), s0, conv0)
        @test any(!iszero, got)
        rc, ok = within(got, want)
        worst[:chunk] = max(worst[:chunk], rc)
        @test ok
        # One position at a time, from the same states.
        copyto!(r.s, DevArray(s0))
        copyto!(r.conv, DevArray(conv0))
        one = zeros(Float32, nvd, T)
        for t in 1:T
            copyto!(st.h, 1, DevArray(h[((t - 1) * m.nembd + 1):(t * m.nembd)]), 1, m.nembd)
            copyto!(st.buf.y, 1, DevArray(heads[:, t]), 1, head_rows)
            one[:, t] = Array(A.middle!(d, r, st, m, p + t - 1))
        end
        @test any(!iszero, one)
        r1, ok1 = within(one, reference(projections(heads, h, (:cols, 2)), s0, conv0))
        worst[:single] = max(worst[:single], r1)
        @test ok1
    end
    @info "largest error / bound: chunk_middle! of the delta net, middle!" worst[:chunk] worst[:single]
    release!(st)
    release!(m)
end

@testitem "a chunk kernel and its single-position twin: QSA scores of 20 tokens and of one are within their derived bounds, and choose the blocks the Float64 scores do" setup = [Dev, PathBound] begin
    using AnviLLM, Random
    A = AnviLLM
    rng = Xoshiro(59)
    D, NH, KP, TOP, ROT, NP = 32, 2, 4, 6, 16, 64
    base, eps = 1.0f4, 1.0f-6
    dummy = A.QWeight(DevArray(zeros(Float32, 8)), F32Format(), 8, 1)
    qn_w = 1 .+ 0.3f0 .* randn(rng, Float32, D)
    idx = A.QSAIndexer(dummy, dummy, DevArray(qn_w), DevArray(ones(Float32, D)), NH, D, KP, TOP, ROT, base)
    # Block keys as the pool stores them (Float16), read back exactly.
    pk = Float16.(randn(rng, Float32, D, NP))
    s = A.QSAState(A.KVCache(DevArray(zeros(Float16, 8)), DevArray(zeros(Float16, 8)), 1), DevArray(zeros(Float16, 8)), DevArray(vec(pk)))
    pkv = val.(Float64.(pk))
    sc = val(1) / sqrt(val(D))
    # A token's score of block `j`: each query head's RMS norm times its weight and its rotation at `pos` (angle
    # `pos base^(-2i/ROT)`, the exponent exact for a power-of-two `ROT`), then the sum over heads of the positive part of
    # its dot product with the block key, times `1 / sqrt(D)`.
    function query_head(raw, pos)
        x = val.(raw)
        s = val(1) / sqrt(dot_v(x, x) / val(D) + val(eps))
        y = [x[d] * s * val(qn_w[d]) for d in 1:D]
        out = copy(y)
        for i in 0:(ROT ÷ 2 - 1)
            θ = val(pos) * map_v(e -> Float64(base)^e, val(-2i / ROT), 32)
            sn, c = map_lip(sin, θ, 1, 8), map_lip(cos, θ, 1, 8)
            a, b = y[i + 1], y[i + ROT ÷ 2 + 1]
            out[i + 1] = (a * c - b * sn) * val(1)
            out[i + ROT ÷ 2 + 1] = (a * sn + b * c) * val(1)
        end
        for d in (ROT + 1):D
            out[d] = out[d] * val(1)
        end
        return out
    end
    function scores(raw, pos)
        qh = [query_head(raw[(h * D + 1):((h + 1) * D)], pos) for h in 0:(NH - 1)]
        nv = (pos + 1) ÷ KP
        return [sum_v([(d = dot_v(qh[h], pkv[:, j + 1]); V(max(d.z, 0.0), d.e)) * sc for h in 1:NH]) for j in 0:(nv - 1)]
    end
    # The kernels' scores and choices for `T` tokens at `pos`.
    function choose(raw, pos)
        T = length(pos)
        z(n) = DevArray(zeros(Float32, n))
        b = (; idx_qn = z(NH * D * T), idx_sc = z(NP * T), idx_sel = DevArray(zeros(Int32, TOP * T)))
        A.qsa_choose!(s, idx, b, DevArray(raw), DevArray(Int32.(pos)), T, A.qsa_njmax(idx, last(pos)), eps)
        return reshape(Array(b.idx_sc), NP, T), reshape(Array(b.idx_sel), TOP, T)
    end
    worst = Dict{Symbol, Float64}(:chunk => 0.0, :single => 0.0)
    nforced = Ref(0)
    function check!(key, got_sc, got_sel, raw, pos)
        want = scores(raw, pos)
        nv = length(want)
        @test any(!iszero, got_sc[1:nv])
        r, ok = within(got_sc[1:nv], want)
        worst[key] = max(worst[key], r)
        @test ok
        nv > TOP || return nothing
        # Blocks clear of the boundary by more than twice the largest bound: in when above the best block left out,
        # out when below the last block in, by the exact scores.
        B = 2 * maximum(w -> w.e, want)
        zs = sort([w.z for w in want]; rev = true)
        chosen = Set(Int.(got_sel))
        for j in 0:(nv - 1)
            zj = want[j + 1].z
            zj > zs[TOP + 1] + B && (@test j in chosen; nforced[] += 1)
            zj < zs[TOP] - B && @test !(j in chosen)
        end
        return nothing
    end
    T = 20
    pos = collect(200:(200 + T - 1))
    raw = randn(rng, Float32, NH * D * T)
    got_sc, got_sel = choose(raw, pos)
    for t in 1:T
        rt = raw[((t - 1) * NH * D + 1):(t * NH * D)]
        check!(:chunk, got_sc[:, t], got_sel[:, t], rt, pos[t])
        sc1, sel1 = choose(rt, pos[t:t])
        check!(:single, sc1[:, 1], sel1[:, 1], rt, pos[t])
    end
    @test nforced[] > 0
    @info "largest error / bound: QSA scores of 20 tokens, of one; blocks whose choice the bound decides" worst[:chunk] worst[:single] nforced[]
end

@testitem "a chunk kernel and its single-position twin: chunk_moe! and moe_column! are within their derived bounds of the Float64 experts and choose the experts the Float64 router does" setup = [Dev, Qwen4Random, ProductBound, ChunkPaths, PathBound] begin
    using AnviLLM, Random
    A = AnviLLM
    PB = ProductBound
    rng = Xoshiro(61)
    m, st = chunk_model(randomize!, DevArray)
    moe = first(s.block.inner.b for layer in m.kinds for sub in layer for s in sub if s.block.inner isa A.Parallel && s.block.inner.b isa A.MoE)
    E, n, F, k = moe.router.M, moe.router.K, moe.down.K, moe.k
    @test moe.r_copy == moe.x_copy == 1 && isnothing(moe.escale) && isnothing(moe.offload)
    # Expert `e`'s rows of a weight that holds every expert's `w.M` rows one after another, and their exact values.
    function expert(w, e)
        rs = (w.K ÷ A.block_elems(w.fmt)) * A.block_stride(w.fmt)
        return PB.weight_tables(A.QWeight(view(w.data, (e * w.M * rs + 1):((e + 1) * w.M * rs)), w.fmt, w.K, w.M))
    end
    router = PB.weight_tables(moe.router)
    tables = [(expert(moe.gate_up, e), expert(moe.down, e)) for e in 0:(E - 1)]
    # Every row's product with `x` (`V`s). On the tile multiplies of `P` `Float16` parts, within `tile_bound` of the
    # product of the computed activations and `|W| e` more. Otherwise as `mv_id!` forms it: each term `(α q + β) x`
    # passes through at most `K + 5` roundings (`K - 1` additions, the product, the scales' three multiplications, the
    # affine combination) relative to `(|α q| + |β|) |x|`, plus the reference's own rounding of `α` (`Wd`).
    function rows_v(tb, x, tile, P)
        xz, xe = [v.z for v in x], [v.e for v in x]
        # `tile` only with `mma_tile`, whose tile bound does not depend on the product's column count.
        tile && return V.(tb.W * xz, vec(PB.tile_bound(tb, reshape(xz, :, 1); backend = DEV_BACKEND, parts = P, E = reshape(xe, :, 1), cols = 1)) .+ abs.(tb.W) * xe)
        mag = tb.Wd ./ PB.U32
        return V.(tb.W * xz, tb.Wd * abs.(xz) .+ abs.(tb.W) * xe .+ tb.Wd * xe .+ γ(tb.K + 5) .* (mag * (abs.(xz) .+ xe)))
    end
    # A position's router logits, its `k` best experts by the exact logits, their weights (`exp` of each logit less the
    # best, over their sum), and the sum of the experts' down products of `silu(gate x) (up x)` times their weights; on
    # the tile multiplies when `tile` (the router's of 2 parts, the experts' of `st.pre.parts`). `nothing` when the
    # logits leave the choice to the bound: the `k`-th and next exact logits less than twice the largest bound apart.
    function reference(x, tile)
        xv = val.(x)
        logits = rows_v(router, xv, tile, 2)
        order = sortperm([l.z for l in logits]; rev = true)
        logits[order[k]].z - logits[order[k + 1]].z > 2 * maximum(l -> l.e, logits) || return nothing
        sel = logits[order[1:k]]
        c, Emax = sel[1].z, maximum(l -> l.e, sel)
        ex = [exp(V(l.z - c, l.e + Emax) - val(0)) for l in sel]
        total = sum_v(ex)
        terms = [Vector{V}(undef, k) for _ in 1:n]
        for (j, e) in enumerate(order[1:k])
            gu, down = tables[e]
            g = rows_v(gu, xv, tile, st.pre.parts)
            y = rows_v(down, [silu_v(g[i]) * g[F + i] for i in 1:F], tile, st.pre.parts)
            w = ex[j] / total
            for r in 1:n
                terms[r][j] = w * y[r]
            end
        end
        return order[1:k] .- 1, [sum_v(t) for t in terms]
    end
    worst = Dict{Symbol, Float64}(:chunk => 0.0, :single => 0.0)
    checked = Dict{Int, Vector{Int}}()    # T => positions checked on the chunk path, on the single-position path
    # Above `COLS_MAX` positions a backend with tile multiplies takes the routed tile products, and `pre.buf.ids` holds
    # every position's experts; otherwise each position runs `moe_column!` (the single-position kernel itself, so both
    # columns check the same kernels) and `pre.buf.ids` holds the last position's.
    for T in (1, 5, 8, 12, 16)
        tile = A.mma_products(DEV_BACKEND) && T > A.COLS_MAX
        checked[T] = [0, 0]
        h = randn(rng, Float32, n * T)
        copyto!(st.pre.h, 1, DevArray(h), 1, n * T)
        out = DevArray(fill(NaN32, n * T))
        A.chunk_moe!(out, moe, st, m, T)
        got = reshape(Array(out), n, T)
        chunk_ids = reshape(Array(view(st.pre.buf.ids, 1:(k * (tile ? T : 1)))), k, :)
        for t in 1:T
            x = h[((t - 1) * n + 1):(t * n)]
            want = reference(x, tile)
            if !isnothing(want)
                ids, wv = want
                checked[T][1] += 1
                (tile || t == T) && @test sort(Int.(chunk_ids[:, tile ? t : 1])) == sort(ids)
                @test any(!iszero, got[:, t])
                rc, ok = within(got[:, t], wv)
                worst[:chunk] = max(worst[:chunk], rc)
                @test ok
            end
            copyto!(st.h, 1, DevArray(x), 1, n)
            o1 = DevArray(fill(NaN32, n))
            A.moe_column!(o1, moe, j -> view(st.h, ((j - 1) * n + 1):(j * n)), st.buf, m.ids0)
            want1 = tile ? reference(x, false) : want
            isnothing(want1) && continue
            ids1, wv1 = want1
            checked[T][2] += 1
            @test sort(Int.(Array(view(st.buf.ids, 1:k)))) == sort(ids1)
            @test any(!iszero, Array(o1))
            r1, ok1 = within(Array(o1), wv1)
            worst[:single] = max(worst[:single], r1)
            @test ok1
        end
    end
    @test all(c -> all(>(0), c), values(checked))
    @info "largest error / bound: chunk_moe!, moe_column!; positions whose experts the bound decides" worst[:chunk] worst[:single] checked
    release!(st)
    release!(m)
end

@testitem "a chunk kernel and its single-position twin: chunk_junction!'s hyper-connection steps and the decode ones, unfused and fused, are within their derived bounds of the Float64 steps" setup = [Dev, Qwen4Random, ProductBound, ChunkPaths, PathBound] begin
    using AnviLLM, Random
    A = AnviLLM
    PB = ProductBound
    rng = Xoshiro(67)
    m, st = chunk_model(randomize!, DevArray)
    mixes = [s.block.mix for layer in m.kinds for sub in layer for s in sub if s.block isa A.HCBlock]
    prev, mix = mixes[1], mixes[2]
    S, n, ninject, rank = mix.streams, mix.n, mix.ninject, A.hc_rank(mix)
    C = S * n
    @test prev.ninject == S && A.hc_fusable(mix)
    tbd, tbu = PB.weight_tables(mix.down), PB.weight_tables(mix.up)
    gamma = Array(mix.norm)
    eps = Float64(m.eps)
    # Each row's product with `x` (`V`s) on `route`: dot products of `K` terms in `Float32` (`:cols`, and the decode
    # launches), or the tile multiplies of `P` `Float16` parts of a product of `cols` columns, within `tile_bound` of
    # the product of the computed activations and `|W| e` more.
    function rows_v(tb, x, route, P, cols)
        route === :tile || route === :cols || error("no bound for a $(nameof(typeof(tb.fmt))) product on :$route")
        route === :cols && return [dot_v(val.(tb.W[r, :]), x) for r in axes(tb.W, 1)]
        xz, xe = [v.z for v in x], [v.e for v in x]
        return V.(tb.W * xz, vec(PB.tile_bound(tb, reshape(xz, :, 1); backend = DEV_BACKEND, parts = P, E = reshape(xe, :, 1), cols)) .+ abs.(tb.W) * xe)
    end
    # One token's steps: the previous sublayer's output `o` joins each stream `s` times `2 sigmoid(injp[s])`; each
    # stream's RMS norm times its weight (`xn`); `down xn` over `S`, whose first `rank` values pass through SiLU (`act`)
    # and whose rest are the injection logits; `up act`; and the block input, the mean over the streams of `xn` times the
    # sigmoid of its gate. `routes` gives the route and parts of the two products.
    function reference(x, o, injp, routes)
        xs = [val(x[s * n + i]) + val(o[i]) * (val(2) * sigmoid_v(val(injp[s + 1]))) for s in 0:(S - 1) for i in 1:n]
        xn = similar(xs)
        for s in 0:(S - 1)
            seg = xs[(s * n + 1):((s + 1) * n)]
            scale = val(1) / sqrt(dot_v(seg, seg) / val(n) + val(eps))
            xn[(s * n + 1):((s + 1) * n)] = [seg[i] * scale * val(gamma[s * n + i]) for i in 1:n]
        end
        lo = rows_v(tbd, xn, routes.down...) .* Ref(val(1 / S))
        act = silu_v.(lo[1:rank])
        gate = rows_v(tbu, act, routes.up...)
        h = [sum_v([xn[s * n + i] * sigmoid_v(gate[s * n + i]) for s in 0:(S - 1)]) / val(S) for i in 1:n]
        return xs, h, lo[(rank + 1):end]
    end
    worst = Dict{Symbol, Float64}(:chunk => 0.0, :unfused => 0.0, :fused => 0.0)
    function check!(key, xs, h, inj, want)
        @test any(!iszero, xs) && any(!iszero, h) && any(!iszero, inj)
        for (got, w) in zip((xs, h, inj), want)
            r, ok = within(got, w)
            worst[key] = max(worst[key], r)
            @test ok
        end
        return nothing
    end
    decode = (down = (:cols, 2, 1), up = (:cols, 2, 1))
    for T in (1, 5, 16)
        x = randn(rng, Float32, C, T)
        o = randn(rng, Float32, n, T)
        injp = randn(rng, Float32, S, T)
        pre = st.pre
        copyto!(pre.x, 1, DevArray(vec(x)), 1, C * T)
        copyto!(pre.o, 1, DevArray(vec(o)), 1, n * T)
        copyto!(pre.buf.hc_inj, 1, DevArray(vec(injp)), 1, S * T)
        # The route of each product as `dflash_product!` records it; `matvec_cols!` (`:cols`) where it runs none.
        recs = Dict{Int, Tuple{Symbol, Int, Int}}()
        PB.with_product_hook((y, w, x, T, route, pair, ldy, yoff, parts) -> (recs[w.M] = (route, parts, T))) do
            A.hc_combine_core!(pre.x, pre.o, pre.buf, prev, T)
            A.hc_pre_core!(pre.x, pre.h, pre.buf, m.eps, mix, T, A.chunk_products(pre, T))
        end
        routes = (down = get(recs, mix.down.M, (:cols, 2, T)), up = get(recs, mix.up.M, (:cols, 2, T)))
        T == 16 && @info "routes of the junction's products at T = 16" routes
        xs, h = reshape(Array(view(pre.x, 1:(C * T))), C, T), reshape(Array(view(pre.h, 1:(n * T))), n, T)
        inj = reshape(Array(view(pre.buf.hc_inj, 1:(ninject * T))), ninject, T)
        for t in 1:T
            check!(:chunk, xs[:, t], h[:, t], inj[:, t], reference(x[:, t], o[:, t], injp[:, t], routes))
        end
        want = [reference(x[:, t], o[:, t], injp[:, t], decode) for t in 1:T]
        for t in 1:T, fused in (false, true)
            copyto!(st.x, 1, DevArray(x[:, t]), 1, C)
            copyto!(st.o, 1, DevArray(o[:, t]), 1, n)
            copyto!(st.buf.hc_inj, 1, DevArray(injp[:, t]), 1, S)
            if fused
                A.hc_pre_fused!(st.x, st.h, st.buf, m.eps, mix, prev, st.o)
            else
                A.hc_combine!(st, prev)
                A.hc_pre_core!(st.x, st.h, st.buf, m.eps, mix, 1, (y, w, v) -> A.matvec!(y, w, v, m.ids0))
            end
            check!(fused ? :fused : :unfused, Array(view(st.x, 1:C)), Array(view(st.h, 1:n)), Array(view(st.buf.hc_inj, 1:ninject)), want[t])
        end
    end
    @info "largest error / bound: chunk_junction!'s hyper-connection steps, the decode ones unfused and fused" worst[:chunk] worst[:unfused] worst[:fused]
    release!(st)
    release!(m)
end

@testitem "CUDA's one-column Q4_K schedules for wide products: matvec_cols! and matvec! at each schedule's first row count, and one more, within their derived bounds" setup = [Dev, Qwen4Random, ProductBound, ChunkPaths] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, Random
    A = AnviLLM
    PB = ProductBound
    rng = Xoshiro(29)
    fmt = A.Q4KFormat()
    # 20 chunks per row: more than `FETCH_ALL_MAX`, so `mv_id!` fetches each chunk as it multiplies it, as at K = 3072.
    K = 1280
    # The first row count at which each schedule starts, found from the schedules themselves (they depend on the
    # device's multiprocessor count).
    first_M(f) = findfirst(f, 1:65536)
    cases = (
        cols_wg32 = first_M(M -> A.cols_schedule(fmt, K, M, 1, DEV_BACKEND).WG == 32),
        cols_r4 = first_M(M -> A.cols_schedule(fmt, K, M, 1, DEV_BACKEND).R == 4),
        mv_r4 = first_M(M -> A.mv_schedule(fmt, K, M, 1, DEV_BACKEND).R == 4),
    )
    @test all(!isnothing, cases)
    worst = Dict{Symbol, Float64}()
    for (name, M0) in pairs(cases), M in (M0, M0 + 1)
        w = random_weight(Qwen4Random.fill_block!, DevArray, fmt, K, M, rng)
        x = randn(rng, Float32, K)
        X = Float64.(reshape(x, K, 1))
        y = DevArray(fill(NaN32, M))
        sched = if name === :mv_r4
            A.matvec!(y, w, DevArray(x), DevArray(Int32[0]))
            A.mv_schedule(fmt, K, M, 1, DEV_BACKEND)
        else
            A.matvec_cols!(y, w, DevArray(x), 1)
            A.cols_schedule(fmt, K, M, 1, DEV_BACKEND)
        end
        got = Array(y)
        # Every row is stored; the first and the last rows (the last workgroup's, past which rows are computed and not
        # stored) are checked against the Float64 product.
        @test !any(isnan, got)
        rows = vcat(1:64, (M - 127):M)
        tb = PB.weight_tables(w; rows)
        bound = name === :mv_r4 ? PB.gather_bound(tb, sched, X) : PB.cols_bound(tb, sched, X)
        r = maximum(abs.(Float64.(got[rows]) .- tb.W * X) ./ bound)
        worst[name] = max(get(worst, name, 0.0), r)
        @test r <= 1
    end
    @info "row counts and largest error / bound" cases worst
end

@testitem "CUDA's tensor-core tile product: m16n8k16's fragments exact and its sums within γ_17(2^-23), rounded toward zero; matmul! exact where the arithmetic is and within tile_bound of the Float64 product" setup = [Dev, Qwen4Random, ProductBound, ChunkPaths] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, CUDA, Random
    A = AnviLLM
    PB = ProductBound
    # A constant: the kernel below calls into it.
    const ext = Base.get_extension(A, :AnviLLMCUDAExt)
    @test A.has_chunk_matmul(DEV_BACKEND) && !A.has_mma_tile(DEV_BACKEND)
    rng = Xoshiro(47)

    # One m16n8k16 per warp `w`, its operands placed by `mma16816`'s fragment map: `a` 16 × 16 row-major, `b` 16 × 8
    # (`b[16n + k + 1]`), `c` and `d` 16 × 8 (`d[16n + r + 1]`).
    h2(lo, hi) = UInt32(reinterpret(UInt16, lo)) | (UInt32(reinterpret(UInt16, hi)) << 16)
    function tile_kernel!(d, a, b, c)
        w = blockIdx().x - 1
        g, t = divrem(threadIdx().x - 1, 4)
        av(r, k) = a[256w + 16r + k + 1]
        bv(k, n) = b[128w + 16n + k + 1]
        cv(r, n) = c[128w + 16n + r + 1]
        o = ext.mma16816(
            h2(av(g, 2t), av(g, 2t + 1)), h2(av(g + 8, 2t), av(g + 8, 2t + 1)), h2(av(g, 2t + 8), av(g, 2t + 9)), h2(av(g + 8, 2t + 8), av(g + 8, 2t + 9)),
            h2(bv(2t, g), bv(2t + 1, g)), h2(bv(2t + 8, g), bv(2t + 9, g)), (cv(g, 2t), cv(g, 2t + 1), cv(g + 8, 2t), cv(g + 8, 2t + 1)),
        )
        d[128w + 16(2t) + g + 1] = o[1]
        d[128w + 16(2t + 1) + g + 1] = o[2]
        d[128w + 16(2t) + g + 9] = o[3]
        d[128w + 16(2t + 1) + g + 9] = o[4]
        return nothing
    end
    function tiles(a, b, c)
        d = CUDA.fill(NaN32, length(c))
        @cuda threads = 32 blocks = length(c) ÷ 128 tile_kernel!(d, CuArray(a), CuArray(b), CuArray(c))
        return Array(d)
    end
    exact(a, b, c) = [c[128w + 16n + r + 1] + sum(Float64(a[256w + 16r + k + 1]) * b[128w + 16n + k + 1] for k in 0:15) for r in 0:15, n in 0:7, w in 0:(length(c) ÷ 128 - 1)]
    mags(a, b, c) = [abs(c[128w + 16n + r + 1]) + sum(abs(Float64(a[256w + 16r + k + 1]) * b[128w + 16n + k + 1]) for k in 0:15) for r in 0:15, n in 0:7, w in 0:(length(c) ÷ 128 - 1)]

    # Every entry of A, of B and of C a different integer, and every sum exact in Float32: a misplaced entry changes
    # the result.
    a, b, c = Float16.(shuffle(rng, -128:127)), Float16.(shuffle(rng, -64:63)), Float32.(shuffle(rng, -1000:1000)[1:128])
    @test vec(tiles(a, b, c)) == vec(exact(a, b, c))

    # The sums are not rounded to nearest but toward zero, so the unit of their bound is u = 2^-23: C = 1 plus one
    # product 1 + 3·2^-25 gives 1 (to nearest, 1 + 2^-23), and 1 - 3·2^-25 gives 1 - 2^-24 (to nearest, 1 - 2^-23).
    # Random tiles are within γ_17(u) (|A||B| + |C|) of the exact sums.
    nw = 1024
    a = Float16.(randn(rng, 256nw) .* exp2.(rand(rng, -6:6, 256nw)))
    b = Float16.(randn(rng, 128nw) .* exp2.(rand(rng, -6:6, 128nw)))
    c = Float32.(randn(rng, 128nw) .* exp2.(rand(rng, -8:8, 128nw)))
    u = 2.0^-23
    err = abs.(vec(tiles(a, b, c)) .- vec(exact(a, b, c)))
    @test all(err .<= 17u / (1 - 17u) .* vec(mags(a, b, c)))
    function one_plus(p, q)
        a, b = zeros(Float16, 256), zeros(Float16, 128)
        a[1], b[1] = p, q
        return first(tiles(a, b, ones(Float32, 128)))
    end
    @test one_plus(Float16(2.0^-12), Float16(3 * 2.0^-13)) == 1
    @test one_plus(Float16(-2.0^-12), Float16(3 * 2.0^-13)) == 1 - 2.0^-24

    # `matmul!` of Q8_0 rows of quants |q| <= 3 at scale 2^-6 with activations n / 16 (|n| < 2^10): both exact in one
    # Float16 part, and every product and partial sum a multiple of 2^-10 below 2^12 for K <= 1024, exact in Float32 in
    # any order and under any rounding; so the product is the exact one bit for bit. The column counts take every tile
    # shape `tc_shape` gives (8, 16, 32, 64 and 128 tokens, a partial last tile), K = 1024 at more than SHORT_MAX columns a
    # split K, K = 96 and 160 a last pass shorter than the others, and M = 37 a partial row tile; `y` is strided, and the
    # values between its columns stay as they were.
    function q8(q)
        K, M = size(q)
        raw = UInt8[]
        for r in 1:M, b in 0:(K ÷ 32 - 1)
            append!(raw, reinterpret(UInt8, [Float16(1 / 64)]), reinterpret(UInt8, q[(32b + 1):(32b + 32), r]))
        end
        return DevArray(raw), Float64.(permutedims(q)) ./ 64
    end
    splits = Set{Int}()
    for (K, M) in ((256, 64), (1024, 37), (96, 64), (160, 37)), T in (1, 5, 9, 16, 17, 40, 70, 150), parts in (1, 2)
        w, Wd = q8(rand(rng, Int8(-3):Int8(3), K, M))
        x = Float32.(rand(rng, -1023:1023, K * T)) ./ 16
        ldy, yoff = M + 5, 3
        y = DevArray(fill(NaN32, T * ldy + yoff))
        A.matmul!(y, w, DevArray(x), Q8_0Format(), K, M; parts, ldy, yoff)
        yh = Array(y)
        cols = [((t - 1) * ldy + yoff + 1):((t - 1) * ldy + yoff + M) for t in 1:T]
        @test reduce(hcat, (yh[r] for r in cols)) == Wd * reshape(Float64.(x), K, T)
        written = falses(length(yh))
        foreach(r -> written[r] .= true, cols)
        @test all(isnan, yh[.!written])
        push!(splits, last(ext.tc_shape(A.mm_packed_length(Q8_0Format(), K, parts), M, T, parts, A.multiprocessor_count(DEV_BACKEND))))
    end
    @test maximum(splits) > 1
    # The packed activations must start on a 16-byte boundary.
    xp = DevArray(zeros(Float16, A.matmul_scratch_length(Q8_0Format(), 256, 17) + 1))
    @test_throws "16-byte boundary" A.matmul!(devzeros(Float32, 64 * 17), q8(rand(rng, Int8(-3):Int8(3), 256, 64))[1], devzeros(Float32, 256 * 17), Q8_0Format(), 256, 64; packed = view(xp, 2:length(xp)))

    # Random Q4_K and Q6_K weights and activations: within `tile_bound` (`product_bound` of `:tile`) of the Float64
    # product, at 16 columns and at 40 (a split K), with one and two parts.
    worst = Ref(0.0)
    for fmt in (A.Q4KFormat(), A.Q6KFormat()), T in (16, 40), parts in (1, 2)
        K, M = 3072, 300
        w = random_weight(Qwen4Random.fill_block!, DevArray, fmt, K, M, rng)
        tb = PB.weight_tables(w)
        x = randn(rng, Float32, K * T)
        X = Float64.(reshape(x, K, T))
        y = DevArray(fill(NaN32, M * T))
        A.matmul!(y, w.data, DevArray(x), fmt, K, M; parts)
        e = abs.(reshape(Float64.(Array(y)), M, T) .- tb.W * X) ./ PB.product_bound(:tile, tb, nothing, DEV_BACKEND, X; parts)
        @test all(<=(1), e)
        worst[] = max(worst[], maximum(e))
    end
    @test worst[] >= 0.001
    @info "largest error / tile_bound" worst[]
end

@testitem "the int8 tile product on the host: its arithmetic in the kernel's order is within int8_arith of the product of the rounded activations and within int8_bound of the Float64 product" setup = [Qwen4Random, ProductBound, ChunkPaths] begin
    using AnviLLM, Random
    A = AnviLLM
    PB = ProductBound
    ratio(err, bound) = maximum(((e, b),) -> iszero(e) ? 0.0 : e / b, zip(err, bound))
    # The largest error over bound of the emulated product of activations within `E` of `x`: against the product of
    # the rounded activations (`int8_arith`) and against that of `x` (`int8_bound`).
    function ratios(tb, x; splits = 1, E = zeros(size(x)))
        y, xt = PB.int8_emulate(tb, x .+ Float32.(E .* (2 .* rand(Xoshiro(73), size(x)...) .- 1) ./ 2); splits)
        X = Float64.(x)
        return ratio(abs.(y .- tb.W * xt), PB.int8_arith(tb, X; splits, E)), ratio(abs.(y .- tb.W * X), PB.int8_bound(tb, X; splits, E))
    end

    # Random weights of each format and activations whose blocks' largest magnitudes range over 2^-8 to 2^8, with a block
    # of zeros and one below `127 floatmin` (rounded to zeros): every split of the passes, a `K` of one pass and of 24,
    # and for Q8_0 a last pass of 3 blocks and of 1; the activations themselves and others within `E` of them.
    rng = Xoshiro(53)
    worst = Dict{Symbol, NTuple{2, Float64}}()
    for (fmt, Ks) in ((A.Q4KFormat(), (3072, 256)), (A.Q6KFormat(), (3072, 256)), (Q8_0Format(), (3072, 96, 160))), K in Ks, splits in (1, 2, 4, 8)
        tb = PB.weight_tables(random_weight(Qwen4Random.fill_block!, identity, fmt, K, 12, rng))
        x = randn(rng, Float32, K, 6) .* repeat(Float32.(exp2.(rand(rng, -8:8, K ÷ 32, 6))); inner = (32, 1))
        x[1:32, 1] .= 0
        x[33:64, 1] .*= 1.0f-38 / maximum(abs, view(x, 33:64, 1))
        ra, rt = ratios(tb, x; splits)
        @test ra <= 1 && rt <= 1
        key = nameof(typeof(fmt))
        worst[key] = max.(get(worst, key, (0.0, 0.0)), (ra, rt))
        @test all(<=(1), ratios(tb, x; splits, E = 0.01 .* abs.(x) .+ 1.0e-3))
    end
    @info "largest error / bound (int8_arith, int8_bound) on random inputs" worst
    @test all(r -> r[1] >= 0.1 && r[2] >= 0.15, values(worst))

    # Q8_0 rows from their blocks' scales `d` (blocks × M) and quants `q` (K × M).
    function q8_weight(d, q)
        K, M = size(q)
        raw = UInt8[]
        for r in 1:M, b in 0:(K ÷ 32 - 1)
            append!(raw, reinterpret(UInt8, [Float16(d[b + 1, r])]), reinterpret(UInt8, Int8.(q[(32b + 1):(32b + 32), r])))
        end
        return A.QWeight(raw, Q8_0Format(), K, M)
    end
    # One Q4_K row of 256 values: every sub-block with scale `sc` and minimum `m` (6 bits each), every quant `q` (4 bits).
    function q4k_weight(d, dmin, sc, m, q)
        raw = zeros(UInt8, 144)
        raw[1:2] .= reinterpret(UInt8, [Float16(d)])
        raw[3:4] .= reinterpret(UInt8, [Float16(dmin)])
        raw[5:8] .= (sc & 0x3f) | ((sc >> 4) << 6)
        raw[9:12] .= (m & 0x3f) | ((m >> 4) << 6)
        raw[13:16] .= (sc & 0x0f) | ((m & 0x0f) << 4)
        raw[17:144] .= q | (q << 4)
        return A.QWeight(collect(reinterpret(UInt32, raw)), A.Q4KFormat(), 256, 1)
    end
    # Activations of one sign in the first block of 256, their significands just above 1, where a rounding is nearly
    # u32 of its value.
    function first_block(rng, T)
        x = zeros(Float32, 256, T)
        x[1:32, :] .= (1 .+ rand(rng, Float32, 32, T) ./ 64) .* exp2.(rand(rng, -4:4, 1, T))
        return x
    end

    # Inputs on which roundings add up to nearly what the bound counts, so that a bound that counts one fewer, or an
    # order of operations with one more, shows: the arithmetic's error reaches most of `int8_arith`.
    # Q8_0, two blocks that cancel: one quant 64 at scale 1 + 3/1024 and one -64 at 1 + 5/1024, their activations in the
    # scales' inverse ratio. The blocks are in one pass (K = 64) and in two (K = 160, blocks 0 and 4).
    for (K, b2, seed) in ((64, 1, 59), (160, 4, 61))
        d, q = ones(Float16, K ÷ 32, 1), zeros(Int8, K, 1)
        d[1], d[b2 + 1] = 1 + 3 / 1024, 1 + 5 / 1024
        q[1], q[32b2 + 1] = 64, -64
        x = zeros(Float32, K, 8192)
        x[1, :] .= (1 .+ rand(Xoshiro(seed), Float32, 8192) ./ 16) .* exp2.(rand(Xoshiro(seed + 1), -4:4, 8192))
        x[32b2 + 1, :] .= Float32.(Float64.(x[1, :]) .* Float64(d[1]) ./ Float64(d[b2 + 1]))
        ra, rt = ratios(PB.weight_tables(q8_weight(d, q)), x)
        @test 0.85 <= ra <= 1 && rt <= 1
    end
    # Q4_K with every quant zero: a weight is its minimum's term alone, the pack's rounding of `sx` and one `fma`.
    ra, rt = ratios(PB.weight_tables(q4k_weight(1 + 3 / 1024, 1 + 7 / 1024, 0x01, 0x25, 0x00)), first_block(Xoshiro(67), 2048))
    @test 0.85 <= ra <= 1 && rt <= 1
    # Q4_K whose weights are zero, `d sc q = dmin m` with scale 1, quant 15 and minimum 15: the scale's term and the
    # minimum's cancel, so the roundings are of terms far larger than `|W|`.
    tb = PB.weight_tables(q4k_weight(1 + 3 / 1024, 1 + 3 / 1024, 0x01, 0x0f, 0x0f))
    @test all(iszero, tb.W)
    ra, rt = ratios(tb, first_block(Xoshiro(71), 2048))
    @test 0.5 <= ra <= 1 && rt <= 1

    # Each format's largest integer sum of a scale group, 127 times the largest sum of its quants' magnitudes: Q8_0
    # 32 · 128 · 127, Q4_K 32 · 15 · 127, Q6_K 16 · 32 · 127.
    q6 = zeros(UInt8, 210)
    q6[193:208] .= 8
    q6[209:210] .= reinterpret(UInt8, [Float16(0.0003)])
    for (w, K, S) in (
            (q8_weight(fill(Float16(0.0006), 1, 1), fill(Int8(-128), 32, 1)), 32, 520192), (q4k_weight(0.0013, 0.0016, 0x08, 0x3c, 0x0f), 256, 60960),
            (A.QWeight(q6, A.Q6KFormat(), 256, 1), 256, 65024),
        )
        tb = PB.weight_tables(w)
        _, _, q, G = PB.int8_factors(tb)
        @test 127 * abs(sum(view(q, 1, 1:G))) == S
        @test all(<=(1), ratios(tb, fill(3.0f0, K, 2)))
    end
end

# Weights and activations whose int8 product is exact in `Float32`.
@testmodule Int8Cases begin
    export exact_block!, exact_acts
    using AnviLLM, Random

    put16!(bytes, o, v) = bytes[(o + 1):(o + 2)] .= reinterpret(UInt8, [Float16(v)])
    # A block at `bytes[o + 1]` whose scales are powers of two and whose factors are small: Q8_0 with quants in -3:3 at
    # d = 2^-6; Q4_K with d = dmin = 2^-6, every scale 2 and every minimum 3; Q6_K with d = 2^-6 and every scale 2. With
    # `quants`, every byte of the block's quants is that byte.
    function exact_block!(::Q8_0Format, bytes, o, rng; quants = nothing)
        bytes[(o + 3):(o + 34)] .= isnothing(quants) ? reinterpret(UInt8, rand(rng, Int8(-3):Int8(3), 32)) : quants
        return put16!(bytes, o, 2.0^-6)
    end
    function exact_block!(::AnviLLM.Q4KFormat, bytes, o, rng; quants = nothing)
        put16!(bytes, o, 2.0^-6)
        put16!(bytes, o + 2, 2.0^-6)
        bytes[(o + 5):(o + 8)] .= 2
        bytes[(o + 9):(o + 12)] .= 3
        bytes[(o + 13):(o + 16)] .= 0x32
        return bytes[(o + 17):(o + 144)] .= isnothing(quants) ? rand(rng, UInt8, 128) : quants
    end
    function exact_block!(::AnviLLM.Q6KFormat, bytes, o, rng; quants = nothing)
        bytes[(o + 1):(o + 192)] .= isnothing(quants) ? rand(rng, UInt8, 192) : quants
        bytes[(o + 193):(o + 208)] .= 2
        return put16!(bytes, o + 208, 2.0^-6)
    end

    # `K × T` activations n / 16 with |n| <= 127, each block of 32 holding a ±127 / 16: its scale is 1 / 16 and its
    # quants are the n.
    function exact_acts(rng, K, T)
        n = rand(rng, -127:127, K, T)
        for t in 1:T, b in 0:(K ÷ 32 - 1)
            n[32b + rand(rng, 1:32), t] = rand(rng, (-127, 127))
        end
        return Float32.(n) ./ 16
    end
end

@testitem "the int8 tile product on the host: int8_word orders a pass for the tile multiply's lanes, and the lanes' stores put a tile's quants and scale factors at their packed places, zeros past the matrix" setup = [Qwen4Random, ProductBound, ChunkPaths] begin
    using AnviLLM, Random
    A = AnviLLM
    PB = ProductBound
    # Position `32h + 16a + 4t + j` of a pair of blocks is byte `16t + 8h + 4a + j`: the 16 bytes at `16t` are the words
    # lane `t` of a quarter warp takes (`mma_s8_k32`: blocks `h`, halves `a`).
    @test sort([4 * A.int8_word(b, wi) + j for b in 0:3, wi in 0:7, j in 0:3][:]) == 0:127
    @test all(4 * A.int8_word(2m + h, 4a + t) + j == 64m + 16t + 8h + 4a + j for m in 0:1, h in 0:1, a in 0:1, t in 0:3, j in 0:3)

    # The rows of a tile of 64 from row 0 as the 128 lanes of the kernel write them for pass `p`, over memory that
    # holds other values.
    function tile_rows(w, p; TM = 64, WG = 128, rpad = 192, spad = 48)
        (; fmt, K, M) = w
        pq, ps = fill(0xffffffff, TM * rpad ÷ 4), fill(NaN32, TM * spad ÷ 4)
        GC.@preserve pq ps begin
            lq, ls = reinterpret(Core.LLVMPtr{UInt32, 0}, pointer(pq)), reinterpret(Core.LLVMPtr{Float32, 0}, pointer(ps))
            for li in 1:WG, (jj, load) in enumerate(A.int8_loads(fmt, w.data, p, li, 0, M, Val(K), Val(TM), Val(WG)))
                A.chunk_store_q!(fmt, lq, ls, load, li - 1 + (jj - 1) * WG, rpad, spad)
            end
        end
        return reinterpret(Int8, pq), ps
    end
    # `fill_block!`'s blocks with every scale and minimum random, so that a factor stored at another's place shows.
    function varied!(fmt, bytes, o, rng)
        Qwen4Random.fill_block!(fmt, bytes, o, rng)
        fmt isa A.Q4KFormat && rand!(rng, view(bytes, (o + 5):(o + 16)))
        fmt isa A.Q6KFormat && rand!(rng, view(bytes, (o + 193):(o + 208)))
        fmt isa Q8_0Format && (bytes[(o + 1):(o + 2)] .= reinterpret(UInt8, [Float16(rand(rng, 1:1000) / 2^16)]))
        return nothing
    end
    rng = Xoshiro(79)
    # 37 rows (a partial tile); Q8_0's K = 160 has a last pass of one block.
    for (fmt, K) in ((A.Q4KFormat(), 512), (A.Q6KFormat(), 512), (Q8_0Format(), 160))
        M = 37
        w = random_weight(varied!, identity, fmt, K, M, rng)
        α, β, q, _ = PB.int8_factors(PB.weight_tables(w))
        for p in 0:(cld(K, 128) - 1)
            bytes, scales = tile_rows(w, p)
            live(rr, kk) = rr < M && kk < K
            @test all(bytes[192rr + 4 * A.int8_word(b, k ÷ 4) + k % 4 + 1] == (live(rr, 128p + 32b + k) ? q[rr + 1, 128p + 32b + k + 1] : 0) for rr in 0:63, b in 0:3, k in 0:31)
            # Per block two factors: Q4_K's and Q8_0's (α, β), Q6_K's α of each group of 16.
            second(rr, kk) = fmt isa A.Q6KFormat ? α[rr + 1, kk + 17] : β[rr + 1, kk + 1]
            @test all(Tuple(scales[12rr + 2b .+ (1:2)]) == (live(rr, 128p + 32b) ? (α[rr + 1, 128p + 32b + 1], second(rr, 128p + 32b)) : (0, 0)) for rr in 0:63, b in 0:3)
        end
    end

    # A host array has no int8 product, and the int8 product takes one part.
    w, y, x = zeros(UInt8, 34 * 64), zeros(Float32, 64), zeros(Float32, 32)
    @test !A.has_int8_route(A.get_backend(y)) && A.int8_shape(A.get_backend(y), 64, 1)
    @test_throws "has no int8 product" A.matmul!(y, w, x, Q8_0Format(), 32, 64; int8 = true, parts = 1)
    @test_throws "the int8 product takes its activations as one part of 8 bits, not parts = 2" A.matmul!(y, w, x, Q8_0Format(), 32, 64; int8 = true)
end

@testitem "CUDA's int8 tile product: the s8 tile multiplies' fragments are exact, and int8_shape and tc8_split follow the measured rules" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, CUDA, Random
    A = AnviLLM
    # A constant: the kernel below calls into it.
    const ext = Base.get_extension(A, :AnviLLMCUDAExt)
    rng = Xoshiro(81)

    # One tile multiply of a warp, its operands placed by `mma_s8_k32`'s and `mma_s8_k16`'s fragment maps: `a` 16 × KK,
    # `b` KK × 8, `c` and `d` 16 × 8. SWAP exchanges `a1` with `a2` and `b0` with `b1`.
    function tile_kernel!(d, a, b, c, ::Val{KK}, ::Val{SWAP}) where {KK, SWAP}
        g, t = divrem(Int(threadIdx().x) - 1, 4)
        ar(r, k) = ext.bytes4(a[r + 1, k + 1], a[r + 1, k + 2], a[r + 1, k + 3], a[r + 1, k + 4])
        bc(n, k) = ext.bytes4(b[k + 1, n + 1], b[k + 2, n + 1], b[k + 3, n + 1], b[k + 4, n + 1])
        cv = (c[g + 1, 2t + 1], c[g + 1, 2t + 2], c[g + 9, 2t + 1], c[g + 9, 2t + 2])
        o = if KK == 16
            ext.mma_s8_k16(ar(g, 4t), ar(g + 8, 4t), bc(g, 4t), cv)
        elseif SWAP
            ext.mma_s8_k32(ar(g, 4t), ar(g, 16 + 4t), ar(g + 8, 4t), ar(g + 8, 16 + 4t), bc(g, 16 + 4t), bc(g, 4t), cv)
        else
            ext.mma_s8_k32(ar(g, 4t), ar(g + 8, 4t), ar(g, 16 + 4t), ar(g + 8, 16 + 4t), bc(g, 4t), bc(g, 16 + 4t), cv)
        end
        d[g + 1, 2t + 1], d[g + 1, 2t + 2], d[g + 9, 2t + 1], d[g + 9, 2t + 2] = o
        return nothing
    end
    function tile(a, b, c; swap = false)
        d = CUDA.zeros(Int32, 16, 8)
        @cuda threads = 32 tile_kernel!(d, CuArray(a), CuArray(b), CuArray(c), Val(size(a, 2)), Val(swap))
        return Array(d)
    end
    # Every byte value once in B, and in 8 rows of A at a time, and every C different: a misplaced entry changes the
    # result, as the exchanged fragments do.
    bytes() = Int8.(shuffle(rng, -128:127))
    c = Int32.(reshape(shuffle(rng, 1:128) .* 1000, 16, 8))
    b = reshape(bytes(), 32, 8)
    for rows in (1:8, 9:16)
        a = zeros(Int8, 16, 32)
        a[rows, :] = reshape(bytes(), 8, 32)
        @test tile(a, b, c) == Int.(a) * Int.(b) .+ c
        @test tile(a, b, c; swap = true) != Int.(a) * Int.(b) .+ c
    end
    a, b = reshape(bytes(), 16, 16), reshape(bytes()[1:128], 16, 8)
    @test tile(a, b, c) == Int.(a) * Int.(b) .+ c
    # The sums start from the bias and convert by a `Float32` subtraction: exact at the largest sum of a scale group.
    a, b = fill(Int8(-128), 16, 32), fill(Int8(127), 32, 8)
    @test all(==(-520192.0f0), ext.tc8_float.(tile(a, b, fill(ext.TC8_BIAS, 16, 8))))
    @test all(==(520192.0f0), ext.tc8_float.(tile(a, .-b, fill(ext.TC8_BIAS, 16, 8))))

    # The int8 product is taken from 128 columns, more than 256 rows and 16 blocks of 64 rows by 128 columns.
    shape(M, T) = A.int8_shape(DEV_BACKEND, M, T)
    @test !shape(4096, 127) && shape(4096, 128)
    @test !shape(256, 512) && shape(257, 512)
    @test !shape(960, 128) && shape(961, 128)
    @test !shape(512, 128) && shape(512, 129)
    # The passes are split in 2 and again in 4 while the blocks are fewer than the 46 multiprocessors or a block has
    # more than 48 passes, to no fewer than 3 passes; not at all at SHORT_MAX columns or fewer.
    split(K, M, T) = ext.tc8_split(K, M, T, 46)
    @test split(3072, 64, A.SHORT_MAX) == 1 && split(3072, 64, A.SHORT_MAX + 1) == 4
    @test split(3072, 46 * 64, 128) == 1 && split(3072, 45 * 64, 128) == 2
    @test split(3072, 23 * 64, 128) == 2 && split(3072, 22 * 64, 128) == 4
    @test split(48 * 128, 3072, 512) == 1 && split(49 * 128, 3072, 512) == 2 && split(12288, 3072, 512) == 2
    @test split(6 * 128, 64, 128) == 2 && split(5 * 128, 64, 128) == 1 && split(12 * 128, 64, 128) == 4 && split(11 * 128, 64, 128) == 2
end

@testitem "CUDA's int8 tile product: matmul!(…; int8 = true) is the Float64 product bit for bit where its arithmetic is exact, whatever its shared memory held" setup = [Dev, ProductBound, ChunkPaths, Int8Cases] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, CUDA, Random
    A = AnviLLM
    PB = ProductBound
    ext = Base.get_extension(A, :AnviLLMCUDAExt)
    rng = Xoshiro(83)
    Q4, Q6, Q8 = A.Q4KFormat(), A.Q6KFormat(), Q8_0Format()
    @test A.has_int8_route(DEV_BACKEND) && all(fmt -> A.has_int8_matmul(fmt, DEV_BACKEND), (Q4, Q6, Q8)) && !A.has_int8_matmul(A.BF16Format(), DEV_BACKEND)

    # The int8 product of the columns of `x` into a strided `y` that holds NaN: its columns, and whether the values
    # between them are still NaN.
    function product(w, x)
        (K, T), M = size(x), w.M
        ldy, yoff = M + 5, 3
        y = DevArray(fill(NaN32, T * ldy + yoff))
        A.matmul!(y, w.data, DevArray(vec(x)), w.fmt, K, M; parts = 1, int8 = true, ldy, yoff)
        yh = Array(y)
        cols = [((t - 1) * ldy + yoff + 1):((t - 1) * ldy + yoff + M) for t in 1:T]
        written = falses(length(yh))
        foreach(r -> written[r] .= true, cols)
        return reduce(hcat, (yh[r] for r in cols)), all(isnan, yh[.!written])
    end

    # `exact_block!`'s weights and `exact_acts`' activations: every integer sum scaled by a power of two, and every
    # term and partial sum a multiple of 2^-10 below 2^13 for K <= 1024, so exact in `Float32`. The column counts take
    # one and two blocks of 128 tokens and partial ones, K = 1024 at more than SHORT_MAX columns a split K, Q8_0's
    # K = 96 and 160 a last pass of 3 blocks and of 1, and M = 37 a partial row tile.
    splits = Set{Int}()
    for (fmt, K, M) in ((Q8, 256, 64), (Q8, 1024, 37), (Q8, 96, 64), (Q8, 160, 37), (Q4, 256, 64), (Q4, 1024, 37), (Q6, 256, 37), (Q6, 1024, 64)), T in (1, 5, 9, 16, 17, 40, 70, 150)
        w = random_weight(exact_block!, DevArray, fmt, K, M, rng)
        x = exact_acts(rng, K, T)
        y, rest = product(w, x)
        @test y == PB.weight_tables(w).W * x
        @test rest
        push!(splits, ext.tc8_split(A.mm_packed_length(fmt, K, 1), M, T, A.multiprocessor_count(DEV_BACKEND)))
    end
    @test splits == Set((1, 2))

    # A block of zeros, and one whose scale is below `floatmin` and so is rounded to zeros, add nothing. Column 4 holds
    # nothing but a block whose scale, 6.25e-39, is below `floatmin` with a finite inverse: its quants would be whole
    # and its products subnormal, and the column of the product is zeros.
    for fmt in (Q4, Q6, Q8)
        w = random_weight(exact_block!, DevArray, fmt, 256, 64, rng)
        x = exact_acts(rng, 256, 17)
        x[33:64, 2] .= 0
        x[65:96, 3] .*= 1.0f-38
        X = Float64.(x)
        x[:, 4] .= 0
        x[97:128, 4] .= view(x, 97:128, 5) .* 1.0f-37
        X[65:96, 3] .= 0
        X[:, 4] .= 0
        @test first(product(w, x)) == PB.weight_tables(w).W * X
    end

    # Each format's largest integer sum of a scale group: every quant at its largest magnitude (Q8_0 -128, Q4_K 15,
    # Q6_K 0 - 32) and every activation's at 127.
    for (fmt, K, quants, S) in ((Q8, 32, 0x80, 520192), (Q4, 256, 0xff, 60960), (Q6, 256, 0x00, 65024))
        w = random_weight((f, bytes, o, r) -> exact_block!(f, bytes, o, r; quants), DevArray, fmt, K, 5, rng)
        tb = PB.weight_tables(w)
        _, _, q, G = PB.int8_factors(tb)
        @test 127 * abs(sum(view(q, 1, 1:G))) == S
        @test first(product(w, fill(127.0f0 / 16, K, 17))) == tb.W * fill(127 / 16, K, 17)
    end

    # The product after a kernel that leaves all bits set in every word of its shared memory (as `Float32`, NaN): with
    # one block in a pass of four and a partial row tile, what is stored past K and past the matrix replaces it.
    function dirty_kernel!(out)
        s = CuStaticSharedArray(UInt32, 3840)
        i = threadIdx().x
        while i <= 3840
            s[i] = 0xffffffff
            i += blockDim().x
        end
        sync_threads()
        out[blockIdx().x] = s[3841 - threadIdx().x]
        return nothing
    end
    w = random_weight(exact_block!, DevArray, Q8, 32, 37, rng)
    x = exact_acts(rng, 32, 17)
    out = CUDA.zeros(UInt32, 1024)
    @cuda threads = 128 blocks = 1024 dirty_kernel!(out)
    y, rest = product(w, x)
    @test all(==(0xffffffff), Array(out)) && y == PB.weight_tables(w).W * x && rest

    # The int8 product takes one part, and its packed activations on a 16-byte boundary.
    w = random_weight(exact_block!, DevArray, Q8, 256, 64, rng)
    y, x = devzeros(Float32, 64 * 17), devzeros(Float32, 256 * 17)
    @test_throws "the int8 product takes its activations as one part of 8 bits, not parts = 2" A.matmul!(y, w.data, x, Q8, 256, 64; int8 = true)
    xp = DevArray(zeros(Float16, A.matmul_scratch_length(Q8, 256, 17; parts = 1) + 1))
    @test_throws "16-byte boundary" A.matmul!(y, w.data, x, Q8, 256, 64; parts = 1, int8 = true, packed = view(xp, 2:length(xp)))

    # A recording cannot hold the scratch of a split K: more than SHORT_MAX columns of 24 passes in one block, as the
    # int8 product and as the `Float16` one.
    w = random_weight(exact_block!, DevArray, Q8, 3072, 64, rng)
    y, x = devzeros(Float32, 64 * 17), devzeros(Float32, 3072 * 17)
    xp = devzeros(Float16, A.matmul_scratch_length(Q8, 3072, 17; parts = 1))
    refusal = "a product of 17 columns splits K and allocates its scratch per product, which a recording cannot hold"
    @test_throws refusal CUDA.capture(() -> A.matmul!(y, w.data, x, Q8, 3072, 64; parts = 1, int8 = true, packed = xp))
    @test_throws refusal CUDA.capture(() -> A.matmul!(y, w.data, x, Q8, 3072, 64; parts = 1, packed = xp))
end

@testitem "CUDA's int8 tile product: matmul!(…; int8 = true) is within int8_bound of the Float64 product, gated activations included; a NaN activation stays in its column; a BF16 weight takes the Float16 product" setup = [Dev, Qwen4Random, ProductBound, ChunkPaths] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, CUDA, Random
    A = AnviLLM
    PB = ProductBound
    rng = Xoshiro(89)
    formats = (A.Q4KFormat(), A.Q6KFormat(), Q8_0Format())
    function product(w, x; int8 = true, pair = nothing)
        y = DevArray(fill(NaN32, w.M * size(x, 2)))
        A.matmul!(y, w.data, DevArray(vec(x)), w.fmt, w.K, w.M; parts = 1, int8, pair)
        return reshape(Float64.(Array(y)), w.M, :)
    end

    # Random weights, and activations whose blocks' largest magnitudes range over 2^-8 to 2^8, with a block of zeros and
    # one below `127 floatmin`: within `int8_bound` (`product_bound` of `:tile8`) at 40 columns and at 150, and at
    # least 0.1 of it somewhere, so that a bound far above the error fails.
    K, M = 3072, 300
    worst = Dict{Symbol, Float64}()
    for fmt in formats, T in (40, 150)
        w = random_weight(Qwen4Random.fill_block!, DevArray, fmt, K, M, rng)
        tb = PB.weight_tables(w)
        x = randn(rng, Float32, K, T) .* repeat(Float32.(exp2.(rand(rng, -8:8, K ÷ 32, T))); inner = (32, 1))
        x[1:32, 1] .= 0
        x[33:64, 1] .*= 1.0f-38 / maximum(abs, view(x, 33:64, 1))
        X = Float64.(x)
        e = abs.(product(w, x) .- tb.W * X) ./ PB.product_bound(:tile8, tb, nothing, DEV_BACKEND, X; parts = 1)
        @test all(<=(1), e)
        key = nameof(typeof(fmt))
        worst[key] = max(get(worst, key, 0.0), maximum(e))
    end
    @info "largest error / int8_bound" worst
    @test all(>=(0.1), values(worst))

    # The gated product `W (silu(x) u)` at 40 columns: the activations the kernel rounds are within `GLU_LOSS` of the
    # exact ones. Its blocks are alike in magnitude, so more of their roundings cancel: at least 0.04 of the bound.
    gated = Dict{Symbol, Float64}()
    for fmt in formats
        w = random_weight(Qwen4Random.fill_block!, DevArray, fmt, K, M, rng)
        tb = PB.weight_tables(w)
        x, u = randn(rng, Float32, K, 40), randn(rng, Float32, K, 40)
        X = PB.silu64.(Float64.(x)) .* Float64.(u)
        y = product(w, x; pair = (DevArray(vec(u)), A.silu_glu))
        e = abs.(y .- tb.W * X) ./ PB.perturbed_bound(:tile8, tb, DEV_BACKEND, X, PB.GLU_LOSS .* abs.(X); parts = 1)
        @test all(<=(1), e)
        gated[nameof(typeof(fmt))] = maximum(e)
    end
    @info "largest error / int8_bound, gated" gated
    @test all(>=(0.04), values(gated))

    # A NaN at each position of a block in turn: its column is NaN, and every other column is what it is without it.
    w = random_weight(Qwen4Random.fill_block!, DevArray, A.Q4KFormat(), 256, 64, rng)
    x = randn(rng, Float32, 256, 17)
    clean = product(w, x)
    others = [1:4; 6:17]
    for pos in 1:32
        xn = copy(x)
        xn[96 + pos, 5] = NaN32
        y = product(w, xn)
        @test all(isnan, view(y, :, 5)) && y[:, others] == clean[:, others]
    end

    # A BF16 weight has no int8 product: `int8 = true` gives the `Float16` product, within `tile_bound`.
    bf16(v) = UInt32(reinterpret(UInt32, v) >> 16)
    flat = randn(rng, Float32, 64 * 256)
    wb = A.QWeight(DevArray([bf16(flat[2i - 1]) | (bf16(flat[2i]) << 16) for i in 1:(length(flat) ÷ 2)]), A.BF16Format(), 256, 64)
    tb = PB.weight_tables(wb)
    x = randn(rng, Float32, 256, 40)
    y = product(wb, x)
    @test y == product(wb, x; int8 = false)
    @test all(abs.(y .- tb.W * Float64.(x)) .<= PB.product_bound(:tile, tb, nothing, DEV_BACKEND, Float64.(x); parts = 1))
end

@testitem "CUDA's int8 tile product: the packed activations are few_round's quants and scales at their packed places, zeros past K, and within δ of the activations" setup = [Dev, ProductBound, Int8Cases] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, CUDA, Random
    A = AnviLLM
    PB = ProductBound
    ext = Base.get_extension(A, :AnviLLMCUDAExt)
    rng = Xoshiro(97)
    # `mm_pack8_kernel!`'s quants of the columns of `x` in order along K (`KT × T`) and its scales (per block of 32 and
    # column, with `pairs` the scale and then the scale times the block's sum of quants), written over other values.
    function packed(x, pairs)
        K, T = size(x)
        KT = 128 * cld(K, 128)
        xq, xs = CUDA.fill(0xffffffff, T * KT ÷ 4), CUDA.fill(NaN32, (pairs ? 2 : 1) * T * (KT ÷ 32))
        @cuda always_inline = true threads = 256 blocks = cld(T * (KT ÷ 32), 256) ext.mm_pack8_kernel!(xq, xs, DevArray(vec(x)), nothing, T, Val(K), Val(KT), Val(pairs))
        bytes = reshape(reinterpret(Int8, Array(xq)), KT, T)
        q = [bytes[128 * (k ÷ 128) + 4 * A.int8_word(k % 128 ÷ 32, k % 32 ÷ 4) + k % 4 + 1, t] for k in 0:(KT - 1), t in 1:T]
        return q, reshape(Array(xs), pairs ? 2 : 1, KT ÷ 32, T)
    end
    # Data movement: on activations whose quants and scales are exact (`exact_acts`, a block of zeros, one below
    # `127 floatmin`), K of whole passes and with a last pass of one block.
    for K in (256, 160), pairs in (true, false)
        T = 17
        x = exact_acts(rng, K, T)
        x[33:64, 2] .= 0
        x[65:96, 3] .*= 1.0f-38
        q, s = packed(x, pairs)
        @test all(iszero, view(q, (K + 1):size(q, 1), :)) && all(iszero, view(s, :, (K ÷ 32 + 1):size(s, 2), :))
        for t in 1:T, b in 0:(K ÷ 32 - 1)
            d, qb = A.few_round(ntuple(k -> x[32b + k, t], Val(32)))
            @test q[(32b + 1):(32b + 32), t] == collect(qb)
            @test s[:, b + 1, t] == (pairs ? [d, d * Float32(sum(qb))] : [d])
        end
        @test all(iszero, view(q, 33:64, 2)) && all(iszero, view(q, 65:96, 3)) && iszero(s[1, 2, 2]) && iszero(s[1, 3, 3])
    end
    # Rounding: random activations whose blocks' largest magnitudes range over 2^-8 to 2^8 are within `int8_delta` of
    # their scales times their quants.
    K, T = 3072, 40
    x = randn(rng, Float32, K, T) .* repeat(Float32.(exp2.(rand(rng, -8:8, K ÷ 32, T))); inner = (32, 1))
    q, s = packed(x, true)
    xt = Float64.(repeat(view(s, 1, :, :); inner = (32, 1))) .* q
    r = abs.(Float64.(x) .- xt) ./ PB.int8_delta(abs.(Float64.(x)))
    @test all(<=(1), r) && maximum(r) >= 0.9
end

@testitem "prompt_route gives :cols without chunk products, product_route's path up to SHORT_MAX columns and :tile8 beyond them where the state, the format and the shape take the int8 product; prefill_int8 is the default at one part on a backend with an int8 product, and never a draft state's" setup = [Dev, Qwen4Random, ChunkPaths] begin
    using AnviLLM, GGUFForge, Random
    A = AnviLLM
    rng = Xoshiro(5)
    cuda = nameof(typeof(DEV_BACKEND)) === :CUDABackend
    chunks = A.has_chunk_matmul(DEV_BACKEND)
    @test A.has_int8_route(DEV_BACKEND) == cuda
    # The route of more than SHORT_MAX columns: the int8 product only where `int8` holds and the backend has it.
    long(int8) = chunks ? (int8 && cuda ? :tile8 : :tile) : :cols
    on, off = (; int8 = true), (; int8 = false)
    weight(fmt, M) = random_weight(Qwen4Random.fill_block!, DevArray, fmt, 256, M, rng)
    for fmt in (A.Q4KFormat(), A.Q6KFormat(), Q8_0Format())
        w1024, w512, w256 = weight(fmt, 1024), weight(fmt, 512), weight(fmt, 256)
        for T in (1, A.COLS_MAX, A.SHORT_MAX)
            @test A.prompt_route(on, w1024, T) === (chunks ? A.product_route(w1024, T, DEV_BACKEND) : :cols)
        end
        @test A.prompt_route(on, w1024, 128) === long(true)
        @test A.prompt_route(off, w1024, 128) === long(false)
        # `int8_shape`: from 128 columns, more than 256 rows and 16 blocks of 64 rows by 128 columns.
        @test A.prompt_route(on, w1024, A.SHORT_MAX + 1) === long(false) && A.prompt_route(on, w1024, 127) === long(false)
        @test A.prompt_route(on, w512, 128) === long(false) && A.prompt_route(on, w512, 129) === long(true)
        @test A.prompt_route(on, w256, 512) === long(false)
    end
    # A format without an int8 product keeps the `Float16` one.
    @test A.prompt_route(on, weight(Q4_0Format(), 1024), 128) === long(false)

    f = randomize!(A.qwen4exp_synthetic(16; mtp = true), Xoshiro(11))
    m = load_model(f, DevArray; warm = false, nctx = 256)
    state(; kwargs...) = ModelState(m, DevArray; nctx = 256, chunk = 16, kwargs...)
    for (st, int8) in ((state(), cuda), (state(; prefill_parts = 2), false), (state(; prefill_int8 = false), false), (state(; prefill_int8 = cuda), cuda))
        @test st.pre.int8 == int8
        release!(st)
    end
    @test_throws "prefill_int8 takes the activations as one part of 8 bits, not prefill_parts = 2" state(; prefill_parts = 2, prefill_int8 = true)
    cuda || @test_throws "prefill_int8 needs a backend with an int8 product" state(; prefill_int8 = true)
    head = load_draft_head(f, DevArray, m; shared = true)
    ds = DraftState(head, DevArray; nctx = 256, chunk = 16)
    @test !ds.st.pre.int8
    foreach(release!, (ds, head, m))
end

@testitem "CUDA's int8 tile product: chunk_matmul! takes the product prompt_route names, plain and gated, bit for bit" setup = [Dev, Qwen4Random, ChunkPaths] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, GGUFForge, Random
    A = AnviLLM
    rng = Xoshiro(7)
    # A state whose chunk of 1024 positions of 256 values holds the packed activations of 130 columns of 1024.
    m = load_model(randomize!(A.qwen4exp_synthetic(16), Xoshiro(11)), DevArray; warm = false, nctx = 256)
    K, M, T = 1024, 512, 130
    w = random_weight(Qwen4Random.fill_block!, DevArray, A.Q4KFormat(), K, M, rng)
    x, u = DevArray(randn(rng, Float32, K * T)), DevArray(randn(rng, Float32, K * T))
    for int8 in (true, false), pair in (nothing, (u, A.silu_glu))
        st = ModelState(m, DevArray; nctx = 256, chunk = 1024, prefill_int8 = int8)
        @test A.prompt_route(st.pre, w, T) === (int8 ? :tile8 : :tile)
        y, direct, other = (DevArray(zeros(Float32, M * T)) for _ in 1:3)
        A.chunk_matmul!(st.pre, y, w, isnothing(pair) ? x : A.Gated(x, u, A.silu_glu), T)
        A.matmul!(direct, w.data, x, w.fmt, K, M; parts = 1, int8, pair)
        A.matmul!(other, w.data, x, w.fmt, K, M; parts = 1, int8 = !int8, pair)
        @test Array(y) == Array(direct)
        @test Array(y) != Array(other)
        release!(st)
    end
    release!(m)
end
