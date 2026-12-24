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

# Running error bounds (Higham §3.3) of a kernel's Float32 arithmetic, independent of its order of operations. A `V`
# holds a value's exact counterpart `z` and a bound `e` on the computed value's distance from it. Each rounded result
# adds `c u (|z| + p)`, `p` the bound its operands carry into it (`fl`): `c = 1` for `+ - *` and for a fused multiply-add,
# and for the library functions the OpenCL full-profile single-precision limits (which an OpenCL implementation such as
# PoCL must meet; of the GPU backends' libraries they are assumed, not checked): `/` 2.5 ulp, `sqrt`, `exp`, `log1p`
# 3 ulp, `sin` and `cos` 4 ulp, `pow` 16 ulp, 1 ulp being at most `2u` of the result. A sum of `n` terms in any order
# rounds each term at most `n - 1` times, and a dot product `n` times (`γ(n) Σ |a b|`).
@testmodule PathBound begin
    export V, val, γ, U, sum_v, dot_v, map_v, map_lip, max_eps, sigmoid_v, silu_v, softplus_v, within, attend_v

    const U = 2.0^-24
    γ(n) = n * U / (1 - n * U)
    struct V
        z::Float64
        e::Float64
    end
    val(x) = V(Float64(x), 0.0)
    fl(z, p, c = 1) = V(z, p + c * U * (abs(z) + p))
    Base.:+(a::V, b::V) = fl(a.z + b.z, a.e + b.e)
    Base.:-(a::V, b::V) = fl(a.z - b.z, a.e + b.e)
    Base.:-(a::V) = V(-a.z, a.e)
    Base.:*(a::V, b::V) = fl(a.z * b.z, abs(a.z) * b.e + abs(b.z) * a.e + a.e * b.e)
    function Base.:/(a::V, b::V)
        abs(b.z) > b.e || error("a divisor's bound reaches zero: $b")
        return fl(a.z / b.z, (abs(a.z) * b.e + abs(b.z) * a.e) / (abs(b.z) * (abs(b.z) - b.e)), 5)
    end
    # A function monotone on `[z - e, z + e]`, rounded within `c u`.
    function map_v(f, a::V, c)
        z = f(a.z)
        return fl(z, max(abs(f(a.z + a.e) - z), abs(f(a.z - a.e) - z)), c)
    end
    # A function of Lipschitz constant `L`, rounded within `c u`.
    map_lip(f, a::V, L, c) = fl(f(a.z), L * a.e, c)
    Base.sqrt(a::V) = map_v(sqrt, a, 6)
    Base.exp(a::V) = map_v(exp, a, 6)
    # `max(a, eps)`, exact and 1-Lipschitz.
    max_eps(a::V, eps) = V(max(a.z, eps), a.e)
    function sum_v(xs)
        s = sum(x -> abs(x.z) + x.e, xs)
        return V(sum(x -> x.z, xs), sum(x -> x.e, xs) + γ(length(xs) - 1) * s)
    end
    function dot_v(as, bs)
        length(as) == length(bs) || throw(DimensionMismatch("$(length(as)) and $(length(bs)) terms"))
        p = sum(((a, b),) -> abs(a.z) * b.e + abs(b.z) * a.e + a.e * b.e, zip(as, bs))
        m = sum(((a, b),) -> abs(a.z * b.z), zip(as, bs))
        return V(sum(((a, b),) -> a.z * b.z, zip(as, bs)), p + γ(length(as)) * (m + p))
    end
    # AnviLLM's `sigmoid`, `silu` and `softplus`, operation by operation.
    sigmoid_v(x::V) = val(1) / (val(1) + exp(-x))
    silu_v(x::V) = x * sigmoid_v(x)
    function softplus_v(x::V)
        abs(x.z - 20) > x.e || error("softplus's branch at 20 is within the bound of $x")
        return x.z > 20 ? x : map_v(log1p, exp(x), 6)
    end
    # `a` rounded `n` more times, relative to the magnitude `mag` of its terms: `γ(m) + γ(n) + γ(m) γ(n) <= γ(m + n)`.
    more(a::V, mag, n) = V(a.z, a.e + γ(n) * (mag + a.e))
    # Softmax attention of the query `q` over the key and value columns of `K` and `Vs` (exact values), the cells split
    # into `parts` parts as QSA's attention splits them: each score a dot product; each weight `exp` of the score less
    # its part's largest, times `exp` of that less the largest of all. The two exponents add to the score less the
    # largest, each subtraction rounded relative to at most that difference, and the two `exp` round once each. The
    # sums and the values' weighted sums run within the parts, then over the parts (`parts` more roundings), and their
    # quotient is the output.
    function attend_v(K, Vs, q, parts)
        qv = val.(q)
        s = [dot_v(val.(k), qv) for k in eachcol(K)]
        c, E = maximum(x -> x.z, s), maximum(x -> x.e, s)
        w = map(s) do x
            e = x.e + E
            p = exp(V(x.z - c, e + 2U * (abs(x.z - c) + e)))
            return fl(p.z, p.e, 6)
        end
        mag = [abs(x.z) + x.e for x in w]
        Z = more(sum_v(w), sum(mag), parts)
        return map(eachrow(Vs)) do v
            return more(dot_v(val.(v), w), sum(abs.(v) .* mag), parts) / Z
        end
    end
    # The largest `|got - z| / e` over the values, and whether every value is within its bound. A value of bound 0 is
    # exact (as a product of exact zeros is) and must equal its counterpart.
    ratio(g, w::V) = iszero(w.e) ? (Float64(g) == w.z ? 0.0 : Inf) : abs(Float64(g) - w.z) / w.e
    function within(got, want::AbstractArray{V})
        length(got) == length(want) || throw(DimensionMismatch("$(length(got)) values against $(length(want)) bounds"))
        r = maximum(((g, w),) -> ratio(g, w), zip(got, want))
        return r, r <= 1
    end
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
            y[(head_rows + 1):R, t] = route === :tile ? V.(ba.W * x, vec(PB.tile_bound(ba, reshape(x, :, 1); parts = P))) :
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
        tile && return V.(tb.W * xz, vec(PB.tile_bound(tb, reshape(xz, :, 1); parts = P, E = reshape(xe, :, 1))) .+ abs.(tb.W) * xe)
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
    # launches), or the tile multiplies of `P` `Float16` parts, within `tile_bound` of the product of the computed
    # activations and `|W| e` more.
    function rows_v(tb, x, route, P)
        route === :tile || route === :cols || error("no bound for a $(nameof(typeof(tb.fmt))) product on :$route")
        route === :cols && return [dot_v(val.(tb.W[r, :]), x) for r in axes(tb.W, 1)]
        xz, xe = [v.z for v in x], [v.e for v in x]
        return V.(tb.W * xz, vec(PB.tile_bound(tb, reshape(xz, :, 1); parts = P, E = reshape(xe, :, 1))) .+ abs.(tb.W) * xe)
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
    decode = (down = (:cols, 2), up = (:cols, 2))
    for T in (1, 5, 16)
        x = randn(rng, Float32, C, T)
        o = randn(rng, Float32, n, T)
        injp = randn(rng, Float32, S, T)
        pre = st.pre
        copyto!(pre.x, 1, DevArray(vec(x)), 1, C * T)
        copyto!(pre.o, 1, DevArray(vec(o)), 1, n * T)
        copyto!(pre.buf.hc_inj, 1, DevArray(vec(injp)), 1, S * T)
        # The route of each product as `dflash_product!` records it; `matvec_cols!` (`:cols`) where it runs none.
        recs = Dict{Int, Tuple{Symbol, Int}}()
        PB.with_product_hook((y, w, x, T, route, pair, ldy, yoff, parts) -> (recs[w.M] = (route, parts))) do
            A.hc_combine_core!(pre.x, pre.o, pre.buf, prev, T)
            A.hc_pre_core!(pre.x, pre.h, pre.buf, m.eps, mix, T, A.chunk_products(pre, T))
        end
        routes = (down = get(recs, mix.down.M, (:cols, 2)), up = get(recs, mix.up.M, (:cols, 2)))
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
