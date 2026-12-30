@testitem "nemochonk hyper-connection reads, writes and head equal a Float64 transcription of llama.cpp's graph" setup = [Dev] begin
    using AnviLLM, Random

    rng = Xoshiro(11)
    S, n = 3, 64
    eps = 1.0e-6
    close(a, b) = maximum(abs, Float64.(a) .- b) ≤ 1.0f-5 * maximum(abs, b)
    rmsnorm64(v, g) = v ./ sqrt(sum(abs2, v) / length(v) + eps) .* g
    # Streams as the S vectors of n values the graph's `streams` holds, flattened.
    streams = randn(rng, Float32, S * n)
    str64(x) = [Float64.(x[((k - 1) * n + 1):(k * n)]) for k in 1:S]
    w = randn(rng, Float32, S)
    mixdata = randn(rng, Float32, S * S)
    # ggml's mul_mat(mix, streams) with `mix` of dims [S, S], k fastest: out[i] = Σ_k data[k + S (i - 1)] streams[k].
    mixmat = reshape(mixdata, S, S)
    norm = 1 .+ 0.3f0 .* randn(rng, Float32, n)
    u = randn(rng, Float32, n)

    read64(x, w, g) = rmsnorm64(sum(Float64(w[k]) .* str64(x)[k] for k in 1:S), Float64.(g))
    function write64(x, mixdata, w, u)
        st = str64(x)
        return vcat([sum(Float64(mixdata[k + S * (i - 1)]) .* st[k] for k in 1:S) .+ Float64(w[i]) .* Float64.(u) for i in 1:S]...)
    end

    r = AnviLLM.HCRead(DevArray(w), DevArray(norm), eps)
    y = DevArray(zeros(Float32, n))
    read!(y, r, DevArray(streams), n)
    @test close(Array(y), read64(streams, w, norm))

    for M in (Float32, Float16)
        h = AnviLLM.HCWrite(DevArray(M.(mixmat)), DevArray(w))
        x = DevArray(copy(streams))
        AnviLLM.write!(x, h, DevArray(u), n)
        @test close(Array(x), write64(streams, M.(mixdata), w, u))
    end

    # The head is a read with the output norm.
    hw = randn(rng, Float32, S)
    head = AnviLLM.HCHead(AnviLLM.HCRead(DevArray(hw), DevArray(norm), eps))
    read!(y, head, DevArray(streams), n)
    @test close(Array(y), read64(streams, hw, norm))

    # The layer's order: the moe read sees the streams before the mixer's write, and the FFN
    # read sees them after it.
    wm = randn(rng, Float32, S)
    wf = randn(rng, Float32, S)
    hm = randn(rng, Float32, S)
    mk() = AnviLLM.HCWrite(DevArray(mixmat), DevArray(hm))
    seen = Dict{Symbol, Vector{Float32}}()
    mixer = (u_, h_) -> (seen[:mixer_in] = Array(h_); u_ .= 1.0f0)
    ffn = (u_, h_, sc) -> (seen[:ffn_in] = Array(h_); seen[:shortcut] = Array(sc); u_ .= 2.0f0)
    blk = AnviLLM.NCBlock(
        mixer, ffn;
        attn_read = AnviLLM.HCRead(DevArray(w), DevArray(norm), eps),
        moe_read = AnviLLM.HCRead(DevArray(wm), DevArray(norm), eps),
        attn_write = mk(),
        ffn_read = AnviLLM.HCRead(DevArray(wf), DevArray(norm), eps),
        ffn_write = mk(),
    )
    x = DevArray(copy(streams))
    AnviLLM.layer!(blk, x, DevArray(zeros(Float32, n)), DevArray(zeros(Float32, n)), DevArray(zeros(Float32, n)), n)
    @test close(seen[:mixer_in], read64(streams, w, norm))
    @test close(seen[:shortcut], read64(streams, wm, norm))
    mid = write64(streams, mixdata, hm, fill(1.0f0, n))
    @test close(seen[:ffn_in], read64(mid, wf, norm))
    @test close(Array(x), write64(mid, mixdata, hm, fill(2.0f0, n)))

    # Without a moe read there is no shortcut and without an FFN the layer ends after its write.
    blk2 = AnviLLM.NCBlock(mixer, nothing; attn_read = blk.attn_read, attn_write = mk())
    x2 = DevArray(copy(streams))
    AnviLLM.layer!(blk2, x2, DevArray(zeros(Float32, n)), DevArray(zeros(Float32, n)), nothing, n)
    @test close(Array(x2), mid)
    @test_throws "all given or all nothing" AnviLLM.NCBlock(mixer, ffn; attn_read = blk.attn_read, attn_write = mk())
end

@testitem "a model of nemochonk blocks and an HCHead runs forward and equals a Float64 transcription" setup = [Dev] begin
    using AnviLLM, Random, LinearAlgebra

    rng = Xoshiro(23)
    S, n, nvocab = 3, 64, 40
    eps = 1.0f-6
    embd = randn(rng, Float32, nvocab, n) ./ 8
    out_norm = 1 .+ 0.2f0 .* randn(rng, Float32, n)
    dev(x) = DevArray(Float32.(x))
    weight(w::Matrix) = AnviLLM.QWeight(dev(vec(permutedims(w))), AnviLLM.F32Format(), size(w, 2), size(w, 1))
    rmsnorm64(v, g) = v ./ sqrt(sum(abs2, v) / length(v) + Float64(eps)) .* Float64.(g)

    # Per layer: its read, write and mix weights as plain arrays, which both the device blocks
    # and the transcription are built from.
    function layer_params()
        rd() = randn(rng, Float32, S)
        wr(; mix = Matrix{Float32}(I, S, S) .* 0.9f0 .+ 0.1f0 .* randn(rng, Float32, S, S)) = (; w = rd(), mix = Float32.(mix), norm = 1 .+ 0.2f0 .* randn(rng, Float32, n))
        return (attn_read = wr(), moe_read = wr(), attn_write = wr(), ffn_read = wr(), ffn_write = wr())
    end
    ps = [layer_params() for _ in 1:3]
    # Layer 1 has a moe read, layer 2 an FFN without one, layer 3 no FFN.
    mixer_f(u, h) = (u .= tanh.(h) .* 0.5f0)
    ffn_sc(u, h, sc) = (u .= h .* sc)
    ffn_plain(u, h, sc) = (isnothing(sc) || error("no shortcut expected"); u .= h .^ 2 .* 0.3f0)
    mixer64(h) = tanh.(h) .* 0.5
    ffn_sc64(h, sc) = h .* sc
    ffn_plain64(h) = h .^ 2 .* 0.3

    reads(p) = AnviLLM.HCRead(dev(p.w), dev(p.norm), eps)
    writes(p) = AnviLLM.HCWrite(dev(p.mix), dev(p.w))
    function block(p, kind)
        return if kind == 1
            AnviLLM.NCBlock(mixer_f, ffn_sc; attn_read = reads(p.attn_read), moe_read = reads(p.moe_read), attn_write = writes(p.attn_write), ffn_read = reads(p.ffn_read), ffn_write = writes(p.ffn_write))
        elseif kind == 2
            AnviLLM.NCBlock(mixer_f, ffn_plain; attn_read = reads(p.attn_read), attn_write = writes(p.attn_write), ffn_read = reads(p.ffn_read), ffn_write = writes(p.ffn_write))
        else
            AnviLLM.NCBlock(mixer_f, nothing; attn_read = reads(p.attn_read), attn_write = writes(p.attn_write))
        end
    end
    layers = [(AnviLLM.Sublayer(block(ps[k], k), (), nothing, 1.0f0),) for k in 1:3]
    head_w = randn(rng, Float32, S)
    head = AnviLLM.HCHead(AnviLLM.HCRead(dev(head_w), dev(out_norm), eps))
    m = AnviLLM.Model(layers; embed = weight(embd), embed_scale = 1, output = AnviLLM.OutputHead(weight(embd), head, 0.0f0), eps, ids0 = DevArray(Int32[0]), streams = S)
    st = AnviLLM.ModelState(m, DevArray; nctx = 8, graphs = false)

    # The graph of nemochonk.cpp: streams as S vectors; read, write as there.
    rd64(streams, p) = rmsnorm64(sum(Float64(p.w[k]) .* streams[k] for k in 1:S), p.norm)
    wr64(streams, p, u) = [sum(Float64(p.mix[k, i]) .* streams[k] for k in 1:S) .+ Float64(p.w[i]) .* u for i in 1:S]
    function transcribe(token)
        streams = [Float64.(embd[token + 1, :]) for _ in 1:S]
        for k in 1:3
            p = ps[k]
            cur = rd64(streams, p.attn_read)
            shortcut = k == 1 ? rd64(streams, p.moe_read) : nothing
            streams = wr64(streams, p.attn_write, mixer64(cur))
            k == 3 && continue
            cur = rd64(streams, p.ffn_read)
            streams = wr64(streams, p.ffn_write, k == 1 ? ffn_sc64(cur, shortcut) : ffn_plain64(cur))
        end
        return Float64.(embd) * rd64(streams, (; w = head_w, norm = out_norm))
    end

    for token in (3, 17)
        logits = Float64.(Array(AnviLLM.forward!(st, m, token, 0)))
        expected = transcribe(token)
        @test maximum(abs, logits .- expected) ≤ 1.0e-4 * maximum(abs, expected)
    end
end

@testmodule HDNRef begin
    using AnviLLM, GGUFForge, Random
    export hdn_weights, hdn_reference!, hdn_layer, RefState

    mutable struct RefState
        conv::Matrix{Float64}
        s::Vector{Matrix{Float64}}
    end

    f64(x) = Float64.(x)
    silu64(x) = x / (1 + exp(-x))
    softplus64(x) = log1p(exp(x))

    # Random host weights of a layer (`rows × cols` matrices, as the model's projections), with
    # the shape in `dims`.
    function hdn_weights(rng; heads, kheads = heads, dk, dv, nembd, r = 3, kw = 4, decay_min = 0.0f0, norm_group = dv)
        mat(rows, cols) = randn(rng, Float32, rows, cols) ./ sqrt(Float32(cols))
        ch = kheads * dk * (1 + r) + r * heads * dv
        return (
            dims = (; heads, kheads, dk, dv, nembd, r, kw, ch, norm_group),
            wq = mat(kheads * dk, nembd), wk = mat(r * kheads * dk, nembd), wv = mat(r * heads * dv, nembd),
            wgate = mat(heads * dv, nembd), walpha = mat(heads, nembd), wbeta = mat(r * heads, nembd),
            conv = 0.5f0 .* randn(rng, Float32, kw, ch), dt_bias = randn(rng, Float32, heads),
            a = -abs.(randn(rng, Float32, heads)) .- 0.1f0, norm = 1 .+ 0.2f0 .* randn(rng, Float32, heads * dv),
            wo = mat(nembd, heads * dv), decay_min,
        )
    end

    # The layer on the device, its projections in ggml type `t`.
    function hdn_layer(w, to_device, t = GGUFForge.GGML_TYPE_F32)
        fmt = AnviLLM.quant_format(AnviLLM.ggml_dtype(t))
        function qw(m)
            bytes = AnviLLM.ggml_quantize(t, Float32.(permutedims(m)))
            return AnviLLM.QWeight(AnviLLM.upload(to_device, AnviLLM.weight_eltype(fmt), (bytes,)), fmt, size(m, 2), size(m, 1))
        end
        (; heads, kheads, dk, dv, r, kw, norm_group) = w.dims
        spec = AnviLLM.HDNSpec(; heads, kheads, dk, dv, r, conv = kw, eps_norm = 1.0f-6, w.decay_min, norm_group)
        return AnviLLM.HouseholderDeltaNet(
            spec, qw(w.wq), qw(w.wk), qw(w.wv), qw(w.wgate), qw(w.walpha), qw(w.wbeta),
            to_device(vec(w.conv)), to_device(w.dt_bias), to_device(w.a), to_device(w.norm), qw(w.wo),
        )
    end

    # llama.cpp's `build_gdp` and the gated delta net op for one token, in Float64. `st` holds
    # the convolution's previous inputs (`conv`, one column per tap but the last) and per head
    # the state `S[i, j]` of dk × dk (the columns past dv stay zero). Returns the layer's output
    # for the column `x`. With `kheads < heads`, dory2's `build_gdp`: each key head's queries and
    # keys repeat to `heads ÷ kheads` consecutive value heads, and the output's RMS norm takes
    # groups of `norm_group` values.
    function hdn_reference!(st, w, x, eps_l2, eps_norm)
        (; heads, kheads, dk, dv, r, kw, ch, norm_group) = w.dims
        x = f64(x)
        qkv = vcat(f64(w.wq) * x, f64(w.wk) * x, f64(w.wv) * x)
        cw = f64(w.conv)
        mixed = [silu64(sum(cw[j, c] * (j < kw ? st.conv[c, j] : qkv[c]) for j in 1:kw)) for c in 1:ch]
        st.conv = hcat(st.conv[:, 2:end], qkv)
        l2(v) = v ./ sqrt(sum(abs2, v) + eps_l2)
        kh(h) = (h - 1) ÷ (heads ÷ kheads) + 1
        q = [l2(mixed[(kh(h) - 1) * dk .+ (1:dk)]) for h in 1:heads]
        kbase(u, h) = kheads * dk + (u * kheads + kh(h) - 1) * dk
        vbase(u, h) = kheads * dk * (1 + r) + (u * heads + h - 1) * dv
        beta = 1 ./ (1 .+ exp.(-(f64(w.wbeta) * x)))
        g = [softplus64(sum(f64(w.walpha)[h, :] .* x) + w.dt_bias[h]) * w.a[h] for h in 1:heads]
        w.decay_min < 0 && (g = clamp.(g, w.decay_min, 0.0))
        out = zeros(heads * dv)
        for h in 1:heads
            S = st.s[h]
            for u in 0:(r - 1)
                u == 0 && (S = S .* exp(g[h]))
                k = l2(mixed[kbase(u, h) .+ (1:dk)])
                v = vcat(mixed[vbase(u, h) .+ (1:dv)], zeros(dk - dv))
                d = (v .- S' * k) .* beta[u * heads + h]
                S = S .+ k * d'
            end
            st.s[h] = S
            out[(h - 1) * dv .+ (1:dv)] = (S' * q[h])[1:dv] ./ sqrt(dk)
        end
        out .*= silu64.(f64(w.wgate) * x)
        for grp in 1:(heads * dv ÷ norm_group)
            seg = out[(grp - 1) * norm_group .+ (1:norm_group)]
            out[(grp - 1) * norm_group .+ (1:norm_group)] = seg ./ sqrt(sum(abs2, seg) / norm_group + eps_norm)
        end
        return f64(w.wo) * (out .* f64(w.norm))
    end
end

@testitem "a Householder delta net step equals a Float64 transcription of llama.cpp's graph" setup = [Dev, HDNRef] begin
    using AnviLLM, Random

    # The second shape has the model's head sizes: 8 lanes per column and two column blocks per head. The third has
    # values that fill no wavefront at several lanes per column (16 heads: the output projection reads blocks of 32).
    for dims in ((heads = 2, dk = 64, dv = 32, nembd = 64), (heads = 2, dk = 128, dv = 64, nembd = 64), (heads = 16, kheads = 2, dk = 64, dv = 30, nembd = 64)), decay_min in (0.0f0, -0.05f0), T in (1, 5, 64)
        rng = Xoshiro(41 + T)
        w = hdn_weights(rng; dims..., decay_min)
        d = hdn_layer(w, DevArray)
        (; heads, dk, dv, ch, kw, nembd) = w.dims
        r = AnviLLM.state_for(d, 0, nothing, DevArray)
        @test length(r.conv) == (kw - 1) * ch && length(r.s) == heads * dk * dv
        X = randn(rng, Float32, nembd, T)
        y = DevArray(zeros(Float32, nembd * T))
        AnviLLM.householder_mix!(y, d, r, DevArray(vec(X)), T)

        st = RefState(zeros(ch, kw - 1), [zeros(dk, dk) for _ in 1:heads])
        want = reduce(hcat, [hdn_reference!(st, w, X[:, t], 1.0e-6, 1.0e-6) for t in 1:T])
        got = reshape(Array(y), nembd, T)
        @test maximum(abs, got .- want) ≤ 1.0f-4 * maximum(abs, want)
        # The state: per head S[i, j] at (i - 1) * dv + j, as the delta rule of `GatedDeltaNet` keeps it.
        gs = reshape(Array(r.s), dv, dk, heads)
        ws = cat((permutedims(S[:, 1:dv]) for S in st.s)...; dims = 3)
        @test maximum(abs, gs .- ws) ≤ 1.0f-4 * maximum(abs, ws)
        gc = reshape(Array(r.conv), ch, kw - 1)
        @test maximum(abs, gc .- st.conv) ≤ 1.0f-4 * maximum(abs, st.conv)
        # A call that `work` is too short for throws and leaves the state as it was (other inputs: these would leave
        # the same convolution state again).
        if T == 5
            work = AnviLLM.hdn_work(d, y, T)
            for name in keys(work)
                short = merge(work, NamedTuple{(name,)}((similar(y, Float32, 1),)))
                @test_throws BoundsError AnviLLM.householder_mix!(y, d, r, DevArray(vec(X) .+ 1), T; work = short)
                @test Array(r.conv) == vec(gc) && Array(r.s) == vec(gs)
            end
        end
    end
end

@testitem "fma_dot equals a left-to-right muladd loop bit for bit, for any tuple length" begin
    using AnviLLM, Random

    # Eighths of small integers: every product and partial sum is exact, so a backend that fuses
    # some `muladd`s and not others (it may) still gives the loop's bits.
    rng = Xoshiro(7)
    for N in (0, 1, 33, 128)
        s = ntuple(_ -> Float32(rand(rng, -8:8)) / 8, N)
        x = ntuple(_ -> Float32(rand(rng, -8:8)) / 8, N)
        want = 0.0f0
        for i in 1:N
            want = muladd(s[i], x[i], want)
        end
        @test AnviLLM.fma_dot(0.0f0, s, x) === want
    end
end

# `hdn_chunk_kernel!` in the running bounds of test/path_bound.jl, from Float32 inputs the device holds exactly:
# per column `j` of head `h`, the decay, `R` updates `s += k (β (v - sᵀk))` with the keys of key head
# `h ÷ (H ÷ KH)`, then `sᵀq / sqrt(dk)` times `silu` of the gate. `muladd` is taken as two roundings.
@testmodule HDNBound begin
    export hdn_chunk_v, within
    using AnviLLM
    include(joinpath(pkgdir(AnviLLM), "test", "path_bound.jl"))

    # Returns the outputs and the state after `T` tokens, each a value and its bound.
    function hdn_chunk_v(state, qk, v, gates, y, ldy, goff, T, H, KH, DK, DV, R)
        o = Vector{V}(undef, H * DV * T)
        snew = Vector{V}(undef, H * DK * DV)
        for h in 0:(H - 1), j in 1:DV
            s = [val(state[h * DK * DV + j + i * DV]) for i in 0:(DK - 1)]
            for t in 0:(T - 1)
                qo = t * KH * DK * (1 + R) + h ÷ (H ÷ KH) * DK
                decay = val(gates[t * H + h + 1])
                s = [x * decay for x in s]
                for u in 0:(R - 1)
                    k = val.(qk[(qo + KH * DK * (1 + u)) .+ (1:DK)])
                    d = (val(v[(t * R + u) * H * DV + h * DV + j]) - dot_v(s, k)) * val(gates[T * H + (t * R + u) * H + h + 1])
                    s = [k[i] * d + s[i] for i in 1:DK]
                end
                q = val.(qk[qo .+ (1:DK)])
                o[t * H * DV + h * DV + j] = dot_v(s, q) / sqrt(val(DK)) * silu_v(val(y[t * ldy + goff + h * DV + j]))
            end
            for i in 0:(DK - 1)
                snew[h * DK * DV + j + i * DV] = s[i + 1]
            end
        end
        return o, snew
    end
end

@testitem "the Householder chunk kernel equals a Float64 transcription within its running bound, in the backend's shape or one lane per column" setup = [Dev, HDNBound] begin
    using AnviLLM, Random

    rng = Xoshiro(11)
    backend = DEV_BACKEND
    W = AnviLLM.default_reduction_width(backend)
    # dk = 128 with one head; dory2's proportions (key heads shared by value heads) at 1, 2 and 9 tokens; one update;
    # values of 30 and 24, which fill no wavefront at the generic shape's lanes per column.
    for (H, KH, DK, DV, R, T) in ((1, 1, 128, 4, 3, 2), (4, 2, 64, 32, 3, 1), (4, 2, 64, 32, 3, 2), (4, 2, 64, 32, 3, 9), (2, 1, 64, 32, 1, 9), (4, 2, 64, 30, 3, 9), (2, 1, 32, 24, 3, 2))
        ic, jb = AnviLLM.hdn_launch_shape(backend, DK, DV)
        @test AnviLLM.hdn_shape_fits(ic, jb, DK, DV, W)
        # A backend with lane exchanges cannot fill a wavefront with columns of 30 values: one lane per column.
        DV == 30 && AnviLLM.has_lane_xor(backend) && @test (ic, jb) == (1, 2) && !AnviLLM.hdn_shape_fits(AnviLLM.hdn_shape(backend, DK, DV)..., DK, DV, W)
        state = 0.1f0 .* randn(rng, Float32, H * DK * DV)
        qk = 0.1f0 .* randn(rng, Float32, KH * DK * (1 + R) * T)
        v = randn(rng, Float32, R * H * DV * T)
        gates = 0.5f0 .+ 0.5f0 .* rand(rng, Float32, (R + 1) * H * T)
        goff = 3
        ldy = goff + H * DV + 5
        y = randn(rng, Float32, ldy * T)
        want_o, want_s = hdn_chunk_v(state, qk, v, gates, y, ldy, goff, T, H, KH, DK, DV, R)

        function run()
            od = DevArray(zeros(Float32, H * DV * T))
            sd = DevArray(copy(state))
            AnviLLM.hdn_chunk_kernel!(backend, jb * ic)(
                od, sd, sd, 0, DevArray(qk), DevArray(v), DevArray(gates), DevArray(y), ldy, goff, T, Val(H), Val(KH), Val(DK), Val(DV), Val(R), Val(jb), Val(ic), Val(false), backend;
                ndrange = H * DV * ic
            )
            return Array(od), Array(sd)
        end
        o, st = run()
        ro, oko = within(o, want_o)
        rs, oks = within(st, want_s)
        @test oko
        @test oks
        # The bounds are small against the values they bound: a wrong key head or a missing update is far outside them.
        @test maximum(w -> w.e, want_o) < 1.0e-2 * maximum(w -> abs(w.z), want_o)
        @test maximum(w -> w.e, want_s) < 1.0e-2 * maximum(w -> abs(w.z), want_s)
        # The same launch again gives the same bits.
        o2, st2 = run()
        @test reinterpret(UInt32, o2) == reinterpret(UInt32, o) && reinterpret(UInt32, st2) == reinterpret(UInt32, st)
    end
end

@testitem "hdn_launch_shape divides dk and dv and fills whole wavefronts for any sizes, with one lane per column where hdn_shape does not fit" setup = [Dev] begin
    using AnviLLM

    W = AnviLLM.default_reduction_width(DEV_BACKEND)
    for dk in (16, 32, 48, 64, 128, 256), dv in (4, 8, 16, 24, 30, 32, 64, 128)
        ic, jb = AnviLLM.hdn_launch_shape(DEV_BACKEND, dk, dv)
        @test AnviLLM.hdn_shape_fits(ic, jb, dk, dv, W)
        @test ic * jb <= 256
        pref = AnviLLM.hdn_shape(DEV_BACKEND, dk, dv)
        @test (ic, jb) == (AnviLLM.hdn_shape_fits(pref..., dk, dv, W) ? pref : (1, gcd(dv, 256)))
    end
    @test AnviLLM.hdn_shape_fits(1, 32, 64, 32, W)
    @test AnviLLM.hdn_shape_fits(W, 4, 4W, 32, W)
    # Lanes that do not divide dk, columns that do not divide dv, a workgroup short of a wavefront, no lanes.
    @test !AnviLLM.hdn_shape_fits(3, 4, 64, 32, W)
    @test !AnviLLM.hdn_shape_fits(4, 5, 64, 32, W)
    @test !AnviLLM.hdn_shape_fits(2, 1, 64, 32, W)
    @test !AnviLLM.hdn_shape_fits(0, 4, 64, 32, W)
end

@testitem "a trail rolls back the Householder delta net's state to any position of a chunk" setup = [Dev, HDNRef] begin
    using AnviLLM, GGUFForge, KernelAbstractions, Random

    # The small shape in Float32 weights, and the model's shape with the weight formats of the Nano file (Q8_0) and a
    # superblock format (Q4_K), whose products split rows into segments by the number of columns.
    cases = (
        (GGUFForge.GGML_TYPE_F32, (heads = 2, dk = 64, dv = 32, nembd = 64)),
        (GGUFForge.GGML_TYPE_Q8_0, (heads = 24, dk = 128, dv = 64, nembd = 3072)),
        (GGUFForge.GGML_TYPE_Q4_K, (heads = 24, dk = 128, dv = 64, nembd = 3072)),
    )
    for (t, dims) in cases
        rng = Xoshiro(77)
        w = hdn_weights(rng; dims...)
        d = hdn_layer(w, DevArray, t)
        n = w.dims.nembd
        T = 37
        X = DevArray(vec(randn(rng, Float32, n, T)))
        run!(r, p) = AnviLLM.householder_mix!(DevArray(zeros(Float32, n * p)), d, r, view(X, 1:(n * p)), p)

        # The rolled-back state and a fresh run of `p` tokens are compared bit for bit only where both do the same arithmetic
        # on every column: the products take `COLS_MAX` columns per launch from the chunk's start (`cols_project!`), so the
        # runs differ only in the launch that holds column `p`, and there every projection must have the same schedule
        # (`cols_schedule`) in both. A column's sums otherwise add in another order (src/quant/cols.jl).
        # Equal schedules give equal bits only while the code compiled for each column count (`Val(T)`) does the same operations
        # on a column, e.g. contracts the same multiply-adds; the comparison assumes it.
        backend = KernelAbstractions.get_backend(X)
        launch(p, T) = min(AnviLLM.COLS_MAX, T - AnviLLM.COLS_MAX * fld(p - 1, AnviLLM.COLS_MAX))
        schedules(p, T) = map(w -> AnviLLM.cols_schedule(w.fmt, w.K, w.M, launch(p, T), backend), (d.wq, d.wk, d.wv, d.wgate, d.walpha, d.wbeta, d.wo))
        same = filter(p -> iszero(p) || schedules(p, T) == schedules(p, p), 0:(T - 1))
        # Positions at the end of a launch always qualify.
        @test issubset(0:AnviLLM.COLS_MAX:(T - 1), same)

        r = AnviLLM.grow_trail(AnviLLM.state_for(d, 0, nothing, DevArray), T)
        @test AnviLLM.trail_slots(r) == T
        for p in same
            # Every slot a chunk records is written by it: unwritten memory would fail the comparisons.
            fill!(r.conv_trail, NaN32)
            fill!(r.s_trail, NaN32)
            AnviLLM.clear_recurrent!(r)
            run!(r, T)
            @test all(isfinite, Array(r.s_trail)) && all(isfinite, Array(r.conv_trail))
            AnviLLM.rollback_to!(r, p)
            fresh = AnviLLM.state_for(d, 0, nothing, DevArray)
            p > 0 && run!(fresh, p)
            @test Array(r.conv) == Array(fresh.conv)
            @test Array(r.s) == Array(fresh.s)
            # The slot continues as the fresh run does with the next token.
            xn = view(X, (n * p + 1):(n * (p + 1)))
            ya, yb = DevArray(zeros(Float32, n)), DevArray(zeros(Float32, n))
            AnviLLM.householder_mix!(ya, d, r, xn, 1)
            AnviLLM.householder_mix!(yb, d, fresh, xn, 1)
            @test Array(ya) == Array(yb)
            @test Array(r.s) == Array(fresh.s)
        end
        # A snapshot copies the recurrent state.
        snap = AnviLLM.saved_state(r, 0, copy)
        @test Array(snap.s) == Array(r.s) && Array(snap.conv) == Array(r.conv)
    end
end

@testmodule TIRef begin
    using AnviLLM, Random
    export HD, NHQ, DIM, HEADS, ti_weights, ti_layer, ti_state, ti_stage!, ti_scores, ti_out

    const HD, NHQ, DIM, HEADS = 256, 16, 128, 4

    # Random host weights (`rows × cols` matrices) of an attention layer and its indexer.
    function ti_weights(rng; n)
        mat(rows, cols) = randn(rng, Float32, rows, cols) ./ sqrt(Float32(cols))
        return (;
            n, wq = mat(NHQ * HD, n), wk = mat(HD, n), wv = mat(HD, n), wo = mat(n, NHQ * HD),
            wki = mat(DIM, n), wqb = mat(HEADS * DIM, n), proj = mat(HEADS, n),
            kw = 1 .+ 0.2f0 .* randn(rng, Float32, DIM), kb = 0.2f0 .* randn(rng, Float32, DIM),
            qw = 1 .+ 0.2f0 .* randn(rng, Float32, n), qb = 0.2f0 .* randn(rng, Float32, n),
        )
    end

    function ti_layer(w, to_device; top, eps)
        qw(m) = AnviLLM.QWeight(to_device(vec(permutedims(Float32.(m)))), AnviLLM.F32Format(), size(m, 2), size(m, 1))
        sp = AnviLLM.AttentionSpec(HD, NHQ, 1, 0, false, 1.0f0; rot = 0, vnorm = false, scale = 1.0f0 / sqrt(Float32(HD)))
        attn = AnviLLM.Attention{sp}((qw(w.wq), qw(w.wk), qw(w.wv)), qw(w.wo), nothing, nothing, nothing)
        idx = AnviLLM.TokenIndexer(qw(w.wki), to_device(w.kw), to_device(w.kb), to_device(w.qw), to_device(w.qb), qw(w.wqb), qw(w.proj); heads = HEADS, dim = DIM, top, eps)
        return AnviLLM.IndexedAttention(attn, idx)
    end

    # A state whose caches hold the host matrices `K`, `V` (`HD × cells`) and `IK` (`DIM × cells`) in Float32.
    ti_state(to_device, K, V, IK) = AnviLLM.IndexedState(AnviLLM.KVCache(to_device(Float32.(vec(K))), to_device(Float32.(vec(V))), size(K, 2)), to_device(Float32.(vec(IK))))

    ln64(v, g, b, eps) = (c = v .- sum(v) / length(v); c ./ sqrt(sum(abs2, c) / length(c) + Float64(eps)) .* Float64.(g) .+ Float64.(b))

    # The key, value and indexer key of the tokens (columns of `X`) from position `p0`, into the host caches.
    function ti_stage!(w, X, p0, K, V, IK, eps)
        for t in axes(X, 2)
            x = Float64.(X[:, t])
            K[:, p0 + t] = Float64.(w.wk) * x
            V[:, p0 + t] = Float64.(w.wv) * x
            IK[:, p0 + t] = ln64(Float64.(w.wki) * x, w.kw, w.kb, eps)
        end
        return nothing
    end

    # llama.cpp's indexer score of the cells `0:r` for the input `x`.
    function ti_scores(w, x, IK, r, eps)
        q = reshape(Float64.(w.wqb) * ln64(x, w.qw, w.qb, eps), DIM, HEADS)
        wh = Float64.(w.proj) * x ./ sqrt(DIM * HEADS)
        s = zeros(r + 1)
        for h in 1:HEADS
            s .+= max.(IK[:, 1:(r + 1)]' * q[:, h], 0.0) .* wh[h]
        end
        return s
    end

    # The layer's output for the input `x` attending to the 0-based `cells`.
    function ti_out(w, x, K, V, cells)
        q = reshape(Float64.(w.wq) * x, HD, NHQ) ./ sqrt(HD)
        att = zeros(HD, NHQ)
        for h in 1:NHQ
            sc = K[:, cells .+ 1]' * q[:, h]
            pr = exp.(sc .- maximum(sc))
            att[:, h] = V[:, cells .+ 1] * (pr ./ sum(pr))
        end
        return Float64.(w.wo) * vec(att)
    end
end

# Skipped on CUDA: 16 query heads of 256 over 2048 selected cells need 50304 bytes of workgroup memory in
# `qsa_attn_part_kernel!` for more than 4 tokens, over CUDA's 49152; the launch throws.
@testitem "nemochonk indexer selection and attention equal a Float64 transcription of llama.cpp's graph" setup = [Dev, TIRef] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") == "cuda" begin
    using AnviLLM, Random

    n, top, eps = 64, 2048, 1.0f-5
    for cells in (100, 2048, 2049, 5000), T in (1, 7, 300)
        T <= cells || continue
        rng = Xoshiro(cells + T)
        w = ti_weights(rng; n)
        ia = ti_layer(w, DevArray; top, eps)
        p0 = cells - T
        K, V, IK = randn(rng, HD, cells), randn(rng, HD, cells), randn(rng, DIM, cells)
        X = randn(rng, Float32, n, T)
        # The device holds the earlier cells; the call writes the tokens' own.
        Kd, Vd, IKd = copy(K), copy(V), copy(IK)
        Kd[:, (p0 + 1):end] .= 0
        Vd[:, (p0 + 1):end] .= 0
        IKd[:, (p0 + 1):end] .= 0
        ti_stage!(w, X, p0, K, V, IK, eps)
        st = ti_state(DevArray, Kd, Vd, IKd)
        y = DevArray(zeros(Float32, n * T))
        work = AnviLLM.indexed_work(ia, st, y; tokens = T)
        AnviLLM.indexed_attention!(y, ia, st, DevArray(vec(X)), DevArray(Int32.(p0:(cells - 1))), p0, T; work)

        got = Float64.(Array(y))
        sel = reshape(Array(work.ia_sel), top, :)
        for t in 1:T
            r = p0 + t - 1
            x = Float64.(X[:, t])
            if r + 1 <= top
                chosen = collect(0:r)
            else
                s = ti_scores(w, x, IK, r, eps)
                chosen = Int.(sel[:, t])
                @test length(unique(chosen)) == top && all(<=(r), chosen)
                # Cells whose scores differ from the threshold by less than Float32 rounding may go either way.
                theta = partialsort(s, top; rev = true)
                tol = 1.0e-4 * maximum(abs, s)
                @test all(>=(theta - tol), s[chosen .+ 1])
                rest = trues(r + 1)
                rest[chosen .+ 1] .= false
                @test all(<=(theta + tol), s[rest])
                sort!(chosen)
            end
            want = ti_out(w, x, K, V, chosen)
            @test maximum(abs, got[((t - 1) * n + 1):(t * n)] .- want) <= 2.0e-4 * maximum(abs, want)
        end
        @test maximum(abs, reshape(Float64.(Array(st.kv.k)), HD, cells) .- K) <= 1.0e-5 * maximum(abs, K)
        @test maximum(abs, reshape(Float64.(Array(st.kv.v)), HD, cells) .- V) <= 1.0e-5 * maximum(abs, V)
        @test maximum(abs, reshape(Float64.(Array(st.ik)), DIM, cells) .- IK) <= 1.0e-4 * maximum(abs, IK)
    end
end

# Skipped on CUDA: 16 query heads of 256 over 2048 selected cells need 50304 bytes of workgroup memory in
# `qsa_attn_part_kernel!` for more than 4 tokens, over CUDA's 49152; the launch throws.
@testitem "an indexed attention layer that crosses 2048 cells inside a chunk equals the per-token result" setup = [Dev, TIRef] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") == "cuda" begin
    using AnviLLM, Random

    n, top, eps = 64, 2048, 1.0f-5
    cells, p0, T = 2101, 2000, 101
    rng = Xoshiro(5)
    w = ti_weights(rng; n)
    ia = ti_layer(w, DevArray; top, eps)
    K, V, IK = randn(rng, HD, cells), randn(rng, HD, cells), randn(rng, DIM, cells)
    for m in (K, V, IK)
        m[:, (p0 + 1):end] .= 0
    end
    X = DevArray(vec(randn(rng, Float32, n, T)))
    pos(p, len) = DevArray(Int32.(p:(p + len - 1)))
    rel(a, b) = maximum(abs, Float64.(a) .- Float64.(b)) / maximum(abs, Float64.(b))

    chunk = ti_state(DevArray, K, V, IK)
    yc = DevArray(zeros(Float32, n * T))
    AnviLLM.indexed_attention!(yc, ia, chunk, X, pos(p0, T), p0, T; work = AnviLLM.indexed_work(ia, chunk, yc; tokens = T))

    single = ti_state(DevArray, K, V, IK)
    ys = DevArray(zeros(Float32, n * T))
    work1 = AnviLLM.indexed_work(ia, single, ys; tokens = 1)
    function run1!(st, y, t)
        AnviLLM.indexed_attention!(view(y, ((t - 1) * n + 1):(t * n)), ia, st, view(X, ((t - 1) * n + 1):(t * n)), pos(p0 + t - 1, 1), p0 + t - 1, 1; work = work1)
        return nothing
    end
    for t in 1:T
        run1!(single, ys, t)
    end
    @test rel(Array(yc), Array(ys)) < 1.0e-4

    # A group of 16 tokens at a time (seven groups, the last short) gives the single-group chunk's result.
    grouped = ti_state(DevArray, K, V, IK)
    yg = DevArray(zeros(Float32, n * T))
    budget = 16 * cells
    AnviLLM.indexed_attention!(yg, ia, grouped, X, pos(p0, T), p0, T; work = AnviLLM.indexed_work(ia, grouped, yg; tokens = T, budget), budget)
    @test AnviLLM.ti_group(cells, T, budget) == 16
    @test rel(Array(yg), Array(yc)) < 1.0e-5
    @test rel(Array(chunk.kv.k), Array(single.kv.k)) < 1.0e-5
    @test rel(Array(chunk.ik), Array(single.ik)) < 1.0e-4
    # Positions on both sides of the boundary agree, not only the total.
    ycm, ysm = reshape(Array(yc), n, T), reshape(Array(ys), n, T)
    for t in (1, 48, 49, 50, T)
        @test rel(ycm[:, t], ysm[:, t]) < 1.0e-4
    end

    # Rolling back is rerunning from the position: the chunk's state after a rerun of its tail equals its own.
    yr = DevArray(zeros(Float32, n * T))
    for t in 50:T
        run1!(chunk, yr, t)
    end
    @test rel(reshape(Array(yr), n, T)[:, 50:T], ycm[:, 50:T]) < 1.0e-4
    @test isnothing(AnviLLM.saved_state(chunk, 0, copy))
end

# Skipped on CUDA: 16 query heads of 256 over 2048 selected cells need 50304 bytes of workgroup memory in
# `qsa_attn_part_kernel!` for more than 4 tokens, over CUDA's 49152; the launch throws.
@testitem "an indexed attention layer takes the lower cell among equal scores, for scores of either sign and every selection kernel" setup = [Dev, TIRef] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") == "cuda" begin
    using AnviLLM, Random

    n, top, eps = 64, 2048, 1.0f-5
    # 3000 cells take the one-workgroup selection; 9000 and 17000 take the multi-workgroup one (8 and 16 workgroups)
    # for up to `QSA_MULTI_T` tokens.
    for (cells, T) in ((3000, 1), (9000, 1), (9000, 5), (17000, 1), (17000, 5)), negative in (false, true)
        negative && T > 1 && continue
        rng = Xoshiro(cells + T + negative)
        w = ti_weights(rng; n)
        X = randn(rng, Float32, n, T)
        if negative
            # Every head weight is negative, so every score is at most zero.
            w = merge(w, (; proj = w.proj .* -sign.(w.proj * X)))
        end
        ia = ti_layer(w, DevArray; top, eps)
        p0 = cells - T
        K, V = randn(rng, HD, cells), randn(rng, HD, cells)
        # 100 distinct keys repeated: the cells of a key score exactly alike, and the threshold falls inside a repetition.
        IK = randn(rng, DIM, cells)
        IK[:, 1:p0] = IK[:, mod.(0:(p0 - 1), 100) .+ 1]
        ti_stage!(w, X, p0, K, V, IK, eps)
        Kd, Vd, IKd = copy(K), copy(V), copy(IK)
        for m in (Kd, Vd, IKd)
            m[:, (p0 + 1):end] .= 0
        end
        st = ti_state(DevArray, Kd, Vd, IKd)
        y = DevArray(zeros(Float32, n * T))
        work = AnviLLM.indexed_work(ia, st, y; tokens = T)
        AnviLLM.indexed_attention!(y, ia, st, DevArray(vec(X)), DevArray(Int32.(p0:(cells - 1))), p0, T; work)
        sel = reshape(Array(work.ia_sel), top, :)
        for t in 1:T
            r = p0 + t - 1
            # Score each distinct key once and copy the result to its repeats: a BLAS product may round
            # identical columns differently, which would split a group of equal scores.
            su = ti_scores(w, Float64.(X[:, t]), IK[:, [1:100; (p0 + 1):(r + 1)]], 99 + r + 1 - p0, eps)
            s = su[[mod.(0:(p0 - 1), 100) .+ 1; 100 .+ (1:(r + 1 - p0))]]
            order = sortperm(collect(zip(-s, 1:(r + 1))))
            @test s[order[top]] == s[order[top + 1]]
            distinct = sort(unique(s); rev = true)
            gap = s[order[top]] - distinct[findfirst(<(s[order[top]]), distinct)]
            @test gap > 1.0e-4 * maximum(abs, s)
            @test sort(Int.(sel[:, t])) == sort(order[1:top] .- 1)
            negative && @test all(<=(0), s)
        end
    end
end

@testitem "an indexed attention layer's decode steps allocate nothing on the device, either side of 2048 cells" setup = [Dev, TIRef] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, Random, AMDGPU

    n, top, eps = 64, 2048, 1.0f-5
    cells = 2200
    rng = Xoshiro(3)
    w = ti_weights(rng; n)
    ia = ti_layer(w, DevArray; top, eps)
    st = ti_state(DevArray, randn(rng, HD, cells), randn(rng, HD, cells), randn(rng, DIM, cells))
    x = DevArray(randn(rng, Float32, n))
    y = DevArray(zeros(Float32, n))
    work = AnviLLM.indexed_work(ia, st, y)
    pos = DevArray(Int32[0])
    step!(p) = (AnviLLM.indexed_attention!(y, ia, st, x, pos, p, 1; work); AMDGPU.synchronize())
    allocations(f) = (n0 = AMDGPU.alloc_stats.alloc_count; f(); AMDGPU.alloc_stats.alloc_count - n0)
    @test allocations(() -> DevArray(zeros(Float32, 1000))) > 0
    for p in (100, 2047, 2048, 2150)
        copyto!(pos, Int32[p])
        step!(p)
        @test allocations(() -> step!(p)) == 0
    end
end

@testitem "hyper-connection reads and writes of a chunk's tokens equal a Float64 transcription per token" setup = [Dev] begin
    using AnviLLM, Random

    rng = Xoshiro(5)
    S, n, T = 3, 48, 5
    norm_eps = 1.0f-6
    rw, norm = randn(rng, Float32, S), 1 .+ 0.2f0 .* randn(rng, Float32, n)
    mix, hw = randn(rng, Float32, S, S), randn(rng, Float32, S)
    r = AnviLLM.HCRead(DevArray(rw), DevArray(norm), norm_eps)
    h = AnviLLM.HCWrite(DevArray(mix), DevArray(hw))
    x = randn(rng, Float32, S * n * T)
    u = randn(rng, Float32, n * T)
    y = DevArray(zeros(Float32, n * T))
    read!(y, r, DevArray(x), n; tokens = T)
    xw = DevArray(copy(x))
    AnviLLM.write!(xw, h, DevArray(u), n; tokens = T)
    # A length-S sum, an RMS over n values and a few single roundings: (S + n + 4) unit
    # roundoffs, with a factor 2 for eps(Float32) = 2u, of the largest value of each token
    # (measured on the CPU backend: at most 1.6e-7, against a bound of 6.6e-6).
    tol = (S + n + 4) * Base.eps(Float32)
    close(a, b) = maximum(abs, Float64.(a) .- b) <= tol * maximum(abs, b)
    for t in 1:T
        st = [Float64.(x[((t - 1) * S + k - 1) * n .+ (1:n)]) for k in 1:S]
        s = sum(Float64(rw[k]) .* st[k] for k in 1:S)
        @test close(Array(y)[((t - 1) * n + 1):(t * n)], s ./ sqrt(sum(abs2, s) / n + Float64(norm_eps)) .* Float64.(norm))
        ut = Float64.(u[((t - 1) * n + 1):(t * n)])
        want = reduce(vcat, [sum(Float64(mix[k, i]) .* st[k] for k in 1:S) .+ Float64(hw[i]) .* ut for i in 1:S])
        @test close(Array(xw)[((t - 1) * S * n + 1):(t * S * n)], want)
    end
    @test_throws "5 tokens of 3 streams of 48 need 720" read!(y, r, DevArray(x[1:100]), n; tokens = T)
end

@testmodule NanoRef begin
    using AnviLLM, Random
    export relusq64, sigmoid64, rms64, moe_weights, moe_layer, moe_reference

    relusq64(x) = (y = max(16 * tanh(x / 16), 0.0); y * y)
    sigmoid64(x) = 1 / (1 + exp(-x))
    rms64(v, g, eps) = v ./ sqrt(sum(abs2, v) / length(v) + eps) .* g

    # Random host matrices of a latent mixture of experts: `rows × cols`, scaled so that some activations pass the clamp.
    function moe_weights(rng; n, d, F, E)
        mat(rows, cols, s = 1.0f0) = s .* randn(rng, Float32, rows, cols) ./ sqrt(Float32(cols))
        return (;
            n, d, F, E, router = mat(E, n, 2.0f0), bias = 0.05f0 .* randn(rng, Float32, E), down = mat(d, n), up = [mat(F, d, 40.0f0) for _ in 1:E],
            dn = [mat(d, F) for _ in 1:E], rnorm = 1 .+ 0.2f0 .* randn(rng, Float32, d), lup = mat(n, d), sup = mat(F, n, 40.0f0), sdown = mat(n, F),
        )
    end

    function moe_layer(w, to_device; k = 4, scale = 3.16f0)
        qw(m) = AnviLLM.QWeight(to_device(vec(permutedims(m))), AnviLLM.F32Format(), size(m, 2), size(m, 1))
        qe(ms) = AnviLLM.QWeight(to_device(reduce(vcat, [vec(permutedims(m)) for m in ms])), AnviLLM.F32Format(), size(first(ms), 2), size(first(ms), 1))
        return AnviLLM.LatentMoE(
            qw(w.router), to_device(w.bias), qw(w.down), qe(w.up), qe(w.dn), to_device(w.rnorm), qw(w.lup), AnviLLM.ReluSqFFN(qw(w.sup), qw(w.sdown)); k, scale,
        )
    end

    # llama.cpp's `build_moe` for one token in Float64: the experts and their weights, then the layer's output.
    function moe_reference(w, h, shortcut, eps; k, scale)
        f64(x) = Float64.(x)
        p = sigmoid64.(f64(w.router) * f64(shortcut))
        sel = sortperm(p .+ f64(w.bias); rev = true)[1:k]
        wts = p[sel] ./ max(sum(p[sel]), 6.103515625e-5) .* scale
        latent = f64(w.down) * f64(shortcut)
        r = sum(wts[j] .* (f64(w.dn[e]) * relusq64.(f64(w.up[e]) * latent)) for (j, e) in enumerate(sel))
        r = rms64(r, f64(w.rnorm), eps)
        shared = f64(w.sdown) * relusq64.(f64(w.sup) * f64(h))
        return sort(sel .- 1), wts, f64(w.lup) * r .+ shared
    end
end

@testitem "latent MoE routing and output equal a Float64 transcription of llama.cpp's graph" setup = [Dev, NanoRef] begin
    using AnviLLM, Random

    @test AnviLLM.relusq_clamp(100.0f0) ≈ relusq64(100.0) rtol = 1.0e-6
    @test AnviLLM.relusq_clamp(-3.0f0) == 0.0f0
    @test AnviLLM.relusq_clamp(2.0f0) ≈ relusq64(2.0) rtol = 1.0e-6

    n, d, F, E, k, scale, eps = 32, 32, 64, 12, 4, 3.16f0, 1.0f-5
    for trial in 1:6
        rng = Xoshiro(100 + trial)
        w = moe_weights(rng; n, d, F, E)
        h = randn(rng, Float32, n)
        sc = randn(rng, Float32, n)
        near_tie = trial > 3
        if near_tie
            # The experts ranked k and k + 1 by probability swap places once the bias is added: the (k + 1)-th gets the
            # k-th's probability and 2e-3 more, while no other expert's score moves.
            p = sigmoid64.(Float64.(w.router) * Float64.(sc))
            order = sortperm(p; rev = true)
            a, b = order[k], order[k + 1]
            bias = zeros(Float32, E)
            bias[b] = Float32(p[a] - p[b] + 2.0e-3)
            w = merge(w, (; bias))
        end
        moe = moe_layer(w, DevArray; k, scale)
        buf = map(len -> len isa Tuple ? DevArray(zeros(len...)) : DevArray(zeros(Float32, len)), AnviLLM.buffers(moe, nothing))
        out = DevArray(zeros(Float32, n))
        AnviLLM.latent_moe!(out, moe, DevArray(h), DevArray(sc), nothing, buf, eps, DevArray(Int32[0]), 1, (y, w, x) -> AnviLLM.matvec!(y, w, x, DevArray(Int32[0])))
        ids, wts, want = moe_reference(w, h, sc, Float64(eps); k, scale)
        got_ids = Array(buf.lm_ids)
        @test sort(Int.(got_ids)) == ids
        got_w = Dict(Int(i) => x for (i, x) in zip(got_ids, Array(buf.lm_rw)))
        p = sigmoid64.(Float64.(w.router) * Float64.(sc))
        for (j, e) in enumerate(sortperm(p .+ Float64.(w.bias); rev = true)[1:k])
            @test got_w[e - 1] ≈ wts[j] rtol = 1.0e-5
        end
        if near_tie
            order = sortperm(p; rev = true)
            # The swap happened, and the weights are the unbiased probabilities': normalizing the biased scores would differ.
            @test (order[k] - 1) ∉ ids && (order[k + 1] - 1) ∈ ids
            @test abs(got_w[order[k + 1] - 1] - p[order[k + 1]] / sum(p[sortperm(p .+ Float64.(w.bias); rev = true)[1:k]]) * scale) < 1.0e-5
        end
        @test maximum(abs, Float64.(Array(out)) .- want) ≤ 2.0e-4 * maximum(abs, want)
    end

    # Fewer than the sum floor: the experts' probabilities are all tiny, so the weights divide by the floor.
    rng = Xoshiro(9)
    w = moe_weights(rng; n, d, F, E)
    w = merge(w, (; router = fill(-1.0f0, E, n) .* 4))
    moe = moe_layer(w, DevArray; k, scale)
    buf = map(len -> len isa Tuple ? DevArray(zeros(len...)) : DevArray(zeros(Float32, len)), AnviLLM.buffers(moe, nothing))
    out = DevArray(zeros(Float32, n))
    sc = fill(10.0f0, n)
    AnviLLM.latent_moe!(out, moe, DevArray(randn(rng, Float32, n)), DevArray(sc), nothing, buf, eps, DevArray(Int32[0]), 1, (y, w, x) -> AnviLLM.matvec!(y, w, x, DevArray(Int32[0])))
    p = sigmoid64.(Float64.(w.router) * Float64.(sc))
    @test sum(sort(p; rev = true)[1:k]) < 6.1035e-5
    @test Array(buf.lm_rw) ≈ sort(p; rev = true)[1:k] ./ 6.103515625e-5 .* scale rtol = 1.0e-4
end

@testitem "latent_moe! over 1 to COLS_MAX positions: each dense product within rounding of a Float64 product, the routing a Float64 routing's where the scores' gap allows" setup = [Dev, NanoRef] begin
    using AnviLLM, GGUFForge, KernelAbstractions, Random

    A = AnviLLM
    E, k, scale, eps = 12, 4, 3.16f0, 1.0f-5
    u = Base.eps(Float32) / 2
    # A term of a product rounds at most four times relative to the Float64 product of the weight's dequantized value
    # with the input, and a sum of K terms in any order K - 1 times: |y - ref| <= γ(K + 4) Σ |w x|.
    γ(n) = n * u / (1 - n * u)
    f64(x) = Float64.(x)
    backend = KernelAbstractions.get_backend(DevArray(zeros(Float32, 1)))

    # Q8_0 rows of `m` (`rows × cols`) and their dequantized values, scale `max |v| / 127` per block of 32.
    function q8(m)
        rows, cols = size(m)
        raw = UInt8[]
        deq = zeros(rows, cols)
        for r in 1:rows, b in 0:(cols ÷ 32 - 1)
            v = m[r, (32b + 1):(32b + 32)]
            s = Float16(maximum(abs, v) / 127)
            q = round.(Int8, clamp.(v ./ Float32(s), -127, 127))
            h = reinterpret(UInt16, s)
            append!(raw, (h % UInt8, (h >> 8) % UInt8), reinterpret(UInt8, q))
            deq[r, (32b + 1):(32b + 32)] = Float64(s) .* q
        end
        return A.QWeight(DevArray(collect(reinterpret(A.weight_eltype(A.Q8_0Format()), raw))), A.Q8_0Format(), cols, rows), deq
    end
    f32(m) = A.QWeight(DevArray(vec(permutedims(m))), A.F32Format(), size(m, 2), size(m, 1))
    qe(ms) = A.QWeight(DevArray(reduce(vcat, [vec(permutedims(m)) for m in ms])), A.F32Format(), size(first(ms), 2), size(first(ms), 1))
    segments(w, T) = A.cols_schedule(w.fmt, w.K, w.M, T, backend).SK

    # Each product, column by column, against the Float64 product of `W` with the input the kernel had.
    within(got, W, x, K, M, T; extra = zeros(M * T)) = all(1:T) do t
        xt = f64(x[((t - 1) * K + 1):(t * K)])
        e = extra[((t - 1) * M + 1):(t * M)]
        all(abs.(got[((t - 1) * M + 1):(t * M)] .- (W * xt .+ e)) .<= γ(K + 4 + !iszero(e)) .* (abs.(W) * abs.(xt) .+ abs.(e)))
    end

    # The products of a prompt chunk, through the state's own `chunk_matmul!`.
    m = load_model(read_gguf(A.nemochonk_synthetic(; seed = 5)), DevArray; warm = false, nctx = 64)
    st = ModelState(m, DevArray; nctx = 64, chunk = A.COLS_MAX)
    pre = st.pre

    rng = Xoshiro(7)
    checked, total, last_moe = zeros(Int, 2), zeros(Int, 2), Ref{Any}(nothing)
    # Small rows; and rows long enough that every dense product but the latent up projection and the shared down projection
    # (at most 128 values) splits each row among segments. The long rows' router is scaled down and their bias spread out:
    # the logits' bound grows with the row, and the k-th and (k + 1)-th scores must still be more than twice it apart for
    # the routing to be checked. Its choice then follows mostly the bias (logits near 0.1 against a bias spread of 0.5), so the
    # small case is the one whose routing catches a column mixed up in the logits.
    for (case, (n, d, F, trials)) in enumerate(((32, 32, 64, 3), (4096, 64, 128, 1))), trial in 1:trials, T in 1:A.COLS_MAX
        w = moe_weights(rng; n, d, F, E)
        n > 1024 && (w = merge(w, (; router = w.router ./ 16, bias = 0.5f0 .* randn(rng, Float32, E))))
        # The dense weights as Nano stores them: the router in F32, the latent projections and the shared block in Q8_0.
        (down, Wdown), (lup, Wlup), (sup, Wsup), (sdown, Wsdown) = q8(w.down), q8(w.lup), q8(w.sup), q8(w.sdown)
        moe = A.LatentMoE(f32(w.router), DevArray(w.bias), down, qe(w.up), qe(w.dn), DevArray(w.rnorm), lup, A.ReluSqFFN(sup, sdown); k, scale)
        last_moe[] = moe
        n > 1024 && @test all(wt -> segments(wt, T) > 1, (moe.router, down, sup))
        buf = map(len -> len isa Tuple ? DevArray(zeros(len...)) : DevArray(zeros(Float32, len)), A.buffers(moe, nothing; tokens = T))
        h, sc = randn(rng, Float32, n * T), randn(rng, Float32, n * T)
        out = DevArray(zeros(Float32, n * T))
        A.latent_moe!(out, moe, DevArray(h), DevArray(sc), nothing, buf, eps, DevArray(Int32[0]), T, A.chunk_products(pre, T))
        host(v, len) = Array(v)[1:len]
        logits, ids, rw = host(buf.lm_logits, E * T), host(buf.lm_ids, k * T), host(buf.lm_rw, k * T)
        latent, acc, shared, sact = host(buf.lm_latent, d * T), host(buf.lm_acc, d * T), host(buf.lm_shared, n * T), host(buf.lm_sact, F * T)

        Wr = f64(w.router)
        @test within(logits, Wr, sc, n, E, T)
        @test within(latent, Wdown, sc, n, d, T)
        @test within(shared, Wsdown, sact, F, n, T)
        @test within(Array(out), Wlup, acc, d, n, T; extra = f64(shared))
        # The activations: `relusq_clamp` changes by at most 32 max(tanh sech²) = 64 / (3√3) < 12.32 times the change of its
        # argument. Its Float32 evaluation is allowed 8u of the exact value, an empirical allowance (measured 4.1u on the
        # CPU over 2e6 points; a device's tanh may differ).
        @test all(1:T) do t
            ht = f64(h[((t - 1) * n + 1):(t * n)])
            ref = relusq64.(Wsup * ht)
            all(abs.(sact[((t - 1) * F + 1):(t * F)] .- ref) .<= 12.32 .* γ(n + 4) .* (abs.(Wsup) * abs.(ht)) .+ 8u .* ref)
        end

        for t in 1:T
            sct = f64(sc[((t - 1) * n + 1):(t * n)])
            δ = maximum(γ(n + 4) .* (abs.(Wr) * abs.(sct)))
            p = sigmoid64.(Wr * sct)
            score = p .+ f64(w.bias)
            order = sortperm(score; rev = true)
            sel = sort(order[1:k] .- 1)
            got = ids[((t - 1) * k + 1):(t * k)]
            total[case] += 1
            # A score is within δ / 4 + 6u of the Float64 score (the sigmoid's slope is at most 1/4; its Float32
            # evaluation is allowed 4u, an empirical allowance (measured 1.5u on the CPU; a device's exp may differ); the
            # bias's addition one rounding), which is at most δ once δ >= 8u: the choice can differ only where the k-th and
            # (k + 1)-th scores are within 2δ.
            score[order[k]] - score[order[k + 1]] > 2 * max(δ, 8u) || continue
            checked[case] += 1
            @test sort(Int.(got)) == sel
            # The weights p / Σp * scale, each p within ε = δ / 4 + 4u, and k + 3 roundings of the quotient.
            ε = δ / 4 + 4u
            S = sum(p[order[1:k]])
            for (j, e) in enumerate(got)
                ref = p[e + 1] / S * scale
                @test abs(rw[(t - 1) * k + j] - ref) <= scale * (ε / S + p[e + 1] * k * ε / S^2) + (k + 3) * u * ref
            end
            # The experts are the per-position kernels on the position's latent vector, choice and weights: bit for bit.
            a = DevArray(zeros(Float32, F * k))
            col(v, w) = DevArray(v[((t - 1) * w + 1):(t * w)])
            A.matvec_gather!(moe.up_exps.fmt, a, moe.up_exps.data, col(latent, d), col(ids, k), d, F, 0)
            a .= A.relusq_clamp.(a)
            r = DevArray(zeros(Float32, d))
            A.matvec_gather_routed!(moe.down_exps.fmt, DevArray(zeros(Float32, d * k)), r, moe.down_exps.data, a, col(ids, k), col(rw, k), F, d, F)
            A.rmsnorm!(r, r, moe.routed_norm, eps, d)
            @test Array(r) == acc[((t - 1) * d + 1):(t * d)]
        end
    end
    # Most positions' choice is checked, in each case.
    @test all(checked .>= 0.9 .* total)

    # The rows per lane of an F32 product change between 5 and 6 columns, and with them, for some row counts, the segments
    # per row and so the order of a column's sums. At such a row count the 11 columns of a chunk split 5 | 6 and 6 | 5
    # give each column's product from a launch of 5 and one of 6: each within the bound, and not the same bits.
    K = 4096
    M = findfirst(M -> A.cols_schedule(A.F32Format(), K, M, 5, backend).SK != A.cols_schedule(A.F32Format(), K, M, 6, backend).SK, 1:2048)
    @test !isnothing(M)
    W = randn(rng, Float32, M, K) ./ sqrt(Float32(K))
    router = f32(W)
    x = randn(rng, Float32, 11K)
    ys = map(((5, 6), (6, 5))) do split
        y = zeros(Float32, 11M)
        c = 0
        for T in split
            yT = DevArray(zeros(Float32, M * T))
            A.chunk_products(pre, T)(yT, router, DevArray(x[(c * K + 1):((c + T) * K)]))
            y[(c * M + 1):((c + T) * M)] = Array(yT)
            c += T
        end
        @test within(y, f64(W), x, K, M, 11)
        y
    end
    @test ys[1] != ys[2]

    @test_throws "9 positions are not in 1:8" A.latent_moe!(DevArray(zeros(Float32, 9 * 32)), last_moe[], nothing, nothing, nothing, (;), eps, nothing, 9, nothing)
    release!(st)
    release!(m)
end


@testitem "predict_next! reads the streams with the next layer's read and gives its router's experts of largest sigmoid score plus bias" setup = [Dev, NanoRef] begin
    using AnviLLM, Random

    n, S, E, npred, P, T, scale, eps = 32, 3, 12, 6, 3, 4, 3.16f0, 1.0f-5
    rng = Xoshiro(41)
    router = randn(rng, Float32, E, n) ./ sqrt(Float32(n))
    bias = 0.05f0 .* randn(rng, Float32, E)
    w, norm = 0.4f0 .+ 0.1f0 .* randn(rng, Float32, S), 1 .+ 0.2f0 .* randn(rng, Float32, n)
    x = randn(rng, Float32, S * n * T)
    read = AnviLLM.HCRead(DevArray(w), DevArray(norm), eps)
    qr = AnviLLM.QWeight(DevArray(vec(permutedims(router))), AnviLLM.F32Format(), n, E)
    pred = DevArray(fill(Int32(-7), npred * T))
    pred_rw = DevArray(zeros(Float32, npred * T))
    logits, xn = DevArray(zeros(Float32, E)), DevArray(zeros(Float32, n))
    predict(P) = AnviLLM.predict_next!(pred, pred_rw, logits, xn, read, qr, DevArray(bias), scale, DevArray(x), n, npred, P, DevArray(Int32[0]))
    predict(P)
    got, got_rw = Array(pred), Array(pred_rw)
    for t in 1:P
        streams = reshape(Float64.(x[((t - 1) * S * n + 1):(t * S * n)]), n, S)
        p = sigmoid64.(Float64.(router) * rms64(streams * Float64.(w), Float64.(norm), Float64(eps)))
        best = sortperm(p .+ Float64.(bias); rev = true)[1:npred]
        r = ((t - 1) * npred + 1):(t * npred)
        @test got[r] == best .- 1
        # The weights `route_sigmoid_topk!` gives, though only the choice is fetched ahead.
        @test got_rw[r] ≈ p[best] ./ sum(p[best]) .* scale rtol = 1.0e-4
    end
    # Positions past `P` are not predicted.
    @test all(==(-7), got[(P * npred + 1):end])
    predict(0)
    @test Array(pred) == got
end

@testitem "routed layers predict the next routed layer; the last one and a draft head's layers predict nothing" begin
    using AnviLLM

    struct NoHost <: AnviLLM.OffloadHost end
    pool = AnviLLM.ExpertPool(UInt8[], UInt8[], 1, 1, 2, 1)
    layer(i; bias = Float32[i]) = AnviLLM.ExpertLayer(NoHost(), i, 16i, pool, UInt8[], UInt8[], UInt8[], 0, 0, 0, Float32[i, i], Float32[i], Float32(i), bias, 4)
    off = (; layers = [layer(0), layer(1), layer(2)], heads = [layer(3)], plan = (; predict = true))
    AnviLLM.link_layers!(off)
    for (a, b) in zip(off.layers, off.layers[2:end])
        @test a.has_next
        @test a.next_router === b.router && a.next_bias === b.bias && a.next_escale === b.escale && a.next_prenorm === b.prenorm
    end
    @test !last(off.layers).has_next && !only(off.heads).has_next
    @test AnviLLM.predicted_positions(last(off.layers), 1) == 0 && !AnviLLM.predicts(only(off.heads), 1)
    @test_throws "differ in the types" AnviLLM.link_layers!((; layers = [layer(0), layer(1; bias = nothing)], heads = [], plan = (; predict = true)))
    # An offload that does not predict links nothing.
    off = (; layers = [layer(0), layer(1)], heads = [], plan = (; predict = false))
    AnviLLM.link_layers!(off)
    @test !any(l -> l.has_next, off.layers) && !AnviLLM.predicts(first(off.layers), 1)
    # Unless `load_model` is told, a nemochonk model does not predict and the other recipes' models do.
    @test !AnviLLM.predicts_experts(Val(:nemochonk))
    @test all(a -> AnviLLM.predicts_experts(Val(a)), (:qwen35moe, :gemma4, :qwen4exp))
end

@testitem "the nemochonk trunk links its routed layers once all are built, and not without prediction" begin
    using AnviLLM

    struct NoHost <: AnviLLM.OffloadHost end
    pool = AnviLLM.ExpertPool(UInt8[], UInt8[], 1, 1, 2, 1)
    for predict in (true, false)
        off = (; layers = AnviLLM.ExpertLayer[], heads = AnviLLM.ExpertLayer[], plan = (; predict))
        # Blocks 0-2 have no experts; 3-5 are routed, as in the synthetic file.
        function block(L)
            if L >= 3
                l = AnviLLM.ExpertLayer(NoHost(), L - 3, 16(L - 3), pool, UInt8[], UInt8[], UInt8[], 0, 0, 0, Float32[L], Float32[L], Float32(L), Float32[L], 4)
                push!(off.layers, l)
                @test !l.has_next
            end
            return L
        end
        @test AnviLLM.nemochonk_trunk(block, 6, (off, nothing)) == 0:5
        @test [l.has_next for l in off.layers] == (predict ? [true, true, false] : [false, false, false])
        predict && @test off.layers[1].next_router === off.layers[2].router
    end
    @test AnviLLM.nemochonk_trunk(identity, 2, nothing) == [0, 1]
end

@testitem "a direct break's prefetch neither evicts the break's experts or pending fills, nor waits, at the smallest pool" begin
    using AnviLLM

    E, k, nslots = 8, 2, 4
    struct NoDevice <: AbstractVector{UInt8} end
    Base.size(::NoDevice) = (0,)
    pool = AnviLLM.ExpertPool(NoDevice(), NoDevice(), 16, 16, nslots, 1)
    tab = fill(Int32(-1), 2E)
    lck = ReentrantLock()
    # An upload queue that nothing serves: every fill stays pending, and waiting for one would never return.
    u = AnviLLM.Uploader(lck, Threads.Condition(lck), Any[], Any[], false, Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), current_task(), tab, nothing, zeros(Int, 2, 2), nothing)
    off = AnviLLM.ExpertOffload(
        AnviLLM.ExpertPool[pool], AnviLLM.ExpertLayer[], zeros(Int32, 2E), E, k, 0, u, Int32[], Int32[], Int32[], Int32[],
        -1, zeros(Int32, 4), (; tab), 0, false, AnviLLM.OffloadStats(2), nothing, 0, Any[],
        0, nothing, Threads.Atomic{Int}(0), false, nothing, zeros(Int32, 2E), zeros(Int32, E), Int32[], false, 0, 0, true, nothing, Ptr{UInt8}[], nothing,
        (; predict = true), AnviLLM.ExpertLayer[], zeros(Int8, 2E), fill(false, 2E), 0,
    )
    bytes = zeros(UInt8, 16E)
    for i in 0:1
        push!(off.layers, AnviLLM.ExpertLayer(off, i, i * E, pool, bytes, bytes, bytes, 16, 0, 16, nothing, nothing, nothing, nothing, 4))
    end
    off.layers[1].has_next = true
    layer, nxt = off.layers
    @test !off.live
    # Layer 0's break demands experts 3 and 5, which take two slots; the prediction for layer 1 has 3 ranks fetched ahead
    # and finds two slots left.
    off.epoch += 1
    hsids = zeros(Int32, k)
    AnviLLM.claim_slots!(off, layer, Int32[3, 5], hsids, k)
    demanded = Int.(hsids .+ 1)
    off.stats = AnviLLM.OffloadStats(2)
    t = @elapsed AnviLLM.prefetch_ahead!(off, layer, Int32[0, 1, 2, 6], 1)
    s = off.stats
    @test s.prefetch_requested == 3 && s.prefetch_issued == 2 && s.prefetch_dropped == 1
    @test t < 1
    @test pool.key_of[demanded] == [3, 5]
    @test sort(pool.key_of[setdiff(1:nslots, demanded)]) == [E + 0, E + 1]
    @test all(==(1), pool.pending)
    @test all(==(off.epoch), pool.stamp)
    # The next break: layer 1 demands a predicted expert, a hit on its pending fill; an expert of layer 0 that is in a slot
    # stays there although an earlier position's miss needs a slot.
    off.epoch += 1
    pool.pending .= 0
    AnviLLM.claim_slots!(off, nxt, Int32[1, 7], hsids, k)
    @test pool.key_of[hsids[1] + 1] == E + 1
    @test off.stats.demand_hits == 1 && off.stats.demand_misses == 1
    off.epoch += 1
    pool.pending .= 0
    keep = findfirst(==(E + 7), pool.key_of)
    # The slot that keeps expert 7 is the least recently used: without the break's marks, the miss of expert 4 would take it.
    AnviLLM.cool!(pool, keep)
    AnviLLM.claim_slots!(off, nxt, Int32[4, 7], hsids, k)
    @test hsids[2] + 1 == keep
end

@testmodule FakeOffload begin
    using AnviLLM, KernelAbstractions

    export FakeSlots, fake_offload, close_fake!, demand!

    # A backend whose copies to the "device" are host copies that have finished when they return, so that the offload's
    # upload and read tasks run on the CPU.
    struct FakeBackend <: KernelAbstractions.Backend end
    struct FakeSlots <: AbstractVector{UInt8}
        data::Vector{UInt8}
    end
    Base.size(s::FakeSlots) = size(s.data)
    Base.getindex(s::FakeSlots, i::Int) = s.data[i]
    AnviLLM.copy_to_device_async!(dst::FakeSlots, offset::Integer, src::Ptr, nbytes::Integer) =
        (GC.@preserve dst unsafe_copyto!(pointer(dst.data) + offset, Ptr{UInt8}(src), nbytes); nothing)
    AnviLLM.event_create(::FakeBackend) = nothing
    AnviLLM.event_record!(::FakeBackend, ev) = nothing
    AnviLLM.event_done(::FakeBackend, ev) = true
    AnviLLM.event_destroy!(::FakeBackend, ev) = nothing

    # An offload of `L` routed layers of `E` experts (`len` bytes each of gate, up and down), `k` chosen per position and
    # `npred` predicted, sharing one pool of `nslots` slots; each layer but the last predicts the next. With `tier`
    # (`L × E`, `TIER_HOST` or `TIER_DISK`), the experts are read from a store: the host tier's from host memory, the disk
    # tier's from a file. With `trace`, the upload task keeps the times of each read from the disk tier.
    function fake_offload(; E = 8, k = 1, npred = 2, nslots = 8, L = 2, len = 16, tier = nothing, trace = false)
        nkeys = L * E
        mail = AnviLLM.Mailbox(zeros(Int32, AnviLLM.MAIL_WORDS), nothing, UInt32[0, 0], fill(Int32(-1), nkeys), nothing)
        store = nothing
        if !isnothing(tier)
            path, io = mktemp()
            write(io, rand(UInt8, 3 * len * nkeys))
            close(io)
            at = [(l - 1) * 3 * len * E for l in 1:L]
            host_at = fill(-1, L, E)
            nhost = 0
            for l in 1:L, e in 1:E
                tier[l, e] == AnviLLM.TIER_HOST || continue
                host_at[l, e] = nhost
                nhost += 3 * len
            end
            lens = fill(len, L)
            store = AnviLLM.ExpertStore(
                FakeBackend(), path, open(path), at, at .+ len * E, at .+ 2 * len * E, lens, lens, lens, tier, host_at,
                zeros(UInt8, nhost), [zeros(UInt8, 3 * len) for _ in 1:2], false, fill((nothing, nothing, nothing), L),
                0, Dict{AnviLLM.DiskSrc, NTuple{4, Int}}(), 0, 0,
            )
        end
        u = AnviLLM.Uploader(FakeBackend(), mail.tab; store, trace)
        pool = AnviLLM.ExpertPool(FakeSlots(zeros(UInt8, 2 * len * (nslots + 1))), FakeSlots(zeros(UInt8, len * (nslots + 1))), 2 * len, len, nslots, 1)
        off = AnviLLM.ExpertOffload(
            AnviLLM.ExpertPool[pool], AnviLLM.ExpertLayer[], zeros(Int32, nkeys), E, k, 0, u, zeros(Int32, 64), zeros(Int32, 64),
            zeros(Int32, 64), zeros(Int32, E), -1, zeros(Int32, npred), mail, 0, false, AnviLLM.OffloadStats(L), nothing, npred, Any[],
            0, nothing, Threads.Atomic{Int}(0), false, FakeBackend(), zeros(Int32, nkeys), zeros(Int32, E), Int32[], false, 0, 0,
            false, nothing, Ptr{UInt8}[], store, (; predict = true), AnviLLM.ExpertLayer[], zeros(Int8, nkeys), fill(false, nkeys), 0,
        )
        bytes = rand(UInt8, len * E)
        for i in 0:(L - 1)
            push!(off.layers, AnviLLM.ExpertLayer(off, i, i * E, pool, bytes, bytes, bytes, len, len, len, nothing, nothing, nothing, nothing, npred))
            i < L - 1 && (off.layers[end].has_next = true)
        end
        return off
    end

    function close_fake!(off)
        AnviLLM.close_uploader!(off.uploader)
        isnothing(off.store) || (close(off.store.io); rm(off.store.path))
        return nothing
    end

    # A direct break of one position of `layer` that chooses the experts `ids` and, for a layer that predicts, predicts
    # `pred` for the next one: the host's part of `start_break!` after the read-back, then `finish_break!`.
    function demand!(off, layer, ids; pred = Int32[])
        length(pred) == (layer.has_next ? layer.npred : 0) || error("a layer that predicts needs its prediction, another none")
        off.epoch += 1
        off.stats.breaks += 1
        off.positions = 1
        AnviLLM.note_prediction!(off, layer, ids)
        n = length(ids)
        AnviLLM.claim_slots!(off, layer, ids, off.hsids, n)
        copyto!(off.hpred, pred)
        AnviLLM.finish_break!(layer, (; sids = FakeSlots(zeros(UInt8, 4n))), 1)
        return nothing
    end
end

@testitem "the offload counts demanded uploads by tier, layer and cause, and the causes outlive a reset of the statistics" setup = [FakeOffload] begin
    using AnviLLM

    E = 8
    H, D = AnviLLM.TIER_HOST, AnviLLM.TIER_DISK
    # Layer 0's experts are in the host tier; layer 1's first half too, its second half on disk.
    tier = [fill(H, 1, E); fill(H, 1, E ÷ 2) fill(D, 1, E ÷ 2)]
    off = fake_offload(; E, tier)
    l0, l1 = off.layers
    pool = only(off.pools)
    s() = off.stats
    consistent() = s().demand_host + s().demand_disk == s().demand_misses && sum(s().miss_cause) == sum(s().miss_layer) == s().demand_misses
    try
        # Nothing was ever in a slot: every miss is cold. Each break of layer 0 fetches the first rank of its prediction
        # ahead, from the host tier; layer 1 misses experts 4 and 5, on disk.
        demand!(off, l0, Int32[0]; pred = Int32[2, 3])
        demand!(off, l1, Int32[4])
        demand!(off, l0, Int32[1]; pred = Int32[3, 2])
        demand!(off, l1, Int32[5])
        @test s().demand_misses == 4 && s().prefetch_issued == 2 && iszero(s().demand_hits)
        @test s().miss_cause[:, AnviLLM.MISS_COLD] == [2, 2] && sum(s().miss_cause) == 4
        @test s().miss_layer == [2 0; 0 2] && s().demand_disk == 2
        @test iszero(s().reread)
        @test consistent()
        AnviLLM.wait_idle!(off.uploader)

        # `refill!` empties every slot, and their experts are noted as gone that way.
        resident = sort(filter(>=(0), pool.key_of))
        @test resident == [0, 1, E + 2, E + 3, E + 4, E + 5]
        off.epoch += 1
        AnviLLM.refill!(off, pool)
        AnviLLM.reclaim!(off, true)
        @test all(<(0), pool.key_of) && sort(filter(>=(0), pool.last_key)) == resident
        @test all(k -> off.gone[k + 1] == AnviLLM.GONE_LRU, resident)
        # A prefetch of expert 1 of layer 1 then takes the least recently used of those slots: its expert is noted as
        # gone for a prefetch.
        v = first(AnviLLM.victim(pool, off.epoch))
        taken = pool.last_key[v]
        AnviLLM.prefetch_ahead!(off, l0, Int32[1, 0], 1)
        @test pool.key_of[v] == E + 1 && pool.last_key[v] == -1
        @test off.gone[taken + 1] == AnviLLM.GONE_PREFETCH
        @test all(k -> off.gone[k + 1] == AnviLLM.GONE_LRU, setdiff(resident, taken))
        AnviLLM.wait_idle!(off.uploader)

        # A reset starts the counts again; the causes stay.
        AnviLLM.reset_offload_stats!(off)
        @test iszero(s().demand_misses) && iszero(s().miss_cause) && iszero(s().miss_layer)
        # The expert the prefetch displaced. Layer 1's prediction does not name it, and layer 0 has none.
        taken < E ? demand!(off, l0, Int32[taken]; pred = Int32[1, 0]) : demand!(off, l1, Int32[taken - E])
        @test s().miss_cause[taken ÷ E + 1, AnviLLM.MISS_PREFETCH] == 1 && s().demand_misses == 1
        # An expert of layer 0 that `refill!` emptied; the break predicts an expert of layer 1 that `refill!` emptied too,
        # in the second rank, which is not fetched ahead.
        lru = first(setdiff(0:1, taken))
        skipped = taken == E + 4 ? 5 : 4
        demand!(off, l0, Int32[lru]; pred = Int32[0, skipped])
        @test s().miss_cause[1, AnviLLM.MISS_LRU] == 1
        demand!(off, l1, Int32[skipped])
        @test s().miss_cause[2, AnviLLM.MISS_PRED_SKIPPED] == 1
        # Both disk-tier experts were read before the reset.
        @test s().reread == 1 + (taken in (E + 4, E + 5))
        @test s().demand_misses == 3 && consistent()
        AnviLLM.wait_idle!(off.uploader)
        # `offload_stats` returns copies of the counts.
        @test offload_stats(off).miss_cause == s().miss_cause && offload_stats(off).miss_cause !== s().miss_cause
    finally
        close_fake!(off)
    end
end

@testitem "a demanded expert whose prefetch is under way is counted late, and a wait for every upload is counted" setup = [FakeOffload] begin
    using AnviLLM

    off = fake_offload()
    l0, l1 = off.layers
    u = off.uploader
    try
        demand!(off, l0, Int32[0]; pred = Int32[2, 3])
        AnviLLM.wait_idle!(u)
        # The upload task waits for the lock the test holds, so the prefetch is pending when layer 1 demands it.
        off.epoch += 1
        lock(u.lock)
        try
            AnviLLM.prefetch_ahead!(off, l0, Int32[5, 6], 1)
            off.epoch += 1
            AnviLLM.claim_slots!(off, l1, Int32[5], off.hsids, 1)
        finally
            unlock(u.lock)
        end
        AnviLLM.wait_slots!(off)
        @test off.stats.late_prefetch == 1 && off.stats.demand_hits == 1 && off.stats.demand_misses == 1
        @test iszero(off.stats.idle_waits)
        AnviLLM.wait_idle!(u)

        # Every slot is being filled: a demanded expert waits for every upload once, then finds none free.
        pool = only(off.pools)
        pool.pending .= 1
        off.epoch += 1
        @test_throws "too few for the experts one step needs" AnviLLM.claim_slots!(off, l1, Int32[7], off.hsids, 1)
        @test off.stats.idle_waits == 1 && off.stats.idle_ns >= 0
        pool.pending .= 0
    finally
        close_fake!(off)
    end
end

@testitem "each disk-tier read splits into waiting, pread and upload, and direct breaks' waits add up per layer" setup = [FakeOffload] begin
    using AnviLLM

    E = 8
    H, D = AnviLLM.TIER_HOST, AnviLLM.TIER_DISK
    tier = [fill(H, 1, E); fill(H, 1, E ÷ 2) fill(D, 1, E ÷ 2)]
    off = fake_offload(; E, tier, trace = true)
    l0, l1 = off.layers
    try
        for (a, b) in ((0, 4), (1, 5), (2, 6), (3, 7))
            demand!(off, l0, Int32[a]; pred = Int32[2, 3])
            demand!(off, l1, Int32[b])
        end
        AnviLLM.wait_idle!(off.uploader)
        s = offload_stats(off)
        @test s.demand_disk == 4 && length(s.reads) == 4
        @test sort([r.key for r in s.reads]) == E .+ (4:7)
        @test all(r -> r.demand && r.queue_ns >= 0 && r.pread_ns > 0 && r.upload_ns >= 0, s.reads)
        @test all(r -> r.queue_ns + r.pread_ns + r.upload_ns == r.total_ns, s.reads)
        @test s.lat_ns[AnviLLM.MISS_DISK, 2] == sum(r -> r.upload_ns, s.reads)
        @test s.lat_ns[AnviLLM.MISS_HOST, 2] > 0 && s.lat_ns[AnviLLM.MISS_HOST, 1] > 0 && iszero(s.lat_ns[AnviLLM.MISS_DISK, 1])
        # Every break here is direct: the per-layer waits are the whole wait.
        @test sum(off.stats.wait_layer_ns) == off.stats.wait_ns > 0
        @test all(>(0), off.stats.wait_layer_ns)
        AnviLLM.reset_offload_stats!(off)
        s = offload_stats(off)
        @test isempty(s.reads) && iszero(s.lat_ns) && iszero(s.wait_layer_ns)
        # A full trace fails the upload task at the next read from the disk tier, rather than growing.
        pool = only(off.pools)
        off.epoch += 1
        AnviLLM.refill!(off, pool)
        AnviLLM.reclaim!(off, true)
        resize!(off.uploader.reads, AnviLLM.DISK_READS_MAX)
        @test_throws "the trace of disk-tier reads holds" demand!(off, l1, Int32[4])
    finally
        close_fake!(off)
    end

    # Without tracing, the times are summed and no read is kept.
    off = fake_offload(; E, tier)
    l0, l1 = off.layers
    try
        demand!(off, l0, Int32[0]; pred = Int32[2, 3])
        demand!(off, l1, Int32[4])
        AnviLLM.wait_idle!(off.uploader)
        s = offload_stats(off)
        @test isnothing(s.reads) && s.demand_disk == 1 && s.lat_ns[AnviLLM.MISS_DISK, 2] > 0
        AnviLLM.reset_offload_stats!(off)
        @test isnothing(offload_stats(off).reads)
    finally
        close_fake!(off)
    end
end

@testitem "on_disk tells the experts that are only in the store's file" begin
    using AnviLLM

    store = (; tier = [AnviLLM.TIER_STATIC AnviLLM.TIER_HOST AnviLLM.TIER_DISK; AnviLLM.TIER_DISK AnviLLM.TIER_HOST AnviLLM.TIER_HOST])
    @test [AnviLLM.on_disk(store, l, e) for l in 1:2, e in 0:2] == [false false true; true false false]
    @test !AnviLLM.on_disk(nothing, 1, 0)
end

@testitem "latent_moe! with offloaded experts publishes the router's choice, predicts the next layer's experts into their own buffer, then waits" begin
    using AnviLLM

    function find_def(e, name)
        e isa Expr || return nothing
        e.head === :function && e.args[1] isa Expr && (e.args[1].args[1] === name) && return e
        for a in e.args
            r = find_def(a, name)
            isnothing(r) || return r
        end
        return nothing
    end
    # The calls among `names` in source order, a dense product `mm!(y, moe.w, x)` as `:w`.
    function calls_in_order!(out, e, names)
        e isa Expr || return out
        if e.head === :call && e.args[1] in names
            p = e.args[1] === :mm! ? e.args[3] : nothing
            push!(out, Meta.isexpr(p, :.) && p.args[1] === :moe ? p.args[2].value : e.args[1])
        end
        foreach(a -> calls_in_order!(out, a, names), e.args)
        return out
    end
    has_expr(e, x) = e == x || (e isa Expr && any(a -> has_expr(a, x), e.args))
    # `pred = v` as a named tuple's field.
    field(v) = Expr(:kw, :pred, v)
    src = Meta.parseall(read(joinpath(pkgdir(AnviLLM), "src", "latent_moe.jl"), String))
    def = find_def(src, :latent_moe!)
    @test !isnothing(def)
    # The router before the publication; the latent projection and the shared block between the prediction and the wait.
    names = (:mm!, :offload_publish!, :predict_next!, :relusq_ffn!, :offload_break!)
    @test calls_in_order!(Symbol[], def, names) == [:router, :offload_publish!, :predict_next!, :latent_down, :relusq_ffn!, :offload_break!, :latent_up]
    # The break reads the prediction from `lm_pred`, never from the ids the layer chose.
    @test has_expr(def, field(:(buf.lm_pred)))
    @test !has_expr(def, field(:(buf.lm_ids)))
end

@testitem "chunked prefill with the tiered store publishes before the latent projection and waits after the shared FFN" begin
    using AnviLLM

    function find_def(e, name)
        e isa Expr || return nothing
        e.head === :function && e.args[1] isa Expr && (e.args[1].args[1] === name) && return e
        for a in e.args
            r = find_def(a, name)
            isnothing(r) || return r
        end
        return nothing
    end
    has_expr(e, x) = e == x || (e isa Expr && any(a -> has_expr(a, x), e.args))
    # The calls among `names` in source order (not those in their arguments), a product of `moe.latent_down` as `:latent_down`.
    function calls_in_order!(out, e, names)
        e isa Expr || return out
        e.head === :call && e.args[1] in names && return push!(out, has_expr(e, :(moe.latent_down)) ? :latent_down : e.args[1])
        foreach(a -> calls_in_order!(out, a, names), e.args)
        return out
    end
    src = Meta.parseall(read(joinpath(pkgdir(AnviLLM), "src", "nano_blocks.jl"), String))
    def = find_def(src, :chunk_latent_moe!)
    @test !isnothing(def)
    names = (:route_sigmoid_topk!, :start_break!, :chunk_matmul!, :relusq_ffn!, :finish_break!, :offload_break!, :remap_tiles!, :matmul_experts!)
    # The latent projection and the shared FFN run while the uploads the break started go on; the experts' products after the wait.
    @test calls_in_order!(Symbol[], def, names) == [
        :route_sigmoid_topk!, :start_break!, :latent_down, :relusq_ffn!, :finish_break!, :remap_tiles!, :matmul_experts!, :matmul_experts!, :chunk_matmul!,
    ]
    # Only an offloaded block's buffers have `lm_e2s`: every read of it is behind `isnothing(moe.offload) ||`.
    guarded(e) = Meta.isexpr(e, :||) && e.args[1] == :(isnothing(moe.offload))
    count_reads(e) = e == :(b.lm_e2s) ? 1 : (e isa Expr && !guarded(e) ? sum(count_reads, e.args; init = 0) : 0)
    @test has_expr(def, :(b.lm_e2s))
    @test iszero(count_reads(def))
    # A direct break is the two halves in order.
    def = find_def(Meta.parseall(read(joinpath(pkgdir(AnviLLM), "src", "offload.jl"), String)), :run_break!)
    @test calls_in_order!(Symbol[], def, (:start_break!, :finish_break!, :wait_slots!, :stream_sync!)) == [:start_break!, :finish_break!]
end

@testitem "an indexed attention layer rejects a query, key or value norm" setup = [Dev, TIRef] begin
    using AnviLLM, Random

    rng = Xoshiro(2)
    w = ti_weights(rng; n = 64)
    ia = ti_layer(w, DevArray; top = 2048, eps = 1.0f-5)
    qw(m) = AnviLLM.QWeight(DevArray(vec(permutedims(Float32.(m)))), AnviLLM.F32Format(), size(m, 2), size(m, 1))
    proj = (qw(w.wq), qw(w.wk), qw(w.wv))
    for (sp, qn, kn) in (
            (AnviLLM.AttentionSpec(HD, NHQ, 1, 0, false, 1.0f0; rot = 0, vnorm = true), nothing, nothing),
            (AnviLLM.AttentionSpec(HD, NHQ, 1, 0, false, 1.0f0; rot = 0, vnorm = false), DevArray(ones(Float32, HD)), DevArray(ones(Float32, HD))),
        )
        attn = AnviLLM.Attention{sp}(proj, qw(w.wo), qn, kn, nothing)
        @test_throws "no query, key or value norm" AnviLLM.IndexedAttention(attn, ia.idx)
    end
end

@testitem "the nemochonk recipe reads the synthetic file's layer pattern and names a tensor it cannot place" setup = [Dev] begin
    using AnviLLM, GGUFForge

    path = AnviLLM.nemochonk_synthetic(; mtp = true)
    f = read_gguf(path)
    @test f.metadata["general.architecture"] == "nemochonk" && f.metadata["nemochonk.block_count"] == 7
    @test haskey(f.index, "blk.6.nextn.eh_proj.weight")
    m = load_model(f, DevArray; warm = false, nctx = 64)
    @test m.streams == 3 && AnviLLM.nlayers(m) == 6
    blocks = [only(layer).block for kind in m.kinds for layer in kind]
    @test count(b -> b.mixer isa AnviLLM.IndexedAttention, blocks) == 1
    @test count(b -> b.mixer isa AnviLLM.HouseholderDeltaNet, blocks) == 5
    @test count(b -> b.ffn isa AnviLLM.ReluSqFFN, blocks) == 2
    @test count(b -> b.ffn isa AnviLLM.LatentMoE, blocks) == 3
    @test count(b -> isnothing(b.ffn), blocks) == 1
    @test count(b -> !isnothing(b.moe_read), blocks) == 3
    release!(m)

    # The same file without the head's block is the main model alone.
    g = AnviLLM.nemochonk_synthetic_gguf()
    @test load_model(g, DevArray; warm = false, nctx = 64) isa Model
    for (bad, msg) in (
            (f -> delete!(f.index, "blk.3.hc_moe_read.weight"), "blk.3.hc_moe_read.weight"),
            (f -> (push!(f.tensor_infos, GGUFForge.GGUFTensorInfo("blk.2.mystery.weight", [4], GGUFForge.GGML_TYPE_F32, UInt64(0))); f.index["blk.2.mystery.weight"] = length(f.tensor_infos)), "blk.2.mystery.weight"),
            (f -> f.metadata["nemochonk.router_bias_space"] = "logit", "only \"score\" is supported"),
            (f -> f.metadata["nemochonk.expert_gating_func"] = UInt32(1), "gates experts with a sigmoid"),
            (f -> f.metadata["nemochonk.expert_weights_norm"] = false, "expert_weights_norm must be true"),
            (f -> f.metadata["nemochonk.feed_forward_length"] = Int32[512, 512, 0, 512, 0, 0], "block 3 has both"),
        )
        h = AnviLLM.nemochonk_synthetic_gguf()
        bad(h)
        @test_throws msg load_model(h, DevArray; warm = false, nctx = 64)
    end
end

@testitem "nemochonk prompt chunks run every block kind and leave the state forward! would" setup = [Dev] begin
    using AnviLLM, GGUFForge

    # Random weights; the indexer keeps 16 cells, so the 70 positions run its sparse path.
    m = load_model(read_gguf(AnviLLM.nemochonk_synthetic(; seed = 5)), DevArray; warm = false, nctx = 256)
    toks = Int32.(mod.(7 .* (1:70) .+ 3, 500))
    ref = ModelState(m, DevArray; nctx = 256, cache_k = F32Format(), cache_v = F32Format())
    for (p, t) in enumerate(toks)
        forward!(ref, m, t, p - 1)
    end
    want = Array(ref.logits)
    @test all(isfinite, want) && maximum(abs, want) > 0
    recurrent_states(st) = [s for kind in st.states for layer in kind for s in layer if s isa AnviLLM.RecurrentState]
    indexed_states(st) = [s for kind in st.states for layer in kind for s in layer if s isa AnviLLM.IndexedState]
    # One-part chunk products round to Float16 once more than forward!'s float32 columns do. On the CPU backend a chunk
    # of at most COLS_MAX = 8 runs `matvec_cols!` in Float32 whatever the parts: at most 2.4e-6 of the largest value
    # (logits, states and caches, one or two parts), margin 1e-4; longer chunks and other backends keep the parts'
    # margins. Without has_chunk_matmul a chunk holds at most SHORT_MAX positions.
    cpu = DEV_BACKEND isa AnviLLM.KernelAbstractions.CPU
    chunks = unique((8, 16, AnviLLM.has_chunk_matmul(DEV_BACKEND) ? 70 : AnviLLM.SHORT_MAX))
    for (parts, ptol) in ((1, 2.0e-2), (2, 2.0e-3)), chunk in chunks
        tol = cpu && chunk <= AnviLLM.COLS_MAX ? 1.0e-4 : ptol
        st = ModelState(m, DevArray; nctx = 256, chunk, prefill_parts = parts, cache_k = F32Format(), cache_v = F32Format())
        logits = prefill!(st, m, toks)
        got = Array(logits)
        @test all(isfinite, got)
        @test maximum(abs, got .- want) <= tol * maximum(abs, want)
        for (a, b) in zip(recurrent_states(st), recurrent_states(ref))
            @test maximum(abs, Array(a.s) .- Array(b.s)) <= tol * maximum(abs, Array(b.s))
            @test maximum(abs, Array(a.conv) .- Array(b.conv)) <= tol * maximum(abs, Array(b.conv))
        end
        for (a, b) in zip(indexed_states(st), indexed_states(ref))
            @test maximum(abs, Array(a.kv.k)[1:(70 * 128)] .- Array(b.kv.k)[1:(70 * 128)]) <= tol * maximum(abs, Array(b.kv.k))
            @test maximum(abs, Array(a.ik)[1:(70 * 128)] .- Array(b.ik)[1:(70 * 128)]) <= tol * maximum(abs, Array(b.ik))
        end
        # The state continues as forward!'s does.
        forward!(st, m, Int32(5), length(toks))
        r2 = ModelState(m, DevArray; nctx = 256, cache_k = F32Format(), cache_v = F32Format())
        for (p, t) in enumerate(toks)
            forward!(r2, m, t, p - 1)
        end
        forward!(r2, m, Int32(5), length(toks))
        @test maximum(abs, Array(st.logits) .- Array(r2.logits)) <= tol * maximum(abs, Array(r2.logits))
        release!(r2)
        release!(st)
    end
    release!(ref)
    release!(m)
end

@testitem "a trail rolls back nemochonk's states to a fresh chunked run's, bit for bit" setup = [Dev] begin
    using AnviLLM, GGUFForge

    m = load_model(read_gguf(AnviLLM.nemochonk_synthetic(; seed = 6)), DevArray; warm = false, nctx = 128)
    toks = Int32.(mod.(7 .* (1:30) .+ 3, 500))
    mk() = ModelState(m, DevArray; nctx = 128, chunk = 8, prefill_parts = 2, cache_k = F32Format(), cache_v = F32Format())
    recurrent_states(st) = [s for kind in st.states for layer in kind for s in layer if s isa AnviLLM.RecurrentState]
    indexed_states(st) = [s for kind in st.states for layer in kind for s in layer if s isa AnviLLM.IndexedState]
    st = mk()
    AnviLLM.enable_trail!(st, 4)
    # Compared bit for bit only where the chunk of 4 and the chunk of j run the same kernels in the same order
    # (`same_chunk_order`), of which there is at least one j > 0.
    @test any(j -> same_chunk_order(m, 4, j), 1:3)
    for j in filter(j -> iszero(j) || same_chunk_order(m, 4, j), 0:3)
        reset!(st)
        prefill!(st, m, toks[1:20])
        prefill!(st, m, toks[21:24], 20)
        AnviLLM.rollback!(st, j)
        # A fresh run of the same chunks, the last one cut at the rollback position.
        ref = mk()
        prefill!(ref, m, toks[1:20])
        j > 0 && prefill!(ref, m, toks[21:(20 + j)], 20)
        for (a, b) in zip(recurrent_states(st), recurrent_states(ref))
            @test Array(a.s) == Array(b.s)
            @test Array(a.conv) == Array(b.conv)
        end
        forward!(ref, m, toks[25], 20 + j)
        forward!(st, m, toks[25], 20 + j)
        @test Array(st.logits) == Array(ref.logits)
        for (a, b) in zip(recurrent_states(st), recurrent_states(ref))
            @test Array(a.s) == Array(b.s)
            @test Array(a.conv) == Array(b.conv)
        end
        for (a, b) in zip(indexed_states(st), indexed_states(ref))
            @test Array(a.ik)[1:((21 + j) * 128)] == Array(b.ik)[1:((21 + j) * 128)]
        end
        release!(ref)
    end
    @test_throws "no trail slot 4" AnviLLM.rollback!(st, 4)
    release!(st)
    release!(m)
end

@testitem "nemochonk snapshot and restore! continue as an uninterrupted run, bit for bit" setup = [Dev] begin
    using AnviLLM, GGUFForge

    m = load_model(read_gguf(AnviLLM.nemochonk_synthetic(; seed = 9)), DevArray; warm = false, nctx = 256)
    toks = Int32.(mod.(13 .* (1:80) .+ 1, 500))
    # A chunk above COLS_MAX = 8 needs `has_chunk_matmul`; chunks of 8 also split each prompt into several.
    chunk = AnviLLM.has_chunk_matmul(DEV_BACKEND) ? 16 : 8
    st = ModelState(m, DevArray; nctx = 256, chunk, prefill_parts = 2, cache_k = F32Format(), cache_v = F32Format())
    prefill!(st, m, toks[1:40], 0)
    fresh = Array(prefill!(st, m, toks[41:70], 40))
    @test maximum(abs, fresh) > 0.1
    forward!(st, m, toks[71], 70)
    fresh_next = Array(st.logits)
    @test maximum(abs, fresh_next) > 0.1
    reset!(st)
    prefill!(st, m, toks[1:40], 0)
    snap = snapshot(st)
    # Other tokens move the recurrent states and overwrite the caches past the snapshot.
    prefill!(st, m, toks[51:80], 40)
    restore!(st, snap)
    @test Array(prefill!(st, m, toks[41:70], 40)) == fresh
    forward!(st, m, toks[71], 70)
    @test Array(st.logits) == fresh_next
    release!(st)
    release!(m)
end

@testitem "nemochonk greedy decoding after a prompt in chunks of 8 and of 64 with two-part chunk products repeats its tokens bitwise" setup = [Dev] begin
    using AnviLLM, GGUFForge

    m = load_model(read_gguf(AnviLLM.nemochonk_synthetic(; seed = 7)), DevArray; warm = false, nctx = 256)
    prompt = Int32.(mod.(11 .* (1:70) .+ 5, 500))
    # The prompt prefills in chunks of `chunk` on a fresh state; 20 greedy single-token steps follow.
    function generate(chunk)
        st = ModelState(m, DevArray; nctx = 256, chunk, prefill_parts = 2)
        prefill!(st, m, prompt)
        out = Int[]
        for p in length(prompt):(length(prompt) + 19)
            greedy!(st)
            push!(out, only(Array(st.row)))
            forward!(st, m, p)
        end
        release!(st)
        return out
    end
    chunks = AnviLLM.has_chunk_matmul(DEV_BACKEND) ? (8, 64) : (8,)
    AnviLLM.has_chunk_matmul(DEV_BACKEND) || @test_skip "a chunk of 64 needs has_chunk_matmul, which $DEV_BACKEND does not provide"
    for c in chunks
        out = generate(c)
        @test generate(c) == out
        @test length(unique(out)) > 3
    end
    release!(m)
end

@testitem "nemochonk decode steps allocate nothing on the device, either side of the indexer's top" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, GGUFForge, AMDGPU

    m = load_model(read_gguf(AnviLLM.nemochonk_synthetic(; seed = 8)), DevArray; warm = false, nctx = 64)
    st = ModelState(m, DevArray; nctx = 64, graphs = false)
    allocations(f) = (n0 = AMDGPU.alloc_stats.alloc_count; f(); AMDGPU.alloc_stats.alloc_count - n0)
    @test allocations(() -> DevArray(zeros(Float32, 1000))) > 0
    for p in 0:30
        forward!(st, m, Int32(3 + p), p)
        AMDGPU.synchronize()
        # A step that has run once at this size (the sparse path starts past 16 cells) allocates nothing the second time.
        p in (5, 17, 30) && @test allocations(() -> (forward!(st, m, Int32(3 + p), p); AMDGPU.synchronize())) == 0
    end
    release!(st)
    release!(m)
end

@testitem "expert counts of generated positions are recorded, and a calibration file round-trips and is refused for another file" setup = [Dev] begin
    using AnviLLM, GGUFForge

    pathA = AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16)
    pathB = AnviLLM.nemochonk_synthetic(; seed = 31, experts = 8)
    fA, fB = read_gguf(pathA), read_gguf(pathB)
    m = load_model(fA, DevArray; warm = false, nctx = 64)
    moes = AnviLLM.moe_blocks(m)
    k = first(moes).k
    prompts = [Int32.(mod.(7 .* (1:5) .+ 3, 500)), Int32.(mod.(13 .* (1:9) .+ 1, 500))]
    ntok = 6

    counts = AnviLLM.record_expert_counts(m, prompts; tokens = ntok)
    @test size(counts) == (length(moes), 16)
    # Every generated position of every prompt chooses k distinct experts in every routed layer.
    @test all(==(length(prompts) * ntok * k), sum(counts; dims = 2))
    @test maximum(counts) <= length(prompts) * ntok
    @test all(b -> isnothing(b.counts[]), moes)
    # Prompts add up, and a run is repeatable.
    @test counts == AnviLLM.record_expert_counts(m, prompts[1:1]; tokens = ntok) + AnviLLM.record_expert_counts(m, prompts[2:2]; tokens = ntok)

    dir = mktempdir()
    cal = joinpath(dir, "a.experts.toml")
    @test AnviLLM.calibration_path("/x/model.gguf") == "/x/model.experts.toml"
    @test AnviLLM.write_calibration(cal, fA, counts) == cal
    @test AnviLLM.read_calibration(cal, fA; model_path = pathA) == counts
    err = try
        AnviLLM.read_calibration(cal, fB; model_path = pathB)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin(cal, err.msg) && occursin(pathB, err.msg)
    @test_throws "the counts are 2 layers × 16 experts" AnviLLM.write_calibration(cal, fA, counts[1:2, :])
    @test_throws "the counts are" AnviLLM.write_calibration(cal, fA, counts[:, 1:8])

    # Another quantization of one expert tensor: the same names and shapes, a different type.
    infos = copy(fA.tensor_infos)
    i = findfirst(t -> occursin("ffn_up_exps", t.name), infos)
    t = infos[i]
    other = t.ggml_type == GGUFForge.GGML_TYPE_Q8_0 ? GGUFForge.GGML_TYPE_Q4_0 : GGUFForge.GGML_TYPE_Q8_0
    infos[i] = GGUFForge.GGUFTensorInfo(t.name, t.dims, other, t.offset)
    fQ = GGUFForge.GGUFFile(fA.metadata, infos, fA.index, fA.data, fA.alignment)
    @test AnviLLM.tensor_data_hash(fQ) != AnviLLM.tensor_data_hash(fA)
    @test AnviLLM.tensor_data_hash(fA) == AnviLLM.tensor_data_hash(read_gguf(pathA))
    err = try
        AnviLLM.read_calibration(cal, fQ; model_path = "quant.gguf")
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin(cal, err.msg) && occursin("quant.gguf", err.msg)

    # A state that replays step graphs refuses to step while a block counts.
    if AnviLLM.has_graphs(AnviLLM.KernelAbstractions.get_backend(m.ids0))
        st = ModelState(m, DevArray; nctx = 16, graphs = true)
        # A step recorded with counting off is not replayed once a block counts.
        forward!(st, m, Int32(3), 0)
        forward!(st, m, Int32(3), 0)
        @test AnviLLM.counting(m) == false
        AnviLLM.count_experts!(first(moes), true)
        @test AnviLLM.counting(m)
        @test_throws "counting experts needs a state with graphs = false" forward!(st, m, Int32(3), 0)
        @test_throws "counting experts needs a state with graphs = false" forward!(st, m, Int32(3), 1)
        AnviLLM.count_experts!(first(moes), false)
        release!(st)
    end
    release!(m)
end

@testitem "the draft head's expert counts are a calibration row that round-trips and ranks with the model's per byte" setup = [Dev] begin
    using AnviLLM, GGUFForge

    path = AnviLLM.nemochonk_synthetic(; mtp = true, seed = 21)
    f = read_gguf(path)
    m = load_model(f, DevArray; warm = false, nctx = 64)
    head = load_draft_head(f, DevArray, m; shared = true)
    hmoes = AnviLLM.moe_blocks(head.model)
    k = first(hmoes).k
    L, E = AnviLLM.calibration_shape(f)
    prompts = [Int32.(mod.(7 .* (1:5) .+ 3, 500)), Int32.(mod.(13 .* (1:9) .+ 1, 500))]
    ntok = 6
    n = length(prompts) * ntok

    plain = AnviLLM.record_expert_counts(m, prompts; tokens = ntok)
    counts = AnviLLM.record_expert_counts(m, prompts; tokens = ntok, head)
    @test size(counts) == (L + 1, E)
    # The model's rows are those of a run without the head, and a run is repeatable.
    @test counts[1:L, :] == plain
    @test counts == AnviLLM.record_expert_counts(m, prompts; tokens = ntok, head)
    @test all(b -> isnothing(b.counts[]), hmoes)
    # With one draft per cycle the head runs between 1 and 2 rows per decoded token (a cycle that keeps `a` drafts decodes
    # `a + 1` tokens and the next one runs `a + 2` rows), each choosing `k` experts; rounding each of the `E` entries moves
    # the sum by at most E / 2.
    @test k * n - E / 2 <= sum(counts[end, :]) <= 2k * n + E / 2

    dir = mktempdir()
    @test_throws "the draft head's counts need the nmax" AnviLLM.write_calibration(joinpath(dir, "x.toml"), f, counts)
    @test_throws "there are none" AnviLLM.write_calibration(joinpath(dir, "x.toml"), f, plain; nmax = 1)
    cal = AnviLLM.write_calibration(joinpath(dir, "head.experts.toml"), f, counts; nmax = 1)
    @test AnviLLM.read_calibration(cal, f; model_path = path) == plain
    @test AnviLLM.read_calibration(cal, f; model_path = path, mtp = true) == counts
    @test AnviLLM.read_calibration(cal, f; model_path = path, mtp = true, nmax = 1) == counts
    # The head's counts per generated token depend on the drafts per cycle they were counted with.
    @test_throws "with 1 drafts per cycle, and the head drafts 2: record them again with nmax = 2" AnviLLM.read_calibration(cal, f; model_path = path, mtp = true, nmax = 2)
    old = AnviLLM.write_calibration(joinpath(dir, "trunk.experts.toml"), f, plain)
    @test AnviLLM.read_calibration(old, f; model_path = path) == plain
    @test_throws "has no counts of the draft head's experts (head_counts)" AnviLLM.read_calibration(old, f; model_path = path, mtp = true)
    @test_throws "or $(L + 1) × $E with its draft head's" AnviLLM.write_calibration(cal, f, vcat(counts, plain[1:1, :]); nmax = 1)
    # A file without a head has no head rows to write or read.
    fplain = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
    @test_throws "the file's routed layers are" AnviLLM.write_calibration(joinpath(dir, "x.toml"), fplain, zeros(Int, 4, 16))

    # Ranked per byte across all layers: a head expert with one call outranks every trunk expert with none.
    _, layers = AnviLLM.expert_layers(f; mtp = true)
    bytes = [(length(l[1][1]) + length(l[2][1]) + length(l[3][1])) ÷ E for l in layers]
    c = zeros(Int, L + 1, E)
    c[end, 3] = 1
    tier = AnviLLM.assign_tiers(c, bytes, bytes[end], 0)
    @test tier[end, 3] == AnviLLM.TIER_STATIC && isone(count(==(AnviLLM.TIER_STATIC), tier))
    @test AnviLLM.assign_tiers(c[1:L, :], bytes[1:L], bytes[end], 0)[1, 1] == AnviLLM.TIER_STATIC
    foreach(release!, (head, m))
end

@testitem "simulate_tiers serves a trace from the tiers a calibration ranks" begin
    using AnviLLM
    # Calls per byte rank (1,2) 4/1, (2,1) 6/2, (1,1) 2/1, (2,2) 1/2; static holds 1 byte, host 2.
    counts = [2 4; 6 1]
    bytes = [1, 2]
    trace = [10 20; 30 40]
    @test AnviLLM.simulate_tiers(trace, counts, bytes, 1, 2) == (; static = 20, host = 30, disk = 50)
    # Ranked by the trace itself, the busiest experts per byte move up.
    @test AnviLLM.simulate_tiers(trace, trace, bytes, 1, 2) == (; static = 20, host = 40, disk = 40)
    @test AnviLLM.simulate_tiers(trace, counts, bytes, 0, 0) == (; static = 0, host = 0, disk = 100)
    @test_throws "the trace is (2, 2), the counts (2, 3)" AnviLLM.simulate_tiers(trace, [counts [0; 0]], bytes, 1, 2)
end

@testitem "with expert_mtp what the draft head takes on the device comes out of the static tier, as its arrays take it" setup = [Dev] begin
    using AnviLLM, GGUFForge

    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 21)
    m = load_model(f, DevArray; warm = false, nctx = 64)
    backend = AnviLLM.get_backend(m.ids0)
    F16, F32, Q8 = F16Format(), F32Format(), AnviLLM.Q8_0Format()
    st = ModelState(m, DevArray; nctx = 64, chunk = 8, graphs = false)
    for nmax in 1:3
        h = AnviLLM.mtp_device_bytes(f, backend; nmax, nctx = 64, chunk = 8, cache_k = F16, cache_v = F16, npred = 4)
        # What the speculator's own fit check counts, from a state of the model.
        @test h.trail == AnviLLM.trail_bytes((st.states, st.aux), nmax + 1)
        @test h.buffers == AnviLLM.speculator_buffer_bytes(m.output.w.M, AnviLLM.hidden_width(m), nmax)
    end
    release!(st)

    # The head with its experts behind an offload that predicts `npred` experts per layer: its `DraftState` sizes its
    # buffers from `moe.offload.npred` alone.
    function with_npred(head, npred)
        s = only(only(only(head.model.kinds)))
        b, x = s.block, s.block.ffn
        moe = AnviLLM.LatentMoE(
            x.router, x.bias, x.latent_down, x.up_exps, x.down_exps, x.routed_norm, x.latent_up, x.shared; x.k, x.scale, offload = (; npred),
        )
        nb = AnviLLM.NCBlock(b.mixer, moe; b.attn_read, b.moe_read, b.attn_write, b.ffn_read, b.ffn_write)
        hm = head.model
        model = AnviLLM.Model([(AnviLLM.Sublayer(nb, s.pre, s.post, s.scale),)]; hm.embed, embed_scale = 1, hm.output, hm.eps, hm.ids0, hm.streams)
        return AnviLLM.DraftHead(model, head.enorm, head.hnorm, head.eh, head.vocab)
    end
    for vocab in (nothing, Int32.(0:3:300))
        head = load_draft_head(f, DevArray, m; shared = true, vocab)
        moe = only(AnviLLM.moe_blocks(head.model))
        h = AnviLLM.mtp_device_bytes(f, backend; nmax = 2, nctx = 64, chunk = 8, cache_k = F16, cache_v = F16, npred = 4, vocab)
        # The arrays the head allocated, its experts aside (the store serves them with `expert_mtp`).
        @test h.weights + h.vocab == sum(sizeof, head.owned) - sizeof(moe.up_exps.data) - sizeof(moe.down_exps.data)
        @test iszero(h.vocab) == isnothing(vocab)
        hp = with_npred(head, 5)
        for (nctx, chunk, cache_k) in ((64, 1, F16), (256, 8, F32), (3000, 8, Q8))
            placed = Int[]
            ds = AnviLLM.DraftState(hp, x -> (push!(placed, sizeof(x)); DevArray(x)); nctx, chunk, cache_k, cache_v = F16)
            @test sum(placed) == AnviLLM.mtp_device_bytes(f, backend; nmax = 2, nctx, chunk, cache_k, cache_v = F16, npred = 5, vocab).state
            release!(ds)
        end
        release!(head)
    end
    release!(m)

    kw = (; nmax = 2, nctx = 64, chunk = 8, cache_k = F16, cache_v = F16, npred = 4)
    h = AnviLLM.mtp_device_bytes(f, backend; kw...)
    big = 1 + cld(sum(h), 1 << 20)
    @test AnviLLM.static_beside_head(f, big << 20, backend; kw...) == ((big << 20) - sum(h), h)
    @test iszero(first(AnviLLM.static_beside_head(f, 0, backend; kw...)))
    @test_throws "does not cover the draft head's" AnviLLM.static_beside_head(f, 1 << 20, backend; kw..., nctx = 1 << 20)
    @test_throws "draft_max = 0 must be positive" AnviLLM.static_beside_head(f, big << 20, backend; kw..., nmax = 0)
end

@testitem "a calibration with the draft head's counts places its counted experts in the static and host tiers" setup = [Dev] begin
    using AnviLLM, GGUFForge, KernelAbstractions

    # A backend whose pinned host memory is plain host memory, so that the store `load_model` builds runs on the CPU.
    struct HostOnly <: KernelAbstractions.Backend end
    AnviLLM.host_alloc(::HostOnly, ::Type{T}, n, coherent::Bool = false) where {T} = Vector{T}(undef, n)
    AnviLLM.host_free(::HostOnly, ::Vector) = nothing

    path = AnviLLM.nemochonk_synthetic(; mtp = true, seed = 21)
    f = read_gguf(path)
    L, E = AnviLLM.calibration_shape(f)
    _, layers = AnviLLM.expert_layers(f; mtp = true)
    bytes = [(length(l[1][1]) + length(l[2][1]) + length(l[3][1])) ÷ E for l in layers]
    # Every trunk expert is called once; the head's experts 1 and 2 more often, the rest never.
    counts = ones(Int, L + 1, E)
    counts[end, :] .= 0
    counts[end, 1:2] .= (5, 3)
    cal = AnviLLM.write_calibration(joinpath(mktempdir(), "head.experts.toml"), f, counts; nmax = 2)
    read = AnviLLM.read_calibration(cal, f; model_path = path, mtp = true, nmax = 2)
    store = AnviLLM.ExpertStore(f, read; backend = HostOnly(), vram_static_bytes = bytes[end], host_bytes = bytes[end] + 2 * maximum(bytes), mtp = true)
    try
        tier = store.tier
        @test size(tier) == (L + 1, E)
        @test tier[end, 1] == AnviLLM.TIER_STATIC && isone(count(==(AnviLLM.TIER_STATIC), tier))
        @test tier[end, 2] == AnviLLM.TIER_HOST
        @test all(==(AnviLLM.TIER_DISK), tier[end, 3:end])
    finally
        AnviLLM.close_store!(store)
    end
end

@testitem "a prompt chunk tallies the experts the same decode steps choose" setup = [Dev] begin
    using AnviLLM, GGUFForge

    m = load_model(AnviLLM.nemochonk_synthetic_gguf(; seed = 21), DevArray; warm = false, nctx = 64)
    blocks = AnviLLM.moe_blocks(m)
    toks = Int32.(mod.(13 .* (1:8) .+ 1, 500))
    function tallies(run!)
        st = ModelState(m, DevArray; nctx = 64, chunk = 8, graphs = false)
        foreach(b -> AnviLLM.count_experts!(b, true), blocks)
        try
            run!(st)
            return [AnviLLM.expert_counts(b) for b in blocks]
        finally
            foreach(b -> AnviLLM.count_experts!(b, false), blocks)
            release!(st)
        end
    end
    steps = tallies(st -> foreach(((p, t),) -> forward!(st, m, t, p - 1), pairs(toks)))
    for T in (1, 3, 8)
        chunks = tallies(st -> foreach(r -> prefill!(st, m, toks[r], first(r) - 1), Iterators.partition(eachindex(toks), T)))
        @test chunks == steps
    end
    @test all(c -> sum(c) == first(blocks).k * length(toks), steps)
    release!(m)
end

@testmodule TierSetup begin
    using AnviLLM

    export tiny_cache_mib, hash_run

    # The smallest expert cache (MiB) a nemochonk model loads with: each pool holds just over one layer's experts, so decode
    # evicts and a chunk's experts beyond the slots are uploaded again.
    function tiny_cache_mib(f, DevArray; kwargs...)
        return findfirst(1:64) do mib
            try
                release!(load_model(f, DevArray; warm = false, nctx = 256, expert_cache_mib = mib, kwargs...))
                true
            catch e
                e isa ArgumentError && occursin("a prompt chunk needs at least", e.msg) || rethrow()
                false
            end
        end
    end

    # Hashes of the logits after a chunked prompt, three short chunks, and 32 decode steps, and the tokens decoded.
    function hash_run(m, DevArray; graphs)
        toks = Int32.(mod.(7 .* (1:70) .+ 3, 500))
        st = ModelState(m, DevArray; nctx = 256, chunk = 16, graphs)
        h = UInt[]
        logits_hash() = push!(h, hash(reinterpret(UInt32, Array(st.logits))))
        prefill!(st, m, toks)
        logits_hash()
        for r in 0:2
            prefill!(st, m, Int32.(mod.(13 .* (1:3) .+ r, 500)), 70 + 3r)
            logits_hash()
        end
        greedy!(st)
        out = Int[]
        for p in 79:110
            push!(out, only(Array(st.row)))
            forward!(st, m, p)
            logits_hash()
            greedy!(st)
        end
        release!(st)
        return h, out
    end
end

@testitem "tiered expert store: chunks, decode steps and short verification chunks equal the all-on-device model's bit for bit" setup = [Dev, TierSetup] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
    m = load_model(f, DevArray; warm = false, nctx = 256)
    counts = AnviLLM.record_expert_counts(m, [Int32.(mod.(7 .* (1:5) .+ 3, 500))]; tokens = 12)
    expected = hash_run(m, DevArray; graphs = true)
    @test hash_run(m, DevArray; graphs = false) == expected
    release!(m)
    cal = AnviLLM.write_calibration(joinpath(mktempdir(), "tier.experts.toml"), f, counts)

    # One MiB of static slots and one of host tier hold a few experts each; the rest of the 48 are on disk.
    tiers = (expert_static_mib = 1, expert_host_mib = 1, expert_calibration = cal, expert_predict = true)
    mib = tiny_cache_mib(f, DevArray; tiers...)
    m = load_model(f, DevArray; warm = false, nctx = 256, expert_cache_mib = mib, tiers...)
    tier = m.offload.store.tier
    @test all(t -> count(==(t), tier) > 0, (AnviLLM.TIER_STATIC, AnviLLM.TIER_HOST, AnviLLM.TIER_DISK))
    @test hash_run(m, DevArray; graphs = true) == expected
    s = offload_stats(m)
    @test s.static_hits > 0 && s.host_misses > 0 && s.disk_reads > 0
    @test s.demand_misses + s.prefetch_issued == s.host_misses + s.disk_reads
    @test s.prefetch_issued > 0
    reset_offload_stats!(m)
    @test hash_run(m, DevArray; graphs = false) == expected
    @test offload_stats(m).disk_reads > 0

    # A prediction of experts that are only in the file and in no slot fetches none of them ahead, while the same
    # prediction of host-tier experts in no slot does. The idle offload's slots of a layer with both are emptied first.
    off = m.offload
    AnviLLM.wait_idle!(off.uploader)
    AnviLLM.reclaim!(off, true)
    tiers_of(l) = [off.store.tier[l.index + 1, e + 1] for e in 0:(off.E - 1)]
    i = findlast(l -> AnviLLM.TIER_DISK in tiers_of(l) && AnviLLM.TIER_HOST in tiers_of(l), off.layers)
    @test !isnothing(i) && i > 1
    layer, nxt = off.layers[i - 1], off.layers[i]
    @test layer.has_next
    function absent(t)
        es = Int32[e for e in 0:(off.E - 1) if off.store.tier[nxt.index + 1, e + 1] == t]
        for e in es
            slot = off.slot_of[nxt.base + e + 1]
            0 < slot <= nxt.pool.nslots && AnviLLM.empty_slot!(off, nxt.pool, slot)
        end
        @test all(e -> iszero(off.slot_of[nxt.base + e + 1]), es)
        return [es[mod1(j, length(es))] for j in 1:(layer.npred)]
    end
    reset_offload_stats!(m)
    AnviLLM.prefetch_ahead!(off, layer, absent(AnviLLM.TIER_DISK), 1)
    AnviLLM.wait_idle!(off.uploader)
    s = offload_stats(m)
    @test s.prefetch_requested == 0 && s.disk_reads == 0
    reset_offload_stats!(m)
    AnviLLM.prefetch_ahead!(off, layer, absent(AnviLLM.TIER_HOST), 1)
    AnviLLM.wait_idle!(off.uploader)
    @test offload_stats(m).prefetch_requested > 0
    release!(m)

    # Without a calibration the experts are ranked in layer order; the host tier alone changes no result.
    m = load_model(f, DevArray; warm = false, nctx = 256, expert_cache_mib = mib, expert_host_mib = 1)
    @test hash_run(m, DevArray; graphs = true) == expected
    release!(m)
end

@testitem "offloaded decode serves its uploads with every stream of normal priority on one hardware queue" setup = [Dev, TierSetup] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    # HIP maps its streams of one priority onto at most GPU_MAX_HW_QUEUES hardware queues (4 by default), and
    # streams that share a queue run in order: an upload queued behind a recorded step that waits for that
    # upload never runs. A process holding more streams than queues (a server's tasks) shares them; a separate
    # process with GPU_MAX_HW_QUEUES=1, read when HIP starts, makes every normal-priority stream share one.
    path = AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16)
    mib = tiny_cache_mib(read_gguf(path), DevArray)
    script = joinpath(mktempdir(), "one_queue.jl")
    write(
        script, """
        using AnviLLM, GGUFForge, AMDGPU
        f = read_gguf($(repr(path)))
        function run_hashes(m)
            st = ModelState(m, ROCArray; nctx = 256, chunk = 16)
            prefill!(st, m, Int32.(mod.(7 .* (1:40) .+ 3, 500)))
            greedy!(st)
            isnothing(m.offload) || reset_offload_stats!(m)
            h = UInt[]
            for p in 40:55
                forward!(st, m, p)
                push!(h, hash(reinterpret(UInt32, Array(st.logits))))
                greedy!(st)
            end
            release!(st)
            return h
        end
        m = load_model(f, ROCArray; warm = false, nctx = 256)
        expected = run_hashes(m)
        release!(m)
        m = load_model(f, ROCArray; warm = false, nctx = 256, expert_cache_mib = $mib)
        got = run_hashes(m)
        s = offload_stats(m)
        release!(m)
        print(got == expected ? "equal" : "differ", " ", s.demand_misses)
        """,
    )
    out, err = IOBuffer(), IOBuffer()
    cmd = addenv(`$(Base.julia_cmd()) --startup-file=no -t 2 --project=$(Base.active_project()) $script`, "GPU_MAX_HW_QUEUES" => "1")
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    @test ok
    if ok
        verdict, misses = split(String(take!(out)))
        @test verdict == "equal"
        # Decode steps demanded uploads, so the recorded steps waited for the upload task's stream.
        @test parse(Int, misses) > 0
    else
        println(String(take!(err)))
    end
end

@testitem "offloaded nemochonk issues predicted uploads and predicts some experts right" setup = [Dev, TierSetup] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
    m = load_model(f, DevArray; warm = false, nctx = 256)
    expected = hash_run(m, DevArray; graphs = true)
    release!(m)
    mib = tiny_cache_mib(f, DevArray)
    m = load_model(f, DevArray; warm = false, nctx = 256, expert_cache_mib = mib, expert_predict = true)
    off = m.offload
    # Each routed layer predicts the next one's experts with that layer's router and bias; the last predicts nothing.
    moes = AnviLLM.moe_blocks(m)
    @test [l.has_next for l in off.layers] == [fill(true, length(moes) - 1); false]
    @test all(i -> off.layers[i].next_router === moes[i + 1].router && off.layers[i].next_bias === moes[i + 1].bias, 1:(length(moes) - 1))
    for graphs in (true, false)
        reset_offload_stats!(m)
        @test hash_run(m, DevArray; graphs) == expected
        s = offload_stats(m)
        @test s.predicted > 0 && s.predicted_right > 0
        @test s.prefetch_issued > 0
    end
    release!(m)

    # By default no layer predicts or fetches ahead, and the logits are the same.
    m = load_model(f, DevArray; warm = false, nctx = 256, expert_cache_mib = mib)
    @test !any(l -> l.has_next, m.offload.layers)
    reset_offload_stats!(m)
    @test hash_run(m, DevArray; graphs = true) == expected
    s = offload_stats(m)
    @test s.predicted == 0 && s.prefetch_requested == 0 && s.prefetch_issued == 0
    release!(m)
end

@testitem "a host tier that cannot be allocated fails the load with its size and frees what was allocated" setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
    settle() = (GC.gc(true); AnviLLM.reclaim_device_memory!(DEV_BACKEND); AnviLLM.free_device_memory(DEV_BACKEND))
    release!(load_model(f, DevArray; warm = false, nctx = 64, expert_cache_mib = 8, expert_host_mib = 1))
    before = settle()
    asked = Int[]
    old = AnviLLM.HOST_TIER_ALLOC[]
    AnviLLM.HOST_TIER_ALLOC[] = (backend, T, n) -> (push!(asked, n); error("injected: no pinned memory"))
    err = try
        load_model(f, DevArray; warm = false, nctx = 64, expert_cache_mib = 8, expert_host_mib = 1)
    catch e
        e
    finally
        AnviLLM.HOST_TIER_ALLOC[] = old
    end
    @test err isa ErrorException
    @test length(asked) == 1 && asked[1] > 0
    @test occursin("host tier of $(asked[1]) bytes", err.msg) && occursin("injected: no pinned memory", err.msg)
    @test settle() == before
    # The seam restored, the same load works.
    release!(load_model(f, DevArray; warm = false, nctx = 64, expert_cache_mib = 8, expert_host_mib = 1))
end

@testitem "a short read of a disk-tier expert throws and uploads nothing" setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    path = joinpath(mktempdir(), "short.gguf")
    cp(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16), path)
    f = read_gguf(path)
    # Every expert is on disk but those of the one static MiB.
    m = load_model(f, DevArray; warm = false, nctx = 64, expert_cache_mib = 8, expert_static_mib = 1, expert_host_mib = 1)
    off = m.offload
    store = off.store
    l, e = Tuple(first(findall(==(AnviLLM.TIER_DISK), store.tier)))
    src = AnviLLM.source(store, l, e - 1)
    @test src isa AnviLLM.DiskSrc
    # Cuts the file in the middle of that expert's down matrix: it and everything after it are short.
    open(io -> truncate(io, src.down + store.down_len[l] ÷ 2), path, "r+")
    layer = off.layers[l]
    AnviLLM.acquire!(layer, e - 1, true)
    @test_throws "short read" AnviLLM.wait_idle!(off.uploader)
    @test off.uploader.queued[] == 0
    @test AnviLLM.table_get(off.mail.tab, layer.base + e - 1) == -1
    @test off.stats.disk_reads == 1
    release!(m)
end

@testitem "a cache too small for a class's proportional share loads when it covers every class's chunk minimum" setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    # Layers 3 and 5 share a pool (Q5_K up, Q4_K down: 81920 bytes per slot), layer 4 has its own (Q4_K up, Q6_K down: 90624).
    # A third of 4 MiB gives the lone layer 15 slots, short of the 24 a chunk of 16 experts needs.
    f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
    m = load_model(f, DevArray; warm = false, nctx = 64, expert_cache_mib = 4)
    slots = sort([p.nslots for p in m.offload.pools])
    @test length(slots) == 2
    @test all(>=(24), slots)
    @test sum(p.nslots * (p.gu_bytes + p.down_bytes) for p in m.offload.pools) <= 4 << 20
    release!(m)

    # One pool class: every slot of the cache is the pool's, as it is when the share is the whole cache.
    f1 = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16, layers = 4))
    m = load_model(f1, DevArray; warm = false, nctx = 64, expert_cache_mib = 8)
    @test [p.nslots for p in m.offload.pools] == [(8 << 20) ÷ 81920]
    release!(m)
end

@testitem "the cache-size error names the total a prompt chunk needs across classes" setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
    # 24 slots of each class: 24 * (81920 + 90624) = 4141056 bytes.
    err = try
        load_model(f, DevArray; warm = false, nctx = 64, expert_cache_mib = 3)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("a prompt chunk needs at least", err.msg)
    @test occursin("4141056 bytes", err.msg)
    @test occursin("3 MiB", err.msg)
end

@testitem "record_expert_counts on an offloaded nemochonk equals the counts on the all-on-device model" setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
    prompts = [Int32.(mod.(7 .* (1:5) .+ 3, 500)), Int32.(mod.(11 .* (1:9) .+ 1, 500))]
    m = load_model(f, DevArray; warm = false, nctx = 256)
    expected = AnviLLM.record_expert_counts(m, prompts; tokens = 12)
    release!(m)
    @test sum(expected) > 0
    m = load_model(f, DevArray; warm = false, nctx = 256, expert_cache_mib = 4)
    @test !isnothing(m.offload)
    @test AnviLLM.record_expert_counts(m, prompts; tokens = 12) == expected
    release!(m)
end

@testitem "a calibration file round-trips for expert tensors with a trailing dimension of 1" begin
    using AnviLLM, GGUFForge

    path = AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16)
    f = read_gguf(path)
    layers, experts = AnviLLM.calibration_shape(f)
    # The real file stores its expert tensors as [rows, columns, experts, 1].
    infos = map(f.tensor_infos) do t
        occursin("_exps.", t.name) ? GGUFForge.GGUFTensorInfo(t.name, vcat(collect(t.dims), 1), t.ggml_type, t.offset) : t
    end
    f4 = GGUFForge.GGUFFile(f.metadata, infos, f.index, f.data, f.alignment)
    @test AnviLLM.calibration_shape(f4) == (layers, experts)

    counts = reshape(collect(1:(layers * experts)), layers, experts)
    cal = joinpath(mktempdir(), "four.experts.toml")
    @test AnviLLM.write_calibration(cal, f4, counts) == cal
    @test AnviLLM.read_calibration(cal, f4; model_path = path) == counts
end

@testmodule StubDevice begin
    using AnviLLM, KernelAbstractions

    export Small, stub_device, FREE, HOSTFREE

    # A backend whose free device memory is `FREE[]` bytes; every array `stub_device` places takes its size from it.
    # `stub_device` places arrays on the host and answers for an empty one (which `load_model` and `ModelState` ask the
    # backend with) with a handle of this backend.
    struct Small <: KernelAbstractions.Backend end
    struct Handle{T} <: AbstractVector{T} end
    Base.size(::Handle) = (0,)
    Base.similar(::Handle, ::Type{T}, dims::Dims) where {T} = Array{T}(undef, dims)
    KernelAbstractions.get_backend(::Handle) = Small()
    const FREE = Ref(0)
    AnviLLM.free_device_memory(::Small) = FREE[]

    # The host backend reports `HOSTFREE[]` bytes free while a test sets it (`nothing`: not known, as everywhere else), or
    # what `HOSTFREE[]()` returns at each reading when it is a function.
    const HOSTFREE = Ref{Union{Nothing, Int, Function}}(nothing)
    AnviLLM.free_device_memory(::typeof(KernelAbstractions.get_backend(zeros(1)))) = (h = HOSTFREE[]; h isa Function ? h() : h)

    function stub_device(placed)
        return x -> isempty(x) ? Handle{eltype(x)}() : (push!(placed, sizeof(x)); FREE[] -= sizeof(x); x)
    end
end

@testitem "a load whose static tier, LRU and buffers exceed free device memory is refused naming each part" setup = [StubDevice] begin
    using AnviLLM, GGUFForge

    try

        f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
        counts = reshape(collect(1:48), 3, 16)
        cal = AnviLLM.write_calibration(joinpath(mktempdir(), "stub.experts.toml"), f, counts)
        kw = (expert_cache_mib = 64, expert_static_mib = 1, expert_host_mib = 1, expert_calibration = cal)

        # What the offload allocates, from the plan alone.
        parts = AnviLLM.offload_device_bytes(f, 64 << 20, counts, 1 << 20, 1 << 20)
        @test parts.lru > 0 && parts.static > 0 && parts.spare > 0

        placed = Int[]
        FREE[] = 1000
        err = try
            load_model(f, stub_device(placed); warm = false, nctx = 64, kw...)
        catch e
            e
        end
        @test err isa ErrorException
        for part in ("weights", "expert slots filled by use", "static tier", "spare slots", "GiB of device memory are free")
            @test occursin(part, err.msg)
        end
        @test isempty(placed)   # refused before anything was uploaded
    finally
        FREE[] = 0
    end
end

@testitem "a load with expert_mtp counts the speculator, and a static tier that cannot hold the draft head is refused" setup = [StubDevice] begin
    using AnviLLM, GGUFForge

    try
        path = AnviLLM.nemochonk_synthetic(; seed = 21, mtp = true)
        f = read_gguf(path)
        L, E = AnviLLM.calibration_shape(f)
        cal = AnviLLM.write_calibration(joinpath(mktempdir(), "stub.experts.toml"), f, reshape(collect(1:((L + 1) * E)), L + 1, E); nmax = 2)
        kw = (expert_cache_mib = 64, expert_host_mib = 1, expert_calibration = cal, expert_mtp = true, draft_max = 2)
        placed = Int[]
        FREE[] = 1000
        err = try
            load_model(f, stub_device(placed); warm = false, nctx = 64, expert_static_mib = 16, kw...)
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("static tier", err.msg) && occursin("the draft head's state, vocabulary rows, a speculator's buffers and trail", err.msg)
        @test_throws "expert_static_mib = 1 does not cover the draft head's" load_model(f, stub_device(placed); warm = false, nctx = 64, expert_static_mib = 1, kw...)
        # The calibration counted the head with two drafts per cycle; a head that drafts one is refused before anything is placed.
        @test_throws "record them again with nmax = 1" load_model(f, stub_device(placed); warm = false, nctx = 64, expert_static_mib = 16, kw..., mtp_max = 1)
        @test isempty(placed)
    finally
        FREE[] = 0
    end
end

@testitem "a state whose KV and scratch would not fit is refused" setup = [StubDevice] begin
    using AnviLLM, GGUFForge

    try

        f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
        m = load_model(f, Array; warm = false, nctx = 64)

        placed = Int[]
        FREE[] = 1000
        err = try
            ModelState(m, stub_device(placed); nctx = 4096)
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("the state's arrays need at least", err.msg)
        @test occursin("key/value caches", err.msg) && occursin("scratch and logits", err.msg)
        @test occursin("GiB of device memory are free", err.msg)

        # Just short of what the state takes: the caches are counted before the array that does not fit.
        FREE[] = 1 << 40
        st = ModelState(m, stub_device(Int[]); nctx = 4096)
        need = (1 << 40) - FREE[]
        release!(st)
        FREE[] = need + AnviLLM.DEVICE_RESERVE - 1
        t = AnviLLM.Tracked(stub_device(Int[]), Any[])
        AnviLLM.count_device_memory!(t)
        @test_throws "key/value caches" AnviLLM.build_state(m, t; nctx = 4096)
        @test t.cache > 0
        @test t.placed > t.cache

        # The same state with room for it is built; its arrays are what the budget counted.
        placed = Int[]
        FREE[] = 1 << 40
        st = ModelState(m, stub_device(placed); nctx = 4096)
        @test st isa ModelState
        @test sum(placed) > 0
        release!(st)
        release!(m)
    finally
        FREE[] = 0
    end
end

@testitem "a configuration that fits loads unchanged" setup = [StubDevice] begin
    using AnviLLM, GGUFForge

    try

        f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
        counts = reshape(collect(1:48), 3, 16)
        cal = AnviLLM.write_calibration(joinpath(mktempdir(), "stub.experts.toml"), f, counts)
        parts = AnviLLM.offload_device_bytes(f, 64 << 20, counts, 1 << 20, 1 << 20)
        weights = sum(t -> contains(t.name, "_exps.weight") || t.name == "per_layer_token_embd.weight" ? 0 : length(GGUFForge.raw_tensor_bytes(f, t.name)), f.tensor_infos)
        need = weights + parts.lru + parts.static + parts.spare

        # Exactly enough passes; one byte less is refused.
        FREE[] = need + AnviLLM.DEVICE_RESERVE
        @test isnothing(AnviLLM.check_fits(f, Small(); expert_bytes = parts))
        FREE[] = need + AnviLLM.DEVICE_RESERVE - 1
        @test_throws "GiB of device memory are free" AnviLLM.check_fits(f, Small(); expert_bytes = parts)

        # Without a device that reports its memory nothing is counted, and the model is the one loaded before.
        m = load_model(f, Array; warm = false, nctx = 64)
        st = ModelState(m, Array; nctx = 64)
        @test st isa ModelState
        release!(st)
        release!(m)
    finally
        FREE[] = 0
    end
end

@testitem "a draft state that does not fit is refused" setup = [StubDevice] begin
    using AnviLLM, GGUFForge

    try

        f = AnviLLM.qwen4exp_synthetic(16; mtp = true)
        m = load_model(f, Array; warm = false, nctx = 64)
        head = load_draft_head(f, Array, m; shared = true)

        FREE[] = 1 << 40
        ds = DraftState(head, stub_device(Int[]); nctx = 64, chunk = 8)
        need = (1 << 40) - FREE[]
        release!(ds)

        # The target-sized state inside the draft state fits; the draft's own rows and scratch do not.
        FREE[] = need + AnviLLM.DEVICE_RESERVE - 1
        @test_throws "the state's arrays need at least" DraftState(head, stub_device(Int[]); nctx = 64, chunk = 8)
        release!(head)
        release!(m)
    finally
        FREE[] = 0
    end
end

@testitem "a load that fits exactly loads through load_model, and one byte less is refused before anything is uploaded" setup = [StubDevice] begin
    using AnviLLM, GGUFForge, KernelAbstractions

    f = AnviLLM.qwen4exp_synthetic(16)
    weights = sum(t -> t.name == "per_layer_token_embd.weight" ? 0 : length(GGUFForge.raw_tensor_bytes(f, t.name)), f.tensor_infos)
    try
        HOSTFREE[] = weights + AnviLLM.DEVICE_RESERVE - 1
        @test AnviLLM.free_device_memory(KernelAbstractions.get_backend(Array(UInt8[]))) == weights + AnviLLM.DEVICE_RESERVE - 1
        @test_throws "GiB of device memory are free" load_model(f, Array; warm = false, nctx = 64)
        HOSTFREE[] = weights + AnviLLM.DEVICE_RESERVE
        m = load_model(f, Array; warm = false, nctx = 64)
        @test m isa Model
        release!(m)
    finally
        HOSTFREE[] = nothing
    end
end

# Fixtures for the draft head's tests: greedy decoding through a speculator, and a model whose draft head predicts what
# the trunk does for most tokens.
@testmodule NanoSpec begin
    using AnviLLM, GGUFForge

    export speculate, echo_mtp!, load_tiered

    # Greedy decoding of `ntokens` tokens after `prompt` through a speculator with the head `head`, and its counts.
    function speculate(m, head, DevArray, prompt, ntokens; nmax = 3)
        st = ModelState(m, DevArray; nctx = 256, chunk = 8)
        ds = DraftState(head, DevArray; nctx = 256, chunk = 8)
        sp = Speculator(m, head, st, ds; nmax)
        got = generate!(sp, prompt, ntokens)
        stats = (; drafted = sp.drafted, accepted = sp.accepted, cycles = sp.cycles)
        foreach(release!, (st, ds, sp))
        return got, stats
    end

    set_bytes!(f, name, v) = (copyto!(reinterpret(eltype(v), GGUFForge.raw_tensor_bytes(f, name)), v); nothing)

    # Rewrites the weights of the randomized synthetic file `f` (with `mtp`) so that the head proposes what the trunk chooses for
    # most tokens: the trunk's layers add nothing to its streams, so its output depends on the last token alone (a fixed map from a
    # token to the next); the head's block adds nothing to its input, which is the token's normalized embedding, and its output
    # norm is the trunk's, scaled per value by `1 + noise * randn`, so that its choice differs from the trunk's for some tokens.
    function echo_mtp!(f, noise, seed)
        nl = Int(f.metadata["nemochonk.block_count"]) - 1
        S = Int(f.metadata["nemochonk.hyper_connection.count"])
        for info in f.tensor_infos
            name = info.name
            m = match(r"^blk\.(\d+)\.(.*)$", name)
            isnothing(m) && continue
            L, rest = parse(Int, m[1]), m[2]
            if L < nl
                endswith(rest, "_write.weight") && fill!(GGUFForge.raw_tensor_bytes(f, name), 0)
                endswith(rest, "_mix.weight") && set_bytes!(f, name, Float16.(vec([i == j ? 1.0 : 0.0 for i in 1:S, j in 1:S])))
            elseif rest in ("attn_output.weight", "ffn_latent_up.weight", "ffn_down_shexp.weight")
                fill!(GGUFForge.raw_tensor_bytes(f, name), 0)
            end
        end
        p = "blk.$nl."
        n = Int(f.metadata["nemochonk.embedding_length"])
        # `eh_proj` takes the embedding half of its input through: 127 * (1 / 127) on the diagonal of its first `n` columns.
        eh = GGUFForge.raw_tensor_bytes(f, p * "nextn.eh_proj.weight")
        fill!(eh, 0)
        blocks_per_row = 2n ÷ 32
        for r in 0:(n - 1)
            o = (r * blocks_per_row + r ÷ 32) * 34
            bits = reinterpret(UInt16, Float16(1 / 127))
            eh[o + 1] = bits % UInt8
            eh[o + 2] = (bits >> 8) % UInt8
            eh[o + 2 + r % 32 + 1] = 127
        end
        set_bytes!(f, p * "nextn.enorm.weight", ones(Float32, n))
        out_norm = copy(reinterpret(Float32, GGUFForge.raw_tensor_bytes(f, "output_norm.weight")))
        rng = AnviLLM.SynthRNG(UInt64(seed))
        set_bytes!(f, p * "nextn.shared_head_norm.weight", Float32[out_norm[i] * (1 + noise * AnviLLM.normal!(rng)) for i in 1:n])
        return f
    end

    # A model of `f` with tiered experts (static, host and disk tiers, a calibration and the smallest cache), predicting, and a reserved layer
    # for its head's experts; `f` is written to a file, which the store reads.
    function load_tiered(f, DevArray, TierSetup; mtp = true)
        path = AnviLLM.write_synthetic_gguf(joinpath(mktempdir(), "tier.gguf"), f)
        fm = read_gguf(path)
        m = load_model(fm, DevArray; warm = false, nctx = 256)
        # With `mtp` the calibration counts the head's experts too, and the head's bytes come out of the static tier: 1 MiB
        # or a little more is left to the experts.
        head = mtp ? load_draft_head(fm, DevArray, m; shared = true) : nothing
        counts = AnviLLM.record_expert_counts(m, [Int32.(mod.(7 .* (1:5) .+ 3, 500))]; tokens = 12, head)
        isnothing(head) || release!(head)
        release!(m)
        cal = AnviLLM.write_calibration(joinpath(mktempdir(), "tier.experts.toml"), fm, counts; nmax = mtp ? 1 : nothing)
        # What `load_model` takes out of the static tier with its defaults: one draft per cycle, prompt chunks of 64.
        hb() = AnviLLM.mtp_device_bytes(
            fm, AnviLLM.get_backend(DevArray(UInt8[])); nmax = 1, nctx = 256, chunk = 64, cache_k = F16Format(), cache_v = F16Format(),
            npred = Int(fm.metadata["nemochonk.expert_used_count"]),
        )
        static = mtp ? 1 + cld(sum(hb()), 1 << 20) : 1
        tiers = (expert_static_mib = static, expert_host_mib = 1, expert_calibration = cal, expert_mtp = mtp, expert_predict = true)
        mib = TierSetup.tiny_cache_mib(fm, DevArray; tiers...)
        return fm, load_model(fm, DevArray; warm = false, nctx = 256, expert_cache_mib = mib, tiers...)
    end
end

@testitem "nemochonk's draft head speculates deterministically, with drafts accepted" setup = [Dev, NanoSpec] begin
    using AnviLLM, GGUFForge

    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 21)
    echo_mtp!(f, 0.5, 4)
    m = load_model(f, DevArray; warm = false, nctx = 256)
    head = load_draft_head(f, DevArray, m; shared = true)
    @test head.model.streams == 1 && length(head.hnorm) == m.nembd
    prompt = Int.(mod.(11 .* (1:30) .+ 5, 500))
    ntokens = 40
    got, stats = speculate(m, head, DevArray, prompt, ntokens)
    @test speculate(m, head, DevArray, prompt, ntokens)[1] == got
    @test length(unique(got)) > 3
    @test stats.drafted > 0 && stats.cycles > 0
    # The head proposes the trunk's choice for most tokens, not all of them.
    @test 0 < stats.accepted < stats.drafted
    foreach(release!, (head, m))

    # Random trunk and head.
    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 21)
    m = load_model(f, DevArray; warm = false, nctx = 256)
    head = load_draft_head(f, DevArray, m; shared = true)
    got, stats = speculate(m, head, DevArray, prompt, ntokens)
    @test speculate(m, head, DevArray, prompt, ntokens)[1] == got
    @test length(unique(got)) > 3
    @test stats.drafted > 0
    foreach(release!, (head, m))
end

@testitem "nemochonk's draft head on rows equals the same rows in pieces and one step at a time" setup = [Dev] begin
    using AnviLLM, GGUFForge

    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 21)
    m = load_model(f, DevArray; warm = false, nctx = 64)
    head = load_draft_head(f, DevArray, m; shared = true)
    @test AnviLLM.hidden_width(m) == AnviLLM.hidden_width(head.model) == m.nembd
    ds = DraftState(head, DevArray; nctx = 64, chunk = 8)
    n = m.nembd
    h = DevArray(Float32.(sin.(0.37 .* (1:(3n)))))
    rows = Array(AnviLLM.draft_rows!(ds, head, [5, 9, 17], h, 0))
    hidden = Array(AnviLLM.last_hidden(ds, head, 3))
    @test all(isfinite, rows) && maximum(abs, rows) > 0
    AnviLLM.draft_rows!(ds, head, [5], h, 0)
    pieces = Array(AnviLLM.draft_rows!(ds, head, [9, 17], view(h, (n + 1):(3n)), 1))
    # A column's product with a row is summed in the same order whatever the number of columns
    # `matvec_cols!` runs (src/quant/cols.jl), so rows in pieces are the rows in one launch. The
    # last row goes through the same attention kernel in both: a backend with `batched_attention`
    # attends several rows with `attention_tokens_kernel!` and a single row with another kernel.
    @test pieces == rows
    step = Array(AnviLLM.draft_step!(ds, head, view(h, (2n + 1):(3n)), 2; token = 17))
    @test maximum(abs, step .- rows) <= 1.0e-5 * maximum(abs, rows)
    @test maximum(abs, Array(AnviLLM.step_hidden(ds.st, head.model)) .- hidden) <= 1.0e-5 * maximum(abs, hidden)
    foreach(release!, (ds, head, m))
end

@testitem "nemochonk's draft head equals a Float64 transcription of llama.cpp's MTP graph" setup = [Dev, NanoRef] begin
    using AnviLLM, GGUFForge, Random

    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 21)
    m = load_model(f, DevArray; warm = false, nctx = 64)
    head = load_draft_head(f, DevArray, m; shared = true)
    ds = DraftState(head, DevArray; nctx = 64, chunk = 8)
    n, nh, hd, E, k = m.nembd, 2, 128, 16, 4
    L = 6
    p = "blk.$L."
    eps = Float64(1.0f-5)
    scale = Float64(3.16f0)

    # A weight as a Float64 matrix (its rows by `K`), dequantized by the row dequantizer.
    function dense(name)
        w = AnviLLM.QWeight(f, name, DevArray)
        nrows = sizeof(w.data) ÷ (w.K ÷ AnviLLM.block_elems(w.fmt) * AnviLLM.block_bytes(w.fmt))
        out = DevArray(zeros(Float32, nrows * w.K))
        AnviLLM.dequant_rows!(w.fmt, out, w.data, DevArray(Int32.(0:(nrows - 1))), w.K)
        return permutedims(reshape(Float64.(Array(out)), w.K, nrows))
    end
    vec64(name) = Float64.(AnviLLM.float_tensor(f, name))
    embed, output = dense("token_embd.weight"), dense("output.weight")
    EH, Wq, Wk, Wv, Wo = (dense(p * s) for s in ("nextn.eh_proj.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"))
    up, dn = dense(p * "ffn_up_exps.weight"), dense(p * "ffn_down_exps.weight")
    F, d = size(up, 1) ÷ E, size(up, 2)
    w = (;
        n, d, F, E, router = dense(p * "ffn_gate_inp.weight"), bias = vec64(p * "exp_probs_b.bias"), down = dense(p * "ffn_latent_down.weight"),
        up = [up[((e - 1) * F + 1):(e * F), :] for e in 1:E], dn = [dn[((e - 1) * d + 1):(e * d), :] for e in 1:E], rnorm = vec64(p * "ffn_routed_norm.weight"),
        lup = dense(p * "ffn_latent_up.weight"), sup = dense(p * "ffn_up_shexp.weight"), sdown = dense(p * "ffn_down_shexp.weight"),
    )
    enorm, hnorm, snorm = (vec64(p * "nextn." * s * ".weight") for s in ("enorm", "hnorm", "shared_head_norm"))
    attn_norm, ffn_norm, pre_exp_norm = (vec64(p * s) for s in ("attn_norm.weight", "ffn_norm.weight", "ffn_pre_exp_norm.weight"))

    # nemochonk.cpp's build_mtp and build_mqa on the rows of `tokens` with the trunk's outputs `H` before them (columns); the
    # logits of the last row. `variant` names a deliberate departure from it, which a test of the head must notice.
    function reference(tokens, H; variant = :llama)
        T = length(tokens)
        Kc, Vc = zeros(hd, T), zeros(hd, T)
        logits = nothing
        for i in 1:T
            e = rms64(embed[tokens[i] + 1, :], enorm, eps)
            hh = rms64(Float64.(H[:, i]), hnorm, eps)
            x = variant == :swap ? EH * [hh; e] : EH * [e; hh]
            a = rms64(x, attn_norm, eps)
            Kc[:, i], Vc[:, i] = Wk * a, Wv * a
            q = reshape(Wq * a, hd, nh) ./ sqrt(hd)
            att = zeros(hd, nh)
            for g in 1:nh
                sc = Kc[:, 1:i]' * q[:, g]
                pr = exp.(sc .- maximum(sc))
                att[:, g] = Vc[:, 1:i] * (pr ./ sum(pr))
            end
            r = x .+ Wo * vec(att)
            c = rms64(r, ffn_norm, eps)
            routed = rms64(variant == :post_attention ? r : x, pre_exp_norm, eps)
            _, _, moe = moe_reference(w, c, routed, eps; k, scale)
            y = r .+ moe
            z = variant == :no_head_norm ? rms64(y, ones(n), eps) : rms64(y, snorm, eps)
            logits = output * z
        end
        return logits
    end

    rng = Xoshiro(3)
    tokens = [5, 9, 17, 3]
    H = randn(rng, Float32, n, length(tokens))
    got = Float64.(Array(AnviLLM.draft_rows!(ds, head, tokens, DevArray(vec(H)), 0)))
    want = reference(tokens, H)
    scale_of = maximum(abs, want)
    @test scale_of > 0.1
    @test maximum(abs, got .- want) <= 2.0e-3 * scale_of
    # Each departure from the graph moves the logits by far more than that tolerance.
    for variant in (:swap, :post_attention, :no_head_norm)
        @test maximum(abs, got .- reference(tokens, H; variant)) > 0.05 * scale_of
    end
    foreach(release!, (ds, head, m))
end

@testitem "a draft block that is not an attention layer with experts is refused naming the shape" setup = [Dev] begin
    using AnviLLM, GGUFForge

    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 21)
    m = load_model(f, DevArray; warm = false, nctx = 64)
    kv = f.metadata["nemochonk.attention.head_count_kv"]
    eff = f.metadata["nemochonk.expert_feed_forward_length"]
    kv[end] = 0
    @test_throws "expected a nemochonk MTP attention and MoE layer" load_draft_head(f, DevArray, m; shared = true)
    kv[end] = 1
    eff[end] = 0
    @test_throws "expected a nemochonk MTP attention and MoE layer" load_draft_head(f, DevArray, m; shared = true)
    release!(m)
end

@testitem "a draft head that does not fit the free device memory is refused before anything is uploaded" setup = [StubDevice] begin
    using AnviLLM, GGUFForge

    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 21)
    m = load_model(f, Array; warm = false, nctx = 64)
    # The head's own tensors: its block's, since the embedding and the output head are the target's.
    need = sum(t -> startswith(t.name, "blk.6.") ? length(GGUFForge.raw_tensor_bytes(f, t.name)) : 0, f.tensor_infos)
    try
        HOSTFREE[] = need + AnviLLM.DEVICE_RESERVE - 1
        @test_throws "the draft head's tensors take" load_draft_head(f, Array, m; shared = true)
        HOSTFREE[] = need + AnviLLM.DEVICE_RESERVE
        head = load_draft_head(f, Array, m; shared = true)
        @test head isa DraftHead
        release!(head)
        # Without `shared`, the head also holds the file's embedding and output, but none of the trunk's blocks.
        own = sum(t -> startswith(t.name, "blk.") && !startswith(t.name, "blk.6.") ? 0 : length(GGUFForge.raw_tensor_bytes(f, t.name)), f.tensor_infos)
        HOSTFREE[] = own + AnviLLM.DEVICE_RESERVE - 1
        @test_throws "the draft head's tensors take" load_draft_head(f, Array, m)
        HOSTFREE[] = own + AnviLLM.DEVICE_RESERVE
        release!(load_draft_head(f, Array, m))
    finally
        HOSTFREE[] = nothing
    end
    release!(m)
end

@testitem "a hidden state on another device than the draft state's is refused" setup = [Dev, NanoSpec] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, GGUFForge

    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 21)
    m = load_model(f, DevArray; warm = false, nctx = 64)
    head = load_draft_head(f, DevArray, m; shared = true)
    ds = DraftState(head, DevArray; nctx = 64, chunk = 8)
    host = zeros(Float32, m.nembd)
    @test_throws "not on the draft state's device" AnviLLM.draft_rows!(ds, head, [5], host, 0)
    @test_throws "not on the draft state's device" AnviLLM.draft_step!(ds, head, host, 0; token = 5)
    foreach(release!, (ds, head, m))
end

@testitem "nemochonk speculation with the tiered store is deterministic, and the head's rows equal the resident ones bit for bit" setup = [Dev, TierSetup, NanoSpec] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    prompt = Int.(mod.(11 .* (1:30) .+ 5, 500))
    # The head's experts are a layer of the store: its layer count, the tiers and the head's own reads show it.
    fr = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 33, experts = 16)
    resident = load_model(fr, DevArray; warm = false, nctx = 256)
    head0 = load_draft_head(fr, DevArray, resident; shared = true)
    ds0 = DraftState(head0, DevArray; nctx = 64, chunk = 8)
    n = resident.nembd
    h = DevArray(Float32.(sin.(0.37 .* (1:(3n)))))
    want_rows = Array(AnviLLM.draft_rows!(ds0, head0, [5, 9, 17], h, 0))
    foreach(release!, (ds0, head0, resident))

    fm, m = load_tiered(fr, DevArray, TierSetup)
    off = m.offload
    ntrunk = length(off.layers)
    @test size(off.store.tier, 1) == ntrunk + 1 && isempty(off.heads)
    head = load_draft_head(fm, DevArray, m; shared = true)
    @test length(off.heads) == 1 && length(off.layers) == ntrunk
    layer = only(off.heads)
    @test layer.index == ntrunk
    # The head's layer is never predicted: the trunk's last routed layer predicts nothing, nor does the head's.
    @test !layer.has_next && [l.has_next for l in off.layers] == [fill(true, ntrunk - 1); false]
    ds = DraftState(head, DevArray; nctx = 64, chunk = 8)
    reset_offload_stats!(m)
    @test AnviLLM.draft_rows!(ds, head, [5, 9, 17], h, 0) |> Array == want_rows
    # Only the head ran: what it demanded came from the store's host and disk tiers.
    s = offload_stats(m)
    @test s.demand_misses > 0 && s.host_misses + s.disk_reads > 0
    @test any(>(0), view(off.uses, (layer.base + 1):(layer.base + off.E)))
    release!(ds)

    # Random trunk and head.
    got, stats = speculate(m, head, DevArray, prompt, 40)
    @test speculate(m, head, DevArray, prompt, 40)[1] == got
    @test length(unique(got)) > 3
    @test stats.drafted > 0

    # A head gives its layer up on release, and a head that fails to load leaves none: loading again works.
    release!(head)
    @test isempty(off.heads)
    kv = fm.metadata["nemochonk.attention.head_count_kv"]
    kv[end] = 0
    @test_throws "expected a nemochonk MTP attention and MoE layer" load_draft_head(fm, DevArray, m; shared = true)
    kv[end] = 1
    @test isempty(off.heads)
    head = load_draft_head(fm, DevArray, m; shared = true)
    @test length(off.heads) == 1
    @test speculate(m, head, DevArray, prompt, 40)[1] == got
    foreach(release!, (head, m))

    # Speculation on a model whose head proposes mostly what the trunk chooses.
    fe = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 34, experts = 16)
    echo_mtp!(fe, 0.5, 4)
    fm, m = load_tiered(fe, DevArray, TierSetup)
    head = load_draft_head(fm, DevArray, m; shared = true)
    reset_offload_stats!(m)
    got, stats = speculate(m, head, DevArray, prompt, 40)
    @test stats.drafted > 0 && 0 < stats.accepted < stats.drafted
    s = offload_stats(m)
    @test s.host_misses + s.disk_reads > 0
    @test any(>(0), view(m.offload.uses, (only(m.offload.heads).base + 1):(only(m.offload.heads).base + m.offload.E)))
    @test speculate(m, head, DevArray, prompt, 40)[1] == got
    @test length(unique(got)) > 3
    foreach(release!, (head, m))

    # Random trunk and head.
    fr = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 35, experts = 16)
    fm, m = load_tiered(fr, DevArray, TierSetup)
    head = load_draft_head(fm, DevArray, m; shared = true)
    got, stats = speculate(m, head, DevArray, prompt, 40)
    @test speculate(m, head, DevArray, prompt, 40)[1] == got
    @test length(unique(got)) > 3
    @test stats.drafted > 0
    foreach(release!, (head, m))
end

@testitem "expert_mtp is refused for an architecture whose head the store does not serve" setup = [Dev] begin
    using AnviLLM

    @test AnviLLM.mtp_in_store(AnviLLM.nemochonk_synthetic_gguf(; mtp = true))
    f = AnviLLM.qwen4exp_synthetic(; mtp = true)
    @test !AnviLLM.mtp_in_store(f)
    @test_throws "not served by the expert store" load_model(f, DevArray; warm = false, nctx = 64, expert_cache_mib = 8, expert_mtp = true)
end

@testitem "a head of a model whose experts are offloaded without the head's layer is refused" setup = [Dev, TierSetup, NanoSpec] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    f = AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 33, experts = 16)
    fm, m = load_tiered(f, DevArray, TierSetup; mtp = false)
    @test_throws "load it with expert_mtp = true" load_draft_head(fm, DevArray, m; shared = true)
    release!(m)
end

@testitem "releasing a shared draft head frees none of what its target uses" setup = [Dev] begin
    using AnviLLM

    # `release!` frees the arrays listed in `owned`: the ones the head allocated, never the embedding or output head it shares.
    for f in (AnviLLM.nemochonk_synthetic_gguf(; mtp = true, seed = 21), AnviLLM.qwen4exp_synthetic(16; mtp = true))
        m = load_model(f, Array; warm = false, nctx = 64)
        head = load_draft_head(f, Array, m; shared = true)
        @test head.model.embed === m.embed && head.model.output.w === m.output.w
        @test !isempty(head.owned)
        target = Set{UInt}()
        function arrays!(x)
            x isa AbstractArray && isbitstype(eltype(x)) && return push!(target, objectid(x))
            (isbits(x) || x isa Union{Module, Type, Function, AbstractString, Symbol}) && return nothing
            x isa AbstractArray ? foreach(arrays!, x) : foreach(i -> isdefined(x, i) && arrays!(getfield(x, i)), 1:nfields(x))
            return nothing
        end
        arrays!(m.embed); arrays!(m.output.w)
        @test all(a -> objectid(a) ∉ target, head.owned)
        # The embedding's array is the target's, not a copy the head made.
        @test head.model.embed.data === m.embed.data
        release!(head)
        release!(m)
    end
end

@testitem "a state that fits exactly with the reserve is built, and one byte less is refused" setup = [StubDevice] begin
    using AnviLLM, GGUFForge

    try
        f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16))
        m = load_model(f, Array; warm = false, nctx = 64)
        FREE[] = 1 << 40
        release!(ModelState(m, stub_device(Int[]); nctx = 256))
        need = (1 << 40) - FREE[]

        FREE[] = need + AnviLLM.DEVICE_RESERVE - 1
        @test_throws "GiB must stay free" ModelState(m, stub_device(Int[]); nctx = 256)
        FREE[] = need + AnviLLM.DEVICE_RESERVE
        st = ModelState(m, stub_device(Int[]); nctx = 256)
        @test st isa ModelState
        release!(st)
        release!(m)
    finally
        FREE[] = 0
    end
end

@testitem "a speculator whose buffers and trail, or whose warm-up, would leave less than the reserve free is refused" setup = [StubDevice] begin
    using AnviLLM, GGUFForge

    f = AnviLLM.qwen4exp_synthetic(16; mtp = true)
    m = load_model(f, Array; warm = false, nctx = 64)
    head = load_draft_head(f, Array, m; shared = true)
    st = ModelState(m, Array; nctx = 64, chunk = 8)
    ds = DraftState(head, Array; nctx = 64, chunk = 8)
    nmax = 3
    hw = AnviLLM.hidden_width(m)
    buffers = 4 * ((m.output.w.M + hw) * (nmax + 1) + hw) + 4 * (nmax + 1 + nmax)
    trail = AnviLLM.trail_bytes((st.states, st.aux), nmax + 1)
    @test trail > 0
    try
        HOSTFREE[] = buffers + trail + AnviLLM.DEVICE_RESERVE - 1
        err = try
            Speculator(m, head, st, ds; nmax)
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("the speculator needs", err.msg) && occursin("logits and token rows", err.msg) && occursin("trail of 4 slots", err.msg)
        @test occursin("GiB must stay free", err.msg)
        HOSTFREE[] = buffers + trail + AnviLLM.DEVICE_RESERVE
        sp = Speculator(m, head, st, ds; nmax)
        @test sp isa Speculator
        release!(sp)
        # The estimate fits, but the warm-up leaves less than the reserve free: the first reading is the estimate's, each
        # later one a byte below the reserve.
        readings = Ref(0)
        HOSTFREE[] = () -> (readings[] += 1; isone(readings[]) ? buffers + trail + AnviLLM.DEVICE_RESERVE : AnviLLM.DEVICE_RESERVE - 1)
        err = try
            Speculator(m, head, st, ds; nmax)
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("after the speculator's warm-up", err.msg) && occursin("GiB must stay free", err.msg)
        @test readings[] == 3
        # The state the refused speculator was made for still makes one.
        HOSTFREE[] = buffers + trail + AnviLLM.DEVICE_RESERVE
        sp = Speculator(m, head, st, ds; nmax)
        @test sp isa Speculator
        release!(sp)
    finally
        HOSTFREE[] = nothing
    end
    foreach(release!, (ds, st, head, m))
end

@testitem "trail_bytes is what enable_trail! allocates, for recurrent states and hyper-connection history" begin
    using AnviLLM, GGUFForge

    # Bytes held by the trail arrays of every state in `x`.
    held(r::AnviLLM.RecurrentState) = sizeof(r.conv_trail) + sizeof(r.s_trail)
    held(a::AnviLLM.HCAux) = sizeof(a.hist_trail)
    held(t::Union{Tuple, AbstractArray}) = sum(held, t; init = 0)
    held(::AbstractArray{<:Number}) = 0
    held(_) = 0

    cases = (
        "recurrent" => load_model(AnviLLM.qwen4exp_synthetic(16; mtp = true), Array; warm = false, nctx = 64),
        "hyper-connection" => load_model(read_gguf(AnviLLM.nemochonk_synthetic(; seed = 31, experts = 16)), Array; warm = false, nctx = 64),
    )
    for (name, m) in cases
        st = ModelState(m, Array; nctx = 64, chunk = 8)
        for n in (2, 4)
            before = held((st.states, st.aux))
            predicted = AnviLLM.trail_bytes((st.states, st.aux), n)
            @test predicted > 0
            AnviLLM.enable_trail!(st, n)
            @test held((st.states, st.aux)) - before == predicted
            @test AnviLLM.trail_bytes((st.states, st.aux), n) == 0
        end
        release!(st)
        release!(m)
    end
end
