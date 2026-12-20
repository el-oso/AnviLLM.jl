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
    using AnviLLM, Random
    export hdn_weights, hdn_reference!, RefState

    const HEADS, DK, DV, R, KW = 2, 64, 32, 3, 4
    const NEMBD = 64
    mutable struct RefState
        conv::Matrix{Float64}
        s::Vector{Matrix{Float64}}
    end
    const CH = HEADS * (DK + R * (DK + DV))

    f64(x) = Float64.(x)
    silu64(x) = x / (1 + exp(-x))
    softplus64(x) = log1p(exp(x))

    # Random weights as host arrays; `dev` puts them on the device as `AnviLLM.QWeight`s of Float32.
    function hdn_weights(rng; decay_min = 0.0f0)
        mat(rows, cols, s = 0.4f0) = s .* randn(rng, Float32, rows, cols)
        return (
            wq = mat(HEADS * DK, NEMBD), wk = mat(R * HEADS * DK, NEMBD), wv = mat(R * HEADS * DV, NEMBD),
            wgate = mat(HEADS * DV, NEMBD), walpha = mat(HEADS, NEMBD), wbeta = mat(R * HEADS, NEMBD),
            conv = 0.5f0 .* randn(rng, Float32, KW, CH), dt_bias = randn(rng, Float32, HEADS),
            a = -abs.(randn(rng, Float32, HEADS)) .- 0.1f0, norm = 1 .+ 0.2f0 .* randn(rng, Float32, HEADS * DV),
            wo = mat(NEMBD, HEADS * DV), decay_min,
        )
    end

    # llama.cpp's `build_gdp` and the gated delta net op, one position at a time, in Float64. `st`
    # holds the convolution's previous inputs (`conv`, KW - 1 columns) and the state (`s`, per head `S[i, j]`
    # of dk × dk, the columns past dv staying zero). Returns the output for the column `x`.
    function hdn_reference!(st, w, x, eps_l2, eps_norm)
        x = f64(x)
        qkv = vcat(f64(w.wq) * x, f64(w.wk) * x, f64(w.wv) * x)
        cw = f64(w.conv)
        mixed = [
            silu64(sum(cw[j, c] * (j < KW ? st.conv[c, j] : qkv[c]) for j in 1:KW)) for c in 1:CH
        ]
        st.conv = hcat(st.conv[:, 2:end], qkv)
        l2(v) = v ./ sqrt(sum(abs2, v) + eps_l2)
        q = [l2(mixed[(h - 1) * DK .+ (1:DK)]) for h in 1:HEADS]
        kbase(u, h) = HEADS * DK + (u * HEADS + h - 1) * DK
        vbase(u, h) = HEADS * DK * (1 + R) + (u * HEADS + h - 1) * DV
        beta = 1 ./ (1 .+ exp.(-(f64(w.wbeta) * x)))
        g = [softplus64(sum(f64(w.walpha)[h, :] .* x) + w.dt_bias[h]) * w.a[h] for h in 1:HEADS]
        w.decay_min < 0 && (g = clamp.(g, w.decay_min, 0.0))
        out = zeros(HEADS * DV)
        for h in 1:HEADS
            S = st.s[h]
            for u in 0:(R - 1)
                u == 0 && (S = S .* exp(g[h]))
                k = l2(mixed[kbase(u, h) .+ (1:DK)])
                v = vcat(mixed[vbase(u, h) .+ (1:DV)], zeros(DK - DV))
                d = (v .- S' * k) .* beta[u * HEADS + h]
                S = S .+ k * d'
            end
            st.s[h] = S
            out[(h - 1) * DV .+ (1:DV)] = (S' * q[h])[1:DV] ./ sqrt(DK)
        end
        out .*= silu64.(f64(w.wgate) * x)
        for h in 1:HEADS
            seg = out[(h - 1) * DV .+ (1:DV)]
            out[(h - 1) * DV .+ (1:DV)] = seg ./ sqrt(sum(abs2, seg) / DV + eps_norm)
        end
        return f64(w.wo) * (out .* f64(w.norm))
    end
end

@testitem "a Householder delta net step equals a Float64 transcription of llama.cpp's graph" setup = [Dev, HDNRef] begin
    using AnviLLM, Random
    using AnviLLM: HDNSpec, HouseholderDeltaNet, QWeight, F32Format

    qw(m) = QWeight(DevArray(vec(permutedims(m))), F32Format(), size(m, 2), size(m, 1))
    for decay_min in (0.0f0, -0.05f0), T in (1, 5, 64)
        rng = Xoshiro(41 + T)
        w = hdn_weights(rng; decay_min)
        spec = HDNSpec(; heads = HDNRef.HEADS, dk = HDNRef.DK, dv = HDNRef.DV, r = HDNRef.R, conv = HDNRef.KW, eps_l2 = 1.0f-6, eps_norm = 1.0f-6, decay_min)
        d = HouseholderDeltaNet(
            spec, qw(w.wq), qw(w.wk), qw(w.wv), qw(w.wgate), qw(w.walpha), qw(w.wbeta),
            DevArray(vec(w.conv)), DevArray(w.dt_bias), DevArray(w.a), DevArray(w.norm), qw(w.wo),
        )
        r = AnviLLM.state_for(d, 0, nothing, DevArray)
        @test length(r.conv) == 3 * HDNRef.CH && length(r.s) == HDNRef.HEADS * HDNRef.DK^2
        X = randn(rng, Float32, HDNRef.NEMBD, T)
        y = DevArray(zeros(Float32, HDNRef.NEMBD * T))
        AnviLLM.householder_mix!(y, d, r, DevArray(vec(X)), T)

        st = RefState(zeros(HDNRef.CH, HDNRef.KW - 1), [zeros(HDNRef.DK, HDNRef.DK) for _ in 1:HDNRef.HEADS])
        want = reduce(hcat, [hdn_reference!(st, w, X[:, t], 1.0e-6, 1.0e-6) for t in 1:T])
        got = reshape(Array(y), HDNRef.NEMBD, T)
        @test maximum(abs, got .- want) ≤ 1.0f-4 * maximum(abs, want)
        # The state: per head S[i, j] at (i - 1) * dk + j, as the delta rule of `GatedDeltaNet` keeps it.
        gs = reshape(Array(r.s), HDNRef.DK, HDNRef.DK, HDNRef.HEADS)
        ws = cat((permutedims(S) for S in st.s)...; dims = 3)
        @test maximum(abs, gs .- ws) ≤ 1.0f-4 * maximum(abs, ws)
        gc = reshape(Array(r.conv), HDNRef.CH, HDNRef.KW - 1)
        @test maximum(abs, gc .- st.conv) ≤ 1.0f-4 * maximum(abs, st.conv)
    end
end

@testitem "a trail rolls back the Householder delta net's state to any position of a chunk" setup = [Dev, HDNRef] begin
    using AnviLLM, Random
    using AnviLLM: HDNSpec, HouseholderDeltaNet, QWeight, F32Format

    qw(m) = QWeight(DevArray(vec(permutedims(m))), F32Format(), size(m, 2), size(m, 1))
    rng = Xoshiro(77)
    w = hdn_weights(rng)
    spec = HDNSpec(; heads = HDNRef.HEADS, dk = HDNRef.DK, dv = HDNRef.DV, r = HDNRef.R, conv = HDNRef.KW, eps_norm = 1.0f-6)
    d = HouseholderDeltaNet(
        spec, qw(w.wq), qw(w.wk), qw(w.wv), qw(w.wgate), qw(w.walpha), qw(w.wbeta),
        DevArray(vec(w.conv)), DevArray(w.dt_bias), DevArray(w.a), DevArray(w.norm), qw(w.wo),
    )
    T = 37
    X = DevArray(vec(randn(rng, Float32, HDNRef.NEMBD, T)))
    run!(r, p) = AnviLLM.householder_mix!(DevArray(zeros(Float32, HDNRef.NEMBD * p)), d, r, view(X, 1:(HDNRef.NEMBD * p)), p)

    r = AnviLLM.state_for(d, 0, nothing, DevArray)
    r = AnviLLM.grow_trail(r, T)
    @test AnviLLM.trail_slots(r) == T
    run!(r, T)
    for p in 0:(T - 1)
        AnviLLM.rollback_to!(r, p)
        fresh = AnviLLM.state_for(d, 0, nothing, DevArray)
        p > 0 && run!(fresh, p)
        @test Array(r.conv) == Array(fresh.conv)
        @test Array(r.s) == Array(fresh.s)
        # The slot continues as the fresh run does with the next token.
        xn = view(X, (HDNRef.NEMBD * p + 1):(HDNRef.NEMBD * (p + 1)))
        ya, yb = DevArray(zeros(Float32, HDNRef.NEMBD)), DevArray(zeros(Float32, HDNRef.NEMBD))
        AnviLLM.householder_mix!(ya, d, r, xn, 1)
        AnviLLM.householder_mix!(yb, d, fresh, xn, 1)
        @test Array(ya) == Array(yb)
        @test Array(r.s) == Array(fresh.s)
        AnviLLM.clear_recurrent!(r)
        run!(r, T)   # refill the trail for the next position
    end
    # A snapshot copies the recurrent state.
    snap = AnviLLM.saved_state(r, 0, copy)
    @test Array(snap.s) == Array(r.s) && Array(snap.conv) == Array(r.conv)
end
