@testitem "hyper-connection steps equal a Float64 transcription of llama.cpp's graph" setup = [Dev] begin
    using AnviLLM, GGUFForge, Random

    rng = Xoshiro(4)
    m = load_model(first(AnviLLM.synthetic_ggufs(Val(:qwen4exp))), DevArray; warm = false, nctx = 32)
    st = ModelState(m, DevArray; nctx = 32, graphs = false)
    S, n, rank = 2, 256, 32
    C = S * n
    eps = Float64(m.eps)
    sigmoid(x) = 1 / (1 + exp(-x))
    silu(x) = x * sigmoid(x)
    # A weight of M rows of K values, as a QWeight and as a matrix.
    function weight(M, K)
        w = randn(rng, Float32, M, K) ./ sqrt(Float32(K))
        return AnviLLM.QWeight(DevArray(vec(permutedims(w))), F32Format(), K, M), Float64.(w)
    end
    gnorm(x, w) = vcat((x[(s * n + 1):((s + 1) * n)] ./ sqrt(sum(abs2, x[(s * n + 1):((s + 1) * n)]) / n + eps) for s in 0:(S - 1))...) .* w

    # hc_pre!: the mixed input and the injection logits.
    for ninject in (S, 0)
        down, wd = weight(rank + ninject, C)
        up, wu = weight(C, rank)
        gamma = 1 .+ 0.3f0 .* randn(rng, Float32, C)
        mix = AnviLLM.HCMix(DevArray(gamma), down, up, S, n, ninject)
        x = randn(rng, Float32, C)
        copyto!(st.x, x)
        AnviLLM.hc_pre!(st, m, mix)
        xn = gnorm(Float64.(x), Float64.(gamma))
        lo = wd * xn ./ S
        low = silu.(lo[1:rank])
        gate = wu * low
        mixed = sum(xn[(s * n + 1):((s + 1) * n)] .* sigmoid.(gate[(s * n + 1):((s + 1) * n)]) for s in 0:(S - 1)) ./ S
        @test maximum(abs.(Array(st.h)[1:n] .- mixed)) < 2.0e-5 * maximum(abs, mixed)
        ninject > 0 && @test maximum(abs.(Array(st.buf.hc_inj)[1:ninject] .- lo[(rank + 1):end])) < 2.0e-5 * maximum(abs, lo)

        # hc_combine!: every stream gets the output scaled by 2 sigmoid(its injection logit).
        if ninject > 0
            o = randn(rng, Float32, n)
            copyto!(view(st.o, 1:n), o)
            AnviLLM.hc_combine!(st, mix)
            want = Float64.(x) .+ vcat((Float64.(o) .* 2 .* sigmoid(lo[rank + s + 1]) for s in 0:(S - 1))...)
            @test maximum(abs.(Array(st.x) .- want)) < 2.0e-5 * maximum(abs, want)
        end
    end
end

@testitem "the per-layer embedding step equals a Float64 transcription of llama.cpp's graph" setup = [Dev] begin
    using AnviLLM, GGUFForge, Random

    rng = Xoshiro(5)
    m = load_model(first(AnviLLM.synthetic_ggufs(Val(:qwen4exp))), DevArray; warm = false, nctx = 32)
    st = ModelState(m, DevArray; nctx = 32, graphs = false)
    S, n = 2, 256
    C = S * n
    kern, dil = 4, 3
    H = (kern - 1) * dil
    eps = Float64(m.eps)
    sigmoid(x) = 1 / (1 + exp(-x))
    silu(x) = x * sigmoid(x)
    function weight(M, K)
        w = randn(rng, Float32, M, K) ./ sqrt(Float32(K))
        return AnviLLM.QWeight(DevArray(vec(permutedims(w))), F32Format(), K, M), Float64.(w)
    end
    gnorm(x, w) = vcat((x[(s * n + 1):((s + 1) * n)] ./ sqrt(sum(abs2, x[(s * n + 1):((s + 1) * n)]) / n + eps) for s in 0:(S - 1))...) .* w
    key, wk = weight(C, n)
    value, wv = weight(n, n)
    nk, nq, nc = (1 .+ 0.3f0 .* randn(rng, Float32, C) for _ in 1:3)
    conv = randn(rng, Float32, kern, C)
    ple = AnviLLM.PLEBlock(key, value, DevArray(nk), DevArray(nq), DevArray(nc), DevArray(vec(conv)), S, n, kern, dil)
    hist = Ref(zeros(Float64, H, C))    # oldest first
    xs = Vector{Float64}.(eachcol(randn(rng, Float32, C, 12)))
    for (t, x) in enumerate(xs)
        emb = randn(rng, Float32, n)
        copyto!(st.x, Float32.(x))
        copyto!(view(st.buf.ple_emb, 1:n), emb)
        AnviLLM.ple_apply!(st, m, ple)

        k = gnorm(wk * Float64.(emb), Float64.(nk))
        q = gnorm(x, Float64.(nq))
        v = wv * Float64.(emb)
        s = [sum(k[(g * n + 1):((g + 1) * n)] .* q[(g * n + 1):((g + 1) * n)]) / sqrt(n) for g in 0:(S - 1)]
        gate = sigmoid.(sign.(s) .* sqrt.(max.(abs.(s), 1.0e-6)))
        gated = vcat((v .* gate[g + 1] for g in 0:(S - 1))...)
        cur = gnorm(gated, Float64.(nc))
        padded = vcat(hist[], cur')
        out = [sum(Float64(conv[j, c]) * padded[(j - 1) * dil + 1, c] for j in 1:kern) for c in 1:C]
        hist[] = padded[2:end, :]
        want = x .+ gated .+ silu.(out)
        @test maximum(abs.(Array(st.x) .- want)) < 5.0e-5 * maximum(abs, want)
    end
end

@testitem "the per-layer embedding rows follow llama.cpp's hash and the host decoder equals the device's" setup = [Dev] begin
    using AnviLLM, GGUFForge, Random

    rng = Xoshiro(6)
    dim, nrows = 128, 300
    bytes = rand(rng, UInt8, nrows * (dim ÷ 32) * 18)
    for b in 0:(nrows * (dim ÷ 32) - 1)
        bytes[(b * 18 + 1):(b * 18 + 2)] .= reinterpret(UInt8, [Float16(0.01 + 0.002 * (b % 7))])
    end
    mult = UInt64[0x0000158eeb0ed789, 0x0000124a0230ff35, 0x00000752f6eb3ba7]
    offs = collect(0:20:140)
    vocab = UInt64[19, 17, 13, 11, 7, 5, 3, 2]
    host = AnviLLM.HCHost(bytes, IQ4_NLFormat(), mult, offs, vocab; dim, heads_per_ngram = 4, ngram = 3, eos = 9, max_context = 100, hist_len = 9, channels = 8)

    # llama.cpp's llm_graph_input_qwen4exp_ple::set_input for one token, written out.
    function ref_rows(tok, prev)    # prev: the predecessors, nearest first, -1 when missing
        ctx = Int[tok]
        cut = false
        for s in 1:2
            t = cut ? -1 : prev[s]
            cut = cut || t < 0 || t == 9
            push!(ctx, cut ? 9 : t)
        end
        rows = Int[]
        for nn in 2:3
            mixed = UInt64(ctx[1]) * mult[1]
            for j in 2:nn
                mixed = xor(mixed, UInt64(ctx[j]) * mult[j])
            end
            for g in 0:3
                h = (nn - 2) * 4 + g + 1
                push!(rows, Int(mixed % vocab[h]) + offs[h])
            end
        end
        return rows
    end
    for tok in (0, 1, 9, 77, 248043), prev in ((-1, -1), (5, -1), (5, 6), (9, 6), (5, 9), (-1, 6), (9, 9), (123456, 7))
        @test AnviLLM.ple_rows(host, tok, prev...) == ref_rows(tok, prev)
    end

    # Rows decode as the device's dequantizer does.
    rows = Int32[0, 1, 150, nrows - 1]
    out = devzeros(Float32, dim * length(rows))
    dequant_rows!(IQ4_NLFormat(), out, DevArray(bytes), DevArray(rows), dim)
    got = reshape(Array(out), dim, length(rows))
    for (i, r) in enumerate(rows)
        @test AnviLLM.ple_row!(zeros(Float32, dim), host, Int(r)) == got[:, i]
    end
end

@testitem "qwen4exp runs positions, snapshots the per-layer state, and refuses past the file's context length" setup = [Dev] begin
    using AnviLLM, GGUFForge

    f = first(AnviLLM.synthetic_ggufs(Val(:qwen4exp)))
    bound = 4096
    limit = Int(f.metadata["qwen4exp.context_length"])
    m = load_model(f, DevArray; warm = false, nctx = bound)
    @test m.streams == 2 && m.host.max_context == limit
    @test_throws "nctx = $(limit + 1) is past the model's $limit positions" ModelState(m, DevArray; nctx = limit + 1)

    toks = Int32[5, 17, 3, 5, 5, 17, 9, 100, 2, 7, 3, 3]
    st = ModelState(m, DevArray; nctx = bound)
    logits = Vector{Float32}[]
    snap = Ref{Any}(nothing)
    for (p, t) in enumerate(toks)
        forward!(st, m, t, p - 1)
        push!(logits, copy(Array(st.logits)))
        p == 6 && (snap[] = snapshot(st))
    end
    @test all(l -> all(isfinite, l), logits)
    # Restoring the snapshot and running the same tokens again repeats the logits.
    restore!(st, snap[])
    for p in 7:length(toks)
        forward!(st, m, toks[p], p - 1)
        @test Array(st.logits) == logits[p]
    end
    # A fresh state repeats all of them; reset! starts a sequence over.
    st2 = ModelState(m, DevArray; nctx = bound)
    for (p, t) in enumerate(toks)
        forward!(st2, m, t, p - 1)
        @test Array(st2.logits) == logits[p]
    end
    reset!(st2)
    forward!(st2, m, toks[1], 0)
    @test Array(st2.logits) == logits[1]
    @test_throws "position $limit is past the model's $limit positions" AnviLLM.before_step!(m.host, st2, m, limit, 1)
    release!(snap[])
    release!(st)
    release!(st2)
    release!(m)
end

@testitem "QSA's block keys, selection and attention equal a Float64 transcription of llama.cpp's graph" setup = [Dev] begin
    using AnviLLM, GGUFForge, Random

    rng = Xoshiro(11)
    D, NH, KP, TOP, ROT = 32, 2, 4, 6, 16
    HD, AH, NKV, NS = 256, 4, 2, 128
    base = 1.0f4
    eps = 1.0f-6
    dummy = AnviLLM.QWeight(DevArray(zeros(Float32, 8)), F32Format(), 8, 1)
    qn_w = 1 .+ 0.3f0 .* randn(rng, Float32, D)
    kn_w = 1 .+ 0.3f0 .* randn(rng, Float32, D)
    idx = AnviLLM.QSAIndexer(dummy, dummy, DevArray(qn_w), DevArray(kn_w), NH, D, KP, TOP, ROT, base)
    cache = AnviLLM.KVCache(DevArray(zeros(Float16, NS * NKV * HD)), DevArray(zeros(Float16, NS * NKV * HD)), NS)
    NP = NS ÷ KP + 1
    z(n) = DevArray(zeros(Float32, n))
    T = 61
    p0 = 10
    pos = Int32.(p0:(p0 + T - 1))
    b = (
        idx_k = z(D * T), idx_q = z(NH * D * T), idx_qn = z(NH * D * T), idx_pool = z(D * (cld(T, KP) + 1)),
        idx_sc = z(NP * T), idx_sel = DevArray(zeros(Int32, TOP * T)),
        qsa_m = z(AH * AnviLLM.qsa_split(T) * T), qsa_l = z(AH * AnviLLM.qsa_split(T) * T), qsa_acc = z(AH * AnviLLM.qsa_split(T) * HD * T),
    )
    function fresh()
        return AnviLLM.QSAState(cache, DevArray(zeros(Float16, NS * D)), DevArray(zeros(Float16, NP * D)))
    end

    # The raw keys of positions 0:(p0 + T - 1), stored in chunks as a prompt arrives: single tokens, then chunks.
    kraw_all = randn(rng, Float32, D, p0 + T)
    s = fresh()
    function feed!(range)
        T1 = length(range)
        copyto!(view(b.idx_k, 1:(D * T1)), vec(kraw_all[:, range .+ 1]))
        AnviLLM.qsa_index_keys!(s, idx, b, view(b.idx_k, 1:(D * T1)), DevArray(Int32.(range)), T1, eps)
    end
    for r in 0:(p0 - 1)
        feed!(r:r)
    end
    feed!(p0:(p0 + 19))
    feed!((p0 + 20):(p0 + T - 1))

    ik = Float64.(Array(s.ik)) |> v -> reshape(v, D, NS)
    @test ik[:, 1:(p0 + T)] == Float64.(Float16.(kraw_all))
    gnorm(x, w) = x ./ sqrt(sum(abs2, x) / length(x) + Float64(eps)) .* Float64.(w)
    function rope(x, pos)
        y = copy(x)
        half = ROT ÷ 2
        for i in 0:(half - 1)
            θ = pos * Float64(base)^(-2i / ROT)
            c, sn = cos(θ), sin(θ)
            y[i + 1] = x[i + 1] * c - x[i + half + 1] * sn
            y[i + half + 1] = x[i + 1] * sn + x[i + half + 1] * c
        end
        return y
    end
    pk = reshape(Float64.(Array(s.pk)), D, NP)
    nblocks = (p0 + T) ÷ KP
    for j in 0:(nblocks - 1)
        mean = sum(ik[:, j * KP + c + 1] for c in 0:(KP - 1)) ./ KP
        want = rope(gnorm(mean, kn_w), j * KP)
        @test maximum(abs.(pk[:, j + 1] .- want)) <= 2.0e-3 * maximum(abs, want)
    end
    @test all(iszero, pk[:, (nblocks + 1):end])

    # Selection: the TOP best blocks by relu-summed score among those complete before each position.
    qraw = randn(rng, Float32, NH * D, T)
    copyto!(view(b.idx_q, 1:(NH * D * T)), vec(qraw))
    AnviLLM.qsa_choose!(s, idx, b, view(b.idx_q, 1:(NH * D * T)), DevArray(pos), T, NP, eps)
    sel = reshape(Array(b.idx_sel), TOP, T)
    for t in 1:T
        r = pos[t]
        nv = (r + 1) ÷ KP
        qh = [rope(gnorm(Float64.(qraw[((h - 1) * D + 1):(h * D), t]), qn_w), r) for h in 1:NH]
        score(j) = sum(max(sum(qh[h] .* pk[:, j + 1]), 0.0) for h in 1:NH) / sqrt(D)
        got = nv <= TOP ? sel[1:nv, t] : sel[:, t]
        want = nv <= TOP ? collect(0:(nv - 1)) : sort(0:(nv - 1); by = score, rev = true)[1:TOP]
        @test sort(Int.(got)) == sort(want)
    end

    # Attention over the chosen cells and the incomplete block's, over caches of each format: the reference
    # reads the values the cache holds.
    q = randn(rng, Float32, AH * HD, T) ./ 4    # scores of spread 4: the softmax is not so sharp that rounding order matters
    for fmt in (F16Format(), Q8_0Format(), Q4_0Format())
        rows(x) = eachcol(reshape(x, HD, :))
        function store(x)
            fmt isa F16Format && return DevArray(Float16.(vec(x))), Float64.(Float16.(x))
            bytes = reduce(vcat, [AnviLLM.quantize_kv_row!(zeros(UInt8, AnviLLM.kv_row_bytes(fmt, HD)), fmt, r) for r in rows(x)])
            held = reduce(vcat, [AnviLLM.dequantize_kv_row!(zeros(Float32, HD), fmt, r) for r in eachcol(reshape(bytes, :, NKV * NS))])
            return AnviLLM.BlockRows(fmt, DevArray(bytes)), reshape(Float64.(held), NKV * HD, NS)
        end
        kd, kc = store(randn(rng, Float32, NKV * HD, NS))
        vd, vc = store(randn(rng, Float32, NKV * HD, NS))
        sq = AnviLLM.QSAState(AnviLLM.KVCache(kd, vd, NS), s.ik, s.pk)
        att = DevArray(zeros(Float32, AH * HD * T))
        AnviLLM.qsa_attend!(att, DevArray(vec(q)), AH * HD, sq, idx, AnviLLM.AttentionSpec(HD, AH, NKV, 0, false, 1.0f4), b, DevArray(pos), T)
        got = reshape(Array(att), AH * HD, T)
        for t in 1:T
            r = pos[t]
            nv = (r + 1) ÷ KP
            blocks = nv <= TOP ? collect(0:(nv - 1)) : Int.(sel[:, t])
            cells = vcat([collect((j * KP):(j * KP + KP - 1)) for j in blocks]..., collect((nv * KP):r))
            for h in 1:AH
                kvh = (h - 1) ÷ (AH ÷ NKV)
                K = kc[(kvh * HD + 1):((kvh + 1) * HD), cells .+ 1]
                V = vc[(kvh * HD + 1):((kvh + 1) * HD), cells .+ 1]
                sc = K' * Float64.(q[((h - 1) * HD + 1):(h * HD), t])
                pr = exp.(sc .- maximum(sc))
                pr ./= sum(pr)
                want = V * pr
                @test maximum(abs.(got[((h - 1) * HD + 1):(h * HD), t] .- want)) < 2.0e-5 * maximum(abs, want) + 1.0e-6
            end
        end
    end
    # Indexer keys stored in a block format: the raw keys read back as their quantization, and each block key is the
    # norm and rotation of the mean of those to within a step of the format.
    for fmt in (Q8_0Format(), Q4_0Format())
        zbytes(n) = AnviLLM.BlockRows(fmt, DevArray(zeros(UInt8, AnviLLM.kv_row_bytes(fmt, D) * n)))
        sb = AnviLLM.QSAState(cache, zbytes(NS), zbytes(NP))
        function feedb!(range)
            T1 = length(range)
            copyto!(view(b.idx_k, 1:(D * T1)), vec(kraw_all[:, range .+ 1]))
            AnviLLM.qsa_index_keys!(sb, idx, b, view(b.idx_k, 1:(D * T1)), DevArray(Int32.(range)), T1, eps)
        end
        for r in 0:(p0 - 1)
            feedb!(r:r)
        end
        feedb!(p0:(p0 + 19))
        feedb!((p0 + 20):(p0 + T - 1))
        held(c, n) = reduce(hcat, [AnviLLM.dequantize_kv_row!(zeros(Float32, D), fmt, r) for r in eachcol(reshape(Array(AnviLLM.cache_data(c)), :, n))])
        ikb = Float64.(held(sb.ik, NS))
        want_ik = Float64.(reduce(hcat, [AnviLLM.dequantize_kv_row!(zeros(Float32, D), fmt, AnviLLM.quantize_kv_row!(zeros(UInt8, AnviLLM.kv_row_bytes(fmt, D)), fmt, kraw_all[:, c])) for c in 1:(p0 + T)]))
        @test ikb[:, 1:(p0 + T)] == want_ik
        pkb = Float64.(held(sb.pk, NP))
        step = fmt isa Q8_0Format ? 1 / 127 : 1 / 7
        for j in 0:(((p0 + T) ÷ KP) - 1)
            mean = sum(ikb[:, j * KP + c + 1] for c in 0:(KP - 1)) ./ KP
            want = rope(gnorm(mean, kn_w), j * KP)
            @test maximum(abs.(pkb[:, j + 1] .- want)) <= step * maximum(abs, want)
        end
    end
end

@testitem "qwen4exp prompt chunks run every block kind and leave the state forward! would" setup = [Dev, RandomQwen4] begin
    using AnviLLM, GGUFForge, Random

    # Random weights: the zeros of the plain synthetic file make every logit zero. The prompt of 80
    # tokens takes the sparse path from position 19 on.
    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))    # QSA past 19 positions
    m = load_model(f, DevArray; warm = false, nctx = 256)
    toks = Int32.(mod.(7 .* (1:80) .+ 3, 500))
    ref = ModelState(m, DevArray; nctx = 256)
    for (p, t) in enumerate(toks)
        forward!(ref, m, t, p - 1)
    end
    @test maximum(abs, Array(ref.logits)) > 0.1
    # A chunk of at most COLS_MAX = 8 columns runs `matvec_cols!` in Float32 and differs from
    # forward!'s columns by summation order: at most 4.0e-6 of the largest logit here (CPU backend;
    # 4.0e-6 for the prompt, 3.8e-6 for the next token); the margin is 1e-4. A chunk of 16 runs
    # Float16 tile parts (activations rounded to relative 2^-11), up to 1.4e-2 with one part on
    # real models (src/model.jl); its margin is 2e-2 and the case runs on a backend with
    # `has_chunk_matmul` only. A wrong position, mask or state moves the logits by far more.
    for chunk in (AnviLLM.has_chunk_matmul(DEV_BACKEND) ? (8, 16) : (8,))
        tol = chunk <= 8 ? 1.0e-4 : 2.0e-2
        st = ModelState(m, DevArray; nctx = 256, chunk)
        logits = prefill!(st, m, toks)
        @test all(isfinite, Array(logits))
        @test relmax(Array(logits), Array(ref.logits)) <= tol
        # The state continues as forward!'s does: same history, so the same next logits.
        forward!(st, m, Int32(5), length(toks))
        r2 = ModelState(m, DevArray; nctx = 256)
        for (p, t) in enumerate(toks)
            forward!(r2, m, t, p - 1)
        end
        forward!(r2, m, Int32(5), length(toks))
        @test relmax(Array(st.logits), Array(r2.logits)) <= tol
        @test st.aux.tokens[1:length(toks)] == toks
        release!(st)
        release!(r2)
    end
    release!(ref)
    release!(m)

    # For the first `dense_until` = 4 * (4 + 1) - 1 = 19 positions of this file (the scratch test below checks that
    # number) a token has at most `top` blocks, so a QSA layer attends densely and no sparse selection runs. These
    # positions check that path against a file whose `top_k` never selects, for each cache format; the chunk and
    # `forward!` comparison above, over 80 positions, covers sparse selection.
    reach = 19
    toks = toks[1:reach]
    dense = load_model(randomize!(AnviLLM.qwen4exp_synthetic(4096), Xoshiro(11)), DevArray; warm = false, nctx = 256)
    sparse = load_model(f, DevArray; warm = false, nctx = 256)
    for fmt in (F16Format(), Q8_0Format(), Q4_0Format()), chunk in (1, 8)
        sd = ModelState(dense, DevArray; nctx = 256, chunk, cache_k = fmt, cache_v = fmt)
        ss = ModelState(sparse, DevArray; nctx = 256, chunk, cache_k = fmt, cache_v = fmt)
        if chunk == 1
            for (p, t) in enumerate(toks)
                forward!(sd, dense, t, p - 1)
                forward!(ss, sparse, t, p - 1)
            end
        else
            prefill!(sd, dense, toks)
            prefill!(ss, sparse, toks)
        end
        want, got = Array(sd.logits), Array(ss.logits)
        @test maximum(abs, want) > 0.1
        @test all(isfinite, got)
        @test maximum(abs.(got .- want)) <= 1.0e-4 * maximum(abs, want)
        release!(sd)
        release!(ss)
    end
    release!(dense)
    release!(sparse)
end

@testitem "a trail rolls back qwen4exp's recurrent and per-layer embedding state to any position of a chunk" setup = [Dev, RandomQwen4] begin
    using AnviLLM, GGUFForge, Random

    # Random weights: the zeros of the plain synthetic file make every logit zero.
    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))
    m = load_model(f, DevArray; warm = false, nctx = 256)
    toks = Int32.(mod.(7 .* (1:30) .+ 3, 500))
    # A chunk above COLS_MAX = 8 needs `has_chunk_matmul`; with 8 the 20-token prompt is three chunks, and the trail
    # still follows the last 4-token one. Chunks of 8 run `matvec_cols!` in Float32: at most 6.7e-6 of the largest
    # logit from single-token steps (CPU backend), margin 1e-4. Chunks of 16 run Float16 tile parts: margin 2e-2, as
    # in the chunk test above.
    chunk = AnviLLM.has_chunk_matmul(DEV_BACKEND) ? 16 : 8
    tol = chunk <= AnviLLM.COLS_MAX ? 1.0e-4 : 2.0e-2
    st = ModelState(m, DevArray; nctx = 256, chunk)
    AnviLLM.enable_trail!(st, 4)
    prefill!(st, m, toks[1:20])
    prefill!(st, m, toks[21:24], 20)   # the trail's slots follow this chunk
    for j in 0:3
        AnviLLM.rollback!(st, j)
        ref = ModelState(m, DevArray; nctx = 256)
        for (p, t) in enumerate(toks[1:(20 + j)])
            forward!(ref, m, t, p - 1)
        end
        # The state after 20 + j tokens continues as a state that ran them one by one.
        forward!(ref, m, toks[25], 20 + j)
        forward!(st, m, toks[25], 20 + j)
        @test maximum(abs, Array(ref.logits)) > 0.1
        @test relmax(Array(st.logits), Array(ref.logits)) <= tol
        release!(ref)
        # Run the kept tokens again from the chunk's start so that the next slot is rolled back from the same chunk.
        reset!(st)
        prefill!(st, m, toks[1:20])
        prefill!(st, m, toks[21:24], 20)
    end
    @test_throws "no trail slot 4" AnviLLM.rollback!(st, 4)
    release!(st)
    release!(m)
end

@testitem "qwen4exp's draft head speculates to the tokens plain greedy decoding gives" setup = [Dev, RandomQwen4] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16; mtp = true), Xoshiro(11))    # sparse attention past 19 positions
    m = load_model(f, DevArray; warm = false, nctx = 256)
    head = load_draft_head(f, DevArray, m; shared = true)
    @test head.model.streams == 2 && length(head.hnorm) == 2 * m.nembd
    # 48 prompt tokens and 24 generated ones: positions past 64, sparse attention from 19.
    prompt = Int.(mod.(11 .* (1:48) .+ 5, 500))
    ntokens = 24

    ref = ModelState(m, DevArray; nctx = 256, chunk = 8)
    prefill!(ref, m, prompt)
    want = Int[]
    margins = Float32[]    # top-2 gap of the logits that chose each token, over their largest
    for p in length(prompt):(length(prompt) + ntokens - 1)
        lg = Array(ref.logits)
        push!(margins, top2_margin(lg) / maximum(abs, lg))
        greedy!(ref)
        t = Int(only(Array(ref.row)))
        push!(want, t)
        forward!(ref, m, Int32(t), p)
    end

    st = ModelState(m, DevArray; nctx = 256, chunk = 8)
    ds = DraftState(head, DevArray; nctx = 256, chunk = 8)
    sp = Speculator(m, head, st, ds; nmax = 3)
    got = generate!(sp, prompt, ntokens)
    # Verification runs at most nmax + 1 = 4 columns through `matvec_cols!` in Float32: logits within
    # 7.9e-6 of the largest logit of single-token steps (measured on the CPU backend over chunks of 2 and
    # 4 columns from positions 48 to 68), margin 1e-4. The tokens are plain decoding's, except where the top-2 gap is
    # within twice that margin; all 24 gaps exceed 3.9e-3, so all tokens must agree.
    @test maximum(abs, Array(ref.logits)) > 0.1
    @test tokens_agree(got, want, margins, 1.0e-4; min_agree = 24)
    @test sp.drafted > 0 && sp.cycles > 0
    foreach(release!, (ref, st, ds, sp, head, m))
end

@testitem "a speculator refuses an nmax whose cycle needs more rows than the draft state's capped chunk" setup = [Dev, RandomQwen4] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16; mtp = true), Xoshiro(11))
    m = load_model(f, DevArray; warm = false, nctx = 256)
    head = load_draft_head(f, DevArray, m; shared = true)
    # A fully accepted cycle hands the head nmax + 2 rows, so the draft state's chunk must hold them. Without
    # `has_chunk_matmul` a chunk of 64 is capped at COLS_MAX = 8, which holds nmax = 6 and not nmax = 7.
    chunk = AnviLLM.has_chunk_matmul(DEV_BACKEND) ? 8 : 64
    st = ModelState(m, DevArray; nctx = 256, chunk)
    ds = DraftState(head, DevArray; nctx = 256, chunk)
    try
        @test ds.chunk == min(chunk, AnviLLM.has_chunk_matmul(DEV_BACKEND) ? chunk : AnviLLM.COLS_MAX)
        sp = Speculator(m, head, st, ds; nmax = ds.chunk - 2)
        release!(sp)
        @test_throws "nmax = 7 drafts need 9 rows of the draft state, which holds a chunk of 8" Speculator(m, head, st, ds; nmax = 7)
    finally
        foreach(release!, (st, ds, head, m))
    end
end

@testitem "QSA selection resolves exactly equal scores to the lower block, in the order of the blocks" setup = [Dev] begin
    using AnviLLM, GGUFForge, Random

    rng = Xoshiro(5)
    D, NH, KP, TOP, ROT = 32, 2, 4, 6, 16
    NS = 128
    NP = NS ÷ KP + 1
    dummy = AnviLLM.QWeight(DevArray(zeros(Float32, 8)), F32Format(), 8, 1)
    idx = AnviLLM.QSAIndexer(dummy, dummy, DevArray(ones(Float32, D)), DevArray(ones(Float32, D)), NH, D, KP, TOP, ROT, 1.0f4)
    cache = AnviLLM.KVCache(DevArray(zeros(Float16, 8)), DevArray(zeros(Float16, 8)), NS)
    T = 9
    pos = Int32.(100:(100 + T - 1))
    z(n) = DevArray(zeros(Float32, n))
    b = (
        idx_q = z(NH * D * T), idx_qn = z(NH * D * T), idx_sc = z(NP * T), idx_sel = DevArray(zeros(Int32, TOP * T)),
    )
    # Every complete block before the positions has the same key (zero: every score is exactly 0), or a few have a
    # key the queries score above 0.
    function choose(pk_cols)
        pk = zeros(Float16, D, NP)
        for (j, c) in pk_cols
            pk[:, j + 1] .= c
        end
        s = AnviLLM.QSAState(cache, DevArray(zeros(Float16, NS * D)), DevArray(vec(pk)))
        qraw = abs.(randn(rng, Float32, NH * D, T)) .+ 0.1f0
        copyto!(view(b.idx_q, 1:(NH * D * T)), vec(qraw))
        AnviLLM.qsa_choose!(s, idx, b, view(b.idx_q, 1:(NH * D * T)), DevArray(pos), T, NP, 1.0f-6)
        return reshape(Array(b.idx_sel), TOP, T)
    end
    # All scores tie: the first TOP blocks, in order.
    sel = choose(Pair{Int, Float16}[])
    @test all(t -> sel[:, t] == 0:(TOP - 1), 1:T)
    # A few blocks score higher: those first (in order), then the lowest of the tied ones.
    sel = choose([3 => Float16(1), 7 => Float16(1)])
    # The query's rotation changes the score of a block with a constant key by position, so only the set and the tie
    # order of the rest are fixed: the tied blocks that are chosen are the lowest ones.
    for t in 1:T
        chosen = Int.(sel[:, t])
        @test length(unique(chosen)) == TOP
        tied = filter(j -> j != 3 && j != 7, chosen)
        @test tied == sort(tied)
        @test maximum(tied) == length(tied) + count(in((3, 7)), 0:maximum(tied)) - 1
    end
end

@testitem "QSA radix selection equals the bisection reference for every score pattern, token count and kernel split" setup = [Dev] begin
    using AnviLLM, Random

    rng = Xoshiro(11)
    KP = 4
    backend = AnviLLM.KernelAbstractions.get_backend(DevArray(zeros(Float32, 1)))
    W = AnviLLM.default_reduction_width(backend)
    # Scores of `nv * T` blocks: distinct, drawn from a few levels, or all equal.
    patterns = (
        "random" => n -> rand(rng, Float32, n),
        "few levels" => n -> Float32.(rand(rng, 0:4, n)) ./ 4,
        "many ties" => n -> Float32.(rand(rng, 0:60, n)) .* 0.5f0,
        "zeros" => n -> zeros(Float32, n),
        "all equal" => n -> fill(0.3f0, n),
        "wide range" => n -> exp.(20 .* randn(rng, Float32, n)),
    )
    bisect(sel, sc, pos, LD, T, ::Val{TOP}) where {TOP} =
        AnviLLM.qsa_select_bisect_kernel!(backend, 256)(sel, sc, pos, LD, Val(KP), Val(TOP), Val(256), Val(W), backend; ndrange = 256 * T)
    radix(sel, sc, pos, LD, T, ::Val{TOP}) where {TOP} =
        AnviLLM.qsa_select_kernel!(backend, 256)(sel, sc, pos, LD, Val(KP), Val(TOP), Val(256), Val(W), backend; ndrange = 256 * T)
    multi(G) = function (sel, sc, pos, LD, T, ::Val{TOP}) where {TOP}
        ph = DevArray(zeros(Int32, 4 * T * G * 256))
        st = DevArray(zeros(Int32, 8 * T))
        cnt = DevArray(zeros(Int32, 2 * T * G))
        return AnviLLM.qsa_select_multi!(sel, sc, pos, LD, T, G, ph, st, cnt, Val(KP), Val(TOP), Val(W))
    end
    function select(kernel, TOP, scores, pos, LD, T)
        sel = DevArray(fill(Int32(-1), TOP * T))
        kernel(sel, DevArray(scores), DevArray(pos), LD, T, Val(TOP))
        return reshape(Array(sel), TOP, T)
    end
    # Token `t` has `nvs[t]` complete blocks among the `nvmax` of a row of scores; the first `min(nv, TOP)`
    # entries of its row of the selection are defined.
    function check(TOP, nvmax, T, nvs, kernels)
        for (name, gen) in patterns
            scores = gen(nvmax * T)
            pos = Int32[nv * KP + rand(rng, 0:(KP - 2)) for nv in nvs]
            want = select(bisect, TOP, scores, pos, nvmax, T)
            for (kname, k) in kernels
                got = select(k, TOP, scores, pos, nvmax, T)
                for t in 1:T
                    n = min(nvs[t], TOP)
                    @test got[1:n, t] == want[1:n, t] || (@info "differs" name kname TOP nvmax T t; false)
                end
            end
        end
    end
    for (TOP, nvmax) in ((6, 7), (6, 50), (6, 700), (512, 513), (512, 700), (512, 40000))
        for T in (1, 4, 64)
            same = fill(nvmax, T)
            mixed = [min(nvmax, rand(rng, (1, TOP - 1, TOP, TOP + 1, nvmax, rand(rng, 1:nvmax)))) for _ in 1:T]
            kernels = T <= 8 ? ["radix" => radix, "multi2" => multi(2), "multi16" => multi(16)] : ["radix" => radix]
            check(TOP, nvmax, T, same, kernels)
            check(TOP, nvmax, T, mixed, kernels)
        end
    end
end

@testitem "qwen4exp prompts of repeated tokens run in chunks shorter than 16 and match forward!" setup = [Dev, RandomQwen4] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))    # sparse attention past 19 positions
    m = load_model(f, DevArray; warm = false, nctx = 256)
    ref = ModelState(m, DevArray; nctx = 256)
    for toks in (zeros(Int32, 75), repeat(Int32[5, 17, 3, 9], 19)[1:75])    # the last chunk of 8 has 3 positions
        st = ModelState(m, DevArray; nctx = 256, chunk = 8)
        logits = Array(prefill!(st, m, toks))
        reset!(ref)
        for (p, t) in enumerate(toks)
            forward!(ref, m, t, p - 1)
        end
        @test all(isfinite, logits)
        @test maximum(abs, logits) > 0.1
        # Chunks of at most 8 columns run `matvec_cols!` in Float32: 2.5e-6 and 3.6e-6 of the largest
        # logit measured on the CPU backend, margin 1e-4 as in the chunk test above.
        @test relmax(logits, Array(ref.logits)) <= 1.0e-4
        release!(st)
    end
    release!(ref)
    release!(m)
end

@testitem "qwen4exp's delta nets stay finite and chunk as forward! does when their states barely decay" setup = [Dev, RandomQwen4] begin
    using AnviLLM, GGUFForge, Random

    # `ssm_a` at the small-magnitude end of real files (about -7e-6, src/householder_dn.jl): each position keeps
    # 0.99998 or more of a state, so the states carry the whole prompt.
    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))
    for info in f.tensor_infos
        endswith(info.name, "ssm_a") && (reinterpret(Float32, GGUFForge.raw_tensor_bytes(f, info.name)) .= -1.0f-5)
    end
    m = load_model(f, DevArray; warm = false, nctx = 256)
    recurrent_states(st) = [s for kind in st.states for layer in kind for s in layer if s isa AnviLLM.RecurrentState]
    toks = Int32.(mod.(7 .* (1:80) .+ 3, 500))
    ref = ModelState(m, DevArray; nctx = 256)
    largest = Ref(0.0f0)
    for (p, t) in enumerate(toks)
        forward!(ref, m, t, p - 1)
        largest[] = max(largest[], maximum(r -> maximum(abs, Array(r.s)), recurrent_states(ref)))
    end
    want = Array(ref.logits)
    @test all(isfinite, want) && maximum(abs, want) > 0.1
    # Without decay the delta rule's update `S (I - β k kᵀ) + β k vᵀ` (unit keys, 0 < β < 1) grows a state at most
    # linearly: 4.2 is the largest value measured on the CPU backend over the 80 positions. A state that grows
    # geometrically, as with `ssm_a = +1`, passes 1e3 within about six positions.
    @test largest[] < 1.0e3
    # A chunk of 8 columns runs `matvec_cols!` in Float32: 4.0e-6 of the largest logit measured on the CPU backend;
    # margin 1e-4 as in the chunk test above.
    st = ModelState(m, DevArray; nctx = 256, chunk = 8)
    @test relmax(Array(prefill!(st, m, toks)), want) <= 1.0e-4
    release!(st)
    release!(ref)
    release!(m)
end

@testitem "qwen4exp reads the per-layer embedding convolution stored as BF16, F16 or F32" setup = [Dev] begin
    using AnviLLM, GGUFForge

    for dtype in (AnviLLM.BF16_DTYPE, :Float16, :Float32)
        f = AnviLLM.qwen4exp_synthetic(16; ple_conv = dtype)
        w = AnviLLM.float_tensor(f, "blk.1.ple_conv1d.weight")
        @test eltype(w) == Float32 && length(w) == 4 * 2 * 256
        @test all(==(dtype === :Float32 ? 1.0f0 : 0.0f0), w)
        m = load_model(f, DevArray; warm = false, nctx = 32)
        @test m.streams == 2
        release!(m)
    end
    f = AnviLLM.qwen4exp_synthetic(16)
    @test_throws "is Q4_K, not BF16, F16 or F32" AnviLLM.float_tensor(f, "blk.1.ple_key.weight")
end

@testitem "qwen4exp expert offload: chunks, decode steps and speculation equal the all-on-device model's bit for bit" setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge

    f = AnviLLM.qwen4exp_synthetic(16; mtp = true)    # QSA past 19 positions
    toks = Int32.(mod.(7 .* (1:70) .+ 3, 500))
    function run(m)
        st = ModelState(m, DevArray; nctx = 256, chunk = 16)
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
    m = load_model(f, DevArray; warm = false, nctx = 256)
    expected = run(m)
    head = load_draft_head(f, DevArray, m; shared = true)
    st = ModelState(m, DevArray; nctx = 256, chunk = 8)
    ds = DraftState(head, DevArray; nctx = 256, chunk = 8)
    want = generate!(Speculator(m, head, st, ds; nmax = 3), Int.(toks[1:30]), 40)
    foreach(release!, (st, ds, head, m))

    # The smallest cache that loads: each pool holds just over one layer's experts, so decode evicts and
    # the experts of a chunk beyond the slots are uploaded again.
    mib = findfirst(1:64) do mib
        try
            release!(load_model(f, DevArray; warm = false, nctx = 256, expert_cache_mib = mib))
            true
        catch e
            e isa ArgumentError && occursin("a prompt chunk needs at least", e.msg) || rethrow()
            false
        end
    end
    m = load_model(f, DevArray; warm = false, nctx = 256, expert_cache_mib = mib)
    @test run(m) == expected
    s = offload_stats(m)
    @test s.demand_misses > 0
    head = load_draft_head(f, DevArray, m; shared = true)
    st = ModelState(m, DevArray; nctx = 256, chunk = 8)
    ds = DraftState(head, DevArray; nctx = 256, chunk = 8)
    sp = Speculator(m, head, st, ds; nmax = 3)
    @test generate!(sp, Int.(toks[1:30]), 40) == want
    @test sp.drafted > 0
    foreach(release!, (sp, st, ds, head, m))
end

# Random weights for the synthetic qwen4exp files, whose quantized tensors are otherwise zeros.
@testmodule RandomQwen4 begin
    using AnviLLM, GGUFForge, Random
    export randomize!

    # The synthetic file's quantized tensors are zeros. Random blocks make a model whose streams and logits are not zero: a
    # block's scales are set so that its values are centered (unsigned levels offset by their minimum) and a product of a
    # row with a unit vector is near one, and each BF16 weight is a random Float32. Float32 tensors stay ones, except
    # `ssm_a`, which is negative as llama.cpp's converter stores it (`-exp(A_log)`): a delta-net state then decays by
    # `exp(softplus(alpha + dt_bias) * a) < 1` per position. With `a = 1` it grows by that factor instead (about 4 to 5
    # here) and overflows Float32 within about 60 positions.
    put16!(bytes, o, v) = (bits = reinterpret(UInt16, Float16(v)); bytes[o + 1] = bits % UInt8; bytes[o + 2] = (bits >> 8) % UInt8)
    function fill_block!(::AnviLLM.Q4_0Format, bytes, o, rng)
        rand!(rng, view(bytes, (o + 1):(o + 18)))
        return put16!(bytes, o, 0.01)
    end
    function fill_block!(::AnviLLM.Q8_0Format, bytes, o, rng)
        rand!(rng, view(bytes, (o + 1):(o + 34)))
        return put16!(bytes, o, 0.0006)
    end
    function fill_block!(::AnviLLM.IQ4_NLFormat, bytes, o, rng)
        rand!(rng, view(bytes, (o + 1):(o + 18)))
        return put16!(bytes, o, 0.0007)
    end
    # Eight sub-blocks of scale 8 and minimum `m`, which centers the levels of `levels` values: `dmin * m = 8 d (levels - 1) / 2`.
    function fill_block!(fmt::Union{AnviLLM.Q4KFormat, AnviLLM.Q5KFormat}, bytes, o, rng)
        levels, m = fmt isa AnviLLM.Q4KFormat ? (16, 60) : (32, 62)
        rand!(rng, view(bytes, (o + 1):(o + AnviLLM.block_bytes(fmt))))
        put16!(bytes, o, 0.0013)
        put16!(bytes, o + 2, 8 * 0.0013 * (levels - 1) / 2 / m)
        bytes[(o + 5):(o + 8)] .= 8
        bytes[(o + 9):(o + 12)] .= (m & 0x3f) | ((m >> 4) << 6)
        bytes[(o + 13):(o + 16)] .= (8 & 0x0f) | ((m & 0x0f) << 4)
        return nothing
    end
    function fill_block!(fmt::AnviLLM.Q6KFormat, bytes, o, rng)
        rand!(rng, view(bytes, (o + 1):(o + 210)))
        bytes[(o + 193):(o + 208)] .= 8
        return put16!(bytes, o + 208, 0.0003)
    end
    function randomize!(f, rng)
        for info in f.tensor_infos
            fmt = AnviLLM.quant_format(GGUFForge.tensor_meta(f, info.name).dtype)
            bytes = GGUFForge.raw_tensor_bytes(f, info.name)
            if fmt isa AnviLLM.F32Format
                a = reinterpret(Float32, bytes)
                endswith(info.name, "ssm_a") && (a .= -0.1f0 .- abs.(randn(rng, Float32, length(a))))
                continue
            end
            if fmt isa AnviLLM.BF16Format
                for i in 1:2:length(bytes)
                    bits = UInt16(reinterpret(UInt32, 0.1f0 * randn(rng, Float32)) >> 16)
                    bytes[i] = bits % UInt8
                    bytes[i + 1] = (bits >> 8) % UInt8
                end
            else
                bb = AnviLLM.block_bytes(fmt)
                foreach(b -> fill_block!(fmt, bytes, b * bb, rng), 0:(length(bytes) ÷ bb - 1))
            end
        end
        return f
    end
end

@testitem "fused hyper-connection decode launches equal the unfused ones: streams, logits and greedy tokens" setup = [Dev, RandomQwen4] begin
    using AnviLLM, GGUFForge, Random


    f = randomize!(first(AnviLLM.synthetic_ggufs(Val(:qwen4exp))), Xoshiro(11))
    m = load_model(f, DevArray; warm = false, nctx = 128)
    mk() = ModelState(m, DevArray; nctx = 128, graphs = false, cache_k = F16Format(), cache_v = F16Format())
    fused, plain = mk(), mk()
    step!(st, fuse, tok, pos) = (AnviLLM.HC_FUSE[] = fuse; forward!(st, m, tok, pos); (Array(st.logits), Array(st.x)))
    # Both states run the unfused states' greedy tokens, so each launch sequence's own argmax is compared at every step.
    function compare!(fused, plain, steps)
        tok = Int32(5)
        worst_x = worst_l = 0.0
        same = true
        toks = Int32[]
        try
            for pos in 0:(steps - 1)
                lf, xf = step!(fused, true, tok, pos)
                lp, xp = step!(plain, false, tok, pos)
                all(isfinite, lf) && all(isfinite, xf) || error("non-finite values at position $pos")
                # The launches may choose differently only where the top-2 gap is within twice the 1e-5 logit
                # bound (zero difference measured on the CPU backend, where the launches coincide; the GPU
                # backends run the fused kernels).
                same &= argmax(lf) == argmax(lp) || top2_margin(lp) <= 2 * 1.0e-5 * maximum(abs, lp)
                worst_x = max(worst_x, maximum(abs.(xf .- xp)) / maximum(abs, xp))
                worst_l = max(worst_l, maximum(abs.(lf .- lp)) / maximum(abs, lp))
                tok = Int32(argmax(lp) - 1)
                push!(toks, tok)
            end
        finally
            AnviLLM.HC_FUSE[] = true
        end
        return same, worst_x, worst_l, toks
    end
    same, worst_x, worst_l, toks = compare!(fused, plain, 40)
    @info "fused vs unfused decode" worst_x worst_l length(unique(toks))
    @test length(unique(toks)) > 3
    @test same
    @test worst_x < 1.0e-5
    @test worst_l < 1.0e-5
    release!(fused)
    release!(plain)
    release!(m)
end

@testitem "QSA's tiled block scoring equals the per-token kernel for every pool format" setup = [Dev] begin
    using AnviLLM, GGUFForge, Random, KernelAbstractions
    using AnviLLM: quantize_kv_row!, kv_row_bytes, cache_data, cache_block_format

    rng = Xoshiro(11)
    NH, D, KP = 3, 64, 4
    NP = 300
    LD = NP + 5
    worst = Ref(0.0f0)
    for fmt in (nothing, Q8_0Format(), Q4_0Format()), (T, p0, NJ, TT) in ((1, 700, 175, 8), (2, 701, 175, 8), (8, 698, 175, 8), (13, 697, 175, 4), (512, 500, NP, 8), (37, 1000, 250, 16))
        keys = randn(rng, Float32, D, NP)
        pk = if isnothing(fmt)
            DevArray(Float16.(vec(keys)))
        else
            rb = kv_row_bytes(fmt, D)
            data = vcat((quantize_kv_row!(Vector{UInt8}(undef, rb), fmt, keys[:, j]) for j in 1:NP)...)
            DevArray(data)
        end
        pkdata, pkfmt = pk, fmt
        qn = DevArray(randn(rng, Float32, NH * D * T))
        pos = DevArray(Int32.(p0 .+ (0:(T - 1))))
        scale = 1.0f0 / sqrt(Float32(D))
        backend = get_backend(qn)
        want = DevArray(fill(-1.0f0, LD * T))
        got = DevArray(fill(-1.0f0, LD * T))
        AnviLLM.qsa_score_kernel!(backend, 128)(want, qn, pkdata, pkfmt, pos, scale, LD, NJ, Val(NH), Val(D), Val(KP), Val(128); ndrange = 128 * T * cld(NJ, 128))
        AnviLLM.qsa_score_tile_kernel!(backend, 128)(got, qn, pkdata, pkfmt, pos, scale, LD, NJ, T, Val(NH), Val(D), Val(KP), Val(128), Val(TT); ndrange = 128 * cld(T, TT) * cld(NJ, 128))
        w, g = Array(want), Array(got)
        @test any(>(0), w) && any(==(-1.0f0), w)    # some blocks scored, some masked
        @test (w .== -1.0f0) == (g .== -1.0f0)
        worst[] = max(worst[], maximum(abs.(w .- g)))
        @test all(isapprox.(g, w; rtol = 1.0f-5, atol = 1.0f-6))
    end
    @info "largest score difference between the tiled and per-token kernels" worst[]
end

@testitem "QSA attention over every key and value cache format equals a Float64 reference for every token count and cell count" setup = [Dev] begin
    using AnviLLM, GGUFForge, Random

    rng = Xoshiro(23)
    D, NH, KP, ROT = 32, 2, 4, 16
    HD, AH, NKV, NS = 256, 16, 2, 700
    dummy = AnviLLM.QWeight(DevArray(zeros(Float32, 8)), F32Format(), 8, 1)
    nilkeys = DevArray(zeros(Float16, 8))
    function store(fmt, x)
        fmt isa F16Format && return DevArray(Float16.(vec(x))), Float64.(Float16.(x))
        bytes = reduce(vcat, [AnviLLM.quantize_kv_row!(zeros(UInt8, AnviLLM.kv_row_bytes(fmt, HD)), fmt, r) for r in eachcol(reshape(x, HD, :))])
        held = reduce(vcat, [AnviLLM.dequantize_kv_row!(zeros(Float32, HD), fmt, r) for r in eachcol(reshape(bytes, :, NKV * NS))])
        return AnviLLM.BlockRows(fmt, DevArray(bytes)), reshape(Float64.(held), NKV * HD, NS)
    end
    formats = (F16Format(), Q8_0Format(), Q4_0Format())
    held = Dict(f => [store(f, randn(rng, Float32, NKV * HD, NS)) for _ in 1:2] for f in formats)
    worst = Ref((0.0, 0.0))
    # (tokens, first position, blocks chosen): below, across and above the positions attended densely
    # (`KP * (TOP + 1) - 1`), and with fewer cells than a lane group takes (`TOP = 6`) or many more.
    for (T, p0, TOP) in ((1, 30, 6), (3, 24, 6), (16, 5, 6), (512, 150, 6), (3, 400, 130), (16, 300, 130), (512, 100, 130)), (fk, fv) in ((F16Format(), F16Format()), (Q8_0Format(), Q4_0Format()), (Q4_0Format(), Q8_0Format()), (Q8_0Format(), F16Format()), (F16Format(), Q4_0Format()), (Q8_0Format(), Q8_0Format()), (Q4_0Format(), Q4_0Format()))
        idx = AnviLLM.QSAIndexer(dummy, dummy, DevArray(ones(Float32, D)), DevArray(ones(Float32, D)), NH, D, KP, TOP, ROT, 1.0f4)
        kd, kc = held[fk][1]
        vd, vc = held[fv][2]
        pos = Int32.(p0:(p0 + T - 1))
        sel = zeros(Int32, TOP, T)
        for t in 1:T
            nv = (pos[t] + 1) ÷ KP
            sel[1:min(nv, TOP), t] = nv <= TOP ? (0:(nv - 1)) : sort(randperm(rng, nv)[1:TOP] .- 1)
        end
        q = randn(rng, Float32, AH * HD, T) ./ 4
        parts = AnviLLM.qsa_split(T) * T * AH
        z(n) = DevArray(zeros(Float32, n))
        b = (idx_sel = DevArray(vec(sel)), qsa_m = z(parts), qsa_l = z(parts), qsa_acc = z(parts * HD))
        att = z(AH * HD * T)
        sq = AnviLLM.QSAState(AnviLLM.KVCache(kd, vd, NS), nilkeys, nilkeys)
        AnviLLM.qsa_attend!(att, DevArray(vec(q)), AH * HD, sq, idx, AnviLLM.AttentionSpec(HD, AH, NKV, 0, false, 1.0f4), b, DevArray(pos), T)
        got = reshape(Array(att), AH * HD, T)
        for t in 1:T
            r = pos[t]
            nv = (r + 1) ÷ KP
            blocks = Int.(sel[1:min(nv, TOP), t])
            cells = vcat([collect((j * KP):(j * KP + KP - 1)) for j in blocks]..., collect((nv * KP):r))
            for h in 1:AH
                kvh = (h - 1) ÷ (AH ÷ NKV)
                K = kc[(kvh * HD + 1):((kvh + 1) * HD), cells .+ 1]
                V = vc[(kvh * HD + 1):((kvh + 1) * HD), cells .+ 1]
                sc = K' * Float64.(q[((h - 1) * HD + 1):(h * HD), t])
                pr = exp.(sc .- maximum(sc))
                pr ./= sum(pr)
                want = V * pr
                err = maximum(abs.(got[((h - 1) * HD + 1):(h * HD), t] .- want))
                worst[] = max.(worst[], (err, err / maximum(abs, want)))
                @test err < 2.0e-5 * maximum(abs, want) + 1.0e-6
            end
        end
    end
    @info "largest difference from the Float64 reference (absolute, relative to the row's largest value)" worst[]

end
@testitem "qwen4exp's token embedding table stays on the host and gives the logits, chunks and speculation of the device table" setup = [Dev] begin
    using AnviLLM, GGUFForge

    f = AnviLLM.qwen4exp_synthetic(16; mtp = true, embedding = :Q8_0)
    @test AnviLLM.keeps_embedding_on_host(f)
    @test !AnviLLM.keeps_embedding_on_host(AnviLLM.qwen4exp_synthetic(16; mtp = true))
    m = load_model(f, DevArray; warm = false, nctx = 256)
    @test m.embed.data isa AnviLLM.HostRows
    # The same model with the table uploaded.
    d = AnviLLM.Model(m.kinds, m.order, AnviLLM.on_device(m.embed, DevArray), m.embed_scale, m.embed_norm, m.output, m.nembd, m.eps, m.ids0, m.offload, m.streams, m.host)
    @test !(d.embed.data isa AnviLLM.HostRows)

    toks = Int32.(mod.(7 .* (1:40) .+ 3, 500))
    sh = ModelState(m, DevArray; nctx = 256, chunk = 8)
    sd = ModelState(d, DevArray; nctx = 256, chunk = 8)
    @test Array(prefill!(sh, m, toks)) == Array(prefill!(sd, d, toks))
    for (i, t) in enumerate((Int32(5), Int32(499), Int32(0)))
        @test Array(forward!(sh, m, t, length(toks) + i - 1)) == Array(forward!(sd, d, t, length(toks) + i - 1))
    end
    # A token the device chose (`greedy!`) is read back from `st.row`.
    greedy!(sh)
    greedy!(sd)
    @test Array(forward!(sh, m, length(toks) + 3)) == Array(forward!(sd, d, length(toks) + 3))
    @test_throws "outside the vocabulary" forward!(sh, m, Int32(m.embed.M), 0)

    head = load_draft_head(f, DevArray, m; shared = true)
    @test !(head.model.embed.data isa AnviLLM.HostRows)
    prompt = Int.(mod.(11 .* (1:30) .+ 5, 500))
    want = generate!(Speculator(d, load_draft_head(f, DevArray, d; shared = true), ModelState(d, DevArray; nctx = 256, chunk = 8), DraftState(head, DevArray; nctx = 256, chunk = 8); nmax = 3), prompt, 30)
    sp = Speculator(m, head, ModelState(m, DevArray; nctx = 256, chunk = 8), DraftState(head, DevArray; nctx = 256, chunk = 8); nmax = 3)
    @test generate!(sp, prompt, 30) == want
    release!(m)
end

@testitem "a QSA layer's dense-attention scratch covers its dense span, not the context" setup = [Dev, RandomQwen4] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))
    m = load_model(f, DevArray; warm = false, nctx = 4096)
    st = ModelState(m, DevArray; nctx = 4096, chunk = 8)
    q = first(filter(!isnothing, [AnviLLM.qsa_of(s) for layers in m.kinds for layer in layers for s in layer]))
    reach = AnviLLM.dense_until(q.idx)
    @test reach == 4 * (4 + 1) - 1
    full = AnviLLM.attention_scratch_length(4096, AnviLLM.spec(q).nh, AnviLLM.spec(q).hd; tokens = AnviLLM.COLS_MAX)
    @test length(st.buf.scores) == AnviLLM.attention_scratch_length(reach, AnviLLM.spec(q).nh, AnviLLM.spec(q).hd; tokens = AnviLLM.COLS_MAX) < full
    # Positions past the dense span run the sparse path, and a prompt of 80 tokens across it matches forward!.
    toks = Int32.(mod.(7 .* (1:80) .+ 3, 500))
    ref = ModelState(m, DevArray; nctx = 4096)
    for (p, t) in enumerate(toks)
        forward!(ref, m, t, p - 1)
    end
    @test maximum(abs, Array(ref.logits)) > 0.1
    # A chunk of 8 columns runs `matvec_cols!` in Float32: 4.0e-6 of the largest logit measured on the CPU
    # backend for this prompt (chunk test above); margin 1e-4.
    @test relmax(Array(prefill!(st, m, toks)), Array(ref.logits)) <= 1.0e-4
    @test_throws "scratch needs" AnviLLM.attention!(
        DevArray(zeros(Float32, 128)), DevArray(zeros(Float32, 128)), DevArray(zeros(Float32, 128 * 1024)), DevArray(zeros(Float32, 128 * 1024)),
        DevArray(zeros(Float32, 8)), 0, 700, 128, 1, 1, 1024,
    )
    release!(st)
    release!(ref)
    release!(m)
end

@testitem "a host token embedding table decodes Q8_0 rows exactly and its lookups allocate nothing once warm" begin
    using AnviLLM, StrictMode, Random
    nb, M = 3, 16
    bytes = zeros(UInt8, M * nb * 34)
    rng = MersenneTwister(5)
    for b in 0:(M * nb - 1)
        bytes[b * 34 .+ (1:2)] .= reinterpret(UInt8, [Float16(0.01 + 0.001 * (b % 7))])
        bytes[b * 34 .+ (3:34)] .= rand(rng, UInt8, 32)
    end
    K = 32nb
    w = AnviLLM.QWeight(AnviLLM.HostRows(bytes), AnviLLM.Q8_0Format(), K, M)
    want(r) = [Float32(reinterpret(Float16, bytes[(r * nb + b) * 34 .+ (1:2)])[1]) * Float32(reinterpret(Int8, bytes[(r * nb + b) * 34 + 2 + j])) for b in 0:(nb - 1) for j in 1:32]
    dest = zeros(Float32, K * 8)
    tokens = Int32[3, 0, 15, 7, 7, 1, 2, 9]
    AnviLLM.host_embed!(w, dest, tokens)
    @test dest == reduce(vcat, want.(tokens))
    one = Int32[11]
    for fresh_task in (false, true)
        @test iszero(steady_state_report(AnviLLM.host_embed!, w, dest, tokens; warmups = 3, repeats = 3, fresh_task).bytes)
        @test iszero(steady_state_report(AnviLLM.host_embed!, w, dest, one; warmups = 3, repeats = 3, fresh_task).bytes)
    end
    @test !AnviLLM.host_decodable(AnviLLM.Q4_0Format())
end
