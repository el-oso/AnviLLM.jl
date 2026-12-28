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

@testitem "qwen4exp runs positions, snapshots the per-layer state, and refuses past the file's context length" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(first(AnviLLM.synthetic_ggufs(Val(:qwen4exp))), Xoshiro(11))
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
    @test all(l -> all(isfinite, l) && any(!iszero, l), logits)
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

@testitem "QSA's block keys, selection and attention equal a Float64 transcription of llama.cpp's graph" setup = [Dev, PathBound] begin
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
    q = randn(rng, Float32, AH * HD, T) ./ 4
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
                Vh = vc[(kvh * HD + 1):((kvh + 1) * HD), cells .+ 1]
                want = attend_v(K, Vh, q[((h - 1) * HD + 1):(h * HD), t], AnviLLM.qsa_split(T))
                @test any(!iszero, got[((h - 1) * HD + 1):(h * HD), t])
                @test last(within(got[((h - 1) * HD + 1):(h * HD), t], want))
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

@testitem "qwen4exp prompt chunks run every block kind and a decode step continues them" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    # Chunks and single positions run different kernels; "a chunk kernel and its single-position twin" items
    # (chunk_path_tests.jl) check each pair against a Float64 reference.
    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))    # QSA past 19 positions
    m = load_model(f, DevArray; warm = false, nctx = 256)
    toks = Int32.(mod.(7 .* (1:70) .+ 3, 500))
    st = ModelState(m, DevArray; nctx = 256, chunk = 16)
    logits = Array(prefill!(st, m, toks))
    @test all(isfinite, logits) && any(!iszero, logits)
    forward!(st, m, Int32(5), length(toks))
    @test all(isfinite, Array(st.logits)) && any(!iszero, Array(st.logits))
    @test st.aux.tokens[1:length(toks)] == toks    # noidiom
    release!(st)
    release!(m)
end

@testitem "qwen4exp's QSA layers within the dense span give the logits of a file whose top_k never selects, for every cache format" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    # Positions below `dense_until` attend densely in both files and run the same kernels on the same weights, so
    # the logits are equal bit for bit. Past that span sparse selection runs and the two differ.
    sparse = load_model(randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11)), DevArray; warm = false, nctx = 256)
    dense = load_model(randomize!(AnviLLM.qwen4exp_synthetic(4096), Xoshiro(11)), DevArray; warm = false, nctx = 256)
    q = first(filter(!isnothing, [AnviLLM.qsa_of(s) for layers in sparse.kinds for layer in layers for s in layer]))
    reach = AnviLLM.dense_until(q.idx)
    @test reach == 19
    toks = Int32.(mod.(7 .* (1:reach) .+ 3, 500))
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
        @test all(isfinite, want) && any(!iszero, want)
        @test got == want
        release!(sd)
        release!(ss)
    end
    release!(dense)
    release!(sparse)
end

@testitem "a trail rolls back qwen4exp's recurrent and per-layer embedding state to any position of a chunk" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))
    m = load_model(f, DevArray; warm = false, nctx = 256)
    toks = Int32.(mod.(7 .* (1:30) .+ 3, 500))
    st = ModelState(m, DevArray; nctx = 256, chunk = 16)
    AnviLLM.enable_trail!(st, 4)
    prefill!(st, m, toks[1:20])
    prefill!(st, m, toks[21:24], 20)   # the trail's slots follow this chunk
    # Compared bit for bit only where the chunk of 4 and the chunk of j run the same kernels in the same order
    # (`same_chunk_order`), of which there is at least one j > 0.
    @test any(j -> same_chunk_order(m, 4, j), 1:3)
    for j in filter(j -> iszero(j) || same_chunk_order(m, 4, j), 0:3)
        AnviLLM.rollback!(st, j)
        # The state after 20 + j tokens continues as a state that ran them in chunks without a trail: the trail
        # restores what the chunk computed for its first j positions.
        ref = ModelState(m, DevArray; nctx = 256, chunk = 16)
        prefill!(ref, m, toks[1:20])
        j > 0 && prefill!(ref, m, toks[21:(20 + j)], 20)
        forward!(ref, m, toks[25], 20 + j)
        forward!(st, m, toks[25], 20 + j)
        @test any(!iszero, Array(ref.logits))
        @test Array(st.logits) == Array(ref.logits)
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

@testitem "qwen4exp's draft head speculates deterministically, with drafts" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16; mtp = true), Xoshiro(11))    # sparse attention past 19 positions
    m = load_model(f, DevArray; warm = false, nctx = 256)
    head = load_draft_head(f, DevArray, m; shared = true)
    @test head.model.streams == 2 && length(head.hnorm) == 2 * m.nembd
    prompt = Int.(mod.(11 .* (1:30) .+ 5, 500))
    ntokens = 40
    # Greedy tokens through a speculator on fresh states, and its counts.
    function speculate()
        st = ModelState(m, DevArray; nctx = 256, chunk = 8)
        ds = DraftState(head, DevArray; nctx = 256, chunk = 8)
        sp = Speculator(m, head, st, ds; nmax = 3)
        got = generate!(sp, prompt, ntokens)
        stats = (; sp.drafted, sp.cycles)
        foreach(release!, (st, ds, sp))
        return got, stats
    end
    got, stats = speculate()
    @test first(speculate()) == got
    @test length(unique(got)) > 3
    @test stats.drafted > 0 && stats.cycles > 0
    foreach(release!, (head, m))
end

@testitem "a speculator refuses an nmax whose cycle needs more rows than the draft state's capped chunk" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16; mtp = true), Xoshiro(11))
    m = load_model(f, DevArray; warm = false, nctx = 256)
    head = load_draft_head(f, DevArray, m; shared = true)
    # A fully accepted cycle hands the head nmax + 2 rows, so the draft state's chunk must hold them. Without
    # `has_chunk_matmul` a chunk of 64 is capped at SHORT_MAX = 16, which holds nmax = 14 and not nmax = 15.
    S = AnviLLM.SHORT_MAX
    chunk = AnviLLM.has_chunk_matmul(DEV_BACKEND) ? S : 64
    st = ModelState(m, DevArray; nctx = 256, chunk)
    ds = DraftState(head, DevArray; nctx = 256, chunk)
    try
        @test ds.chunk == S
        sp = Speculator(m, head, st, ds; nmax = S - 2)
        release!(sp)
        @test_throws "nmax = $(S - 1) drafts need $(S + 1) rows of the draft state, which holds a chunk of $S; without has_chunk_matmul a chunk is capped at SHORT_MAX = $S, or COLS_MAX = $(AnviLLM.COLS_MAX) with offloaded experts, so nmax is at most $(S - 2) for this state" Speculator(m, head, st, ds; nmax = S - 1)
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

@testitem "qwen4exp prompts of repeated tokens run in chunks shorter than 16" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))    # sparse attention past 19 positions
    m = load_model(f, DevArray; warm = false, nctx = 256)
    for toks in (zeros(Int32, 91), repeat(Int32[5, 17, 3, 9], 23))    # the last chunk of 8 has 3 positions
        st = ModelState(m, DevArray; nctx = 256, chunk = 8)
        logits = Array(prefill!(st, m, toks))
        @test all(isfinite, logits) && any(!iszero, logits)
        release!(st)
    end
    release!(m)
end

@testitem "qwen4exp's delta nets stay finite in forward! and in chunks when their states barely decay" setup = [Dev, Qwen4Random] begin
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
    @test all(isfinite, want) && any(!iszero, want)
    # Without decay the delta rule's update `S (I - β k kᵀ) + β k vᵀ` (unit keys, 0 < β < 1) grows a state at most
    # linearly. A state that grows geometrically, as with `ssm_a = +1`, passes 1e3 within about six positions.
    @test largest[] < 1.0e3
    # The chunked delta net is checked against a Float64 reference in chunk_path_tests.jl.
    st = ModelState(m, DevArray; nctx = 256, chunk = 8)
    got = Array(prefill!(st, m, toks))
    @test all(isfinite, got) && any(!iszero, got)
    release!(st)
    release!(ref)
    release!(m)
end

@testitem "qwen4exp reads the per-layer embedding convolution stored as BF16, F16 or F32" setup = [Dev] begin
    using AnviLLM, GGUFForge, Random

    rng = Xoshiro(11)
    for dtype in (AnviLLM.BF16_DTYPE, :Float16, :Float32)
        f = AnviLLM.qwen4exp_synthetic(16; ple_conv = dtype)
        # Random values the type holds exactly, stored as its bytes.
        x = randn(rng, Float32, 4 * 2 * 256)
        stored = dtype === :Float32 ? x : dtype === :Float16 ? Float16.(x) : map(v -> (reinterpret(UInt32, v) >> 16) % UInt16, x)
        want = dtype === AnviLLM.BF16_DTYPE ? map(b -> reinterpret(Float32, UInt32(b) << 16), stored) : Float32.(stored)
        copyto!(GGUFForge.raw_tensor_bytes(f, "blk.1.ple_conv1d.weight"), reinterpret(UInt8, stored))
        w = AnviLLM.float_tensor(f, "blk.1.ple_conv1d.weight")
        @test eltype(w) == Float32 && length(w) == 4 * 2 * 256
        @test any(!iszero, want)
        @test w == want
        m = load_model(f, DevArray; warm = false, nctx = 32)
        @test m.streams == 2
        release!(m)
    end
    f = AnviLLM.qwen4exp_synthetic(16)
    @test_throws "is Q4_K, not BF16, F16 or F32" AnviLLM.float_tensor(f, "blk.1.ple_key.weight")
end

@testitem "qwen4exp expert offload: chunks, decode steps and speculation equal the all-on-device model's bit for bit" setup = [Dev, Qwen4Random] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16; mtp = true), Xoshiro(11))    # QSA past 19 positions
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
    @test length(unique(expected[2])) > 3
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

@testmodule Qwen4Random begin
    export randomize!
    using AnviLLM, GGUFForge, Random

    # The synthetic file's quantized tensors are zeros. Random blocks make a model whose streams and logits are not zero: a
    # block's scales are set so that its values are centered (unsigned levels offset by their minimum) and a product of a
    # row with a unit vector is near one, and each BF16 weight is a random Float32. Of the Float32 tensors, norm weights
    # are near one (`1 + 0.3 randn`), biases near zero (`0.3 randn`), and each `ssm_a` is random and negative as in a
    # real file: its decay `exp(softplus(·) * a)` then stays below one, where ones make the recurrent state grow until it
    # overflows (near position 50). The router, the shared experts' gate and the convolution are `randn` over the square root
    # of their row length. Any other Float32 tensor is an error.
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
                n = length(bytes) ÷ 4
                if endswith(info.name, "ssm_a")
                    copyto!(bytes, reinterpret(UInt8, -0.1f0 .- abs.(randn(rng, Float32, n))))
                elseif occursin("norm", info.name)
                    copyto!(bytes, reinterpret(UInt8, 1 .+ 0.3f0 .* randn(rng, Float32, n)))
                elseif endswith(info.name, "bias")
                    copyto!(bytes, reinterpret(UInt8, 0.3f0 .* randn(rng, Float32, n)))
                elseif occursin("ffn_gate_inp", info.name) || endswith(info.name, "ssm_conv1d.weight") ||
                        endswith(info.name, "ssm_alpha.weight") || endswith(info.name, "ssm_beta.weight")
                    # The router, the shared experts' gate, the convolution and the delta net's Float32 gate
                    # projections (qwen35): dot products over each row of `info.dims[1]` values (inputs or taps),
                    # scaled so that the dot products are of order 1.
                    copyto!(bytes, reinterpret(UInt8, randn(rng, Float32, n) ./ sqrt(Float32(info.dims[1]))))
                else
                    error("randomize! has no rule for the F32 tensor $(info.name)")
                end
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

@testitem "fused hyper-connection decode launches run 40 steps of finite streams and logits, alongside the unfused ones" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    # The fused and unfused launches' arithmetic is checked against derived bounds in test/chunk_path_tests.jl ("the
    # decode ones, unfused and fused"); here both run a whole model's decode steps.
    f = randomize!(first(AnviLLM.synthetic_ggufs(Val(:qwen4exp))), Xoshiro(11))
    m = load_model(f, DevArray; warm = false, nctx = 128)
    mk() = ModelState(m, DevArray; nctx = 128, graphs = false, cache_k = F16Format(), cache_v = F16Format())
    fused, plain = mk(), mk()
    step!(st, fuse, tok, pos) = (AnviLLM.HC_FUSE[] = fuse; forward!(st, m, tok, pos); (Array(st.logits), Array(st.x)))
    # Both states run the unfused states' greedy tokens.
    toks = Int32[]
    try
        tok = Int32(5)
        for pos in 0:39
            lf, xf = step!(fused, true, tok, pos)
            lp, xp = step!(plain, false, tok, pos)
            @test all(isfinite, lf) && all(isfinite, xf) && all(isfinite, lp) && all(isfinite, xp)
            @test any(!iszero, lf) && any(!iszero, xf)
            tok = Int32(argmax(lp) - 1)
            push!(toks, tok)
        end
    finally
        AnviLLM.HC_FUSE[] = true
    end
    @test length(unique(toks)) > 3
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

@testitem "QSA attention over every key and value cache format equals a Float64 reference for every token count and cell count" setup = [Dev, PathBound] begin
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
    worst = Ref(0.0)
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
                Vh = vc[(kvh * HD + 1):((kvh + 1) * HD), cells .+ 1]
                want = attend_v(K, Vh, q[((h - 1) * HD + 1):(h * HD), t], AnviLLM.qsa_split(T))
                gh = got[((h - 1) * HD + 1):(h * HD), t]
                @test any(!iszero, gh)
                r, ok = within(gh, want)
                worst[] = max(worst[], r)
                @test ok
            end
        end
    end
    @info "largest error / bound against the Float64 reference" worst[]

end
@testitem "qwen4exp's token embedding table stays on the host and gives the logits, chunks and speculation of the device table" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16; mtp = true, embedding = :Q8_0), Xoshiro(11))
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
    lh = Array(prefill!(sh, m, toks))
    @test any(!iszero, lh)
    @test lh == Array(prefill!(sd, d, toks))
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
    @test length(unique(want)) > 3
    @test generate!(sp, prompt, 30) == want
    release!(m)
end

@testitem "a QSA layer's dense-attention scratch covers its dense span, not the context" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))
    m = load_model(f, DevArray; warm = false, nctx = 4096)
    st = ModelState(m, DevArray; nctx = 4096, chunk = 8)
    q = first(filter(!isnothing, [AnviLLM.qsa_of(s) for layers in m.kinds for layer in layers for s in layer]))
    reach = AnviLLM.dense_until(q.idx)
    @test reach == 4 * (4 + 1) - 1
    full = AnviLLM.attention_scratch_length(4096, AnviLLM.spec(q).nh, AnviLLM.spec(q).hd; tokens = AnviLLM.COLS_MAX)
    @test length(st.buf.scores) == AnviLLM.attention_scratch_length(reach, AnviLLM.spec(q).nh, AnviLLM.spec(q).hd; tokens = AnviLLM.COLS_MAX) < full
    # Positions past the dense span run the sparse path, which needs no more scratch: a prompt across it, then a decode step.
    toks = Int32.(mod.(7 .* (1:70) .+ 3, 500))
    logits = Array(prefill!(st, m, toks))
    @test all(isfinite, logits) && any(!iszero, logits)
    forward!(st, m, Int32(5), length(toks))
    @test all(isfinite, Array(st.logits)) && any(!iszero, Array(st.logits))
    @test_throws "scratch needs" AnviLLM.attention!(
        DevArray(zeros(Float32, 128)), DevArray(zeros(Float32, 128)), DevArray(zeros(Float32, 128 * 1024)), DevArray(zeros(Float32, 128 * 1024)),
        DevArray(zeros(Float32, 8)), 0, 700, 128, 1, 1, 1024,
    )
    release!(st)
    release!(m)
end

@testitem "qwen4exp's sparse attention over Q8_0 and Q4_0 caches gives finite logits, repeated and restored bit for bit" setup = [Dev, Qwen4Random] begin
    using AnviLLM, GGUFForge, Random

    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(11))
    m = load_model(f, DevArray; warm = false, nctx = 256)
    q = first(filter(!isnothing, [AnviLLM.qsa_of(s) for layers in m.kinds for layer in layers for s in layer]))
    toks = Int32.(mod.(7 .* (1:40) .+ 3, 500))
    steps = Int32[5, 17, 3, 9]
    @test length(toks) > AnviLLM.dense_until(q.idx) + 1    # the prompt and every step reach past the dense span
    # The prompt in chunks, a snapshot, then decode steps: the chunk's logits and each step's.
    function decode!(st)
        out = [Array(st.logits)]
        for (i, t) in enumerate(steps)
            forward!(st, m, t, length(toks) + i - 1)
            push!(out, Array(st.logits))
        end
        return out
    end
    for fmt in (Q8_0Format(), Q4_0Format())
        runs = map(1:2) do _
            st = ModelState(m, DevArray; nctx = 256, chunk = 16, cache_k = fmt, cache_v = fmt)
            prefill!(st, m, toks)
            snap = snapshot(st)
            logits = decode!(st)
            restore!(st, snap)
            st.logits .= 0
            again = decode!(st)[2:end]
            release!(snap)
            release!(st)
            (logits, again)
        end
        (logits, again), (logits2, _) = runs
        bits(ls) = [reinterpret(UInt32, l) for l in ls]
        @test all(l -> all(isfinite, l) && any(!iszero, l), logits)
        @test bits(logits2) == bits(logits)
        @test bits(again) == bits(logits[2:end])
    end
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

@testitem "a chunk's few scratch holds its weights' measured few routes, through a hyper-connected block" setup = [Dev, FewRef, Qwen4Random] begin
    using AnviLLM, KernelAbstractions, Random
    struct FewBackend <: KernelAbstractions.Backend end
    AnviLLM.has_few(::FewBackend, fmt) = AnviLLM.few_format(fmt)
    # Random weights: the synthetic file's quantized tensors are zeros, which every product maps to zeros.
    f = randomize!(AnviLLM.qwen4exp_synthetic(16), Xoshiro(17))
    m = load_model(f, DevArray; warm = false, nctx = 64)
    backend = get_backend(m.ids0)
    blocks = [s.block for kind in m.kinds for layer in kind for s in layer]
    # Every weight held anywhere in `x`, found through its fields. A `MoE`'s are left out: its products are
    # `matmul!`'s and `matmul_experts!`'s, which take no few route.
    held(w::AnviLLM.QWeight) = Any[w]
    held(::Union{AnviLLM.MoE, Number, AbstractArray, AbstractString, Symbol, Function, Type, Nothing}) = Any[]
    held(x) = reduce(vcat, (held(getfield(x, i)) for i in 1:nfields(x)); init = Any[])
    glus(g::AnviLLM.GLU) = Any[g]
    glus(::Union{AnviLLM.QWeight, AnviLLM.MoE, Number, AbstractArray, AbstractString, Symbol, Function, Type, Nothing}) = Any[]
    glus(x) = reduce(vcat, (glus(getfield(x, i)) for i in 1:nfields(x)); init = Any[])
    found = unique(objectid, reduce(vcat, map(held, blocks)))
    q4k = unique((w.K, w.M) for w in found if w.fmt isa AnviLLM.Q4KFormat && iszero(w.K % 256))
    @test !isempty(q4k)
    toks = Int32.(mod.(7 .* (1:16) .+ 3, 500))
    # None of the model's shapes is measured: no scratch.
    routes = AnviLLM.PRODUCT_ROUTES
    keys = [(:Q4KFormat, K, M, T) for (K, M) in q4k for T in AnviLLM.FEW_COLS]
    @test !any(k -> haskey(routes, k), keys)
    plain = ModelState(m, DevArray; nctx = 64, chunk = 16)
    @test !haskey(plain.pre.buf, :few)
    @test all(isfinite, Array(prefill!(plain, m, toks)))
    release!(plain)
    Kmax = maximum(first, q4k)
    need(T) = AnviLLM.few_scratch_length((; fmt = AnviLLM.Q4KFormat(), K = Kmax), T, AnviLLM.FEW_VARIANT)
    try
        # Every Q4_K shape of the model is routed to few.
        foreach(k -> routes[k] = (route = :few, us = 0.0, log = :T3r), keys)
        few_routed(w) = any(T -> AnviLLM.measured_route(w, T, FewBackend()) === :few, AnviLLM.FEW_COLS)
        # The scratch is sized over `few_weights`: every weight a block holds whose route is few is among its block's,
        # the down weight of the GLU inside a `Parallel` included, and the same for the output head.
        @test any(b -> b isa AnviLLM.HCBlock && b.inner isa AnviLLM.Parallel && any(few_routed, held(b)), blocks)
        for b in blocks, w in filter(few_routed, held(b))
            @test any(s -> s === w, AnviLLM.few_weights(b))
        end
        for w in filter(few_routed, held(m.output))
            @test any(s -> s === w, (m.output.w, AnviLLM.head_few_weights(m.output.pre)...))
        end
        ws = [w for b in blocks for w in AnviLLM.few_weights(b)]
        @test AnviLLM.few_route_scratch(ws, 16, FewBackend()) == need(16)
        @test AnviLLM.few_route_scratch(ws, 5, FewBackend()) == need(5)
        has = AnviLLM.has_few(backend, AnviLLM.Q4KFormat())
        for chunk in (5, 16)
            # A chunk's scratch is that of the largest `K` at its column count. Two runs give the same bits, and so does
            # one whose launches run as they are issued, which leaves the stored activations in the scratch.
            runs = map((nothing, nothing, false)) do graphs
                st = isnothing(graphs) ? ModelState(m, DevArray; nctx = 64, chunk) : ModelState(m, DevArray; nctx = 64, chunk, graphs)
                @test haskey(st.pre.buf, :few) == has
                has && @test length(st.pre.buf.few) == need(chunk)
                got = Array(prefill!(st, m, toks))
                has && graphs === false && @test any(!iszero, Array(st.pre.buf.few))
                release!(st)
                got
            end
            @test all(isfinite, runs[1])
            @test reinterpret(UInt32, runs[1]) == reinterpret(UInt32, runs[2]) == reinterpret(UInt32, runs[3])
        end
        if has
            # The products prefill makes of each few-routed weight, through its own entry points and scratch: each
            # within `few_bound` of the Float64 product, and each through `matmul_few!`, which fills the zeroed scratch.
            st = ModelState(m, DevArray; nctx = 64, chunk = 16, graphs = false)
            pre, rng, decoded, ratios = st.pre, Xoshiro(41), IdDict(), Float64[]
            function check(w, a, y)
                dec = get!(() -> q4k_decode(Array(w.data), 1:w.M, w.K), decoded, w)
                y64, bound = few_bound(Val(:f16x2), dec, a)
                err = abs.(reshape(Array(y), w.M, :) .- y64)
                push!(ratios, all(err .<= bound) ? maximum(err ./ max.(bound, floatmin())) : Inf)
                @test any(!iszero, Array(pre.buf.few))
                return fill!(pre.buf.few, 0)
            end
            fill!(pre.buf.few, 0)
            for T in (5, 16)
                for w in filter(w -> AnviLLM.measured_route(w, T, backend) === :few, found)
                    x = few_activations(rng, w.K, T)
                    y = DevArray(fill(NaN32, w.M * T))
                    AnviLLM.chunk_matmul!(pre, y, w, DevArray(vec(x)), T)
                    check(w, x, y)
                end
                # A GLU: gate, then up on the activations gate's product stored, then down on the pair.
                gated = filter(g -> AnviLLM.measured_route(g.gate, T, backend) === :few, unique(objectid, reduce(vcat, map(glus, blocks))))
                @test !isempty(gated)
                for g in gated
                    M = g.gate.M
                    @test AnviLLM.few_stored(g.gate, g.up, T, backend, nothing)
                    x = few_activations(rng, g.gate.K, T)
                    copyto!(pre.h, DevArray(vec(x)))
                    AnviLLM.chunk_head!(pre, g, T)
                    out = Array(pre.y)
                    check(g.gate, x, out[1:(M * T)])
                    # Up's product writes no activations: the scratch stays as `check` left it.
                    AnviLLM.chunk_matmul!(pre, view(pre.y, (M * T + 1):(2M * T)), g.up, pre.h, T; stored = true)
                    @test all(iszero, Array(pre.buf.few))
                    AnviLLM.chunk_head!(pre, g, T)
                    check(g.up, x, out[(M * T + 1):(2M * T)])
                    xg, ug = DevArray(randn(rng, Float32, M * T)), DevArray(randn(rng, Float32, M * T))
                    @test AnviLLM.measured_route(g.down, T, backend) === :few
                    y = DevArray(fill(NaN32, g.down.M * T))
                    AnviLLM.chunk_matmul!(pre, y, g.down, AnviLLM.Gated(xg, ug, g.act), T)
                    check(g.down, reshape(Array(g.act.(xg, ug)), M, T), y)
                end
            end
            release!(st)
            println("prefill's few products: $(length(ratios)), max err/bound $(round(maximum(ratios); sigdigits = 3))")
            @test all(<=(1), ratios)
            @test maximum(ratios) >= 0.01
        end
    finally
        foreach(k -> delete!(routes, k), keys)
    end
    release!(m)
end
