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

@testitem "qwen4exp runs positions up to its context bound, snapshots the per-layer state, and refuses past it" setup = [Dev] begin
    using AnviLLM, GGUFForge

    f = first(AnviLLM.synthetic_ggufs(Val(:qwen4exp)))
    bound = Int(f.metadata["qwen4exp.attention.indexer.top_k"])
    m = load_model(f, DevArray; warm = false, nctx = bound)
    @test m.streams == 2 && m.host.max_context == bound
    @test_throws "nctx = $(bound + 1) is past $bound positions" ModelState(m, DevArray; nctx = bound + 1)
    @test_throws "no chunked prefill" ModelState(m, DevArray; nctx = 32, chunk = 8)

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
    @test_throws "position $bound is past the model's $bound positions" AnviLLM.before_step!(m.host, st2, m, bound, 1)
    release!(snap[])
    release!(st)
    release!(st2)
    release!(m)
end
