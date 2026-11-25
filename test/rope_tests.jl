@testmodule RopeRef begin
    export ggml_rope_head, md_for
    using AnviLLM

    # ggml's `rope_yarn` and `ggml_rope_yarn_corr_dims` (ggml/src/ggml-cpu/ops.cpp, ggml/src/ggml.c),
    # in Float64: the first `rot` values of one head, NEOX pairs, at position `pos`, with the
    # parameters `ggml_rope_ext` takes (`ff` the frequency factors or `nothing`).
    function ggml_rope_head(x, pos, rot, base, ff, fs, ext, attn, n_ctx_orig, bfast, bslow)
        corr(n_rot) = rot * log(n_ctx_orig / (n_rot * 2π)) / (2 * log(base))
        low, high = max(0.0, floor(corr(bfast))), min(rot - 1.0, ceil(corr(bslow)))
        y = Float64.(x)
        half = rot ÷ 2
        for i in 0:(half - 1)
            θe = pos * Float64(base)^(-2i / rot) / (isnothing(ff) ? 1.0 : Float64(ff[i + 1]))
            θ = fs * θe
            mscale = attn
            if !iszero(ext)
                mix = (1 - min(1.0, max(0.0, (i - low) / max(0.001, high - low)))) * ext
                θ = θ * (1 - mix) + θe * mix
                mscale *= 1 + 0.1 * log(1 / fs)
            end
            a, b = y[i + 1], y[i + half + 1]
            y[i + 1] = a * cos(θ) * mscale - b * sin(θ) * mscale
            y[i + half + 1] = a * sin(θ) * mscale + b * cos(θ) * mscale
        end
        return y
    end

    md_for(arch; kw...) = Dict{String, Any}("general.architecture" => arch, ("$arch.$k" => v for (k, v) in kw)...)
end

@testitem "RopeScaling normalizes llama.cpp's unset values and checks the type" begin
    using AnviLLM

    r = RopeScaling(; freq_base = 0, freq_scale = 0.0, orig_ctx = 0, ext_factor = -1, attn_factor = -1.0, beta_fast = -1, beta_slow = -1)
    @test r == RopeScaling()
    r = RopeScaling(; type = :yarn, freq_base = 5.0f5, freq_scale = 0.25, orig_ctx = 4096, ext_factor = 0, attn_factor = 2, beta_fast = 8, beta_slow = 2)
    @test (r.type, r.freq_base, r.freq_scale, r.orig_ctx, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow) ===
        (:yarn, 5.0f5, 0.25f0, 4096, 0.0f0, 2.0f0, 8.0f0, 2.0f0)
    @test_throws "is not :none, :linear or :yarn" RopeScaling(; type = :longrope)
end

@testitem "rope_layer without scaling leaves a layer as the file gives it" setup = [RopeRef] begin
    using AnviLLM
    md = md_for("qwen35"; context_length = UInt32(4096), var"rope.freq_base" = 1.0f7)
    @test rope_layer(md, RopeScaling(), 1.0f7, 64, nothing) === (1.0f7, nothing, 1.0f0)
    # The file's own factors pass through, and a sliding-window layer keeps its own base.
    ff = Float32.(1:32)
    @test rope_layer(md, RopeScaling(), 1.0f4, 64, ff; swa = true) === (1.0f4, ff, 1.0f0)
    # `--rope-freq-base` replaces the base of layers that are not sliding-window ones.
    @test rope_layer(md, RopeScaling(; freq_base = 5.0f5), 1.0f7, 64, nothing)[1] === 5.0f5
    @test rope_layer(md, RopeScaling(; freq_base = 5.0f5), 1.0f4, 64, nothing; swa = true)[1] === 1.0f4
    # Scaling type none ignores the file's scale.
    md2 = md_for("qwen35"; context_length = UInt32(4096), var"rope.scaling.type" = "linear", var"rope.scaling.factor" = 4.0f0)
    @test rope_layer(md2, RopeScaling(), 1.0f7, 64, nothing)[2] ≈ fill(0.25f0, 32) .^ -1
    @test isnothing(rope_layer(md2, RopeScaling(; type = :none), 1.0f7, 64, nothing)[2])
end

@testitem "rope_layer folds ggml's linear and YaRN scaling into factors and an attention factor" setup = [RopeRef] begin
    using AnviLLM, Random
    rng = MersenneTwister(3)
    rot, base, ctx = 64, 1.0f6, 4096
    md = md_for("gemma4"; context_length = UInt32(ctx), var"rope.freq_base" = base)
    x = randn(rng, rot)
    ff = 1.0f0 .+ 2 .* rand(rng, Float32, rot ÷ 2)
    for (o, fs, ext, attn) in (
                (RopeScaling(; type = :linear, freq_scale = 0.25), 0.25, 0.0, 1.0),
                (RopeScaling(; type = :yarn, freq_scale = 0.25), 0.25, 1.0, 1.0),
                (RopeScaling(; type = :yarn, freq_scale = 0.125, orig_ctx = 2048, beta_fast = 16, beta_slow = 2), 0.125, 1.0, 1.0),
                (RopeScaling(; type = :yarn, freq_scale = 0.25, ext_factor = 0.5), 0.25, 0.5, 1.0),
                (RopeScaling(; type = :linear, freq_scale = 0.5, attn_factor = 1.25), 0.5, 0.0, 1.25),
                # llama.cpp ignores `--yarn-attn-factor` when the extrapolation mix is not 0.
                (RopeScaling(; type = :yarn, freq_scale = 0.25, attn_factor = 3), 0.25, 1.0, 1.0),
            ), withff in (false, true)
        orig = something(o.orig_ctx, ctx)
        b, factors, mscale = rope_layer(md, o, base, rot, withff ? ff : nothing)
        @test b == base
        # What ggml multiplies cosines and sines by: its `attn_factor`, times `1 + 0.1 ln(1 / freq_scale)` under YaRN.
        @test mscale ≈ attn * (iszero(ext) ? 1.0 : 1 + 0.1 * log(1 / fs)) rtol = 1.0e-6
        # Rotating by the folded factors equals ggml's rope_yarn at every position.
        for pos in (0, 1, 7, 1000, 3999)
            ref = ggml_rope_head(x, pos, rot, base, withff ? ff : nothing, fs, ext, attn, orig, something(o.beta_fast, 32), something(o.beta_slow, 1))
            y = Float32.(x)
            AnviLLM.rope_neox!(y, [pos], base, factors, rot, 1; mscale)
            # Float32 angles carry an error that grows with the position.
            @test y ≈ ref rtol = 2.0e-5 atol = 2.0e-5 + 5.0e-7 * pos
        end
    end
end

@testitem "the file's rope.scaling keys and the options combine as llama_context does" setup = [RopeRef] begin
    using AnviLLM
    ctx = 8192
    md = md_for(
        "qwen35"; context_length = UInt32(ctx), var"rope.scaling.type" = "yarn", var"rope.scaling.factor" = 4.0f0,
        var"rope.scaling.original_context_length" = UInt32(2048), var"rope.scaling.attn_factor" = 0.9f0,
    )
    rot, base = 64, 1.0f7
    b, factors, mscale = rope_layer(md, RopeScaling(), base, rot, nothing)
    @test mscale ≈ 0.9 * (1 + 0.1 * log(4)) rtol = 1.0e-6
    ref = md_for("qwen35"; context_length = UInt32(ctx))
    b2, f2, m2 = rope_layer(ref, RopeScaling(; type = :yarn, freq_scale = 0.25, orig_ctx = 2048), base, rot, nothing)
    @test factors ≈ f2
    @test mscale ≈ 0.9 * m2 rtol = 1.0e-6
    # An option replaces the file's value; the file's `scale_linear` is the older name of its factor.
    @test rope_layer(md, RopeScaling(; type = :linear), base, rot, nothing)[2] ≈ fill(4.0f0, 32)
    old = md_for("qwen35"; context_length = UInt32(ctx), var"rope.scale_linear" = 2.0f0)
    @test rope_layer(old, RopeScaling(), base, rot, nothing)[2] ≈ fill(2.0f0, 32)
    # A sliding-window layer's frequencies are not scaled; its attention factor is the file's alone, as ggml's extra YaRN term is 1 for a scale of 1.
    @test rope_layer(md, RopeScaling(), 1.0f4, rot, nothing; swa = true) == (1.0f4, nothing, 0.9f0)

    # The training context: the file's, or under custom YaRN scaling the original context over the scale.
    @test rope_trained_ctx(ref) == ctx
    @test rope_trained_ctx(md) == ctx
    @test rope_trained_ctx(ref, RopeScaling(; type = :yarn, freq_scale = 0.25, orig_ctx = 2048)) == 8192
    @test rope_trained_ctx(ref, RopeScaling(; type = :yarn, freq_scale = 0.125)) == 65536
    @test rope_trained_ctx(ref, RopeScaling(; type = :linear, freq_scale = 0.125)) == ctx
    @test isnothing(rope_trained_ctx(md_for("qwen35")))

    @test_throws "is \"longer\", not none" rope_layer(md_for("qwen35"; context_length = UInt32(8), var"rope.scaling.type" = "longer"), RopeScaling(), base, rot, nothing)
    @test_throws "needs the original context length" rope_layer(md_for("qwen35"), RopeScaling(; type = :yarn, freq_scale = 0.25), base, rot, nothing)
end

@testitem "attn_heads! scales the rotated values of q and k by the attention factor and leaves the rest" setup = [Dev, RopeRef] begin
    using AnviLLM, Random
    rng = MersenneTwister(8)
    rms(x) = x ./ sqrt(sum(abs2, x) / length(x) + 1.0e-6)
    hd, rot, nh, nkv, nctx, base = 64, 32, 2, 1, 16, 1.0e4
    fs, orig = 0.25, 1024
    md = md_for("qwen35"; context_length = UInt32(orig), var"rope.freq_base" = Float32(base))
    _, factors, ms = rope_layer(md, RopeScaling(; type = :yarn, freq_scale = fs), base, rot, nothing)
    @test ms ≈ 1 + 0.1 * log(4) rtol = 1.0e-6
    T = 3
    pos = [5, 6, 9]
    qs, ks = randn(rng, Float32, hd * nh, T), randn(rng, Float32, hd * nkv, T)
    qw, kw = randn(rng, Float32, hd), randn(rng, Float32, hd)
    qscale = 0.125
    function want(v, w, p, n, scale)
        out = Float64[]
        for h in 0:(n - 1)
            u = rms(Float64.(v[(h * hd + 1):((h + 1) * hd)])) .* w
            r = ggml_rope_head(u[1:rot], p, rot, base, nothing, fs, 1.0, 1.0, orig, 32, 1)
            append!(out, vcat(r, u[(rot + 1):end]) .* scale)
        end
        return out
    end
    # One token per launch.
    for t in 1:T
        q, k = DevArray(qs[:, t]), DevArray(ks[:, t])
        kc, vc = devzeros(Float32, hd * nkv * nctx), devzeros(Float32, hd * nkv * nctx)
        attn_heads!(q, k, k, kc, vc, DevArray(qw), DevArray(kw), DevArray(factors), DevArray(Int32[pos[t]]), base, 1.0f-6, hd, nh, nkv; rot, vnorm = false, qscale, mscale = ms)
        @test Array(q) ≈ want(qs[:, t], qw, pos[t], nh, qscale) rtol = 1.0e-4 atol = 1.0e-5
        slot = (pos[t] % nctx) * nkv * hd .+ (1:(nkv * hd))
        @test Array(kc)[slot] ≈ want(ks[:, t], kw, pos[t], nkv, 1.0) rtol = 1.0e-4 atol = 1.0e-5
    end
    # A chunk of tokens in one launch (the prefill path).
    R = hd * (nh + 2nkv)
    y = DevArray(vcat((vcat(qs[:, t], ks[:, t], ks[:, t]) for t in 1:T)...))
    kc, vc = devzeros(Float32, hd * nkv * nctx), devzeros(Float32, hd * nkv * nctx)
    attn_heads!(y, R, 0, hd * nh, hd * nh + hd * nkv, kc, vc, DevArray(qw), DevArray(kw), DevArray(factors), DevArray(Int32.(pos)), base, 1.0f-6, hd, nh, nkv; rot, vnorm = false, qscale, mscale = ms)
    ya = Array(y)
    for t in 1:T
        @test ya[((t - 1) * R + 1):((t - 1) * R + hd * nh)] ≈ want(qs[:, t], qw, pos[t], nh, qscale) rtol = 1.0e-4 atol = 1.0e-5
        slot = (pos[t] % nctx) * nkv * hd .+ (1:(nkv * hd))
        @test Array(kc)[slot] ≈ want(ks[:, t], kw, pos[t], nkv, 1.0) rtol = 1.0e-4 atol = 1.0e-5
    end
end

@testitem "shift_cache! rotates keys with the scaled frequencies and the attention factor, as ggml's K-shift does" setup = [Dev, RopeRef, ShiftRef] begin
    using AnviLLM, Random
    using AnviLLM: KVCache, shift_cache!
    rng = MersenneTwister(4)
    hd, rot, nkv, len, nctx, keep, discard = 64, 48, 2, 40, 48, 3, 11
    base, orig, fs = 1.0f6, 1024, 0.25
    md = md_for("qwen35"; context_length = UInt32(orig), var"rope.freq_base" = base)
    b, factors, ms = rope_layer(md, RopeScaling(; type = :yarn, freq_scale = fs), base, rot, nothing)
    rows = [randn(rng, Float32, hd) for _ in 1:(nctx * nkv)]
    c = KVCache(DevArray(Float32.(reduce(vcat, rows))), DevArray(Float32.(reduce(vcat, rows))), nctx)
    S = AttentionSpec(hd, 4, nkv, 0, false, b; rot, mscale = ms)
    shift_cache!(c, S, DevArray(factors), keep, discard, len)
    got = Array(c.k)
    for p in keep:(len - discard - 1), h in 0:(nkv - 1)
        src = rows[(p + discard) * nkv + h + 1]
        # ggml's K-shift is `rope_yarn` at position `-discard`, whose attention factor multiplies the key again.
        want = vcat(ggml_rope_head(src[1:rot], -discard, rot, base, nothing, fs, 1.0, 1.0, orig, 32, 1), src[(rot + 1):end])
        @test got[(p * nkv + h) * hd .+ (1:hd)] ≈ want rtol = 1.0e-4 atol = 1.0e-5
    end
end

@testitem "recipes scale their attention layers' rotation" setup = [Dev] begin
    using AnviLLM
    using AnviLLM: spec
    function attention_blocks(m)
        out = []
        for l in m.kinds, layer in l, s in layer
            s.block isa Attention && push!(out, s.block)
        end
        return out
    end
    o = RopeScaling(; type = :yarn, freq_scale = 0.25, orig_ctx = 4096)
    ms = 1 + 0.1f0 * log(4.0f0)

    for arch in (:qwen35, :qwen35moe)
        f = first(AnviLLM.synthetic_ggufs(Val(arch)))
        m0 = load_model(f, DevArray; warm = false)
        m1 = load_model(f, DevArray; warm = false, rope = o)
        for (a0, a1) in zip(attention_blocks(m0), attention_blocks(m1))
            @test isnothing(a0.factors) && spec(a0).rope_mscale == 1
            @test Array(a1.factors) == rope_layer(f.metadata, o, spec(a0).rope_base, spec(a0).rot, nothing)[2]
            @test spec(a1).rope_mscale ≈ ms
            @test spec(a1).rope_base == spec(a0).rope_base
        end
        release!(m0)
        release!(m1)
    end

    # gemma-4: global layers fold the scale into `rope_freqs`, sliding-window layers are untouched, and
    # `--rope-freq-base` replaces the global layers' base only.
    f = first(AnviLLM.synthetic_ggufs(Val(:gemma4)))
    m0 = load_model(f, DevArray; warm = false)
    o2 = RopeScaling(; type = :yarn, freq_scale = 0.25, orig_ctx = 4096, freq_base = 2.0f6)
    m1 = load_model(f, DevArray; warm = false, rope = o2)
    for (a0, a1) in zip(attention_blocks(m0), attention_blocks(m1))
        if isnothing(a0.factors)
            @test isnothing(a1.factors) && spec(a1).rope_base == spec(a0).rope_base && spec(a1).rope_mscale ≈ 1
        else
            @test spec(a1).rope_base == 2.0f6
            @test spec(a1).rope_mscale ≈ ms
            @test length(a1.factors) == length(a0.factors)
            folded = rope_layer(f.metadata, o2, spec(a0).rope_base, spec(a0).rot, nothing)[2]
            @test Array(a1.factors) ≈ Array(a0.factors) .* folded
            @test folded != fill(1.0f0, length(folded))
        end
    end
    release!(m0)
    release!(m1)

    # muse-glimmer: only sliding-window layers rotate, and those keep their frequencies.
    f = first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer"))))
    m1 = load_model(f, DevArray; warm = false, rope = o)
    for a in attention_blocks(m1)
        @test isnothing(a.factors) && spec(a).rope_base == 5.0f5 && spec(a).rope_mscale ≈ 1
    end
    release!(m1)
end

@testitem "RoPE settings: a zero original context is the training context; a fractional one is refused" setup = [RopeRef] begin
    using AnviLLM
    ctx = 8192
    zero = md_for("qwen35"; context_length = UInt32(ctx), var"rope.scaling.original_context_length" = UInt32(0))
    plain = md_for("qwen35"; context_length = UInt32(ctx))
    o = RopeScaling(; type = :yarn, freq_scale = 0.25)
    @test rope_layer(zero, o, 1.0f7, 64, nothing) == rope_layer(plain, o, 1.0f7, 64, nothing)
    @test rope_trained_ctx(zero, o) == rope_trained_ctx(plain, o) == 32768
    @test_throws "RoPE original context 1.5 is not a whole number" RopeScaling(; orig_ctx = 1.5)
    @test RopeScaling(; orig_ctx = 4096.0).orig_ctx == 4096
end

@testitem "a draft head takes its RoPE settings from the main model's metadata" setup = [Dev, RopeRef] begin
    using AnviLLM
    using AnviLLM: spec, WeightLoader
    f = first(AnviLLM.synthetic_ggufs(Val(:qwen35)))
    main = copy(f.metadata)
    main["qwen35.context_length"] = UInt32(8192)
    o = RopeScaling(; type = :yarn, freq_scale = 0.25)
    attention(loader) = begin
        parts = AnviLLM.qwen35_parts(f, loader)
        return first(s.block for s in parts.layer(3) if s.block isa Attention)
    end
    # The head's own file has no context length to scale from.
    @test_throws "needs the original context length" attention(WeightLoader(DevArray; rope = o))
    a = attention(WeightLoader(DevArray; rope = o, rope_md = main))
    @test spec(a).rope_mscale ≈ 1 + 0.1 * log(4) rtol = 1.0e-6
    @test Array(a.factors) == rope_layer(main, o, spec(a).rope_base, spec(a).rot, nothing)[2]
end
