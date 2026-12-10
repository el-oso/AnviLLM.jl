@testmodule ShiftRef begin
    export rotate_row, store_rows, read_rows, tiny_model, run_tokens!
    using AnviLLM, Random
    using AnviLLM: BlockRows, KVCache, kv_row_bytes, quantize_kv_row!, dequantize_kv_row!, KVBlockFormat

    # `x` with its first `rot` values rotated by `delta` positions (NEOX pairs `i`, `i + rot/2`,
    # angle `delta * base^(-2i/rot) / factors[i+1]`), in Float64.
    function rotate_row(x, rot, base, factors, delta)
        y = Float64.(x)
        half = rot ÷ 2
        for i in 0:(half - 1)
            θ = delta * Float64(base)^(-2i / rot) / (isnothing(factors) ? 1.0 : Float64(factors[i + 1]))
            a, b = y[i + 1], y[i + half + 1]
            y[i + 1] = a * cos(θ) - b * sin(θ)
            y[i + half + 1] = a * sin(θ) + b * cos(θ)
        end
        return y
    end

    # A cache array of the rows of `rows` (a vector of `hd`-value vectors) in `fmt`.
    store_rows(DevArray, fmt::AnviLLM.F16Format, rows) = DevArray(Float16.(reduce(vcat, rows)))
    store_rows(DevArray, fmt::AnviLLM.F32Format, rows) = DevArray(Float32.(reduce(vcat, rows)))
    function store_rows(DevArray, fmt::KVBlockFormat, rows)
        hd = length(first(rows))
        bytes = reduce(vcat, [quantize_kv_row!(Vector{UInt8}(undef, kv_row_bytes(fmt, hd)), fmt, Float32.(r)) for r in rows])
        return BlockRows(fmt, DevArray(bytes))
    end

    # The rows (as Float32 vectors of `hd` values) a cache array holds.
    read_rows(c::AbstractVector, fmt, hd) = [Float32.(r) for r in Iterators.partition(Array(c), hd)]
    function read_rows(c::BlockRows, fmt, hd)
        rb = kv_row_bytes(fmt, hd)
        return [dequantize_kv_row!(Vector{Float32}(undef, hd), fmt, r) for r in Iterators.partition(Array(c.data), rb)]
    end

    # A model of `nl` layers of attention and a feed-forward block with Float32 random weights.
    function tiny_model(DevArray, rng; nl = 1, n = 64, nh = 2, nkv = 1, hd = 32, rot = hd, ff = 64, nvocab = 48, window = 0, base = 10000.0f0)
        w(M, K) = QWeight(DevArray(randn(rng, Float32, K * M) .* Float32(1 / sqrt(K))), F32Format(), K, M)
        v(len) = DevArray(1.0f0 .+ 0.1f0 .* randn(rng, Float32, len))
        layers = map(1:nl) do _
            S = AttentionSpec(hd, nh, nkv, window, false, base; rot)
            attn = Attention{S}(w(hd * (nh + 2nkv), n), w(n, hd * nh), v(hd), v(hd), nothing)
            ffn = GLU(w(ff, n), w(ff, n), w(n, ff), AnviLLM.silu_glu)
            (Sublayer(attn, v(n), v(n), 1.0f0), Sublayer(ffn, v(n), v(n), 1.0f0))
        end
        embd = w(nvocab, n)
        return Model(layers; embed = embd, embed_scale = 1, output = OutputHead(embd, v(n), 0.0f0), eps = 1.0f-6, ids0 = DevArray(Int32[0]))
    end

    # Runs `tokens` from position `pos0` one at a time; the logits after the last.
    function run_tokens!(st, m, tokens, pos0 = 0)
        for (i, t) in enumerate(tokens)
            forward!(st, m, Int32(t), pos0 + i - 1)
        end
        return Float32.(Array(st.logits))
    end
end

@testitem "shift_cache! moves values as stored and rotates keys, for every cache format" setup = [Dev, ShiftRef] begin
    using AnviLLM, Random
    using AnviLLM: KVCache, shift_cache!, kv_row_bytes

    rng = MersenneTwister(21)
    hd, nkv, len, nctx = 64, 2, 90, 100
    base = 10000.0f0
    # Measured worst error of a shifted key against the row stored directly at the new
    # position, relative to the row's largest value, and the bound each format is held to.
    bounds = Dict(F32Format() => 5.0e-6, F16Format() => 3.0e-3, Q8_0Format() => 0.02, Q5_1Format() => 0.1, Q4_0Format() => 0.35, F8E4M3Format() => 0.2)
    for fmt in (F32Format(), F16Format(), Q8_0Format(), Q5_1Format(), Q4_0Format(), F8E4M3Format()),
            (rot, with_factors) in ((hd, false), (48, true), (0, false)), (keep, discard, stage) in ((7, 31, 7 * hd * nkv), (0, 3, 1), (20, 70, 2^20))
        factors = with_factors ? Float32.(1 .+ rand(rng, rot ÷ 2)) : nothing
        unrot = [randn(rng, Float32, hd) for _ in 0:(nctx - 1), _ in 1:nkv] # pre-rotation keys by position, head
        stored(p, h) = Float32.(rotate_row(unrot[p + 1, h], rot, base, factors, p))
        krows = [stored(p, h) for p in 0:(nctx - 1) for h in 1:nkv]
        vrows = [randn(rng, Float32, hd) for _ in 0:(nctx - 1) for _ in 1:nkv]
        kdev, vdev = store_rows(DevArray, fmt, krows), store_rows(DevArray, fmt, vrows)
        k0, v0 = read_rows(kdev, fmt, hd), read_rows(vdev, fmt, hd)
        S = AttentionSpec(hd, 4, nkv, 0, false, base; rot)
        c = KVCache(kdev, vdev, nctx)
        shift_cache!(c, S, isnothing(factors) ? nothing : DevArray(factors), keep, discard, len; stage)
        k1, v1 = read_rows(c.k, fmt, hd), read_rows(c.v, fmt, hd)
        row(p, h) = p * nkv + h # 1-based row of position p (0-based), head h
        worst = 0.0
        for p in 0:(nctx - 1), h in 1:nkv
            if p < keep || p >= len - discard
                # Kept positions and the unused slots after the shifted ones stay as they were
                # (the slots after hold old rows: only the first `len - discard` are defined).
                p < keep && @test k1[row(p, h)] == k0[row(p, h)]
                p < keep && @test v1[row(p, h)] == v0[row(p, h)]
            else
                src = p + discard
                # Values are the stored bytes of the source position, moved.
                @test v1[row(p, h)] == v0[row(src, h)]
                # The key is the source's stored key rotated by -discard, requantized.
                expect = Float32.(rotate_row(k0[row(src, h)], rot, base, factors, -discard))
                direct = Float32.(rotate_row(unrot[src + 1, h], rot, base, factors, p))
                scale = maximum(abs, direct)
                worst = max(worst, maximum(abs, k1[row(p, h)] .- direct) / scale)
                @test maximum(abs, k1[row(p, h)] .- expect) <= bounds[fmt] * scale
            end
        end
        @test worst <= bounds[fmt]
        @info "shift_cache! worst error against the key stored at the new position" fmt rot keep discard worst
    end
end

@testitem "shift_cache! refuses a ring and a bad range" setup = [Dev, ShiftRef] begin
    using AnviLLM, Random
    using AnviLLM: KVCache, shift_cache!

    rng = MersenneTwister(2)
    hd, nkv = 32, 1
    rows = [randn(rng, Float32, hd) for _ in 1:40]
    c = KVCache(store_rows(DevArray, F16Format(), rows), store_rows(DevArray, F16Format(), rows), 40)
    S = AttentionSpec(hd, 2, nkv, 16, false, 10000.0f0)
    ring = KVCache(c.k, c.v, 40)
    @test_throws "a ring of 40 slots does not hold the 50 positions" shift_cache!(ring, S, nothing, 2, 10, 50)
    @test_throws "cannot drop 0 positions after 2 of 30" shift_cache!(c, S, nothing, 2, 0, 30)
    @test_throws "cannot drop 20 positions after 15 of 30" shift_cache!(c, S, nothing, 15, 20, 30)
end

@testitem "a context shift of a one-layer model equals running the remaining tokens again" setup = [Dev, ShiftRef] begin
    using AnviLLM, Random

    # One layer's keys and values depend only on the token and its position, so dropping a span
    # and re-rotating the later keys gives the cache a fresh run of the remaining tokens gives,
    # up to rounding; with more layers the later positions' keys also carry the dropped tokens.
    rng = MersenneTwister(5)
    m = tiny_model(DevArray, rng; nl = 1)
    nctx, len = 96, 80
    tokens = rand(rng, 0:47, len)
    next = 17
    # Worst logit difference over the model's largest logit, measured, and the bound.
    for (fmt, bound) in ((F32Format(), 1.0e-5), (F16Format(), 1.0e-2), (Q8_0Format(), 0.15)), (keep, discard) in ((0, 40), (5, 33), (11, 1))
        st = ModelState(m, DevArray; nctx, cache_k = fmt, cache_v = fmt)
        run_tokens!(st, m, tokens)
        shift_context!(st, m, keep, discard, len)
        got = run_tokens!(st, m, [next], len - discard)
        remaining = vcat(tokens[1:keep], tokens[(keep + discard + 1):len])
        ref = ModelState(m, DevArray; nctx, cache_k = fmt, cache_v = fmt)
        want = run_tokens!(ref, m, vcat(remaining, next))
        err = maximum(abs, got .- want) / maximum(abs, want)
        @info "one-layer shift against recompute" fmt keep discard err
        @test err <= bound
        release!(st)
        release!(ref)
    end
    release!(m)
end

@testitem "a context shift of a deeper model keeps the first layer's cache equal to a fresh run's and runs on" setup = [Dev, ShiftRef] begin
    using AnviLLM, Random
    using AnviLLM: KVCache

    rng = MersenneTwister(8)
    m = tiny_model(DevArray, rng; nl = 3, rot = 16)
    nctx, len, keep, discard = 96, 80, 6, 30
    tokens = rand(rng, 0:47, len)
    st = ModelState(m, DevArray; nctx, cache_k = F32Format(), cache_v = F32Format())
    run_tokens!(st, m, tokens)
    shift_context!(st, m, keep, discard, len)
    ref = ModelState(m, DevArray; nctx, cache_k = F32Format(), cache_v = F32Format())
    run_tokens!(ref, m, vcat(tokens[1:keep], tokens[(keep + discard + 1):len]))
    first_cache(s) = first(c for kind in s.states for layer in kind for c in layer if c isa KVCache)
    n = (len - discard) * 32
    a, b = Array(first_cache(st).k)[1:n], Array(first_cache(ref).k)[1:n]
    @test maximum(abs, a .- b) <= 1.0e-5 * maximum(abs, b)
    @test Array(first_cache(st).v)[1:n] == Array(first_cache(ref).v)[1:n]
    # The shifted sequence continues, and a second shift of it works.
    run_tokens!(st, m, [3, 4, 5], len - discard)
    shift_context!(st, m, keep, 10, len - discard + 3)
    @test all(isfinite, run_tokens!(st, m, [6], len - discard + 3 - 10))
    release!(st)
    release!(ref)
    release!(m)
end

@testitem "shift_context! refuses a sliding-window ring and a recurrent layer" setup = [Dev, ShiftRef] begin
    using AnviLLM, Random

    rng = MersenneTwister(3)
    m = tiny_model(DevArray, rng; nl = 2, window = 16)
    st = ModelState(m, DevArray; nctx = 64)
    @test AnviLLM.shift_refusal(st, m) == "a sliding-window layer keeps a ring of 16 of the context's 64 positions, which cannot be shifted"
    @test_throws "a sliding-window layer keeps a ring of 16" shift_context!(st, m, 2, 5, 30)
    release!(st)
    # A window that does not wrap leaves a cache that holds every position.
    st = ModelState(m, DevArray; nctx = 16)
    @test isnothing(AnviLLM.shift_refusal(st, m))
    release!(st)
    release!(m)

    for f in AnviLLM.synthetic_ggufs(Val(:qwen35))
        qm = load_model(f, DevArray)
        qst = ModelState(qm, DevArray; nctx = 64)
        @test occursin("summarizes the positions to discard", AnviLLM.shift_refusal(qst, qm))
        @test_throws "summarizes the positions to discard" shift_context!(qst, qm, 2, 5, 30)
        release!(qst)
        release!(qm)
    end
end


@testitem "context shift of gemma4 (real GGUF): every layer's keys are rotated back, and the shifted state continues like the unshifted one" tags = [:real_model] setup = [Dev, ShiftRef] begin
    using AnviLLM, GGUFForge
    using AnviLLM: Attention, with_layer, nlayers, spec

    path = joinpath(MODELS, "gemma4-v2-Q6_K.gguf")
    if !isfile(path)
        @info "skipping the gemma4 context shift test: $path not found"
    else
        f = read_gguf(path)
        m = load_model(f, DevArray)
        tok = GGUFTokenizer(f)
        text = join(("Sentence $i: the quick brown fox jumps over the lazy dog near the river bank." for i in 1:40), " ")
        tokens = Int32.(AnviLLM.tokenize(tok, text))
        len, nctx, keep, discard = 200, 512, 1, 100
        held, next = tokens[1:(len - 1)], tokens[len]
        norm2(x) = sqrt(sum(abs2, x))
        rel(a, b) = norm2(a .- b) / norm2(b)

        function layer_keys(s)
            out = []
            for i in 1:nlayers(m)
                with_layer(m, s.states, i) do layer, ls
                    for (sub, c) in zip(layer, ls)
                        sub.block isa Attention && push!(out, (sub.block, Array(c.k)))
                    end
                end
            end
            return out
        end

        # With Float32 caches a moved key is the stored one rotated back by `discard` positions, up
        # to the rounding of Float32 angles (measured 3e-6 for the global layers, which rotate with
        # frequency factors, and 6e-6 for the sliding-window ones).
        st = ModelState(m, DevArray; nctx, cache_k = F32Format(), cache_v = F32Format())
        run_tokens!(st, m, held)
        before = layer_keys(st)
        shift_context!(st, m, keep, discard, len - 1)
        function rotated_error(block, k0, k1)
            s = spec(block)
            factors = isnothing(block.factors) ? nothing : Array(block.factors)
            return maximum(Iterators.product(keep:(len - 2 - discard), 0:(s.nkv - 1))) do (p, h)
                old = k0[((p + discard) * s.nkv + h) * s.hd .+ (1:(s.hd))]
                want = vcat(rotate_row(old[1:(s.rot)], s.rot, s.rope_base, factors, -discard), old[(s.rot + 1):end])
                got = k1[(p * s.nkv + h) * s.hd .+ (1:(s.hd))]
                return maximum(abs, got .- want) / maximum(abs, want)
            end
        end
        worst = maximum(rotated_error(block, k0, k1) for ((block, k0), (_, k1)) in zip(before, layer_keys(st)))
        @info "gemma4 shifted keys against the stored ones rotated back" worst
        @test worst < 2.0e-5

        # The keys and values moved still carry what the dropped tokens gave them, so the shifted
        # state predicts like the unshifted one and unlike a fresh run over the remaining tokens
        # (measured relative logit differences: 0.66 between the shifted and the fresh state, 0.45 between
        # the unshifted and the fresh one, 0.39 between the shifted and the unshifted one).
        shifted = run_tokens!(st, m, [next], len - 1 - discard)
        unshifted = ModelState(m, DevArray; nctx, cache_k = F32Format(), cache_v = F32Format())
        full = run_tokens!(unshifted, m, vcat(held, next))
        fresh = ModelState(m, DevArray; nctx, cache_k = F32Format(), cache_v = F32Format())
        recomputed = run_tokens!(fresh, m, vcat(held[1:keep], held[(keep + discard + 1):end], next))
        @info "gemma4 shift: relative logit differences" from_recomputed = rel(shifted, recomputed) unshifted_from_recomputed = rel(full, recomputed) shifted_from_unshifted = rel(shifted, full)
        @test all(isfinite, shifted)
        @test argmax(shifted) == argmax(full)
        release!(st)
        release!(unshifted)
        release!(fresh)
        release!(m)
    end
end
