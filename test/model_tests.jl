@testitem "dequant_rows! equals ggml's dequantizer (every format, real GGUF)" tags = [:real_model] setup = [GGMLRef, Dev] begin
    using AnviLLM, GGUFForge

    const GEMMA = joinpath(MODELS, "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf")
    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")

    for (path, name, dtype) in (
            (GEMMA, "token_embd.weight", :Q4_0),
            (ORNITH, "blk.5.ffn_down_exps.weight", :Q4_K),
            (ORNITH, "blk.0.ffn_down_exps.weight", :Q6_K),
            (ORNITH, "blk.0.ffn_gate_inp.weight", :Float32),
        )
        f = read_gguf(path)
        wh, dt, K, M = load_expert_weights(f, name)
        @test dt === dtype
        fmt = quant_format(dt)
        raw = GGUFForge.raw_tensor_bytes(f, name)
        nrows = sizeof(wh) ÷ (K ÷ block_elems(fmt) * block_bytes(fmt))
        rows = Int32[0, 1, nrows ÷ 2, nrows - 1]
        out = devzeros(Float32, K * length(rows))
        dequant_rows!(fmt, out, DevArray(wh), DevArray(rows), K)
        got = reshape(Array(out), K, length(rows))
        rowbytes = K ÷ block_elems(fmt) * block_bytes(fmt)
        for (i, r) in enumerate(rows)
            ref = ggml_row(raw, dtype, Int(r) * rowbytes, K, rowbytes)
            # Same formula and operation order as ggml; ggml's C may contract a multiply
            # and subtract into one fused operation, a difference of at most an ulp or two.
            @test maximum(abs.(got[:, i] .- ref)) <= 4 * eps(Float32) * maximum(abs, ref)
        end
    end
    @test_throws "row indices must be in" dequant_rows!(Q4_0Format(), devzeros(Float32, 32), DevArray(zeros(UInt8, 18)), DevArray(Int32[1]), 32)
end

@testitem "rmsnorm!, rope_neox! and attention! equal plain CPU versions" setup = [Dev] begin
    using AnviLLM, Random, LinearAlgebra

    rng = MersenneTwister(5)
    cpu_rms(x, w, eps, n) = vcat(
        (
            let s = x[i:(i + n - 1)]
                s ./ sqrt(sum(abs2, s) / n + eps) .* w
            end for i in 1:n:length(x)
        )...
    )
    for (n, groups, weighted) in ((5376, 3, true), (256, 32, true), (512, 4, false))
        x = randn(rng, Float32, n * groups)
        w = randn(rng, Float32, n)
        y = devzeros(Float32, length(x))
        rmsnorm!(y, DevArray(x), weighted ? DevArray(w) : nothing, 1.0f-6, n)
        @test Array(y) ≈ cpu_rms(Float64.(x), weighted ? Float64.(w) : ones(n), 1.0e-6, n) rtol = 1.0e-5
    end
    @test_throws "is not a multiple of n" rmsnorm!(devzeros(Float32, 10), devzeros(Float32, 10), nothing, 1.0f-6, 3)

    for (hd, nh, base, withf) in ((256, 16, 1.0e4, false), (512, 4, 1.0e6, true))
        T = 5
        x = randn(rng, Float32, hd * nh * T)
        fac = 1.0f0 .+ rand(rng, Float32, hd ÷ 2)
        xd = DevArray(x)
        rope_neox!(xd, DevArray(Int32.(0:(T - 1))), base, withf ? DevArray(fac) : nothing, hd, nh)
        ref = copy(Float64.(x))
        for t in 0:(T - 1), h in 0:(nh - 1), i in 0:(hd ÷ 2 - 1)
            θ = t * base^(-2i / hd) / (withf ? fac[i + 1] : 1)
            o = (t * nh + h) * hd
            a, b = x[o + i + 1], x[o + i + hd ÷ 2 + 1]
            ref[o + i + 1] = a * cos(θ) - b * sin(θ)
            ref[o + i + hd ÷ 2 + 1] = a * sin(θ) + b * cos(θ)
        end
        @test Array(xd) ≈ ref rtol = 1.0e-5
    end

    # One chunk, several chunks with a partial last one, a window not starting at 0, and
    # windows that wrap around the cache's slots (position u is in slot u % ns), a grid of
    # exactly 65536 threads (16 chunks of 16 key/value heads), six query heads per
    # key/value head over 1000 positions, spans of thousands of positions (hundreds of
    # chunks), spans of many chunks per split of the mma path at the shapes of
    # Qwen3.8-27B's and gemma-4's global and sliding layers (with a partial last chunk, a
    # first position past 0, and a window at a far position), and Float16 caches.
    for (hd, nh, nkv, first, last, ns) in (
                (256, 32, 16, 0, 9, 16), (512, 32, 4, 3, 7, 16), (256, 32, 16, 0, 199, 200), (512, 32, 4, 70, 330, 400),
                (256, 32, 16, 20, 35, 16), (256, 32, 16, 150, 349, 200), (256, 32, 16, 0, 1023, 1024), (256, 24, 4, 0, 999, 1024),
                (256, 24, 4, 0, 4095, 4096), (256, 24, 4, 3000, 5999, 4096), (512, 32, 4, 0, 3999, 4000),
                (256, 24, 4, 0, 16383, 16384), (512, 32, 4, 100, 12399, 12544), (512, 16, 2, 0, 20479, 20480),
                (256, 32, 16, 20000, 21023, 21056), (256, 16, 8, 5000, 6023, 6144),
            ),
            T in (Float32, Float16)
        q = randn(rng, Float32, hd * nh)
        kc = T.(randn(rng, Float32, hd * nkv * ns))
        vc = T.(randn(rng, Float32, hd * nkv * ns))
        out = devzeros(Float32, hd * nh)
        attention!(out, DevArray(q), DevArray(kc), DevArray(vc), devzeros(Float32, attention_scratch_length(ns, nh, hd)), first, last, hd, nh, nkv, ns)
        ref = zeros(hd * nh)
        for h in 0:(nh - 1)
            kv = h ÷ (nh ÷ nkv)
            qh = Float64.(q[h * hd .+ (1:hd)])
            s = [dot(qh, kc[((u % ns) * nkv + kv) * hd .+ (1:hd)]) for u in first:last]
            p = exp.(s .- maximum(s))
            p ./= sum(p)
            ref[h * hd .+ (1:hd)] = sum(p[j] .* vc[(((u % ns) * nkv + kv) * hd) .+ (1:hd)] for (j, u) in enumerate(first:last))
        end
        @test Array(out) ≈ ref rtol = 1.0e-5
    end
    # With `last_from`, the kernels read the last position from the device: launched with the
    # grid of one span, they attend another with the same number of chunks, exactly as a
    # launch for that span (every position, and windows of 100 and 16 positions).
    for (hd, nh, nkv, ns, window, grid_last, last) in ((256, 32, 16, 256, 0, 130, 150), (512, 32, 4, 200, 100, 150, 170), (256, 32, 16, 16, 16, 35, 40))
        q, kc, vc = (DevArray(randn(rng, Float32, n)) for n in (hd * nh, hd * nkv * ns, hd * nkv * ns))
        scratch = devzeros(Float32, attention_scratch_length(ns, nh, hd))
        first_of(l) = iszero(window) ? 0 : max(0, l - window + 1)
        out, ref = devzeros(Float32, hd * nh), devzeros(Float32, hd * nh)
        attention!(out, q, kc, vc, scratch, first_of(grid_last), grid_last, hd, nh, nkv, ns; last_from = DevArray(Int32[last]), window)
        attention!(ref, q, kc, vc, scratch, first_of(last), last, hd, nh, nkv, ns)
        @test Array(out) == Array(ref)
    end
    @test_throws "are not the window of 16 positions ending at 35" attention!(
        devzeros(Float32, 32), devzeros(Float32, 32), devzeros(Float32, 64 * 32), devzeros(Float32, 64 * 32),
        devzeros(Float32, attention_scratch_length(64, 1, 32)), 0, 35, 32, 1, 1, 64; last_from = devzeros(Int32, 1), window = 16
    )
    @test_throws "do not fit a cache of 2 slots" attention!(devzeros(Float32, 32), devzeros(Float32, 32), devzeros(Float32, 64), devzeros(Float32, 64), devzeros(Float32, 64), 5, 7, 32, 1, 1, 2)
    @test_throws "scratch needs" attention!(devzeros(Float32, 32), devzeros(Float32, 32), devzeros(Float32, 64), devzeros(Float32, 64), devzeros(Float32, 8), 0, 1, 32, 1, 1, 2)
end

@testitem "attention! of several tokens equals one launch per token" setup = [Dev] begin
    using AnviLLM, Random

    rng = MersenneTwister(9)
    # One chunk (head kernel), many chunks (mma path), a window, a window wrapping the
    # cache's slots, a query stride wider than the queries, and more than COLS_MAX tokens. At 32 heads of 128 and 4
    # tokens the combine grid is padded off a multiple of 65536 lanes; the padding writes nothing past `out`.
    for (hd, nh, nkv, ns, window, last, extra) in (
                (256, 24, 4, 512, 0, 40, 0), (256, 24, 4, 4096, 0, 3000, 0), (256, 24, 4, 4096, 0, 3000, 24), (512, 32, 4, 400, 100, 380, 0),
                (256, 32, 16, 200, 0, 190, 8), (256, 24, 4, 16384, 0, 12000, 0), (256, 32, 16, 128, 100, 300, 0), (128, 32, 2, 4096, 0, 3000, 0),
            ),
            T in (2, 3, 4, 7, 37)
        # The cache holds a window's positions for every one of the tokens (as `prefill!` sizes
        # it: `window + chunk - 1`).
        iszero(window) || window + T - 1 <= ns || continue
        qstride = hd * nh + extra
        q = DevArray(randn(rng, Float32, qstride * T))
        kc, vc = (DevArray(Float16.(randn(rng, Float32, hd * nkv * ns))) for _ in 1:2)
        scratch = devzeros(Float32, attention_scratch_length(ns, nh, hd; tokens = T))
        first_of(l) = iszero(window) ? 0 : max(0, l - window + 1)
        lasts = Int32[last - T + 1 + t for t in 0:(T - 1)]
        buf = DevArray(fill(7.0f0, hd * nh * (T + 1)))
        out = view(buf, 1:(hd * nh * T))
        attention!(out, q, kc, vc, scratch, first_of(last), last, hd, nh, nkv, ns; last_from = DevArray(lasts), window, tokens = T, qstride)
        @test all(==(7.0f0), Array(buf)[(hd * nh * T + 1):end])
        ref = devzeros(Float32, hd * nh * T)
        for t in 0:(T - 1)
            l = Int(lasts[t + 1])
            attention!(
                view(ref, (t * hd * nh + 1):((t + 1) * hd * nh)), view(q, (t * qstride + 1):(t * qstride + hd * nh)), kc, vc, scratch,
                first_of(l), l, hd, nh, nkv, ns; window,
            )
        end
        @test Array(out) ≈ Array(ref) rtol = 1.0e-4
    end
    @test_throws "tokens need last_from" attention!(
        devzeros(Float32, 64), devzeros(Float32, 64), devzeros(Float32, 64 * 32), devzeros(Float32, 64 * 32),
        devzeros(Float32, attention_scratch_length(64, 1, 32; tokens = 2)), 0, 35, 32, 1, 1, 64; tokens = 2
    )
end

@testitem "attention tuning measures again when its candidates are more than 10x apart" begin
    using AnviLLM: consistent_times

    # A measurement that returns the given times in turn, counting its calls.
    function scripted(times...)
        calls = Ref(0)
        return () -> times[calls[] += 1], calls
    end
    describe(t) = join(t, ", ")
    what = "tuning test"

    m, calls = scripted([90.0, 1000.0], [90.0, 95.0])
    @test (@test_logs (:warn, r"more than 10x apart; measuring again") consistent_times(m, describe, what)) == ([90.0, 95.0], "90.0, 95.0")
    @test calls[] == 2

    m, calls = scripted([90.0, 730.0 * 2], [1.0, 20.0], [5.0, 60.0])
    @test_throws "tuning test found candidates more than 10x apart in 3 measurements, so the device was probably not running only these kernels; medians by total workgroups: 90.0, 1460.0; then 1.0, 20.0; then 5.0, 60.0" consistent_times(m, describe, what)
    @test calls[] == 3

    m, calls = scripted([90.0, 0.0], [90.0, 95.0])
    @test_throws "timed a non-positive duration" consistent_times(m, describe, what)
    @test calls[] == 1
end

# Attention tuning exists only in the AMDGPU extension (`tuning_identity`).
@testitem "tune_attention! measures once, persists the choice and clear_tuning! removes it" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, AMDGPU, Random
    using AnviLLM: tune_attention!, tuning_file, TUNED_GROUPS, multiprocessor_count

    old = get(ENV, "ANVILLM_TUNING_FILE", nothing)
    dir = mktempdir()
    ENV["ANVILLM_TUNING_FILE"] = joinpath(dir, "sub", "tuning.toml")
    try
        clear_tuning!()
        hd, nh, nkv, ns = 256, 8, 2, 4096
        rng = MersenneTwister(3)
        kc, vc = (DevArray(Float16.(randn(rng, Float32, hd * nkv * ns))) for _ in 1:2)
        mps = multiprocessor_count(DEV_BACKEND)
        @test !isfile(tuning_file())
        groups = tune_attention!(kc, vc, hd, nh, nkv, ns, 0)
        @test groups in 1:(32 * mps)
        @test TUNED_GROUPS[(AMDGPU.device_id(), hd, nh, nkv, ns, 0, Float16, Float16, 1)] == groups
        # One entry per number of tokens per workgroup, the one-token entry named as before.
        counts = AnviLLM.mma_token_counts(nh ÷ nkv)
        table = Base.parsed_toml(tuning_file())["attention"]
        @test length(table) == length(counts) && isone(first(counts))
        key = only(k for k in keys(table) if !occursin(" tg=", k))
        @test table[key] == groups
        @test all(tg -> count(k -> endswith(k, " tg=$tg"), keys(table)) == 1, counts[2:end])
        @test all(k -> startswith(k, AMDGPU.HIP.gcn_arch(AMDGPU.device())), keys(table))
        @test occursin("hd=256 nh=8 nkv=2 ns=4096 window=0", key)

        # attention! uses the recorded counts, for one token and for several.
        q = DevArray(randn(rng, Float32, hd * nh * 4))
        scratch = devzeros(Float32, attention_scratch_length(ns, nh, hd; tokens = 4))
        out, ref = devzeros(Float32, hd * nh), devzeros(Float32, hd * nh)
        attention!(out, q, kc, vc, scratch, 0, ns - 1, hd, nh, nkv, ns)
        attention!(ref, q, kc, vc, scratch, 0, ns - 1, hd, nh, nkv, ns; groups)
        @test Array(out) == Array(ref)
        tg = AnviLLM.mma_tokens(4, nh ÷ nkv)
        g4 = TUNED_GROUPS[(AMDGPU.device_id(), hd, nh, nkv, ns, 0, Float16, Float16, tg)]
        last_from = DevArray(Int32.((ns - 4):(ns - 1)))
        out4, ref4 = devzeros(Float32, hd * nh * 4), devzeros(Float32, hd * nh * 4)
        attention!(out4, q, kc, vc, scratch, 0, ns - 1, hd, nh, nkv, ns; last_from, tokens = 4, qstride = hd * nh)
        attention!(ref4, q, kc, vc, scratch, 0, ns - 1, hd, nh, nkv, ns; last_from, tokens = 4, qstride = hd * nh, groups = g4)
        @test Array(out4) == Array(ref4)

        # A fresh process finds the entry in the file: an entry rewritten to a value no
        # measurement would choose is returned as it stands.
        write(tuning_file(), "[attention]\n\"$key\" = 1234\n")
        empty!(TUNED_GROUPS)
        @test tune_attention!(kc, vc, hd, nh, nkv, ns, 0) == 1234

        # A sliding layer's shape is a separate entry; one chunk or fewer takes no tuning.
        @test tune_attention!(kc, vc, hd, nh, nkv, ns, 1024) in 1:(32 * mps)
        @test length(Base.parsed_toml(tuning_file())["attention"]) == 2 * length(counts)
        @test isnothing(tune_attention!(kc, vc, hd, nh, nkv, ns, 64))

        write(tuning_file(), "[attention]\n\"$key\" = \"x\"\n")
        empty!(TUNED_GROUPS)
        @test_throws "not a positive integer" tune_attention!(kc, vc, hd, nh, nkv, ns, 0)

        # Inside deferring_tuning a shape is not timed or written; it is when the call returns.
        clear_tuning!()
        r = AnviLLM.deferring_tuning() do
            @test isnothing(tune_attention!(kc, vc, hd, nh, nkv, ns, 0))
            @test isempty(TUNED_GROUPS) && !isfile(tuning_file())
            :done
        end
        @test r === :done
        @test TUNED_GROUPS[(AMDGPU.device_id(), hd, nh, nkv, ns, 0, Float16, Float16, 1)] in 1:(32 * mps)
        @test length(Base.parsed_toml(tuning_file())["attention"]) == length(counts)

        clear_tuning!()
        @test isempty(TUNED_GROUPS)
        @test !isfile(tuning_file())
    finally
        isnothing(old) ? delete!(ENV, "ANVILLM_TUNING_FILE") : (ENV["ANVILLM_TUNING_FILE"] = old)
        rm(dir; recursive = true, force = true)
    end
end

# The cache layout is the AMDGPU extension's (`cache_array`).
@testitem "cache arrays start 256 bytes past a multiple of 512 and free their allocation" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM

    for T in (Float16, Float32), len in (1, 1000, 4096), _ in 1:4
        a = AnviLLM.kv_array(DevArray, T, len)
        @test length(a) == len
        @test UInt(pointer(a)) % 512 == 256
        @test all(iszero, Array(a))
        AnviLLM.free_arrays!(a)
    end
end

@testitem "gemma-4-31B forward pass matches llama.cpp (real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge, Random

    const GEMMA = joinpath(MODELS, "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf")
    # llama.cpp's prompt ids, greedy continuation and per-position top-5 logits
    # (test/data/gemma4_31b_ref.txt, from bench/remeasure/dump_layer_outputs.cpp).
    lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "data", "gemma4_31b_ref.txt")))
    prompt_ids = parse.(Int32, split(lines[1], ','))
    greedy = parse.(Int32, split(lines[2], ','))
    top5 = [[(parse(Int, a), parse(Float32, b)) for (a, b) in (split(p, ':') for p in split(l, ','))] for l in lines[3:end]]

    f = read_gguf(GEMMA)
    tok = GGUFTokenizer(f)
    @test tokenize(tok, read(joinpath(pkgdir(AnviLLM), "bench", "remeasure", "layer_prompt.txt"), String)) == prompt_ids

    # The exact greedy continuation and its top logits come from a Float64 CPU forward pass
    # (test/data/gemma4_31b_f64_ref.txt, from bench/remeasure/gemma4_f64_reference.jl).
    exact = only(filter(l -> startswith(l, "greedy anvillm "), readlines(joinpath(@__DIR__, "data", "gemma4_31b_f64_ref.txt"))))
    steps = [split(s, ':') for s in split(exact)[3:end]]
    ref_ids = [parse(Int32, s[2]) for s in steps]
    ref_top = [parse(Float32, s[3]) for s in steps]

    m = load_model(f, DevArray)
    # The 31B alternates five sliding-window layers with one global layer: two layer kinds.
    @test length(m.kinds) == 2
    @test length(m.order) == 60

    # Tolerances on the top logit against the reference: a Float32 cache keeps the forward
    # pass within ~1e-4 of it; a Float16 cache rounds every cached key and value. Each
    # cache type runs with the junctions between blocks as persistent kernels and as
    # separate launches. One function call per state, so the previous state is unreachable
    # (and its device memory reclaimable) before the next is built.
    function check(cache, tol, persistent)
        st = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache, persistent)
        @test isnothing(st.sync) == !persistent
        worst = 0.0f0
        for (t, id) in enumerate(prompt_ids)
            lg = Array(forward!(st, m, id, t - 1))
            @test argmax(lg) - 1 == top5[t][1][1]
            worst = max(worst, maximum(abs(lg[i + 1] - v) for (i, v) in top5[t]))
        end
        # llama.cpp quantizes activations to int8 in its matmuls, so its logits differ from
        # the exact ones by its rounding, compounded over 60 layers.
        @test worst < 0.6f0           # measured 0.30
        println("$cache cache: largest top-5 logit difference from llama.cpp: ", worst)
        gen = Int32[]
        top = Float32[]
        lg = Array(st.logits)
        pos = length(prompt_ids)
        for _ in eachindex(ref_ids)
            push!(gen, Int32(argmax(lg) - 1))
            push!(top, maximum(lg))
            lg = Array(forward!(st, m, gen[end], pos))
            pos += 1
        end
        # llama.cpp's rounding flips the near tie at token 20 (top-2 margin 0.12).
        @test gen == ref_ids
        @test gen[1:19] == greedy[1:19]
        @test maximum(abs.(top .- ref_top)) < tol
        println("$cache cache, persistent = $persistent: largest top logit difference from the Float64 reference: ", maximum(abs.(top .- ref_top)))
        return nothing
    end
    check(F32Format(), 1.0f-3, false)    # measured 7.6e-6
    check(F32Format(), 1.0f-3, true)     # measured 4.0e-5
    check(F16Format(), 5.0f-2, false)    # measured 7.1e-3
    check(F16Format(), 5.0f-2, true)     # measured 6.5e-3

    # One junction (layer 1: wo, the residual step, gate/up) both ways, against the residual
    # step in Float64 on the same matvec output; then a barrier that timed out.
    function check_junction()
        s1, s2 = m.kinds[1][1]
        w = s1.block.wo
        a0 = Float32.(sin.(1:w.K))
        x0 = 20 .* Float32.(cos.(1:w.M))
        sts = [ModelState(m, DevArray; nctx = 64, persistent) for persistent in (true, false)]
        for st in sts
            copyto!(view(st.buf.att, 1:w.K), a0)
            copyto!(st.x, x0)
            AnviLLM.junction!(st, m, s1, view(st.buf.att, 1:w.K), s2)
        end
        fused, plain = sts
        @test Array(fused.o) == Array(plain.o)
        o = Float64.(Array(plain.o))
        x = (x0 .+ o ./ sqrt(sum(abs2, o) / length(o) + m.eps) .* Array(s1.post)) .* s1.scale
        h = x ./ sqrt(sum(abs2, x) / length(x) + m.eps) .* Array(only(s2.pre))
        rel(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
        for st in sts
            @test rel(Array(st.x), x) < 1.0e-6      # measured 6.7e-8
            @test rel(Array(st.h), h) < 1.0e-6      # measured 5.2e-8 (persistent), 1.1e-7
        end
        @test rel(Array(fused.buf.y)[1:s2.block.gate.M], Array(plain.buf.y)[1:s2.block.gate.M]) < 1.0e-5
        fill!(fused.sync.err, 1)
        @test_throws "gave up waiting" forward!(fused, m, 2, 0)
        @test iszero(only(Array(fused.sync.err)))
        @test !any(isnan, Array(forward!(fused, m, 2, 0)))
        return nothing
    end
    check_junction()
    # The prompt in chunks (`prefill!`): the last position's logits against `forward!` over
    # the same tokens, then the greedy continuation against the Float64 reference. Chunks of
    # 4 and 16 split the prompt differently; the measured differences were the same for both.
    function check_chunks(cache, parts, chunk, tol_fwd, tol_ref)
        st1 = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache)
        for (t, id) in enumerate(prompt_ids)
            forward!(st1, m, id, t - 1)
        end
        st2 = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache, chunk, prefill_parts = parts)
        lg = Array(prefill!(st2, m, prompt_ids))
        @test maximum(abs.(lg .- Array(st1.logits))) < tol_fwd
        gen = Int32[]
        top = Float32[]
        pos = length(prompt_ids)
        for _ in eachindex(ref_ids)
            push!(gen, Int32(argmax(lg) - 1))
            push!(top, maximum(lg))
            lg = Array(forward!(st2, m, gen[end], pos))
            pos += 1
        end
        @test gen == ref_ids
        @test maximum(abs.(top .- ref_top)) < tol_ref
        release!(st1)
        release!(st2)
        return nothing
    end
    check_chunks(F32Format(), 2, 4, 1.0e-3, 1.0e-3)       # measured 2.4e-4 and 1.4e-4
    check_chunks(F32Format(), 2, 16, 1.0e-3, 1.0e-3)
    check_chunks(F16Format(), 2, 16, 5.0e-2, 5.0e-2)      # measured 7.3e-3 and 4.5e-3
    check_chunks(F16Format(), 1, 16, 5.0e-2, 5.0e-2)      # measured 2.2e-2 from the reference
    # A prompt longer than the sliding window (1024): chunks of 512 attend through the wider
    # rings. Measured for 1300 tokens: 1.4e-2 (largest logit 22), the same top token.
    toks = Int32.(rand(MersenneTwister(5), 1000:200000, 1100))
    st1 = ModelState(m, DevArray; nctx = 1200, cache_k = F32Format(), cache_v = F32Format())
    for (t, id) in enumerate(toks)
        forward!(st1, m, id, t - 1)
    end
    st2 = ModelState(m, DevArray; nctx = 1200, cache_k = F32Format(), cache_v = F32Format(), chunk = 512, prefill_parts = 2)
    lg = Array(prefill!(st2, m, toks))
    @test maximum(abs.(lg .- Array(st1.logits))) < 5.0e-2
    @test argmax(lg) == argmax(Array(st1.logits))
    release!(st1)
    release!(st2)
    st_plain, st_chunk = ModelState(m, DevArray; nctx = 64), ModelState(m, DevArray; nctx = 64, chunk = 4)
    @test_throws "no chunk buffers" prefill!(st_plain, m, prompt_ids)
    @test_throws "outside the state's 0:63" prefill!(st_chunk, m, prompt_ids, 60)
    release!(st_plain)
    release!(st_chunk)
    # The model's device memory must be free for the next test item in this worker.
    release!(m)
end

@testitem "residual_norm!, attn_heads! and greedy! equal plain CPU versions" setup = [Dev] begin
    using AnviLLM, Random

    rng = MersenneTwister(9)
    rms(v, eps) = v ./ sqrt(sum(abs2, v) / length(v) + eps)

    for (n, weighted, scale) in ((5376, true, 0.7), (300, false, 1.0))
        x, o = randn(rng, Float32, n), randn(rng, Float32, n)
        w1, w2 = randn(rng, Float32, n), randn(rng, Float32, n)
        xd, hd = DevArray(x), devzeros(Float32, n)
        residual_norm!(xd, hd, DevArray(o), weighted ? DevArray(w1) : nothing, weighted ? DevArray(w2) : nothing, scale, 1.0f-6)
        xr = (Float64.(x) .+ rms(Float64.(o), 1.0e-6) .* (weighted ? w1 : 1)) .* scale
        @test Array(xd) ≈ xr rtol = 1.0e-5
        @test Array(hd) ≈ rms(xr, 1.0e-6) .* (weighted ? w2 : 1) rtol = 1.0e-5
    end
    @test_throws "equal lengths" residual_norm!(devzeros(Float32, 4), devzeros(Float32, 4), devzeros(Float32, 5), nothing, nothing, 1, 1.0f-6)

    hd, nh, nkv, nctx, base = 256, 4, 2, 8, 1.0e4
    for (shared_v, withf, pos) in ((false, false, 3), (true, true, 13))
        q, k, v = randn(rng, Float32, hd * nh), randn(rng, Float32, hd * nkv), randn(rng, Float32, hd * nkv)
        qw, kw, fac = randn(rng, Float32, hd), randn(rng, Float32, hd), 1.0f0 .+ rand(rng, Float32, hd ÷ 2)
        qd, kd = DevArray(q), DevArray(k)
        vd = shared_v ? kd : DevArray(v)
        kc, vc = devzeros(Float32, hd * nkv * nctx), devzeros(Float32, hd * nkv * nctx)
        attn_heads!(qd, kd, vd, kc, vc, DevArray(qw), DevArray(kw), withf ? DevArray(fac) : nothing, DevArray(Int32[pos]), base, 1.0f-6, hd, nh, nkv)
        function rope(x)
            y = copy(x)
            for i in 0:(hd ÷ 2 - 1)
                θ = pos * base^(-2i / hd) / (withf ? fac[i + 1] : 1)
                a, b = x[i + 1], x[i + hd ÷ 2 + 1]
                y[i + 1] = a * cos(θ) - b * sin(θ)
                y[i + hd ÷ 2 + 1] = a * sin(θ) + b * cos(θ)
            end
            return y
        end
        heads(a, n) = [Float64.(a[(j - 1) * hd .+ (1:hd)]) for j in 1:n]
        @test Array(qd) ≈ reduce(vcat, [rope(rms(h, 1.0e-6) .* qw) for h in heads(q, nh)]) rtol = 1.0e-5
        slot = (pos % nctx) * nkv * hd .+ (1:(nkv * hd))
        @test Array(kc)[slot] ≈ reduce(vcat, [rope(rms(h, 1.0e-6) .* kw) for h in heads(k, nkv)]) rtol = 1.0e-5
        @test Array(vc)[slot] ≈ reduce(vcat, [rms(h, 1.0e-6) for h in heads(shared_v ? k : v, nkv)]) rtol = 1.0e-5
        @test iszero(Array(kc)[setdiff(eachindex(Array(kc)), slot)])
        @test Array(kd) == k
    end

    bestv, besti = devzeros(Float32, 64), devzeros(Int32, 64)
    out = devzeros(Int32, 1)
    for n in (262144, 1000, 1)
        x = randn(rng, Float32, n)
        greedy!(out, DevArray(x), bestv, besti)
        @test Array(out)[1] == argmax(x) - 1
    end
    x = randn(rng, Float32, 5000)
    x[4321] = x[77] = 10.0f0
    greedy!(out, DevArray(x), bestv, besti)
    @test Array(out)[1] == 76
    @test_throws "no logits" greedy!(out, devzeros(Float32, 0), bestv, besti)
end

@testitem "residual_norm! with several weights, norm_add!, route_topk!, expert_slots! and moe_combine! equal plain CPU versions" setup = [Dev] begin
    using AnviLLM, Random
    using AnviLLM: norm_add!, route_topk!, ExpertSlots, expert_slots!, moe_combine!

    rng = MersenneTwister(11)
    rms(v, eps) = v ./ sqrt(sum(abs2, v) / length(v) + eps)

    n = 2816
    x, o = randn(rng, Float32, n), randn(rng, Float32, n)
    w1, wa, wb, wc = (randn(rng, Float32, n) for _ in 1:4)
    xd, hd = DevArray(x), devzeros(Float32, 3n)
    residual_norm!(xd, hd, DevArray(o), DevArray(w1), (DevArray(wa), nothing, DevArray(wc)), 0.5, 1.0f-6)
    xr = (Float64.(x) .+ rms(Float64.(o), 1.0e-6) .* w1) .* 0.5
    @test Array(xd) ≈ xr rtol = 1.0e-5
    @test Array(hd) ≈ vcat(rms(xr, 1.0e-6) .* wa, rms(xr, 1.0e-6), rms(xr, 1.0e-6) .* wc) rtol = 1.0e-5
    @test_throws "normalized copies" residual_norm!(xd, devzeros(Float32, 2n), DevArray(o), nothing, (nothing, nothing, nothing), 1, 1.0f-6)

    a, b = randn(rng, Float32, n), 3 .* randn(rng, Float32, n)
    od = devzeros(Float32, n)
    norm_add!(od, DevArray(a), DevArray(wa), DevArray(b), nothing, 1.0f-6)
    @test Array(od) ≈ rms(Float64.(a), 1.0e-6) .* wa .+ rms(Float64.(b), 1.0e-6) rtol = 1.0e-5
    # Over 5 columns, each normalized on its own.
    A, B = randn(rng, Float32, n, 5), randn(rng, Float32, n, 5)
    od = devzeros(Float32, 5n)
    norm_add!(od, DevArray(vec(A)), DevArray(wa), DevArray(vec(B)), DevArray(wb), 1.0f-6; n)
    @test reshape(Array(od), n, 5) ≈ reduce(hcat, [rms(Float64.(A[:, t]), 1.0e-6) .* wa .+ rms(Float64.(B[:, t]), 1.0e-6) .* wb for t in 1:5]) rtol = 1.0e-5
    # Branches without norms, the first scaled by sigmoid of its column's gate logit; the
    # residual step forms the same sum.
    sig(z) = 1 / (1 + exp(-z))
    g = randn(rng, Float32, 5)
    norm_add!(od, DevArray(vec(A)), NoNorm(), DevArray(vec(B)), NoNorm(), 1.0f-6; n, gate = DevArray(g))
    gated = reduce(hcat, [Float64.(A[:, t]) .* sig(g[t]) .+ B[:, t] for t in 1:5])
    @test reshape(Array(od), n, 5) ≈ gated rtol = 1.0e-6
    X = randn(rng, Float32, n, 5)
    xd, hd = DevArray(vec(X)), devzeros(Float32, 5n)
    AnviLLM.residual_norm_add!(xd, hd, DevArray(vec(A)), NoNorm(), DevArray(vec(B)), NoNorm(), NoNorm(), DevArray(wa), 1, 1.0f-6; n, gate = DevArray(g))
    @test reshape(Array(xd), n, 5) ≈ X .+ gated rtol = 1.0e-6
    @test reshape(Array(hd), n, 5) ≈ reduce(hcat, [rms(X[:, t] .+ gated[:, t], 1.0e-6) .* wa for t in 1:5]) rtol = 1.0e-5
    @test_throws "gate has 4 values for 5 columns" norm_add!(od, DevArray(vec(A)), NoNorm(), DevArray(vec(B)), NoNorm(), 1.0f-6; n, gate = devzeros(Float32, 4))

    for (E, k) in ((128, 8), (100, 3), (16, 16))
        logits = randn(rng, Float32, E)
        escale = 1.0f0 .+ rand(rng, Float32, E)
        ids, rw = devzeros(Int32, k), devzeros(Float32, k)
        route_topk!(ids, rw, DevArray(logits), DevArray(escale))
        sel = partialsortperm(logits, 1:k; rev = true)
        @test Array(ids) == sel .- 1
        p = exp.(Float64.(logits) .- maximum(logits))
        @test Array(rw) ≈ p[sel] ./ sum(p[sel]) .* escale[sel] rtol = 1.0e-5
    end
    @test_throws "cannot select" route_topk!(devzeros(Int32, 9), devzeros(Float32, 9), devzeros(Float32, 8), nothing)
    # A chunk's tokens: routed column by column, then grouped by expert. Every token picks
    # expert 5, whose 300 slots need several tiles.
    E, k, T = 128, 8, 300
    logits = randn(rng, Float32, E * T)
    logits[(0:(T - 1)) .* E .+ 6] .+= 10
    ids, rw = devzeros(Int32, k * T), devzeros(Float32, k * T)
    route_topk!(ids, rw, DevArray(logits), nothing; n = E)
    idh = reshape(Array(ids), k, T)
    @test all(t -> idh[:, t + 1] == partialsortperm(logits[t * E .+ (1:E)], 1:k; rev = true) .- 1, 0:(T - 1))
    s = expert_slots!(ExpertSlots(DevArray, E, k, 512), ids, E, k, T)
    @test s.n == k * T
    tok, slot, tiles = Array(s.tok)[1:(k * T)], Array(s.slot)[1:(k * T)], Array(s.tiles)
    src = invperm(slot .+ 1) .- 1      # the assignment in each slot
    @test tok == src .÷ k
    @test issorted(collect(zip(Array(ids)[src .+ 1], src)))   # by expert, then token
    runs = [(Int(tiles[3j + 2]), Int(tiles[3j + 3]), Int(tiles[3j + 4])) for j in 0:(tiles[1] - 1)]
    @test all(((e, a, b),) -> 0 < b - a <= s.tn && all(==(e), Array(ids)[src[(a + 1):b] .+ 1]), runs)
    @test sum(((e, a, b),) -> b - a, runs) == k * T
    @test tiles[1] > count(>(0), [count(==(e), idh) for e in 0:(E - 1)])
    @test_throws "do not fit" expert_slots!(s, ids, E, k, 513)
    # Slots, assignments' slots and tiles against a host grouping, for expert counts that are
    # not a power of two or that exceed a workgroup's 256 lanes, and for batches of assignments
    # that do not fill the last workgroup.
    for (E, k, T) in ((100, 3, 70), (256, 8, 512), (300, 5, 201), (16, 16, 33))
        idh = reduce(vcat, [sortperm(rand(rng, E))[1:k] .- 1 for _ in 1:T])
        n = k * T
        s = expert_slots!(ExpertSlots(DevArray, E, k, T), DevArray(Int32.(idh)), E, k, T)
        src = sortperm(collect(zip(idh, 0:(n - 1))))
        @test Array(s.tok)[1:n] == (src .- 1) .÷ k
        @test Array(s.slot)[1:n] == invperm(src) .- 1
        counts = [count(==(e), idh) for e in 0:(E - 1)]
        starts = cumsum(counts) .- counts
        host_tiles = [(e, f + q * s.tn, min(f + (q + 1) * s.tn, f + c)) for (e, (f, c)) in enumerate(zip(starts, counts)) for q in 0:(cld(c, s.tn) - 1)]
        tl = Array(s.tiles)
        @test tl[1] == length(host_tiles)
        @test [(Int(tl[3j + 2]) + 1, Int(tl[3j + 3]), Int(tl[3j + 4])) for j in 0:(tl[1] - 1)] == host_tiles
    end
    N = 40
    ys = randn(rng, Float32, N * k * T)
    out = devzeros(Float32, N * T)
    moe_combine!(out, DevArray(ys), rw, s, N)
    rwh = Array(rw)
    @test Array(out) ≈ reduce(vcat, [sum(rwh[a + 1] .* ys[slot[a + 1] * N .+ (1:N)] for a in (t * k):(t * k + k - 1)) for t in 0:(T - 1)]) rtol = 1.0e-5
end

@testitem "gemma-4-26B-A4B forward pass matches the Float64 reference (real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge

    const GEMMA = joinpath(MODELS, "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
    # llama.cpp's prompt ids and per-position top-5 logits (test/data/gemma4_26b_ref.txt).
    lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "data", "gemma4_26b_ref.txt")))
    prompt_ids = parse.(Int32, split(lines[1], ','))
    top5 = [[(parse(Int, a), parse(Float32, b)) for (a, b) in (split(p, ':') for p in split(l, ','))] for l in lines[3:end]]
    # The exact greedy continuation and its top logits, from a Float64 CPU forward pass
    # (test/data/gemma4_26b_f64_ref.txt, from bench/remeasure/gemma4_f64_reference.jl 26b).
    exact = only(filter(l -> startswith(l, "greedy anvillm "), readlines(joinpath(@__DIR__, "data", "gemma4_26b_f64_ref.txt"))))
    steps = [split(s, ':') for s in split(exact)[3:end]]
    ref_ids = [parse(Int32, s[2]) for s in steps]
    ref_top = [parse(Float32, s[3]) for s in steps]

    f = read_gguf(GEMMA)
    @test tokenize(GGUFTokenizer(f), read(joinpath(pkgdir(AnviLLM), "bench", "remeasure", "layer_prompt.txt"), String)) == prompt_ids
    m = load_model(f, DevArray)
    # Five sliding-window layers to one global layer, every feed-forward sublayer the dense
    # block and the experts side by side.
    @test length(m.kinds) == 2
    @test length(m.order) == 30
    @test all(k -> all(l -> l[2].block isa Parallel, k), m.kinds)

    function check(cache, tol, persistent)
        st = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache, persistent)
        worst = 0.0f0
        for (t, id) in enumerate(prompt_ids)
            lg = Array(forward!(st, m, id, t - 1))
            worst = max(worst, maximum(abs(lg[i + 1] - v) for (i, v) in top5[t]))
        end
        # llama.cpp's int8 activations move its logits, and through near ties in the router
        # its choice of experts; it leaves the exact greedy path at the third token.
        @test worst < 1.5f0             # measured 1.02
        gen = Int32[]
        top = Float32[]
        lg = Array(st.logits)
        pos = length(prompt_ids)
        for _ in eachindex(ref_ids)
            push!(gen, Int32(argmax(lg) - 1))
            push!(top, maximum(lg))
            lg = Array(forward!(st, m, gen[end], pos))
            pos += 1
        end
        @test gen == ref_ids
        @test maximum(abs.(top .- ref_top)) < tol
        println("26B, $cache cache, persistent = $persistent: largest top logit difference from the Float64 reference: ", maximum(abs.(top .- ref_top)))
        return nothing
    end
    # The persistent junction needs device-scope atomics, which not every backend has.
    check(F32Format(), 1.0f-3, false)    # measured 5.7e-6
    AnviLLM.has_grid_sync(DEV_BACKEND) && check(F32Format(), 1.0f-3, true)     # measured 9.5e-6
    check(F16Format(), 0.1f0, false)     # measured 0.053
    AnviLLM.has_grid_sync(DEV_BACKEND) && check(F16Format(), 0.1f0, true)      # measured 0.026
    # The prompt in chunks (`prefill!`, the experts grouped by expert): the last position's
    # logits against `forward!`, then the greedy continuation against the Float64 reference.
    # With one part the dense products' rounding changes some tokens' choice of experts.
    st1 = ModelState(m, DevArray; nctx = 64, cache_k = F32Format(), cache_v = F32Format())
    for (t, id) in enumerate(prompt_ids)
        forward!(st1, m, id, t - 1)
    end
    lf = Array(st1.logits)
    release!(st1)
    function check_chunks(cache, parts, chunk, tol_fwd, tol_ref)
        st = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache, chunk, prefill_parts = parts)
        lg = Array(prefill!(st, m, prompt_ids))
        @test maximum(abs.(lg .- lf)) < tol_fwd
        gen = Int32[]
        top = Float32[]
        pos = length(prompt_ids)
        for _ in eachindex(ref_ids)
            push!(gen, Int32(argmax(lg) - 1))
            push!(top, maximum(lg))
            lg = Array(forward!(st, m, gen[end], pos))
            pos += 1
        end
        @test gen == ref_ids
        @test maximum(abs.(top .- ref_top)) < tol_ref
        release!(st)
        return nothing
    end
    check_chunks(F32Format(), 2, 4, 1.0e-3, 1.0e-3)       # measured 9.7e-5 and 1.9e-5
    check_chunks(F32Format(), 2, 16, 1.0e-3, 1.0e-3)
    check_chunks(F16Format(), 2, 16, 5.0e-2, 0.1)         # measured 5.2e-3 and 0.034
    check_chunks(F16Format(), 1, 16, 0.2, 0.75)           # measured 0.049 and 0.37
    # Recorded steps against direct launches, the same logits at every position through
    # attention's first three 64-position chunks: one chunk, then two (other kernels, so
    # a new graph), then three (the same graph updated). Recorded steps need
    # `has_graphs`.
    if AnviLLM.has_graphs(DEV_BACKEND)
        sg, sd = (ModelState(m, DevArray; nctx = 256, graphs) for graphs in (true, false))
        @test !isnothing(sg.graphs) && isnothing(sd.graphs)
        differ = 0
        for p in 0:199
            if p < length(prompt_ids)
                forward!(sg, m, prompt_ids[p + 1], p)
                forward!(sd, m, prompt_ids[p + 1], p)
            else
                greedy!(sd)
                copyto!(sg.row, sd.row)
                forward!(sg, m, p)
                forward!(sd, m, p)
            end
            global differ += Array(sg.logits) != Array(sd.logits)
        end
        @test iszero(differ)
        @test_throws "graphs = true needs persistent = false" ModelState(m, DevArray; nctx = 64, persistent = true, graphs = true)
        release!(sg)
        release!(sd)
    end
    # The model's device memory must be free for the next test item in this worker.
    release!(m)
end

@testitem "conv_step!, l2norm!, delta_step!, gated rmsnorm!, partial rotation and NoNorm equal plain CPU versions" setup = [Dev] begin
    using AnviLLM, Random
    using AnviLLM: conv_step!, l2norm!, delta_step!, silu, NoNorm

    rng = MersenneTwister(13)
    sig(x) = 1 / (1 + exp(-x))
    sp(x) = x > 20 ? x : log1p(exp(x))

    # Causal convolution of width 4 over 3 positions, from a zero state.
    C, kw = 300, 4
    w = randn(rng, Float32, kw * C)
    xs = [randn(rng, Float32, C) for _ in 1:3]
    state, y = devzeros(Float32, (kw - 1) * C), devzeros(Float32, C)
    hist = [zeros(C) for _ in 1:(kw - 1)]
    for x in xs
        conv_step!(y, DevArray(x), state, DevArray(w), kw, silu)
        inputs = [hist; [Float64.(x)]]
        ref = [sum(w[(c - 1) * kw + j] * inputs[j][c] for j in 1:kw) for c in 1:C]
        @test Array(y) ≈ ref .* sig.(ref) rtol = 1.0e-5
        popfirst!(hist)
        push!(hist, Float64.(x))
    end
    @test Array(state) ≈ reduce(vcat, hist) rtol = 1.0e-6

    v = randn(rng, Float32, 4 * 128)
    vd = DevArray(v)
    l2norm!(vd, vd, 1.0f-6, 128)
    @test Array(vd) ≈ reduce(vcat, [v[g] ./ sqrt(sum(abs2, v[g])) for g in ((i - 1) * 128 .+ (1:128) for i in 1:4)]) rtol = 1.0e-5

    # Two steps of the gated delta rule with 2 key heads shared by 6 value heads.
    nk, nv, dk, dv = 2, 6, 64, 32
    S = randn(rng, Float32, nv * dk * dv) .* 0.1f0
    Sd = DevArray(S)
    Sref = [Float64.(permutedims(reshape(S[h * dk * dv .+ (1:(dk * dv))], dv, dk))) for h in 0:(nv - 1)]   # Sref[h][i, j]
    for _ in 1:2
        q, k = randn(rng, Float32, nk * dk), randn(rng, Float32, nk * dk)
        vv = randn(rng, Float32, nv * dv)
        al, be, dt, a = randn(rng, Float32, nv), randn(rng, Float32, nv), randn(rng, Float32, nv), -rand(rng, Float32, nv)
        o = devzeros(Float32, nv * dv)
        delta_step!(o, Sd, DevArray(q), DevArray(k), DevArray(vv), DevArray(al), DevArray(be), DevArray(dt), DevArray(a), nk, nv, dk, dv)
        oref = Float64[]
        for h in 0:(nv - 1)
            kh, qh = k[(h % nk) * dk .+ (1:dk)], q[(h % nk) * dk .+ (1:dk)]
            M = Sref[h + 1] .* exp(sp(al[h + 1] + dt[h + 1]) * a[h + 1])
            d = (vv[h * dv .+ (1:dv)] .- M' * kh) .* sig(be[h + 1])
            Sref[h + 1] = M .+ kh * d'
            append!(oref, Sref[h + 1]' * qh ./ sqrt(dk))
        end
        @test Array(o) ≈ oref rtol = 1.0e-5
    end
    @test Array(Sd) ≈ reduce(vcat, [vec(permutedims(M)) for M in Sref]) rtol = 1.0e-5
    @test_throws "do not share" delta_step!(devzeros(Float32, 5 * 32), Sd, devzeros(Float32, 2 * 64), devzeros(Float32, 2 * 64), devzeros(Float32, 5 * 32), (devzeros(Float32, 5) for _ in 1:4)..., 2, 5, 64, 32)

    # Per-head RMS norm times a weight, times silu of a gate.
    x, g, wn = randn(rng, Float32, 3 * 128), randn(rng, Float32, 3 * 128), randn(rng, Float32, 128)
    yd = devzeros(Float32, 3 * 128)
    rmsnorm!(yd, DevArray(x), DevArray(wn), 1.0f-6, 128; gate = DevArray(g), act = silu)
    rms(u) = u ./ sqrt(sum(abs2, u) / length(u) + 1.0e-6)
    @test Array(yd) ≈ reduce(vcat, [rms(Float64.(x[r])) .* wn .* (g[r] .* sig.(g[r])) for r in ((i - 1) * 128 .+ (1:128) for i in 1:3)]) rtol = 1.0e-5
    # The gate read from columns of 400 values, 3 groups per column from value 7 on: the
    # same as the contiguous gate holding those values.
    x6, zc = randn(rng, Float32, 6 * 128), randn(rng, Float32, 2 * 400)
    gcont = reduce(vcat, [zc[(g ÷ 3) * 400 + 7 + (g % 3) * 128 .+ (1:128)] for g in 0:5])
    y1, y2 = devzeros(Float32, 6 * 128), devzeros(Float32, 6 * 128)
    rmsnorm!(y1, DevArray(x6), DevArray(wn), 1.0f-6, 128; gate = DevArray(gcont), act = silu)
    rmsnorm!(y2, DevArray(x6), DevArray(wn), 1.0f-6, 128; gate = DevArray(zc), act = silu, gate_cols = (400, 7, 3))
    @test Array(y1) == Array(y2)
    @test_throws "does not fit" rmsnorm!(y2, DevArray(x6), nothing, 1.0f-6, 128; gate = DevArray(zc), gate_cols = (400, 7, 4))

    # Rotation of the first 64 of 256 values, unnormalized values, a query scale.
    hd, nh, nkv, rot, base, pos = 256, 2, 1, 64, 1.0e7, 9
    q, k, vv = randn(rng, Float32, hd * nh), randn(rng, Float32, hd * nkv), randn(rng, Float32, hd * nkv)
    qw, kwt = randn(rng, Float32, hd), randn(rng, Float32, hd)
    qd = DevArray(q)
    kc, vc = devzeros(Float32, hd * nkv * 16), devzeros(Float32, hd * nkv * 16)
    attn_heads!(qd, DevArray(k), DevArray(vv), kc, vc, DevArray(qw), DevArray(kwt), nothing, DevArray(Int32[pos]), base, 1.0f-6, hd, nh, nkv; rot, vnorm = false, qscale = 0.0625)
    function rope(u)
        z = copy(u)
        for i in 0:(rot ÷ 2 - 1)
            θ = pos * base^(-2i / rot)
            z[i + 1] = u[i + 1] * cos(θ) - u[i + rot ÷ 2 + 1] * sin(θ)
            z[i + rot ÷ 2 + 1] = u[i + 1] * sin(θ) + u[i + rot ÷ 2 + 1] * cos(θ)
        end
        return z
    end
    @test Array(qd) ≈ reduce(vcat, [rope(rms(Float64.(q[(h - 1) * hd .+ (1:hd)])) .* qw) .* 0.0625 for h in 1:nh]) rtol = 1.0e-5
    slot = pos % 16 * hd .+ (1:hd)
    @test Array(kc)[slot] ≈ rope(rms(Float64.(k)) .* kwt) rtol = 1.0e-5
    @test Array(vc)[slot] == vv

    # The residual step without a norm on the sublayer output.
    n = 5120
    xr, o, w2 = randn(rng, Float32, n), randn(rng, Float32, n), randn(rng, Float32, n)
    xd, hdv = DevArray(xr), devzeros(Float32, n)
    residual_norm!(xd, hdv, DevArray(o), NoNorm(), DevArray(w2), 1, 1.0f-6)
    @test Array(xd) ≈ xr .+ o rtol = 1.0e-6
    @test Array(hdv) ≈ rms(Float64.(xr .+ o)) .* w2 rtol = 1.0e-5
end

@testitem "conv_chunk! and delta_chunk! equal conv_step! and delta_step! position by position" setup = [Dev] begin
    using AnviLLM, Random
    using AnviLLM: conv_step!, conv_chunk!, delta_step!, delta_chunk!, silu

    rng = MersenneTwister(29)
    # Positions in columns of `ld` values (the projections' layout): `C` convolution
    # channels, then per value head an alpha and a beta.
    C, kw, nqk, ld = 300, 4, 100, 320
    w = DevArray(randn(rng, Float32, kw * C))
    s0 = randn(rng, Float32, (kw - 1) * C)
    for T in (2, 37)
        x = DevArray(randn(rng, Float32, ld * T))
        sa, qa, va = DevArray(s0), devzeros(Float32, nqk * T), devzeros(Float32, (C - nqk) * T)
        conv_chunk!(qa, va, x, sa, w, kw, silu, T; ldx = ld, nqk)
        sb, out = DevArray(s0), devzeros(Float32, C)
        ref = Float32[]
        for t in 0:(T - 1)
            conv_step!(out, view(x, (t * ld + 1):(t * ld + C)), sb, w, kw, silu)
            append!(ref, Array(out))
        end
        ref = reshape(ref, C, T)
        @test Array(qa) == vec(ref[1:nqk, :])
        @test Array(va) == vec(ref[(nqk + 1):C, :])
        @test Array(sa) == Array(sb)
    end

    # A trail's slot `j` holds the state after the first `j` positions; slots past the
    # chunk are left alone.
    for T in (2, 37)
        x = DevArray(randn(rng, Float32, ld * T))
        nslots = 4
        trail = devfill(7.0f0, nslots * length(s0))
        conv_chunk!(devzeros(Float32, nqk * T), devzeros(Float32, (C - nqk) * T), x, DevArray(s0), w, kw, silu, T; ldx = ld, nqk, trail)
        host = Array(trail)
        for j in 0:(nslots - 1)
            sj = DevArray(s0)
            0 < j < T && conv_chunk!(devzeros(Float32, nqk * j), devzeros(Float32, (C - nqk) * j), x, sj, w, kw, silu, j; ldx = ld, nqk)
            slot = host[(j * length(s0) + 1):((j + 1) * length(s0))]
            @test slot == (j < T ? Array(sj) : fill(7.0f0, length(s0)))
        end
    end

    # 37 positions, 2 key heads shared by 6 value heads.
    nk, nv, dk, dv, T = 2, 6, 128, 32, 37
    nq, nvd = nk * dk, nv * dv
    st0 = randn(rng, Float32, nv * dk * dv) .* 0.1f0
    qk = randn(rng, Float32, 2nq * T) .* 0.1f0
    v = randn(rng, Float32, nvd * T)
    ldy, ao, bo = 20, 3, 10
    y = randn(rng, Float32, ldy * T)
    dt, a = DevArray(randn(rng, Float32, nv)), DevArray(-rand(rng, Float32, nv))
    sa, oa = DevArray(st0), devzeros(Float32, nvd * T)
    delta_chunk!(oa, sa, DevArray(qk), DevArray(v), DevArray(y), T, ldy, ao, bo, dt, a, nk, nv, dk, dv)
    sb, ob = DevArray(st0), devzeros(Float32, nvd)
    ref = Float32[]
    for t in 0:(T - 1)
        yt(off) = DevArray(y[(t * ldy + off + 1):(t * ldy + off + nv)])
        delta_step!(
            ob, sb, DevArray(qk[(2t * nq + 1):((2t + 1) * nq)]), DevArray(qk[((2t + 1) * nq + 1):((2t + 2) * nq)]),
            DevArray(v[(t * nvd + 1):((t + 1) * nvd)]), yt(ao), yt(bo), dt, a, nk, nv, dk, dv,
        )
        append!(ref, Array(ob))
    end
    @test Array(oa) ≈ ref rtol = 1.0e-5
    @test Array(sa) ≈ Array(sb) rtol = 1.0e-5
    nslots = 4
    trail = devfill(7.0f0, nslots * length(st0))
    delta_chunk!(devzeros(Float32, nvd * T), DevArray(st0), DevArray(qk), DevArray(v), DevArray(y), T, ldy, ao, bo, dt, a, nk, nv, dk, dv; trail)
    host = Array(trail)
    for j in 0:(nslots - 1)
        sj = DevArray(st0)
        j > 0 && delta_chunk!(
            devzeros(Float32, nvd * j), sj, DevArray(qk[1:(2nq * j)]), DevArray(v[1:(nvd * j)]), DevArray(y[1:(ldy * j)]), j, ldy, ao, bo, dt, a, nk, nv, dk, dv
        )
        @test host[(j * length(st0) + 1):((j + 1) * length(st0))] == Array(sj)
    end
    @test_throws "too short" delta_chunk!(oa, sa, DevArray(qk), DevArray(v), DevArray(y), T + 1, ldy, ao, bo, dt, a, nk, nv, dk, dv)
    @test_throws "gates has" delta_chunk!(oa, sa, DevArray(qk), DevArray(v), DevArray(y), T, ldy, ao, bo, dt, a, nk, nv, dk, dv; gates = devzeros(Float32, 2nv * T - 1))
    gates = devzeros(Float32, 2nv * T)
    sg = DevArray(st0)
    delta_chunk!(devzeros(Float32, nvd * T), sg, DevArray(qk), DevArray(v), DevArray(y), T, ldy, ao, bo, dt, a, nk, nv, dk, dv; gates)
    @test Array(sg) == Array(sa)
end
# The reference data is for ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf; the item is skipped when that
# file is not in ANVILLM_TEST_MODELS.
@testitem "qwen35 (Qwen3.8-27B) forward pass matches llama.cpp and the Float64 reference (real GGUF)" tags = [:real_model] setup = [Dev] skip = !isfile(joinpath(get(ENV, "ANVILLM_TEST_MODELS", "/home/el_oso/Documents/claude/ornith15/models"), "ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf")) begin
    using AnviLLM, GGUFForge

    const QWEN = joinpath(MODELS, "ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf")
    # llama.cpp's prompt ids, greedy continuation and per-position top-5 logits
    # (test/data/qwen35_27b_ref.txt).
    lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "data", "qwen35_27b_ref.txt")))
    prompt_ids = parse.(Int32, split(lines[1], ','))
    greedy = parse.(Int32, split(lines[2], ','))
    top5 = [[(parse(Int, a), parse(Float32, b)) for (a, b) in (split(p, ':') for p in split(l, ','))] for l in lines[3:end]]
    # The exact greedy continuation and its top logits, from a Float64 CPU forward pass
    # (test/data/qwen35_27b_f64_ref.txt, from bench/remeasure/qwen35_f64_reference.jl).
    exact = only(filter(l -> startswith(l, "greedy anvillm "), readlines(joinpath(@__DIR__, "data", "qwen35_27b_f64_ref.txt"))))
    steps = [split(s, ':') for s in split(exact)[3:end]]
    ref_ids = [parse(Int32, s[2]) for s in steps]
    ref_top = [parse(Float32, s[3]) for s in steps]

    f = read_gguf(QWEN)
    @test tokenize(GGUFTokenizer(f), read(joinpath(pkgdir(AnviLLM), "bench", "remeasure", "layer_prompt.txt"), String)) == prompt_ids
    m = load_model(f, DevArray)
    # 64 layers (the next-token-prediction block is not part of the pass): every fourth
    # full attention, the others gated delta nets.
    @test length(m.order) == 64
    blocks = [first(m.kinds[k][j]).block for (k, j) in m.order]
    @test all(i -> (blocks[i] isa Attention) == iszero(i % 4), eachindex(blocks))
    @test count(b -> b isa GatedDeltaNet, blocks) == 48

    function check(cache, tol, persistent)
        st = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache, persistent)
        worst = 0.0f0
        for (t, id) in enumerate(prompt_ids)
            lg = Array(forward!(st, m, id, t - 1))
            @test argmax(lg) - 1 == top5[t][1][1]
            worst = max(worst, maximum(abs(lg[i + 1] - v) for (i, v) in top5[t]))
        end
        gen = Int32[]
        top = Float32[]
        lg = Array(st.logits)
        pos = length(prompt_ids)
        for _ in eachindex(ref_ids)
            push!(gen, Int32(argmax(lg) - 1))
            push!(top, maximum(lg))
            lg = Array(forward!(st, m, gen[end], pos))
            pos += 1
        end
        # Here llama.cpp's greedy tokens are the exact ones too.
        @test gen == ref_ids == greedy
        @test maximum(abs.(top .- ref_top)) < tol
        println(
            "qwen35, $cache cache, persistent = $persistent: largest top-5 logit difference from llama.cpp: ", worst,
            "; largest top logit difference from the Float64 reference: ", maximum(abs.(top .- ref_top))
        )
        return worst
    end
    # The persistent junction needs device-scope atomics, which not every backend has.
    persistents = AnviLLM.has_grid_sync(DEV_BACKEND) ? (false, true) : (false,)
    worst = [check(kv, tol, p) for (kv, tol) in ((Float32, 1.0f-3), (Float16, 0.1f0)) for p in persistents]
    # llama.cpp's int8 activations move its logits (a gated attention layer, given llama.cpp's
    # own input, is 2.4% from a Float64 computation for llama.cpp and 3e-7 for AnviLLM).
    @test maximum(worst) < 0.3f0     # measured 0.118
    # The prompt in chunks (`prefill!`, the delta nets token by token within a chunk): the
    # last position's logits against `forward!`, then the greedy continuation against the
    # Float64 reference. Chunks of 4 and 16 split the prompt differently.
    st1 = ModelState(m, DevArray; nctx = 64, cache_k = F32Format(), cache_v = F32Format())
    for (t, id) in enumerate(prompt_ids)
        forward!(st1, m, id, t - 1)
    end
    lf = Array(st1.logits)
    release!(st1)
    function check_chunks(cache, parts, chunk, tol_fwd, tol_ref)
        st = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache, chunk, prefill_parts = parts)
        lg = Array(prefill!(st, m, prompt_ids))
        dfwd = maximum(abs.(lg .- lf))
        @test dfwd < tol_fwd
        gen = Int32[]
        top = Float32[]
        pos = length(prompt_ids)
        for _ in eachindex(ref_ids)
            push!(gen, Int32(argmax(lg) - 1))
            push!(top, maximum(lg))
            lg = Array(forward!(st, m, gen[end], pos))
            pos += 1
        end
        @test gen == ref_ids
        @test maximum(abs.(top .- ref_top)) < tol_ref
        release!(st)
        return nothing
    end
    check_chunks(F32Format(), 2, 4, 1.0e-3, 1.0e-3)       # measured 1.2e-4 and 4.4e-5
    check_chunks(F32Format(), 2, 16, 1.0e-3, 1.0e-3)
    check_chunks(F16Format(), 2, 16, 1.0e-2, 1.0e-2)      # measured 6.7e-4 and 6.3e-4
    check_chunks(F16Format(), 1, 16, 5.0e-2, 5.0e-2)      # measured 4.1e-3 and 1.4e-3
    # A state reused after `reset!` gives a fresh state's logits.
    st = ModelState(m, DevArray; nctx = 64, cache_k = F32Format(), cache_v = F32Format())
    other = Int32[9, 2001, 377, 12, 4096]
    for (t, id) in enumerate(other)
        forward!(st, m, id, t - 1)
    end
    reset!(st)
    for (t, id) in enumerate(prompt_ids)
        forward!(st, m, id, t - 1)
    end
    @test Array(st.logits) == lf
    release!(st)
    # The model's device memory must be free for the next test item in this worker.
    release!(m)
end

# A mixed-precision file: 851 tensors in 11 types (IQ3_S, IQ4_XS, IQ3_XXS, IQ2_S, IQ2_XS,
# IQ2_XXS, IQ1_M, Q2_K, Q4_K, BF16, F32). The item is skipped when the file is not in
# ANVILLM_TEST_MODELS.
@testitem "qwen35 mixed IQ formats (Swift-1.5-Qwen3.8-27B IQ3_S) forward pass matches llama.cpp (real GGUF)" tags = [:real_model] setup = [Dev] skip = !isfile(joinpath(get(ENV, "ANVILLM_TEST_MODELS", "/home/el_oso/Documents/claude/ornith15/models"), "ukisai", "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf")) begin
    using AnviLLM, GGUFForge

    const SWIFT = joinpath(MODELS, "ukisai", "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf")
    # llama.cpp's prompt ids, greedy continuation and per-position top-5 logits
    # (test/data/swift_iq3s_ref.txt).
    lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "data", "swift_iq3s_ref.txt")))
    prompt_ids = parse.(Int32, split(lines[1], ','))
    greedy = parse.(Int32, split(lines[2], ','))
    top5 = [[(parse(Int, a), parse(Float32, b)) for (a, b) in (split(p, ':') for p in split(l, ','))] for l in lines[3:end]]

    f = read_gguf(SWIFT)
    @test length(unique(GGUFForge.tensor_meta(f, n).dtype for n in GGUFForge.tensor_names(f))) == 11
    @test tokenize(GGUFTokenizer(f), read(joinpath(pkgdir(AnviLLM), "bench", "remeasure", "layer_prompt.txt"), String)) == prompt_ids
    m = load_model(f, DevArray)
    st = ModelState(m, DevArray; nctx = 64, cache_k = F32Format(), cache_v = F32Format())
    # The largest top-5 logit difference over the prompt, then the greedy continuation.
    function run_prompt(st)
        worst = 0.0f0
        for (t, id) in enumerate(prompt_ids)
            lg = Array(forward!(st, m, id, t - 1))
            @test argmax(lg) - 1 == top5[t][1][1]
            worst = max(worst, maximum(abs(lg[i + 1] - v) for (i, v) in top5[t]))
        end
        gen = Int32[]
        lg = Array(st.logits)
        pos = length(prompt_ids)
        for _ in eachindex(greedy)
            push!(gen, Int32(argmax(lg) - 1))
            lg = Array(forward!(st, m, gen[end], pos))
            pos += 1
        end
        return worst, gen
    end
    worst, gen = run_prompt(st)
    println("Swift IQ3_S: largest top-5 logit difference from llama.cpp: ", worst, "; greedy tokens agreeing with llama.cpp: ", count(gen .== greedy), " of ", length(greedy))
    # llama.cpp's int8 activations move its logits, as for the other qwen35 files (measured
    # 0.118 there); low-bit weights do not change that.
    @test worst < 0.3f0
    # The greedy continuations can part where two logits are close; the first tokens agree.
    @test gen[1:8] == greedy[1:8]
    release!(st)
    release!(m)
end

@testitem "qwen35moe (Ornith-1.5-35B) forward pass matches llama.cpp and the Float64 reference (real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge

    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")
    # llama.cpp's (Vulkan) prompt ids, greedy continuation and per-position top-5 logits
    # (test/data/qwen35moe_35b_ref.txt).
    lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "data", "qwen35moe_35b_ref.txt")))
    prompt_ids = parse.(Int32, split(lines[1], ','))
    greedy = parse.(Int32, split(lines[2], ','))
    top5 = [[(parse(Int, a), parse(Float32, b)) for (a, b) in (split(p, ':') for p in split(l, ','))] for l in lines[3:end]]
    # The exact greedy continuation and its top logits, from a Float64 CPU forward pass
    # (test/data/qwen35moe_35b_f64_ref.txt, from bench/remeasure/qwen35_f64_reference.jl 35b).
    exact = only(filter(l -> startswith(l, "greedy anvillm "), readlines(joinpath(@__DIR__, "data", "qwen35moe_35b_f64_ref.txt"))))
    steps = [split(s, ':') for s in split(exact)[3:end]]
    ref_ids = [parse(Int32, s[2]) for s in steps]
    ref_top = [parse(Float32, s[3]) for s in steps]

    f = read_gguf(ORNITH)
    @test tokenize(GGUFTokenizer(f), read(joinpath(pkgdir(AnviLLM), "bench", "remeasure", "layer_prompt.txt"), String)) == prompt_ids
    m = load_model(f, DevArray)
    # 40 layers (the next-token-prediction block is not part of the pass): every fourth full
    # attention, the others gated delta nets; every feed-forward sublayer the experts beside
    # the gated shared expert.
    @test length(m.order) == 40
    layers = [m.kinds[k][j] for (k, j) in m.order]
    @test all(i -> (layers[i][1].block isa Attention) == iszero(i % 4), eachindex(layers))
    @test all(l -> l[2].block isa Parallel && l[2].block.b isa MoE && !isnothing(l[2].block.gate), layers)

    function check(cache, tol, persistent)
        st = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache, persistent)
        worst = 0.0f0
        for (t, id) in enumerate(prompt_ids)
            lg = Array(forward!(st, m, id, t - 1))
            @test argmax(lg) - 1 == top5[t][1][1]
            worst = max(worst, maximum(abs(lg[i + 1] - v) for (i, v) in top5[t]))
        end
        gen = Int32[]
        top = Float32[]
        lg = Array(st.logits)
        pos = length(prompt_ids)
        for _ in eachindex(ref_ids)
            push!(gen, Int32(argmax(lg) - 1))
            push!(top, maximum(lg))
            lg = Array(forward!(st, m, gen[end], pos))
            pos += 1
        end
        # llama.cpp's Vulkan greedy tokens are the exact ones too; at the sixth the top two
        # logits are 0.013 apart.
        @test gen == ref_ids == greedy[eachindex(ref_ids)]
        @test maximum(abs.(top .- ref_top)) < tol
        release!(st)
        return worst
    end
    worst = [check(F32Format(), 1.0f-3, false), check(F32Format(), 1.0f-3, true), check(F16Format(), 1.0f-2, false), check(F16Format(), 1.0f-2, true)]
    # measured 5.7e-6, 7.6e-6, 1.3e-3, 1.4e-3 from the Float64 reference. llama.cpp's
    # layers, given its own inputs, are 0.4-1% from Float64 computations (AnviLLM's 1.3e-6).
    @test maximum(worst) < 1.5f0     # measured 1.12
    # The prompt in chunks: the last position's logits against `forward!`, then the greedy
    # continuation against the Float64 reference.
    st1 = ModelState(m, DevArray; nctx = 64, cache_k = F32Format(), cache_v = F32Format())
    for (t, id) in enumerate(prompt_ids)
        forward!(st1, m, id, t - 1)
    end
    lf = Array(st1.logits)
    release!(st1)
    function check_chunks(cache, parts, chunk, tol_fwd, tol_ref)
        st = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache, chunk, prefill_parts = parts)
        lg = Array(prefill!(st, m, prompt_ids))
        @test maximum(abs.(lg .- lf)) < tol_fwd
        gen = Int32[]
        top = Float32[]
        pos = length(prompt_ids)
        for _ in eachindex(ref_ids)
            push!(gen, Int32(argmax(lg) - 1))
            push!(top, maximum(lg))
            lg = Array(forward!(st, m, gen[end], pos))
            pos += 1
        end
        @test gen == ref_ids
        @test maximum(abs.(top .- ref_top)) < tol_ref
        release!(st)
        return nothing
    end
    check_chunks(F32Format(), 2, 4, 1.0e-3, 1.0e-3)       # measured 9.5e-6 and 5.7e-6
    check_chunks(F32Format(), 2, 16, 1.0e-3, 1.0e-3)      # measured 1.0e-4 and 2.1e-5
    check_chunks(F16Format(), 2, 16, 1.0e-2, 1.0e-2)      # measured 1.7e-3 and 1.5e-3
    check_chunks(F16Format(), 1, 16, 0.3, 0.6)            # measured 0.10 and 0.33
    # The model's device memory must be free for the next test item in this worker.
    release!(m)
end

@testitem "muse-glimmer (Muse-Glimmer-30B) forward pass matches llama.cpp and the Float64 reference (real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge

    const MUSE = joinpath(MODELS, "muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf")
    # llama.cpp's (CPU) prompt ids, greedy continuation and per-position top-5 logits
    # (test/data/muse_glimmer_ref.txt). AnviLLM has no tokenizer for this file's `llama4`
    # pre-tokenizer, so the prompt is given as llama.cpp's ids.
    lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "data", "muse_glimmer_ref.txt")))
    prompt_ids = parse.(Int32, split(lines[1], ','))
    top5 = [[(parse(Int, a), parse(Float32, b)) for (a, b) in (split(p, ':') for p in split(l, ','))] for l in lines[3:end]]
    # The exact greedy continuation and its top logits, from a Float64 CPU forward pass
    # (test/data/muse_glimmer_f64_ref.txt, from bench/remeasure/muse_glimmer_f64_reference.jl).
    exact = only(filter(l -> startswith(l, "greedy exact "), readlines(joinpath(@__DIR__, "data", "muse_glimmer_f64_ref.txt"))))
    steps = [split(s, ':') for s in split(exact)[3:end]]
    ref_ids = [parse(Int32, s[2]) for s in steps]
    ref_top = [parse(Float32, s[3]) for s in steps]

    f = read_gguf(MUSE)
    m = load_model(f, DevArray)
    # 52 layers: three sliding-window layers (rotated) then one full-attention layer (not
    # rotated), each attention gated; post-norms with eps 1e-8; the embedding normalized.
    @test length(m.order) == 52
    layers = [m.kinds[k][j] for (k, j) in m.order]
    specs = [AnviLLM.spec(l[1].block) for l in layers]
    @test all(i -> iszero(specs[i].window) == iszero(specs[i].rot) == iszero(i % 4), eachindex(specs))
    @test all(s -> s.gated && !s.vnorm, specs)
    @test all(l -> l[1].post_eps == l[2].post_eps == 1.0f-8, layers)
    @test m.embed_norm

    function check(cache, tol, persistent)
        st = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache, persistent)
        worst = 0.0f0
        for (t, id) in enumerate(prompt_ids)
            lg = Array(forward!(st, m, id, t - 1))
            @test argmax(lg) - 1 == top5[t][1][1]
            worst = max(worst, maximum(abs(lg[i + 1] - v) for (i, v) in top5[t]))
        end
        gen = Int32[]
        top = Float32[]
        lg = Array(st.logits)
        pos = length(prompt_ids)
        for _ in eachindex(ref_ids)
            push!(gen, Int32(argmax(lg) - 1))
            push!(top, maximum(lg))
            lg = Array(forward!(st, m, gen[end], pos))
            pos += 1
        end
        @test gen == ref_ids
        @test maximum(abs.(top .- ref_top)) < tol
        println(
            "muse-glimmer, $cache cache, persistent = $persistent: largest top-5 logit difference from llama.cpp: ", worst,
            "; largest top logit difference from the Float64 reference: ", maximum(abs.(top .- ref_top))
        )
        release!(st)
        return worst
    end
    worst = [check(F32Format(), 1.0f-3, false), check(F32Format(), 1.0f-3, true), check(F16Format(), 0.1f0, false), check(F16Format(), 0.1f0, true)]
    # llama.cpp's CPU logits are as far from the Float64 reference (0.561) as AnviLLM's.
    @test maximum(worst) < 0.6f0     # measured 0.561
    # The prompt in chunks (`prefill!`): the last position's logits against `forward!`, then
    # the greedy continuation against the Float64 reference.
    st1 = ModelState(m, DevArray; nctx = 64, cache_k = F32Format(), cache_v = F32Format())
    for (t, id) in enumerate(prompt_ids)
        forward!(st1, m, id, t - 1)
    end
    lf = Array(st1.logits)
    release!(st1)
    function check_chunks(cache, parts, chunk, tol_fwd, tol_ref)
        st = ModelState(m, DevArray; nctx = 64, cache_k = cache, cache_v = cache, chunk, prefill_parts = parts)
        lg = Array(prefill!(st, m, prompt_ids))
        @test maximum(abs.(lg .- lf)) < tol_fwd
        gen = Int32[]
        top = Float32[]
        pos = length(prompt_ids)
        for _ in eachindex(ref_ids)
            push!(gen, Int32(argmax(lg) - 1))
            push!(top, maximum(lg))
            lg = Array(forward!(st, m, gen[end], pos))
            pos += 1
        end
        @test gen == ref_ids
        @test maximum(abs.(top .- ref_top)) < tol_ref
        release!(st)
        return nothing
    end
    check_chunks(F32Format(), 2, 4, 1.0e-3, 1.0e-3)
    check_chunks(F32Format(), 2, 16, 1.0e-3, 1.0e-3)
    check_chunks(F16Format(), 2, 16, 2.0e-2, 1.0e-2)     # measured 0.0117 against the Float32 cache
    check_chunks(F16Format(), 1, 16, 5.0e-2, 5.0e-2)
    # The model's device memory must be free for the next test item in this worker.
    release!(m)
end
@testitem "synthetic GGUF files: every recipe has them, and they load and run" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge

    f = AnviLLM.synthetic_gguf(
        Dict{String, Any}("general.architecture" => "none"),
        [("a", :Q4_K, [256, 3]), ("b", :Float32, [5]), ("c", :Q8_0, [64, 2, 4])],
    )
    @test f isa typeof(read_gguf(joinpath(MODELS, "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")))
    @test GGUFForge.tensor_meta(f, "a") == (dims = [3, 256], dtype = :Q4_K)
    @test length(GGUFForge.raw_tensor_bytes(f, "a")) == 3 * 144
    @test all(iszero, GGUFForge.raw_tensor_bytes(f, "c"))
    @test length(GGUFForge.raw_tensor_bytes(f, "c")) == 2 * 4 * 2 * 34
    @test collect(GGUFForge.tensor_data(f, "b")) == ones(Float32, 5)
    @test_throws "AnviLLM has no kernel for ggml type Q8_1 (tensor d)" AnviLLM.synthetic_gguf(Dict{String, Any}(), [("d", :Q8_1, [256])])

    archs = AnviLLM.recipe_archs()
    @test sort(archs) == [:dory2, :gemma4, Symbol("muse-glimmer"), :nemochonk, :qwen35, :qwen35moe, :qwen4exp]
    for arch in archs
        files = AnviLLM.synthetic_ggufs(Val(arch))
        @test !isempty(files)
        for f in files
            m = load_model(f, DevArray)
            # Keys and values in different formats, block formats included.
            for (cache_k, cache_v) in ((F16Format(), F16Format()), (Q8_0Format(), Q4_0Format()), (F32Format(), Q5_1Format()), (F8E4M3Format(), F8E4M3Format()))
                st = ModelState(m, DevArray; nctx = 128, cache_k, cache_v)
                for p in 0:65
                    forward!(st, m, Int32(1), p)
                    greedy!(st)
                end
                @test all(isfinite, Array(st.logits))
                @test 0 <= only(Array(st.row)) < length(st.logits)
                caches = [s isa Union{AnviLLM.QSAState, AnviLLM.IndexedState} ? s.kv : s for kind in st.states for layer in kind for s in layer if s isa Union{AnviLLM.KVCache, AnviLLM.QSAState, AnviLLM.IndexedState}]
                @test !isempty(caches)
                for c in caches
                    @test c.k isa (cache_k isa F16Format ? DenseVector{Float16} : cache_k isa F32Format ? DenseVector{Float32} : AnviLLM.BlockRows{typeof(cache_k)})
                    @test c.v isa (cache_v isa F32Format ? DenseVector{Float32} : cache_v isa F16Format ? DenseVector{Float16} : AnviLLM.BlockRows{typeof(cache_v)})
                end
                release!(st)
            end
            release!(m)
        end
    end
    GC.gc(true)
end

@testitem "release_pages! drops the file pages of a mapped range and keeps its bytes" begin
    using AnviLLM

    bytes = rand(UInt8, 10 * 4096 + 100)
    path, io = mktemp()
    write(io, bytes)
    close(io)
    data = AnviLLM.Mmap.mmap(path)
    want = copy(data)
    # Whole pages inside the range go, a range inside one page and an empty range are left alone.
    for r in (1:length(data), 100:(3 * 4096 + 50), 5:20, 1:0)
        @test AnviLLM.release_pages!(view(data, r)) === nothing
    end
    @test data == want == bytes
    finalize(data)
    rm(path)
end

@testitem "weights uploaded in chunks, load_model with and without its warm step, release!" setup = [Dev] begin
    using AnviLLM, GGUFForge

    f = AnviLLM.synthetic_gguf(
        Dict{String, Any}(), [("a", :Q4_K, [256, 7]), ("b", :Q8_0, [64, 5]), ("c", :Float32, [3, 11])],
    )
    raw(n) = GGUFForge.raw_tensor_bytes(f, n)
    copy!(raw("a"), rand(UInt8, length(raw("a"))))
    copy!(raw("b"), rand(UInt8, length(raw("b"))))
    # Rows 4:6 then 0:3 of `a`, all of `b`: pieces of several sizes, each split over chunks
    # of the staging buffers (8 and 40 bytes) or in one (64 MiB).
    pieces = [AnviLLM.row_pieces(raw("a"), 7, [4, 5, 6, 0, 1, 2, 3]); [raw("b")]]
    want = AnviLLM.host_weights(UInt8, pieces)
    @test want == [raw("a")[(4 * 144 + 1):end]; raw("a")[1:(4 * 144)]; raw("b")]
    for staging in (8, 40, AnviLLM.STAGING_BYTES)
        l = AnviLLM.WeightLoader(DevArray; staging)
        @test Array(AnviLLM.upload(l, UInt8, pieces)) == want
    end
    @test Array(AnviLLM.upload(DevArray, Float32, [raw("c")])) == ones(Float32, 33)
    l = AnviLLM.WeightLoader(DevArray; deferred = true, staging = 40)
    d = AnviLLM.upload(l, UInt8, pieces)
    @test length(l.copies) == 1
    AnviLLM.copy_weights!(l)
    @test Array(d) == want && isempty(l.copies)
    @test_throws "a piece of 3 bytes is not a whole number of UInt32" AnviLLM.upload(DevArray, UInt32, [view(raw("b"), 1:3), view(raw("b"), 1:1)])

    # A model loaded with and without the warm step has the same weights (random bytes,
    # read back from the device) and computes the same logits (NaN where the random scales
    # give it); releasing a state leaves the model usable.
    for g in AnviLLM.synthetic_ggufs(Val(:gemma4))
        copy!(g.data, rand(UInt8, length(g.data)))
        results = map((false, true)) do warm
            m = load_model(g, DevArray; warm, nctx = 128)
            st = ModelState(m, DevArray; nctx = 128)
            for p in 0:2
                forward!(st, m, Int32(p), p)
            end
            out = (Array(m.embed.data), Array(m.output.w.data), Array(st.logits))
            release!(st)
            a = Array(forward!(ModelState(m, DevArray; nctx = 128), m, Int32(0), 0))
            b = Array(forward!(ModelState(m, DevArray; nctx = 128), m, Int32(0), 0))
            @test isequal(a, b)
            out
        end
        @test results[1][1] == results[2][1] == AnviLLM.host_weights(UInt8, [GGUFForge.raw_tensor_bytes(g, "token_embd.weight")])
        @test results[1][2] == results[2][2]
        @test isequal(results[1][3], results[2][3])
    end
    GC.gc(true)
end

@testitem "load_model frees what it allocated when the warm step throws" setup = [Dev] begin
    using AnviLLM

    # A cache format with no methods: the throwaway state fails after the weights are on the device.
    struct NoCacheFormat <: AnviLLM.AbstractQuantFormat end
    g = AnviLLM.synthetic_ggufs(Val(:gemma4))[2]
    @test_throws TaskFailedException load_model(g, DevArray; nctx = 128, cache_k = NoCacheFormat())
    release!(load_model(g, DevArray; nctx = 128))
    if !isnothing(AnviLLM.free_device_memory(DEV_BACKEND))
        free() = (devsync(); AnviLLM.reclaim_device_memory!(DEV_BACKEND); AnviLLM.free_device_memory(DEV_BACKEND))
        GC.gc(true)
        before = free()
        for _ in 1:3
            @test_throws TaskFailedException load_model(g, DevArray; nctx = 128, cache_k = NoCacheFormat())
        end
        # No garbage collection before this: an unreachable, unfreed weight array would still count.
        @test before - free() < 3 * length(g.data) ÷ 2
    end
end


@testitem "load_model frees every array a recipe allocated before it failed, with and without the warm step" setup = [Dev] begin
    using AnviLLM

    g = AnviLLM.synthetic_ggufs(Val(:gemma4))[2]
    calls = Ref(0)
    limit = Ref(typemax(Int))
    held = Any[]
    function to_device(x)
        (calls[] += 1) > limit[] && error("allocation refused")
        a = DevArray(x)
        push!(held, a)
        return a
    end
    # A freed device array's reference to its memory throws when read: `buf` of a ROCArray, `data` of a CuArray or MtlArray.
    isfreed(a) = try
        getfield(a, hasfield(typeof(a), :buf) ? :buf : :data)[]
        false
    catch
        true
    end
    DevArray === Array || @test !isfreed(DevArray(zeros(Float32, 4)))
    free() = (devsync(); AnviLLM.reclaim_device_memory!(DEV_BACKEND); AnviLLM.free_device_memory(DEV_BACKEND))
    # A load that succeeds shows how much device memory the weights take, and how many
    # allocations the recipe makes.
    GC.gc(true)
    before = isnothing(AnviLLM.free_device_memory(DEV_BACKEND)) ? nothing : free()
    m = load_model(g, to_device; warm = false, nctx = 128)
    weights = isnothing(before) ? nothing : before - free()
    release!(m)
    # Every allocation but the last two succeeds, so the recipe fails after uploading its weights.
    limit[] = calls[] - 2
    for warm in (false, true)
        empty!(held)
        GC.gc(true)
        used = isnothing(weights) ? nothing : free()
        for _ in 1:3
            calls[] = 0
            @test_throws "allocation refused" load_model(g, to_device; warm, nctx = 128)
        end
        # No garbage collection before the checks: an unreachable, unfreed array would still count.
        isnothing(used) || @test used - free() < weights ÷ 2
        small = filter(a -> length(a) > 0, held)
        @test !isempty(small)
        DevArray === Array || @test all(isfreed, small)
    end
end

@testitem "ModelState and DraftState free every array they allocated before they failed" setup = [Dev] begin
    using AnviLLM

    struct UnknownFormat <: AnviLLM.AbstractQuantFormat end

    m = load_model(AnviLLM.synthetic_ggufs(Val(:gemma4))[2], DevArray; warm = false, nctx = 128)
    head = AnviLLM.DraftHead(m, nothing, nothing, m.output.w)
    calls = Ref(0)
    limit = Ref(typemax(Int))
    held = Any[]
    function to_device(x)
        (calls[] += 1) > limit[] && error("allocation refused")
        a = DevArray(x)
        push!(held, a)
        return a
    end
    # A freed device array's reference to its memory throws when read: `buf` of a ROCArray, `data` of a CuArray or MtlArray.
    isfreed(a) = try
        getfield(a, hasfield(typeof(a), :buf) ? :buf : :data)[]
        false
    catch
        true
    end
    DevArray === Array || @test !isfreed(DevArray(zeros(Float32, 4)))
    # Fails the `k`th allocation, or runs `build` to its end when `k` is `nothing`.
    function attempt(build, k)
        empty!(held)
        calls[] = 0
        limit[] = isnothing(k) ? typemax(Int) : k - 1
        return build()
    end
    builds = [
        "ModelState" => () -> ModelState(m, to_device; nctx = 64, chunk = 4),
        "DraftState" => () -> DraftState(head, to_device; nctx = 64, chunk = 4),
    ]
    for (name, build) in builds
        st = attempt(build, nothing)
        total = calls[]
        release!(st)
        for k in unique([1, 2, total ÷ 4, total ÷ 2, total - 1, total])
            @test_throws "allocation refused" attempt(build, k)
            small = filter(a -> length(a) > 0, held)
            DevArray === Array || @test all(isfreed, small)
        end
    end

    limit[] = typemax(Int)
    # An unknown value-cache format fails after the key cache of the first attention layer exists.
    empty!(held)
    @test_throws "is not a cache format" ModelState(m, to_device; nctx = 64, cache_v = UnknownFormat())
    small = filter(a -> length(a) > 0, held)
    @test !isempty(small)
    DevArray === Array || @test all(isfreed, small)

    # A draft state without prompt-chunk buffers fails after its model state is built.
    empty!(held)
    @test_throws FieldError DraftState(head, to_device; nctx = 64, chunk = 0)
    DevArray === Array || @test all(isfreed, filter(a -> length(a) > 0, held))
    release!(m)
end

@testitem "small uploads after a large free keep their data (settle_frees!)" setup = [Dev] begin
    using AnviLLM

    # 1 GiB written and freed, then small uploads: without `settle_frees!` the first ~112 KB
    # of them read back as zeros on gfx1201 (ROCm 7.1–7.14) in most runs
    # (bench/remeasure/rocm_free_repro.cpp).
    big = [devfill(1.5f0, 256 << 20) for _ in 1:4]
    devsync()
    foreach(AnviLLM.KernelAbstractions.unsafe_free!, big)
    devsync()
    AnviLLM.settle_frees!(DEV_BACKEND)
    devzeros(Float32, 1)
    hosts = [fill(Float32(k) + 0.5f0, 300k) for k in 1:20]
    up = [DevArray(h) for h in hosts]
    devsync()
    @test all(k -> Array(up[k]) == hosts[k], 1:20)
end

@testitem "sigmoid_gate! equals a Float64 transcription and writes only its values" setup = [Dev] begin
    using AnviLLM, Random
    using AnviLLM: sigmoid_gate!

    rng = MersenneTwister(11)
    # `a * 1 / (1 + exp(-g))` in Float32: exp within 2 ulp (4u, u = eps(Float32) / 2) enters 1 + exp(-g) scaled by
    # exp(-g) / (1 + exp(-g)) <= 1, and the sum, the division and the product round once each, so the relative error
    # is at most 7u plus terms of order u^2. 4096 rows of 16 columns is 65536 values, a padded grid.
    for (n, R, off, T) in ((4096, 2 * 4096 + 1024, 4096, 16), (256, 640, 256, 3), (100, 300, 37, 5), (64, 64, 0, 1))
        ah, yh = randn(rng, Float32, n * T), 4 .* randn(rng, Float32, R * T)
        buf = DevArray(vcat(ah, fill(7.0f0, 33)))
        y = DevArray(yh)
        sigmoid_gate!(view(buf, 1:(n * T)), y, n, R, off, T)
        got = Array(buf)
        ref = [Float64(ah[t * n + r + 1]) / (1 + exp(-Float64(yh[t * R + off + r + 1]))) for t in 0:(T - 1) for r in 0:(n - 1)]
        @test all(abs.(got[1:(n * T)] .- ref) .<= 7 * eps(Float32) / 2 .* abs.(ref) .+ floatmin(Float32))
        @test all(==(7.0f0), got[(n * T + 1):end])
        @test Array(y) == yh
    end
    a, y = devzeros(Float32, 8), devzeros(Float32, 8)
    @test_throws "gate rows 3:6 are not within a column of 4" sigmoid_gate!(a, y, 4, 4, 2, 2)
    @test_throws "a has 8 values, the gate covers 12" sigmoid_gate!(a, devzeros(Float32, 24), 4, 8, 0, 3)
    @test_throws "y has 8 values, 3 columns of 4 need 12" sigmoid_gate!(devzeros(Float32, 12), y, 4, 4, 0, 3)
end

@testitem "chunk operations: residual_norm! over columns, attn_heads! over positions, chunk_attention!" setup = [Dev] begin
    using AnviLLM, Random
    using AnviLLM: chunk_attention!

    rng = MersenneTwister(3)
    # Columns normalized on their own, against a Float64 transcription column by column. The sum of
    # squares of n values has relative error at most n unit roundoffs u (every term is positive);
    # the square root halves it and six single roundings follow, so the relative error is at most
    # (n / 2 + 6) u, here with u = eps(Float32) / 2 (measured on the CPU backend: 1.5e-7 against a
    # bound of 3.2e-4; no Float16 enters this path, whose roundings would be of order 2^-11 = 4.9e-4).
    n, T = 5376, 37
    rms(v, eps) = v ./ sqrt(sum(abs2, v) / length(v) + eps)
    for nc in (1, 3)
        xh, oh = randn(rng, Float32, n * T), randn(rng, Float32, n * T)
        w1h, w2h = randn(rng, Float32, n), [randn(rng, Float32, n) for _ in 1:nc]
        w1 = DevArray(w1h)
        w2 = ntuple(j -> DevArray(w2h[j]), nc)
        w2a = nc == 1 ? only(w2) : w2
        x, o, h = DevArray(xh), DevArray(oh), devzeros(Float32, n * T * nc)
        residual_norm!(x, h, o, w1, w2a, 0.5, 1.0e-6; n)
        xr, hr = zeros(n * T), zeros(n * T * nc)
        for t in 0:(T - 1)
            cols = (t * n + 1):((t + 1) * n)
            xc = (Float64.(xh[cols]) .+ rms(Float64.(oh[cols]), 1.0e-6) .* w1h) .* 0.5
            xr[cols] = xc
            for j in 0:(nc - 1)
                hr[((j * T + t) * n + 1):((j * T + t + 1) * n)] = rms(xc, 1.0e-6) .* w2h[j + 1]
            end
        end
        tol = (n / 2 + 6) * Base.eps(Float32) / 2
        @test maximum(abs, Array(x) .- xr) <= tol * maximum(abs, xr)
        @test maximum(abs, Array(h) .- hr) <= tol * maximum(abs, hr)
    end

    # A chunk's heads prepared at once, against a Float64 transcription per position, including a
    # ring smaller than the chunk (only the last positions are cached). The normalization over hd
    # values, the rotation's two products and the Float32 angle pos * base^(-2i/rot), whose
    # rounding is pos unit roundoffs, bound the relative error at (hd + 8 + pos) * eps(Float32) (twice
    # the unit-roundoff count, since eps(Float32) = 2u); a
    # Float16 cache adds one rounding of 2^-11 (measured on the CPU backend: 2.6e-4 with the
    # Float16 cache, at most 5.2e-6 for queries and 4.7e-7 with the Float32 one).
    for (hd, nh, nkv, rot, vak, ns, T, p0, KT) in ((256, 8, 4, 256, false, 64, 37, 100, Float16), (256, 8, 2, 64, true, 16, 37, 5, Float32))
        nq, nk = hd * nh, hd * nkv
        R = nq + (vak ? nk : 2nk) + 17
        qo, ko = 0, nq + 17
        vo = vak ? ko : ko + nk
        yh = randn(rng, Float32, R * T)
        qwh, kwh = randn(rng, Float32, hd), randn(rng, Float32, hd)
        pos = Int32.(p0:(p0 + T - 1))
        y, kc, vc = DevArray(yh), devzeros(KT, nk * ns), devzeros(KT, nk * ns)
        attn_heads!(y, R, qo, ko, vo, kc, vc, DevArray(qwh), DevArray(kwh), nothing, DevArray(pos), 10000.0, 1.0e-6, hd, nh, nkv; rot, qscale = 0.25)
        function rope(u, p)
            z = copy(u)
            for i in 0:(rot ÷ 2 - 1)
                θ = p * 10000.0^(-2i / rot)
                z[i + 1] = u[i + 1] * cos(θ) - u[i + rot ÷ 2 + 1] * sin(θ)
                z[i + rot ÷ 2 + 1] = u[i + 1] * sin(θ) + u[i + rot ÷ 2 + 1] * cos(θ)
            end
            return z
        end
        heads(a, nh_) = [Float64.(a[(j - 1) * hd .+ (1:hd)]) for j in 1:nh_]
        qr, kr, vr = zeros(nq * T), zeros(nk * ns), zeros(nk * ns)
        for t in 0:(T - 1)
            col = yh[(t * R + 1):((t + 1) * R)]
            p = pos[t + 1]
            qr[(t * nq + 1):((t + 1) * nq)] = reduce(vcat, [rope(rms(h, 1.0e-6) .* qwh, p) .* 0.25 for h in heads(col[(qo + 1):(qo + nq)], nh)])
            slot = (p % ns) * nk .+ (1:nk)
            kr[slot] = reduce(vcat, [rope(rms(h, 1.0e-6) .* kwh, p) for h in heads(col[(ko + 1):(ko + nk)], nkv)])
            vr[slot] = reduce(vcat, [rms(h, 1.0e-6) for h in heads(col[((vak ? ko : vo) + 1):((vak ? ko : vo) + nk)], nkv)])
        end
        # Queries are not cached; keys and values carry the cache's rounding.
        tol_q = (hd + 8 + p0 + T) * Base.eps(Float32)
        tol_c = tol_q + (KT === Float16 ? 2.0^-11 : 0.0)
        near(a, b, tol) = maximum(abs, Float64.(a) .- b) <= tol * maximum(abs, b)
        @test near(vec(reshape(Array(y), R, T)[(qo + 1):(qo + nq), :]), qr, tol_q)
        @test near(Array(kc), kr, tol_c)
        @test near(Array(vc), vr, tol_c)
    end

    # chunk_attention! takes mma_tile, which not every backend has.
    if AnviLLM.has_mma_tile(DEV_BACKEND)
        # Chunk attention against the one-position kernel for each position: 2, 4 and 6 query
        # heads per key/value head, head sizes 128–512, a sliding window, a chunk from position 0,
        # queries at offsets that allow 16-byte loads (`al`) and that do not.
        # Measured: 3.0e-6–3.6e-6, and 1.1e-5 for hd = 512 (8.7e-6 for the one-position kernel
        # against Float64 there, 1.4e-5 for the chunk kernel).
        for (hd, nh, nkv, window, p0, T, ns, KT, al) in (
                (256, 8, 4, 0, 100, 37, 256, Float16, false), (512, 8, 2, 0, 0, 130, 200, Float32, true),
                (256, 6, 1, 64, 300, 37, 100, Float16, true), (128, 24, 4, 0, 1000, 64, 2048, Float16, false),
            )
            nq = hd * nh
            R, qo = al ? (nq + 48, 8) : (nq + 40, 7)
            yh = randn(rng, Float32, R * T) .* 0.3f0
            kc, vc = DevArray(KT.(randn(rng, Float32, hd * nkv * ns))), DevArray(KT.(randn(rng, Float32, hd * nkv * ns)))
            out = devzeros(Float32, nq * T)
            chunk_attention!(out, DevArray(yh), R, qo, kc, vc, p0, hd, nh, nkv; window)
            got = reshape(Array(out), nq, T)
            scratch = devzeros(Float32, attention_scratch_length(ns, nh, hd))
            worst = 0.0
            for t in 0:(T - 1)
                p = p0 + t
                o = devzeros(Float32, nq)
                attention!(o, DevArray(yh[(t * R + qo + 1):(t * R + qo + nq)]), kc, vc, scratch, iszero(window) ? 0 : max(0, p - window + 1), p, hd, nh, nkv, ns; window)
                oh = Array(o)
                worst = max(worst, maximum(abs.(got[:, t + 1] .- oh)) / maximum(abs.(oh)))
            end
            @test worst < 3.0e-5
        end
        kc = devzeros(Float16, 256 * 4 * 64)
        @test_throws "a ring of 64 slots cannot hold" chunk_attention!(devzeros(Float32, 256 * 8 * 37), devzeros(Float32, 256 * 8 * 37), 256 * 8, 0, kc, kc, 30, 256, 8, 4; window = 32)
    end
end

@testitem "snapshot and restore!: continuing from a snapshot gives the logits of the same split prefill (gemma4, real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge

    models = [
        # Sliding-window rings of 1024 positions beside global attention.
        joinpath(MODELS, "gemma4-v2-Q6_K.gguf"),
    ]
    text = join(("Line $i: the quick brown fox jumps over the lazy dog $(i * i). " for i in 1:300))
    n = 2600
    # Bytes of device arrays in a state or snapshot.
    bytes(x::AbstractArray) = isbitstype(eltype(x)) ? sizeof(x) : sum(bytes, x; init = 0)
    bytes(x::Union{Tuple, NamedTuple}) = sum(bytes, x; init = 0)
    bytes(::Nothing) = 0
    bytes(x) = sum(i -> bytes(getfield(x, i)), fieldnames(typeof(x)); init = 0)
    bytes(::Number) = 0
    for path in models
        f = read_gguf(path)
        tokens = Int32.(tokenize(GGUFTokenizer(f), text))
        @test length(tokens) > n + 300
        m = load_model(f, DevArray; nctx = 4096)
        # A state with F16 caches, its snapshot and the first recorded step take 0.75 GiB beside
        # the model; a device that cannot hold 1 GiB more and the reserve skips the item.
        fits, free = AnviLLM.fits_with_reserve(DEV_BACKEND, 2^30)
        if !fits
            @test_skip "$(basename(path)) leaves $(round(free / 2^30; digits = 2)) GiB of device memory free: the states need 1 GiB beside the $(round(AnviLLM.DEVICE_RESERVE / 2^30; digits = 2)) GiB reserve"
            release!(m)
            continue
        end
        # Keys and values in block formats too: a snapshot copies their bytes.
        for (cache_k, cache_v) in ((F16Format(), F16Format()), (Q8_0Format(), Q4_0Format()), (F8E4M3Format(), F8E4M3Format()))
            st = ModelState(m, DevArray; nctx = 4096, chunk = 512, cache_k, cache_v)

            # Restoring at a position and running the rest equals the same two prefill! calls
            # without the snapshot, for positions at and between the chunk boundaries (past 1024
            # the rings have wrapped). The reference splits the prompt where the resumed run does:
            # on tile products the logits depend on where the chunks start, a rounding difference
            # that the synthetic items bound against Float64.
            snap = snapshot(st)
            for s in (1024, 1300, 2000)
                reset!(st)
                prefill!(st, m, tokens[1:s], 0)
                want = Array(prefill!(st, m, tokens[(s + 1):n], s))
                forward!(st, m, tokens[n + 1], n)
                want_next = Array(st.logits)

                reset!(st)
                prefill!(st, m, tokens[1:s], 0)
                snapshot!(snap, st)
                # Run other tokens past the snapshot's position, which overwrites the caches
                # there and moves the recurrent states and rings on.
                prefill!(st, m, tokens[(end - 299):end], s)
                restore!(st, snap)
                @test Array(prefill!(st, m, tokens[(s + 1):n], s)) == want
                forward!(st, m, tokens[n + 1], n)
                @test Array(st.logits) == want_next
            end

            # A snapshot holds only what cannot roll back by position, so it is smaller than the
            # state: the caches that hold every position are not copied.
            @test 0 < bytes(snap.saved) < bytes(st.states)
            println(basename(path), ", ", (cache_k, cache_v), ": snapshot ", bytes(snap.saved) / 2^20, " MiB of the state's ", bytes(st.states) / 2^20)
            release!(snap)
            release!(st)
        end
        release!(m)
    end
end
@testitem "load_model refuses a file whose tensors do not fit in the free device memory" begin
    using AnviLLM, KernelAbstractions

    struct SmallDevice <: KernelAbstractions.Backend end
    AnviLLM.free_device_memory(::SmallDevice) = 432 + AnviLLM.DEVICE_RESERVE - 1
    f = AnviLLM.synthetic_gguf(Dict{String, Any}("general.architecture" => "none"), [("a", :Q4_K, [256, 3])])
    @test_throws "GiB of device memory are free" AnviLLM.check_fits(f, SmallDevice())
    AnviLLM.free_device_memory(::SmallDevice) = 432 + AnviLLM.DEVICE_RESERVE
    @test isnothing(AnviLLM.check_fits(f, SmallDevice()))
end

@testitem "ModelState caps a chunk above SHORT_MAX, or COLS_MAX with offloaded experts, on a backend without has_chunk_matmul" begin
    using AnviLLM

    m = load_model(first(AnviLLM.synthetic_ggufs(Val(:qwen35))), Array; warm = false)
    # `ModelState` reads only whether there is an offload before it caps the chunk.
    mo = AnviLLM.Model(ntuple(i -> fieldname(AnviLLM.Model, i) === :offload ? :offload : getfield(m, i), fieldcount(AnviLLM.Model))...)
    S, C = AnviLLM.SHORT_MAX, AnviLLM.COLS_MAX
    try
        for (model, cap) in ((m, S), (mo, C)), requested in (64, cap + 1, cap, 3)
            st = ModelState(model, Array; nctx = 128, chunk = requested)
            @test st.pre.chunk == min(requested, cap)
            release!(st)
        end
    finally
        release!(m)
    end
end

@testitem "a chunk is recorded only when its first and last positions have the same grid keys" begin
    using AnviLLM

    # Attention over the whole context: its grids change every 64 positions (`attention_chunks`).
    keys = (AnviLLM.AttentionWindow(0),)
    key(p, T) = AnviLLM.chunk_key(keys, p, T, false)
    gk(p) = AnviLLM.grid_key(keys[1], p)
    # 16 positions from 56 and from 60 agree at both ends; their first groups of COLS_MAX end at
    # 63 and 67, on either side of 64: neither has a key.
    @test gk(56) == gk(60) && gk(56 + 15) == gk(60 + 15) && gk(63) != gk(67)
    @test isnothing(key(56, 16)) && isnothing(key(60, 16))
    # 9 positions from 56 and from 93 agree at their last position, not in their first group's.
    @test gk(56 + 8) == gk(93 + 8) && isnothing(key(56, 9))
    @test key(93, 9) == key(100, 9) != key(0, 9)
    @test key(0, 16) == key(40, 16) && key(48, 16) == key(0, 16)
    @test key(64, 16) == key(112, 16)
    @test key(64, 16) != AnviLLM.chunk_key(keys, 64, 16, true)
    # A sliding window of 64 spans one chunk of 64 at every position: alone it never sends a
    # chunk to direct launches, and with full attention only chunks across a multiple of 64 go.
    w = (AnviLLM.AttentionWindow(64),)
    @test all(p -> AnviLLM.chunk_key(w, p, 16, false) == AnviLLM.chunk_key(w, 0, 16, false), 0:300)
    both = (w..., keys...)
    @test [p for p in 0:200 if isnothing(AnviLLM.chunk_key(both, p, 16, false))] == [49:63; 113:127; 177:191]
end

@testmodule RandomGlimmer begin
    export random_glimmer
    using AnviLLM, Random

    # muse-glimmer's synthetic layers (dense attention and gated feed-forward blocks, a sliding
    # window of 64) with random weights: scales of about 1e-3 keep the logits inside the
    # softcap's range (about ±15 of 20).
    function random_glimmer(rng)
        g = first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer"))))
        scales = Dict(:Q4_0 => (0,), :Q4_K => (0, 2), :Q5_K => (0, 2), :Q6_K => (208,), :Q8_0 => (0,))
        for info in g.tensor_infos
            length(info.dims) == 2 || continue
            raw, dtype, fmt = AnviLLM.tensor_layout(g, info.name)
            haskey(scales, dtype) || continue
            rand!(rng, raw)
            bb = block_bytes(fmt)
            for b in 0:(length(raw) ÷ bb - 1), off in scales[dtype]
                h = reinterpret(UInt16, Float16(1.0e-3 * (0.5 + rand(rng))))
                raw[b * bb + off + 1] = h % UInt8
                raw[b * bb + off + 2] = (h >> 8) % UInt8
            end
        end
        return g
    end
end

@testitem "prefill! chunks of up to SHORT_MAX positions replay their recorded launches with the direct launches' logits" setup = [Dev, RandomGlimmer] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") ∉ ("amdgpu", "cuda") begin
    using AnviLLM, Random

    rng = MersenneTwister(3)
    g = random_glimmer(rng)
    m = load_model(g, DevArray; warm = false, nctx = 256)
    V = m.output.w.M
    sg, sd = (ModelState(m, DevArray; nctx = 256, chunk = AnviLLM.SHORT_MAX, graphs) for graphs in (true, false))
    @test !isnothing(sg.graphs) && isnothing(sd.graphs)
    # Each size records, then replays at later positions; the positions cross 64, where the
    # full-attention layers' grid keys change (a new recording), and the window of 64. The
    # 9-position chunk at 56 ends past 64 and its first group before: it runs directly, and
    # the one at 93 records.
    sizes = (16, 16, 12, 12, 9, 16, 12, 9, 16, 16)
    differ = 0
    # With every position's logits (`head = false`), then again without (`head = true`).
    for head in (false, true)
        foreach(reset!, (sg, sd))
        for (T, p) in zip(sizes, cumsum((0, sizes[1:(end - 1)]...)))
            toks = Int32.(rand(rng, 0:(V - 1), T))
            if head
                prefill!(sg, m, toks, p)
                prefill!(sd, m, toks, p)
            else
                lg, ld = devzeros(Float32, V * T), devzeros(Float32, V * T)
                prefill!(sg, m, toks, p; logits = lg)
                prefill!(sd, m, toks, p; logits = ld)
                global differ += Array(lg) != Array(ld)
            end
            global differ += Array(sg.logits) != Array(sd.logits)
        end
    end
    @test iszero(differ)
    @test count(c -> !isnothing(c.exec), sg.graphs.chunks) == 3
    @test maximum(abs, Array(sd.logits)) > 1
    # 16 positions from 56, then again from 60 (a rewind, as after rejected draft tokens): the
    # grid keys agree at both ends (positions 56, 60 and 71, 75), the first groups' last
    # positions (63, 67) do not, so neither chunk may replay the other's launches.
    foreach(reset!, (sg, sd))
    for (p, T) in ((0, 16), (16, 16), (32, 16), (48, 8), (56, 16), (60, 16))
        toks = Int32.(rand(rng, 0:(V - 1), T))
        lg, ld = devzeros(Float32, V * T), devzeros(Float32, V * T)
        prefill!(sg, m, toks, p; logits = lg)
        prefill!(sd, m, toks, p; logits = ld)
        @test Array(lg) == Array(ld)
    end
    release!(sg)
    release!(sd)
    release!(m)
end

@testitem "with every attention layer sliding, launches recorded before the window fills replay after it: a model's logits equal the direct launches', and attention! is within its derived bound of the Float64 softmax" setup = [Dev, RandomGlimmer, PathBound] begin
    using AnviLLM, Random
    A = AnviLLM

    rng = MersenneTwister(11)
    graphs = A.has_graphs(DEV_BACKEND)
    # A window of 64, a multiple of `ATTN_CHUNK`: a workgroup of several tokens past the window's filling reaches more
    # positions than the window's chunks hold. Positions 8:15 and 120:127 have the same `attention_chunks`, so a
    # recording made at the first serves the second.
    hd, nh, nkv, window, T = 128, 2, 1, 64, 8
    ns = window + T - 1
    @test A.attention_chunks(15, window) == A.attention_chunks(127, window)
    K, Vs = (Float16.(randn(rng, Float32, hd * nkv, ns)) for _ in 1:2)
    kc, vc = DevArray(vec(K)), DevArray(vec(Vs))
    # Scaled as a model scales its queries, so that every cell of the window carries a share of the weight.
    q = randn(rng, Float32, hd * nh * T) ./ sqrt(Float32(hd))
    qd = DevArray(q)
    # The scratch the docstring asks for at the window's full span, followed by values no launch may write.
    need = A.attention_scratch_length(window, nh, hd; tokens = T)
    sbuf = DevArray(fill(7.0f0, 2need))
    scratch = view(sbuf, 1:need)
    lasts = DevArray(Int32.(8:15))
    out = DevArray(fill(NaN32, hd * nh * T))
    attend!(first, last) = attention!(out, qd, kc, vc, scratch, first, last, hd, nh, nkv, ns; last_from = lasts, window, tokens = T, qstride = hd * nh)
    # Each token's heads against `attend_v` over its window's cells (as many as 2 chunks' parts), the cells exact.
    worst = Ref(0.0)
    function check(got, ps)
        for (t, P) in enumerate(ps), h in 0:(nh - 1)
            kvh = h ÷ (nh ÷ nkv)
            rows = (kvh * hd + 1):((kvh + 1) * hd)
            slots = [p % ns + 1 for p in max(0, P - window + 1):P]
            hs = ((t - 1) * hd * nh + h * hd + 1):((t - 1) * hd * nh + (h + 1) * hd)
            want = attend_v(Float64.(K[rows, slots]), Float64.(Vs[rows, slots]), Float64.(q[hs]), 2)
            r, ok = within(got[hs], want)
            worst[] = max(worst[], r)
            ok || @info "token at $P, head $h: error / bound $r"
            @test ok
        end
        return nothing
    end
    attend!(0, 15)
    check(Array(out), 8:15)
    if graphs
        exec = A.record_launches(() -> attend!(0, 15), DEV_BACKEND, nothing)
        copyto!(lasts, Int32.(120:127))
        fill!(out, NaN32)
        A.replay!(exec, DEV_BACKEND)
        replayed = Array(out)
        check(replayed, 120:127)
    end
    copyto!(lasts, Int32.(120:127))
    fill!(out, NaN32)
    attend!(127 - window + 1, 127)
    check(Array(out), 120:127)
    graphs && @test replayed == Array(out)
    # Several tokens attend the whole window: a span starting inside it is refused.
    A.batched_attention(DEV_BACKEND) &&
        @test_throws "several tokens attend from first_position(last, window) = 64, not from first = 65" attend!(65, 127)
    @test all(==(7.0f0), Array(sbuf)[(need + 1):end])
    @info "attention!: largest error / bound" worst[]

    # A model's chunks of 8 positions from 0 to 127, every one with the key of the first: the state with graphs records
    # at 0 and replays the rest, past the window's filling at 64.
    if graphs
        g = random_glimmer(rng)
        pattern = "muse-glimmer.attention.sliding_window_pattern"
        g.metadata[pattern] = fill(true, length(g.metadata[pattern]))
        @test g.metadata["muse-glimmer.attention.sliding_window"] == window
        m = load_model(g, DevArray; warm = false, nctx = 256)
        V = m.output.w.M
        sg, sd = (ModelState(m, DevArray; nctx = 256, chunk = A.COLS_MAX, graphs) for graphs in (true, false))
        @test sg.graphs.keys == (A.AttentionWindow(window),)
        key = A.chunk_key(sg.graphs.keys, 0, T, 0)
        @test !isnothing(key) && key == A.chunk_key(sg.graphs.keys, 128 - T, T, 0)
        # A chunk replays when the state holds a recording whose key is the chunk's (`launch_chunk!`).
        differ = replays = 0
        for p in 0:T:(128 - T)
            c = sg.graphs.chunks[T]
            global replays += !isnothing(c.exec) && c.key == A.chunk_key(sg.graphs.keys, p, T, 0)
            toks = Int32.(rand(rng, 0:(V - 1), T))
            lg, ld = devzeros(Float32, V * T), devzeros(Float32, V * T)
            prefill!(sg, m, toks, p; logits = lg)
            prefill!(sd, m, toks, p; logits = ld)
            global differ += Array(lg) != Array(ld)
        end
        @test iszero(differ)
        @test replays == 128 ÷ T - 1
        @test maximum(abs, Array(sd.logits)) > 1
        release!(sg)
        release!(sd)
        release!(m)
    else
        @info "$DEV_BACKEND records no launches: only the direct launches ran"
    end
end

@testitem "release! of a state destroys its recorded steps, so the device memory it and its model held is free again while both are still reachable" setup = [Dev, RandomGlimmer] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, Random

    # A CUDA recording keeps the memory of every array it launches with allocated until it is destroyed.
    function settled_free()
        GC.gc(true)
        AnviLLM.reclaim_device_memory!(DEV_BACKEND)
        return AnviLLM.free_device_memory(DEV_BACKEND)
    end
    g = random_glimmer(MersenneTwister(3))
    # Three chunks of SHORT_MAX positions and four steps: the first of each runs directly, the later ones record and
    # replay.
    function run_recorded()
        m = load_model(g, DevArray; warm = false, nctx = 4096)
        st = ModelState(m, DevArray; nctx = 4096, chunk = AnviLLM.SHORT_MAX, graphs = true)
        N = AnviLLM.SHORT_MAX
        toks = Int32.(rand(MersenneTwister(4), 0:(m.output.w.M - 1), 3N + 4))
        foreach(p -> prefill!(st, m, toks[(p + 1):(p + N)], p), 0:N:(2N))
        foreach(p -> forward!(st, m, toks[p + 1], p), (3N):(3N + 3))
        return m, st
    end
    # Once to load the kernels, whose code stays on the device.
    m, st = run_recorded()
    release!(st)
    release!(m)
    m = st = nothing
    before = settled_free()
    m, st = run_recorded()
    @test !isnothing(st.graphs.exec) && any(c -> !isnothing(c.exec), st.graphs.chunks)
    used = before - settled_free()
    held = GC.@preserve m st begin
        release!(st)
        release!(m)
        before - settled_free()
    end
    @info "device memory used by the model and state, and still held after release!" used held
    @test used > 0
    @test held <= used ÷ 4
end

@testitem "without has_chunk_matmul a chunk of SHORT_MAX positions equals two chunks of COLS_MAX bit for bit" setup = [Dev, RandomGlimmer] begin
    using AnviLLM, Random

    # The same launches either way: products and attention take `COLS_MAX` columns per launch
    # from the chunk's start, and every other kernel works column by column.
    if AnviLLM.has_chunk_matmul(DEV_BACKEND)
        @test_skip "the backend multiplies a chunk of more than COLS_MAX positions together"
    else
        rng = MersenneTwister(5)
        m = load_model(random_glimmer(rng), DevArray; warm = false, nctx = 256)
        V = m.output.w.M
        N, C = AnviLLM.SHORT_MAX, AnviLLM.COLS_MAX
        a, b = (ModelState(m, DevArray; nctx = 256, chunk) for chunk in (N, C))
        toks = Int32.(rand(rng, 0:(V - 1), 3N))
        # Three chunks, the third across position 64.
        for p in 0:N:(2N)
            la, lb = devzeros(Float32, V * N), devzeros(Float32, V * N)
            prefill!(a, m, toks[(p + 1):(p + N)], p; logits = la)
            prefill!(b, m, toks[(p + 1):(p + C)], p; logits = view(lb, 1:(V * C)))
            prefill!(b, m, toks[(p + C + 1):(p + N)], p + C; logits = view(lb, (V * C + 1):(V * N)))
            @test Array(la) == Array(lb)
            @test Array(a.logits) == Array(b.logits)
        end
        @test maximum(abs, Array(a.logits)) > 1
        foreach(release!, (a, b))
        release!(m)
    end
end

@testitem "attention of a chunk of 9 to SHORT_MAX positions, in groups of COLS_MAX: each position within rounding of exact attention, across position 64" setup = [Dev, RandomGlimmer, AttnRef] begin
    using AnviLLM, Random

    A = AnviLLM
    rng = MersenneTwister(13)
    m = load_model(random_glimmer(rng), DevArray; warm = false, nctx = 256)
    st = ModelState(m, DevArray; nctx = 256, chunk = A.SHORT_MAX)
    u = eps(Float32) / 2
    γ(n) = n * u / (1 - n * u)
    # Error of each position's output against exact attention over the Float16 values the
    # caches hold. The bound is the tile path's (`attention!` with `mma_attention`), which
    # exceeds the scalar path's. With u = 2^-24 and h = 2^-25 (half Float16's subnormal step):
    # - Queries are split into two Float16 parts, |q - q₁ - q₂| <= 4u|q| + h and
    #   |q₁| + |q₂| <= (1 + 2^-10)|q| + 3h; keys are exact. The 2hd part products are exact in
    #   Float32 and summed with γ(2hd) of their magnitudes, so each score is off by at most
    #   δ = 4u Σ|q k| + h Σ|k| + γ(2hd)((1 + 2^-10) Σ|q k| + 3h Σ|k|).
    # - A weight exp(s - m) is then off by a factor within f^±1, f = exp(2δ + u r (1 + c))
    #   (1 + u)^(4 + 5c): r bounds the computed score range (the exponent's rounding), exp is
    #   taken to be correct to 2 ulp, at most 4u relative (an assumption about the device's
    #   exp, not checked), and each of the c = nchunks merges of ATTN_CHUNK-position partial
    #   results rescales by one more exp and a product. ε = f - 1.
    # - The weights' sum Z adds n + c + 2 terms in Float32; the weighted values split each
    #   weight into two parts as the queries (the values exact) and add 2n + 2c + 2 terms with
    #   g = γ(2n + 2c + 2). So the numerator is within E = (1 + ε)(1 + 4u)(1 + (1 + 2^-10) g) - 1
    #   of Σ w|v| plus (1 + 3g) h Σ|v|, and the sum within E′ = (1 + ε)(1 + γ(n + c + 2)) - 1 of
    #   Z, so |o - ô| <= ((E + E′) Σ p|v| + (1 + 3g) h Σ|v| / Z) / (1 - E′).
    worst = Ref(0.0)
    function check(kind, p, T)
        a, c = m.kinds[kind][1][1].block, st.states[kind][1][1]
        s = A.spec(a)
        hd, nh, nkv, ns, nq = s.hd, s.nh, s.nkv, c.nslots, s.hd * s.nh
        copyto!(c.k, Float16.(randn(rng, Float32, length(c.k))))
        copyto!(c.v, Float16.(randn(rng, Float32, length(c.v))))
        R = nq + 40
        y = randn(rng, Float32, R * T) .* 0.1f0
        copyto!(view(st.pre.pos, 1:T), Int32.(p:(p + T - 1)))
        att = devzeros(Float32, nq * T)
        A.chunk_dense_attention!(att, a, c, st, m, p, T, DevArray(y), R)
        got = reshape(Array(att), nq, T)
        kv, vv = held_values(c.k), held_values(c.v)
        hf = 2.0^-25
        ok = true
        for t in 0:(T - 1)
            last = p + t
            first = iszero(s.window) ? 0 : max(0, last - s.window + 1)
            q = y[(t * R + 1):(t * R + nq)]
            oh = exact_attention(q, kv, vv, first, last, hd, nh, nkv, ns)
            n, nc = last - first + 1, cld(last - first + 1, A.ATTN_CHUNK)
            for h in 0:(nh - 1)
                row(j) = ((j % ns) * nkv + h ÷ (nh ÷ nkv)) * hd
                qh = Float64.(q[(h * hd + 1):(h * hd + hd)])
                ks = [kv[(row(j) + 1):(row(j) + hd)] for j in first:last]
                sc = [sum(qh .* k) for k in ks]
                δ = maximum(4u * sum(abs.(qh .* k)) + hf * sum(abs, k) + γ(2hd) * ((1 + 2.0^-10) * sum(abs.(qh .* k)) + 3hf * sum(abs, k)) for k in ks)
                r = maximum(sc) - minimum(sc) + 2δ
                ε = exp(2δ + u * r * (1 + nc)) * (1 + u)^(4 + 5nc) - 1
                gN = γ(2n + 2nc + 2)
                E = (1 + ε) * (1 + 4u) * (1 + (1 + 2.0^-10) * gN) - 1
                E′ = (1 + ε) * (1 + γ(n + nc + 2)) - 1
                w = exp.(sc .- maximum(sc))
                Z = sum(w)
                pw = w ./ Z
                for d in 1:hd
                    vs = [vv[row(j) + d] for j in first:last]
                    bound = ((E + E′) * sum(pw .* abs.(vs)) + (1 + 3gN) * hf * sum(abs, vs) / Z) / (1 - E′)
                    err = abs(got[h * hd + d, t + 1] - oh[h * hd + d])
                    ok &= err <= bound
                    worst[] = max(worst[], err / bound)
                end
            end
        end
        return ok
    end
    full = findfirst(k -> k[1][1].block isa A.Attention && iszero(A.spec(k[1][1].block).window), m.kinds)
    windowed = findfirst(k -> k[1][1].block isa A.Attention && A.spec(k[1][1].block).window == 64, m.kinds)
    # Groups that end before 64 and after it, one that crosses it, chunks past the window.
    for kind in (full, windowed), (p, T) in ((56, 16), (60, 16), (56, 9), (57, 12), (0, 16), (120, A.SHORT_MAX), (130, 13))
        @test check(kind, p, T)
    end
    println("attention of 9 to SHORT_MAX positions: largest error ", worst[], " of the bound")
    release!(st)
    release!(m)
end

# The Float64 qwen35 forward pass of bench/remeasure, for the output of the final norm.
@testmodule Qwen35F64 begin
    using AnviLLM, GGUFForge
    include(joinpath(pkgdir(AnviLLM), "bench", "remeasure", "qwen35_f64_math.jl"))
end

@testitem "a 21-token prompt with chunk = 512 equals the Float64 forward pass where the chunk is capped at SHORT_MAX" setup = [Dev, Qwen4Random, Qwen35F64] begin
    using AnviLLM, GGUFForge, Random

    if AnviLLM.has_chunk_matmul(DEV_BACKEND)
        @test_skip "$DEV_BACKEND has_chunk_matmul: a chunk of 512 runs whole there, so this item tests nothing new"
    else
        # Random weights: the zeros of the plain synthetic file make every logit zero.
        f = randomize!(first(AnviLLM.synthetic_ggufs(Val(:qwen35))), Xoshiro(3))
        m = load_model(f, DevArray; warm = false, nctx = 64)
        st = ModelState(m, DevArray; nctx = 64, chunk = 512, cache_k = F32Format(), cache_v = F32Format())
        st1 = ModelState(m, DevArray; nctx = 64, cache_k = F32Format(), cache_v = F32Format())
        try
            @test st.pre.chunk == AnviLLM.SHORT_MAX
            toks = Int32.(mod.(7 .* (1:21) .+ 3, 500))
            n = m.nembd
            V = m.output.w.M
            # Float64 reference: the final norm's output at the last position, and the logits from it.
            h64 = Qwen35F64.reference_hidden(f, toks; verbose = false)[:, end]
            W = Qwen35F64.weight_rows(f, haskey(f.index, "output.weight") ? "output.weight" : "token_embd.weight", 0:(V - 1))   # n × V
            want = W' * h64
            @test maximum(abs, want) > 0.1

            # A chunk of 512 requested runs as two chunks of at most SHORT_MAX = 16 positions, the last one partial;
            # `st.pre.h` then holds the last chunk's hidden states. `forward!` runs the same tokens one position at a time.
            got = Array(prefill!(st, m, toks))
            nlast = length(toks) % AnviLLM.SHORT_MAX
            h = Float64.(Array(view(st.pre.h, ((nlast - 1) * n + 1):(nlast * n))))
            for (p, t) in enumerate(toks)
                forward!(st1, m, t, p - 1)
            end
            got1 = Array(st1.logits)
            h1 = Float64.(Array(AnviLLM.step_hidden(st1, m)))

            # Bounded: the output head's product from the hidden state the run produced,
            #   |logit_v - W_v . h64| <= sum_k |W_vk| |h_k - h64_k| + gamma sum_k |W_vk h_k|,
            # gamma = (n + 8) u / (1 - (n + 8) u), u = 2^-24: the n products and sums in Float32, and up to eight more
            # roundings per weight, which the kernels form from a block's scale and quantized values (the reference
            # dequantizes the same bytes in Float32). Not bounded: the error of the hidden state itself through the
            # layers (the delta nets' recurrence and attention): it is required to be at most twice the one-position path's error,
            # a measured margin (the two paths differ in summation order only), not a derived bound.
            u = 2.0^-24
            gamma = (n + 8) * u / (1 - (n + 8) * u)
            head_bound(hrun) = abs.(W)' * abs.(hrun .- h64) .+ gamma .* (abs.(W)' * abs.(hrun))
            @test all(isfinite, got)
            @test all(abs.(Float64.(got) .- want) .<= head_bound(h))
            @test all(abs.(Float64.(got1) .- want) .<= head_bound(h1))
            @test maximum(abs.(h .- h64)) <= 2 * maximum(abs.(h1 .- h64)) + 4 * gamma * maximum(abs, h64)
        finally
            release!(st)
            release!(st1)
            release!(m)
        end
    end
end

@testitem "expert offload (Ornith-1.5-35B, real GGUF): prefill and decode logits equal the all-on-device model's bit for bit" tags = [:real_model] setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge, Random

    f = read_gguf(joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf"))
    @test_throws "a prompt chunk needs at least" load_model(f, DevArray; warm = false, expert_cache_mib = 1)

    # The hash of every step's logits: a chunk of 512 positions and one of 88 (routed by expert),
    # 5 positions three times (routed by position; recorded after the first, replayed after) and 1, then
    # 256 greedy tokens, crossing the positions at which attention records a new step.
    function run(m)
        st = ModelState(m, DevArray; nctx = 1024, chunk = 512, prefill_parts = 1)
        h = UInt[]
        logits_hash() = push!(h, hash(reinterpret(UInt32, Array(st.logits))))
        prefill!(st, m, Int32.(rand(MersenneTwister(9), 100:50000, 600)))
        logits_hash()
        for r in 0:2
            prefill!(st, m, Int32.(rand(MersenneTwister(3 + r), 100:50000, 5)), 600 + 5r)
            logits_hash()
        end
        prefill!(st, m, Int32.(rand(MersenneTwister(4), 100:50000, 1)), 615)
        logits_hash()
        greedy!(st)
        tokens = Int[]
        for p in 616:871
            forward!(st, m, p)
            logits_hash()
            greedy!(st)
            push!(tokens, only(Array(st.row)))
        end
        release!(st)
        return h, tokens
    end

    m = load_model(f, DevArray; nctx = 1024)
    expected = run(m)
    release!(m)
    # 3000 MiB hold about a fifth of the experts: the decode evicts and reloads throughout.
    m = load_model(f, DevArray; nctx = 1024, expert_cache_mib = 3000, expert_prefetch = 12)
    got = run(m)
    s = offload_stats(m)
    @test got[2] == expected[2]
    @test got[1] == expected[1]
    @test s.demand_misses > 1000
    @test s.prefetch_used > 0
    @test s.streamed > 0

    # A prompt chunk does not evict the experts it keeps: repeating it finds many of them in place,
    # where evicting by recency would find none (the chunk uses more experts than the cache holds).
    st = ModelState(m, DevArray; nctx = 1024, chunk = 512, prefill_parts = 1)
    chunk = Int32.(rand(MersenneTwister(9), 100:50000, 512))
    prefill!(st, m, chunk)
    reset_offload_stats!(m)
    reset!(st)
    prefill!(st, m, chunk)
    s = offload_stats(m)
    @test s.demand_hits > (s.demand_hits + s.demand_misses) ÷ 20
    release!(st)
    release!(m)
    m = f = nothing
    GC.gc(true)
end

@testitem "expert offload (gemma-4-26B-A4B, real GGUF): prefill and decode logits equal the all-on-device model's bit for bit" tags = [:real_model] setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge, Random

    f = read_gguf(joinpath(MODELS, "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"))
    @test_throws "a prompt chunk needs at least" load_model(f, DevArray; warm = false, expert_cache_mib = 1)

    # The hash of every step's logits: a chunk of 512 positions and one of 88, 5 positions, then 64
    # greedy tokens.
    function run(m)
        st = ModelState(m, DevArray; nctx = 1024, chunk = 512, prefill_parts = 1)
        h = UInt[]
        logits_hash() = push!(h, hash(reinterpret(UInt32, Array(st.logits))))
        prefill!(st, m, Int32.(rand(MersenneTwister(9), 100:50000, 600)))
        logits_hash()
        prefill!(st, m, Int32.(rand(MersenneTwister(3), 100:50000, 5)), 600)
        logits_hash()
        greedy!(st)
        tokens = Int[]
        for p in 605:668
            forward!(st, m, p)
            logits_hash()
            greedy!(st)
            push!(tokens, only(Array(st.row)))
        end
        release!(st)
        return h, tokens
    end

    m = load_model(f, DevArray; nctx = 1024)
    expected = run(m)
    release!(m)
    # 1500 MiB hold about a ninth of the experts: the decode evicts and reloads throughout.
    m = load_model(f, DevArray; nctx = 1024, expert_cache_mib = 1500)
    got = run(m)
    s = offload_stats(m)
    @test got[2] == expected[2]
    @test got[1] == expected[1]
    @test s.demand_misses > 500
    @test s.streamed > 0
    release!(m)
    m = f = nothing
    GC.gc(true)
end

@testitem "expert offload (Ornith-1.5-35B): speculative cycles, rejected drafts included, equal the all-on-device model's bit for bit" tags = [:real_model] setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge, Random

    f = read_gguf(joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf"))
    tok = GGUFTokenizer(f)
    chat = tokenize(tok, "<|im_start|>user\nWrite a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; parse_special = true)
    # Random tokens: the draft head's proposals are mostly rejected, each rejection rolling the
    # recurrent state back to the last position kept.
    prompts = [Int32.(rand(MersenneTwister(9), 100:50000, 100)), chat]

    # The hash of the target's chunk logits of every cycle (3 positions: the last token and 2 drafts, a
    # recorded step after the first of its size) and the tokens chosen. The draft head's experts stay on
    # the device when the target's are offloaded.
    function run(m)
        head = load_draft_head(f, DevArray, m; shared = true)
        st = ModelState(m, DevArray; nctx = 512, chunk = 512, prefill_parts = 1)
        ds = DraftState(head, DevArray; nctx = 512, chunk = 512)
        sp = Speculator(m, head, st, ds; nmax = 2)
        isnothing(m.offload) || reset_offload_stats!(m)
        h = UInt[]
        tokens = Int[]
        accepted = rejected = 0
        for prompt in prompts
            push!(tokens, AnviLLM.start!(sp, prompt))
            push!(h, hash(reinterpret(UInt32, Array(st.logits))))
            for _ in 1:30
                append!(tokens, AnviLLM.cycle!(sp))
                push!(h, hash(reinterpret(UInt32, Array(sp.logits))))
            end
            accepted += sp.accepted
            rejected += sp.drafted - sp.accepted
        end
        release!(sp)
        foreach(release!, (st, ds))
        release!(head)
        return h, tokens, accepted, rejected
    end

    m = load_model(f, DevArray; nctx = 512)
    expected = run(m)
    release!(m)
    @test expected[3] > 0 && expected[4] > 0
    m = load_model(f, DevArray; nctx = 512, expert_cache_mib = 3000)
    got = run(m)
    s = offload_stats(m)
    @test got[2] == expected[2]
    @test got[1] == expected[1]
    @test got[3:4] == expected[3:4]
    @test s.demand_misses > 100
    # Only the verify batches of 3 positions predict (a prompt chunk does not): their prefetches are issued and used.
    @test s.prefetch_issued > 0 && s.prefetch_used > 0
    release!(m)
    m = f = nothing
    GC.gc(true)
end

@testitem "expert offload (Ornith-1.5-35B): a failed or abandoned step leaves the offload usable, release! ends the upload task" tags = [:real_model] setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM, GGUFForge, Random

    f = read_gguf(joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf"))
    m = load_model(f, DevArray; nctx = 256, expert_cache_mib = 6000)
    off = m.offload
    ctr() = Int(Array(off.mail.ctr)[1])

    # The slot table says where each expert is exactly when it is in a slot whose upload has finished,
    # and a slot waiting in `limbo` holds no expert.
    function table_consistent()
        AnviLLM.wait_idle!(off.uploader)
        ok = true
        for key in 0:(length(off.slot_of) - 1)
            s = off.slot_of[key + 1]
            ok &= AnviLLM.table_get(off.mail.tab, key) == (s > 0 ? s - 1 : -1)
        end
        for pool in off.pools, (v, _) in pool.limbo
            ok &= pool.key_of[v] < 0 && pool.pending[v] == 1
        end
        return ok
    end

    # A prompt, then decoded steps: the first is direct and records, the next ones replay.
    function run(m; steps = 12)
        st = ModelState(m, DevArray; nctx = 256, chunk = 512, prefill_parts = 1)
        h = UInt[]
        prefill!(st, m, Int32.(rand(MersenneTwister(1), 100:50000, 20)))
        push!(h, hash(reinterpret(UInt32, Array(st.logits))))
        greedy!(st)
        for p in 20:(20 + steps - 1)
            forward!(st, m, p)
            push!(h, hash(reinterpret(UInt32, Array(st.logits))))
            greedy!(st)
        end
        release!(st)
        return h
    end
    expected = run(m)
    @test off.served == ctr()
    @test table_consistent()

    # With every expert a step asks for in a slot the device does not wait: the host is not asked to
    # answer a break (the hook runs only when an expert asked for is not in the table).
    st = ModelState(m, DevArray; nctx = 256)
    decode3(st) = for p in 0:2
        forward!(st, m, Int32(300 + p), p)
    end
    decode3(st)
    calls = Ref(0)
    off.fault = (event, _) -> event === :before_ack && (calls[] += 1)
    reset!(st)
    reset_offload_stats!(m)
    decode3(st)
    off.fault = nothing
    @test calls[] == 0
    @test offload_stats(m).demand_misses == 0
    release!(st)

    # An exception on the host in the middle of a replayed step: the error reaches the caller, the host's
    # count and the device's agree again, and the next sequence is computed as before.
    st = ModelState(m, DevArray; nctx = 256)
    for p in 0:3
        forward!(st, m, Int32(100 + p), p)
    end
    n = Ref(0)
    off.fault = (event, _) -> event === :before_ack && (n[] += 1) == 7 && error("injected failure")
    @test_throws "injected failure" forward!(st, m, 4)
    off.fault = nothing
    @test off.served == ctr()
    @test !isone(AnviLLM.host_flag(off.mail, AnviLLM.MAIL_ERR))
    @test !isone(AnviLLM.host_flag(off.mail, AnviLLM.MAIL_ABORT))
    release!(st)
    @test run(m) == expected
    @test table_consistent()

    # A device that gives up waiting: the step throws, with no output taken from it.
    off.spin_limit = 1 << 15
    st = ModelState(m, DevArray; nctx = 256)
    for p in 0:3
        forward!(st, m, Int32(100 + p), p)
    end
    off.fault = (event, _) -> event === :before_ack && sleep(1.0)
    @test_throws "gave up waiting" forward!(st, m, 4)
    off.fault = nothing
    off.spin_limit = AnviLLM.MAIL_SPINS
    @test off.served == ctr()
    release!(st)
    @test run(m) == expected
    @test table_consistent()

    # The same for a verify batch: the host fails while it serves a recorded step of 3 positions.
    st = ModelState(m, DevArray; nctx = 256, chunk = 8)
    batch(p) = Int32.(rand(MersenneTwister(77 + p), 100:50000, 3))
    prefill!(st, m, batch(0), 0)
    prefill!(st, m, batch(3), 3)
    n[] = 0
    off.fault = (event, _) -> event === :before_ack && (n[] += 1) == 2 && error("injected failure")
    @test_throws "injected failure" prefill!(st, m, batch(6), 6)
    off.fault = nothing
    @test off.served == ctr()
    release!(st)
    @test run(m) == expected
    @test table_consistent()

    # An expert several positions of a break chose is looked up once: the slot it gets is the one
    # every such position uses.
    AnviLLM.reclaim!(off, true)
    layer = off.layers[1]
    hids = Int32[5, 9, 5, 5, 9, 17, 17, 200]
    hsids = zeros(Int32, length(hids))
    uses = off.uses[layer.base .+ hids .+ 1]
    reset_offload_stats!(m)
    AnviLLM.claim_slots!(off, layer, hids, hsids, length(hids))
    AnviLLM.wait_slots!(off)
    s = offload_stats(m)
    @test s.demand_hits + s.demand_misses == 4
    @test hsids[1] == hsids[3] == hsids[4] && hsids[2] == hsids[5] && hsids[6] == hsids[7]
    @test length(unique(hsids)) == 4
    @test off.uses[layer.base .+ hids .+ 1] == uses .+ [3, 2, 3, 3, 2, 2, 2, 1]
    @test table_consistent()

    # A break over 3 positions that predicts 3 sets of experts for the next layer starts one upload
    # for each distinct expert in no slot that one of them predicts in the first three quarters of its ranks.
    nxt = off.layers[2]
    hpred = Int32[10:17; 14:21; 20:27]
    AnviLLM.reclaim!(off, true)
    best = unique(hpred[(mod.(eachindex(hpred) .- 1, layer.npred) .+ 1) .<= AnviLLM.ahead_ranks(layer)])
    @test length(best) < length(unique(hpred))
    absent = count(e -> off.slot_of[nxt.base + e + 1] == 0, best)
    reset_offload_stats!(m)
    AnviLLM.prefetch_ahead!(off, layer, hpred, 3)
    AnviLLM.wait_idle!(off.uploader)
    s = offload_stats(m)
    @test s.prefetch_requested == absent
    @test s.prefetch_issued == absent
    @test s.prefetch_dropped == 0
    @test table_consistent()

    # Bookkeeping only (the flags are set by hand on an idle device; the device side is covered by the bitwise
    # runs): an expert dropped from the table while the device has already looked up a later break than the one
    # served leaves its slot out of use until the device reports that break done; with the device at the break
    # being served the slot is free at once.
    AnviLLM.reclaim!(off, true)
    pool = first(off.pools)
    held = findall(>=(0), pool.key_of)
    v, w = held[1], held[2]
    served = off.served
    flags(seq, done) = (AnviLLM.set_host_flag!(off.mail, AnviLLM.MAIL_SEQ, Int32(seq)); AnviLLM.set_host_flag!(off.mail, AnviLLM.MAIL_DONE, Int32(done)))
    @test AnviLLM.drop!(off, pool, w)
    @test pool.key_of[w] < 0 && isempty(pool.limbo)
    flags(served + 1, served)
    @test !AnviLLM.drop!(off, pool, v)
    @test pool.limbo == [(Int32(v), Int32(served + 1))] && pool.pending[v] == 1
    AnviLLM.reclaim!(off, false)
    @test length(pool.limbo) == 1
    flags(served + 1, served + 1)
    AnviLLM.reclaim!(off, false)
    @test isempty(pool.limbo) && pool.pending[v] == 0 && pool.head == v
    flags(served, served)
    @test table_consistent()

    @test_throws "the device chose expert" AnviLLM.acquire!(off.layers[1], 256, true)
    @test_throws "the device chose expert" AnviLLM.acquire!(off.layers[1], -1, true)

    # A recorded break publishes the ids of the experts at once (`publish_kernel!`: what runs after it, on the
    # device or the host, sees the break published), and the prediction for the next layer with the wait
    # (`wait_kernel!`), which gives each expert its slot.
    layer = off.layers[1]
    hids = Int32[3, 9, 17, 18, 40, 41, 77, 200]
    hsids = zeros(Int32, length(hids))
    AnviLLM.reclaim!(off, true)
    AnviLLM.claim_slots!(off, layer, hids, hsids, length(hids))
    AnviLLM.wait_slots!(off)
    buf = (ids = DevArray(hids), pred = DevArray(Int32.(1:(layer.npred))), sids = DevArray(zeros(Int32, length(hids))))
    flag(w) = AnviLLM.host_flag(off.mail, w)
    before = ctr()
    off.recording = true
    try
        AnviLLM.offload_publish!(layer, buf, 1)
        devsync()
        @test flag(AnviLLM.MAIL_SEQ) == before + 1
        @test flag(AnviLLM.MAIL_PSEQ) - (before + 1) < 0
        @test Array(view(off.mail.host, (AnviLLM.MAIL_RING + (before + 1) % AnviLLM.MAIL_ENTRIES * AnviLLM.MAIL_ENTRY + 1):(AnviLLM.MAIL_RING + (before + 1) % AnviLLM.MAIL_ENTRIES * AnviLLM.MAIL_ENTRY + length(hids)))) == hids
        AnviLLM.offload_break!(layer, buf, 1)
        devsync()
        @test flag(AnviLLM.MAIL_PSEQ) == before + 1
        @test Array(buf.sids) == hsids
    finally
        off.recording = false
        AnviLLM.recover_mailbox!(off)
    end
    @test off.served == ctr()
    @test table_consistent()

    # Uploads under way when the model is released finish first, and the task ends.
    st = ModelState(m, DevArray; nctx = 256)
    for p in 0:5
        forward!(st, m, Int32(200 + p), p)
    end
    task = off.uploader.task
    release!(st)
    release!(m)
    @test istaskdone(task)
    @test !istaskfailed(task)
    GC.gc(true)
end

@testitem "moe_offloaded! publishes the router's choice, then runs what overlaps the wait, then waits" begin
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
    function calls_in_order!(out, e, names)
        e isa Expr || return out
        e.head === :call && e.args[1] in names && push!(out, e.args[1])
        foreach(a -> calls_in_order!(out, a, names), e.args)
        return out
    end
    src = Meta.parseall(read(joinpath(pkgdir(AnviLLM), "src", "blocks.jl"), String))
    def = find_def(src, :moe_offloaded!)
    @test !isnothing(def)
    @test calls_in_order!(Symbol[], def, (:offload_publish!, :overlap, :offload_break!)) == [:offload_publish!, :overlap, :offload_break!]
end

@testitem "upload task: a slot is reported filled only after its own event completes, and no more than MAX_INFLIGHT uploads are under way" skip = Threads.nthreads() < 2 begin
    using AnviLLM

    struct FakeBackend end
    mutable struct FakeEvent
        done::Bool
        records::Int
    end
    struct FakeDevice <: AbstractVector{UInt8}
        copies::Threads.Atomic{Int}
    end
    Base.size(::FakeDevice) = (0,)
    const EVENTS = FakeEvent[]
    AnviLLM.spawn_on_device(f, ::FakeBackend) = Threads.@spawn f()
    AnviLLM.event_create(::FakeBackend) = (ev = FakeEvent(false, 0); push!(EVENTS, ev); ev)
    AnviLLM.event_record!(::FakeBackend, ev::FakeEvent) = (ev.records += 1; ev.done = false; nothing)
    AnviLLM.event_done(::FakeBackend, ev::FakeEvent) = ev.done
    const RELEASED = Any[]
    AnviLLM.upload_stream!(::FakeBackend) = :upload_stream
    AnviLLM.release_upload_stream!(::FakeBackend, s) = (push!(RELEASED, s); nothing)
    AnviLLM.event_destroy!(::FakeBackend, ev::FakeEvent) = nothing
    AnviLLM.copy_to_device_async!(d::FakeDevice, offset::Integer, src::Ptr, nbytes::Integer) = (Threads.atomic_add!(d.copies, 1); nothing)

    nreq = AnviLLM.MAX_INFLIGHT + 2
    copies = Threads.Atomic{Int}(0)
    pool = AnviLLM.ExpertPool(FakeDevice(copies), FakeDevice(copies), 32, 16, nreq + 2, 1)
    tab = fill(Int32(-1), nreq)
    u = AnviLLM.Uploader(FakeBackend(), tab)
    src = zeros(UInt8, 16)
    function settle(cond)
        t0 = time_ns()
        while !cond() && time_ns() - t0 < 5 * 10^9
            sleep(0.01)
        end
        return cond()
    end
    @test settle(() -> length(EVENTS) == AnviLLM.MAX_INFLIGHT)
    for i in 1:nreq
        pool.pending[i] = 1
        AnviLLM.submit!(u, AnviLLM.UploadRequest(pool, i, i - 1, pointer(src), pointer(src), pointer(src), 16, 16, 16, true), true)
    end
    # `MAX_INFLIGHT` experts are under way; none is reported filled while its event is pending, and no
    # further expert is started.
    @test settle(() -> copies[] == 3 * AnviLLM.MAX_INFLIGHT)
    sleep(0.2)
    @test copies[] == 3 * AnviLLM.MAX_INFLIGHT
    @test all(==(-1), tab) && all(==(1), pool.pending[1:nreq])
    # The first expert's event completes: only that slot is reported, and the next expert is started.
    EVENTS[1].done = true
    @test settle(() -> tab[1] == 0)
    @test tab[2] == -1 && pool.pending[2] == 1
    @test settle(() -> copies[] == 3 * (AnviLLM.MAX_INFLIGHT + 1))
    # An event completing out of order does not report its slot before the earlier ones.
    EVENTS[3].done = true
    sleep(0.2)
    @test tab[3] == -1
    t0 = time_ns()
    while u.outstanding[] > 0 && time_ns() - t0 < 10 * 10^9
        foreach(ev -> ev.done = true, EVENTS)
        sleep(0.005)
    end
    @test u.outstanding[] == 0
    @test tab == Int32.(0:(nreq - 1))
    @test all(==(0), pool.pending[1:nreq])
    AnviLLM.close_uploader!(u)
    @test istaskdone(u.task) && !istaskfailed(u.task)
    @test RELEASED == [:upload_stream]
end

@testitem "upload task: uploads fetched ahead stay AHEAD_INFLIGHT deep, and a demanded one is started at once" skip = Threads.nthreads() < 2 begin
    using AnviLLM

    struct FakeBackend end
    mutable struct FakeEvent
        done::Bool
    end
    struct FakeDevice <: AbstractVector{UInt8}
        copies::Threads.Atomic{Int}
    end
    Base.size(::FakeDevice) = (0,)
    const EVENTS = FakeEvent[]
    AnviLLM.spawn_on_device(f, ::FakeBackend) = Threads.@spawn f()
    AnviLLM.event_create(::FakeBackend) = (ev = FakeEvent(false); push!(EVENTS, ev); ev)
    AnviLLM.event_record!(::FakeBackend, ev::FakeEvent) = (ev.done = false; nothing)
    AnviLLM.event_done(::FakeBackend, ev::FakeEvent) = ev.done
    AnviLLM.event_destroy!(::FakeBackend, ev) = nothing
    AnviLLM.copy_to_device_async!(d::FakeDevice, offset::Integer, src::Ptr, nbytes::Integer) = (Threads.atomic_add!(d.copies, 1); nothing)

    copies = Threads.Atomic{Int}(0)
    pool = AnviLLM.ExpertPool(FakeDevice(copies), FakeDevice(copies), 32, 16, 12, 1)
    tab = fill(Int32(-1), 12)
    u = AnviLLM.Uploader(FakeBackend(), tab)
    src = zeros(UInt8, 16)
    settle(cond) = (
        t0 = time_ns(); while !cond() && time_ns() - t0 < 5 * 10^9
            sleep(0.01)
        end; cond()
    )
    request(i, demand) = AnviLLM.submit!(u, AnviLLM.UploadRequest(pool, i, i - 1, pointer(src), pointer(src), pointer(src), 16, 16, 16, demand), demand)
    for i in 1:6
        pool.pending[i] = 1
        request(i, false)
    end
    @test settle(() -> copies[] == 3 * AnviLLM.AHEAD_INFLIGHT)
    sleep(0.2)
    @test copies[] == 3 * AnviLLM.AHEAD_INFLIGHT
    pool.pending[7] = 1
    request(7, true)
    @test settle(() -> copies[] == 3 * (AnviLLM.AHEAD_INFLIGHT + 1))
    t0 = time_ns()
    while u.outstanding[] > 0 && time_ns() - t0 < 10 * 10^9
        foreach(ev -> ev.done = true, EVENTS)
        sleep(0.005)
    end
    @test u.outstanding[] == 0
    AnviLLM.close_uploader!(u)
end

@testitem "register_range! registers a host range once for all its users and unregisters it after the last" begin
    using AnviLLM

    struct FakeBackend end
    const CALLS = Symbol[]
    AnviLLM.host_register!(::FakeBackend, ptr::Ptr, nbytes::Integer) = (push!(CALLS, :register); nothing)
    AnviLLM.host_unregister!(::FakeBackend, ptr::Ptr) = (push!(CALLS, :unregister); nothing)

    p = Ptr{UInt8}(UInt(0x1000))
    AnviLLM.register_range!(FakeBackend(), p, 64)
    AnviLLM.register_range!(FakeBackend(), p, 64)
    @test CALLS == [:register]
    AnviLLM.unregister_range!(FakeBackend(), p)
    @test CALLS == [:register]
    AnviLLM.unregister_range!(FakeBackend(), p)
    @test CALLS == [:register, :unregister]
    @test !haskey(AnviLLM.REGISTERED, p)
end

@testitem "warm_mailbox! frees the arrays it allocates" setup = [Dev] skip = (Threads.nthreads() < 2 || get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu") begin
    using AnviLLM

    m = load_model(first(AnviLLM.synthetic_ggufs(Val(:qwen35moe))), DevArray; warm = false, nctx = 64, expert_cache_mib = 64)
    held = Any[]
    function to_device(x)
        a = DevArray(x)
        push!(held, a)
        return a
    end
    # A freed device array's reference to its memory throws when read: `buf` of a ROCArray, `data` of a CuArray or MtlArray.
    isfreed(a) = try
        getfield(a, hasfield(typeof(a), :buf) ? :buf : :data)[]
        false
    catch
        true
    end
    DevArray === Array || @test !isfreed(DevArray(zeros(Float32, 4)))
    AnviLLM.warm_mailbox!(m.offload, to_device)
    @test !isempty(held)
    @test all(isfreed, held)
    release!(m)
end

@testitem "read_split_gguf joins shards into one tensor namespace and fails fast on a bad set" begin
    using AnviLLM, GGUFForge
    import GGUFForge: write_gguf, read_gguf, tensor_data, raw_tensor_bytes

    dir = mktempdir()
    shard(k, n) = joinpath(dir, "m-$(lpad(k, 5, '0'))-of-$(lpad(n, 5, '0')).gguf")
    a = Float32.(reshape(1:12, 3, 4)); b = Float32.(1:7); c = Float32.(reshape(1:6, 2, 3)); d = Float32[42]
    function write_shards(; no = [0, 1, 2], count = [3, 3, 3], tensors = 4, names = ["a", "b", "c", "d"], alignment = nothing)
        sets = [["a" => a, "d" => d], ["b" => b], ["c" => c]]
        for k in 1:3
            kvs = Pair{String, Any}[]
            k == 1 && push!(kvs, "general.architecture" => "test", "general.alignment" => UInt32(32))
            push!(kvs, "split.no" => UInt16(no[k]), "split.count" => UInt16(count[k]))
            k == 1 && push!(kvs, "split.tensors.count" => Int32(tensors))
            write_gguf(shard(k, 3), kvs, Pair{String, AbstractArray}[sets[k]...])
        end
    end
    write_shards()
    f = read_split_gguf(shard(1, 3))
    @test f.metadata["general.architecture"] == "test"
    @test sort(GGUFForge.tensor_names(f)) == ["a", "b", "c", "d"]
    @test tensor_data(f, "a") == a && tensor_data(f, "b") == b && tensor_data(f, "c") == c && tensor_data(f, "d") == d
    @test raw_tensor_bytes(f, "c") == raw_tensor_bytes(read_gguf(shard(3, 3)), "c")
    @test typeof(raw_tensor_bytes(f, "b")) == typeof(raw_tensor_bytes(read_gguf(shard(2, 3)), "b"))
    # A single file reads as `read_gguf` does.
    single = write_gguf(joinpath(dir, "one.gguf"), Pair{String, Any}["general.architecture" => "test"], Pair{String, AbstractArray}["a" => a])
    @test tensor_data(read_split_gguf(single), "a") == a

    @test_throws "open the first shard" read_split_gguf(shard(2, 3))
    rm(shard(3, 3))
    @test_throws "shard 3 of 3 is missing" read_split_gguf(shard(1, 3))
    write_shards(no = [0, 2, 1])
    @test_throws "has split.no = 2 and split.count = 3; expected 1 and 3" read_split_gguf(shard(1, 3))
    write_shards(count = [3, 3, 4])
    @test_throws "split.count = 4; expected 2 and 3" read_split_gguf(shard(1, 3))
    write_shards(tensors = 5)
    @test_throws "hold 4 tensors; split.tensors.count says 5" read_split_gguf(shard(1, 3))
    write_shards()
    cp(shard(2, 3), joinpath(dir, "renamed.gguf"))
    # Shard 1 under a name that is not a shard name.
    cp(shard(1, 3), joinpath(dir, "first.gguf"))
    @test_throws "its name is not" read_split_gguf(joinpath(dir, "first.gguf"))
    # The same tensor in two shards.
    write_gguf(shard(2, 3), Pair{String, Any}["split.no" => UInt16(1), "split.count" => UInt16(3)], Pair{String, AbstractArray}["a" => a])
    @test_throws "tensor a is in more than one shard" read_split_gguf(shard(1, 3))
end

@testitem "parse_override_kv reads llama.cpp's KEY=TYPE:VALUE list and fails fast on a malformed one" begin
    using AnviLLM

    @test parse_override_kv("tokenizer.ggml.pre=str:inkling2") == ["tokenizer.ggml.pre" => "inkling2"]
    o = parse_override_kv("a.n=int:-3,a.x=float:0.5,a.b=bool:false,a.s=str:x=y:z")
    @test o == ["a.n" => -3, "a.x" => 0.5, "a.b" => false, "a.s" => "x=y:z"]
    @test typeof.(last.(o)) == [Int64, Float64, Bool, String]
    @test parse_override_kv("a.s=str:") == ["a.s" => ""]
    @test_throws "malformed metadata override \"tokenizer.ggml.pre\": expected KEY=TYPE:VALUE" parse_override_kv("tokenizer.ggml.pre")
    @test_throws "malformed metadata override \"=str:x\"" parse_override_kv("=str:x")
    @test_throws "malformed metadata override \"k=inkling2\"" parse_override_kv("k=inkling2")
    @test_throws "unknown type \"string\" in metadata override \"k=string:x\" (known: int, float, bool, str)" parse_override_kv("k=string:x")
    @test_throws "metadata override \"k=int:1.5\": \"1.5\" is not a valid int" parse_override_kv("k=int:1.5")
    @test_throws "\"yes\" is not a valid bool" parse_override_kv("k=bool:yes")
    @test_throws "\"x\" is not a valid float" parse_override_kv("a.n=int:1,k=float:x")
    # Fields split as llama.cpp's parse_csv_row: a quoted field holds commas, "" in it is a quote, a quote later in a
    # field is text.
    @test parse_override_kv("\"a.s=str:x,y\",b.n=int:2") == ["a.s" => "x,y", "b.n" => 2]
    @test parse_override_kv("\"a.s=str:say \"\"hi\"\"\"") == ["a.s" => "say \"hi\""]
    @test parse_override_kv("a.s=str:\"x") == ["a.s" => "\"x"]
    @test parse_override_kv("a.n=int:1,a.n=int:2") == ["a.n" => 1, "a.n" => 2]
end

@testitem "apply_override_kv! keeps each key's kind, refuses arrays, and applies the first of a repeated key" begin
    using AnviLLM

    file() = Dict{String, Any}("a.n" => UInt32(5), "a.f" => 1.0f0, "a.b" => true, "a.s" => "x", "a.arr" => ["t"])
    md = AnviLLM.apply_override_kv!(file(), parse_override_kv("a.n=int:8192,a.f=float:2,a.b=bool:false,a.s=str:y,new.k=str:z"))
    @test md == Dict{String, Any}("a.n" => 8192, "a.f" => 2.0, "a.b" => false, "a.s" => "y", "a.arr" => ["t"], "new.k" => "z")
    @test AnviLLM.apply_override_kv!(file(), parse_override_kv("a.n=int:1,a.n=int:2,new.k=bool:true,new.k=str:w"))["a.n"] == 1
    @test AnviLLM.apply_override_kv!(file(), parse_override_kv("new.k=bool:true,new.k=str:w"))["new.k"] === true
    @test_throws "metadata override of a.n: the file's value is a UInt32 (int), the override a Float64 (float)" AnviLLM.apply_override_kv!(file(), parse_override_kv("a.n=float:8192"))
    @test_throws "metadata override of a.b: the file's value is a Bool (bool), the override a Int64 (int)" AnviLLM.apply_override_kv!(file(), parse_override_kv("a.b=int:1"))
    @test_throws "metadata override of a.n: the file's value is a UInt32 (int), the override a Bool (bool)" AnviLLM.apply_override_kv!(file(), parse_override_kv("a.n=bool:true"))
    @test_throws "metadata override of a.f: the file's value is a Float32 (float), the override a String (str)" AnviLLM.apply_override_kv!(file(), parse_override_kv("a.f=str:2"))
    @test_throws "metadata override of a.arr: the file's value is an array (Vector{String}), which cannot be overridden" AnviLLM.apply_override_kv!(file(), parse_override_kv("a.arr=str:t"))
    # Nothing is set unless every override can be.
    md = file()
    @test_throws "metadata override of a.n" AnviLLM.apply_override_kv!(md, parse_override_kv("a.s=str:y,a.n=float:1"))
    @test md == file()
end

@testitem "read_split_gguf's override_kv changes the metadata, and so the tokenizer chosen" begin
    using AnviLLM, GGUFForge

    tokens = [string(c) for c in AnviLLM.BYTE_CHARS]
    dir = mktempdir()
    path = GGUFForge.write_gguf(
        joinpath(dir, "t.gguf"), Pair{String, Any}[
            "general.architecture" => "test", "tokenizer.ggml.model" => "gpt2", "tokenizer.ggml.pre" => "llama-bpe",
            "tokenizer.ggml.tokens" => tokens, "tokenizer.ggml.token_type" => fill(Int32(1), length(tokens)),
            "tokenizer.ggml.merges" => String[], "tokenizer.ggml.bos_token_id" => UInt32(0), "tokenizer.ggml.eos_token_id" => UInt32(1),
        ], Pair{String, AbstractArray}["a" => Float32[1]]
    )
    @test_throws "AnviLLM has no pre-tokenizer for tokenizer.ggml.pre = \"llama-bpe\"" GGUFTokenizer(read_split_gguf(path))
    f = read_split_gguf(path; override_kv = parse_override_kv("tokenizer.ggml.pre=str:inkling2,general.x=int:7"))
    @test f.metadata["tokenizer.ggml.pre"] == "inkling2" && f.metadata["general.x"] === 7
    @test GGUFTokenizer(f).pre == AnviLLM.PRE_LLAMA4
    @test GGUFTokenizer(read_split_gguf(path; override_kv = parse_override_kv("tokenizer.ggml.pre=str:qwen35"))).pre == AnviLLM.PRE_QWEN35
    # The file itself is unchanged.
    @test read_split_gguf(path).metadata["tokenizer.ggml.pre"] == "llama-bpe"
end

@testitem "weight upload infers the array type it returns" begin
    using AnviLLM, StrictMode

    @test StrictMode.assert_enabled()
    l = AnviLLM.WeightLoader(Array)
    @test l isa AnviLLM.WeightLoader{Type{Array}}
    bytes = collect(UInt8, 1:64)
    pieces = [view(bytes, 1:32), view(bytes, 33:64)]
    for T in (UInt8, UInt32, Float32)
        types = (typeof(l), Type{T}, typeof(pieces))
        @test Base.return_types(AnviLLM.upload, types) == [Vector{T}]
        fs = findings(AnviLLM.upload, types; guarantees = (:typestable,))
        @test !isempty(fs) && all(f -> f.status === :pass, fs)
    end
    @test reinterpret(UInt8, AnviLLM.upload(l, UInt32, pieces)) == bytes
end

@testitem "a BF16 expert of 65536 is refused when read from the file where the tile products split weights; elsewhere it loads" setup = [Dev] begin
    using AnviLLM, GGUFForge, KernelAbstractions

    # A backend whose pinned host memory is plain host memory, for the store off a splitting device.
    struct HostOnly <: KernelAbstractions.Backend end
    AnviLLM.host_alloc(::HostOnly, ::Type{T}, n, coherent::Bool = false) where {T} = Vector{T}(undef, n)
    AnviLLM.host_free(::HostOnly, ::Vector) = nothing

    # One routed layer of 4 BF16 experts; value 2 of expert 2's down matrix (value 4098 of the tensor) is 65536.
    K, M, E = 64, 32, 4
    md = Dict{String, Any}("general.architecture" => "qwen35moe", "qwen35moe.block_count" => UInt32(1))
    bf16 = AnviLLM.BF16_DTYPE
    f0 = AnviLLM.synthetic_gguf(
        md, [
            ("blk.0.ffn_gate_exps.weight", bf16, [K, M, E]), ("blk.0.ffn_up_exps.weight", bf16, [K, M, E]),
            ("blk.0.ffn_down_exps.weight", bf16, [M, K, E]),
        ]
    )
    reinterpret(UInt16, GGUFForge.raw_tensor_bytes(f0, "blk.0.ffn_down_exps.weight"))[4099] = 0x4780
    f = read_gguf(AnviLLM.write_synthetic_gguf(joinpath(mktempdir(), "bf16-experts.gguf"), f0))
    len = K * M * 2
    counts = ones(Int, 1, E)
    read2(store) = (AnviLLM.read_expert!(store, AnviLLM.source(store, 1, 2), len, len, len, store.staging[1]); store.staging[1])
    request = (; key = 2, gate_len = len, up_len = len, down_len = len)
    backend = AnviLLM.weight_backend(DevArray)
    if AnviLLM.has_mma_tile(backend)
        @test Threads.nthreads() >= 2  # the offload uploads on a second thread
        # Without a store: every expert, at load.
        @test_throws "blk.0.ffn_down_exps.weight holds the BF16 value 65536.0 at value 4098 (0-based); weights the tile products take must lie below 65504 in magnitude" AnviLLM.ExpertOffload(f, DevArray, 1 << 20)
        # The host tier, as `fill_tiers!` reads it.
        store = AnviLLM.ExpertStore(f, counts; backend, vram_static_bytes = 0, host_bytes = 1 << 20)
        @test_throws "blk.0.ffn_down_exps.weight, expert 2, holds the BF16 value 65536.0 at value 2 (0-based)" AnviLLM.ExpertOffload(f, DevArray, 1 << 20; store)
        # The disk tier, as the read task reads a miss: its error reaches the caller waiting for the upload.
        store = AnviLLM.ExpertStore(f, counts; backend, vram_static_bytes = 0, host_bytes = 0)
        off, plan = AnviLLM.ExpertOffload(f, DevArray, 1 << 20; store)
        try
            pool = plan.layers[1][4]
            r = AnviLLM.ReadRequest(pool, 1, 2, AnviLLM.source(store, 1, 2), len, len, len, true, Int(time_ns()))
            AnviLLM.submit_read!(off.uploader, r, true)
            @test_throws "blk.0.ffn_down_exps.weight, expert 2, holds the BF16 value 65536.0 at value 2 (0-based)" AnviLLM.wait_idle!(off.uploader)
        finally
            AnviLLM.release_offload!(off)
        end
    else
        store = AnviLLM.ExpertStore(f, counts; backend = HostOnly(), vram_static_bytes = 0, host_bytes = 0)
        try
            @test store.bf16 == [(nothing, nothing, nothing)]
            @test isnothing(AnviLLM.check_read_bf16(store, request, read2(store)))
        finally
            AnviLLM.close_store!(store)
        end
    end
end

@testmodule PageCache begin
    using AnviLLM, GGUFForge, KernelAbstractions, Mmap

    struct HostOnly <: KernelAbstractions.Backend end
    AnviLLM.host_alloc(::HostOnly, ::Type{T}, n, coherent::Bool = false) where {T} = Vector{T}(undef, n)
    AnviLLM.host_free(::HostOnly, ::Vector) = nothing

    const PAGE = 4096

    # Whether each page of `map`, a mapping of a file, is in the page cache.
    function resident_pages(map)
        v = zeros(UInt8, cld(length(map), PAGE))
        iszero(ccall(:mincore, Cint, (Ptr{Cvoid}, Csize_t, Ptr{UInt8}), map, length(map), v)) || error("mincore failed")
        return isodd.(v)
    end

    advise(path, advice) = open(io -> ccall(:posix_fadvise, Cint, (Cint, Int64, Int64, Cint), fd(io), 0, 0, advice), path)

    # A new temporary directory on a file system that drops a file's pages on request, outside the package; `nothing` when
    # neither `tempdir()` nor /var/tmp is one (a tmpfs keeps every page in memory).
    function disk_dir()
        for parent in unique([tempdir(), "/var/tmp"])
            isdir(parent) || continue
            dir = mktempdir(parent)
            path = joinpath(dir, "probe")
            write(path, zeros(UInt8, PAGE))
            open(io -> ccall(:fsync, Cint, (Cint,), fd(io)), path, "r+")
            map = Mmap.mmap(path, Vector{UInt8})
            iszero(advise(path, 4)) && !any(resident_pages(map)) && (finalize(map); return dir)
            finalize(map)
            rm(dir; recursive = true)
        end
        return nothing
    end

    # A qwen35moe file of `E` BF16 experts of one 64 x 32 matrix per tensor (4096 bytes), written and synced to `dir`.
    function expert_file(dir, E)
        K, M = 64, 32
        md = Dict{String, Any}("general.architecture" => "qwen35moe", "qwen35moe.block_count" => UInt32(1))
        bf16 = AnviLLM.BF16_DTYPE
        f0 = AnviLLM.synthetic_gguf(
            md, [
                ("blk.0.ffn_gate_exps.weight", bf16, [K, M, E]), ("blk.0.ffn_up_exps.weight", bf16, [K, M, E]),
                ("blk.0.ffn_down_exps.weight", bf16, [M, K, E]),
            ]
        )
        path = AnviLLM.write_synthetic_gguf(joinpath(dir, "experts.gguf"), f0)
        open(io -> ccall(:fsync, Cint, (Cint,), fd(io)), path, "r+")
        return path, K * M * 2
    end

    # Whether each page of expert `e`'s gate, up and down bytes (`len` each) is in the page cache, in that order.
    function resident(map, store, e, len)
        src = AnviLLM.source(store, 1, e)
        r = resident_pages(map)
        return [r[p + 1] for at in (src.gate, src.up, src.down) for p in (at ÷ PAGE):((at + len - 1) ÷ PAGE)]
    end
end

@testitem "a second read of a disk-tier expert does not drop the file's pages" setup = [PageCache] begin
    using AnviLLM, GGUFForge, Mmap
    using .PageCache: HostOnly, disk_dir, expert_file, advise, resident

    dir = disk_dir()
    if isnothing(dir)
        @test_skip "no temporary directory on a file system that drops pages (tempdir(), /var/tmp)"
    else
        path, len = expert_file(dir, 4)
        store = AnviLLM.ExpertStore(read_gguf(path), ones(Int, 1, 4); backend = HostOnly(), vram_static_bytes = 0, host_bytes = 0)
        map = Mmap.mmap(path, Vector{UInt8})
        try
            src = AnviLLM.source(store, 1, 2)
            @test iszero(advise(path, 4))
            @test !any(resident(map, store, 2, len)) # the file system drops pages on request
            AnviLLM.read_expert!(store, src, len, len, len, store.staging[1])
            @test all(resident(map, store, 2, len))
            AnviLLM.read_expert!(store, src, len, len, len, store.staging[1])
            @test all(resident(map, store, 2, len))
        finally
            finalize(map)
            AnviLLM.close_store!(store)
            rm(dir; recursive = true)
        end
    end
end

@testitem "the disk tier keeps at most its cap of pages, dropping the least recently read expert's" setup = [PageCache] begin
    using AnviLLM, GGUFForge, Mmap
    using .PageCache: HostOnly, disk_dir, expert_file, advise, resident

    dir = disk_dir()
    if isnothing(dir)
        @test_skip "no temporary directory on a file system that drops pages (tempdir(), /var/tmp)"
    else
        path, len = expert_file(dir, 8)
        f = read_gguf(path)
        @test_throws "disk_cache_bytes = -1 must not be negative" AnviLLM.ExpertStore(f, ones(Int, 1, 8); backend = HostOnly(), vram_static_bytes = 0, host_bytes = 0, disk_cache_bytes = -1)
        store = AnviLLM.ExpertStore(f, ones(Int, 1, 8); backend = HostOnly(), vram_static_bytes = 0, host_bytes = 0, disk_cache_bytes = 2 * 3 * len)
        map = Mmap.mmap(path, Vector{UInt8})
        try
            r(e) = resident(map, store, e, len)
            read(e) = AnviLLM.read_expert!(store, AnviLLM.source(store, 1, e), len, len, len, store.staging[1])
            @test iszero(advise(path, 4))
            @test !any(r(1)) # the file system drops pages on request
            # Experts 1, 3, 5 and 7 share no page, whatever the tensors' alignment.
            read(1)
            read(3)
            @test all(r(1)) && all(r(3))
            read(1) # a second read under the cap keeps the pages; expert 3 is now the least recently read
            @test all(r(1)) && store.cached_bytes == 2 * 3 * len
            read(5) # over the cap: expert 3 goes
            @test store.cached_bytes <= store.disk_cache_bytes
            @test !any(r(3)) && all(r(1)) && all(r(5))
            read(7)
            @test store.cached_bytes <= store.disk_cache_bytes
            @test !any(r(1)) && all(r(5)) && all(r(7))
            # Expert 6 is the next in the file after 5: evicting 5 keeps the page they share, and drops the one it shares
            # with expert 4, which is not cached.
            @test !iszero(AnviLLM.source(store, 1, 6).gate % PageCache.PAGE) # each tensor's experts straddle pages
            read(6) # over the cap: expert 5 goes
            @test all(r(6)) && all(r(7))
            @test r(5) == repeat([false, true], 3)
            # Release drops the cached experts' pages.
            AnviLLM.close_store!(store)
            @test !any(r(6)) && !any(r(7))
        finally
            finalize(map)
            AnviLLM.close_store!(store)
            rm(dir; recursive = true)
        end
    end
end

@testitem "fits_with_reserve refuses what would leave less than DEVICE_RESERVE free" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") == "cpu" begin
    using AnviLLM
    # `fits_with_reserve` reclaims the pool's cache before it reads the free memory; do the same first
    # so that the cache of earlier items does not count as used.
    GC.gc(true)
    AnviLLM.reclaim_device_memory!(DEV_BACKEND)
    free = AnviLLM.free_device_memory(DEV_BACKEND)
    @test free isa Integer && free > AnviLLM.DEVICE_RESERVE
    @test !AnviLLM.fits_with_reserve(DEV_BACKEND, free - AnviLLM.DEVICE_RESERVE + 2^20)[1]
    @test AnviLLM.fits_with_reserve(DEV_BACKEND, 0)[1]
end

@testitem "check_fits names the free memory and the reserve" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") == "cpu" begin
    using AnviLLM
    # 272 MB of tensors: uploading them would drop the free memory by far more than the tolerance below.
    f = AnviLLM.synthetic_gguf(Dict{String, Any}(), [("a", :Q4_K, [256, 7]), ("b", :Q8_0, [64, 4_000_000])])
    # `speculator` makes the need exceed the free memory, so no reserve can be left.
    # `check_fits` collects garbage and reclaims the pool's cache before it answers no; do the same first so that
    # the memory it frees does not count as a change.
    GC.gc(true)
    AnviLLM.reclaim_device_memory!(DEV_BACKEND)
    before = AnviLLM.free_device_memory(DEV_BACKEND)
    @test_throws "must stay free" AnviLLM.check_fits(f, DEV_BACKEND; speculator = before + 2^20)
    @test_throws "$(round(AnviLLM.DEVICE_RESERVE / 2^30; digits = 2)) GiB must stay free" AnviLLM.check_fits(f, DEV_BACKEND; speculator = before + 2^20)
    # Nothing was uploaded; the tolerance covers other processes' allocations in between.
    GC.gc(true)
    AnviLLM.reclaim_device_memory!(DEV_BACKEND)
    @test abs(before - AnviLLM.free_device_memory(DEV_BACKEND)) < 64 * 2^20
end
