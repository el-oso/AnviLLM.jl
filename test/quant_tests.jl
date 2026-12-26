@testitem "Q4_K correctness (Ornith, real GGUF)" tags = [:real_model] setup = [RefCPU, Dev] begin
    using GGUFForge, Random

    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")

    f = read_gguf(ORNITH)
    words, dtype, K, M = load_expert_weights(f, "blk.5.ffn_down_exps.weight")
    @test dtype === :Q4_K
    @test (K, M) == (512, 2048)
    w = DevArray(words)

    rng = MersenneTwister(21)
    idsh = Int32[3, 40, 130, 250]
    x = DevArray(randn(rng, Float32, K))
    ids = DevArray(idsh)
    y = devzeros(Float32, M * length(idsh))
    AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, x, ids, K, M, 0)
    devsync()
    yh = Array(y)
    xh = Array(x)

    maxrel = maximum(
        let ref = ref_row_q4k(words, Int(e), r, K, M, xh), got = Float64(yh[(i - 1) * M + r + 1])
            abs(got - ref) / abs(ref)
        end
            for (i, e) in enumerate(idsh), r in (0, 1, 1000, M - 1)
    )
    @test maxrel < 1.0e-4
end

@testitem "Q6_K correctness (Ornith, real GGUF)" tags = [:real_model] setup = [RefCPU, Dev] begin
    using GGUFForge, Random

    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")

    f = read_gguf(ORNITH)
    words, dtype, K, M = load_expert_weights(f, "blk.0.ffn_down_exps.weight")
    @test dtype === :Q6_K
    @test (K, M) == (512, 2048)
    w = DevArray(words)

    rng = MersenneTwister(22)
    idsh = Int32[5, 60, 140, 230]
    x = DevArray(randn(rng, Float32, K))
    ids = DevArray(idsh)
    y = devzeros(Float32, M * length(idsh))
    AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), y, w, x, ids, K, M, 0)
    devsync()
    yh = Array(y)
    xh = Array(x)

    maxrel = maximum(
        let ref = ref_row_q6k(words, Int(e), r, K, M, xh), got = Float64(yh[(i - 1) * M + r + 1])
            abs(got - ref) / abs(ref)
        end
            for (i, e) in enumerate(idsh), r in (0, 1, 1000, M - 1)
    )
    @test maxrel < 1.0e-4
end

@testitem "Q4_0, Q8_0 and F32 correctness (gemma-4, Ornith, real GGUF)" tags = [:real_model] setup = [RefCPU, Dev] begin
    using GGUFForge, Random

    const GEMMA = joinpath(MODELS, "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")

    rng = MersenneTwister(31)
    # (file, tensor, ggml type, oracle, expert ids): an expert tensor whose K = 704 is not a
    # multiple of 256, and dense tensors as the NE=1 case.
    for (path, name, dtype, ref, idsh) in (
            (GEMMA, "blk.0.ffn_down_exps.weight", :Q4_0, ref_row_q4_0, Int32[3, 40, 127]),
            (GEMMA, "blk.0.ffn_gate.weight", :Q4_0, ref_row_q4_0, Int32[0]),
            (ORNITH, "blk.0.ffn_gate_inp.weight", :Float32, ref_row_f32, Int32[0]),
        )
        f = read_gguf(path)
        wh, dt, K, M = load_expert_weights(f, name)
        @test dt === dtype
        fmt = quant_format(dt)
        w = DevArray(wh)
        x = DevArray(randn(rng, Float32, K))
        ids = DevArray(idsh)
        y = devzeros(Float32, M * length(idsh))
        matvec_gather!(fmt, y, w, x, ids, K, M, 0)
        devsync()
        yh = Array(y)
        xh = Array(x)
        maxrel = maximum(
            let r0 = ref(wh, Int(e), r, K, M, xh), got = Float64(yh[(i - 1) * M + r + 1])
                abs(got - r0) / abs(r0)
            end
                for (i, e) in enumerate(idsh), r in (0, 1, M ÷ 2, M - 1)
        )
        @test maxrel < 1.0e-4

        # Routed variant: each slot scaled by its routing weight and summed into `yout`.
        rw = Float32.(eachindex(idsh)) ./ length(idsh)
        ystage = devzeros(Float32, M * length(idsh))
        yout = devzeros(Float32, M)
        matvec_gather_routed!(fmt, ystage, yout, w, x, ids, DevArray(rw), K, M, 0)
        devsync()
        expect = sum(rw[i] .* yh[((i - 1) * M + 1):(i * M)] for i in eachindex(idsh))
        @test maximum(abs.(Array(yout) .- expect)) <= 1.0e-5 * maximum(abs.(expect))
    end
end

@testitem "every format agrees with ggml's C dequantizers (real GGUF)" tags = [:real_model] setup = [GGMLRef, Dev] begin
    using GGUFForge, Random

    rng = MersenneTwister(41)
    for (file, name, idsh) in (
            ("Ornith-1.5-35B-Q4_K_M.gguf", "blk.5.ffn_down_exps.weight", Int32[3, 200]),
            ("Ornith-1.5-35B-Q4_K_M.gguf", "blk.0.ffn_down_exps.weight", Int32[7, 255]),
            ("Ornith-1.5-35B-Q4_K_M.gguf", "blk.0.ffn_gate_inp.weight", Int32[0]),
            ("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "blk.0.ffn_down_exps.weight", Int32[1, 127]),
            ("davidau/Qwen3.8-27B-Turbo-Brilliance-50X-RI-NEO-MAX-MTP-Q4_K_M.gguf", "output.weight", Int32[0]),
        )
        isfile(joinpath(MODELS, file)) || continue  # skip model files absent on this machine (e.g. davidau/)
        f = read_gguf(joinpath(MODELS, file))
        wh, dt, K, M = load_expert_weights(f, name)
        fmt = quant_format(dt)
        rowbytes = (K ÷ block_elems(fmt)) * block_bytes(fmt)
        raw = GGUFForge.raw_tensor_bytes(f, name)
        x = randn(rng, Float32, K)
        y = devzeros(Float32, M * length(idsh))
        matvec_gather!(fmt, y, DevArray(wh), DevArray(x), DevArray(idsh), K, M, 0)
        yh = Array(y)
        rows = ((i, e, r) for (i, e) in enumerate(idsh) for r in (0, 1, M ÷ 2, M - 1))
        ref = [ggml_row_dot(raw, dt, Int(e) * M + r, K, rowbytes, x) for (i, e, r) in rows]
        got = [Float64(yh[(i - 1) * M + r + 1]) for (i, e, r) in rows]
        @test maximum(abs.(got .- ref)) <= 1.0e-5 * maximum(abs.(ref))
    end
end

@testitem "fuzz: random shapes and weights, every format, against ggml" setup = [GGMLRef, Dev] begin
    using Random

    # Byte offsets of each format's f16 scale fields within a block; random bytes there
    # could be Inf or NaN, so they are overwritten with finite values in [0.5, 1).
    f16_fields = Dict(:Q4_K => (0, 2), :Q5_K => (0, 2), :Q6_K => (208,), :Q4_0 => (0,), :Q8_0 => (0,))
    rng = MersenneTwister(2026)
    bf16 = Symbol("Core.BFloat16")
    for dtype in (:Q4_K, :Q5_K, :Q6_K, :Q4_0, :Q8_0, :Float32, bf16), trial in 1:6
        fmt = quant_format(dtype)
        be = block_elems(fmt)
        bb = block_bytes(fmt)
        K = be * rand(rng, 1:(be == 256 ? 23 : 190))
        M = rand(rng, 1:300)
        ne = 4
        nb = ne * M * (K ÷ be)
        raw = rand(rng, UInt8, nb * bb)
        if dtype === :Float32
            raw = collect(reinterpret(UInt8, randn(rng, Float32, nb * be)))
        elseif dtype === bf16
            raw = collect(reinterpret(UInt8, map(v -> UInt16(reinterpret(UInt32, v) >> 16), randn(rng, Float32, nb * be))))
        else
            for b in 0:(nb - 1), off in f16_fields[dtype]
                h = reinterpret(UInt16, Float16(0.5 + 0.5 * rand(rng)))
                raw[b * bb + off + 1] = h % UInt8
                raw[b * bb + off + 2] = (h >> 8) % UInt8
            end
        end
        T = AnviLLM.weight_eltype(fmt)
        w = DevArray(collect(reinterpret(T, raw)))
        nu = rand(rng, 1:3)
        idsh = Int32.(rand(rng, 0:(ne - 1), nu))
        xstride = rand(rng, Bool) ? 0 : K
        x = randn(rng, Float32, iszero(xstride) ? K : nu * K)
        y = devzeros(Float32, M * nu)
        matvec_gather!(fmt, y, w, DevArray(x), DevArray(idsh), K, M, xstride)
        yh = Array(y)
        rowbytes = (K ÷ be) * bb
        ref = [ggml_row_dot(raw, dtype, Int(e) * M + r, K, rowbytes, view(x, ((i - 1) * xstride + 1):((i - 1) * xstride + K))) for (i, e) in enumerate(idsh) for r in 0:(M - 1)]
        err = maximum(abs.(Float64.(yh) .- ref)) / maximum(abs.(ref))
        @test err <= 1.0e-5
        err > 1.0e-5 && @info "fuzz mismatch" dtype K M nu idsh xstride err
    end
end

@testitem "Q4_K at large K (two rows per pass) and few rows (split K), against ggml" setup = [GGMLRef, Dev] begin
    using Random

    rng = MersenneTwister(2027)
    fmt = quant_format(:Q4_K)
    be, bb = block_elems(fmt), block_bytes(fmt)
    # Odd row counts leave the last pass with one row; M = 7 also splits each row's chunks
    # across segments.
    for (K, M) in ((8192, 301), (17408, 1025), (17408, 7))
        nb = M * (K ÷ be)
        raw = rand(rng, UInt8, nb * bb)
        for b in 0:(nb - 1), off in (0, 2)
            h = reinterpret(UInt16, Float16(0.5 + 0.5 * rand(rng)))
            raw[b * bb + off + 1] = h % UInt8
            raw[b * bb + off + 2] = (h >> 8) % UInt8
        end
        x = randn(rng, Float32, K)
        y = devzeros(Float32, M)
        matvec_gather!(fmt, y, DevArray(collect(reinterpret(AnviLLM.weight_eltype(fmt), raw))), DevArray(x), DevArray(Int32[0]), K, M, 0)
        ref = [ggml_row_dot(raw, :Q4_K, r, K, (K ÷ be) * bb, x) for r in 0:(M - 1)]
        @test maximum(abs.(Float64.(Array(y)) .- ref)) / maximum(abs.(ref)) <= 1.0e-5
    end
end

@testitem "Q6_K gate+up fusion (Ornith, real GGUF)" tags = [:real_model] setup = [RefCPU, Dev] begin
    using GGUFForge, Random

    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")

    # Ornith pairs no two Q6_K tensors, so this fuses two different layers' down tensors.
    f = read_gguf(ORNITH)
    wa, da, K, M = load_expert_weights(f, "blk.0.ffn_down_exps.weight")
    wb, db, Kb, Mb = load_expert_weights(f, "blk.1.ffn_down_exps.weight")
    @test da === :Q6_K && db === :Q6_K
    @test (Kb, Mb) == (K, M)
    w1 = DevArray(wa)
    w2 = DevArray(wb)

    rng = MersenneTwister(25)
    idsh = Int32[7, 64, 129, 255]
    nu = length(idsh)
    x = DevArray(randn(rng, Float32, K))
    ids = DevArray(idsh)
    y1 = devzeros(Float32, M * nu)
    y2 = devzeros(Float32, M * nu)
    matvec_gather2!(Q6KFormat(), y1, y2, w1, w2, x, ids, K, M, 0)
    devsync()
    y1h = Array(y1)
    y2h = Array(y2)
    xh = Array(x)

    maxrel = maximum(
        let ref = ref_row_q6k(wh, Int(e), r, K, M, xh), got = Float64(yh[(i - 1) * M + r + 1])
            abs(got - ref) / abs(ref)
        end
            for (wh, yh) in ((wa, y1h), (wb, y2h)), (i, e) in enumerate(idsh), r in (0, 1, 1000, M - 1)
    )
    @test maxrel < 1.0e-4

    s1 = devzeros(Float32, M * nu)
    s2 = devzeros(Float32, M * nu)
    matvec_gather!(Q6KFormat(), s1, w1, x, ids, K, M, 0)
    matvec_gather!(Q6KFormat(), s2, w2, x, ids, K, M, 0)
    devsync()
    @test y1h == Array(s1)
    @test y2h == Array(s2)
end

@testitem "load-time fusion of tensors sharing an input (gemma-4, Ornith, real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge, Random

    rng = MersenneTwister(31)
    # Each fused matvec must reproduce every tensor's own matvec exactly, slot by slot.
    function check_fused(f, names, idsh, nu)
        w, dt, K, Ms = load_fused_weights(f, names)
        fmt = quant_format(dt)
        Mt = sum(Ms)
        x = DevArray(randn(rng, Float32, K))
        ids = DevArray(idsh)
        y = devzeros(Float32, Mt * nu)
        matvec_gather!(fmt, y, DevArray(w), x, ids, K, Mt, 0)
        yh = Array(y)
        off = 0
        for (n, M) in zip(names, Ms)
            wj, dj, Kj, Mj = load_expert_weights(f, n)
            @test (dj, Kj, Mj) == (dt, K, M)
            yj = devzeros(Float32, M * nu)
            matvec_gather!(fmt, yj, DevArray(wj), x, ids, K, M, 0)
            yjh = Array(yj)
            @test all(yh[s * Mt + off .+ (1:M)] == yjh[s * M .+ (1:M)] for s in 0:(nu - 1))
            off += M
        end
        return nothing
    end

    gemma = read_gguf(joinpath(MODELS, "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"))
    check_fused(gemma, ["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"], Int32[0], 1)
    check_fused(gemma, ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"], Int32[0], 1)

    ornith = read_gguf(joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf"))
    check_fused(ornith, ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"], Int32[3, 0, 255, 77, 128, 9, 200, 41], 8)

    @test_throws "cannot fuse blk.0.ffn_down.weight" load_fused_weights(gemma, ["blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"])
    @test_throws "no tensors to fuse" load_fused_weights(gemma, String[])
end

@testitem "Q4_K gate+up fusion (Ornith, real GGUF)" tags = [:real_model] setup = [RefCPU, Dev] begin
    using GGUFForge, Random

    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")

    f = read_gguf(ORNITH)
    wg, dg, K, M = load_expert_weights(f, "blk.5.ffn_gate_exps.weight")
    wu, du, Ku, Mu = load_expert_weights(f, "blk.5.ffn_up_exps.weight")
    @test dg === :Q4_K && du === :Q4_K
    @test (K, M) == (2048, 512) && (Ku, Mu) == (K, M)
    w1 = DevArray(wg)
    w2 = DevArray(wu)

    rng = MersenneTwister(24)
    idsh = Int32[7, 64, 129, 255]
    nu = length(idsh)
    x = DevArray(randn(rng, Float32, K))
    ids = DevArray(idsh)
    y1 = devzeros(Float32, M * nu)
    y2 = devzeros(Float32, M * nu)
    AnviLLM.matvec_gather2!(AnviLLM.Q4KFormat(), y1, y2, w1, w2, x, ids, K, M, 0)
    devsync()
    y1h = Array(y1)
    y2h = Array(y2)
    xh = Array(x)

    # Against the scalar ggml-translation oracle, for both outputs.
    maxrel = maximum(
        let ref = ref_row_q4k(wh, Int(e), r, K, M, xh), got = Float64(yh[(i - 1) * M + r + 1])
            abs(got - ref) / abs(ref)
        end
            for (wh, yh) in ((wg, y1h), (wu, y2h)), (i, e) in enumerate(idsh), r in (0, 1, 300, M - 1)
    )
    @test maxrel < 1.0e-4

    # Against the unfused kernel: the same lane tiling, loads and reduction order, so
    # the fused results are identical, not merely close.
    s1 = devzeros(Float32, M * nu)
    s2 = devzeros(Float32, M * nu)
    AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), s1, w1, x, ids, K, M, 0)
    AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), s2, w2, x, ids, K, M, 0)
    devsync()
    @test y1h == Array(s1)
    @test y2h == Array(s2)
end

@testitem "routing-weight-fused matvec, slot count varies at runtime (Ornith, real GGUF)" tags = [:real_model] setup = [RefCPU, Dev] begin
    using GGUFForge, Random

    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")

    f = read_gguf(ORNITH)
    w4h, _, K4, M4 = load_expert_weights(f, "blk.5.ffn_down_exps.weight")
    w6h, _, K6, M6 = load_expert_weights(f, "blk.0.ffn_down_exps.weight")
    w4 = DevArray(w4h)
    w6 = DevArray(w6h)
    rng = MersenneTwister(25)

    # Two slot counts in one process: the combine kernel takes the slot count as a plain
    # argument, so the second count must give correct results on the same compiled kernel.
    for (nu, idsh) in ((4, Int32[3, 40, 130, 250]), (6, Int32[0, 9, 77, 128, 200, 255]))
        ids = DevArray(idsh)
        rwh = rand(rng, Float32, nu)
        rw = DevArray(rwh)
        for (wh, w, K, M, ref_row) in ((w4h, w4, K4, M4, ref_row_q4k), (w6h, w6, K6, M6, ref_row_q6k))
            xh = randn(rng, Float32, K)
            x = DevArray(xh)
            ystage = devzeros(Float32, M * nu)
            yout = devzeros(Float32, M)
            if wh isa Vector{UInt32}
                AnviLLM.matvec_gather_routed!(AnviLLM.Q4KFormat(), ystage, yout, w, x, ids, rw, K, M, 0)
            else
                AnviLLM.matvec_gather_routed!(AnviLLM.Q6KFormat(), ystage, yout, w, x, ids, rw, K, M, 0)
            end
            devsync()
            youth = Array(yout)
            maxrel = maximum(
                let ref = sum(Float64(rwh[i]) * ref_row(wh, Int(e), r, K, M, xh) for (i, e) in enumerate(idsh)),
                        got = Float64(youth[r + 1])
                    abs(got - ref) / abs(ref)
                end
                    for r in (0, 1, 1000, M - 1)
            )
            @test maxrel < 1.0e-4
        end
    end
end

# Every ggml weight type AnviLLM reads, as `GGUFForge.tensor_meta` names it, with its format.
@testsnippet Formats begin
    const FORMATS = (
        :Float32 => F32Format(), Symbol("Core.BFloat16") => BF16Format(), :Float16 => F16Format(),
        :Q4_0 => Q4_0Format(), :Q4_1 => Q4_1Format(), :Q5_0 => Q5_0Format(), :Q5_1 => Q5_1Format(), :Q8_0 => Q8_0Format(),
        :Q2_K => Q2KFormat(), :Q3_K => Q3KFormat(), :Q4_K => Q4KFormat(), :Q5_K => Q5KFormat(), :Q6_K => Q6KFormat(),
        :IQ4_NL => IQ4_NLFormat(), :IQ4_XS => IQ4_XSFormat(), :MXFP4 => MXFP4Format(), :TQ1_0 => TQ1_0Format(), :TQ2_0 => TQ2_0Format(),
        :IQ2_XXS => IQ2_XXSFormat(), :IQ2_XS => IQ2_XSFormat(), :IQ2_S => IQ2_SFormat(), :IQ3_XXS => IQ3_XXSFormat(), :IQ3_S => IQ3_SFormat(),
        :IQ1_S => IQ1_SFormat(), :IQ1_M => IQ1_MFormat(),
    )
    const FLOAT_TYPES = (:Float32, :Float16, Symbol("Core.BFloat16"))
    # ggml's enum for a type name.
    ggml_type(dtype) = getfield(GGUFForge, Symbol("GGML_TYPE_", dtype === :Float32 ? "F32" : dtype === :Float16 ? "F16" : dtype === Symbol("Core.BFloat16") ? "BF16" : dtype))
    # A GGUF with one `M`-row tensor `name` of type `t` holding `bytes`, in memory.
    function memory_gguf(name, t, K, M, bytes)
        info = GGUFForge.GGUFTensorInfo(name, [K, M], t, UInt64(0))
        return GGUFForge.GGUFFile(Dict{String, Any}(), [info], Dict(name => 1), @view(bytes[1:end]), UInt32(32))
    end
end

@testitem "format selection from ggml type, and failing fast on a type without one" setup = [Formats] begin
    using GGUFForge

    for (t, fmt) in FORMATS
        @test quant_format(t) === fmt
        @test iszero(block_elems(fmt) % GGUFForge.ggml_blck_size(ggml_type(t)))
        @test block_bytes(fmt) == GGUFForge.ggml_type_size(ggml_type(t)) * (block_elems(fmt) ÷ GGUFForge.ggml_blck_size(ggml_type(t)))
    end
    @test isnothing(quant_format(:Q8_1))

    f = memory_gguf("blk.0.attn_q.weight", GGUFForge.GGML_TYPE_Q8_1, 32, 2, zeros(UInt8, 72))
    @test_throws "no kernel for ggml type Q8_1 (tensor blk.0.attn_q.weight)" load_expert_weights(f, "blk.0.attn_q.weight")
    @test_throws "no kernel for ggml type Q8_1 (tensor blk.0.attn_q.weight)" AnviLLM.check_formats(f)
    @test isnothing(AnviLLM.check_formats(memory_gguf("w", GGUFForge.GGML_TYPE_IQ1_S, 256, 1, zeros(UInt8, 50))))
end

@testitem "every format dequantizes as ggml does, bit for bit (random blocks, ggml-quantized values)" setup = [Formats, GGMLRef, Dev] begin
    using GGUFForge, Random

    # Random bytes cover every codebook entry and scale value; a NaN or infinite scale makes
    # ggml's and AnviLLM's values NaN alike (`isequal`). ggml's own quantization of random
    # values gives the scales real tensors have; the types ggml cannot quantize without an
    # importance matrix are left to the random bytes and the real tensors.
    rng = MersenneTwister(2026)
    needs_imatrix = (:IQ2_XXS, :IQ2_XS, :IQ1_S)
    for (dtype, fmt) in FORMATS
        be, bb = block_elems(fmt), block_bytes(fmt)
        nsb = 4
        K = be * nsb
        M = 96
        rowbytes = nsb * bb
        raw = rand(rng, UInt8, M * rowbytes)
        if dtype in FLOAT_TYPES
            raw = AnviLLM.ggml_quantize(ggml_type(dtype), randn(rng, Float32, K, M))
        elseif dtype === :MXFP4
            # Exponents of 2^-28 to 2^22: the products with a value of up to 12 stay finite.
            for b in 0:(M * nsb - 1)
                raw[b * bb + 1] = rand(rng, 100:150)
            end
        end
        sources = [("random bytes", raw)]
        dtype in needs_imatrix || dtype in FLOAT_TYPES ||
            push!(sources, ("ggml-quantized", AnviLLM.ggml_quantize(ggml_type(dtype), randn(rng, Float32, K, M))))
        for (what, bytes) in sources
            w = DevArray(collect(reinterpret(AnviLLM.weight_eltype(fmt), bytes)))
            rows = Int32.(0:(M - 1))
            out = devzeros(Float32, K * M)
            dequant_rows!(fmt, out, w, DevArray(rows), K)
            got = Array(out)
            ref = vcat((ggml_row(bytes, dtype, r * rowbytes, K, rowbytes) for r in 0:(M - 1))...)
            nbad = count(!isequal(a, b) for (a, b) in zip(got, ref))
            @test iszero(nbad)
            iszero(nbad) || @info "dequantization mismatch" dtype what nbad
            # The matvec sums in another order, within rounding of ggml's values.
            x = randn(rng, Float32, K)
            y = devzeros(Float32, M)
            matvec_gather!(fmt, y, w, DevArray(x), DevArray(Int32[0]), K, M, 0)
            refy = [ggml_row_dot(bytes, dtype, r, K, rowbytes, x) for r in 0:(M - 1)]
            finite = isfinite.(refy)
            err = maximum(abs.(Float64.(Array(y))[finite] .- refy[finite])) / maximum(abs.(refy[finite]))
            @test err <= 1.0e-5
            err <= 1.0e-5 || @info "matvec mismatch" dtype what err
        end
    end
end

@testitem "IQ codebook grids match ggml-common.h" begin
    # The header of the llama.cpp checkout whose libggml-base the tests call.
    header = joinpath(dirname(dirname(dirname(AnviLLM.libggml_base()))), "ggml", "src", "ggml-common.h")
    src = read(header, String)
    tables = Dict{String, Vector{UInt64}}()
    for m in eachmatch(r"GGML_TABLE_BEGIN\((\w+), (\w+), (\w+)\)\n(.*?)GGML_TABLE_END\(\)"s, src)
        get!(tables, m.captures[2], [parse(UInt64, h.match) for h in eachmatch(r"0x[0-9a-fA-F]+", m.captures[4])])
    end
    for (grid, name) in (
            (AnviLLM.IQ2XXS_GRID, "iq2xxs_grid"), (AnviLLM.IQ2XS_GRID, "iq2xs_grid"), (AnviLLM.IQ2S_GRID, "iq2s_grid"),
            (AnviLLM.IQ3XXS_GRID, "iq3xxs_grid"), (AnviLLM.IQ3S_GRID, "iq3s_grid"), (AnviLLM.IQ1S_GRID, "iq1s_grid"),
        )
        @test collect(UInt64, grid) == tables[name]
    end
end

# Real tensors of the formats the GGUF files in ANVILLM_TEST_FORMAT_MODELS (default
# `MODELS/formats`) hold: small models in many quantizations, such as mradermacher's
# Qwen3-0.6B-i1-GGUF files and Qwen's qwen2.5-0.5b-instruct-fp16.gguf.
@testitem "every format on real tensors agrees with ggml (small GGUF files)" tags = [:real_model] setup = [Formats, GGMLRef, Dev] begin
    using GGUFForge, Random

    dir = get(ENV, "ANVILLM_TEST_FORMAT_MODELS", joinpath(MODELS, "formats"))
    files = isdir(dir) ? filter(endswith(".gguf"), readdir(dir; join = true)) : String[]
    isempty(files) && @info "no GGUF files in $dir; set ANVILLM_TEST_FORMAT_MODELS"
    rng = MersenneTwister(8)
    seen = Set{Symbol}()
    for path in files
        f = read_gguf(path)
        names = GGUFForge.tensor_names(f)
        # The first three 2-D tensors of each type.
        picks = Dict{Symbol, Vector{String}}()
        for name in names
            meta = GGUFForge.tensor_meta(f, name)
            length(meta.dims) == 2 && push!(get!(picks, meta.dtype, String[]), name)
        end
        for (dtype, tensors) in picks, name in tensors[1:min(3, end)]
            fmt = quant_format(dtype)
            push!(seen, dtype)
            wh, _, K, M = load_expert_weights(f, name)
            raw = GGUFForge.raw_tensor_bytes(f, name)
            rowbytes = K ÷ block_elems(fmt) * block_bytes(fmt)
            rows = Int32.(unique([0, 1, M ÷ 2, M - 1]))
            out = devzeros(Float32, K * length(rows))
            dequant_rows!(fmt, out, DevArray(wh), DevArray(rows), K)
            got = Array(out)
            nbad = sum(count(!isequal(a, b) for (a, b) in zip(view(got, ((i - 1) * K + 1):(i * K)), ggml_row(raw, dtype, Int(r) * rowbytes, K, rowbytes))) for (i, r) in enumerate(rows))
            @test iszero(nbad)
            iszero(nbad) || @info "dequantization mismatch" path name dtype nbad
            x = randn(rng, Float32, K)
            y = devzeros(Float32, M)
            matvec_gather!(fmt, y, DevArray(wh), DevArray(x), DevArray(Int32[0]), K, M, 0)
            refy = [ggml_row_dot(raw, dtype, Int(r), K, rowbytes, x) for r in rows]
            err = maximum(abs.(Float64.(Array(y))[rows .+ 1] .- refy)) / maximum(abs.(refy))
            @test err <= 1.0e-5
        end
    end
    @info "formats seen on real tensors" sort!(collect(seen))
end

@testitem "grid padding away from 65536-thread multiples" begin
    pg = AnviLLM.padded_groups
    @test pg(256, 256) == 257    # exactly 65536 threads
    @test pg(253, 256) == 257    # 768 below
    @test pg(1024, 64) == 1025
    @test pg(512, 256) == 513    # 131072 threads
    @test pg(264, 256) == 264    # just above: unchanged
    @test pg(200, 256) == 200    # far below: unchanged
    @test pg(8, 256) == 8
end

@testitem "launch argument validation" tags = [:real_model] setup = [Dev] begin
    using GGUFForge, OffsetArrays

    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")

    f = read_gguf(ORNITH)
    wh, _, K, M = load_expert_weights(f, "blk.5.ffn_down_exps.weight")
    @test wh isa Vector{UInt32}
    @test n_experts(Q4KFormat(), wh, K, M) == 256
    @test_throws "not a whole number" n_experts(Q4KFormat(), wh, K, M + 1)
    @test_throws "multiple of 256" n_experts(Q4KFormat(), wh, K + 1, M)
    w6h, _, K6, M6 = load_expert_weights(f, "blk.0.ffn_down_exps.weight")
    @test n_experts(Q6KFormat(), w6h, K6, M6) == 256

    w = DevArray(wh)
    x = devzeros(Float32, K)
    ids = DevArray(Int32[3, 40])
    y = devzeros(Float32, 2M)

    # Shape arguments are checked on the host before anything is dispatched.
    @test_throws "multiple of 256" AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, x, ids, K + 1, M, 0)
    @test_throws "multiple of 4" AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, x, ids, K, M, 2)
    @test_throws "not a whole number" AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, x, ids, K, M + 1, 0)
    @test_throws "x has" AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, x, ids, K, M, K)
    @test_throws "y has" AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, x, DevArray(Int32[1, 2, 3]), K, M, 0)
    @test_throws "at least one" AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, x, DevArray(Int32[]), K, M, 0)
    @test_throws "rw has" AnviLLM.matvec_gather_routed!(AnviLLM.Q4KFormat(), y, devzeros(Float32, M), w, x, ids, DevArray(Float32[1]), K, M, 0)
    @test_throws "yout has" AnviLLM.matvec_gather_routed!(AnviLLM.Q4KFormat(), y, devzeros(Float32, M - 1), w, x, ids, DevArray(Float32[1, 1]), K, M, 0)
    @test_throws "same experts" AnviLLM.matvec_gather2!(AnviLLM.Q4KFormat(), y, y, w, DevArray(wh[1:(end - 36)]), x, ids, K, M, 0)
    # A buffer of the wrong element type has the right byte count but the wrong indexing.
    w8 = DevArray(Vector{UInt8}(reinterpret(UInt8, wh)))
    @test_throws "Q4KFormat weights must be a buffer of UInt32, got UInt8" AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w8, x, ids, K, M, 0)
    @test_throws "Q6KFormat weights must be a buffer of UInt8, got UInt32" AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), y, w, x, ids, K, M, 0)
    @test_throws "buffer of UInt32" AnviLLM.matvec_gather2!(AnviLLM.Q4KFormat(), y, y, w, w8, x, ids, K, M, 0)

    # Expert ids: in range is silent, out of range names the offending entry.
    @test isnothing(check_expert_ids(ids, 256))
    @test_throws "ids[2] = 256" check_expert_ids(DevArray(Int32[3, 256]), 256)
    @test_throws "ids[1] = -1" check_expert_ids(Int32[-1], 256)

    # Non-dense storage is refused at dispatch: the kernels' pointer arithmetic assumes
    # contiguous 1-based storage.
    xo = OffsetArray(zeros(Float32, K), -1)
    @test_throws MethodError AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, xo, ids, K, M, 0)
    @test_throws MethodError AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, view(zeros(Float32, 2K), 1:2:2K), ids, K, M, 0)
end

@testitem "every contract implementation passed @verify" begin
    const TC = AnviLLM.TypeContracts
    impls = unique((e.contract, e.T) for e in TC.contract_signatures(AnviLLM))
    @test (AnviLLM.AbstractQuantFormat, Q4KFormat) in impls
    @test (AnviLLM.AbstractTokenizer, GGUFTokenizer) in impls
    for (I, T) in impls
        @test TC.verified_trait(I, T) isa TC.Implemented
    end
end

@testitem "AbstractQuantFormat contract: interface + StrictMode (Ornith, real GGUF)" tags = [:real_model] setup = [Dev] begin
    using GGUFForge, Random, StrictMode

    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")

    f = read_gguf(ORNITH)
    wq4h, _, K4, M4 = load_expert_weights(f, "blk.5.ffn_down_exps.weight")
    wq6h, _, K6, M6 = load_expert_weights(f, "blk.0.ffn_down_exps.weight")
    wq4 = DevArray(wq4h)
    wq6 = DevArray(wq6h)

    rng = MersenneTwister(31)
    idsh = Int32[3, 40, 130, 250]
    nu = length(idsh)
    ids = DevArray(idsh)
    x4 = DevArray(randn(rng, Float32, K4))
    x6 = DevArray(randn(rng, Float32, K6))
    y4 = devzeros(Float32, M4 * nu)
    y6 = devzeros(Float32, M6 * nu)
    rw = DevArray(rand(rng, Float32, nu))
    ystage4 = devzeros(Float32, M4 * nu)
    yout4 = devzeros(Float32, M4)
    ystage6 = devzeros(Float32, M6 * nu)
    yout6 = devzeros(Float32, M6)

    # With checks disabled every StrictMode guarantee macro expands to the bare call, and such
    # a run is indistinguishable from a clean one, so the gate first proves it is armed.
    @test StrictMode.assert_enabled()

    # Interface surface + return-type check (TypeContracts, via @verify in src/contracts.jl)
    # already ran at precompile time for both formats; this re-asserts it holds for the
    # live module and layers StrictMode's per-call guarantees on top, against real GGUF
    # weight data rather than type-level signatures alone. Only the type-stability verdict
    # gates (throws). The allocation-freedom and owned-scratch verdicts are value-free IR
    # heuristics that report (warn) instead, and both fire on every `matvec_gather*!` call:
    # the KernelAbstractions/AMDGPU dispatch path allocates on the host (a few KB per launch,
    # see bench/results). The AllocCheck proof tier (StrictModeTest) cannot be installed in
    # this environment: AllocCheck 0.2 requires LLVM.jl 9, AMDGPU 2.8 requires LLVM.jl 10.
    @verify_strict Q4KFormat begin
        AnviLLM.matvec_gather!(Q4KFormat(), y4, wq4, x4, ids, K4, M4, 0)
        AnviLLM.matvec_gather_routed!(Q4KFormat(), ystage4, yout4, wq4, x4, ids, rw, K4, M4, 0)
    end
    @verify_strict Q6KFormat begin
        AnviLLM.matvec_gather!(Q6KFormat(), y6, wq6, x6, ids, K6, M6, 0)
        AnviLLM.matvec_gather_routed!(Q6KFormat(), ystage6, yout6, wq6, x6, ids, rw, K6, M6, 0)
    end
    @test true   # @verify_strict throws on a type-stability violation; reaching here is the pass
end

@testitem "host dispatch code: inlining of small @inline helpers" setup = [Dev] begin
    using StrictMode, KernelAbstractions

    # `tiling` and `default_reduction_width` (src/quant/common.jl) are marked `@inline`
    # and called from every kernel launch's host setup path; this confirms the compiler
    # actually eliminates them rather than leaving a real call behind. `@assert_vectorized`
    # and `spill_report`/`register_report` (SIMD register-blocked kernel tools) have
    # nothing to check here — the host launch code is scalar grid/group-size arithmetic
    # plus one kernel dispatch, not a SIMD loop, so those checks don't apply to this code
    # shape.
    @test StrictMode.assert_enabled()   # a disabled run would expand the asserts to bare calls
    backend = DEV_BACKEND
    @assert_inlined AnviLLM.default_reduction_width(backend)
    @assert_inlined AnviLLM.tiling(80, backend)
    @test true   # @assert_inlined throws on failure; reaching here is the pass
end

# Placed last in this file, and tagged, so it runs after everything else that shares this
# package's test workers: a device-side GPU Kernel Exception is the point of this test, and
# leaves a leaked `SharedSignalPool` signal behind on this toolchain (observed independently
# of this test, in ordinary correctness runs too) — isolating it to the end of the run keeps
# that leak from landing in front of an unrelated test item on a reused worker process.
@testitem "matvec launches trap on out-of-range expert ids (no host check)" tags = [:gpu_trap, :real_model] setup = [Dev] begin
    using GGUFForge

    const ORNITH = joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf")

    f = read_gguf(ORNITH)
    w4h, _, K4, M4 = load_expert_weights(f, "blk.5.ffn_down_exps.weight")
    w6h, _, K6, M6 = load_expert_weights(f, "blk.0.ffn_down_exps.weight")
    w4 = DevArray(w4h)
    w6 = DevArray(w6h)
    x4 = devones(Float32, K4)
    x6 = devones(Float32, K6)
    rw = devones(Float32, 2)

    # `check_expert_ids` is deliberately NOT called here: this proves the kernels'
    # own device-side bounds-checked superblock-header loads are a real, independent
    # second line of defense, not just documentation.
    for (run!, zy, zout) in (
            (ids -> AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), devzeros(Float32, 2M4), w4, x4, ids, K4, M4, 0), nothing, nothing),
            (ids -> AnviLLM.matvec_gather_routed!(AnviLLM.Q4KFormat(), devzeros(Float32, 2M4), devzeros(Float32, M4), w4, x4, ids, rw, K4, M4, 0), nothing, nothing),
            (ids -> AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), devzeros(Float32, 2M6), w6, x6, ids, K6, M6, 0), nothing, nothing),
            (ids -> AnviLLM.matvec_gather_routed!(AnviLLM.Q6KFormat(), devzeros(Float32, 2M6), devzeros(Float32, M6), w6, x6, ids, rw, K6, M6, 0), nothing, nothing),
        )
        run!(DevArray(Int32[3, 255]))
        devsync()   # in-range ids must complete without error
        for bad in (Int32[3, 256], Int32[-1, 3], Int32[3, 1_000_000])
            @test_throws DEV_TRAP begin
                run!(DevArray(bad))
                devsync()
            end
        end
    end
    # One slot, which a backend may run with a kernel of its own.
    one!(ids) = AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), devzeros(Float32, M4), w4, x4, ids, K4, M4, 0)
    one!(DevArray(Int32[255]))
    devsync()
    for bad in (Int32[256], Int32[-1], Int32[1_000_000])
        @test_throws DEV_TRAP begin
            one!(DevArray(bad))
            devsync()
        end
    end
end

# The same check on a synthetic expert tensor, which needs no model file.
# The CPU backend has no trap: POCL reads the out-of-range expert outside the buffer and segfaults.
@testitem "matvec launches trap on out-of-range expert ids and the device stays usable (synthetic)" tags = [:gpu_trap] setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") == "cpu" begin
    K, M, nexperts = 256, 4, 256
    w = DevArray(rand(UInt32, nexperts * M * 36))   # Q4_K: 36 words per row of one superblock
    x = devones(Float32, K)
    function run!(ids)
        y = devzeros(Float32, length(ids) * M)
        AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, x, DevArray(ids), K, M, 0)
        return y
    end
    want = Array(run!(Int32[3, 255]))
    devsync()
    for bad in (Int32[3, 256], Int32[-1, 3], Int32[3, 1_000_000])
        @test_throws DEV_TRAP begin
            run!(bad)
            devsync()
        end
        # A launch after the trap runs and gives the same result as before it.
        @test isequal(Array(run!(Int32[3, 255])), want)
    end
end

@testitem "matmul!: every format, partial tiles, against ggml and a Float64 product (real GGUF)" tags = [:real_model] setup = [GGMLRef, Dev] begin
    using GGUFForge, Random

    rng = MersenneTwister(17)
    # Relative error of `matmul!` against the Float64 product of the same dequantized rows.
    # Each check frees the previous one's reference rows (up to 356 MB, through the garbage
    # collector); without `settle_frees!` the small uploads that follow can read back as
    # zeros (DESIGN.md, "Freed memory and zeroed uploads"): 4 of 4 runs failed.
    function relerr(fmt, w, K, M, T, parts)
        AnviLLM.settle_frees!(DEV_BACKEND)
        Wd = devzeros(Float32, M * K)
        dequant_rows!(fmt, Wd, w, DevArray(Int32.(0:(M - 1))), K)
        W = permutedims(reshape(Float64.(Array(Wd)), K, M))
        x = randn(rng, Float32, K * T)
        ref = W * reshape(Float64.(x), K, T)
        y = devzeros(Float32, M * T)
        AnviLLM.matmul!(y, w, DevArray(x), fmt, K, M; parts)
        return maximum(abs.(reshape(Array(y), M, T) .- ref)) / maximum(abs.(ref))
    end
    # Measured with T = 37: 2.2e-7–2.3e-6 with two parts, 2.1e-4–4.4e-4 with one.
    for (file, name) in (
            ("Ornith-1.5-35B-Q4_K_M.gguf", "blk.5.ffn_down_exps.weight"),   # Q4_K
            ("Ornith-1.5-35B-Q4_K_M.gguf", "blk.0.ffn_down_exps.weight"),   # Q6_K
            ("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "blk.0.ffn_down_exps.weight"),   # Q4_0
        )
        f = read_gguf(joinpath(MODELS, file))
        wh, dt, K, M = load_expert_weights(f, name)
        fmt = quant_format(dt)
        w = DevArray(wh[1:(M * K ÷ block_elems(fmt) * block_bytes(fmt) ÷ sizeof(eltype(wh)))])   # the first expert
        for T in (1, 37, 100, 130)
            @test relerr(fmt, w, K, M, T, 2) < 1.0e-5
            @test relerr(fmt, w, K, M, T, 1) < 1.0e-3
        end
        # Rows and tokens against ggml's own row dot products, as the matvec tests do.
        AnviLLM.settle_frees!(DEV_BACKEND)
        raw = GGUFForge.raw_tensor_bytes(f, name)
        rowbytes = K ÷ block_elems(fmt) * block_bytes(fmt)
        T = 37
        x = randn(rng, Float32, K * T)
        y = devzeros(Float32, M * T)
        AnviLLM.matmul!(y, w, DevArray(x), fmt, K, M)
        yh = Array(y)
        picks = [(r, t) for r in (0, 1, M ÷ 2, M - 1) for t in (0, 18, 36)]
        ref = [ggml_row_dot(raw, dt, r, K, rowbytes, x[(t * K + 1):((t + 1) * K)]) for (r, t) in picks]
        got = [Float64(yh[t * M + r + 1]) for (r, t) in picks]
        @test maximum(abs.(got .- ref)) <= 1.0e-5 * maximum(abs.(ref))
    end

    # Q8_0 with K = 96 (three blocks: the last pass is half empty) and M = 37 rows (the last
    # row tile is partial): scales 2^-6, quants random bytes.
    K, M = 96, 37
    blocks = Vector{UInt8}[]
    for _ in 1:(M * K ÷ 32)
        push!(blocks, [reinterpret(UInt8, [Float16(1 / 64)]); rand(rng, UInt8, 32)])
    end
    w = DevArray(reduce(vcat, blocks))
    for T in (1, 37)
        @test relerr(Q8_0Format(), w, K, M, T, 2) < 1.0e-5
        @test relerr(Q8_0Format(), w, K, M, T, 1) < 1.0e-3
    end

    # BF16 with the same shape: the top halves of normal Float32 values.
    wb = DevArray(collect(reinterpret(UInt32, map(v -> UInt16(reinterpret(UInt32, v) >> 16), randn(rng, Float32, M * K)))))
    for T in (1, 37)
        @test relerr(BF16Format(), wb, K, M, T, 2) < 1.0e-5
        @test relerr(BF16Format(), wb, K, M, T, 1) < 1.0e-3
    end

    x, y = devzeros(Float32, 2K), devzeros(Float32, 2M)
    @test_throws "K = 100 is not a positive multiple of 32" AnviLLM.matmul!(y, w, x, Q8_0Format(), 100, M)
    @test_throws "not a whole number of columns of K = 96" AnviLLM.matmul!(y, w, devzeros(Float32, K + 1), Q8_0Format(), K, M)
    @test_throws "y has 70 values but 2 columns of M = 36 need 72" AnviLLM.matmul!(devzeros(Float32, 70), w, x, Q8_0Format(), K, 36)
    @test_throws "ldy = 30 must be at least M = 37" AnviLLM.matmul!(y, w, x, Q8_0Format(), K, M; ldy = 30)
    @test_throws "parts must be 1 or 2, got 3" AnviLLM.matmul!(y, w, x, Q8_0Format(), K, M; parts = 3)
    @test_throws "but 38 rows need" AnviLLM.matmul!(devzeros(Float32, 76), w, x, Q8_0Format(), K, 38)

    # A caller's packed buffer gives the same product; a short one is refused.
    xs = DevArray(randn(rng, Float32, K * 37))
    y1, y2 = devzeros(Float32, M * 37), devzeros(Float32, M * 37)
    AnviLLM.matmul!(y1, w, xs, Q8_0Format(), K, M)
    packed = devzeros(Float16, AnviLLM.matmul_scratch_length(Q8_0Format(), K, 37))
    AnviLLM.matmul!(y2, w, xs, Q8_0Format(), K, M; packed)
    @test Array(y1) == Array(y2)
    @test_throws "packed has 10 values but needs" AnviLLM.matmul!(y2, w, xs, Q8_0Format(), K, M; packed = devzeros(Float16, 10))

    # With a pair `(u, f)` the activations are `f.(x, u)`.
    us = DevArray(randn(rng, Float32, K * 37))
    y3, y4 = devzeros(Float32, M * 37), devzeros(Float32, M * 37)
    for parts in (1, 2)
        AnviLLM.matmul!(y3, w, xs, Q8_0Format(), K, M; parts, pair = (us, *))
        AnviLLM.matmul!(y4, w, DevArray(Array(xs) .* Array(us)), Q8_0Format(), K, M; parts)
        @test Array(y3) == Array(y4)
    end

    # A strided output: each column at `t * ldy + yoff`, the rest of `y` untouched (it takes
    # has_chunk_matmul, which not every backend has).
    if AnviLLM.has_chunk_matmul(DEV_BACKEND)
        ys = DevArray(fill(-1.0f0, 50 * 37))
        AnviLLM.matmul!(ys, w, xs, Q8_0Format(), K, M; ldy = 50, yoff = 5)
        ysh = reshape(Array(ys), 50, 37)
        @test vec(ysh[6:42, :]) == Array(y1)
        @test all(==(-1.0f0), ysh[[1:5; 43:50], :])
    end
end

@testitem "matmul! of 1 to 17 columns through mma_tile: within its Float16 parts' bound of the Float64 product, exact where the arithmetic is, and equal to the 128-token tile's columns" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, Random

    A = AnviLLM
    @test A.has_mma_tile(DEV_BACKEND)
    u, u16 = eps(Float32) / 2, eps(Float16) / 2
    γ(n) = n * u / (1 - n * u)
    rng = MersenneTwister(41)
    # Q8_0 rows of the quants `q` (K × M) at scale 2^-6, so every value is exact in Float16.
    function q8(q)
        K, M = size(q)
        raw = UInt8[]
        for r in 1:M, b in 0:(K ÷ 32 - 1)
            append!(raw, reinterpret(UInt8, [Float16(1 / 64)]), reinterpret(UInt8, q[(32b + 1):(32b + 32), r]))
        end
        return DevArray(raw), Float64.(permutedims(q)) ./ 64
    end
    # `matmul!`'s product with the 128-token tile it takes for more than 16 tokens.
    function wide!(y, w, x, K, M, T, parts, ldy, yoff)
        KT = A.mm_packed_length(Q8_0Format(), K, parts)
        xp = devzeros(Float16, A.matmul_scratch_length(Q8_0Format(), K, T; parts))
        A.mm_pack_kernel!(DEV_BACKEND, 256)(xp, x, nothing, nothing, T, Q8_0Format(), Val(K), Val(KT), Val(parts); ndrange = T * KT)
        WG = A.mm_workgroup(A.MM_TM, A.MM_TN, A.MM_NTW)
        A.mm_kernel!(DEV_BACKEND, (WG, 1))(
            y, w, xp, nothing, nothing, Q8_0Format(), T, T, ldy, yoff, Val(K), Val(M), Val(KT), Val(parts), Val(A.MM_TM), Val(A.MM_TN), Val(A.MM_NTW), DEV_BACKEND;
            ndrange = (cld(M, A.MM_TM) * WG, cld(T, A.MM_TN)),
        )
        devsync()
        return y
    end

    # Random activations. One part leaves |x - x̂| <= u₁₆ |x|, two |x - hi - lo| <= u₁₆² |x|
    # (u₁₆ = 2^-11), each at least 2^-25 absolute (Float16's subnormal spacing, halved); the
    # parts' products are exact in Float32, and with two parts a column adds 2K of them. With the
    # tile multiply's Float32 additions rounded to nearest (an assumption, not checked against
    # AMD's documentation): |y - W x| <= (u₁₆^P + γ(P K + 4)) Σ |w x| + 2^-25 Σ |w|.
    # The 16-token tile computes each column as the 128-token tile does: the same multiplies of
    # the same 16-value slices in the same order, so their columns are equal bit for bit.
    for (K, M) in ((4096, 37), (320, 300))
        w, Wd = q8(rand(rng, Int8, K, M))
        for T in 1:17, parts in (1, 2)
            x = randn(rng, Float32, K * T)
            ldy, yoff = M + 5, 3
            y = DevArray(fill(NaN32, T * ldy + yoff))
            A.matmul!(y, w, DevArray(x), Q8_0Format(), K, M; parts, ldy, yoff)
            yh = Array(y)
            rel = u16^parts + γ(parts * K + 4)
            for t in 1:T
                xt = Float64.(x[((t - 1) * K + 1):(t * K)])
                got = yh[((t - 1) * ldy + yoff + 1):((t - 1) * ldy + yoff + M)]
                @test all(abs.(got .- Wd * xt) .<= rel .* (abs.(Wd) * abs.(xt)) .+ 2.0^-25 .* vec(sum(abs, Wd; dims = 2)))
            end
            written = falses(length(yh))
            foreach(t -> written[((t - 1) * ldy + yoff + 1):((t - 1) * ldy + yoff + M)] .= true, 1:T)
            @test all(isnan, yh[.!written])
            if T <= 16
                yw = DevArray(fill(NaN32, T * ldy + yoff))
                ywh = Array(wide!(yw, w, DevArray(x), K, M, T, parts, ldy, yoff))
                @test reinterpret(UInt32, ywh[written]) == reinterpret(UInt32, yh[written])
                @test all(isnan, ywh[.!written])
            end
        end
    end

    # Activations of 13 significant bits (n / 16, |n| < 2^12) and quants of 3 (|q| <= 7): two parts
    # hold each activation exactly, and every product and partial sum (multiples of 2^-10 below
    # 2^14 for K = 256) is exact in Float32 in any order, so two parts give the exact product;
    # one part rounds the activations to 11 bits and does not.
    K, M, T = 256, 64, 16
    w, Wd = q8(rand(rng, Int8(-7):Int8(7), K, M))
    x = Float32.(rand(rng, -4095:4095, K * T)) ./ 16
    exact = Wd * reshape(Float64.(x), K, T)
    for parts in (1, 2)
        y = devzeros(Float32, M * T)
        A.matmul!(y, w, DevArray(x), Q8_0Format(), K, M; parts)
        @test (reshape(Array(y), M, T) == exact) == (parts == 2)
    end
end

# matmul_experts! takes mma_tile, which the Metal backend does not have.
@testitem "matmul_experts!: equals matmul! per expert, gathered and in slot order (real GGUF)" tags = [:real_model] setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") == "metal" begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: ExpertSlots, expert_slots!, route_topk!, matmul!, matmul_experts!, matmul_scratch_length, load_expert_weights, quant_format, block_elems, block_bytes

    rng = MersenneTwister(23)
    f = read_gguf(joinpath(MODELS, "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"))
    wh, dt, K, M = load_expert_weights(f, "blk.0.ffn_gate_up_exps.weight")
    fmt = quant_format(dt)
    E, k, T = 16, 4, 90
    eb = M * K ÷ block_elems(fmt) * block_bytes(fmt)
    w = DevArray(reinterpret(UInt8, wh)[1:(E * eb)])
    # Expert 3 takes every token: its 90 slots span two tiles.
    logits = randn(rng, Float32, E * T)
    logits[(0:(T - 1)) .* E .+ 4] .+= 10
    ids, rw = devzeros(Int32, k * T), devzeros(Float32, k * T)
    route_topk!(ids, rw, DevArray(logits), nothing; n = E)
    s = expert_slots!(ExpertSlots(DevArray, E, k, T), ids, E, k, T)
    idh, slot = Array(ids), Array(s.slot)
    packed = devzeros(Float16, matmul_scratch_length(fmt, K, k * T; parts = 2))
    for parts in (1, 2), gather in (true, false)
        x = randn(rng, Float32, K * (gather ? T : k * T))
        y = devzeros(Float32, M * k * T)
        matmul_experts!(y, w, DevArray(x), fmt, K, M, s; gather, parts, packed)
        yh = Array(y)
        same = map(0:(k * T - 1)) do a
            e, sl = idh[a + 1], slot[a + 1]
            c = gather ? a ÷ k : sl
            ye = devzeros(Float32, M)
            matmul!(ye, w[(e * eb + 1):((e + 1) * eb)], DevArray(x[(c * K + 1):((c + 1) * K)]), fmt, K, M; parts)
            yh[(sl * M + 1):((sl + 1) * M)] == Array(ye)
        end
        @test all(same)
    end
    # With `glu`, the activations are formed from each slot's gate and up values as they are packed,
    # bit for bit as when they are computed first (here on the device, as the model does).
    gu = randn(rng, Float32, 2K * k * T)
    act(g, u) = g * u / (1 + exp(-g))
    gd = reshape(DevArray(gu), K, 2, k * T)
    a = vec(act.(gd[:, 1, :], gd[:, 2, :]))
    ya, yg = devzeros(Float32, M * k * T), devzeros(Float32, M * k * T)
    matmul_experts!(ya, w, a, fmt, K, M, s; parts = 2, packed)
    matmul_experts!(yg, w, DevArray(gu), fmt, K, M, s; glu = act, parts = 2, packed)
    @test Array(yg) == Array(ya)
    @test_throws "packed has 10 values" matmul_experts!(devzeros(Float32, M * k * T), w, devzeros(Float32, K * T), fmt, K, M, s; gather = true, packed = devzeros(Float16, 10))
    @test_throws "x has" matmul_experts!(devzeros(Float32, M * k * T), w, devzeros(Float32, K * T), fmt, K, M, s; packed)
end

@testitem "dense Q4_K gate+up fusion, few lanes per row (Muse Glimmer 30B, real GGUF)" tags = [:real_model] setup = [GGMLRef, Dev] begin
    using GGUFForge, Random

    const MUSE = joinpath(MODELS, "muse", "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf")
    f = read_gguf(MUSE)
    wg, dg, K, M = load_expert_weights(f, "blk.0.ffn_gate.weight")
    wu, du, _, _ = load_expert_weights(f, "blk.0.ffn_up.weight")
    @test dg === du === :Q4_K && (K, M) == (6656, 19968)
    w1, w2 = DevArray(wg), DevArray(wu)
    xh = randn(MersenneTwister(5), Float32, K)
    x = DevArray(xh)
    ids = DevArray(Int32[0])
    y1, y2, s1, s2 = (devzeros(Float32, M) for _ in 1:4)
    AnviLLM.matvec_gather2!(Q4KFormat(), y1, y2, w1, w2, x, ids, K, M, 0)
    # A single dense slot runs `mv2_lanes` lanes per row and two rows per lane; the unfused
    # kernel runs 8 lanes, so the sums agree up to their order.
    AnviLLM.matvec_gather!(Q4KFormat(), s1, w1, x, ids, K, M, 0)
    AnviLLM.matvec_gather!(Q4KFormat(), s2, w2, x, ids, K, M, 0)
    for (y, s) in ((y1, s1), (y2, s2))
        @test maximum(abs.(Array(y) .- Array(s))) <= 1.0e-6 * maximum(abs, Array(s))     # measured 9.4e-8
    end
    # Against ggml's dequantization of the rows, the first and last of a workgroup's rows among them.
    rowbytes = K ÷ 256 * 144
    for (name, y) in (("blk.0.ffn_gate.weight", y1), ("blk.0.ffn_up.weight", y2))
        raw = GGUFForge.raw_tensor_bytes(f, name)
        rows = (0, 1, 15, 16, M ÷ 2, M - 1)
        ref = [ggml_row_dot(raw, :Q4_K, r, K, rowbytes, xh) for r in rows]
        got = Float64.(Array(y)[collect(rows) .+ 1])
        @test maximum(abs.(got .- ref)) <= 1.0e-5 * maximum(abs.(ref))
    end
    # The gated form writes `act(gate, up)` of the same sums.
    g = devzeros(Float32, M)
    AnviLLM.launch_mv_id2!(Q4KFormat(), g, g, w1, w2, x, ids, K, M, 0, (a, b) -> a * b)
    @test Array(g) == Array(y1) .* Array(y2)
end

@testitem "ops write only inside a contiguous view, and a strided view is refused" setup = [Dev] begin
    using AnviLLM
    x = DevArray(rand(Float32, 64))
    out = devzeros(Float32, 64)
    rmsnorm!(view(out, 17:32), view(x, 5:20), nothing, 1.0f-6, 16)
    got = Array(out)
    xs = Array(x)[5:20]
    @test got[17:32] ≈ xs ./ sqrt(sum(abs2, xs) / 16 + 1.0f-6)
    @test all(iszero, got[1:16]) && all(iszero, got[33:64])
    @test_throws MethodError rmsnorm!(view(out, 1:2:32), view(x, 1:16), nothing, 1.0f-6, 16)
end

@testitem "the KernelAbstractions POCL names the view adaptor extends exist" begin
    using AnviLLM, KernelAbstractions
    @test isdefined(KernelAbstractions.POCL, :KernelAdaptor)
    @test isdefined(KernelAbstractions.POCL, :CLDeviceArray)
    @test isdefined(KernelAbstractions.POCL.AS, :CrossWorkgroup)
    @test hasmethod(AnviLLM.Adapt.adapt_structure, Tuple{KernelAbstractions.POCL.KernelAdaptor, AnviLLM.ArrayView{Float32}})
end

@testitem "IQ3_S launch defaults: 8 lanes at K = 768, two rows up to 4096 rows, 64-thread routed groups; within rounding of a Float64 product" setup = [GGMLRef, Dev] begin
    using KernelAbstractions, Random

    A = AnviLLM
    fmt = IQ3_SFormat()
    backend = KernelAbstractions.get_backend(DevArray(zeros(Float32, 1)))
    lanes(fmt, K, nu) = min(A.mv_lanes(fmt, K, nu, backend), A.tiling(A.chunks_per_block(fmt) * (K ÷ block_elems(fmt)), backend)[1])

    # The new defaults, and the old ones for the shapes and formats they exclude.
    @test lanes(fmt, 768, 1) == lanes(fmt, 768, 10) == 8
    @test lanes(fmt, 3072, 1) == lanes(fmt, 1024, 10) == 32
    @test lanes(Q8_0Format(), 768, 1) == 32
    @test lanes(Q4KFormat(), 3072, 1) == 8 && lanes(Q4KFormat(), 3072, 10) == 32
    @test A.rows_per_segment(fmt, 768, 4096, 10, backend) == A.rows_per_segment(fmt, 3072, 4, 1, backend) == 2
    @test A.rows_per_segment(fmt, 3072, 12288, 1, backend) == A.rows_per_segment(fmt, 3072, 4097, 1, backend) == 1
    @test A.rows_per_segment(Q8_0Format(), 3072, 4096, 1, backend) == 1
    @test A.rw_workgroup(fmt) == 64 && A.workgroup(fmt) == 256
    @test A.rw_workgroup(Q8_0Format()) == A.workgroup(Q8_0Format()) == 256
    @test A.rw_workgroup(Q4KFormat()) == A.workgroup(Q4KFormat())
    # At Nano's IQ3_S shapes (K, M, slots) the second row per lane leaves the segments per row,
    # and so the summation order, as one row gives.
    for (K, M, nu) in ((768, 4096, 10), (768, 3072, 1), (3072, 768, 1), (3072, 4, 1), (6144, 3072, 1), (12288, 3072, 1))
        L = A.chunks_per_block(fmt) * (K ÷ block_elems(fmt))
        Lp = lanes(fmt, K, nu)
        target = Lp < 32 ? A.cols_split_lanes(fmt) : A.SPLIT_LANES
        sk(R) = A.split_segments(M, R, nu, Lp, L, A.workgroup(fmt), target)
        @test sk(A.rows_per_segment(fmt, K, M, nu, backend)) == sk(1)
    end

    # Each product is compared with the Float64 product of ggml's dequantized values `v`. A
    # kernel term rounds at most four times relative to that value (the two scale products,
    # `v` itself, the product with x), and a sum of K terms in any order K - 1 times, so
    # |y - ref| <= γ(K + 4) Σ |v| |x|, γ(n) = n u / (1 - n u), u = eps(Float32) / 2. A routed
    # output adds a product with the routing weight and one sum per slot: γ(K + 5 + nu).
    γ(n) = n * (eps(Float32) / 2) / (1 - n * (eps(Float32) / 2))
    be, bb = block_elems(fmt), block_bytes(fmt)
    rng = MersenneTwister(2028)
    function weights(ne, K, M)
        raw = rand(rng, UInt8, ne * M * (K ÷ be) * bb)
        for b in 0:(length(raw) ÷ bb - 1)
            h = reinterpret(UInt16, Float16(0.5 + 0.5 * rand(rng)))
            raw[b * bb + 1] = h % UInt8
            raw[b * bb + 2] = (h >> 8) % UInt8
        end
        return raw
    end
    rowdot(raw, K, row, x) = (v = Float64.(ggml_row(raw, :IQ3_S, row * (K ÷ be) * bb, K, (K ÷ be) * bb)); (sum(v .* x), sum(abs.(v .* x))))

    # 8 lanes, one segment, 3 chunks per lane (768→4096, 10 slots); 8 lanes, 2 segments, an odd
    # row count; 32 lanes, 2 segments, 2 rows (3072→4); one row past 4096 rows.
    for (K, M, nu, ne, xstride) in ((768, 4096, 10, 12, 0), (768, 37, 10, 12, 768), (3072, 4, 1, 1, 0), (3072, 4097, 1, 1, 0))
        raw = weights(ne, K, M)
        ids = Int32.(randperm(rng, ne)[1:nu] .- 1)
        x = randn(rng, Float32, iszero(xstride) ? K : nu * K)
        y = devzeros(Float32, M * nu)
        matvec_gather!(fmt, y, DevArray(collect(reinterpret(A.weight_eltype(fmt), raw))), DevArray(x), DevArray(ids), K, M, xstride)
        got = Array(y)
        bad = 0
        for s in 1:nu, r in 0:(M - 1)
            ref, mag = rowdot(raw, K, Int(ids[s]) * M + r, Float64.(x[((s - 1) * xstride + 1):((s - 1) * xstride + K)]))
            bad += abs(got[(s - 1) * M + r + 1] - ref) > γ(K + 4) * mag
        end
        @test iszero(bad)
        iszero(bad) || @info "IQ3_S matvec outside the rounding bound" K M nu bad
    end

    # Routed: 64 threads, 2 segments of 32 lanes adding 10 slots.
    K, M, nu, ne = 1024, 50, 10, 12
    raw = weights(ne, K, M)
    ids = Int32.(randperm(rng, ne)[1:nu] .- 1)
    rw = rand(rng, Float32, nu)
    x = randn(rng, Float32, nu * K)
    yout = devzeros(Float32, M)
    A.matvec_gather_routed!(fmt, devzeros(Float32, nu * M), yout, DevArray(collect(reinterpret(A.weight_eltype(fmt), raw))), DevArray(x), DevArray(ids), DevArray(rw), K, M, K)
    got = Array(yout)
    bad = count(0:(M - 1)) do r
        terms = [rowdot(raw, K, Int(ids[s]) * M + r, Float64.(x[((s - 1) * K + 1):(s * K)])) for s in 1:nu]
        ref = sum(rw[s] * terms[s][1] for s in 1:nu)
        mag = sum(rw[s] * terms[s][2] for s in 1:nu)
        abs(got[r + 1] - ref) > γ(K + 5 + nu) * mag
    end
    @test iszero(bad)
end

@testitem "a launch whose rows per lane or workgroup do not fit its lanes is refused before it runs" begin
    using AnviLLM

    # A format of one-byte blocks of one value, whose schedule asks for more rows per lane than a segment has
    # lanes and for routed workgroups smaller than a segment. K = 64 gives 64 chunks: 32 lanes per row, and two
    # segments per row for a single row.
    struct Oversized end
    AnviLLM.block_bytes(::Oversized) = 1
    AnviLLM.block_elems(::Oversized) = 1
    AnviLLM.chunks_per_block(::Oversized) = 1
    AnviLLM.workgroup(::Oversized) = 256
    AnviLLM.rows_per_segment(::Oversized, K, M, nu) = 64
    AnviLLM.rw_workgroup(::Oversized) = 16
    K, M = 64, 1
    w, x = zeros(UInt8, K * M), zeros(Float32, K)
    @test_throws "64 rows per lane exceed the 32 lanes of a segment, with 2 segments per row" AnviLLM.launch_mv_id!(Oversized(), zeros(Float32, M), w, x, Int32[0], K, M, 0)
    @test_throws "a workgroup of 16 threads does not hold whole segments of 32 lanes" AnviLLM.launch_mv_id_rw!(Oversized(), zeros(Float32, M), zeros(Float32, M), w, x, Int32[0], Float32[1], K, M, 0)
    # The lanes take the row width: the form without it has no method.
    @test_throws MethodError AnviLLM.mv_lanes(IQ3_SFormat(), 10, AnviLLM.KernelAbstractions.CPU())
end
