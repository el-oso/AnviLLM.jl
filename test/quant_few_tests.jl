@testmodule FewRef begin
    export q4k_random, few_activations, q4k_decode, few_bound, few_emulate, few_case, few_paired, bf16_case, with_bf16_parts
    using AnviLLM, LinearAlgebra, Random
    include(joinpath(pkgdir(AnviLLM), "test", "few_ref.jl"))

    # Random Q4_K weights of `M` rows, 16 columns of activations (`few_activations`), and each
    # variant's Float64 product and bound for those columns (a column's bound does not depend on `T`).
    function few_case(seed, K, M; big = false)
        rng = Xoshiro(seed)
        w = q4k_random(rng, M, K)
        x = few_activations(rng, K, 16; big)
        dec = q4k_decode(w, 1:M, K)
        return w, x, Dict(v => few_bound(v, dec, x) for v in (Val(:int8), Val(:f16x2)))
    end

    # As `few_case` for the gated product: `x` is the gate, `u` the up activations, and the
    # references are for the activations `activation(x, u)` returns (`silu_glu.(x, u)`, computed
    # where the test needs them).
    function few_paired(seed, K, M, activation)
        rng = Xoshiro(seed)
        w = q4k_random(rng, M, K)
        x = few_activations(rng, K, 16)
        u = randn(rng, Float32, K, 16)
        dec = q4k_decode(w, 1:M, K)
        a = activation(x, u)
        return w, x, u, Dict(v => few_bound(v, dec, a) for v in (Val(:int8), Val(:f16x2)))
    end

    # Random BF16 weights of `M` rows (`bf16_random`), 16 columns of activations (`few_activations`), and the
    # `Val(:f16x2)` Float64 product and bound for those columns.
    function bf16_case(seed, K, M)
        rng = Xoshiro(seed)
        w, W = bf16_random(rng, M, K)
        x = few_activations(rng, K, 16)
        return w, x, few_bound(Val(:f16x2), BF16Rows(W), x)
    end
end

@testsnippet FewGPU begin
    using AnviLLM
    # `matmul_few!` against the Float64 product for every shape and column count: every output
    # within the variant's bound, the bound not vacuous (some output reaches 1% of it), and the
    # values of `y` between the strided columns untouched. The `big` shapes' activations include a block
    # of about 5000. Then a NaN activation makes its column, and only it, NaN.
    function few_gpu_check(variant)
        shapes = (
            (6656, 4096, false), (4096, 6656, false), (33280, 512, false), (6656, 200, false), (6656, 200, true),
            (256, 16, false), (256, 16, true), (19968, 200, false), (19968, 200, true),
        )
        for (i, (K, M, big)) in enumerate(shapes)
            w, x, refs = few_case(i, K, M; big)
            y64, bound = refs[variant]
            wq = AnviLLM.QWeight(DevArray(w), AnviLLM.Q4KFormat(), K, M)
            for T in AnviLLM.FEW_COLS
                ldy, yoff = M + 5, 3
                yd = DevArray(fill(-7.0f0, (T - 1) * ldy + yoff + M + 2))
                xd = DevArray(vec(x[:, 1:T]))
                scratch = DevArray(zeros(Int8, AnviLLM.few_scratch_length(wq, T, variant)))
                AnviLLM.matmul_few!(yd, wq, xd, T, variant; ldy, yoff, scratch)
                yh = Array(yd)
                y = reduce(hcat, (yh[(t * ldy + yoff + 1):(t * ldy + yoff + M)] for t in 0:(T - 1)))
                err = abs.(y .- y64[:, 1:T])
                b = bound[:, 1:T]
                println("$variant K = $K M = $M T = $T: max err $(round(maximum(err); sigdigits = 3)), max err/bound $(round(maximum(err ./ b); sigdigits = 3))")
                @test all(err .<= b)
                @test maximum(err ./ b) >= 0.01
                outside = trues(length(yh))
                for t in 0:(T - 1)
                    outside[(t * ldy + yoff + 1):(t * ldy + yoff + M)] .= false
                end
                @test all(==(-7.0f0), yh[outside])
            end
        end
        # The gated product, `pair = (u, silu_glu)`, against activations from a device broadcast.
        K, M = 6656, 200
        w, x, u, refs = few_paired(11, K, M, (x, u) -> Array(AnviLLM.silu_glu.(DevArray(x), DevArray(u))))
        wq = AnviLLM.QWeight(DevArray(w), AnviLLM.Q4KFormat(), K, M)
        y64, bound = refs[variant]
        for T in (4, 9, 16)
            yd = DevArray(fill(NaN32, M * T))
            scratch = DevArray(zeros(Int8, AnviLLM.few_scratch_length(wq, T, variant)))
            AnviLLM.matmul_few!(yd, wq, DevArray(vec(x[:, 1:T])), T, variant; pair = (DevArray(vec(u[:, 1:T])), AnviLLM.silu_glu), scratch)
            err = abs.(reshape(Array(yd), M, T) .- y64[:, 1:T])
            b = bound[:, 1:T]
            println("$variant pair K = $K M = $M T = $T: max err $(round(maximum(err); sigdigits = 3)), max err/bound $(round(maximum(err ./ b); sigdigits = 3))")
            @test all(err .<= b)
            @test maximum(err ./ b) >= 0.01
        end
        K, M, T = 512, 40, 4
        w, x, _ = few_case(9, K, M)
        x[100, 2] = NaN32
        wq = AnviLLM.QWeight(DevArray(w), AnviLLM.Q4KFormat(), K, M)
        yd = DevArray(zeros(Float32, M * T))
        scratch = DevArray(zeros(Int8, AnviLLM.few_scratch_length(wq, T, variant)))
        y = reshape(Array(AnviLLM.matmul_few!(yd, wq, DevArray(vec(x[:, 1:T])), T, variant; scratch)), M, T)
        @test all(isnan, y[:, 2])
        @test all(isfinite, y[:, [1, 3, 4]])
        return nothing
    end
end

@testitem "matmul_few! (int8) is within its derived bound of the Float64 product, Q4_K" setup = [Dev, FewRef, FewGPU] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    @test AnviLLM.has_few(DEV_BACKEND, AnviLLM.Q4KFormat())
    few_gpu_check(Val(:int8))
end

@testitem "matmul_few! (int8) ignores the scratch's columns past T" setup = [Dev, FewRef] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM
    K, M = 6656, 200
    w, x, _ = few_case(31, K, M)
    wq = AnviLLM.QWeight(DevArray(w), AnviLLM.Q4KFormat(), K, M)
    for T in (3, 8, 9, 15)
        n = AnviLLM.few_scratch_length(wq, T, Val(:int8))
        y0, y1 = DevArray(zeros(Float32, M * T)), DevArray(zeros(Float32, M * T))
        AnviLLM.matmul_few!(y0, wq, DevArray(vec(x[:, 1:T])), T, Val(:int8); scratch = DevArray(zeros(Int8, n)))
        AnviLLM.matmul_few!(y1, wq, DevArray(vec(x[:, 1:T])), T, Val(:int8); scratch = DevArray(fill(Int8(-1), n)))
        @test reinterpret(UInt32, Array(y1)) == reinterpret(UInt32, Array(y0))
    end
end

@testitem "matmul_few! (f16x2) is within its derived bound of the Float64 product, Q4_K" setup = [Dev, FewRef, FewGPU] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    @test AnviLLM.has_few(DEV_BACKEND, AnviLLM.Q4KFormat())
    few_gpu_check(Val(:f16x2))
end

@testitem "matmul_few! (f16x2) is within its derived bound of the Float64 product, BF16" setup = [Dev, FewRef, FewGPU] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM
    # The conv_proj (6656 × 1664) and selector (6656 × 256) shapes and a small one, at every T, into a strided output.
    # Every row holds weights that one `Float16` holds only to within 2^-25, and every other row one of ±65280 (`bf16_random`).
    @test AnviLLM.has_few(DEV_BACKEND, AnviLLM.BF16Format())
    for (i, (K, M)) in enumerate(((6656, 1664), (6656, 256), (512, 64)))
        w, x, (y64, bound) = bf16_case(40 + i, K, M)
        wq = AnviLLM.QWeight(DevArray(w), AnviLLM.BF16Format(), K, M)
        for T in AnviLLM.FEW_COLS
            ldy, yoff = M + 5, 3
            yd = DevArray(fill(-7.0f0, (T - 1) * ldy + yoff + M + 2))
            scratch = DevArray(zeros(Int8, AnviLLM.few_scratch_length(wq, T, Val(:f16x2))))
            AnviLLM.matmul_few!(yd, wq, DevArray(vec(x[:, 1:T])), T, Val(:f16x2); ldy, yoff, scratch)
            yh = Array(yd)
            y = reduce(hcat, (yh[(t * ldy + yoff + 1):(t * ldy + yoff + M)] for t in 0:(T - 1)))
            ratio = maximum(abs.(y .- y64[:, 1:T]) ./ bound[:, 1:T])
            println("BF16 K = $K M = $M T = $T: max err/bound $(round(ratio; sigdigits = 3))")
            @test ratio <= 1
            @test ratio >= 0.01
            outside = trues(length(yh))
            for t in 0:(T - 1)
                outside[(t * ldy + yoff + 1):(t * ldy + yoff + M)] .= false
            end
            @test all(==(-7.0f0), yh[outside])
        end
    end
    # The weights rounded to one `Float16` give bitwise the product of their two-part split, whose second part is always 0.
    K, M = 6656, 1664
    w, x, _ = bf16_case(41, K, M)
    wq = AnviLLM.QWeight(DevArray(w), AnviLLM.BF16Format(), K, M)
    for T in (4, 16)
        run() = Array(AnviLLM.matmul_few!(DevArray(zeros(Float32, M * T)), wq, DevArray(vec(x[:, 1:T])), T, Val(:f16x2); scratch = DevArray(zeros(Int8, AnviLLM.few_scratch_length(wq, T, Val(:f16x2))))))
        y1 = run()
        y2 = with_bf16_parts(run, 2)
        @test reinterpret(UInt32, y1) == reinterpret(UInt32, y2)
    end
    # A NaN activation makes its column, and only it, NaN.
    K, M, T = 512, 64, 4
    w, x, _ = bf16_case(49, K, M)
    x[100, 2] = NaN32
    wq = AnviLLM.QWeight(DevArray(w), AnviLLM.BF16Format(), K, M)
    scratch = DevArray(zeros(Int8, AnviLLM.few_scratch_length(wq, T, Val(:f16x2))))
    y = reshape(Array(AnviLLM.matmul_few!(DevArray(zeros(Float32, M * T)), wq, DevArray(vec(x[:, 1:T])), T, Val(:f16x2); scratch)), M, T)
    @test all(isnan, y[:, 2])
    @test all(isfinite, y[:, [1, 3, 4]])
end

@testitem "matmul_few!'s BF16 lanes, emulated on the host, are within the bound" setup = [FewRef] begin
    using AnviLLM
    # K = 1280 gives the wavefronts 2, 1, 1 and 1 units and K = 256 leaves three of them none; M = 20 ends in a
    # partial workgroup. An output moved by twice its bound must fail the comparison. The weights rounded to one `Float16`
    # give bitwise the product of their two-part split, whose second part is always 0.
    for (K, M) in ((1280, 20), (256, 16), (6656, 64))
        w, x, (y64, bound) = bf16_case(50, K, M)
        for T in (3, 8, 9, 16)
            y1 = few_emulate(Val(:f16x2), w, x[:, 1:T], M; fmt = AnviLLM.BF16Format())
            y2 = with_bf16_parts(2) do
                few_emulate(Val(:f16x2), w, x[:, 1:T], M; fmt = AnviLLM.BF16Format())
            end
            @test reinterpret(UInt32, y1) == reinterpret(UInt32, y2)
            y = Float64.(y1)
            b = bound[:, 1:T]
            ratio_host = maximum(abs.(y .- y64[:, 1:T]) ./ b)
            @test ratio_host <= 1
            @test ratio_host >= 0.01
            y[1, 1] += 2 * b[1, 1]
            ratio_host_perturbed = maximum(abs.(y .- y64[:, 1:T]) ./ b)
            @test ratio_host_perturbed > 1
        end
    end
    K, M = 512, 20
    w, x, _ = bf16_case(51, K, M)
    x[100, 2] = NaN32
    y = few_emulate(Val(:f16x2), w, x[:, 1:4], M; fmt = AnviLLM.BF16Format())
    @test all(isnan, y[:, 2])
    @test all(isfinite, y[:, [1, 3, 4]])
end

@testitem "matmul_few! refuses a format or T outside its range, with the numbers" begin
    using AnviLLM
    K, M = 512, 32
    w = AnviLLM.QWeight(zeros(UInt32, M * (K ÷ 256) * 36), AnviLLM.Q4KFormat(), K, M)
    y, x = zeros(Float32, 16M), zeros(Float32, 17K)
    @test_throws "T = 2 is outside the few-column range 3:16" AnviLLM.matmul_few!(y, w, x, 2, Val(:f16x2); scratch = nothing)
    @test_throws "T = 17 is outside the few-column range 3:16" AnviLLM.matmul_few!(y, w, x, 17, Val(:f16x2); scratch = nothing)
    w8 = AnviLLM.QWeight(zeros(UInt8, M * (K ÷ 32) * 34), AnviLLM.Q8_0Format(), K, M)
    @test_throws "matmul_few! has no kernel for Q8_0Format" AnviLLM.matmul_few!(y, w8, x, 4, Val(:f16x2); scratch = nothing)
    # A BF16 weight has the `Val(:f16x2)` kernel only.
    wb = AnviLLM.QWeight(zeros(UInt32, M * K ÷ 2), AnviLLM.BF16Format(), K, M)
    @test_throws "matmul_few! has no Val{:int8}() kernel for BF16Format" AnviLLM.matmul_few!(y, wb, x, 4, Val(:int8); scratch = nothing)
    @test_throws "matmul_few! needs has_few, which $(nameof(typeof(AnviLLM.KernelAbstractions.CPU()))) does not provide for BF16Format" AnviLLM.matmul_few!(y, wb, x, 4, Val(:f16x2); scratch = nothing)
    @test_throws "unknown few-column variant Val{:f32}()" AnviLLM.matmul_few!(y, w, x, 4, Val(:f32); scratch = nothing)
    @test !AnviLLM.has_few(AnviLLM.KernelAbstractions.CPU(), AnviLLM.Q4KFormat())
    @test_throws "matmul_few! needs has_few, which $(nameof(typeof(AnviLLM.KernelAbstractions.CPU()))) does not provide for Q4KFormat" AnviLLM.matmul_few!(y, w, x, 4, Val(:int8); scratch = zeros(Int8, 2 * AnviLLM.FEW_UNIT_BYTES))
    @test AnviLLM.few_scratch_length(w, 4, Val(:int8)) == 2 * AnviLLM.FEW_UNIT_BYTES
    @test AnviLLM.few_scratch_length(w, 4, Val(:f16x2)) == 4 * 4 * K + 4 * 4 * (K ÷ 32)
    # FEW_VARIANT is a variant matmul_few! takes: on CPU it gets as far as the backend check.
    @test_throws "matmul_few! needs has_few" AnviLLM.matmul_few!(y, w, x, 4, AnviLLM.FEW_VARIANT; scratch = zeros(Int8, AnviLLM.few_scratch_length(w, 4, AnviLLM.FEW_VARIANT)))
    # The scratch check names what it got, `nothing` included.
    @test_throws "Val(:f16x2) needs an Int8 scratch of at least 8192 values, got Nothing" AnviLLM.few_check_scratch(nothing, 8192, "Val(:f16x2)")
    @test_throws "got 10-element Vector{Int8}" AnviLLM.few_check_scratch(zeros(Int8, 10), 8192, "Val(:int8)")
    @test_throws "got 8192-element Vector{Float32}" AnviLLM.few_check_scratch(zeros(Float32, 8192), 8192, "Val(:int8)")
end

@testitem "matmul_few!'s lanes, emulated on the host, are within each variant's bound" setup = [FewRef] begin
    # The kernel's per-lane functions with a host tile multiply: K = 1280 gives the wavefronts
    # 2, 1, 1 and 1 units and K = 256 leaves three of them none; M = 20 and M = 200 end in a partial
    # workgroup; the second case of each shape has a block of about 5000 per column. Then a NaN
    # activation makes its column, and only it, NaN.
    for (K, M) in ((1280, 20), (256, 16), (6656, 200), (19968, 200)), big in (false, true)
        w, x, refs = few_case(7, K, M; big)
        for v in (Val(:int8), Val(:f16x2)), T in (3, 8, 9, 16)
            y = few_emulate(v, w, x[:, 1:T], M)
            y64, bound = refs[v]
            err = abs.(y .- y64[:, 1:T])
            @test all(err .<= bound[:, 1:T])
            @test maximum(err ./ bound[:, 1:T]) >= 0.01
        end
    end
    # The gated product, `pair = (u, silu_glu)`.
    K, M = 1280, 20
    w, x, u, refs = few_paired(13, K, M, (x, u) -> AnviLLM.silu_glu.(x, u))
    for v in (Val(:int8), Val(:f16x2)), T in (4, 16)
        y = few_emulate(v, w, x[:, 1:T], M; pair = (vec(u[:, 1:T]), AnviLLM.silu_glu))
        y64, bound = refs[v]
        err = abs.(y .- y64[:, 1:T])
        @test all(err .<= bound[:, 1:T])
        @test maximum(err ./ bound[:, 1:T]) >= 0.01
    end
    w, x, _ = few_case(9, K, M)
    x[100, 2] = NaN32
    for v in (Val(:int8), Val(:f16x2))
        y = few_emulate(v, w, x[:, 1:4], M)
        @test all(isnan, y[:, 2])
        @test all(isfinite, y[:, [1, 3, 4]])
    end
end

@testitem "matmul_few!'s pre-pass stores each activation's two Float16 parts and each sub-block's sum" setup = [Dev] begin
    using AnviLLM, Random
    # Bitwise against the host: the parts are `mma_parts` of each value (the split the tile products take), value `i`
    # (0-based) at `Float16` positions `16 * (i ÷ 8) + i % 8` and 8 further; the sums are `few_sub_sum` of each 32
    # values, after the parts. The values span denormals to the `Float16` limit. The pair's function is one product, which
    # rounds the same on every device. Its inputs leave out the zeros: for a product of -0 the R9700 was observed to
    # store the parts (+0, -0), where the host's `mma_parts` gives (-0, +0).
    K, T = 512, 5
    rng = Xoshiro(3)
    x = randn(rng, Float32, K * T)
    x[1:8] = Float32[0, -0.0, 65503, -65503, 1.0f-40, 3.0f-5, 4097.25, floatmin(Float32)]
    u = randn(rng, Float32, K * T)
    n = AnviLLM.few_scratch_length(AnviLLM.QWeight(nothing, AnviLLM.Q4KFormat(), K, 16), T, Val(:f16x2))
    @test n == 4 * T * K + 4 * T * (K ÷ 32)
    xp = copy(x)
    xp[1:8] = randn(rng, Float32, 8)
    for (pair, xa, vals) in ((nothing, x, x), ((DevArray(u), *), xp, xp .* u))
        scratch = DevArray(fill(Int8(-1), n + 32))
        AnviLLM.few_pre!(scratch, DevArray(xa), pair, T, K)
        bytes = Array(scratch)
        @test all(==(Int8(-1)), bytes[(n + 1):end])
        f16 = reinterpret(UInt16, bytes[1:(4 * K * T)])
        parts = AnviLLM.mma_parts.(vals)
        at(i, part) = f16[16 * (i ÷ 8) + 8 * (part - 1) + i % 8 + 1]
        @test [at(i, 1) for i in 0:(K * T - 1)] == [reinterpret(UInt16, p[1]) for p in parts]
        @test [at(i, 2) for i in 0:(K * T - 1)] == [reinterpret(UInt16, p[2]) for p in parts]
        sums = [AnviLLM.few_sub_sum(ntuple(k -> vals[32s + k], Val(32))) for s in 0:(K * T ÷ 32 - 1)]
        @test reinterpret(UInt32, bytes[(4 * K * T + 1):n]) == reinterpret(UInt32, sums)
    end
end

@testitem "a few product with stored = true reads the activations the product before stored" setup = [Dev, FewRef] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM
    # Gate and up of a GLU: two weights on the same activations. The second product, with `stored = true`, is bitwise
    # the one that forms its own activations, and leaves the scratch as the first wrote it. It reads the scratch and
    # not `x`: given other values for `x` it gives the same product.
    K, M = 6656, 200
    wa, x, _ = few_case(21, K, M)
    wb, other, _ = few_case(22, K, M)
    qa, qb = (AnviLLM.QWeight(DevArray(w), AnviLLM.Q4KFormat(), K, M) for w in (wa, wb))
    for variant in (Val(:f16x2), Val(:int8)), T in (4, 8, 16)
        xd, od = DevArray(vec(x[:, 1:T])), DevArray(vec(other[:, 1:T]))
        fresh() = DevArray(zeros(Int8, AnviLLM.few_scratch_length(qa, T, variant)))
        ya, yb, want = (DevArray(fill(NaN32, M * T)) for _ in 1:3)
        AnviLLM.matmul_few!(want, qb, xd, T, variant; scratch = fresh())
        scratch = fresh()
        AnviLLM.matmul_few!(ya, qa, xd, T, variant; scratch)
        stored = Array(scratch)
        AnviLLM.matmul_few!(yb, qb, od, T, variant; scratch, stored = true)
        @test reinterpret(UInt32, Array(yb)) == reinterpret(UInt32, Array(want))
        @test Array(scratch) == stored
        @test Array(yb) != Array(ya)
        # `dflash_product!` passes it on its few route.
        variant === AnviLLM.FEW_VARIANT || continue
        yd = DevArray(fill(NaN32, M * T))
        AnviLLM.dflash_product!(yd, qb, od, T, (; packed = nothing, act = nothing, few = scratch); prefer = :few, stored = true)
        @test reinterpret(UInt32, Array(yd)) == reinterpret(UInt32, Array(want))
    end
end

@testitem "few_stored holds for two few products of the same K" begin
    using AnviLLM, KernelAbstractions
    struct FewBackend <: KernelAbstractions.Backend end
    AnviLLM.has_few(::FewBackend, fmt) = AnviLLM.few_format(fmt)
    q(fmt, K, M) = AnviLLM.QWeight(nothing, fmt, K, M)
    gate, up = q(AnviLLM.Q4KFormat(), 6656, 19968), q(AnviLLM.Q4KFormat(), 6656, 19968)
    routes(T) = AnviLLM.product_route(gate, T, FewBackend())
    @test routes(16) === :few
    @test AnviLLM.few_stored(gate, up, 16, FewBackend(), nothing)
    @test AnviLLM.few_stored(gate, up, 3, FewBackend(), nothing) == (routes(3) === :few)
    @test AnviLLM.few_stored(gate, up, 3, FewBackend(), :few)
    # Not when either product takes another path, or reads another number of activations.
    @test !AnviLLM.few_stored(gate, up, 16, FewBackend(), :cols)
    @test !AnviLLM.few_stored(gate, up, 2, FewBackend(), :few)
    @test !AnviLLM.few_stored(gate, up, 16, CPU(), nothing)
    # The activations do not depend on the weight's format: a BF16 product of the same K reads them as well.
    @test AnviLLM.few_stored(gate, q(AnviLLM.BF16Format(), 6656, 19968), 16, FewBackend(), :few)
    @test !AnviLLM.few_stored(gate, q(AnviLLM.Q8_0Format(), 6656, 19968), 16, FewBackend(), :few)
    @test !AnviLLM.few_stored(gate, q(AnviLLM.Q4KFormat(), 4096, 19968), 16, FewBackend(), :few)
end

@testitem "few_route_scratch is the scratch of the weights whose measured route is few" begin
    using AnviLLM, KernelAbstractions
    struct FewBackend <: KernelAbstractions.Backend end
    AnviLLM.has_few(::FewBackend, fmt) = AnviLLM.few_format(fmt)
    q4k(K, M) = AnviLLM.QWeight(nothing, AnviLLM.Q4KFormat(), K, M)
    need(K, T) = AnviLLM.few_scratch_length((; fmt = AnviLLM.Q4KFormat(), K), T, AnviLLM.FEW_VARIANT)
    # The largest column count up to `T` at which the table routes the shape to few gives the length.
    for (K, M) in ((19968, 6656), (6656, 19968), (4096, 6656)), T in (2, 5, 12, 16)
        Tf = maximum(t -> AnviLLM.PRODUCT_ROUTES[(:Q4KFormat, K, M, t)].route === :few ? t : 0, 1:T)
        @test AnviLLM.few_route_scratch(q4k(K, M), T, FewBackend()) == (iszero(Tf) ? 0 : need(K, Tf))
    end
    @test AnviLLM.few_route_scratch(q4k(19968, 6656), 16, FewBackend()) == need(19968, 16)
    # A weight without a measured shape needs none, nor does any weight on a backend without the kernel.
    @test iszero(AnviLLM.few_route_scratch(q4k(33280, 512), 16, FewBackend()))
    @test iszero(AnviLLM.few_route_scratch(q4k(19968, 6656), 16, CPU()))
    @test AnviLLM.few_route_scratch((q4k(33280, 512), q4k(4096, 6656), q4k(6656, 19968)), 16, FewBackend()) == need(6656, 16)
    @test iszero(AnviLLM.few_route_scratch((), 16, FewBackend()))
    ws = [(; fmt = AnviLLM.Q4KFormat(), K = 512), (; fmt = AnviLLM.Q8_0Format(), K = 4096)]
    @test AnviLLM.few_scratch(ws, 5) == need(512, 5)
end

@testitem "product_route takes the fastest measured path of a table entry, else cols then tile" begin
    using AnviLLM, KernelAbstractions
    struct FewBackend <: KernelAbstractions.Backend end
    AnviLLM.has_mma_tile(::FewBackend) = true
    AnviLLM.has_mma_tile_i8(::FewBackend) = true
    q4k(K, M) = AnviLLM.QWeight(nothing, AnviLLM.Q4KFormat(), K, M)
    bf16(K, M) = AnviLLM.QWeight(nothing, AnviLLM.BF16Format(), K, M)
    # A measured shape takes its table entry where the backend can run it, else the default for its column count.
    for ((name, K, M, T), r) in AnviLLM.PRODUCT_ROUTES
        w = AnviLLM.QWeight(nothing, getfield(AnviLLM, name)(), K, M)
        @test AnviLLM.product_route(w, T, FewBackend()) === r.route
        @test AnviLLM.product_route(w, T, CPU()) === (r.route === :few ? (T <= AnviLLM.COLS_MAX ? :cols : :tile) : r.route)
    end
    # Every measured shape has an entry at each T in 1:16, the output head's (Q4_K, 6656 × 202048) among them.
    shapes = unique((k[1], k[2], k[3]) for k in keys(AnviLLM.PRODUCT_ROUTES))
    @test length(AnviLLM.PRODUCT_ROUTES) == 16 * length(shapes)
    @test all(s -> all(T -> haskey(AnviLLM.PRODUCT_ROUTES, (s..., T)), 1:16), shapes)
    @test (:Q4KFormat, 6656, 202048) in shapes
    # `cols_project!` at 9 to 16 columns is faster than the tile product on the BF16 6656 × 256 weight.
    @test all(T -> (r = AnviLLM.PRODUCT_ROUTES[(:BF16Format, 6656, 256, T)]; r.route === :cols), 9:16)
    # Shapes and column counts with no entry: cols up to COLS_MAX, then the tile product.
    @test AnviLLM.product_route(q4k(256, 512), 8, FewBackend()) === :cols
    @test AnviLLM.product_route(q4k(256, 512), 9, FewBackend()) === :tile
    @test AnviLLM.product_route(bf16(256, 512), 16, FewBackend()) === :tile
    # Every entry names a route this module defines and a log it records.
    for (key, r) in AnviLLM.PRODUCT_ROUTES
        @test r.route in (:few, :cols, :tile)
        @test haskey(AnviLLM.ROUTE_LOGS, r.log)
        @test r.route === :few ? AnviLLM.few_format(getfield(AnviLLM, key[1])()) && key[4] in AnviLLM.FEW_COLS : true
    end
    @test_throws "unknown product route" AnviLLM.route_available(:fast, q4k(256, 512), 4, CPU())
end
