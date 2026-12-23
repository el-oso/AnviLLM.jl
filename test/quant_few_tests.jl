@testmodule FewRef begin
    export q4k_random, few_activations, q4k_decode, few_bound, few_emulate, few_case, few_paired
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
end

@testsnippet FewGPU begin
    using AnviLLM
    # `matmul_few!` against the Float64 product for every shape and column count: every output
    # within the variant's bound, the bound not vacuous (some output reaches 1% of it), and the
    # values of `y` between the strided columns untouched. The last shape's activations include
    # a block of about 5000 (`big`). Then a NaN activation makes its column, and only it, NaN.
    function few_gpu_check(variant)
        for (i, (K, M, big)) in enumerate(((6656, 4096, false), (4096, 6656, false), (33280, 512, false), (6656, 200, false), (6656, 200, true)))
            w, x, refs = few_case(i, K, M; big)
            y64, bound = refs[variant]
            wq = AnviLLM.QWeight(DevArray(w), AnviLLM.Q4KFormat(), K, M)
            for T in (3, 4, 8, 9, 15, 16)
                ldy, yoff = M + 5, 3
                yd = DevArray(fill(NaN32, (T - 1) * ldy + yoff + M + 2))
                xd = DevArray(vec(x[:, 1:T]))
                scratch = variant === Val(:int8) ? DevArray(zeros(Int8, AnviLLM.few_scratch_length(wq, T, variant))) : nothing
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
                @test all(isnan, yh[outside])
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
        scratch = variant === Val(:int8) ? DevArray(zeros(Int8, AnviLLM.few_scratch_length(wq, T, variant))) : nothing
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

@testitem "matmul_few! (f16x2) is within its derived bound of the Float64 product, Q4_K" setup = [Dev, FewRef, FewGPU] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    @test AnviLLM.has_few(DEV_BACKEND, AnviLLM.Q4KFormat())
    few_gpu_check(Val(:f16x2))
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
    @test_throws "unknown few-column variant Val{:f32}()" AnviLLM.matmul_few!(y, w, x, 4, Val(:f32); scratch = nothing)
    @test !AnviLLM.has_few(AnviLLM.KernelAbstractions.CPU(), AnviLLM.Q4KFormat())
    @test_throws "matmul_few! needs has_few, which $(nameof(typeof(AnviLLM.KernelAbstractions.CPU()))) does not provide for Q4KFormat" AnviLLM.matmul_few!(y, w, x, 4, Val(:int8); scratch = zeros(Int8, 2 * AnviLLM.FEW_UNIT_BYTES))
    @test AnviLLM.few_scratch_length(w, 4, Val(:int8)) == 2 * AnviLLM.FEW_UNIT_BYTES
    @test AnviLLM.few_scratch_length(w, 4, Val(:f16x2)) == 4 * 4 * K
    # FEW_VARIANT is a variant matmul_few! takes: on CPU it gets as far as the backend check.
    @test_throws "matmul_few! needs has_few" AnviLLM.matmul_few!(y, w, x, 4, AnviLLM.FEW_VARIANT; scratch = zeros(Int8, AnviLLM.few_scratch_length(w, 4, AnviLLM.FEW_VARIANT)))
    # The scratch check names what it got, `nothing` included.
    @test_throws "Val(:f16x2) with a pair needs an Int8 scratch of at least 8192 values, got Nothing" AnviLLM.few_check_scratch(nothing, 8192, "Val(:f16x2) with a pair")
    @test_throws "got 10-element Vector{Int8}" AnviLLM.few_check_scratch(zeros(Int8, 10), 8192, "Val(:int8)")
    @test_throws "got 8192-element Vector{Float32}" AnviLLM.few_check_scratch(zeros(Float32, 8192), 8192, "Val(:int8)")
end

@testitem "matmul_few!'s lanes, emulated on the host, are within each variant's bound" setup = [FewRef] begin
    # The kernel's per-lane functions with a host tile multiply: K = 1280 gives the wavefronts
    # 2, 1, 1 and 1 units, M = 20 a partial second workgroup; the second case has a block of
    # about 5000 per column. Then a NaN activation makes its column, and only it, NaN.
    K, M = 1280, 20
    for big in (false, true)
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
    # `cols_project!` at 9 to 16 columns (X5b) is faster than the tile product on the BF16 6656 × 256 weight.
    @test all(T -> (r = AnviLLM.PRODUCT_ROUTES[(:BF16Format, 6656, 256, T)]; r.route === :cols && r.log === :X5b), 9:16)
    # Shapes and column counts with no entry: cols up to COLS_MAX, then the tile product.
    @test AnviLLM.product_route(q4k(256, 512), 8, FewBackend()) === :cols
    @test AnviLLM.product_route(q4k(256, 512), 9, FewBackend()) === :tile
    @test AnviLLM.product_route(bf16(256, 512), 16, FewBackend()) === :tile
    # Every entry names a route this module defines and a log it records.
    for (key, r) in AnviLLM.PRODUCT_ROUTES
        @test r.route in (:few, :cols, :tile)
        @test haskey(AnviLLM.ROUTE_LOGS, r.log)
        @test r.route === :few ? key[1] === :Q4KFormat && key[4] in AnviLLM.FEW_COLS : true
    end
    @test_throws "unknown product route" AnviLLM.route_available(:fast, q4k(256, 512), 4, CPU())
end
