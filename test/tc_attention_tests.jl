# CUDA's tensor-core attention for prompt chunks (`tensor_chunk_attention!`), against Float64 attention over the
# values the caches hold, within the bound of its operations (`attend_tc_v`, test/path_bound.jl).

@testmodule TCBound begin
    export attend_tc_v, within
    using AnviLLM
    include(joinpath(pkgdir(AnviLLM), "test", "path_bound.jl"))
end

@testitem "attend_tc_v holds the exact attention and rejects a value at twice its bound" setup = [TCBound] begin
    using Random
    rng = Xoshiro(61)
    for parts in (1, 2), kvexact in (true, false), n in (1, 37, 150)
        K, Vs = randn(rng, 128, n), randn(rng, 128, n)
        kvexact && (K = Float64.(Float16.(K)); Vs = Float64.(Float16.(Vs)))
        q = randn(rng, Float32, 128) ./ 8
        want = attend_tc_v(K, Vs, q; parts, kvexact)
        s = K' * Float64.(q)
        w = exp.(s .- maximum(s))
        exact = Vs * w ./ sum(w)
        r0, ok0 = within(exact, want)
        @test ok0 && r0 < 1.0e-9
        off = copy(exact)
        off[5] += 2 * want[5].e
        r, ok = within(off, want)
        @test !ok
        @test r ≈ 2
    end
end
