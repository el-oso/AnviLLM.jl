# CUDA's tensor-core attention for prompt chunks (`tensor_chunk_attention!`), against Float64 attention over the
# values the caches hold, within the bound of its operations (`attend_tc_v`, test/path_bound.jl).

@testmodule TCBound begin
    export attend_tc_v, within, tc_rows_within, tc_queries
    using AnviLLM
    include(joinpath(pkgdir(AnviLLM), "test", "path_bound.jl"))

    # Queries of `T` tokens in rows of `R` values (`nh` heads of `hd` from value 0), scaled as a model's are.
    tc_queries(rng, R, T) = randn(rng, Float32, R * T) ./ 8
    # The worst error ÷ bound of `got` (`hd × nh × T`, token `t` at position `p0 + t`) against `attend_tc_v` over the
    # cached values `kv`, `vv` (`hd × nkv × ns`, Float64; `kvexact` when they are exact in Float16), and whether every
    # value is within its bound, for the given tokens and heads.
    function tc_rows_within(got, y, R, kv, vv, p0, hd, nh, nkv; tokens, heads, parts = 1, kvexact = true)
        G = nh ÷ nkv
        ns = length(kv) ÷ (hd * nkv)
        Kh = [reshape(kv, hd, nkv, ns)[:, kvh + 1, :] for kvh in 0:(nkv - 1)]
        Vh = [reshape(vv, hd, nkv, ns)[:, kvh + 1, :] for kvh in 0:(nkv - 1)]
        worst, ok = 0.0, true
        for t in tokens, h in heads
            P = p0 + t
            kvh = h ÷ G
            want = attend_tc_v(view(Kh[kvh + 1], :, 1:(P + 1)), view(Vh[kvh + 1], :, 1:(P + 1)), view(y, (t * R + h * hd) .+ (1:hd)); parts, kvexact)
            r, o = within(view(got, :, h + 1, t + 1), want)
            worst, ok = max(worst, r), ok & o
        end
        return worst, ok
    end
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

@testitem "tensor_chunk_attention! over Float16 caches at parts 1 and 2 is within attend_tc_v of the Float64 attention for each shape and chunk boundary" setup = [Dev, TCBound] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, Random
    using AnviLLM: tensor_chunk_attention!
    rng = Xoshiro(71)
    ratios = Dict(1 => 0.0, 2 => 0.0)
    # dory2's shape; two query heads per key/value head; one (six token groups per block); six (one token group).
    for (hd, nh, nkv) in ((128, 24, 8), (64, 4, 2), (128, 8, 8), (64, 12, 2)), T in (17, 31, 64, 100), p0 in (0, 5, 63, 64, 65, 1000), parts in (1, 2)
        ns = cld(p0 + T, 64) * 64
        R = hd * nh + 16
        kc, vc = (Float16.(randn(rng, Float32, hd * nkv * ns)) for _ in 1:2)
        y = tc_queries(rng, R, T)
        out = devfill(NaN32, hd * nh * T)
        tensor_chunk_attention!(out, DevArray(y), R, 0, DevArray(kc), DevArray(vc), p0, hd, nh, nkv, parts, DEV_BACKEND)
        got = reshape(Array(out), hd, nh, T)
        r, ok = tc_rows_within(got, y, R, Float64.(kc), Float64.(vc), p0, hd, nh, nkv; tokens = 0:(T - 1), heads = 0:(nh - 1), parts)
        @test ok
        ratios[parts] = max(ratios[parts], r)
    end
    @info "tensor_chunk_attention!, Float16 caches: worst error ÷ bound" parts1 = ratios[1] parts2 = ratios[2]
end

@testitem "tensor_chunk_attention! at position 4096 (64 key tiles per row) is within attend_tc_v at parts 1 and 2" setup = [Dev, TCBound] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, Random
    using AnviLLM: tensor_chunk_attention!
    rng = Xoshiro(72)
    hd, nh, nkv, ns, T = 128, 24, 8, 4096, 64
    p0 = ns - T
    R = hd * nh + 16
    kc, vc = (Float16.(randn(rng, Float32, hd * nkv * ns)) for _ in 1:2)
    y = tc_queries(rng, R, T)
    for parts in (1, 2)
        out = devfill(NaN32, hd * nh * T)
        tensor_chunk_attention!(out, DevArray(y), R, 0, DevArray(kc), DevArray(vc), p0, hd, nh, nkv, parts, DEV_BACKEND)
        # The heads of the first and last key/value heads.
        r, ok = tc_rows_within(reshape(Array(out), hd, nh, T), y, R, Float64.(kc), Float64.(vc), p0, hd, nh, nkv; tokens = 0:(T - 1), heads = [0:2; 21:23], parts)
        @test ok
        @info "tensor_chunk_attention! at position 4096: worst error ÷ bound" parts r
    end
end

@testitem "tensor_chunk_attention! of a one-hot softmax returns the selected position's values exactly, for each position of a key tile" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM
    using AnviLLM: tensor_chunk_attention!
    # Key `pos` is one in dimensions `pos % 64` and `64 + pos ÷ 64`, so a query of 48 in the two dimensions of a target
    # position scores 96 there and at most 48 elsewhere: every other weight, exp(-48), is 0 in Float16 and below
    # 2^-24 of the total. The values are small integers, exact in Float16, so the output is the target's values with
    # no rounding, and a misplaced key or value fragment selects another position's row.
    for (hd, nh, nkv) in ((128, 24, 8), (128, 8, 8)), p0 in (0, 64)
        T, ns = 64, 128
        G = nh ÷ nkv
        R = hd * nh + 16
        kc = zeros(Float16, hd, nkv, ns)
        vc = zeros(Float16, hd, nkv, ns)
        for pos in 0:(ns - 1), kvh in 0:(nkv - 1)
            kc[pos % 64 + 1, kvh + 1, pos + 1] = 1
            kc[64 + pos ÷ 64 + 1, kvh + 1, pos + 1] = 1
            vc[:, kvh + 1, pos + 1] = [(7pos + 3d + 5kvh) % 61 - 30 for d in 0:(hd - 1)]
        end
        # At p0 = 0 each row selects its own position; at p0 = 64 the rows (positions 64:127) select a permutation of
        # tile 0's positions that differs between heads.
        target(t, h) = iszero(p0) ? t : (37t + 11h) % 64
        y = zeros(Float32, R * T)
        for t in 0:(T - 1), h in 0:(nh - 1)
            τ = target(t, h)
            y[t * R + h * hd + τ % 64 + 1] = 48
            y[t * R + h * hd + 64 + τ ÷ 64 + 1] = 48
        end
        out = devfill(NaN32, hd * nh * T)
        tensor_chunk_attention!(out, DevArray(y), R, 0, DevArray(vec(kc)), DevArray(vec(vc)), p0, hd, nh, nkv, 1, DEV_BACKEND)
        got = reshape(Array(out), hd, nh, T)
        @test all(got[:, h + 1, t + 1] == Float32.(vc[:, h ÷ G + 1, target(t, h) + 1]) for t in 0:(T - 1), h in 0:(nh - 1))
    end
end

@testitem "tensor_chunk_attention! reads no key or value past a row's position: NaN cells above the chunk leave every output finite" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, Random
    using AnviLLM: tensor_chunk_attention!
    rng = Xoshiro(74)
    for (hd, nh, nkv) in ((128, 24, 8), (64, 12, 2)), T in (17, 100), p0 in (0, 65)
        ns = cld(p0 + T + 4, 64) * 64
        R = hd * nh + 16
        kc, vc = (randn(rng, Float32, hd * nkv * ns) for _ in 1:2)
        # The positions just above the chunk, to the end of their key tile, hold NaN: a read of one poisons its row.
        for p in (p0 + T):(cld(p0 + T + 4, 64) * 64 - 1)
            kc[p * nkv * hd .+ (1:(nkv * hd))] .= NaN32
            vc[p * nkv * hd .+ (1:(nkv * hd))] .= NaN32
        end
        out = devfill(NaN32, hd * nh * T)
        tensor_chunk_attention!(out, DevArray(randn(rng, Float32, R * T) ./ 8), R, 0, DevArray(Float16.(kc)), DevArray(Float16.(vc)), p0, hd, nh, nkv, 1, DEV_BACKEND)
        @test !any(isnan, Array(out))
    end
end

@testitem "tensor_chunk_attention! gives the same bits for every position however the prompt is cut into chunks" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, Random
    using AnviLLM: tensor_chunk_attention!
    # Positions 64:191 as one chunk of 128 and as chunks of 17, 30 and 81: the warp of positions 111:126 and 127:142
    # crosses the key tile boundary at 128, so the row of position 127 meets a key tile it masks wholly after real
    # data. Two hardware properties make the bits equal: an mma whose products are all zero returns its accumulator
    # exactly, and a row's result does not depend on its slot (g or g + 8) in the fragments.
    rng = Xoshiro(75)
    hd, nh, nkv, ns = 128, 24, 8, 256
    R, nq = hd * nh + 16, hd * nh
    kc, vc = (DevArray(Float16.(randn(rng, Float32, hd * nkv * ns))) for _ in 1:2)
    y = DevArray(randn(rng, Float32, R * 192) ./ 8)
    function attend(cuts)
        out = devfill(NaN32, nq * 192)
        p0 = 0
        for T in cuts
            tensor_chunk_attention!(view(out, (p0 * nq + 1):((p0 + T) * nq)), view(y, (p0 * R + 1):((p0 + T) * R)), R, 0, kc, vc, p0, hd, nh, nkv, 1, DEV_BACKEND)
            p0 += T
        end
        return Array(out)
    end
    whole, cut = attend((64, 128)), attend((64, 17, 30, 81))
    @test !any(isnan, whole)
    @test reinterpret(UInt32, whole) == reinterpret(UInt32, cut)
end
@testitem "tensor_chunk_attention! over caches that end inside a key tile reads no cell past them, at parts 1 and 2" setup = [Dev, TCBound] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, Random
    using AnviLLM: tensor_chunk_attention!
    # The caches hold exactly p0 + T positions, not a multiple of the 64-position key tile, so the last tile's loads are
    # clamped to the last slot. Each cache is the head of a larger array whose tail holds NaN: a value read past the
    # cache poisons its row, and a key read past it is masked (compute-sanitizer's memcheck covers those).
    rng = Xoshiro(76)
    for (hd, nh, nkv) in ((128, 24, 8), (64, 12, 2)), (T, p0) in ((17, 0), (100, 65), (31, 1000)), parts in (1, 2)
        ns = p0 + T
        R = hd * nh + 16
        n = hd * nkv * ns
        kc, vc = (Float16.(randn(rng, Float32, n)) for _ in 1:2)
        tail = fill(NaN16, 64 * hd * nkv)
        kd, vd = DevArray(vcat(kc, tail)), DevArray(vcat(vc, tail))
        y = tc_queries(rng, R, T)
        out = devfill(NaN32, hd * nh * T)
        tensor_chunk_attention!(out, DevArray(y), R, 0, view(kd, 1:n), view(vd, 1:n), p0, hd, nh, nkv, parts, DEV_BACKEND)
        got = reshape(Array(out), hd, nh, T)
        @test !any(isnan, got)
        r, ok = tc_rows_within(got, y, R, Float64.(kc), Float64.(vc), p0, hd, nh, nkv; tokens = 0:(T - 1), heads = 0:(nh - 1), parts)
        @test ok
    end
end

@testitem "tensor_chunk_attention takes dory2's shape with Float16 caches at parts 1 and 2; its method refuses a recording, a misaligned query and a cache too short" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, CUDA, GGUFForge
    using AnviLLM: tensor_chunk_attention, tensor_chunk_attention!, BlockRows, kv_row_bytes
    hd, nh, nkv, ns, T = 128, 24, 8, 128, 32
    R = hd * nh + 16
    kc, vc = devzeros(Float16, hd * nkv * ns), devzeros(Float16, hd * nkv * ns)
    q8 = BlockRows(Q8_0Format(), devzeros(UInt8, kv_row_bytes(Q8_0Format(), hd) * nkv * ns))
    f32 = devzeros(Float32, hd * nkv * ns)
    @test tensor_chunk_attention(DEV_BACKEND, kc, vc, 0, hd, nh, nkv, 1)
    @test tensor_chunk_attention(DEV_BACKEND, kc, vc, 0, hd, nh, nkv, 2)
    @test !tensor_chunk_attention(DEV_BACKEND, kc, vc, 512, hd, nh, nkv, 1)
    @test !tensor_chunk_attention(DEV_BACKEND, devzeros(Float16, 256 * nkv * ns), devzeros(Float16, 256 * nkv * ns), 0, 256, nh, nkv, 1)
    @test !tensor_chunk_attention(DEV_BACKEND, q8, q8, 0, hd, nh, nkv, 2)
    @test !tensor_chunk_attention(DEV_BACKEND, f32, f32, 0, hd, nh, nkv, 1)
    @test !tensor_chunk_attention(DEV_BACKEND, kc, q8, 0, hd, nh, nkv, 2)
    # 33 query heads per key/value head: a block of 33 warps is past 1024 threads.
    @test !tensor_chunk_attention(DEV_BACKEND, kc, vc, 0, hd, 33, 1, 1)
    y, out = devzeros(Float32, R * T + 8), devzeros(Float32, hd * nh * T)
    @test_throws "a recording cannot hold its host positions" CUDA.capture(() -> tensor_chunk_attention!(out, y, R, 0, kc, vc, 0, hd, nh, nkv, 1, DEV_BACKEND))
    @test_throws "y must start on a 16-byte boundary" tensor_chunk_attention!(out, view(y, 2:(R * T + 1)), R, 0, kc, vc, 0, hd, nh, nkv, 1, DEV_BACKEND)
    @test_throws "a cache of 128 slots cannot hold the 129 positions 32 tokens from 97 attend" tensor_chunk_attention!(out, y, R, 0, kc, vc, ns - T + 1, hd, nh, nkv, 1, DEV_BACKEND)
end
