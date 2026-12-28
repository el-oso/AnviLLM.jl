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
    flag = devzeros(UInt32, 1)
    rng = Xoshiro(71)
    ratios = Dict(1 => 0.0, 2 => 0.0)
    # dory2's shape; two query heads per key/value head; one (six token groups per block); six (one token group).
    for (hd, nh, nkv) in ((128, 24, 8), (64, 4, 2), (128, 8, 8), (64, 12, 2)), T in (17, 31, 64, 100), p0 in (0, 5, 63, 64, 65, 1000), parts in (1, 2)
        ns = cld(p0 + T, 64) * 64
        R = hd * nh + 16
        kc, vc = (Float16.(randn(rng, Float32, hd * nkv * ns)) for _ in 1:2)
        y = tc_queries(rng, R, T)
        out = devfill(NaN32, hd * nh * T)
        tensor_chunk_attention!(out, DevArray(y), R, 0, DevArray(kc), DevArray(vc), p0, hd, nh, nkv, parts, DEV_BACKEND; overflow = flag)
        @test iszero(only(Array(flag)))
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
    flag = devzeros(UInt32, 1)
    rng = Xoshiro(72)
    hd, nh, nkv, ns, T = 128, 24, 8, 4096, 64
    p0 = ns - T
    R = hd * nh + 16
    kc, vc = (Float16.(randn(rng, Float32, hd * nkv * ns)) for _ in 1:2)
    y = tc_queries(rng, R, T)
    for parts in (1, 2)
        out = devfill(NaN32, hd * nh * T)
        tensor_chunk_attention!(out, DevArray(y), R, 0, DevArray(kc), DevArray(vc), p0, hd, nh, nkv, parts, DEV_BACKEND; overflow = flag)
        @test iszero(only(Array(flag)))
        # The heads of the first and last key/value heads.
        r, ok = tc_rows_within(reshape(Array(out), hd, nh, T), y, R, Float64.(kc), Float64.(vc), p0, hd, nh, nkv; tokens = 0:(T - 1), heads = [0:2; 21:23], parts)
        @test ok
        @info "tensor_chunk_attention! at position 4096: worst error ÷ bound" parts r
    end
end

@testitem "tensor_chunk_attention! of a one-hot softmax returns the selected position's values exactly, for each position of a key tile" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM
    using AnviLLM: tensor_chunk_attention!
    flag = devzeros(UInt32, 1)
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
        tensor_chunk_attention!(out, DevArray(y), R, 0, DevArray(vec(kc)), DevArray(vec(vc)), p0, hd, nh, nkv, 1, DEV_BACKEND; overflow = flag)
        @test iszero(only(Array(flag)))
        got = reshape(Array(out), hd, nh, T)
        @test all(got[:, h + 1, t + 1] == Float32.(vc[:, h ÷ G + 1, target(t, h) + 1]) for t in 0:(T - 1), h in 0:(nh - 1))
    end
end

@testitem "tensor_chunk_attention! reads no key or value past a row's position: NaN cells above the chunk leave every output finite" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, Random
    using AnviLLM: tensor_chunk_attention!
    flag = devzeros(UInt32, 1)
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
        tensor_chunk_attention!(out, DevArray(randn(rng, Float32, R * T) ./ 8), R, 0, DevArray(Float16.(kc)), DevArray(Float16.(vc)), p0, hd, nh, nkv, 1, DEV_BACKEND; overflow = flag)
        @test iszero(only(Array(flag)))
        @test !any(isnan, Array(out))
    end
end

@testitem "tensor_chunk_attention! gives the same bits for every position however the prompt is cut into chunks" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, Random
    using AnviLLM: tensor_chunk_attention!
    flag = devzeros(UInt32, 1)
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
            tensor_chunk_attention!(view(out, (p0 * nq + 1):((p0 + T) * nq)), view(y, (p0 * R + 1):((p0 + T) * R)), R, 0, kc, vc, p0, hd, nh, nkv, 1, DEV_BACKEND; overflow = flag)
            @test iszero(only(Array(flag)))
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
    flag = devzeros(UInt32, 1)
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
        tensor_chunk_attention!(out, DevArray(y), R, 0, view(kd, 1:n), view(vd, 1:n), p0, hd, nh, nkv, parts, DEV_BACKEND; overflow = flag)
        @test iszero(only(Array(flag)))
        got = reshape(Array(out), hd, nh, T)
        @test !any(isnan, got)
        r, ok = tc_rows_within(got, y, R, Float64.(kc), Float64.(vc), p0, hd, nh, nkv; tokens = 0:(T - 1), heads = 0:(nh - 1), parts)
        @test ok
    end
end

@testitem "tensor_chunk_attention takes dory2's shape with Float16 caches at parts 1 and 2 and block caches at parts 1; its method refuses a recording, a misaligned query, a cache too short and a missing overflow flag" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, CUDA, GGUFForge
    using AnviLLM: tensor_chunk_attention, tensor_chunk_attention!, BlockRows, kv_row_bytes
    flag = devzeros(UInt32, 1)
    hd, nh, nkv, ns, T = 128, 24, 8, 128, 32
    R = hd * nh + 16
    kc, vc = devzeros(Float16, hd * nkv * ns), devzeros(Float16, hd * nkv * ns)
    q8 = BlockRows(Q8_0Format(), devzeros(UInt8, kv_row_bytes(Q8_0Format(), hd) * nkv * ns))
    f32 = devzeros(Float32, hd * nkv * ns)
    @test tensor_chunk_attention(DEV_BACKEND, kc, vc, 0, hd, nh, nkv, 1)
    @test tensor_chunk_attention(DEV_BACKEND, kc, vc, 0, hd, nh, nkv, 2)
    @test !tensor_chunk_attention(DEV_BACKEND, kc, vc, 512, hd, nh, nkv, 1)
    @test !tensor_chunk_attention(DEV_BACKEND, devzeros(Float16, 256 * nkv * ns), devzeros(Float16, 256 * nkv * ns), 0, 256, nh, nkv, 1)
    @test tensor_chunk_attention(DEV_BACKEND, q8, q8, 0, hd, nh, nkv, 1)
    @test tensor_chunk_attention(DEV_BACKEND, kc, q8, 0, hd, nh, nkv, 1)
    @test !tensor_chunk_attention(DEV_BACKEND, q8, q8, 0, hd, nh, nkv, 2)
    @test !tensor_chunk_attention(DEV_BACKEND, f32, f32, 0, hd, nh, nkv, 1)
    @test !tensor_chunk_attention(DEV_BACKEND, kc, q8, 0, hd, nh, nkv, 2)
    # 33 query heads per key/value head: a block of 33 warps is past 1024 threads.
    @test !tensor_chunk_attention(DEV_BACKEND, kc, vc, 0, hd, 33, 1, 1)
    y, out = devzeros(Float32, R * T + 8), devzeros(Float32, hd * nh * T)
    @test_throws "a recording cannot hold its host positions" CUDA.capture(() -> tensor_chunk_attention!(out, y, R, 0, kc, vc, 0, hd, nh, nkv, 1, DEV_BACKEND; overflow = flag))
    @test_throws "y must start on a 16-byte boundary" tensor_chunk_attention!(out, view(y, 2:(R * T + 1)), R, 0, kc, vc, 0, hd, nh, nkv, 1, DEV_BACKEND; overflow = flag)
    @test_throws "a cache of 128 slots cannot hold the 129 positions 32 tokens from 97 attend" tensor_chunk_attention!(out, y, R, 0, kc, vc, ns - T + 1, hd, nh, nkv, 1, DEV_BACKEND; overflow = flag)
    @test_throws "keyword argument `overflow` not assigned" tensor_chunk_attention!(out, y, R, 0, kc, vc, 0, hd, nh, nkv, 1, DEV_BACKEND)
    @test_throws "overflow must be a vector of at least one UInt32" tensor_chunk_attention!(out, y, R, 0, kc, vc, 0, hd, nh, nkv, 1, DEV_BACKEND; overflow = devzeros(Int32, 1))
end

@testitem "tensor_chunk_attention! over block-format caches at parts 1 is within attend_tc_v of the Float64 attention over the values they hold" setup = [Dev, TCBound, AttnRef] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: tensor_chunk_attention!, BlockRows, quantize_kv_row!, kv_row_bytes
    rng = Xoshiro(77)
    blocks(f, hd, n) = BlockRows(f, DevArray(reduce(vcat, [quantize_kv_row!(zeros(UInt8, kv_row_bytes(f, hd)), f, randn(rng, Float32, hd)) for _ in 1:n])))
    fmts = (Q8_0Format(), Q4_0Format(), Q4_1Format(), Q5_0Format(), Q5_1Format(), IQ4_NLFormat(), F8E4M3Format())
    ratios = Dict{Any, Float64}()
    for (kf, vf) in (((f, f) for f in fmts)..., (Q8_0Format(), Q4_0Format())),
            (hd, nh, nkv) in ((128, 24, 8), (64, 12, 2)), T in (31, 100), p0 in (0, 63, 1000)
        ns = cld(p0 + T, 64) * 64
        R = hd * nh + 16
        kc, vc = blocks(kf, hd, nkv * ns), blocks(vf, hd, nkv * ns)
        y = tc_queries(rng, R, T)
        out = devfill(NaN32, hd * nh * T)
        flag = devzeros(UInt32, 1)
        tensor_chunk_attention!(out, DevArray(y), R, 0, kc, vc, p0, hd, nh, nkv, 1, DEV_BACKEND; overflow = flag)
        @test iszero(only(Array(flag)))
        got = reshape(Array(out), hd, nh, T)
        r, ok = tc_rows_within(got, y, R, held_values(kc), held_values(vc), p0, hd, nh, nkv; tokens = 0:(T - 1), heads = 0:(nh - 1), kvexact = false)
        @test ok
        ratios[(kf, vf)] = max(get(ratios, (kf, vf), 0.0), r)
    end
    for (pair, r) in ratios
        @info "tensor_chunk_attention!, block caches: worst error ÷ bound" pair r
    end
end

@testitem "tensor_chunk_attention! over block-format caches at position 4096 (64 key tiles per row) is within attend_tc_v" setup = [Dev, TCBound, AttnRef] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: tensor_chunk_attention!, BlockRows, quantize_kv_row!, kv_row_bytes
    rng = Xoshiro(78)
    hd, nh, nkv, ns, T = 128, 24, 8, 4096, 64
    p0 = ns - T
    R = hd * nh + 16
    blocks(f) = BlockRows(f, DevArray(reduce(vcat, [quantize_kv_row!(zeros(UInt8, kv_row_bytes(f, hd)), f, randn(rng, Float32, hd)) for _ in 1:(nkv * ns)])))
    fmts = (Q8_0Format(), Q4_0Format(), Q4_1Format(), Q5_0Format(), Q5_1Format(), IQ4_NLFormat(), F8E4M3Format())
    for (kf, vf) in (((f, f) for f in fmts)..., (Q8_0Format(), Q4_0Format()))
        kc, vc = blocks(kf), blocks(vf)
        y = tc_queries(rng, R, T)
        out = devfill(NaN32, hd * nh * T)
        flag = devzeros(UInt32, 1)
        tensor_chunk_attention!(out, DevArray(y), R, 0, kc, vc, p0, hd, nh, nkv, 1, DEV_BACKEND; overflow = flag)
        @test iszero(only(Array(flag)))
        r, ok = tc_rows_within(reshape(Array(out), hd, nh, T), y, R, held_values(kc), held_values(vc), p0, hd, nh, nkv; tokens = 0:(T - 1), heads = [0:2; 21:23], kvexact = false)
        @test ok
        @info "tensor_chunk_attention! over block caches at position 4096: worst error ÷ bound" kf vf r
    end
end

@testitem "F8E4M3 values decode to at most 448 in magnitude, inside the Float16 range" begin
    using AnviLLM
    vals = [AnviLLM.f8_e4m3_decode(b) for b in 0x00:0xff]
    @test count(isnan, vals) == 2
    @test maximum(abs, filter(!isnan, vals)) == 448
end

@testitem "tensor_chunk_attention! flags a key past the Float16 range, a value that is not finite and a query past the Float16 range at an attended position, and only there" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: tensor_chunk_attention!, BlockRows, quantize_kv_row!, kv_row_bytes
    rng = Xoshiro(79)
    hd, nh, nkv, T, p0 = 128, 24, 8, 31, 40
    ns = 128
    R = hd * nh + 16
    G = nh ÷ nkv
    rows(f) = reduce(vcat, [quantize_kv_row!(zeros(UInt8, kv_row_bytes(f, hd)), f, randn(rng, Float32, hd)) for _ in 1:(nkv * ns)])
    # Block 0 (dimensions 0:31) of key/value head 0 at position `pos` replaced by a scale and every code: Q8_0 is the
    # Float16 scale then 32 Int8 codes, Q4_0 the scale then 16 bytes of two 4-bit codes (value (q - 8) × scale).
    function plant!(bytes, f, pos, scale, code)
        o = pos * nkv * kv_row_bytes(f, hd)
        b = [reinterpret(UInt8, [Float16(scale)]); f isa Q8_0Format ? fill(reinterpret(UInt8, Int8(code)), 32) : fill(UInt8((code + 8) * 0x11), 16)]
        bytes[o .+ eachindex(b)] = b
        return bytes
    end
    y = DevArray(randn(rng, Float32, R * T) ./ 8)
    function run(f, side, pos, scale, code)
        planted = plant!(rows(f), f, pos, scale, code)
        kc, vc = (BlockRows(f, DevArray(side == s ? planted : rows(f))) for s in (:k, :v))
        out = devfill(NaN32, hd * nh * T)
        flag = devzeros(UInt32, 1)
        tensor_chunk_attention!(out, y, R, 0, kc, vc, p0, hd, nh, nkv, 1, DEV_BACKEND; overflow = flag)
        return !iszero(only(Array(flag))), reshape(Array(out), hd, nh, T)
    end
    # 516 × 127 = 65532 and 8192 × -8 = -65536 round to ±Inf in Float16; 515.5 × 127 = 65468.5 rounds to 65472. The
    # last token's position p0 + T - 1 is masked for every row but the last.
    for side in (:k, :v), pos in (0, p0 + 7, p0 + T - 1)
        @test first(run(Q8_0Format(), side, pos, 516, 127))
        @test first(run(Q4_0Format(), side, pos, 8192, -8))
        @test !first(run(Q8_0Format(), side, pos, 515.5, 127))
    end
    # Positions past the chunk are read for keys (to the end of their tile) and masked, and never for values.
    for side in (:k, :v), pos in (p0 + T, p0 + T + 20, ns - 1)
        @test !first(run(Q8_0Format(), side, pos, 516, 127))
    end
    # A key with a NaN scale is not flagged: it poisons the rows that attend its position, in the heads of its key/value
    # head, as it does exact attention, and the mask replaces its scores elsewhere.
    pos = p0 + 7
    flagged, got = run(Q8_0Format(), :k, pos, NaN, 1)
    @test !flagged
    @test all(isnan(got[d, h + 1, t + 1]) == (h ÷ G == 0 && p0 + t >= pos) for d in 1:hd, h in 0:(nh - 1), t in 0:(T - 1))
    # A value with a NaN scale is flagged, as the zero weights of the rows before it would turn it into NaN there. The
    # rows that attend it give NaN in its 32 dimensions, as exact attention does.
    flagged, got = run(Q8_0Format(), :v, pos, NaN, 1)
    @test flagged
    @test all(isnan(got[d, h + 1, t + 1]) for d in 1:32, h in 0:(G - 1), t in (pos - p0):(T - 1))
    @test first(run(Q4_0Format(), :v, pos, Inf, 1))
    # Float16 caches: an Inf value is flagged and an Inf key is not; a query finite in Float32 but past the Float16 range
    # (70000) is flagged, and one inside it (65000) is not.
    function run16(; kinf = false, vinf = false, q = nothing)
        kc, vc = (Float16.(randn(rng, Float32, hd * nkv * ns)) for _ in 1:2)
        kinf && (kc[pos * nkv * hd + 1] = Inf16)
        vinf && (vc[pos * nkv * hd + 1] = Inf16)
        yq = randn(rng, Float32, R * T) ./ 8
        isnothing(q) || (yq[5R + 3hd + 1] = q)
        flag = devzeros(UInt32, 1)
        tensor_chunk_attention!(devfill(NaN32, hd * nh * T), DevArray(yq), R, 0, DevArray(kc), DevArray(vc), p0, hd, nh, nkv, 1, DEV_BACKEND; overflow = flag)
        return !iszero(only(Array(flag)))
    end
    @test run16(vinf = true)
    @test !run16(kinf = true)
    @test run16(q = 70000.0f0)
    @test !run16(q = 65000.0f0)
    @test !run16()
end

@testitem "prefill! over Q8_0 caches throws for a cached key past the Float16 range, resets, and then prefills; a prefill! of at most SHORT_MAX tokens neither resets nor reads the flag" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, GGUFForge
    using AnviLLM: kv_row_bytes, KVCache
    f = read_gguf(AnviLLM.dory2_synthetic(seed = 7))
    m = load_model(f, DevArray; warm = false, loop_kv = :per_loop)
    st = ModelState(m, DevArray; nctx = 64, chunk = 64, prefill_parts = 1, cache_k = Q8_0Format(), cache_v = Q8_0Format())
    prompt = mod.(11 .* (1:20) .+ 5, 512)
    prefill!(st, m, prompt)
    # The first attention layer's key at position 5, key/value head 0, dimensions 0:31: scale 516, codes 127.
    c = first(s for kind in st.states for layer in kind for s in layer if s isa KVCache)
    nkv = length(c.k.data) ÷ (c.nslots * kv_row_bytes(Q8_0Format(), 64))
    o = 5 * nkv * kv_row_bytes(Q8_0Format(), 64)
    copyto!(c.k.data, o + 1, [reinterpret(UInt8, [Float16(516)]); fill(0x7f, 32)], 1, 34)
    @test_throws "prompt-chunk attention computes in Float16 and met a query or key past its range (65504) or a value that is not finite" prefill!(st, m, prompt, 20)
    @test iszero(only(Array(st.pre.buf.tc_overflow)))
    # Position 5 is written again from the prompt, on a state whose recurrent layers start over.
    logits = Array(prefill!(AnviLLM.reset!(st), m, prompt))
    @test all(isfinite, logits)
    release!(st)
    # A set flag survives a prefill! of SHORT_MAX tokens on an F16 state (no read would throw, no reset would clear it);
    # one more token resets it. That such a call also reads it is the Q8_0 throw above, of 20 tokens.
    st = ModelState(m, DevArray; nctx = 64, chunk = 64, prefill_parts = 2)
    fill!(st.pre.buf.tc_overflow, 1)
    prefill!(st, m, prompt[1:AnviLLM.SHORT_MAX])
    @test only(Array(st.pre.buf.tc_overflow)) == 1
    prefill!(AnviLLM.reset!(st), m, prompt[1:(AnviLLM.SHORT_MAX + 1)])
    @test iszero(only(Array(st.pre.buf.tc_overflow)))
    release!(st)
    release!(m)
end

@testitem "on CUDA, prompt chunks over block caches take the overflow flag and no chunk_attention! staging, and tensor_chunk_attention! attends them" setup = [Dev, RandomGlimmer] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: KVCache
    m = load_model(random_glimmer(MersenneTwister(13)), DevArray; warm = false, nctx = 256)
    st = ModelState(m, DevArray; nctx = 256, chunk = 64, prefill_parts = 1, cache_k = Q8_0Format(), cache_v = Q4_0Format())
    @test haskey(st.pre.buf, :tc_overflow)
    @test !any(k -> haskey(st.pre.buf, k), (:stage_k, :stage_v, :stage_acc))
    tokens = collect(0:163) .% m.embed.M
    @test all(isfinite, Array(prefill!(st, m, tokens[1:100])))
    # A NaN scale in the first value block of position 5 in every cache: only `tensor_chunk_attention!` flags it, so the
    # next chunk's throw shows that the chunk's attention takes it.
    for c in (s for kind in st.states for layer in kind for s in layer if s isa KVCache)
        o = 5 * (length(c.v.data) ÷ c.nslots)
        copyto!(c.v.data, o + 1, collect(reinterpret(UInt8, [NaN16])), 1, 2)
    end
    @test_throws "prompt-chunk attention computes in Float16 and met a query or key past its range (65504) or a value that is not finite" prefill!(st, m, tokens[101:164], 100)
    @test iszero(only(Array(st.pre.buf.tc_overflow)))
    release!(st)
    release!(m)
end

@testitem "on AMDGPU, prompt chunks of more than SHORT_MAX positions over block caches read with one part hold chunk_attention!'s staging buffers and no overflow flag; other states hold neither" setup = [Dev, RandomGlimmer] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, Random
    using AnviLLM: STAGE_POSITIONS, SHORT_MAX, chunk_acc_length, attention_specs
    @test AnviLLM.mma_products(DEV_BACKEND)
    m = load_model(random_glimmer(MersenneTwister(13)), DevArray; warm = false, nctx = 256)
    specs = [a for kind in m.kinds for layer in kind for s in layer for a in attention_specs(s.block)]
    @test !isempty(specs)
    # The staging holds STAGE_POSITIONS positions of the widest layer's keys and values.
    W = maximum(s -> s.hd * s.nkv, specs)
    staged(chunk) = Dict(
        :stage_k => (Float16, STAGE_POSITIONS * W), :stage_v => (Float16, STAGE_POSITIONS * W),
        :stage_acc => (Float32, maximum(s -> chunk_acc_length(chunk, s.nh, s.hd), specs)),
    )
    names = (:stage_k, :stage_v, :stage_acc, :tc_overflow)
    for (chunk, parts, ck, cv) in (
            (64, 1, Q8_0Format(), Q4_0Format()), (64, 1, F16Format(), Q8_0Format()), (64, 1, F16Format(), F16Format()),
            (64, 2, Q8_0Format(), Q4_0Format()), (SHORT_MAX, 1, Q8_0Format(), Q4_0Format()),
        )
        st = ModelState(m, DevArray; nctx = 256, chunk, prefill_parts = parts, cache_k = ck, cache_v = cv)
        got = Dict(k => (eltype(st.pre.buf[k]), length(st.pre.buf[k])) for k in names if haskey(st.pre.buf, k))
        want = chunk > SHORT_MAX && parts == 1 && (ck isa AnviLLM.KVBlockFormat || cv isa AnviLLM.KVBlockFormat) ? staged(chunk) : Dict()
        @test got == want
        release!(st)
    end
    release!(m)
end
