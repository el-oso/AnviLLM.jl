# FQ4_G256 (ggml type 44): blocks of `d::Float16`, `o::Float16` and 128 code bytes, value
# `2i` in the low nibble of byte `i` and `2i + 1` in its high one, each value `(q + o) * d`.
# Every product is compared with the Float64 product of the exact values `(q + o) * d`.
@testsnippet FQ4 begin
    using AnviLLM, Random

    const FQ4 = FQ4_G256Format()
    const u = eps(Float32) / 2
    γ(n) = n * u / (1 - n * u)

    f16bytes(h) = (reinterpret(UInt16, Float16(h)) % UInt8, (reinterpret(UInt16, Float16(h)) >> 8) % UInt8)
    rdf16(raw, i) = reinterpret(Float16, UInt16(raw[i]) | (UInt16(raw[i + 1]) << 8))

    # `nb` blocks of random codes. Scales are finite f16 values from 2^-9 to 64; offsets are
    # mostly in -15..0, so that `q + o` changes sign within a block and the products cancel,
    # and in a quarter of the blocks below 2^-9 in magnitude, where `q + o` needs more than
    # Float32's 24 bits and rounds.
    function fq4_blocks(rng, nb)
        raw = rand(rng, UInt8, nb * 132)
        for b in 0:(nb - 1)
            d = Float16(2.0^rand(rng, -8:6) * (0.5 + 0.5 * rand(rng)))
            o = rand(rng) < 0.25 ? Float16((rand(rng) - 0.5) * 2.0^-8) : Float16(-15 * rand(rng))
            raw[(b * 132 + 1):(b * 132 + 2)] .= f16bytes(d)
            raw[(b * 132 + 3):(b * 132 + 4)] .= f16bytes(o)
        end
        return raw
    end

    # Row `r` (0-based) of the `K`-wide matrix `raw`: Float64 values `(q + o) * d`, and Betelgeuse's
    # `dequantize_row_fq4_g256` values (`(float(q) + o) * d` in Float32).
    function fq4_row(raw, r, K)
        v64 = zeros(Float64, K)
        v32 = zeros(Float32, K)
        for b in 0:(K ÷ 256 - 1)
            base = (r * (K ÷ 256) + b) * 132
            d, o = rdf16(raw, base + 1), rdf16(raw, base + 3)
            for i in 0:127, (k, q) in ((2i, raw[base + 5 + i] & 0x0f), (2i + 1, raw[base + 5 + i] >> 4))
                v64[256b + k + 1] = (Float64(q) + Float64(o)) * Float64(d)
                v32[256b + k + 1] = (Float32(q) + Float32(o)) * Float32(d)
            end
        end
        return v64, v32
    end

    # The Float64 product of row `r` with `x`, and its bound's Σ |w x|.
    function fq4_dot(raw, r, K, x)
        v = fq4_row(raw, r, K)[1]
        return sum(v .* x), sum(abs.(v .* x))
    end

    devweights(raw) = DevArray(collect(reinterpret(AnviLLM.weight_eltype(FQ4), raw)))
end

@testitem "FQ4_G256: registered as ggml's FQ4_G256, 256 values in 132 bytes" setup = [FQ4] begin
    @test quant_format(:FQ4_G256) === FQ4
    @test block_elems(FQ4) == 256 && block_bytes(FQ4) == 132
    @test AnviLLM.weight_eltype(FQ4) === UInt8
    @test AnviLLM.TypeContracts.verified_trait(AnviLLM.AbstractQuantFormat, FQ4_G256Format) isa AnviLLM.TypeContracts.Implemented
end

@testitem "FQ4_G256: dequantization as Betelgeuse's dequantize_row, within two roundings of (q + o) d" setup = [FQ4, Dev] begin
    # `(q + o) * d` in Float32 rounds `q + o`, then the product: |w32 - w| <= γ(2) |w|. The
    # values must also be Betelgeuse's own, bit for bit.
    rng = MersenneTwister(4401)
    for (K, M) in ((256, 1), (512, 7), (6656, 3))
        raw = fq4_blocks(rng, M * (K ÷ 256))
        out = devzeros(Float32, K * M)
        dequant_rows!(FQ4, out, devweights(raw), DevArray(Int32.(0:(M - 1))), K)
        got = Array(out)
        rows = [fq4_row(raw, r, K) for r in 0:(M - 1)]
        v64 = reduce(vcat, first.(rows))
        v32 = reduce(vcat, last.(rows))
        @test got == v32
        @test all(abs.(Float64.(got) .- v64) .<= γ(2) .* abs.(v64))
    end
    # A row out of range is refused before any launch.
    raw = fq4_blocks(rng, 2)
    @test_throws "row indices must be in 0:1" dequant_rows!(FQ4, devzeros(Float32, 256), devweights(raw), DevArray(Int32[2]), 256)
end

@testitem "FQ4_G256: matvec_gather!, gate+up and routed products within rounding of a Float64 product" setup = [FQ4, Dev] begin
    # A term rounds `q + o`, then its product with x is added by a fused multiply-add, the
    # chunk's sum is scaled by `d` in a fused multiply-add into the row's sum, and the lanes'
    # sums are added: at most K + 1 roundings on any term's path, |y - ref| <= γ(K + 1) Σ |w x|.
    # A routed output adds the product with the routing weight and nu - 1 sums: γ(K + 1 + nu).
    # These depths assume `muladd` fuses into one rounding; unfused, the product of each term
    # with x rounds too, one more on every path: γ(K + 2), and γ(K + 2 + nu) routed. A backend
    # may or may not fuse, so the checks use the unfused bounds, which hold either way.
    rng = MersenneTwister(4402)
    # One slot (8 lanes, two rows a lane) at Glimmer's widths and a few rows, and expert
    # gathers of 3 slots (32 lanes, one row) with a shared and with per-slot activations.
    for (K, M, ne, nu, xstride) in ((6656, 37, 1, 1, 0), (19968, 5, 1, 1, 0), (256, 300, 1, 1, 0), (1024, 64, 5, 3, 0), (512, 33, 4, 3, 512))
        raw = fq4_blocks(rng, ne * M * (K ÷ 256))
        ids = Int32.(randperm(rng, ne)[1:nu] .- 1)
        x = randn(rng, Float32, iszero(xstride) ? K : nu * K)
        xs(s) = Float64.(x[((s - 1) * xstride + 1):((s - 1) * xstride + K)])
        y = devzeros(Float32, M * nu)
        matvec_gather!(FQ4, y, devweights(raw), DevArray(x), DevArray(ids), K, M, xstride)
        got = Array(y)
        bad = count(Iterators.product(1:nu, 0:(M - 1))) do (s, r)
            ref, mag = fq4_dot(raw, Int(ids[s]) * M + r, K, xs(s))
            abs(got[(s - 1) * M + r + 1] - ref) > γ(K + 2) * mag
        end
        @test iszero(bad)

        # Gate+up: the second matrix's rows against the same activations.
        raw2 = fq4_blocks(rng, ne * M * (K ÷ 256))
        y1, y2 = devzeros(Float32, M * nu), devzeros(Float32, M * nu)
        AnviLLM.matvec_gather2!(FQ4, y1, y2, devweights(raw), devweights(raw2), DevArray(x), DevArray(ids), K, M, xstride)
        g1, g2 = Array(y1), Array(y2)
        bad2 = count(Iterators.product(1:nu, 0:(M - 1))) do (s, r)
            i = (s - 1) * M + r + 1
            r1, m1 = fq4_dot(raw, Int(ids[s]) * M + r, K, xs(s))
            r2, m2 = fq4_dot(raw2, Int(ids[s]) * M + r, K, xs(s))
            abs(g1[i] - r1) > γ(K + 2) * m1 || abs(g2[i] - r2) > γ(K + 2) * m2
        end
        @test iszero(bad2)

        # Routed: each slot's product times its weight, summed over the slots.
        rw = rand(rng, Float32, nu)
        yout = devzeros(Float32, M)
        AnviLLM.matvec_gather_routed!(FQ4, devzeros(Float32, nu * M), yout, devweights(raw), DevArray(x), DevArray(ids), DevArray(rw), K, M, xstride)
        gr = Array(yout)
        bad3 = count(0:(M - 1)) do r
            terms = [fq4_dot(raw, Int(ids[s]) * M + r, K, xs(s)) for s in 1:nu]
            ref = sum(rw[s] * terms[s][1] for s in 1:nu)
            mag = sum(rw[s] * terms[s][2] for s in 1:nu)
            abs(gr[r + 1] - ref) > γ(K + 2 + nu) * mag
        end
        @test iszero(bad3)
    end
end

@testitem "FQ4_G256: matvec_cols! within rounding of a Float64 product, every column count" setup = [FQ4, Dev] begin
    # A value is `d * q + d * o` in one fused multiply-add (`d * q` and `d * o` are exact in
    # Float32: products of an f16 with an f16 or a 4-bit integer), then its products with
    # the columns are added by fused multiply-adds and the sums of chunks and lanes added: at
    # most K roundings on any term's path, |y - ref| <= γ(K) Σ |w x| per column.
    # This assumes `muladd` fuses; unfused, the value and its product with x round apart, one
    # more on every path: γ(K + 1), the bound checked, which holds either way.
    rng = MersenneTwister(4403)
    for (K, M) in ((6656, 70), (256, 9), (2048, 300))
        raw = fq4_blocks(rng, M * (K ÷ 256))
        w = QWeight(devweights(raw), FQ4, K, M)
        for T in 1:AnviLLM.COLS_MAX
            x = randn(rng, Float32, T * K)
            ldy, yoff = M + 5, 3
            y = devzeros(Float32, (T - 1) * ldy + yoff + M)
            matvec_cols!(y, w, DevArray(x), T; ldy, yoff)
            got = Array(y)
            bad = count(Iterators.product(1:T, 0:(M - 1))) do (t, r)
                ref, mag = fq4_dot(raw, r, K, Float64.(x[((t - 1) * K + 1):(t * K)]))
                abs(got[(t - 1) * ldy + yoff + r + 1] - ref) > γ(K + 1) * mag
            end
            @test iszero(bad)
        end
    end
end

@testitem "FQ4_G256: matvec_cols! at a 6656-wide weight of 8192 rows spills no registers on AMDGPU" setup = [FQ4, Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AMDGPU
    # With 8192 rows each lane walks 26 chunks of a row; a fully unrolled walk takes every VGPR and spills.
    rng = MersenneTwister(4408)
    K, M = 6656, 8192
    w = QWeight(devweights(fq4_blocks(rng, M * (K ÷ 256))), FQ4, K, M)
    for T in (2, 8)
        x, y = DevArray(randn(rng, Float32, T * K)), devzeros(Float32, T * M)
        io = IOBuffer()
        AMDGPU.@device_code_gcn io = io matvec_cols!(y, w, x, T)
        @test occursin(r"; ScratchSize: 0\n", String(take!(io)))
    end
end

@testitem "FQ4_G256: matmul! within rounding of a Float64 product; the tile path's packing order" setup = [FQ4, Dev] begin
    using KernelAbstractions

    A = AnviLLM
    rng = MersenneTwister(4404)
    tiles = A.mma_products(DEV_BACKEND)
    # The tile path stores each weight value `w32` (the dequantized Float32) and each
    # activation `x` as `parts` Float16 values (`v ≈ hi + lo`, `hi = Float16(v)`,
    # `lo = Float16(v - hi)`) and adds, in Float32, the exact products of the pairs of parts
    # `mma_parts_sum` takes: hi·hi, and with two parts hi·lo and lo·hi too, n = K or 3K terms
    # a row. So |y - ref| <= |S - ref| + γ(n) Σ |terms|, with `S` the exact sum of those
    # products, both evaluated in Float64 (whose own rounding adds 2γ₆₄(n) Σ |terms|). A
    # backend without the tiles runs the matvec once per column, within γ(K + 1) Σ |w x|.
    # The tile products of Float16 parts are exact in Float32 whether or not they fuse; the
    # matvec's γ(K + 1) assumes `muladd` fuses, and is γ(K + 2) unfused, the bound checked.
    parts_of(v, P) = (h = Float16(v); P == 1 ? (Float64(h),) : (Float64(h), Float64(Float16(v - Float32(h)))))
    γ64(n) = n * (eps(Float64) / 2) / (1 - n * (eps(Float64) / 2))
    function tile_bound(w32, x, P, ref)
        terms = Float64[]
        for (wv, xv) in zip(w32, x)
            wp, xp = parts_of(wv, P), parts_of(xv, P)
            for i in 1:P, j in 1:P
                i + j <= P + 1 && push!(terms, wp[i] * xp[j])
            end
        end
        mag = sum(abs, terms)
        return abs(sum(terms) - ref) + (γ(length(terms)) + 2γ64(length(terms))) * mag
    end
    for (K, M, Ts) in ((768, 37, (1, 37, 130)), (6656, 70, (1, 37))), P in (1, 2), T in Ts
        raw = fq4_blocks(rng, M * (K ÷ 256))
        x = randn(rng, Float32, K * T)
        y = devzeros(Float32, M * T)
        A.matmul!(y, devweights(raw), DevArray(x), FQ4, K, M; parts = P)
        got = Array(y)
        rows = [fq4_row(raw, r, K) for r in 0:(M - 1)]
        bad = count(Iterators.product(0:(T - 1), 0:(M - 1))) do (t, r)
            v64, v32 = rows[r + 1]
            xt = x[(t * K + 1):((t + 1) * K)]
            ref = sum(v64 .* xt)
            bound = tiles ? tile_bound(v32, xt, P, ref) : γ(K + 2) * sum(abs.(v64 .* xt))
            abs(got[t * M + r + 1] - ref) > bound
        end
        @test iszero(bad)
    end

    # The tile path's order along K: `chunk_values!` with packed sub-groups puts each value at
    # the pass position whose activation `mm_pack_kernel!` takes from `mm_kpos`, on any backend.
    K, M = 768, 2
    raw = fq4_blocks(rng, M * (K ÷ 256))
    nch = A.mm_chunks(FQ4, K)
    CV = A.mm_chunk_values(FQ4)
    for P in (1, 2)
        KP = A.mm_kp(P)
        KT = A.mm_packed_length(FQ4, K, P)
        packed = zeros(Float32, KT)
        for g in 0:(nch - 1)
            sb, j = divrem(g, A.chunks_per_block(FQ4))
            A.chunk_values!(FQ4, packed, raw, sb * 132, j, g * CV, A.mm_group_values(FQ4))
        end
        v32 = fq4_row(raw, 0, K)[2]
        pos = [A.mm_kpos(FQ4, u, p, nch, KP) for p in 0:(KT ÷ KP - 1) for u in 0:(KP - 1)]
        @test all(last, pos)
        @test sort(first.(pos)) == 0:(K - 1)  # noidiom
        @test packed == v32[first.(pos) .+ 1]
        # The packed activations follow the same order.
        x = randn(rng, Float32, K)
        xp = zeros(Float16, P * KT)
        A.mm_pack_kernel!(CPU(), 256)(xp, x, nothing, nothing, 1, FQ4, Val(K), Val(KT), Val(P); ndrange = KT)
        @test xp[1:KT] == Float16.(x[first.(pos) .+ 1])
    end
end

@testitem "FQ4_G256: a GGUF file with a type-44 tensor reads back, loads, and permutes rows" setup = [FQ4, Dev] begin
    using GGUFForge

    # A GGUF v3 file written byte by byte: one key, then an FQ4_G256 tensor of K = 512 by
    # M = 6 and an F32 tensor, at 32-byte alignment.
    rng = MersenneTwister(4405)
    K, M = 512, 6
    raw = fq4_blocks(rng, M * (K ÷ 256))
    norm = randn(rng, Float32, K)
    path = joinpath(mktempdir(), "fq4.gguf")
    wstr(io, s) = (write(io, UInt64(sizeof(s))); write(io, s))
    pad(io) = write(io, zeros(UInt8, cld(position(io), 32) * 32 - position(io)))
    open(path, "w") do io
        write(io, b"GGUF", UInt32(3), UInt64(2), UInt64(1))
        wstr(io, "general.architecture"); write(io, UInt32(8)); wstr(io, "none")
        wstr(io, "w"); write(io, UInt32(2), UInt64(K), UInt64(M), UInt32(44), UInt64(0))
        wstr(io, "n"); write(io, UInt32(1), UInt64(K), UInt32(0), UInt64(cld(length(raw), 32) * 32))
        pad(io)
        write(io, raw)
        pad(io)
        write(io, norm)
    end
    f = read_gguf(path)
    @test GGUFForge.tensor_meta(f, "w").dtype === :FQ4_G256
    @test isnothing(AnviLLM.check_formats(f))
    @test GGUFForge.raw_tensor_bytes(f, "w") == raw
    @test vec(collect(GGUFForge.tensor_data(f, "n"))) == norm

    w = QWeight(f, "w", DevArray)
    @test w.fmt === FQ4 && w.K == K && w.M == M
    out = devzeros(Float32, K * M)
    dequant_rows!(FQ4, out, w.data, DevArray(Int32.(0:(M - 1))), K)
    want = reduce(vcat, [fq4_row(raw, r, K)[2] for r in 0:(M - 1)])
    @test Array(out) == want

    # Rows reordered at load time (as the muse-glimmer recipe reorders q and k): row `i` of
    # the weight is the file's row `rows[i]`.
    rows = [3, 0, 1, 5, 4, 2]
    (p,) = AnviLLM.projections(f, ["w" => rows], DevArray)
    @test p.fmt === FQ4 && p.M == M
    outp = devzeros(Float32, K * M)
    dequant_rows!(FQ4, outp, p.data, DevArray(Int32.(0:(M - 1))), K)
    @test Array(outp) == reduce(vcat, [fq4_row(raw, r, K)[2] for r in rows])
end

@testitem "FQ4_G256: a product takes the column or tile path; the few-column kernel, the int8 product and host rows do not take the format" setup = [FQ4, Dev] begin
    A = AnviLLM
    rng = MersenneTwister(4406)
    # A shape `PRODUCT_ROUTES` holds for Q4_K: the table is keyed by format, so FQ4_G256 takes the unmeasured rule.
    K, M = 6656, 256
    raw = fq4_blocks(rng, M * (K ÷ 256))
    w = QWeight(devweights(raw), FQ4, K, M)
    @test !A.few_format(FQ4) && !A.has_few(DEV_BACKEND, FQ4) && !A.has_int8_matmul(FQ4, DEV_BACKEND) && !A.host_decodable(FQ4)
    @test all(T -> A.product_route(w, T, DEV_BACKEND) === (T <= A.COLS_MAX ? :cols : :tile), 1:A.SHORT_MAX)

    # `prefer = :few` falls back to the column path, within `matvec_cols!`'s γ(K + 1) Σ |w x| of the Float64 product
    # (unfused; γ(K) where `muladd` fuses).
    for T in (3, A.COLS_MAX)
        @test A.resolve_route(w, T, DEV_BACKEND, :few) === :cols
        x = randn(rng, Float32, T * K)
        y = devzeros(Float32, T * M)
        A.dflash_product!(y, w, DevArray(x), T, (; packed = nothing, act = nothing, few = nothing); prefer = :few)
        got = Array(y)
        bad = count(Iterators.product(1:T, 0:(M - 1))) do (t, r)
            ref, mag = fq4_dot(raw, r, K, Float64.(x[((t - 1) * K + 1):(t * K)]))
            abs(got[(t - 1) * M + r + 1] - ref) > γ(K + 1) * mag
        end
        @test iszero(bad)
    end
    @test_throws "matmul_few! has no kernel for FQ4_G256Format" A.matmul_few!(devzeros(Float32, 4M), w, DevArray(randn(rng, Float32, 4K)), 4, A.FEW_VARIANT; scratch = nothing)

    # `int8 = true` on a backend with the int8 route takes the Float16 product for this format: the same launches as
    # without it, the same bits. A backend without the route refuses the request.
    x = DevArray(randn(rng, Float32, 37K))
    if A.has_int8_route(DEV_BACKEND)
        y8, y16 = devzeros(Float32, 37M), devzeros(Float32, 37M)
        A.matmul!(y8, w.data, x, FQ4, K, M; parts = 1, int8 = true)
        A.matmul!(y16, w.data, x, FQ4, K, M; parts = 1)
        @test Array(y8) == Array(y16)
    else
        @test_throws "has no int8 product" A.matmul!(devzeros(Float32, 37M), w.data, x, FQ4, K, M; parts = 1, int8 = true)
    end

    f = A.muse_glimmer_synthetic(; formats = (:FQ4_G256,), embd = :FQ4_G256, output = :FQ4_G256)
    @test_throws "FQ4_G256Format (tensor token_embd.weight)" A.host_qweight(f, "token_embd.weight")
end

@testitem "FQ4_G256: a synthetic muse-glimmer with every weight in the format follows its Float64 residual stream; decoding agrees with prompt chunks" setup = [Dev, DFlashDraftFixture] begin
    using AnviLLM, GGUFForge, Random
    tensors(f) = [info.name for info in f.tensor_infos]
    # Four layers, the last with full attention, the others with the sliding window.
    tf = AnviLLM.muse_glimmer_synthetic(; formats = ntuple(_ -> :FQ4_G256, 4), embd = :FQ4_G256, output = :FQ4_G256)
    randomize!(tf, Xoshiro(41), tensors(tf))
    m = load_model(tf, DevArray; warm = false, nctx = 64)
    @test m.embed.fmt === FQ4_G256Format() && m.output.w.fmt === FQ4_G256Format()
    layers = [0, 2, 3]
    ids = rand(Xoshiro(42), 0:(m.embed.M - 1), 29)
    ref = glimmer_layer_inputs(tf, ids, layers)
    # An empirical margin, as for the other formats' streams (`dflash_tests.jl`): a wrong value order within a block,
    # a wrong row or a dropped offset moves the stream by order one. The same file with its offsets zeroed is such
    # an error and lies more than ten margins away.
    tol = 1.0e-3 * maximum(abs, ref)
    shifted = AnviLLM.muse_glimmer_synthetic(; formats = ntuple(_ -> :FQ4_G256, 4), embd = :FQ4_G256, output = :FQ4_G256)
    randomize!(shifted, Xoshiro(41), tensors(shifted))
    for name in tensors(shifted)
        raw = GGUFForge.raw_tensor_bytes(shifted, name)
        GGUFForge.tensor_meta(shifted, name).dtype === :FQ4_G256 || continue
        for b in 0:(length(raw) ÷ 132 - 1)
            raw[b * 132 .+ (3:4)] .= 0x00
        end
    end
    @test maximum(abs, glimmer_layer_inputs(shifted, ids, layers) .- ref) > 10tol
    V = m.output.w.M
    step = ModelState(m, DevArray; nctx = 64, cache_k = F32Format(), cache_v = F32Format())
    decoded = reduce(hcat, [Array(forward!(step, m, id, p - 1)) for (p, id) in pairs(ids)])
    @test all(isfinite, decoded) && maximum(abs, decoded) > 0.1
    release!(step)
    for chunk in (5, 13)
        if chunk > AnviLLM.COLS_MAX && !AnviLLM.has_chunk_matmul(DEV_BACKEND)
            @info "chunks of $chunk need has_chunk_matmul, which $DEV_BACKEND does not provide"
            continue
        end
        st = ModelState(m, DevArray; nctx = 64, chunk, prefill_parts = 2, cache_k = F32Format(), cache_v = F32Format(), capture = layers)
        got = fill(NaN32, size(ref))
        prefill!(st, m, ids; on_chunk = (s, c) -> (got[:, c] = Array(captured(s, length(c)))))
        err = maximum(abs, got .- ref)
        @info "FQ4_G256, chunk $chunk: largest difference from the Float64 stream $err, tolerance $tol"
        @test err <= tol
        # Every position's logits against the step-by-step ones, by the same margin relative to the largest logit.
        reset!(st)
        worst = 0.0
        for p in 0:chunk:(length(ids) - 1)
            c = (p + 1):min(p + chunk, length(ids))
            L = devzeros(Float32, V * length(c))
            prefill!(st, m, view(ids, c), p; logits = L)
            worst = max(worst, maximum(abs, reshape(Array(L), V, :) .- decoded[:, c]))
        end
        @info "FQ4_G256, chunk $chunk: largest logit difference from decoding $worst of $(maximum(abs, decoded))"
        @test worst <= 1.0e-3 * maximum(abs, decoded)
        release!(st)
    end
    release!(m)
end
