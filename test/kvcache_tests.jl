@testitem "FP8 E4M3 cache conversion equals ggml's bit for bit" begin
    using AnviLLM, Libdl, Random
    using AnviLLM: f8_e4m3_encode, f8_e4m3_decode, quantize_kv_row!, dequantize_kv_row!, kv_row_bytes

    # ggml's FP8 conversions need llama.cpp v1.0 or later.
    function ggml_with_f8()
        for path in (AnviLLM.libggml_base(), joinpath(homedir(), "Documents", "claude", "llama.cpp-v1", "build", "bin", "libggml-base.so"))
            isfile(path) || continue
            lib = Libdl.dlopen(path)
            !isnothing(Libdl.dlsym(lib, :quantize_row_f8_e4m3_ref; throw_error = false)) && return lib
        end
        error("no libggml-base with FP8 conversions: set ANVILLM_LIBGGML_BASE to the libggml-base.so of llama.cpp v1.0 or later")
    end
    lib = ggml_with_f8()
    ggml_encode(x::Vector{Float32}) = (
        y = Vector{UInt8}(undef, length(x));
        GC.@preserve x y ccall(Libdl.dlsym(lib, :quantize_row_f8_e4m3_ref), Cvoid, (Ptr{Float32}, Ptr{UInt8}, Int64), x, y, length(x)); y
    )
    ggml_decode(b::Vector{UInt8}) = (
        x = Vector{Float32}(undef, length(b));
        GC.@preserve b x ccall(Libdl.dlsym(lib, :dequantize_row_f8_e4m3), Cvoid, (Ptr{UInt8}, Ptr{Float32}, Int64), b, x, length(b)); x
    )
    bitsof(x) = reinterpret(UInt32, x)

    @testset "decode, all 256 byte values" begin
        all_bytes = collect(UInt8, 0:255)
        @test bitsof(f8_e4m3_decode.(all_bytes)) == bitsof(ggml_decode(all_bytes))
        @test count(isnan, f8_e4m3_decode.(all_bytes)) == 2
        @test maximum(filter(isfinite, f8_e4m3_decode.(all_bytes))) == 448.0f0
    end

    @testset "encode" begin
        rng = MersenneTwister(11)
        finite = filter(isfinite, f8_e4m3_decode.(collect(UInt8, 0:255)))
        sort!(finite)
        up(x) = nextfloat(x)
        down(x) = prevfloat(x)
        # Every Float16 value; random Float32 bit patterns (NaNs and infinities included); the
        # midpoints between neighboring FP8 values, which are the ties, and their neighbors;
        # random values over the range the cache sees.
        mids = [(a + b) / 2 for (a, b) in zip(finite[1:(end - 1)], finite[2:end])]
        inputs = vcat(
            Float32.(reinterpret(Float16, collect(UInt16, 0:65535))),
            reinterpret(Float32, rand(rng, UInt32, 1_000_000)),
            mids, up.(mids), down.(mids), -mids, finite, [0.0f0, -0.0f0, Inf32, -Inf32, NaN32, 447.9f0, 448.0f0, 464.0f0, 1.0f30],
            exp2.(10 .* randn(rng, Float32, 500_000)) .* rand(rng, Float32[-1, 1], 500_000),
        )
        mine = f8_e4m3_encode.(inputs)
        @test mine == ggml_encode(inputs)
        # Decoding what was encoded is the nearest value: no value of the format is closer.
        ok = filter(x -> isfinite(x) && abs(x) < 448, inputs)[1:100_000]
        got = f8_e4m3_decode.(f8_e4m3_encode.(ok))
        @test all(i -> abs(got[i] - ok[i]) <= minimum(abs.(finite .- ok[i])) + 0.0f0, eachindex(ok))
    end

    @testset "rows" begin
        rng = MersenneTwister(5)
        for x in (randn(rng, Float32, 512), randn(rng, Float32, 512) .* 300, randn(rng, Float32, 512) .^ 3, zeros(Float32, 512))
            q = quantize_kv_row!(Vector{UInt8}(undef, kv_row_bytes(F8E4M3Format(), 512)), F8E4M3Format(), x)
            @test q == ggml_encode(x)
            @test bitsof(dequantize_kv_row!(Vector{Float32}(undef, 512), F8E4M3Format(), q)) == bitsof(ggml_decode(q))
        end
        @test kv_row_bytes(F8E4M3Format(), 256) == 256
    end
end

@testitem "quantize_kv_row! and dequantize_kv_row! equal ggml's (every cache format)" begin
    using AnviLLM, GGUFForge, Libdl, Random
    using AnviLLM: quantize_kv_row!, dequantize_kv_row!, kv_row_bytes

    lib = Libdl.dlopen(AnviLLM.libggml_base())
    function ggml_dequant(sym, bytes, n)
        out = Vector{Float32}(undef, n)
        GC.@preserve bytes out ccall(Libdl.dlsym(lib, sym), Cvoid, (Ptr{UInt8}, Ptr{Float32}, Int64), bytes, out, n)
        return out
    end

    rng = MersenneTwister(7)
    hd = 512
    rows = [
        randn(rng, Float32, hd),
        randn(rng, Float32, hd) .* 40,
        randn(rng, Float32, hd) .^ 3,
        zeros(Float32, hd),
        fill(0.25f0, hd),
        Float32.(rand(rng, -8:8, hd)),
        [iseven(i) ? 1.0f0 : -1.0f0 for i in 1:hd],
    ]
    for (fmt, t, sym) in (
            (Q8_0Format(), GGUFForge.GGML_TYPE_Q8_0, :dequantize_row_q8_0),
            (Q4_0Format(), GGUFForge.GGML_TYPE_Q4_0, :dequantize_row_q4_0),
            (Q4_1Format(), GGUFForge.GGML_TYPE_Q4_1, :dequantize_row_q4_1),
            (Q5_0Format(), GGUFForge.GGML_TYPE_Q5_0, :dequantize_row_q5_0),
            (Q5_1Format(), GGUFForge.GGML_TYPE_Q5_1, :dequantize_row_q5_1),
        )
        @testset "$(typeof(fmt))" for x in rows
            ref = AnviLLM.ggml_quantize_chunk(t, x)
            mine = quantize_kv_row!(Vector{UInt8}(undef, kv_row_bytes(fmt, hd)), fmt, x)
            @test mine == ref
            @test dequantize_kv_row!(Vector{Float32}(undef, hd), fmt, mine) == ggml_dequant(sym, ref, hd)
        end
    end

    # IQ4_NL: no host routine writes the GPU backends' cache blocks, so the codes are checked
    # against a brute-force nearest search and the scale against a Float64 least-squares fit.
    vals = AnviLLM.IQ4NL_VALUES
    fmt = IQ4_NLFormat()
    @testset "IQ4_NLFormat" for x in rows
        q = quantize_kv_row!(Vector{UInt8}(undef, kv_row_bytes(fmt, hd)), fmt, x)
        @test dequantize_kv_row!(Vector{Float32}(undef, hd), fmt, q) == ggml_dequant(:dequantize_row_iq4_nl, q, hd)
        for b in 0:(hd ÷ 32 - 1)
            blk, xb = q[(18b + 1):(18b + 18)], x[(32b + 1):(32b + 32)]
            codes = [j <= 16 ? blk[2 + j] & 0x0f : blk[2 + j - 16] >> 4 for j in 1:32]
            m = xb[argmax(abs.(xb))]
            d0 = m / Float32(vals[1])
            id = iszero(d0) ? 0.0f0 : 1.0f0 / d0
            # Nearest entry, the lower on a tie.
            @test codes == [argmin(k -> (abs(Float64(v * id) - vals[k + 1]), k), 0:15) for v in xb]
            w = Float64.(xb) .^ 2
            c = Float64.(collect(vals)[codes .+ 1])
            ls = sum(w .* c .* xb) / sum(w .* c .^ 2)
            d = Float64(reinterpret(Float16, blk[1:2])[1])
            @test iszero(m) ? iszero(d) : abs(d - ls) <= 2 * eps(Float16(ls))
        end
    end

    @test_throws "does not fill blocks" kv_row_bytes(Q8_0Format(), 48)
    @test_throws "non-finite" quantize_kv_row!(Vector{UInt8}(undef, 34), Q8_0Format(), fill(Inf32, 32))
    @test_throws DimensionMismatch quantize_kv_row!(Vector{UInt8}(undef, 33), Q8_0Format(), zeros(Float32, 32))
end

@testitem "attn_heads! writes block caches as quantize_kv_row! does" setup = [Dev] begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: BlockRows, quantize_kv_row!, dequantize_kv_row!, kv_row_bytes

    rng = MersenneTwister(17)
    hd, nh, nkv, ns, base = 128, 2, 2, 4, 1.0e4
    R, qo, ko, vo = (nh + 2nkv) * hd, 0, nh * hd, (nh + nkv) * hd
    qw, kw = DevArray(randn(rng, Float32, hd)), DevArray(randn(rng, Float32, hd))
    pos = DevArray(Int32[5, 6, 7])  # slots 1, 2 and 3; slot 0 is not written
    blocks(f) = BlockRows(f, devzeros(UInt8, kv_row_bytes(f, hd) * nkv * ns))
    # The bytes of `quantize_kv_row!` for each row of the plain cache `c`'s slots `slots`.
    want(f, c, slots) = reduce(vcat, [quantize_kv_row!(zeros(UInt8, kv_row_bytes(f, hd)), f, r) for r in eachcol(reshape(Array(c), hd, :)[:, (nkv * first(slots) + 1):(nkv * (last(slots) + 1))])])
    rows(b) = reshape(Array(b.data), :, nkv * ns)

    fmts = (Q8_0Format(), Q4_0Format(), Q4_1Format(), Q5_0Format(), Q5_1Format(), IQ4_NLFormat(), F8E4M3Format())
    for (kf, vf) in ((f, f) for f in fmts), y in (randn(rng, Float32, 3R), randn(rng, Float32, 3R) .* 30)
        kc, vc = devzeros(Float32, hd * nkv * ns), devzeros(Float32, hd * nkv * ns)
        yc = DevArray(copy(y))
        attn_heads!(yc, R, qo, ko, vo, kc, vc, qw, kw, nothing, pos, base, 1.0e-6, hd, nh, nkv; rot = 64)
        kb, vb = blocks(kf), blocks(vf)
        yb = DevArray(copy(y))
        attn_heads!(yb, R, qo, ko, vo, kb, vb, qw, kw, nothing, pos, base, 1.0e-6, hd, nh, nkv; rot = 64)
        @test Array(yb) == Array(yc)
        for (c, b, f) in ((kc, kb, kf), (vc, vb, vf))
            @test vec(rows(b)[:, (nkv + 1):end]) == want(f, c, 1:3)
            @test iszero(rows(b)[:, 1:nkv])
        end
    end

    # One position, different formats for keys and values.
    q, k, v = randn(rng, Float32, hd * nh), randn(rng, Float32, hd * nkv), randn(rng, Float32, hd * nkv)
    kc, vc = devzeros(Float32, hd * nkv * ns), devzeros(Float32, hd * nkv * ns)
    attn_heads!(DevArray(copy(q)), DevArray(k), DevArray(v), kc, vc, qw, kw, nothing, DevArray(Int32[9]), base, 1.0e-6, hd, nh, nkv)
    kb, vb = blocks(Q8_0Format()), blocks(Q4_0Format())
    attn_heads!(DevArray(copy(q)), DevArray(k), DevArray(v), kb, vb, qw, kw, nothing, DevArray(Int32[9]), base, 1.0e-6, hd, nh, nkv)
    @test vec(rows(kb)[:, (nkv + 1):(2nkv)]) == want(Q8_0Format(), kc, 1:1)
    @test vec(rows(vb)[:, (nkv + 1):(2nkv)]) == want(Q4_0Format(), vc, 1:1)

    # A non-finite key reads back as NaN, in every block of its row.
    for f in fmts
        k[3] = NaN32
        kn = blocks(f)
        attn_heads!(DevArray(copy(q)), DevArray(k), DevArray(v), kn, blocks(f), qw, kw, nothing, DevArray(Int32[0]), base, 1.0e-6, hd, nh, nkv)
        @test all(isnan, dequantize_kv_row!(zeros(Float32, hd), f, rows(kn)[:, 1]))
        @test all(isfinite, dequantize_kv_row!(zeros(Float32, hd), f, rows(kn)[:, 2]))
    end

    @test_throws "does not fill blocks" attn_heads!(devzeros(Float32, 48), devzeros(Float32, 48), devzeros(Float32, 48), blocks(Q8_0Format()), blocks(Q8_0Format()), devzeros(Float32, 48), devzeros(Float32, 48), nothing, DevArray(Int32[0]), base, 1.0e-6, 48, 1, 1)
    @test_throws "not whole blocks" BlockRows(Q8_0Format(), zeros(UInt8, 35))
end

@testitem "attention! reads block caches as their dequantized values" setup = [Dev] begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: BlockRows, quantize_kv_row!, dequantize_kv_row!, kv_row_bytes

    rng = MersenneTwister(23)
    hd, nh, nkv, ns = 128, 4, 2, 200
    G = nh ÷ nkv
    x = randn(rng, Float32, hd, nkv * ns) .* 2
    # The rows of `x` in `fmt`: the block cache and the values it holds.
    function stored(fmt)
        b = reduce(vcat, [quantize_kv_row!(zeros(UInt8, kv_row_bytes(fmt, hd)), fmt, r) for r in eachcol(x)])
        v = reduce(hcat, [dequantize_kv_row!(zeros(Float32, hd), fmt, r) for r in eachcol(reshape(b, :, nkv * ns))])
        return BlockRows(fmt, DevArray(b)), reshape(v, hd, nkv, ns)
    end
    # Attention of query `q` over positions `first:last` of the values `kv`, `vv`, in Float64.
    function reference(q, kv, vv, first, last)
        out = zeros(hd, nh)
        for h in 0:(nh - 1)
            kvh = h ÷ G
            s = [sum(Float64(q[h * hd + d]) * kv[d, kvh + 1, u % ns + 1] for d in 1:hd) for u in first:last]
            p = exp.(s .- maximum(s))
            out[:, h + 1] = sum(p[i] * vv[:, kvh + 1, u % ns + 1] for (i, u) in enumerate(first:last)) ./ sum(p)
        end
        return vec(out)
    end

    # The tile multiplies of the mma path (several chunks, a backend with `mma_tile`) and Metal's
    # tensor-operation kernels (several tokens) read the values rounded to `Float16`.
    r16(x) = Float32.(Float16.(x))
    mma = AnviLLM.has_mma_tile(DEV_BACKEND)
    tensor = nameof(typeof(DEV_BACKEND)) === :MetalBackend && AnviLLM.has_chunk_matmul(DEV_BACKEND)
    fmts = (Q8_0Format(), Q4_0Format(), Q4_1Format(), Q5_0Format(), Q5_1Format(), IQ4_NLFormat(), F8E4M3Format())
    for (kf, vf) in (((f, f) for f in fmts)..., (Q8_0Format(), Q4_0Format()))
        (kb, kv), (vb, vv) = stored(kf), stored(vf)
        scratch = devzeros(Float32, attention_scratch_length(ns, nh, hd; tokens = 3))
        # One chunk, several chunks, and several chunks wrapping the ring.
        @testset "$(typeof(kf)), $(typeof(vf)), positions $first:$last" for (first, last) in ((0, 40), (0, 199), (150, 330))
            q = randn(rng, Float32, hd * nh) ./ 4
            out = devzeros(Float32, hd * nh)
            attention!(out, DevArray(q), kb, vb, scratch, first, last, hd, nh, nkv, ns)
            rounded = mma && AnviLLM.attention_chunks(last, 0) > 1
            @test Array(out) ≈ reference(q, (rounded ? r16.((kv, vv)) : (kv, vv))..., first, last) rtol = 1.0e-5
        end
        # The last position read from the device, with a window, and three tokens.
        q = randn(rng, Float32, hd * nh * 3) ./ 4
        out = devzeros(Float32, hd * nh)
        attention!(out, DevArray(q[1:(hd * nh)]), kb, vb, scratch, 119, 150, hd, nh, nkv, ns; last_from = DevArray(Int32[150]), window = 32)
        @test Array(out) ≈ reference(q, kv, vv, 119, 150) rtol = 1.0e-5
        out = devzeros(Float32, hd * nh * 3)
        attention!(out, DevArray(q), kb, vb, scratch, 0, 102, hd, nh, nkv, ns; last_from = DevArray(Int32[100, 101, 102]), tokens = 3)
        kt, vt = mma || tensor ? r16.((kv, vv)) : (kv, vv)
        for t in 0:2
            @test Array(out)[(t * hd * nh + 1):((t + 1) * hd * nh)] ≈ reference(q[(t * hd * nh + 1):((t + 1) * hd * nh)], kt, vt, 0, 100 + t) rtol = 1.0e-5
        end
    end

    kb, _ = stored(Q8_0Format())
    @test_throws "caches need" attention!(devzeros(Float32, 64), devzeros(Float32, 64), kb, kb, devzeros(Float32, 4096), 0, 1, 64, 1, 1, 2)
end

@testitem "Metal's attention kernels read block caches as their Float16-rounded values" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "metal" begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: BlockRows, quantize_kv_row!, dequantize_kv_row!, kv_row_bytes

    rng = MersenneTwister(31)
    nh, nkv, ns = 4, 2, 200
    G = nh ÷ nkv
    # The rows of `x` in `fmt`: the block cache and the values the kernels read, the
    # dequantized values rounded to `Float16`.
    function stored(fmt, x, hd)
        b = reduce(vcat, [quantize_kv_row!(zeros(UInt8, kv_row_bytes(fmt, hd)), fmt, r) for r in eachcol(x)])
        v = reduce(hcat, [dequantize_kv_row!(zeros(Float32, hd), fmt, r) for r in eachcol(reshape(b, :, nkv * ns))])
        return BlockRows(fmt, DevArray(b)), reshape(Float32.(Float16.(v)), hd, nkv, ns)
    end
    function reference(q, kv, vv, last, hd)
        out = zeros(hd, nh)
        for h in 0:(nh - 1)
            kvh = h ÷ G
            s = [sum(Float64(q[h * hd + d]) * kv[d, kvh + 1, u + 1] for d in 1:hd) for u in 0:last]
            p = exp.(s .- maximum(s))
            out[:, h + 1] = sum(p[u + 1] * vv[:, kvh + 1, u + 1] for u in 0:last) ./ sum(p)
        end
        return vec(out)
    end

    fmts = (Q8_0Format(), Q4_0Format(), Q4_1Format(), Q5_0Format(), Q5_1Format(), IQ4_NLFormat(), F8E4M3Format())
    # Three tokens take `attention_partials!` (`attention_tensor_kernel!`), sixteen
    # `attention_direct!` (`attention_flash_kernel!`); head sizes 128 and 256 stage 16 and 8
    # positions per tile.
    for (kf, vf) in (((f, f) for f in fmts)..., (Q8_0Format(), Q4_0Format())), hd in (128, 256), T in (3, 16)
        x = randn(rng, Float32, hd, nkv * ns) .* 2
        (kb, kv), (vb, vv) = stored(kf, x, hd), stored(vf, x, hd)
        q = randn(rng, Float32, hd * nh * T) ./ 4
        lasts = Int32[199 - T + 1 + t for t in 0:(T - 1)]
        scratch = devzeros(Float32, attention_scratch_length(ns, nh, hd; tokens = T))
        out = devzeros(Float32, hd * nh * T)
        attention!(out, DevArray(q), kb, vb, scratch, 0, 199, hd, nh, nkv, ns; last_from = DevArray(lasts), tokens = T)
        got = Array(out)
        @testset "$(typeof(kf)), $(typeof(vf)), hd $hd, $T tokens, token $t" for t in 0:(T - 1)
            r = (t * hd * nh + 1):((t + 1) * hd * nh)
            @test got[r] ≈ reference(q[r], kv, vv, Int(lasts[t + 1]), hd) rtol = 1.0e-5
        end
    end
end

# Exact attention over the values a cache holds, for the attention kernels' tests.
@testmodule AttnRef begin
    using AnviLLM
    using AnviLLM: BlockRows, cache_data, cache_block_format, block_bytes, block_elems, dequantize_kv_row!
    export held_values, exact_attention, rounded_queries

    # The values of a cache on the host: a block cache's as `dequantize_kv_row!` gives them.
    held_values(c::AbstractVector) = Float64.(Array(c))
    function held_values(c::BlockRows)
        fmt, b = cache_block_format(c), Array(cache_data(c))
        return Float64.(dequantize_kv_row!(zeros(Float32, length(b) ÷ block_bytes(fmt) * block_elems(fmt)), fmt, b))
    end
    # Attention of the `nh` heads of `q` over positions `first:last` of caches holding `kv`,
    # `vv` (`hd × nkv × ns`, position `p` in slot `p % ns`), in Float64.
    function exact_attention(q, kv, vv, first, last, hd, nh, nkv, ns)
        G = nh ÷ nkv
        out = zeros(hd * nh)
        for h in 0:(nh - 1)
            kvh = h ÷ G
            row(p) = ((p % ns) * nkv + kvh) * hd
            s = [sum(Float64(q[h * hd + d]) * kv[row(p) + d] for d in 1:hd) for p in first:last]
            w = exp.(s .- maximum(s))
            for d in 1:hd
                out[h * hd + d] = sum(w[i] * vv[row(p) + d] for (i, p) in enumerate(first:last)) / sum(w)
            end
        end
        return out
    end
    # The queries `q` rounded to 8 bits per block of 32 as `attention!` rounds them for Q4_0
    # and Q8_0 keys of one token: scale `max|x| / 127`, codes rounded to nearest, ties away.
    function rounded_queries(q)
        out = zeros(length(q))
        for b in 0:(length(q) ÷ 32 - 1)
            x = q[(32b + 1):(32b + 32)]
            d = maximum(abs, x) / 127.0f0
            out[(32b + 1):(32b + 32)] = iszero(d) ? zeros(32) : Float64.(round.(x ./ d, RoundNearestTiesAway)) .* d
        end
        return out
    end
end

@testitem "attention! of one token over block caches matches exact attention (8-bit queries for Q4_0 and Q8_0 keys)" setup = [Dev, AttnRef] begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: BlockRows, quantize_kv_row!, kv_row_bytes, attention_scratch_length, block_token_attention

    rng = MersenneTwister(37)
    blocks(f, hd, n) = BlockRows(f, DevArray(reduce(vcat, [quantize_kv_row!(zeros(UInt8, kv_row_bytes(f, hd)), f, randn(rng, Float32, hd)) for _ in 1:n])))
    fmts = (Q8_0Format(), Q4_0Format(), Q4_1Format(), Q5_0Format(), Q5_1Format(), IQ4_NLFormat(), F8E4M3Format())
    # The kernel runs on a backend with `mma_tile`. Head sizes 256 (6 and 8 query heads per
    # key/value head) and 512; rings smaller and larger than a tile of 256 positions (and one
    # the positions wrap around); a sliding window; Q8_0 keys with Q4_0 values; one split and
    # many.
    AnviLLM.has_mma_tile(DEV_BACKEND) && for (kf, vf) in (((f, f) for f in fmts)..., (Q8_0Format(), Q4_0Format())),
            (hd, nh, nkv, ns, last, window) in ((256, 24, 4, 71, 70, 0), (256, 24, 4, 1100, 1000, 0), (256, 16, 2, 1100, 1000, 0), (512, 8, 2, 700, 1300, 512), (256, 24, 4, 300, 2000, 300)),
            groups in (nothing, 8, 1024)
        kc, vc = blocks(kf, hd, nkv * ns), blocks(vf, hd, nkv * ns)
        @test block_token_attention(kc, vc, hd, nh ÷ nkv)
        q = randn(rng, Float32, hd * nh) ./ 4
        out = devzeros(Float32, hd * nh)
        first = iszero(window) ? 0 : last - window + 1
        attention!(out, DevArray(q), kc, vc, devzeros(Float32, attention_scratch_length(ns, nh, hd)), first, last, hd, nh, nkv, ns; window, groups)
        qr = kf isa Union{Q4_0Format, Q8_0Format} ? rounded_queries(q) : q
        r = exact_attention(qr, held_values(kc), held_values(vc), first, last, hd, nh, nkv, ns)
        @test maximum(abs.(Array(out) .- r)) / maximum(abs.(r)) < 2.0e-5
    end
    # The fallback of the 4-byte dot products, against their definition.
    for _ in 1:100
        a, b, c = rand(rng, UInt32), rand(rng, UInt32), rand(rng, Int32(-1000):Int32(1000))
        bytes(x, signed) = [signed ? Int32(reinterpret(Int8, (x >> (8k)) % UInt8)) : Int32((x >> (8k)) % UInt8) for k in 0:3]
        @test AnviLLM.dot4_us(a, b, c, nothing) == c + sum(bytes(a, false) .* bytes(b, true))
        @test AnviLLM.dot4_ss(a, b, c, nothing) == c + sum(bytes(a, true) .* bytes(b, true))
    end
end

@testitem "chunk_attention! over block caches matches exact attention" setup = [Dev, AttnRef] begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: BlockRows, chunk_attention!, quantize_kv_row!, kv_row_bytes

    # chunk_attention! takes mma_tile, which not every backend has.
    if AnviLLM.has_mma_tile(DEV_BACKEND)
        rng = MersenneTwister(29)
        blocks(f, hd, n) = BlockRows(f, DevArray(reduce(vcat, [quantize_kv_row!(zeros(UInt8, kv_row_bytes(f, hd)), f, randn(rng, Float32, hd)) for _ in 1:n])))
        fmts = (Q8_0Format(), Q4_0Format(), Q4_1Format(), Q5_0Format(), Q5_1Format(), IQ4_NLFormat(), F8E4M3Format())
        # Against exact attention over the values the caches hold, for each position: head
        # sizes 256 and 512 (one and two wavefronts per head), a sliding window, and Q8_0 keys
        # with Q4_0 values.
        for (kf, vf) in (((f, f) for f in fmts)..., (Q8_0Format(), Q4_0Format())),
                (hd, nh, nkv, window, p0, T, ns) in ((256, 8, 4, 0, 100, 37, 256), (512, 8, 2, 64, 300, 37, 100))
            nq, R, qo = hd * nh, hd * nh + 48, 8
            yh = randn(rng, Float32, R * T) .* 0.3f0
            kc, vc = blocks(kf, hd, nkv * ns), blocks(vf, hd, nkv * ns)
            out = devzeros(Float32, nq * T)
            chunk_attention!(out, DevArray(yh), R, qo, kc, vc, p0, hd, nh, nkv; window)
            got = reshape(Array(out), nq, T)
            kv, vv = held_values(kc), held_values(vc)
            worst = 0.0
            for t in 0:(T - 1)
                p = p0 + t
                oh = exact_attention(yh[(t * R + qo + 1):(t * R + qo + nq)], kv, vv, iszero(window) ? 0 : max(0, p - window + 1), p, hd, nh, nkv, ns)
                worst = max(worst, maximum(abs.(got[:, t + 1] .- oh)) / maximum(abs.(oh)))
            end
            @test worst < 3.0e-5
        end
        kc = BlockRows(Q8_0Format(), devzeros(UInt8, 34 * 96))
        @test_throws "does not fill blocks" chunk_attention!(devzeros(Float32, 48 * 37), devzeros(Float32, 48 * 37), 48, 0, kc, kc, 0, 48, 1, 1)
    end
end

@testitem "chunk_attention! through Float16 staging is as close to exact attention as reading block caches" setup = [Dev, AttnRef] begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: BlockRows, chunk_attention!, chunk_acc_length, quantize_kv_row!, kv_row_bytes

    # chunk_attention! takes mma_tile, which not every backend has.
    if AnviLLM.has_mma_tile(DEV_BACKEND)
        rng = MersenneTwister(31)
        blocks(f, hd, n) = BlockRows(f, DevArray(reduce(vcat, [quantize_kv_row!(zeros(UInt8, kv_row_bytes(f, hd)), f, randn(rng, Float32, hd)) for _ in 1:n])))
        floats(hd, n) = DevArray(Float16.(randn(rng, Float32, hd * n)))
        caches = ((Q4_0Format(), Q4_0Format()), (Q8_0Format(), Q4_0Format()), (Q5_1Format(), IQ4_NLFormat()), (nothing, Q4_0Format()), (F8E4M3Format(), F8E4M3Format()), (nothing, F8E4M3Format()))
        # Rings of 64 and 96 positions, so that the keys take several launches (and one that
        # holds them all); head sizes 256 and 512 (one wavefront per head, and two); a
        # sliding window over a ring.
        for (kf, vf) in caches, (hd, nh, nkv, window, p0, T, ns, S) in (
                    (256, 8, 4, 0, 300, 37, 400, 64), (256, 8, 4, 0, 300, 37, 400, 352),
                    (512, 8, 2, 0, 250, 37, 300, 96), (256, 8, 4, 100, 500, 37, 140, 64),
                )
            nq, R, qo = hd * nh, hd * nh + 48, 8
            yh = randn(rng, Float32, R * T) .* 0.3f0
            kc = isnothing(kf) ? floats(hd, nkv * ns) : blocks(kf, hd, nkv * ns)
            vc = blocks(vf, hd, nkv * ns)
            staging = (k = devzeros(Float16, S * hd * nkv), v = devzeros(Float16, S * hd * nkv), acc = devzeros(Float32, chunk_acc_length(T, nh, hd)))
            run(; kw...) = (out = devzeros(Float32, nq * T); chunk_attention!(out, DevArray(yh), R, qo, kc, vc, p0, hd, nh, nkv; window, parts = 1, kw...); reshape(Array(out), nq, T))
            staged, direct = run(; staging), run()
            kv, vv = held_values(kc), held_values(vc)
            worst_staged = worst_direct = 0.0
            for t in 0:(T - 1)
                p = p0 + t
                oh = exact_attention(yh[(t * R + qo + 1):(t * R + qo + nq)], kv, vv, iszero(window) ? 0 : max(0, p - window + 1), p, hd, nh, nkv, ns)
                worst_staged = max(worst_staged, maximum(abs.(staged[:, t + 1] .- oh)) / maximum(abs.(oh)))
                worst_direct = max(worst_direct, maximum(abs.(direct[:, t + 1] .- oh)) / maximum(abs.(oh)))
            end
            # One part rounds the values, weights and queries to `Float16` either way; the staged
            # keys are split into ranges whose weights are rounded against their own maximum.
            @test worst_staged <= 2 * worst_direct
            @test worst_direct < 3.0e-3
        end
        kc = BlockRows(Q4_0Format(), devzeros(UInt8, 18 * 8 * 4 * 64))
        tiny = (k = devzeros(Float16, 16 * 256 * 4), v = devzeros(Float16, 16 * 256 * 4), acc = devzeros(Float32, chunk_acc_length(37, 8, 256)))
        @test_throws "must hold at least" chunk_attention!(devzeros(Float32, 256 * 8 * 37), devzeros(Float32, (256 * 8 + 48) * 37), 256 * 8 + 48, 0, kc, kc, 0, 256, 8, 4; parts = 1, staging = tiny)
    end
end
@testitem "attention with 16 query heads of 512 per KV head runs within the backend's workgroup memory" setup = [Dev, AttnRef] begin
    using AnviLLM, GGUFForge, Random
    using AnviLLM: BlockRows, quantize_kv_row!, kv_row_bytes, attention_scratch_length

    rng = MersenneTwister(41)
    # Gemma 4's global layers: 16 query heads of 512 per key/value head.
    hd, nh, nkv, ns = 512, 32, 2, 200
    G = nh ÷ nkv
    floats(n) = DevArray(randn(rng, Float32, hd * n))
    blocks(f, n) = BlockRows(f, DevArray(reduce(vcat, [quantize_kv_row!(zeros(UInt8, kv_row_bytes(f, hd)), f, randn(rng, Float32, hd)) for _ in 1:n])))
    # Rounding bound for a softmax over `n` positions of dot products of `hd` terms, as a
    # multiple of the largest value: the scores' error `γ(hd) Σ|q k|` moves each weight by
    # about twice that, and the weighted sum adds `γ(n + 8)`. The unit roundoff is 2^-22,
    # four times Float32's, which covers a backend that multiplies through 22-bit parts.
    γ(n) = n * 2.0^-22 / (1 - n * 2.0^-22)
    for (kc, vc) in ((floats(nkv * ns), floats(nkv * ns)), (blocks(Q8_0Format(), nkv * ns), blocks(Q8_0Format(), nkv * ns)))
        kv, vv = held_values(kc), held_values(vc)
        scratch = devzeros(Float32, attention_scratch_length(ns, nh, hd; tokens = 3))
        # One chunk, several chunks, and several chunks wrapping the ring.
        @testset "$(typeof(kc).name.name) caches, positions $first:$last" for (first, last) in ((0, 40), (0, 199), (150, 330))
            q = randn(rng, Float32, hd * nh) ./ 4
            out = devzeros(Float32, hd * nh)
            attention!(out, DevArray(q), kc, vc, scratch, first, last, hd, nh, nkv, ns)
            ref = exact_attention(q, kv, vv, first, last, hd, nh, nkv, ns)
            n = last - first + 1
            sbound = maximum(sum(abs(q[h * hd + d]) * abs(kv[(((p % ns) * nkv + h ÷ G) * hd) + d]) for d in 1:hd) for h in 0:(nh - 1) for p in first:last)
            @test maximum(abs.(Array(out) .- ref)) <= (2 * γ(hd) * sbound + γ(n + 8)) * maximum(abs, vv)
        end
        # Three tokens.
        q = randn(rng, Float32, hd * nh * 3) ./ 4
        out = devzeros(Float32, hd * nh * 3)
        attention!(out, DevArray(q), kc, vc, scratch, 0, 102, hd, nh, nkv, ns; last_from = DevArray(Int32[100, 101, 102]), tokens = 3)
        for t in 0:2
            qt = q[(t * hd * nh + 1):((t + 1) * hd * nh)]
            ref = exact_attention(qt, kv, vv, 0, 100 + t, hd, nh, nkv, ns)
            sbound = maximum(sum(abs(qt[h * hd + d]) * abs(kv[(((p % ns) * nkv + h ÷ G) * hd) + d]) for d in 1:hd) for h in 0:(nh - 1) for p in 0:102)
            @test maximum(abs.(Array(out)[(t * hd * nh + 1):((t + 1) * hd * nh)] .- ref)) <= (2 * γ(hd) * sbound + γ(110)) * maximum(abs, vv)
        end
    end
end

@testitem "kernels refuse launches whose workgroup memory exceeds the backend's limit" setup = [Dev] begin
    using AnviLLM
    using AnviLLM: workgroup_memory_bytes, check_workgroup_memory, attention_scratch_length

    limit = workgroup_memory_bytes(DEV_BACKEND)
    @test limit == get(Dict("cuda" => 49152, "metal" => 32768), get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu"), 65536)
    @test isnothing(check_workgroup_memory("kernel", limit, DEV_BACKEND))
    @test_throws "kernel needs $(limit + 1) bytes of workgroup memory, over the $limit bytes" check_workgroup_memory("kernel", limit + 1, DEV_BACKEND)
    # One head of 4096 values: the value sums of one wavefront per 32 or 64 lanes alone need
    # more than 64 KiB.
    hd = 4096
    c = devzeros(Float32, hd * 2)
    @test_throws "attention_head_kernel! needs" attention!(devzeros(Float32, hd), devzeros(Float32, hd), c, c, devzeros(Float32, attention_scratch_length(2, 1, hd)), 0, 1, hd, 1, 1, 2)
    # A key head of 16384 values: the delta rule's two query/key vectors alone need 128 KiB.
    n = 16384
    @test_throws "delta_step_kernel! needs" AnviLLM.delta_step!(
        devzeros(Float32, 1), devzeros(Float32, n), devzeros(Float32, n), devzeros(Float32, n), devzeros(Float32, 1),
        devzeros(Float32, 1), devzeros(Float32, 1), devzeros(Float32, 1), devzeros(Float32, 1), 1, 1, n, 1,
    )
end

@testitem "Kernels decode every FP8 byte as ggml does" setup = [Dev] begin
    using AnviLLM, KernelAbstractions
    using AnviLLM: BlockRows, f8_e4m3_decode, cache_value, cache_load8

    # Row 1 of `bytes`: the 256 byte values, as 8 blocks of 32; `one` reads them one at a
    # time, `eight` through `cache_load8`.
    @kernel function read_values!(one, eight, @Const(c), fmt)
        i = @index(Global, Linear)
        one[i] = cache_value(c, fmt, i)
        if i <= 32
            v = cache_load8(c, fmt, 8 * (i - 1))
            for k in 1:8
                eight[8 * (i - 1) + k] = v[k]
            end
        end
    end
    fmt = F8E4M3Format()
    bytes = collect(UInt8, 0:255)
    c = BlockRows(fmt, DevArray(bytes))
    one, eight = devzeros(Float32, 256), devzeros(Float32, 256)
    read_values!(DEV_BACKEND, 64)(one, eight, c.data, fmt; ndrange = 256)
    devsync()
    want = f8_e4m3_decode.(bytes)
    for got in (Array(one), Array(eight))
        @test isnan.(got) == isnan.(want)
        @test reinterpret(UInt32, got[.!isnan.(got)]) == reinterpret(UInt32, want[.!isnan.(want)])
    end
end
@testitem "Kernels encode FP8 as ggml does" setup = [Dev] begin
    using AnviLLM, KernelAbstractions
    using AnviLLM: f8_e4m3_encode, f8_e4m3_encode4

    @kernel function encode!(out, @Const(x))
        i = @index(Global, Linear)
        w = f8_e4m3_encode4(out, x[4i - 3], x[4i - 2], x[4i - 1], x[4i])
        for k in 1:4
            out[4i - 4 + k] = (w >> (8 * (k - 1))) % UInt8
        end
    end
    # A sample of every binade, the neighbors of the rounding ties and of the saturation
    # bound, zeros, infinities and NaNs of both signs.
    patterns = UInt32.(0:4093:typemax(UInt32))
    edges = Float32[0, 448, 464, 480, 2.0f0^-6, 2.0f0^-9, 1.5f0 * 2.0f0^-9, 2.0f0^-10, 0.5f0 * 2.0f0^-9, Inf, NaN]
    for e in edges, d in -2:2
        u = reinterpret(UInt32, e) + d % UInt32
        push!(patterns, u, u | 0x80000000)
    end
    patterns = vcat(patterns, zeros(UInt32, mod(-length(patterns), 4)))
    x = reinterpret(Float32, patterns)
    out = devzeros(UInt8, length(x))
    encode!(DEV_BACKEND, 64)(out, DevArray(x); ndrange = length(x) ÷ 4)
    devsync()
    @test Array(out) == f8_e4m3_encode.(x)
end
