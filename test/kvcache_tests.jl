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
            ref = AnviLLM.ggml_quantize(t, x)
            mine = quantize_kv_row!(Vector{UInt8}(undef, kv_row_bytes(fmt, hd)), fmt, x)
            @test mine == ref
            @test dequantize_kv_row!(Vector{Float32}(undef, hd), fmt, mine) == ggml_dequant(sym, ref, hd)
        end
    end

    @test_throws "does not fill blocks" kv_row_bytes(Q8_0Format(), 48)
    @test_throws "non-finite" quantize_kv_row!(Vector{UInt8}(undef, 34), Q8_0Format(), fill(Inf32, 32))
    @test_throws DimensionMismatch quantize_kv_row!(Vector{UInt8}(undef, 33), Q8_0Format(), zeros(Float32, 32))
end
