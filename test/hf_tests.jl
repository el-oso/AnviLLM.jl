@testitem "Hugging Face conversion pieces: value-head tiling, recurrent layers, ggml quantization" begin
    using AnviLLM, GGUFForge
    # Two key heads with two value heads each: [k0v0, k0v1, k1v0, k1v1] -> [k0v0, k1v0, k0v1, k1v1].
    hp = Dict("linear_num_key_heads" => 2, "linear_num_value_heads" => 4)
    @test AnviLLM.qwen35_tile_vheads(collect(0:3), 1, 0, 1, hp) == [0, 2, 1, 3]
    # Along dimension 2, after 4 columns left in place.
    x = reshape(1:24, 3, 8)
    @test AnviLLM.qwen35_tile_vheads(x, 2, 4, 1, hp) == x[:, [1, 2, 3, 4, 5, 7, 6, 8]]
    @test_throws DimensionMismatch AnviLLM.qwen35_tile_vheads(collect(0:4), 1, 0, 1, hp)

    f = only(AnviLLM.synthetic_ggufs(Val(:qwen35)))
    md = copy(f.metadata)
    delete!(md, "qwen35.attention.recurrent_layers")
    md["qwen35.full_attention_interval"] = UInt32(4)
    @test AnviLLM.qwen35_recurrent(md) == f.metadata["qwen35.attention.recurrent_layers"]
    md["qwen35.block_count"] = UInt32(9)
    md["qwen35.nextn_predict_layers"] = UInt32(1)
    @test AnviLLM.qwen35_recurrent(md) == vcat(f.metadata["qwen35.attention.recurrent_layers"], false)

    w = Float32.(reshape(sin.(1:(64 * 3)), 64, 3))
    @test AnviLLM.ggml_quantize(GGUFForge.GGML_TYPE_F32, w) == reinterpret(UInt8, vec(w))
    q = AnviLLM.ggml_quantize(GGUFForge.GGML_TYPE_Q8_0, w)
    @test length(q) == 3 * 2 * 34
    # A Q8_0 block: the Float16 scale d = amax/127, then the 32 values times 1/d, rounded
    # half away from zero (ggml's `quantize_row_q8_0_ref`).
    b = w[1:32, 1]
    d = maximum(abs, b) / 127
    @test reinterpret(Float16, q[1:2])[1] == Float16(d)
    @test reinterpret(Int8, q[3:34]) == round.(Int8, b .* (1 / d), RoundNearestTiesAway)
    # ggml's own quantizer is the reference, here and for a view
    @test q == AnviLLM.ggml_quantize_chunk(GGUFForge.GGML_TYPE_Q8_0, w)
    @test AnviLLM.ggml_quantize(GGUFForge.GGML_TYPE_Q8_0, view(w, :, 2:3)) == q[(2 * 34 + 1):end]
    @test_throws ArgumentError AnviLLM.ggml_quantize(GGUFForge.GGML_TYPE_Q8_0, w[1:48, :])
    withenv("ANVILLM_LIBGGML_BASE" => "/nonexistent/libggml-base.so") do
        @test_throws "set ANVILLM_LIBGGML_BASE" AnviLLM.libggml_base()
    end
end
