@testitem "nemochonk hyper-connection reads, writes and head equal a Float64 transcription of llama.cpp's graph" setup = [Dev] begin
    using AnviLLM, Random

    rng = Xoshiro(11)
    S, n = 3, 64
    eps = 1.0e-6
    close(a, b) = maximum(abs, Float64.(a) .- b) ≤ 1.0f-5 * maximum(abs, b)
    rmsnorm64(v, g) = v ./ sqrt(sum(abs2, v) / length(v) + eps) .* g
    # Streams as the S vectors of n values the graph's `streams` holds, flattened.
    streams = randn(rng, Float32, S * n)
    str64(x) = [Float64.(x[((k - 1) * n + 1):(k * n)]) for k in 1:S]
    w = randn(rng, Float32, S)
    mixdata = randn(rng, Float32, S * S)
    # ggml's mul_mat(mix, streams) with `mix` of dims [S, S], k fastest: out[i] = Σ_k data[k + S (i - 1)] streams[k].
    mixmat = reshape(mixdata, S, S)
    norm = 1 .+ 0.3f0 .* randn(rng, Float32, n)
    u = randn(rng, Float32, n)

    read64(x, w, g) = rmsnorm64(sum(Float64(w[k]) .* str64(x)[k] for k in 1:S), Float64.(g))
    function write64(x, mixdata, w, u)
        st = str64(x)
        return vcat([sum(Float64(mixdata[k + S * (i - 1)]) .* st[k] for k in 1:S) .+ Float64(w[i]) .* Float64.(u) for i in 1:S]...)
    end

    r = AnviLLM.HCRead(DevArray(w), DevArray(norm), eps)
    y = DevArray(zeros(Float32, n))
    read!(y, r, DevArray(streams), n)
    @test close(Array(y), read64(streams, w, norm))

    for M in (Float32, Float16)
        h = AnviLLM.HCWrite(DevArray(M.(mixmat)), DevArray(w))
        x = DevArray(copy(streams))
        AnviLLM.write!(x, h, DevArray(u), n)
        @test close(Array(x), write64(streams, M.(mixdata), w, u))
    end

    # The head is a read with the output norm.
    hw = randn(rng, Float32, S)
    head = AnviLLM.HCHead(AnviLLM.HCRead(DevArray(hw), DevArray(norm), eps))
    read!(y, head, DevArray(streams), n)
    @test close(Array(y), read64(streams, hw, norm))

    # The layer's order: the moe read sees the streams before the mixer's write, and the FFN
    # read sees them after it.
    wm = randn(rng, Float32, S)
    wf = randn(rng, Float32, S)
    hm = randn(rng, Float32, S)
    mk() = AnviLLM.HCWrite(DevArray(mixmat), DevArray(hm))
    seen = Dict{Symbol, Vector{Float32}}()
    mixer = (u_, h_) -> (seen[:mixer_in] = Array(h_); u_ .= 1.0f0)
    ffn = (u_, h_, sc) -> (seen[:ffn_in] = Array(h_); seen[:shortcut] = Array(sc); u_ .= 2.0f0)
    blk = AnviLLM.NCBlock(
        mixer, ffn;
        attn_read = AnviLLM.HCRead(DevArray(w), DevArray(norm), eps),
        moe_read = AnviLLM.HCRead(DevArray(wm), DevArray(norm), eps),
        attn_write = mk(),
        ffn_read = AnviLLM.HCRead(DevArray(wf), DevArray(norm), eps),
        ffn_write = mk(),
    )
    x = DevArray(copy(streams))
    AnviLLM.layer!(blk, x, DevArray(zeros(Float32, n)), DevArray(zeros(Float32, n)), DevArray(zeros(Float32, n)), n)
    @test close(seen[:mixer_in], read64(streams, w, norm))
    @test close(seen[:shortcut], read64(streams, wm, norm))
    mid = write64(streams, mixdata, hm, fill(1.0f0, n))
    @test close(seen[:ffn_in], read64(mid, wf, norm))
    @test close(Array(x), write64(mid, mixdata, hm, fill(2.0f0, n)))

    # Without a moe read there is no shortcut and without an FFN the layer ends after its write.
    blk2 = AnviLLM.NCBlock(mixer, nothing; attn_read = blk.attn_read, attn_write = mk())
    x2 = DevArray(copy(streams))
    AnviLLM.layer!(blk2, x2, DevArray(zeros(Float32, n)), DevArray(zeros(Float32, n)), nothing, n)
    @test close(Array(x2), mid)
    @test_throws "all given or all nothing" AnviLLM.NCBlock(mixer, ffn; attn_read = blk.attn_read, attn_write = mk())
end
