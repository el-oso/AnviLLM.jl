@testitem "qwen35moe speculative decoding with the model's own block equals decoding without drafts (real GGUF)" tags = [:real_model] setup = [Dev] begin
    using AnviLLM, GGUFForge

    f = read_gguf(joinpath(MODELS, "Ornith-1.5-35B-Q4_K_M.gguf"))
    m = load_model(f, DevArray; nctx = 2048)
    @test_throws "shared = true needs the target model" load_draft_head(f, DevArray; shared = true)
    # The file is the model's own: the head takes its embedding and output from the model.
    head = load_draft_head(f, DevArray, m; shared = true)
    @test head.model.embed === m.embed && head.model.output.w === m.output.w
    @test head.model.kinds[1][1][2].block isa Parallel
    tok = GGUFTokenizer(f)
    chat(u) = "<|im_start|>user\n$u<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompts = [
        "Write a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works.",
        "List the planets of the solar system in order from the sun, with one fact about each.",
    ]
    st = ModelState(m, DevArray; nctx = 2048, chunk = 64)
    ds = DraftState(head, DevArray; nctx = 2048, chunk = 64)
    ref_st = ModelState(m, DevArray; nctx = 2048, chunk = 64)
    function plain(prompt, n)
        reset!(ref_st)
        prefill!(ref_st, m, prompt, 0)
        greedy!(ref_st)
        out = [Int(only(Array(ref_st.row)))]
        while length(out) < n
            forward!(ref_st, m, length(prompt) + length(out) - 1)
            greedy!(ref_st)
            push!(out, Int(only(Array(ref_st.row))))
        end
        return out
    end
    for text in prompts
        prompt = tokenize(tok, chat(text); parse_special = true)
        expected = plain(prompt, 120)
        for nmax in (0, 1, 2, 3)
            sp = Speculator(m, head, st, ds; nmax)
            @test generate!(sp, prompt, 120) == expected
            # One draft is kept 72-83% of the time on these prompts (llama.cpp's draft-mtp: 54
            # of 65 on the first, as here); a draft chained on a draft rarely is.
            nmax == 1 && @test sp.accepted > 0.7 * sp.drafted
            release!(sp)
        end
    end
    foreach(release!, (st, ds, ref_st))
    release!(head)
    release!(m)
end

@testitem "matvec_cols! gives each column the product matvec! gives it (float rounding), every format" setup = [Dev] begin
    using AnviLLM, Random

    # Offsets of each format's f16 scale fields within a block, overwritten with finite values.
    f16_fields = Dict(:Q4_K => (0, 2), :Q5_K => (0, 2), :Q6_K => (208,), :Q4_0 => (0,), :Q8_0 => (0,))
    rng = MersenneTwister(77)
    bf16 = Symbol("Core.BFloat16")
    for dtype in (:Q4_K, :Q5_K, :Q6_K, :Q4_0, :Q8_0, :Float32, bf16), trial in 1:6
        fmt = quant_format(dtype)
        be = block_elems(fmt)
        bb = block_bytes(fmt)
        K = be * rand(rng, 1:(be == 256 ? 40 : 200))
        # Few rows split each row's chunks among segments; many fill the device.
        M = rand(rng, (7, 64, 300, 5000))
        nb = M * (K ÷ be)
        raw = rand(rng, UInt8, nb * bb)
        if dtype === :Float32
            raw = collect(reinterpret(UInt8, randn(rng, Float32, nb * be)))
        elseif dtype === bf16
            raw = collect(reinterpret(UInt8, map(v -> UInt16(reinterpret(UInt32, v) >> 16), randn(rng, Float32, nb * be))))
        else
            for b in 0:(nb - 1), off in f16_fields[dtype]
                h = reinterpret(UInt16, Float16(0.5 + 0.5 * rand(rng)))
                raw[b * bb + off + 1] = h % UInt8
                raw[b * bb + off + 2] = (h >> 8) % UInt8
            end
        end
        w = QWeight(DevArray(collect(reinterpret(AnviLLM.weight_eltype(fmt), raw))), fmt, K, M)
        ids = DevArray(Int32[0])
        for T in 1:AnviLLM.COLS_MAX
            x = DevArray(randn(rng, Float32, T * K))
            ldy, yoff = M + 5, 3
            y = devzeros(Float32, (T - 1) * ldy + yoff + M)
            matvec_cols!(y, w, x, T; ldy, yoff)
            for t in 1:T
                one = devzeros(Float32, M)
                AnviLLM.matvec!(one, w, view(x, ((t - 1) * K + 1):(t * K)), ids)
                got, ref = Array(view(y, ((t - 1) * ldy + yoff + 1):((t - 1) * ldy + yoff + M))), Array(one)
                @test maximum(abs, got .- ref) <= 2.0e-6 * maximum(abs, ref)
            end
        end
    end
    w = QWeight(devzeros(UInt8, 144), Q4KFormat(), 256, 1)
    @test_throws "columns are not in" matvec_cols!(devzeros(Float32, 40), w, devzeros(Float32, 256 * 9), 9)
    @test_throws "y has" matvec_cols!(devzeros(Float32, 1), w, devzeros(Float32, 512), 2)
end

@testitem "Q8_0: matvec_cols! gives the same bits with its chunk loop rolled and unrolled" setup = [Dev] begin
    using AnviLLM, Random
    # `rolled_chunks` changes only how the compiler lays out the loop over chunks, never the order of a sum.
    rng = MersenneTwister(8801)
    fmt = Q8_0Format()
    K, M, bb = 32 * 208, 300, block_bytes(fmt)
    nb = M * (K ÷ 32)
    raw = rand(rng, UInt8, nb * bb)
    for b in 0:(nb - 1)
        h = reinterpret(UInt16, Float16(0.5 + 0.5 * rand(rng)))
        raw[b * bb + 1], raw[b * bb + 2] = h % UInt8, (h >> 8) % UInt8
    end
    w = QWeight(DevArray(collect(reinterpret(AnviLLM.weight_eltype(fmt), raw))), fmt, K, M)
    product(x, T) = (y = devzeros(Float32, T * M); Base.invokelatest(matvec_cols!, y, w, x, T); Array(y))
    xs = [DevArray(randn(rng, Float32, T * K)) for T in 1:AnviLLM.COLS_MAX]
    @test AnviLLM.rolled_chunks(fmt)
    rolled = [product(xs[T], T) for T in 1:AnviLLM.COLS_MAX]
    try
        @eval AnviLLM rolled_chunks(::Q8_0Format) = false
        @test !Base.invokelatest(AnviLLM.rolled_chunks, fmt)
        @test all(T -> product(xs[T], T) == rolled[T], 1:AnviLLM.COLS_MAX)
    finally
        @eval AnviLLM rolled_chunks(::Q8_0Format) = true
    end
    @test Base.invokelatest(AnviLLM.rolled_chunks, fmt)
end

@testitem "Q8_0: matvec_cols! at a 6656-wide weight of 8192 rows spills no registers on AMDGPU" setup = [Dev] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "amdgpu" begin
    using AnviLLM, AMDGPU
    # With 8192 rows each lane walks 26 chunks of a row; a fully unrolled walk takes every VGPR and spills.
    fmt = Q8_0Format()
    K, M = 6656, 8192
    w = QWeight(devzeros(AnviLLM.weight_eltype(fmt), M * (K ÷ 32) * block_bytes(fmt) ÷ sizeof(AnviLLM.weight_eltype(fmt))), fmt, K, M)
    for T in (2, 8)
        x, y = devzeros(Float32, T * K), devzeros(Float32, T * M)
        io = IOBuffer()
        AMDGPU.@device_code_gcn io = io matvec_cols!(y, w, x, T)
        @test occursin(r"; ScratchSize: 0\n", String(take!(io)))
    end
end

@testitem "cols_project! over 1 to SHORT_MAX columns: each column within rounding of its Float64 product, the rest of a strided y untouched" setup = [Dev] begin
    using AnviLLM, Random

    # Float32 weights, and Q8_0 weights of scale 2^-6 (every value exact), so the Float64 product of
    # the stored values is the exact product. A term rounds at most four times (its value's scale
    # products, the value, its product with x) and a sum of K terms in any order K - 1 times:
    # |y - W x| <= γ(K + 4) Σ |w x|, γ(n) = n u / (1 - n u), u = eps(Float32) / 2.
    u = eps(Float32) / 2
    γ(n) = n * u / (1 - n * u)
    rng = MersenneTwister(16)
    for (fmt, K, M) in ((F32Format(), 320, 37), (Q8_0Format(), 320, 300), (Q8_0Format(), 4096, 40))
        if fmt isa F32Format
            W = randn(rng, Float32, M, K)
            w = QWeight(DevArray(vec(permutedims(W))), fmt, K, M)
        else
            q = rand(rng, Int8, K, M)
            raw = UInt8[]
            for r in 1:M, b in 0:(K ÷ 32 - 1)
                append!(raw, reinterpret(UInt8, [Float16(1 / 64)]), reinterpret(UInt8, q[(32b + 1):(32b + 32), r]))
            end
            W = Float32.(permutedims(q)) ./ 64
            w = QWeight(DevArray(collect(reinterpret(AnviLLM.weight_eltype(fmt), raw))), fmt, K, M)
        end
        Wd = Float64.(W)
        for T in 1:AnviLLM.SHORT_MAX
            x = randn(rng, Float32, K * T)
            ldy, yoff = M + 5, 3
            y = DevArray(fill(NaN32, T * ldy + yoff))
            AnviLLM.cols_project!(y, w, DevArray(x), T; ldy, yoff)
            yh = Array(y)
            for t in 1:T
                xt = Float64.(x[((t - 1) * K + 1):(t * K)])
                got = yh[((t - 1) * ldy + yoff + 1):((t - 1) * ldy + yoff + M)]
                @test all(abs.(got .- Wd * xt) .<= γ(K + 4) .* (abs.(Wd) * abs.(xt)))
            end
            written = falses(length(yh))
            foreach(t -> written[((t - 1) * ldy + yoff + 1):((t - 1) * ldy + yoff + M)] .= true, 1:T)
            @test all(isnan, yh[.!written])
        end
    end
end

@testitem "prefill! of up to SHORT_MAX positions gives every position's logits within rounding of the output head's Float64 product" setup = [Dev, GGMLRef, ProductBound] begin
    using AnviLLM, GGUFForge, KernelAbstractions

    # Random weights. Each position's logits against the Float64 product of the output head's
    # dequantized rows (ggml's) with the position's normalized output, which `prefill!` leaves in
    # `pre.h`. The head's shape has no measured route, so `prefill!` takes `cols_project!`: a Q6_K
    # value is `d * sc * q` rounded once, as ggml rounds it, so the bound is the product's,
    # |l - W h| <= γ(n + 4) Σ |w h| (see the `cols_project!` item). The tile product a measured
    # route can take is checked on the same `pre.h` with the state's parts, within `ProductBound`'s bound.
    f = read_gguf(AnviLLM.nemochonk_synthetic(; seed = 5))
    m = load_model(f, DevArray; warm = false, nctx = 128)
    raw, dtype, fmt, n, V = AnviLLM.tensor_layout(f, "output.weight")
    @test n == m.nembd && iszero(m.output.softcap)
    rowbytes = n ÷ block_elems(fmt) * block_bytes(fmt)
    W = permutedims(reduce(hcat, [Float64.(ggml_row(raw, dtype, r * rowbytes, n, rowbytes)) for r in 0:(V - 1)]))
    u = eps(Float32) / 2
    γ(k) = k * u / (1 - k * u)
    st = ModelState(m, DevArray; nctx = 128, chunk = AnviLLM.SHORT_MAX)
    backend = get_backend(st.logits)
    tb = ProductBound.weight_tables(m.output.w)
    @test maximum(abs, tb.W .- W) <= 1.0e-12 * maximum(abs, W)
    @test all(T -> isnothing(AnviLLM.measured_route(m.output.w, T, backend)), 1:AnviLLM.SHORT_MAX)
    # Chunks past `COLS_MAX`, a whole `SHORT_MAX`, and one of at most `COLS_MAX`.
    sizes = (9, 12, AnviLLM.SHORT_MAX, 3)
    for (T, p) in zip(sizes, cumsum((0, sizes[1:(end - 1)]...)))
        toks = Int32.(mod.(7 .* (p .+ (1:T)) .+ 3, 500))
        logits = devzeros(Float32, V * T)
        prefill!(st, m, toks, p; logits)
        got = reshape(Array(logits), V, T)
        h = reshape(Float64.(Array(st.pre.h)[1:(n * T)]), n, T)
        @test all(abs.(got .- W * h) .<= γ(n + 4) .* (abs.(W) * abs.(h)))
        @test got[:, T] == Array(st.logits)
        # A backend with `has_chunk_matmul` but without a tile bound (`tile_products`) runs `:tile` as its own
        # `packed_matmul!`, whose matrix operation has no documented order of operations.
        if !AnviLLM.has_chunk_matmul(backend) || ProductBound.tile_products(backend)
            y = devzeros(Float32, V * T)
            scratch = (; packed = st.pre.packed, act = nothing, few = nothing)
            AnviLLM.dflash_product!(y, m.output.w, view(st.pre.h, 1:(n * T)), T, scratch; parts = st.pre.parts, prefer = :tile)
            e = ProductBound.product_bound(:tile, tb, nothing, backend, h; parts = st.pre.parts)
            @test all(abs.(reshape(Array(y), V, T) .- W * h) .<= e)
        end
    end
    release!(st)
    release!(m)
end

@testitem "lookup-only speculation on a synthetic muse-glimmer with window 64 and a context past the ring, with rejections, equals plain decoding" setup = [Dev] begin
    using AnviLLM, GGUFForge

    m = load_model(first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer")))), DevArray; warm = false, nctx = 256)
    # The synthetic weights are all zero, so the target always chooses token 0. The prompt repeats a
    # period "0 0" + 7 other tokens and ends in a 0: after the target's first 0 the history ends in
    # "0 0", the lookup (key of 2 tokens, drafts of up to 7) finds that pair at the start of the last
    # period and proposes the 7 tokens after it, and the target rejects them at the first position.
    # A cycle then verifies a chunk of 8 positions, the state's whole chunk, with a rejection. The
    # prompt alone is past the ring of 64 + 8 - 1 slots.
    prompt = [repeat([0, 0, 11, 22, 33, 44, 55, 66, 77], 12); 0]
    ntokens = 120

    ref = ModelState(m, DevArray; nctx = 256, chunk = 8)
    prefill!(ref, m, prompt)
    want = Int[]
    for p in length(prompt):(length(prompt) + ntokens - 1)
        greedy!(ref)
        t = Int(only(Array(ref.row)))
        push!(want, t)
        forward!(ref, m, Int32(t), p)
    end

    st = ModelState(m, DevArray; nctx = 256, chunk = 8)
    @test_throws "exceeds the state's chunk of 8" AnviLLM.enable_trail!(st, 9)
    lookup = AnviLLM.Lookup(["ngram-simple"]; spec_ngram_simple_size_n = 2, spec_ngram_simple_size_m = 7)
    sp = Speculator(m, st; nmax = 7, lookup)
    out = [AnviLLM.start!(sp, prompt)]
    cycles = Tuple{Int, Int}[]    # (drafts, accepted) of each cycle
    contexts = Int[]    # tokens of context at the start of each cycle
    settled = Ref(false)
    while length(out) < ntokens
        drafted, accepted = sp.drafted, sp.accepted
        push!(contexts, sp.n)
        append!(out, AnviLLM.cycle!(sp))
        push!(cycles, (sp.drafted - drafted, sp.accepted - accepted))
        if !settled[] && last(cycles)[1] > 0 && iszero(last(cycles)[2])
            # A fully rejected cycle: the state holds the positions up to and including the last token
            # the cycle kept; plain steps decode the rest from there.
            settled[] = true
            AnviLLM.settle!(sp, sp.n)
            pos = sp.n
            while length(out) < ntokens
                forward!(st, m, Int32(out[end]), pos)
                greedy!(st)
                push!(out, Int(only(Array(st.row))))
                pos += 1
            end
        end
    end
    resize!(out, ntokens)
    @test out == want
    # A full chunk of 8 positions with a rejection is the binding case for a ring of 64 + 8 - 1 slots.
    @test sum(first, cycles) > 0
    @test any(c -> c[1] == 7 && c[2] < 7, cycles)
    @test any(i -> cycles[i][1] == 7 && cycles[i][2] < 7 && contexts[i] > 64 + 8 - 1, eachindex(cycles))
    @test settled[]

    # Prefilled chunks after speculation read the same keys as after plain decoding.
    tail = Int.(mod.(13 .* (1:20) .+ 1, 200))
    at = length(prompt) + ntokens - 1
    prefill!(ref, m, tail, at)
    prefill!(st, m, tail, at)
    @test Array(st.logits) == Array(ref.logits)
    foreach(release!, (ref, st, sp, m))
end
