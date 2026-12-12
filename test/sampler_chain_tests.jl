# The host sampler chain against llama.cpp's tests/test-sampling.cpp vectors and independent
# Float64 references. These items run on the host only.

@testmodule ChainRef begin
    export cands, finish!, probs_of, close_to
    using AnviLLM
    const AL = AnviLLM

    # `sampler_tester(probs, ...)`: logits are `logf(p)`, the candidates unsorted and in token order.
    cands(probs) = AL.Candidates([AL.Candidate(Int32(i - 1), log(Float32(p)), Float32(p)) for (i, p) in enumerate(probs)], false, true, 0)
    # `llama_sampler_init_dist(0)`, which leaves the normalized probabilities in the candidates.
    finish!(c) = (AL.dist!(c, AL.MT19937(UInt32(0))); c)
    probs_of(c) = Float32[x.p for x in c.data]
    close_to(a, b; tol = 1.0e-5) = length(a) == length(b) && all(abs.(Float64.(a) .- Float64.(b)) .< tol)
end

@testitem "std::mt19937 and libstdc++'s uniform_real_distribution" begin
    using AnviLLM
    const AL = AnviLLM
    r = AL.MT19937(UInt32(5489))
    @test AL.next_u32!(r) == 3499211612
    for _ in 2:9999
        AL.next_u32!(r)
    end
    # The standard requires the 10000th value of a default-constructed generator.
    @test AL.next_u32!(r) == 4123659995
    r = AL.MT19937(UInt32(0))
    @test [AL.next_u32!(r) for _ in 1:3] == [2357136044, 2546248239, 3071714933]
    # `generate_canonical<double, 53>` takes two draws, the first the low word.
    r = AL.MT19937(UInt32(0))
    @test AL.uniform_double!(r) == (2357136044.0 + 2546248239.0 * 2.0^32) / 2.0^64
    @test AL.next_u32!(r) == 3071714933
    r = AL.MT19937(UInt32(0))
    @test AL.uniform_float!(r) == Float32(2357136044) / 2.0f0^32
end

@testitem "sampler names and characters, as llama.cpp reads them" begin
    using AnviLLM
    names = ["top_k", "TOP-P", "topk", "nucleus", "temp", "typ", "typ-p", "typp", "min_p", "minp", "top_n_sigma", "topnsigma", "dry", "xtc", "penalties", "temperature", "adaptive-p", "infill", "bogus"]
    types, unknown = AnviLLM.sampler_types(names)
    @test types == [:top_k, :top_p, :top_k, :top_p, :temperature, :typ_p, :typ_p, :typ_p, :min_p, :min_p, :top_n_sigma, :top_n_sigma, :dry, :xtc, :penalties, :temperature, :adaptive_p, :infill]
    @test unknown == ["bogus"]
    @test AnviLLM.sampler_types_from_chars("dkypsmtxiea?") == ([:dry, :top_k, :typ_p, :top_p, :top_n_sigma, :min_p, :temperature, :xtc, :infill, :penalties, :adaptive_p], ['?'])
    @test AnviLLM.DEFAULT_SAMPLERS == [:penalties, :dry, :top_n_sigma, :top_k, :typ_p, :top_p, :min_p, :xtc, :temperature]
end

@testitem "temperature, dynamic temperature, top-k, top-p, min-p and top-n-sigma match test-sampling.cpp" setup = [ChainRef] begin
    using AnviLLM
    using .ChainRef
    const AL = AnviLLM
    p4 = [0.1f0, 0.2f0, 0.3f0, 0.4f0]

    for (temp, expected) in ((1.0f0, p4), (0.0f0, [0.0f0, 0.0f0, 0.0f0, 1.0f0]))
        @test close_to(probs_of(finish!(AL.temp_ext!(cands(p4), temp, 0.0f0, 1.0f0))), expected)
    end
    # The dynamic temperature, against its formula in double precision: the range is
    # [temp - delta, temp + delta] by the normalized entropy.
    for (temp, delta, exponent) in ((1.0f0, 0.5f0, 1.0f0), (0.8f0, 0.3f0, 2.0f0), (0.2f0, 0.5f0, 0.5f0))
        pr = Float64.(p4)
        H = -sum(pr .* log.(pr)) / log(length(pr))
        t = max(0.0, temp - delta) + (temp + delta - max(0.0, temp - delta)) * H^exponent
        w = pr .^ (1 / t)
        expected = w ./ sum(w)
        got = probs_of(AL.temp_ext!(cands(p4), temp, delta, exponent))
        # Sorted by descending probability.
        @test close_to(got, sort(expected; rev = true); tol = 1.0e-5)
    end

    for (k, expected) in ((1, [1.0f0]), (3, [0.44444f0, 0.33333f0, 0.22222f0]), (4, [0.4f0, 0.3f0, 0.2f0, 0.1f0]), (0, p4))
        @test close_to(probs_of(finish!(AL.top_k!(cands(p4), k))), expected)
    end

    for (p, expected) in ((0.0f0, [1.0f0]), (0.7f0, [0.571429f0, 0.428571f0]), (0.8f0, [0.44444f0, 0.33333f0, 0.22222f0]), (1.0f0, p4))
        @test close_to(probs_of(finish!(AL.top_p!(cands(p4), p, 0))), expected)
    end

    for (p, expected) in (
            (0.0f0, p4), (0.24f0, p4), (0.26f0, [0.2f0, 0.3f0, 0.4f0] ./ 0.9f0), (0.49f0, [0.2f0, 0.3f0, 0.4f0] ./ 0.9f0),
            (0.51f0, [0.3f0, 0.4f0] ./ 0.7f0), (0.74f0, [0.3f0, 0.4f0] ./ 0.7f0), (0.76f0, [1.0f0]), (1.0f0, [1.0f0]), (1.05f0, [1.0f0]),
        )
        @test close_to(probs_of(finish!(AL.min_p!(cands(p4), p, 0))), expected)
    end

    for (n, expected) in ((1.0f0, [0.0f0, 0.0f0, 0.428571f0, 0.571429f0]), (0.0f0, p4), (3.0f0, p4))
        @test close_to(probs_of(finish!(AL.top_n_sigma!(cands(p4), n))), expected)
    end

    # A single candidate draws from the stream as two do, so the streams stay aligned.
    a, b = AL.MT19937(UInt32(4242)), AL.MT19937(UInt32(4242))
    AL.dist!(cands([1.0f0]), a)
    AL.dist!(cands([0.5f0, 0.5f0]), b)
    @test a.state == b.state && a.index == b.index
end

@testitem "XTC and typical sampling match test-sampling.cpp" setup = [ChainRef] begin
    using AnviLLM
    using .ChainRef
    const AL = AnviLLM
    q = [0.4f0, 0.3f0, 0.2f0, 0.1f0]
    # Probability 0.99 with the stream of seed 0, whose first float is 0.5488.
    for (t, expected) in ((0.09f0, [0.1f0]), (0.19f0, [0.2f0, 0.1f0]), (0.29f0, [0.3f0, 0.2f0, 0.1f0]), (0.39f0, q))
        @test close_to(probs_of(AL.xtc!(cands(q), AL.MT19937(UInt32(0)), 0.99f0, t, 0)), expected)
    end
    # A threshold above one half, or a zero probability, leaves the candidates and the stream alone.
    r = AL.MT19937(UInt32(0))
    c = AL.xtc!(cands(q), r, 0.99f0, 0.6f0, 0)
    @test probs_of(c) == q && r.index == 625
    c = AL.xtc!(cands(q), r, 0.0f0, 0.1f0, 0)
    @test probs_of(c) == q && r.index == 625
    # min_keep stops the removal when it would leave fewer candidates.
    @test close_to(probs_of(AL.xtc!(cands(q), AL.MT19937(UInt32(0)), 0.99f0, 0.09f0, 2)), q)
    # A draw above the probability leaves them (the first float of seed 0 is above 0.5).
    @test close_to(probs_of(AL.xtc!(cands(q), AL.MT19937(UInt32(0)), 0.5f0, 0.09f0, 0)), q)

    @test close_to(probs_of(AL.typical!(cands([0.97f0, 0.01f0, 0.01f0, 0.01f0]), 0.5f0, 0)), [0.97f0])
    @test close_to(probs_of(AL.typical!(cands([0.4f0, 0.2f0, 0.2f0, 0.2f0]), 0.5f0, 0)), [0.2f0, 0.2f0, 0.2f0])
    # Typical sampling against its definition in double precision: the tokens closest to the entropy, to mass p.
    pr = [0.05, 0.3, 0.1, 0.25, 0.02, 0.08, 0.2]
    for p in (0.33, 0.62, 0.91)
        H = -sum(pr .* log.(pr))
        order = sortperm(abs.(-log.(pr) .- H))
        n = findfirst(>(p), cumsum(pr[order]))
        got = AL.typical!(cands(Float32.(pr)), Float32(p), 0)
        @test sort(Int.(getfield.(got.data, :id))) == sort(order[1:n] .- 1)
    end
end

@testitem "penalties and DRY match test-sampling.cpp" setup = [ChainRef] begin
    using AnviLLM
    using .ChainRef
    const AL = AnviLLM
    five = fill(0.2f0, 5)

    function penalties(last, expected, repeat, freq, present)
        p = SamplingParams(; penalty_last_n = length(last), repeat_penalty = repeat, frequency_penalty = freq, presence_penalty = present)
        ch = AL.SamplerChain(p, 5; seed = 0)
        c = AL.apply_chain_penalties!(cands(five), ch, last)
        @test close_to(probs_of(finish!(c)), expected)
    end
    penalties([0], [0, 0.25, 0.25, 0.25, 0.25], 50.0f0, 0.0f0, 0.0f0)
    penalties([0, 1, 2], [0, 0, 0, 0.5, 0.5], 50.0f0, 0.0f0, 0.0f0)
    penalties([0, 1, 2, 0, 0], [0, 0, 0, 0.5, 0.5], 50.0f0, 0.0f0, 0.0f0)
    penalties([0], [0.000011, 0.249997, 0.249997, 0.249997, 0.249997], 1.0f0, 5.0f0, 5.0f0)
    penalties([0, 1, 2], [0.000023, 0.000023, 0.000023, 0.499966, 0.499966], 1.0f0, 5.0f0, 5.0f0)
    penalties([0, 1, 2, 0, 0], [0.0, 0.000023, 0.000023, 0.499977, 0.499977], 1.0f0, 5.0f0, 5.0f0)

    function dry(probs, last, expected, multiplier, base, allowed, last_n, breakers)
        # `llama_sampler_init_dry_testing` takes each breaker as a token sequence: the first token, then the rest.
        p = SamplingParams(;
            dry_multiplier = multiplier, dry_base = base, dry_allowed_length = allowed, dry_penalty_last_n = last_n,
            dry_breakers = [Int32(b[1]) => Int32.(b[2:end]) for b in breakers],
        )
        ch = AL.SamplerChain(p, length(probs); seed = 0)
        c = AL.apply_chain_dry!(cands(probs), ch, last)
        @test close_to(probs_of(finish!(c)), expected)
    end
    four = fill(0.25f0, 4)
    dry(four, [0, 1], [0.25, 0.25, 0.25, 0.25], 1.0f0, 1.1f0, 2, 4, [])
    dry(four, [0, 1, 2, 0, 1], [0.296923, 0.296923, 0.109232, 0.296923], 1.0f0, 1.1f0, 2, 5, [])
    dry(five, [0, 1, 3, 4, 0, 1], fill(0.2, 5), 1.0f0, 1.1f0, 2, 6, [[3]])
    dry(five, [0, 1, 2, 0, 1], [0.241818, 0.241818, 0.032727, 0.241818, 0.241818], 2.0f0, 1.1f0, 2, 5, [])
    dry(five, [0, 1, 2, 3, 4, 0, 1], fill(0.2, 5), 1.0f0, 1.1f0, 4, 7, [])
    # A multiplier of zero disables DRY.
    dry(four, [0, 1, 2, 0, 1], [0.25, 0.25, 0.25, 0.25], 0.0f0, 1.1f0, 2, 5, [])
end

@testitem "top-k, top-p and min-p queues keep the candidates test-sampling.cpp expects" setup = [ChainRef] begin
    using AnviLLM
    using .ChainRef
    const AL = AnviLLM

    # `test_sampler_queue`: logits `log(token id)` for `n_vocab` tokens, then the samplers of `seq` in turn.
    function queue(n_vocab, seq, top_k, top_p, min_p)
        c = AL.Candidates([AL.Candidate(Int32(i), log(Float32(i)), 0.0f0) for i in 0:(n_vocab - 1)], false, true, 0)
        min_token_id = 0
        max_token_id = n_vocab - 1
        for s in seq
            s == 'k' && AL.top_k!(c, top_k)
            s == 'p' && AL.top_p!(c, top_p, 1)
            s == 'm' && AL.min_p!(c, min_p, 1)
            finish!(c)
            size = length(c.data)
            if s == 'k'
                expected_size = min(size, top_k)
                min_token_id = max(min_token_id, n_vocab - top_k)
                @test size == expected_size
                @test c.data[1].id == max_token_id
                @test c.data[expected_size].id == min_token_id
            elseif s == 'p'
                divisor = n_vocab * (n_vocab - 1) ÷ 2 - min_token_id * (min_token_id - 1) ÷ 2
                target = ceil(Int, top_p * Float32(divisor))
                min_token_id = n_vocab
                expected_size = 0
                cumsum = 0
                while true
                    min_token_id -= 1
                    expected_size += 1
                    cumsum += min_token_id
                    cumsum < target || break
                end
                if min_token_id == 1
                    min_token_id -= 1
                    expected_size += 1
                end
                @test size == expected_size
                @test !c.sorted || c.data[1].id == max_token_id
                @test !c.sorted || c.data[expected_size].id == min_token_id
            else
                expected_size = ceil(Int, (1.0f0 - min_p) * n_vocab)
                expected_size = min(max(expected_size, 1), size)
                min_token_id = floor(Int, min_p * n_vocab)
                min_token_id = max(min_token_id, 1)
                min_token_id = max(min_token_id, n_vocab - size)
                min_token_id = min(min_token_id, n_vocab - 1)
                @test size == expected_size
                @test !c.sorted || c.data[1].id == max_token_id
                @test !c.sorted || c.data[expected_size].id == min_token_id
            end
        end
    end
    for (seq, k, p, m) in (
            ("k", 10000, 1.0f0, 1.0f0), ("k", 1, 1.0f0, 1.0f0), ("p", 10000, 1.0f0, 1.0f0), ("p", 10000, 0.0f0, 1.0f0),
            ("m", 10000, 1.0f0, 1.0f0), ("m", 10000, 1.0f0, 1.0f-12), ("k", 100, 1.0f0, 1.0f0), ("p", 10000, 0.0003f0, 1.0f0),
            ("p", 10000, 0.8f0, 1.0f0), ("m", 10000, 1.0f0, 9997.9f0 / 9999.0f0), ("m", 10000, 1.0f0, 0.1f0),
            ("kp", 100, 0.8f0, 0.1f0), ("km", 100, 0.8f0, 0.1f0), ("pk", 100, 0.8f0, 0.1f0), ("pm", 100, 0.8f0, 0.1f0),
            ("mk", 100, 0.8f0, 0.1f0), ("mp", 100, 0.8f0, 9997.9f0 / 9999.0f0), ("mp", 100, 0.8f0, 0.1f0),
            ("kpm", 100, 0.8f0, 0.1f0), ("kmp", 100, 0.8f0, 0.1f0), ("pkm", 100, 0.8f0, 0.1f0), ("pmk", 100, 0.8f0, 0.1f0),
            ("mkp", 100, 0.8f0, 0.1f0), ("mpk", 100, 0.8f0, 0.1f0),
        )
        queue(10000, seq, k, p, m)
    end
end

@testitem "Mirostat follows llama.cpp's update" setup = [ChainRef] begin
    using AnviLLM
    using .ChainRef
    const AL = AnviLLM

    # v2 with probabilities {0.5, 0.3, 0.2} and tau 5: mu starts at 10, no token is cut, and the draw is
    # the first double of seed 0 (0.5928), which falls past the cumulative 0.5, so token 1 (p = 0.3) is chosen.
    p = SamplingParams(; mirostat = 2, temperature = 1.0, mirostat_tau = 5.0, mirostat_eta = 0.1)
    ch = AL.SamplerChain(p, 3; seed = 0)
    @test ch.stages == [:temp, :mirostat_v2] && ch.mu == 10.0f0
    token = AL.chain_sample!(ch, log.(Float32[0.5, 0.3, 0.2]), Int32[])
    @test token == 1 && ch.mu ≈ 10.0f0 - 0.1f0 * (-log2(0.3f0) - 5.0f0)
    # A mu below the surprise of the second token cuts all but p = 0.5.
    ch.mu = 1.5f0
    @test AL.chain_sample!(ch, log.(Float32[0.2, 0.5, 0.3]), Int32[]) == 1
    @test ch.mu ≈ 2.0f0 # the single candidate has probability 1 after the cut

    # v1: runs, draws a token among the likeliest, and moves mu toward the target surprise.
    p = SamplingParams(; mirostat = 1, temperature = 1.0, mirostat_tau = 3.0, mirostat_eta = 0.2)
    ch = AL.SamplerChain(p, 1000; seed = 7)
    logits = Float32.(-log.(1:1000) .* 1.2)
    mus = Float32[]
    for _ in 1:200
        t = AL.chain_sample!(ch, logits, Int32[])
        @test 0 <= t < 1000
        push!(mus, ch.mu)
    end
    @test all(isfinite, mus) && mus != fill(6.0f0, 200)
    # A chain's stream is reproducible from its seed.
    seq(seed) = (c = AL.SamplerChain(p, 1000; seed); [AL.chain_sample!(c, logits, Int32[]) for _ in 1:30])
    @test seq(7) == seq(7) && seq(7) != seq(8)
end

@testitem "the host chain draws from the distribution of llama.cpp's default samplers" begin
    using AnviLLM, Random
    const AL = AnviLLM

    rng = MersenneTwister(21)
    V = 3000
    x = randn(rng, Float32, V) .* 2.5f0
    history = Int32[5, 17, 5, 5, 900, 17]
    function reference(p::SamplingParams)
        l = Float64.(x)
        counts = Dict{Int, Int}()
        for t in history
            counts[t] = get(counts, t, 0) + 1
        end
        for (t, c) in counts
            l[t + 1] = l[t + 1] <= 0 ? l[t + 1] * p.repeat_penalty : l[t + 1] / p.repeat_penalty
            l[t + 1] -= c * p.frequency_penalty + p.presence_penalty
        end
        order = sort(collect(1:V); by = i -> (-l[i], i))
        keep = order[1:(p.top_k > 0 ? min(p.top_k, V) : V)]
        if p.top_p < 1
            c = cumsum(exp.(l[keep] .- l[keep[1]]))
            keep = keep[1:findfirst(>=(p.top_p * c[end]), c)]
        end
        p.min_p > 0 && (keep = filter(i -> l[i] >= l[order[1]] + log(p.min_p), keep))
        w = exp.((l[keep] .- l[keep[1]]) ./ p.temperature)
        pr = zeros(V)
        pr[keep] = w ./ sum(w)
        return pr
    end
    n = 40_000
    function check(p::SamplingParams, pr)
        ch = AL.SamplerChain(p, V; seed = 3)
        counts = zeros(Int, V)
        for _ in 1:n
            counts[AL.chain_sample!(ch, x, history) + 1] += 1
        end
        @test iszero(sum(counts[iszero.(pr)]))
        used = findall(>(0), pr)
        e = pr[used] .* n
        big = e .>= 5
        stat = sum((counts[used][big] .- e[big]) .^ 2 ./ e[big])
        df = count(big) - 1
        @test stat < df + 5 * sqrt(2df)
    end
    for p in (
            SamplingParams(),
            SamplingParams(temperature = 1.3, top_k = 25, top_p = 0.9, min_p = 0.0),
            SamplingParams(temperature = 0.7, top_k = 0, top_p = 0.85, min_p = 0.03, repeat_penalty = 1.4, frequency_penalty = 0.3, presence_penalty = 0.2),
        )
        check(p, reference(p))
    end
end

@testitem "a chain that ends in a temperature of 0 or a top-k of 1 takes the largest candidate and draws nothing" begin
    using AnviLLM
    const AL = AnviLLM
    stages(; kw...) = AL.chain_stages(SamplingParams(; kw...))
    @test stages(temperature = 0)[end] === :greedy
    @test stages(temperature = 0.0, dynatemp_range = 0.5)[end] === :dist
    @test stages(temperature = 0.8)[end] === :dist
    @test stages(samplers = [:temperature, :top_k], top_k = 1)[end] === :greedy
    @test stages(samplers = [:top_k, :temperature], top_k = 1)[end] === :dist
    @test stages(samplers = Symbol[])[end] === :dist
    @test stages(temperature = 0, mirostat = 2) == [:temp, :mirostat_v2]
    logits = Float32[1, 5, 5, 2]
    ch = AL.SamplerChain(SamplingParams(temperature = 0), 4; seed = 1)
    @test AL.chain_sample!(ch, logits, Int32[]) == 1 && ch.rng_dist.index == 625
end

@testitem "a chain asked for probabilities ends in dist and leaves its candidates ordered by probability" begin
    using AnviLLM
    const AL = AnviLLM
    stages(; kw...) = AL.chain_stages(SamplingParams(; kw...); probs = true)
    @test stages(temperature = 0)[end] === :dist
    @test stages(samplers = [:temperature, :top_k], top_k = 1)[end] === :dist
    @test stages(temperature = 0, mirostat = 2) == [:temp, :mirostat_v2]

    # Temperature 0: the largest candidate (the first among equals) has probability 1, the others 0.
    logits = Float32[1, 5, 5, 2, -3, 0]
    ch = AL.SamplerChain(SamplingParams(temperature = 0), 6; seed = 1, probs = true)
    @test AL.chain_sample!(ch, logits, Int32[]) == 1
    c = AL.chain_candidates(ch)
    @test c[1].id == 1 && c[1].p == 1 && all(x -> x.p == 0, c[2:end])

    # After top-k 3, the survivors' probabilities sum to one, in descending order (the sort is stable).
    ch = AL.SamplerChain(SamplingParams(temperature = 1, top_k = 3, top_p = 1, min_p = 0), 6; seed = 1, probs = true)
    token = AL.chain_sample!(ch, logits, Int32[])
    c = AL.chain_candidates(ch)
    z = 2 + exp(-3)
    @test [x.id for x in c] == [1, 2, 3] && [x.p for x in c] ≈ [1 / z, 1 / z, exp(-3) / z]
    @test token in (1, 2, 3)

    # The candidates are those of the latest draw; a chain that has not drawn has none.
    @test isempty(AL.chain_candidates(AL.SamplerChain(SamplingParams(), 6; seed = 1, probs = true)))
end

@testitem "host sampler chain: type-stable stages, and no allocation once warm" begin
    using AnviLLM, StrictMode, Random
    const AL = AnviLLM

    # With checks disabled every guarantee expands to the bare call and passes.
    @test StrictMode.assert_enabled()

    C = AL.Candidates
    stages = [
        (AL.chain_sample!, (AL.SamplerChain, Vector{Float32}, Vector{Int32})),
        (AL.partial_sort!, (C, Int)), (AL.softmax!, (C, Bool)), (AL.apply_temp!, (C, Float32)),
        (AL.top_k!, (C, Int)), (AL.top_p!, (C, Float32, Int)), (AL.min_p!, (C, Float32, Int)),
        (AL.typical!, (C, Float32, Int)), (AL.top_n_sigma!, (C, Float32)),
        (AL.xtc!, (C, AL.MT19937, Float32, Float32, Int)), (AL.temp_ext!, (C, Float32, Float32, Float32)),
        (AL.dist!, (C, AL.MT19937)), (AL.greedy!, (C,)),
        (AL.mirostat!, (C, AL.SamplerChain)), (AL.mirostat_v2!, (C, AL.SamplerChain)),
        (AL.apply_chain_penalties!, (C, AL.SamplerChain, Vector{Int32})),
        (AL.apply_chain_dry!, (C, AL.SamplerChain, Vector{Int32})),
        (AL.next_u32!, (AL.MT19937,)), (AL.uniform_double!, (AL.MT19937,)),
    ]
    for (f, types) in stages
        fs = findings(f, types; guarantees = (:typestable,))
        @test all(x -> x.status === :pass, fs) && !isempty(fs)
    end

    # Allocation is measured, not inferred: the static scan reports every `resize!` as a
    # possible allocation, though these only shrink the buffer or regrow it within capacity.
    # Typical sampling and DRY allocate per draw and are not held to this.
    V = 3000
    x = randn(MersenneTwister(21), Float32, V) .* 2.5f0
    history = Int32[5, 17, 5, 5, 900, 17]
    draw(ch, x, history) = AL.chain_sample!(ch, x, history)
    for p in (
            SamplingParams(),
            SamplingParams(temperature = 1.3, top_k = 25, top_p = 0.9, min_p = 0.0),
            SamplingParams(temperature = 0.7, top_k = 0, top_p = 0.85, min_p = 0.03, repeat_penalty = 1.4, frequency_penalty = 0.3, presence_penalty = 0.2),
            SamplingParams(samplers = [:top_k, :min_p, :temperature], top_k = 100, min_p = 0.05),
            SamplingParams(temperature = 0),
            SamplingParams(dynatemp_range = 0.5),
            SamplingParams(xtc_probability = 0.5, xtc_threshold = 0.1),
            SamplingParams(top_n_sigma = 2.0),
            SamplingParams(logit_bias = [Int32(5) => 1.0f0]),
            SamplingParams(temperature = 0.8, mirostat = 1),
            SamplingParams(temperature = 0.8, mirostat = 2),
        )
        for fresh_task in (false, true)
            ch = AL.SamplerChain(p, V; seed = 3)
            @test iszero(steady_state_report(draw, ch, x, history; warmups = 5, repeats = 3, fresh_task).bytes)
        end
    end
end
