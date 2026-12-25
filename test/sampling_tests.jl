@testitem "sample! draws from llama.cpp's filtered distribution" setup = [Dev] begin
    using AnviLLM, Random

    # llama.cpp's sampler chain on the host: penalties, top-k, top-p, min-p, temperature.
    function probabilities(logits, p::SamplingParams, history)
        l = copy(logits)
        V = length(l)
        if p.penalty_last_n > 0 && !isempty(history)
            h = history[max(end - p.penalty_last_n + 1, 1):end]
            for t in unique(h)
                c = count(==(t), h)
                x = l[t + 1]
                x = x <= 0 ? x * p.repeat_penalty : x / p.repeat_penalty
                l[t + 1] = x - (c * p.frequency_penalty + p.presence_penalty)
            end
        end
        order = sort(collect(1:V); by = i -> (-l[i], i))
        keep = order[1:(p.top_k > 0 ? min(p.top_k, V) : V)]
        if p.top_p < 1
            c = cumsum(exp.(Float64.(l[keep]) .- l[keep[1]]))
            keep = keep[1:findfirst(>=(p.top_p * c[end]), c)]
        end
        if p.min_p > 0
            keep = filter(i -> l[i] >= l[order[1]] + log(p.min_p), keep)
        end
        w = exp.((Float64.(l[keep]) .- l[keep[1]]) ./ p.temperature)
        pr = zeros(V)
        pr[keep] = w ./ sum(w)
        return pr
    end

    function draws(x, p, n; history = Int[], seed = 7)
        xd, out = DevArray(x), devzeros(Int32, 1)
        s = Sampler(p, xd; seed)
        counts = zeros(Int, length(x))
        for _ in 1:n
            copyto!(xd, x)
            sample!(out, xd, s, history)
            counts[Array(out)[1] + 1] += 1
        end
        return counts
    end

    # Pearson's statistic over groups of about equal expected count; passes within five
    # standard deviations of its mean.
    function agrees(pr, counts; groups = 40)
        n = sum(counts)
        order = sortperm(pr; rev = true)
        g = min.(floor.(Int, cumsum(pr[order]) .* groups) .+ 1, groups)
        e, o = zeros(groups), zeros(groups)
        for (j, i) in pairs(order)
            e[g[j]] += pr[i] * n
            o[g[j]] += counts[i]
        end
        used = e .> 0
        df = count(used) - 1
        return sum((o[used] .- e[used]) .^ 2 ./ e[used]) < df + 5 * sqrt(2df)
    end

    rng = MersenneTwister(3)
    V = 50_000
    x = randn(rng, Float32, V) .* 3.0f0
    tied = round.(randn(rng, Float32, V) .* 2.0f0; digits = 1)
    history = vcat(rand(rng, 0:(V - 1), 100), fill(argmax(x) - 1, 10))
    cases = [
        (x, SamplingParams()),
        (x, SamplingParams(temperature = 1, top_k = 20, top_p = 1, min_p = 0)),
        (x, SamplingParams(temperature = 1, top_k = 0, top_p = 0.8, min_p = 0)),
        (x, SamplingParams(temperature = 1.2, top_k = 0, top_p = 1, min_p = 0.1)),
        (x ./ 10, SamplingParams(temperature = 1, top_k = 0, top_p = 1, min_p = 0)),
        (tied, SamplingParams(temperature = 0.9, top_k = 30, top_p = 0.7, min_p = 0)),
        (tied, SamplingParams(temperature = 0.9, top_k = 0, top_p = 0.7, min_p = 0)),
        (x, SamplingParams(repeat_penalty = 1.3, frequency_penalty = 0.2, presence_penalty = 0.5)),
    ]
    for (logits, p) in cases
        pr = probabilities(logits, p, history)
        counts = draws(logits, p, 20_000; history)
        @test iszero(sum(counts[iszero.(pr)]))
        @test agrees(pr, counts)
    end

    # Top-p alone over a flat distribution keeps far more logits than one gather holds.
    big = randn(rng, Float32, 262_144) .* 2.5f0
    p = SamplingParams(temperature = 1, top_k = 0, top_p = 0.95, min_p = 0)
    pr = probabilities(big, p, Int[])
    @test count(>(0), pr) > 10 * AnviLLM.SAMPLE_CAP
    counts = draws(big, p, 5_000)
    @test iszero(sum(counts[iszero.(pr)]))
    @test agrees(pr, counts; groups = 20)

    xd, out = DevArray(x), devzeros(Int32, 1)
    seq(seed) = (s = Sampler(SamplingParams(), xd; seed); [(copyto!(xd, x); Array(sample!(out, xd, s))[1]) for _ in 1:30])
    @test seq(5) == seq(5)
    @test seq(5) != seq(6)
    s = Sampler(SamplingParams(temperature = 0), xd; seed = 1)
    @test Array(sample!(out, xd, s))[1] == argmax(x) - 1
    @test Sampler(SamplingParams(top_k = 3000), xd; seed = 1).host isa AnviLLM.SamplerChain
    s = Sampler(SamplingParams(repeat_penalty = 1.1), xd; seed = 1)
    @test_throws "outside the vocabulary" sample!(out, xd, s, [V])
    @test_throws "no logits" sample!(out, devzeros(Float32, 0), s)
end

@testitem "mass_target_integer is the Float64 mass target, bit for bit" begin
    using AnviLLM, Random
    using AnviLLM: mass_target, mass_target_integer
    using AnviLLM.KernelAbstractions: CPU

    rng = MersenneTwister(5)
    target(p, t) = mass_target(p, t, CPU())
    ps = Float32[0, -0.0f0, nextfloat(0.0f0), floatmin(Float32), 1.0f-30, 0.25f0, 0.5f0, 0.9f0, 0.95f0, prevfloat(1.0f0)]
    ts = UInt64[0, 1, 2, 3, 1000, 2^24, 2^52 - 1, 2^52, 2^53 - 1, 2^53, 2^53 + 1, 2^53 + 2, 2^53 + 3, 2^54 + 1, 2^54 + 2, 2^54 + 3]
    append!(ts, [typemax(UInt64) - i for i in 0:2100])
    @test all(mass_target_integer(p, t) == target(p, t) for p in ps, t in ts)
    bad = count(1:2_000_000) do _
        # Any non-negative Float32 below 1 (subnormals included) and totals of every bit length.
        p = rand(rng, Bool) ? rand(rng, Float32) : reinterpret(Float32, rand(rng, 0x00000000:0x3f7fffff))
        nb = rand(rng, 0:64)
        t = iszero(nb) ? UInt64(0) : (rand(rng, UInt64) >> (64 - nb)) | (UInt64(1) << (nb - 1))
        mass_target_integer(p, t) != target(p, t)
    end
    @test iszero(bad)
end

@testitem "add_mass! and mass_target on the device equal the host's" setup = [Dev] begin
    using AnviLLM, Random
    using AnviLLM: add_mass!, mass_target
    using AnviLLM.KernelAbstractions: @kernel, @index, @localmem, @synchronize, CPU

    # Every lane adds its share of `xs` into four local-memory sums, atomically.
    @kernel function mass_sums!(out, xs, ::Val{WG}, backend) where {WG}
        li = @index(Local, Linear)
        w = @localmem UInt64 (4,)
        if li <= 4
            w[li] = UInt64(0)
        end
        @synchronize
        i = li
        while i <= length(xs)
            add_mass!(w, i % 4 + 1, xs[i], backend)
            i += WG
        end
        @synchronize
        if li <= 4
            out[li] = w[li]
        end
    end
    @kernel function targets!(out, ps, ts, backend)
        i = @index(Global, Linear)
        out[i] = mass_target(ps[i], ts[i], backend)
    end

    rng = MersenneTwister(6)
    # Values up to 2^62, so the sums carry between the low and high words and wrap.
    xs = rand(rng, UInt64(0):(UInt64(1) << 62), 100_000)
    out = devzeros(UInt64, 4)
    mass_sums!(DEV_BACKEND, 256)(out, DevArray(xs), Val(256), DEV_BACKEND; ndrange = 256)
    @test Array(out) == [sum(xs[i] for i in eachindex(xs) if i % 4 + 1 == j; init = UInt64(0)) for j in 1:4]

    n = 100_000
    ps = rand(rng, Float32, n)
    ts = [(rand(rng, UInt64) >> rand(rng, 0:63)) for _ in 1:n]
    got = devzeros(UInt64, n)
    targets!(DEV_BACKEND, 256)(got, DevArray(ps), DevArray(ts), DEV_BACKEND; ndrange = n)
    @test Array(got) == mass_target.(ps, ts, Ref(CPU()))
end

@testitem "apply_token_mask! and resample! draw only from the allowed tokens" setup = [Dev] begin
    using AnviLLM, Random

    V = 5000 # more logits than the sampler gathers to sort
    rng = MersenneTwister(3)
    x = randn(rng, Float32, V) .* 3
    nw = cld(V, 32)
    # The first bitset allows a few tokens, the second only the largest logit's token, the third all.
    allowed = [7, 42, 43, 500, 999, 4001]
    words = zeros(UInt32, 3 * nw)
    for id in allowed
        words[(id >> 5) + 1] |= UInt32(1) << (id & 31)
    end
    best = argmax(x) - 1
    words[nw + (best >> 5) + 1] |= UInt32(1) << (best & 31)
    words[(2 * nw + 1):end] .= typemax(UInt32)
    mask = DevArray(words)

    # The mask removes exactly the disallowed logits.
    xd = DevArray(copy(x))
    apply_token_mask!(xd, mask)
    y = Array(xd)
    @test all(y[id + 1] == x[id + 1] for id in allowed)
    @test count(isinf, y) == V - length(allowed) && all(<(0), y[isinf.(y)])
    xd = DevArray(copy(x))
    apply_token_mask!(xd, mask, 2 * nw)
    @test Array(xd) == x
    @test_throws DimensionMismatch apply_token_mask!(DevArray(zeros(Float32, 1000_000)), mask)

    # Greedy: the largest allowed logit, whatever the first draw was.
    p = SamplingParams(temperature = 0, top_k = 0, top_p = 1, min_p = 0)
    out = devzeros(Int32, 1)
    s = Sampler(p, xd; seed = 1)
    xd = DevArray(copy(x))
    sample!(out, xd, s)
    @test Array(out)[1] == best
    resample!(out, xd, s, mask)
    @test Array(out)[1] == allowed[argmax(x[allowed .+ 1])]
    @test_throws ArgumentError resample!(out, xd, Sampler(p, xd; seed = 1), mask)

    # Sampled: only allowed tokens, in the proportions of the filtered distribution over them.
    p = SamplingParams(temperature = 1, top_k = 40, top_p = 1, min_p = 0)
    counts = Dict(id => 0 for id in allowed)
    n = 4000
    s = Sampler(p, xd; seed = 5)
    for _ in 1:n
        copyto!(xd, x)
        sample!(out, xd, s)
        resample!(out, xd, s, mask, 0, length(allowed))
        counts[Int(Array(out)[1])] += 1
    end
    @test sum(values(counts)) == n
    w = exp.(Float64.(x[allowed .+ 1]) .- maximum(x[allowed .+ 1]))
    pr = w ./ sum(w)
    for (i, id) in enumerate(allowed)
        @test abs(counts[id] / n - pr[i]) < 5 * sqrt(pr[i] * (1 - pr[i]) / n) + 1.0e-3
    end

    # Top-k below the number of allowed tokens keeps the largest of them; without the count, the
    # cut would fall among the masked logits, which the sampler cannot sort.
    p = SamplingParams(temperature = 1, top_k = 3, top_p = 1, min_p = 0)
    s = Sampler(p, xd; seed = 6)
    top3 = allowed[sortperm(x[allowed .+ 1]; rev = true)[1:3]]
    seen = Set{Int}()
    for _ in 1:300
        copyto!(xd, x)
        sample!(out, xd, s)
        resample!(out, xd, s, mask, 0, length(allowed))
        push!(seen, Int(Array(out)[1]))
    end
    @test issubset(seen, Set(top3)) && top3[1] in seen
    p = SamplingParams(temperature = 1, top_k = 40, top_p = 1, min_p = 0)
    s = Sampler(p, xd; seed = 6)
    copyto!(xd, x)
    sample!(out, xd, s)
    resample!(out, xd, s, mask)
    @test Int(Array(out)[1]) in allowed

    # The redraw has its own random number: the stream moves on by one for each draw.
    s = Sampler(p, xd; seed = 12)
    copyto!(xd, x)
    sample!(out, xd, s)
    resample!(out, xd, s, mask)
    @test s.step == 2

    # The same seed and step give the same redraw; penalties are not applied twice.
    p = SamplingParams(temperature = 0.8, top_k = 0, top_p = 1, min_p = 0, repeat_penalty = 2, penalty_last_n = 8)
    draw_twice() = begin
        s = Sampler(p, xd; seed = 9)
        copyto!(xd, x)
        sample!(out, xd, s, Int32[allowed[1], allowed[2]])
        after_sample = Array(xd)
        resample!(out, xd, s, mask)
        return Array(out)[1], after_sample, Array(xd)
    end
    a, b = draw_twice(), draw_twice()
    @test a[1] == b[1] && a[2] == b[2] && a[3] == b[3]
    @test a[1] in allowed
    # The penalties changed the logits once, in sample!; resample! only masked them.
    @test all(a[3][id + 1] == a[2][id + 1] for id in allowed)
end

@testitem "logit_bias is added before the penalties, and applies with a temperature of zero" setup = [Dev] begin
    using AnviLLM, Random

    V = 4000
    x = fill(-5.0f0, V)
    x[1], x[2] = 3.0f0, 2.0f0
    function pick(logits, p; history = Int[])
        xd, out = DevArray(logits), devzeros(Int32, 1)
        s = Sampler(p, xd; seed = 1)
        sample!(out, xd, s, history)
        return Int(Array(out)[1]), Array(xd)
    end
    greedy(; kw...) = SamplingParams(; temperature = 0, kw...)

    @test first(pick(x, greedy())) == 0
    # -Inf removes a token; the bias is added to the logits, which change in place.
    id, l = pick(x, greedy(logit_bias = [Int32(0) => -Inf32]))
    @test id == 1 && l[1] == -Inf32 && l[2] == 2.0f0
    # A token listed twice gets both entries.
    @test first(pick(x, greedy(logit_bias = [Int32(1) => 0.6f0, Int32(1) => 0.6f0]))) == 1
    @test first(pick(x, greedy(logit_bias = [Int32(1) => 2.0f0, Int32(1) => -1.5f0]))) == 0
    # The bias comes before the penalties: token 1 has 5 / 2 = 2.5 < 3; penalties first would give 2 / 2 + 3 = 4.
    p = greedy(logit_bias = [Int32(1) => 3.0f0], repeat_penalty = 2.0f0)
    id, l = pick(x, p; history = [1])
    @test id == 0 && l[2] == 2.5f0
    # Penalties decide a draw at temperature zero too: the penalized token 0 gives way to token 1.
    @test first(pick(x, greedy(repeat_penalty = 2.0f0); history = [0])) == 1
    @test first(pick(x, greedy(presence_penalty = 1.5f0); history = [0, 5])) == 1
    # A negative window, like zero, disables the penalties.
    @test first(pick(x, greedy(repeat_penalty = 2.0f0, penalty_last_n = -1); history = [0])) == 0
    @test first(pick(x, greedy(repeat_penalty = 2.0f0, penalty_last_n = 0); history = [0])) == 0

    @test_throws "logit_bias token 4000 outside the vocabulary" Sampler(SamplingParams(logit_bias = [Int32(V) => 1.0f0]), DevArray(x); seed = 1)
    @test_throws "logit_bias token -1 outside" Sampler(SamplingParams(logit_bias = [Int32(-1) => 1.0f0]), DevArray(x); seed = 1)
    # A window larger than the vocabulary allocates no more than the vocabulary's worth of scratch.
    @test length(Sampler(SamplingParams(penalty_last_n = typemax(Int32)), DevArray(x); seed = 1).pids) == V

    @test SamplingParams(logit_bias = [Int32(1) => 2.0f0]) == SamplingParams(logit_bias = [Int32(1) => 2.0f0])
    @test SamplingParams(logit_bias = [Int32(1) => 2.0f0]) != SamplingParams()
    @test AnviLLM.draft_compatible(greedy(logit_bias = [Int32(1) => 2.0f0]))
    @test !AnviLLM.draft_compatible(greedy(repeat_penalty = 1.1f0))
    @test AnviLLM.draft_compatible(greedy()) && AnviLLM.draft_compatible(SamplingParams(logit_bias = [Int32(1) => 2.0f0]))
end

@testitem "sample! draws from the distribution of the biased logits" setup = [Dev] begin
    using AnviLLM, Random

    rng = MersenneTwister(11)
    V = 20_000
    x = randn(rng, Float32, V) .* 2.0f0
    bias = [Int32(7) => 3.0f0, Int32(8) => -Inf32, Int32(9) => -1.0f0, Int32(7) => 0.5f0, Int32(100) => 2.5f0]
    biased = copy(x)
    for (t, b) in bias
        biased[t + 1] += b
    end
    # llama.cpp's chain after the bias: top-k, top-p and min-p over the biased logits, then the temperature.
    p = SamplingParams(temperature = 0.9, top_k = 50, top_p = 0.9, min_p = 0.02, logit_bias = bias)
    order = sort(collect(1:V); by = i -> (-biased[i], i))
    keep = order[1:50]
    c = cumsum(exp.(Float64.(biased[keep]) .- biased[keep[1]]))
    keep = keep[1:findfirst(>=(0.9 * c[end]), c)]
    keep = filter(i -> biased[i] >= biased[order[1]] + log(0.02f0), keep)
    w = exp.((Float64.(biased[keep]) .- biased[keep[1]]) ./ 0.9)
    pr = zeros(V)
    pr[keep] = w ./ sum(w)
    @test pr[9] == 0 && sum(pr) ≈ 1

    xd, out = DevArray(x), devzeros(Int32, 1)
    s = Sampler(p, xd; seed = 3)
    n = 20_000
    counts = zeros(Int, V)
    for _ in 1:n
        copyto!(xd, x)
        counts[Array(sample!(out, xd, s))[1] + 1] += 1
    end
    @test iszero(sum(counts[iszero.(pr)]))
    # Pearson's statistic over the kept tokens, which stay below five standard deviations above its mean.
    used = findall(>(0), pr)
    e = pr[used] .* n
    big = e .>= 5
    stat = sum((counts[used][big] .- e[big]) .^ 2 ./ e[big])
    df = count(big) - 1
    @test stat < df + 5 * sqrt(2df)
end

@testitem "configurations the device does not run are drawn by the host chain" setup = [Dev] begin
    using AnviLLM, Random

    rng = MersenneTwister(31)
    V = 5000
    x = randn(rng, Float32, V) .* 2.5f0
    xd, out = DevArray(x), devzeros(Int32, 1)
    draws(p, n; seed = 1, history = Int32[]) = begin
        s = Sampler(p, xd; seed)
        [(sample!(out, xd, s, history); Int(Array(out)[1])) for _ in 1:n]
    end

    @test !AnviLLM.needs_chain(SamplingParams())
    for p in (
            SamplingParams(typical_p = 0.9), SamplingParams(top_n_sigma = 2), SamplingParams(xtc_probability = 0.5), SamplingParams(dynatemp_range = 0.5),
            SamplingParams(dry_multiplier = 0.8), SamplingParams(mirostat = 2), SamplingParams(min_keep = 1), SamplingParams(top_k = 3000),
            SamplingParams(samplers = [:top_k, :temperature]),
        )
        @test AnviLLM.needs_chain(p)
        @test !AnviLLM.draft_compatible(p)
        @test Sampler(p, xd; seed = 1).host isa AnviLLM.SamplerChain
    end
    # XTC with a threshold above one half, a base below one, and a zero window are off.
    for p in (SamplingParams(xtc_probability = 0.5, xtc_threshold = 0.6), SamplingParams(dry_multiplier = 0.8, dry_base = 0.9), SamplingParams(dry_multiplier = 0.8, dry_penalty_last_n = 0))
        @test !AnviLLM.needs_chain(p)
    end
    @test isnothing(Sampler(SamplingParams(), xd; seed = 1).host)
    # A sampler asked for probabilities draws through the chain, whatever the configuration.
    @test Sampler(SamplingParams(), xd; seed = 1, probs = true).host isa AnviLLM.SamplerChain

    # The host draw is a function of the seed and the logits, and leaves the device logits alone.
    p = SamplingParams(typical_p = 0.8, top_k = 100, temperature = 0.9)
    @test draws(p, 40; seed = 5) == draws(p, 40; seed = 5)
    @test draws(p, 40; seed = 5) != draws(p, 40; seed = 6)
    @test Array(xd) == x
    # Greedy through the chain picks the largest logit (the first among equals), also with a bias.
    @test draws(SamplingParams(temperature = 0, top_n_sigma = 2), 1) == [argmax(x) - 1]
    biased = SamplingParams(temperature = 0, top_n_sigma = 2, logit_bias = [Int32(argmax(x) - 1) => -Inf32])
    @test draws(biased, 1) == [sortperm(x; rev = true)[2] - 1]
    # DRY lowers a token that extends a repetition: history 7 8 9 7 8 would repeat with 9.
    dry = SamplingParams(temperature = 0, dry_multiplier = 1000, dry_base = 1.5, dry_allowed_length = 2, dry_penalty_last_n = 8, dry_breakers = [Int32(3) => Int32[]])
    nine = fill(-5.0f0, V)
    nine[10] = 3.0f0
    nine[11] = 2.0f0
    copyto!(xd, nine)
    @test draws(dry, 1; history = Int32[7, 8, 9, 7, 8]) == [10]
    @test draws(dry, 1; history = Int32[1, 2, 5, 6, 4]) == [9]
    copyto!(xd, x)

    # top_k above the device search's limit draws from the same distribution as the device would
    # for top_k = 0 (every token above the cut), and is not an error.
    tied = round.(randn(rng, Float32, V) .* 2.0f0; digits = 1)
    copyto!(xd, tied)
    s = Sampler(SamplingParams(top_k = 4000, top_p = 1, min_p = 0, temperature = 1), xd; seed = 3)
    counts = zeros(Int, V)
    n = 30_000
    for _ in 1:n
        sample!(out, xd, s)
        counts[Array(out)[1] + 1] += 1
    end
    order = sort(collect(1:V); by = i -> (-tied[i], i))
    kept = order[1:4000]
    w = exp.(Float64.(tied[kept]) .- tied[kept[1]])
    pr = zeros(V)
    pr[kept] = w ./ sum(w)
    @test iszero(sum(counts[iszero.(pr)]))
    used = findall(>(0), pr)
    e = pr[used] .* n
    big = e .>= 5
    stat = sum((counts[used][big] .- e[big]) .^ 2 ./ e[big])
    @test stat < count(big) - 1 + 5 * sqrt(2 * (count(big) - 1))

    # The speculative distributions are defined for the device's configurations only.
    @test_throws "runs on the host" AnviLLM.Rejection(SamplingParams(typical_p = 0.9), xd, 2; seed = 1)
    @test_throws "runs on the host" AnviLLM.sample_probs!(devzeros(Float32, V), xd, Sampler(SamplingParams(typical_p = 0.9), xd; seed = 1))
end

@testitem "a cut among more than SAMPLE_CAP equal keys is drawn on the host" setup = [Dev] begin
    using AnviLLM, Random

    V = 20_000
    # 3000 tokens share the largest logit, more than a gather holds, so the cut of top-k = 40 falls among them.
    x = fill(-3.0f0, V)
    x[1:3000] .= 2.0f0
    xd, out = DevArray(x), devzeros(Int32, 1)
    s = Sampler(SamplingParams(temperature = 1, top_k = 40, top_p = 1, min_p = 0), xd; seed = 4)
    seen = Set{Int}()
    for _ in 1:400
        copyto!(xd, x)
        sample!(out, xd, s)
        push!(seen, Int(Array(out)[1]))
    end
    # Ties break by ascending token id: the 40 kept tokens are 0 to 39, each as likely as any other.
    @test issubset(seen, Set(0:39)) && length(seen) > 30
    # The same cut after a mask removes all but a few tokens.
    mask = devzeros(UInt32, cld(V, 32))
    allowed = [5, 6, 7, 5000]
    host = zeros(UInt32, cld(V, 32))
    for id in allowed
        host[(id >> 5) + 1] |= UInt32(1) << (id & 31)
    end
    copyto!(mask, host)
    s = Sampler(SamplingParams(temperature = 1, top_k = 40, top_p = 1, min_p = 0), xd; seed = 5)
    copyto!(xd, x)
    sample!(out, xd, s)
    resample!(out, xd, s, mask)
    @test Int(Array(out)[1]) in allowed
end

@testitem "greedy_rows! picks each row's argmax as greedy! does, ties to the lower index" setup = [Dev] begin
    using AnviLLM, Random
    rng = Xoshiro(5)
    V, n = 202048, 16
    L = randn(rng, Float32, V, n)
    L[[7, 7 + 4096 * 3], 2] .= 9.0f0         # a tie across workgroup shares
    L[:, 3] .= -Inf32                         # every value -Inf
    L[100, 4] = NaN32; L[101, 4] = 50.0f0     # a NaN does not win
    st = (bestv = DevArray(zeros(Float32, n * AnviLLM.GREEDY_GROUPS)), besti = DevArray(zeros(Int32, n * AnviLLM.GREEDY_GROUPS)))
    out = DevArray(zeros(Int32, n))
    AnviLLM.greedy_rows!(out, DevArray(vec(L)), V, n, st.bestv, st.besti)
    one = map(1:n) do i
        o = DevArray(zeros(Int32, 1))
        AnviLLM.greedy!(o, DevArray(L[:, i]), st.bestv, st.besti)
        Array(o)[1]
    end
    @test Array(out) == one
    @test Array(out)[2] == 6
    @test_throws "scratch" AnviLLM.greedy_rows!(out, DevArray(vec(L)), V, n, st.bestv[1:10], st.besti)
end
