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
    @test_throws "top_k = 3000 exceeds" Sampler(SamplingParams(top_k = 3000), xd; seed = 1)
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
