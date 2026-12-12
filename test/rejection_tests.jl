@testitem "speculative sampling: sample_probs! is sample!'s distribution, and verified tokens are draws from the target's" setup = [Dev] begin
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

    # Pearson's statistic over groups of about equal expected count; passes within five
    # standard deviations of its mean.
    function agrees(pr, counts; groups = 30)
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

    rng = MersenneTwister(21)
    V = 3000
    target = [randn(rng, Float32, V) .* 2.5f0 for _ in 1:3]
    # The draft's distributions are near the target's, so that some proposals are kept.
    draft = [t .+ randn(rng, Float32, V) .* 1.0f0 for t in target[1:2]]
    history = rand(rng, 0:(V - 1), 30)
    for params in (
            SamplingParams(temperature = 1, top_k = 0, top_p = 1, min_p = 0),
            SamplingParams(temperature = 0.8, top_k = 40, top_p = 0.9, min_p = 0.02),
            SamplingParams(temperature = 1, top_k = 0, top_p = 1, min_p = 0, repeat_penalty = 1.3, presence_penalty = 0.3),
        )
        dev(x) = DevArray(x)
        tl = dev(vcat(target...))
        probs = devzeros(Float32, V)
        s = Sampler(params, tl; seed = 1)
        for (i, t) in enumerate(target)
            sample_probs!(probs, dev(t), s, history)
            @test Array(probs) ≈ probabilities(t, params, history) rtol = 1.0e-4 atol = 1.0e-7
        end

        r = Rejection(params, probs, 2; seed = 5)
        out = devzeros(Int32, 1)
        dl = [dev(d) for d in draft]
        n = 30_000
        first_token, second_token, third_token = zeros(Int, V), zeros(Int, V), zeros(Int, V)
        nsecond = nthird = nfirst_kept = 0
        for _ in 1:n
            proposals = Int[]
            for i in 1:2
                propose!(out, r, i, copy(dl[i]), vcat(history, proposals))
                push!(proposals, Int(Array(out)[1]))
            end
            kept, token = verify!(out, r, copy(tl), proposals, history)
            tokens = [proposals[1:kept]; token]
            first_token[tokens[1] + 1] += 1
            nfirst_kept += kept >= 1
            if length(tokens) >= 2
                second_token[tokens[2] + 1] += 1
                nsecond += 1
            end
            if length(tokens) >= 3
                third_token[tokens[3] + 1] += 1
                nthird += 1
            end
        end
        # Each position's token is a draw from the target's distribution there. The penalties
        # at the later positions depend on the tokens before, so only the first is checked
        # against a fixed distribution with them.
        pr1 = probabilities(target[1], params, history)
        @test iszero(sum(first_token[iszero.(pr1)]))
        @test agrees(pr1, first_token)
        if !AnviLLM.has_penalties(params)
            pr2 = probabilities(target[2], params, history)
            pr3 = probabilities(target[3], params, history)
            @test iszero(sum(second_token[iszero.(pr2)]))
            @test agrees(pr2, second_token)
            @test nthird > 1000
            @test iszero(sum(third_token[iszero.(pr3)]))
            @test agrees(pr3, third_token; groups = 20)
        end
        # The first proposal is kept with probability sum(min(p, q)).
        q1 = devzeros(Float32, V)
        s2 = Sampler(params, tl; seed = 2)
        sample_probs!(q1, copy(dl[1]), s2, history)
        expected = sum(min.(pr1, Float64.(Array(q1))))
        @test abs(nfirst_kept / n - expected) < 5 * sqrt(expected * (1 - expected) / n)
        @test 0.1 < expected < 0.99
    end

    # At temperature zero the distribution is the largest logit's; sampling is not offered.
    x = DevArray(randn(rng, Float32, V))
    probs = devzeros(Float32, V)
    sample_probs!(probs, x, Sampler(SamplingParams(temperature = 0), x; seed = 1))
    @test Array(probs) == Float32.(1:V .== argmax(Array(x)))
    @test_throws "temperature above zero" Rejection(SamplingParams(temperature = 0), x, 2; seed = 1)
    @test_throws "proposals but" verify!(devzeros(Int32, 1), Rejection(SamplingParams(), x, 1; seed = 1), x, [1, 2], Int[])
end

@testitem "speculative sampling: a proposal without a distribution is kept with the target's probability, and the tokens are draws from it" setup = [Dev] begin
    using AnviLLM, Random

    rng = MersenneTwister(4)
    V = 40
    target = [randn(rng, Float32, V) .* 1.5f0 for _ in 1:3]
    params = SamplingParams(temperature = 1, top_k = 0, top_p = 1, min_p = 0)
    softmax(x) = (e = exp.(Float64.(x) .- maximum(x)); e ./ sum(e))
    p = softmax.(target)
    tl = vcat(target...)
    r = Rejection(params, DevArray(target[1]), 2; seed = 9)
    out = devzeros(Int32, 1)
    tdev = DevArray(tl)
    # Position 1 gets the likeliest token as its proposal, position 2 a fixed unlikely one.
    proposals = [argmax(p[1]) - 1, argmin(p[2]) - 1]
    for (i, t) in enumerate(proposals)
        propose_point!(r, i, t)
    end
    q = Array(AnviLLM.row(r, r.q, 1))
    @test count(!iszero, q) == 1 && q[proposals[1] + 1] == 1
    n = 40_000
    first_token, second_token = zeros(Int, V), zeros(Int, V)
    c = [0, 0]   # kept first proposals, draws of a second token
    for _ in 1:n
        kept, token = verify!(out, r, copy(tdev), proposals, Int[])
        tokens = [proposals[1:kept]; token]
        first_token[tokens[1] + 1] += 1
        c[1] += kept >= 1
        if length(tokens) >= 2
            second_token[tokens[2] + 1] += 1
            c[2] += 1
        end
    end
    # Pearson's statistic against the distribution, within five standard deviations of its mean.
    function agrees(pr, counts)
        e = pr .* sum(counts)
        used = e .> 5
        rest = sum(counts[.!used])
        df = count(used) - 1 + (iszero(rest) ? 0 : 1)
        stat = sum((counts[used] .- e[used]) .^ 2 ./ e[used]) + (iszero(rest) ? 0.0 : (rest - sum(e[.!used]))^2 / sum(e[.!used]))
        return stat < df + 5 * sqrt(2df)
    end
    @test agrees(p[1], first_token)
    @test agrees(p[2], second_token)
    pk = p[1][proposals[1] + 1]
    @test abs(c[1] / n - pk) < 5 * sqrt(pk * (1 - pk) / n)
end
