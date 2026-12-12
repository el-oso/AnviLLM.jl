# --- llama.cpp's sampler chain on the host --------------------------------------------------
#
# A port of the chain `common_sampler_init` builds (common/sampling.cpp) from the samplers of
# src/llama-sampler.cpp, run over a candidate array on the host: the same samplers in the same
# order, with the same defaults and arithmetic (single precision where llama.cpp's is), on
# candidates that stay sorted or unsorted as llama.cpp's do, and the same random streams
# (`std::mt19937`, drawn as libstdc++'s `uniform_real_distribution` draws from it). The device
# path of `sample!` handles the default configuration; this one handles every other.

# The names `common_sampler_types_from_names` takes: each canonical name, its kebab-case and
# no-dash forms, and three more aliases.
const SAMPLER_NAME_MAP = let canonical = [
        "dry" => :dry, "top_k" => :top_k, "top_p" => :top_p, "top_n_sigma" => :top_n_sigma, "typ_p" => :typ_p,
        "min_p" => :min_p, "temperature" => :temperature, "xtc" => :xtc, "infill" => :infill,
        "penalties" => :penalties, "adaptive_p" => :adaptive_p,
    ]
    m = Dict{String, Symbol}()
    for (name, t) in canonical
        occursin('_', name) || continue
        get!(m, replace(name, '_' => '-'), t)
        get!(m, replace(name, '_' => ""), t)
    end
    m["nucleus"] = :top_p
    m["temp"] = :temperature
    m["typ"] = :typ_p
    for (name, t) in canonical
        m[name] = t
    end
    m
end

# The character `common_sampler_types_from_chars` reads for each sampler.
const SAMPLER_CHARS = Dict(
    'd' => :dry, 'k' => :top_k, 'y' => :typ_p, 'p' => :top_p, 's' => :top_n_sigma, 'm' => :min_p,
    't' => :temperature, 'x' => :xtc, 'i' => :infill, 'e' => :penalties, 'a' => :adaptive_p,
)

"""
    sampler_types(names) -> (types, unknown)

The samplers that `names` (strings, compared in lower case) name, as `common_sampler_types_from_names`
reads them, and the names it does not know, which it leaves out.
"""
function sampler_types(names)
    types = Symbol[]
    unknown = String[]
    for name in names
        t = get(SAMPLER_NAME_MAP, lowercase(name), nothing)
        isnothing(t) ? push!(unknown, String(name)) : push!(types, t)
    end
    return types, unknown
end

"""
    sampler_types_from_chars(chars) -> (types, unknown)

As [`sampler_types`](@ref) for a string of one-letter names (`common_sampler_types_from_chars`).
"""
function sampler_types_from_chars(chars::AbstractString)
    types = Symbol[]
    unknown = Char[]
    for c in chars
        t = get(SAMPLER_CHARS, c, nothing)
        isnothing(t) ? push!(unknown, c) : push!(types, t)
    end
    return types, unknown
end

# --- std::mt19937 -----------------------------------------------------------------------------

mutable struct MT19937
    state::Vector{UInt32}
    index::Int
end

function MT19937(seed::UInt32)
    s = Vector{UInt32}(undef, 624)
    s[1] = seed
    for i in 2:624
        s[i] = UInt32(1812433253) * (s[i - 1] ⊻ (s[i - 1] >> 30)) + UInt32(i - 1)
    end
    return MT19937(s, 625)
end

function next_u32!(r::MT19937)
    s = r.state
    if r.index > 624
        for i in 1:624
            y = (s[i] & 0x80000000) | (s[i % 624 + 1] & 0x7fffffff)
            v = s[(i + 396) % 624 + 1] ⊻ (y >> 1)
            s[i] = iszero(y & 1) ? v : v ⊻ 0x9908b0df
        end
        r.index = 1
    end
    y = s[r.index]
    r.index += 1
    y ⊻= y >> 11
    y ⊻= (y << 7) & 0x9d2c5680
    y ⊻= (y << 15) & 0xefc60000
    y ⊻= y >> 18
    return y
end

# `std::uniform_real_distribution<double>(0, 1)`: libstdc++'s `generate_canonical<double, 53>`
# combines two draws, low word first, and divides by 2^64.
function uniform_double!(r::MT19937)
    lo = Float64(next_u32!(r))
    hi = Float64(next_u32!(r))
    x = (lo + hi * 4.294967296e9) / 1.8446744073709552e19
    return x >= 1 ? prevfloat(1.0) : x
end

# `std::uniform_real_distribution<float>(0, 1)`: `generate_canonical<float, 24>` is one draw over 2^32.
function uniform_float!(r::MT19937)
    x = Float32(next_u32!(r)) / 4.2949673f9
    return x >= 1 ? prevfloat(1.0f0) : x
end

# `powf` for the arguments `x ^ y` throws on: a negative base with a fractional exponent is NaN.
cpow(x::Float32, y::Float32) = x < 0 && y != trunc(y) ? NaN32 : x^y

# --- candidates ---------------------------------------------------------------------------------

struct Candidate
    id::Int32
    logit::Float32
    p::Float32
end

# `llama_token_data_array`: `sorted` is whether the candidates are in descending logit order,
# `identity` whether they are still the vocabulary in token order (so a token's candidate is at
# its id), `selected` the index of the chosen candidate (0 for none).
mutable struct Candidates
    data::Vector{Candidate}
    sorted::Bool
    identity::Bool
    selected::Int
end

# Descending logit, ties by ascending id.
@inline before(a::Candidate, b::Candidate) = a.logit > b.logit || (a.logit == b.logit && a.id < b.id)

# Keeps the `n` largest candidates, sorted (`llama_token_data_array_partial_sort_inplace`).
function partial_sort!(c::Candidates, n::Int)
    n = min(n, length(c.data))
    # `before` is a total order (ids are unique), so the result does not depend on the
    # algorithm. `partialsort!` with a range and `lt` allocates scratch on every call;
    # `PartialQuickSort` sorts in place.
    sort!(c.data; alg = Base.Sort.PartialQuickSort(1:n), lt = before)
    resize!(c.data, n)
    c.sorted = true
    c.identity = false
    return c
end

# `llama_sampler_softmax_impl`: the probabilities of the candidates, from their logits.
function softmax!(c::Candidates, do_sort::Bool)
    n = length(c.data)
    n > 0 || throw(ArgumentError("softmax of no candidates"))
    do_sort && !c.sorted && partial_sort!(c, n)
    max_l = c.data[1].logit
    if !c.sorted
        for i in 2:n
            l = c.data[i].logit
            max_l = max_l < l ? l : max_l
        end
    end
    cum = 0.0f0
    for i in 1:n
        x = c.data[i]
        p = exp(x.logit - max_l)
        c.data[i] = Candidate(x.id, x.logit, p)
        cum += p
    end
    for i in 1:n
        x = c.data[i]
        c.data[i] = Candidate(x.id, x.logit, x.p / cum)
    end
    return c
end

# `llama_sampler_temp_impl`: the logits divided by `temp`, or, for `temp <= 0`, every logit but the
# largest (the first among equals) set to `-Inf`.
function apply_temp!(c::Candidates, temp::Float32)
    isempty(c.data) && return c
    if temp <= 0
        max_i = 1
        max_l = c.data[1].logit
        for i in 2:length(c.data)
            x = c.data[i]
            if x.logit > max_l
                y = c.data[max_i]
                c.data[max_i] = Candidate(y.id, -Inf32, y.p)
                max_i = i
                max_l = x.logit
            else
                c.data[i] = Candidate(x.id, -Inf32, x.p)
            end
        end
        return c
    end
    for i in eachindex(c.data)
        x = c.data[i]
        c.data[i] = Candidate(x.id, x.logit / temp, x.p)
    end
    return c
end

function top_k!(c::Candidates, k::Int)
    k <= 0 && return c
    k = min(k, length(c.data))
    c.sorted || partial_sort!(c, k)
    resize!(c.data, k)
    return c
end

function top_p!(c::Candidates, p::Float32, min_keep::Int)
    p >= 1 && return c
    softmax!(c, false)
    n = length(c.data)
    # Unsorted candidates are sorted in two steps, the 256 largest first when there are many.
    k = c.sorted ? n : (n > 1024 ? min(256, n) : n)
    c.sorted || sort!(c.data; alg = Base.Sort.PartialQuickSort(1:k), lt = before)
    cum = 0.0f0
    last_idx = n
    for i in 1:n
        cum += c.data[i].p
        if cum >= p && i >= min_keep
            last_idx = i
            break
        end
        if !c.sorted && i == k
            sort!(view(c.data, (k + 1):n); alg = QuickSort, lt = before)
            k = n
        end
    end
    resize!(c.data, last_idx)
    c.sorted = true
    c.identity = false
    return c
end

function min_p!(c::Candidates, p::Float32, min_keep::Int)
    (p <= 0 || isempty(c.data)) && return c
    applied = false
    if !c.sorted
        max_logit = -floatmax(Float32)
        for x in c.data
            max_logit = max_logit < x.logit ? x.logit : max_logit
        end
        min_logit = max_logit + log(p)
        kept = count(x -> x.logit >= min_logit, c.data)
        if kept > 0 && kept >= min_keep
            # Compact in place, keeping the candidates' order.
            j = 0
            for x in c.data
                x.logit >= min_logit && (j += 1; c.data[j] = x)
            end
            resize!(c.data, kept)
            c.identity = false
            applied = true
        end
    end
    if !applied
        c.sorted || partial_sort!(c, length(c.data))
        cutoff = c.data[1].logit + log(p)
        i = 1
        n = length(c.data)
        while i < n
            c.data[i + 1].logit < cutoff && i >= min_keep && break
            i += 1
        end
        resize!(c.data, i)
        c.identity = false
    end
    return c
end

function typical!(c::Candidates, p::Float32, min_keep::Int)
    p >= 1 && return c
    softmax!(c, true)
    n = length(c.data)
    entropy = 0.0f0
    for x in c.data
        entropy += -x.p * log(x.p)
    end
    shifted = Float32[abs(-log(x.p) - entropy) for x in c.data]
    indices = sortperm(shifted)
    cum = 0.0f0
    last_idx = n
    for i in 1:n
        cum += c.data[indices[i]].p
        if cum > p && (iszero(min_keep) || i >= min_keep)
            last_idx = i
            break
        end
    end
    c.data = c.data[view(indices, 1:last_idx)]
    c.sorted = false
    c.identity = false
    return c
end

function top_n_sigma!(c::Candidates, n::Float32)
    (n <= 0 || length(c.data) <= 1) && return c
    max_l = c.data[1].logit
    sum_l = 0.0f0
    valid = 0
    for x in c.data
        if x.logit != -Inf32
            max_l = max_l < x.logit ? x.logit : max_l
            sum_l += x.logit
            valid += 1
        end
    end
    mean = valid > 0 ? sum_l / Float32(valid) : 0.0f0
    acc = 0.0f0
    for x in c.data
        if x.logit != -Inf32
            acc = Float32(Float64(acc) + Float64(x.logit - mean)^2)
        end
    end
    sd = valid > 0 ? sqrt(acc / Float32(valid)) : 0.0f0
    for i in eachindex(c.data)
        x = c.data[i]
        x.logit < max_l - n * sd && (c.data[i] = Candidate(x.id, -Inf32, x.p))
    end
    return c
end

function xtc!(c::Candidates, rng::MT19937, probability::Float32, threshold::Float32, min_keep::Int)
    (probability <= 0 || threshold > 0.5f0 || length(c.data) < 2) && return c
    chance = uniform_float!(rng)
    chance > probability && return c
    softmax!(c, true)
    pos_last = 0
    for i in eachindex(c.data)
        if c.data[i].p >= threshold
            pos_last = i - 1
        else
            break
        end
    end
    if length(c.data) - pos_last >= min_keep && pos_last > 0
        deleteat!(c.data, 1:pos_last)
    end
    return c
end

function temp_ext!(c::Candidates, temp::Float32, delta::Float32, exponent::Float32)
    temp == 1 && delta <= 0 && return c
    if delta > 0
        min_temp = max(0.0f0, temp - delta)
        max_temp = temp + delta
        length(c.data) <= 1 && return c
        max_entropy = -log(1.0f0 / Float32(length(c.data)))
        softmax!(c, true)
        entropy = 0.0f0
        for x in c.data
            x.p > 0 && (entropy -= x.p * log(x.p))
        end
        normalized = entropy / max_entropy
        dyn_temp = min_temp + (max_temp - min_temp) * cpow(normalized, exponent)
        apply_temp!(c, dyn_temp)
        max_l = Float64(c.data[1].logit)
        cum = 0.0
        for i in eachindex(c.data)
            x = c.data[i]
            p = exp(Float64(x.logit) - max_l)
            c.data[i] = Candidate(x.id, x.logit, Float32(p))
            cum += p
        end
        for i in eachindex(c.data)
            x = c.data[i]
            c.data[i] = Candidate(x.id, x.logit, Float32(Float64(x.p) / cum))
        end
    else
        apply_temp!(c, temp)
    end
    return c
end

# `llama_sample_dist`: the index of the candidate `std::discrete_distribution` draws over the
# candidates' probabilities, which it normalizes and sums in double precision; it draws nothing
# for fewer than two candidates.
function sample_dist(c::Candidates, rng::MT19937)
    n = length(c.data)
    n < 2 && return 1
    total = 0.0
    for x in c.data
        total += Float64(x.p)
    end
    cum = 0.0
    u = uniform_double!(rng)
    for i in 1:(n - 1)
        cum += Float64(c.data[i].p) / total
        cum > u && return i
    end
    return n
end

# `llama_sampler_greedy`: selects the first of the largest logits.
function greedy!(c::Candidates)
    c.selected = 1
    for i in 2:length(c.data)
        c.data[i].logit > c.data[c.selected].logit && (c.selected = i)
    end
    return c
end

# The `dist` sampler that ends the chain: the candidate at which the cumulative sum of
# `exp(logit - max)` reaches `rnd` times the sum; one draw per call, also for one candidate.
function dist!(c::Candidates, rng::MT19937)
    n = length(c.data)
    if iszero(n)
        c.selected = 0
        return c
    end
    c.selected = 1
    rnd = uniform_double!(rng)
    if n == 1
        x = c.data[1]
        c.data[1] = Candidate(x.id, x.logit, 1.0f0)
        return c
    end
    max_l = c.data[1].logit
    if !c.sorted
        for i in 2:n
            l = c.data[i].logit
            max_l = max_l < l ? l : max_l
        end
    end
    sum_cum = 0.0
    for i in 1:n
        x = c.data[i]
        p = exp(x.logit - max_l)
        c.data[i] = Candidate(x.id, x.logit, p)
        sum_cum += Float64(p)
    end
    target = sum_cum * rnd
    run = 0.0
    found = false
    for i in 1:n
        x = c.data[i]
        if !found
            run += Float64(x.p)
            if run >= target
                c.selected = i
                found = true
            end
        end
        c.data[i] = Candidate(x.id, x.logit, Float32(Float64(x.p) / sum_cum))
    end
    found || (c.selected = n)
    return c
end

# --- the chain ----------------------------------------------------------------------------------

"""
    SamplerChain(params::SamplingParams, nvocab; seed, probs = false)

The chain llama.cpp builds for `params` (`common_sampler_init`), with its state: the random
streams (seeded with the low 32 bits of `seed`, each stream with the same seed, as llama.cpp
seeds them) and Mirostat's `mu`. [`chain_sample!`](@ref) draws one token. With `probs`, the chain
ends in the `dist` sampler also where it would be greedy, as llama.cpp's does when probabilities
are requested, so that [`chain_candidates`](@ref) holds the probabilities of the draw.
"""
mutable struct SamplerChain
    params::SamplingParams
    stages::Vector{Symbol}
    nvocab::Int
    bias_ids::Vector{Int32}
    bias_vals::Vector{Float32}
    breakers::Dict{Int32, Vector{Vector{Int32}}}
    rng_dist::MT19937
    rng_xtc::MT19937
    rng_mirostat::MT19937
    mu::Float32
    buffer::Vector{Candidate}
    history::Vector{Int32} # the history of the latest `chain_sample!`
    last::Candidates # the candidates the latest `chain_sample!` ended with
    counts::Dict{Int32, Int32} # the penalties' token counts, reused by every call
end

# The stages of the chain `common_sampler_init` builds: the samplers in order and the draw (the
# largest candidate when the order ends with a temperature of 0 or with a top-k of 1), or the
# temperature and Mirostat.
function chain_stages(p::SamplingParams; probs::Bool = false)
    if iszero(p.mirostat)
        greedy = !probs && !isempty(p.samplers) &&
            ((last(p.samplers) === :temperature && iszero(p.temperature) && iszero(p.dynatemp_range)) || (last(p.samplers) === :top_k && p.top_k == 1))
        return [p.samplers; greedy ? :greedy : :dist]
    end
    p.mirostat == 1 && return [:temp, :mirostat]
    p.mirostat == 2 && return [:temp, :mirostat_v2]
    throw(ArgumentError(lazy"unknown mirostat version $(p.mirostat)"))
end

function SamplerChain(params::SamplingParams, nvocab::Integer; seed::Integer, probs::Bool = false)
    for t in params.samplers
        t in (:infill, :adaptive_p) && throw(ArgumentError(lazy"the $t sampler is not supported"))
    end
    ids, vals = merged_bias(params.logit_bias, nvocab)
    breakers = Dict{Int32, Vector{Vector{Int32}}}()
    for (t, tail) in params.dry_breakers
        push!(get!(Vector{Vector{Int32}}, breakers, t), tail)
    end
    s = UInt32(seed % UInt64(2)^32)
    return SamplerChain(
        params, chain_stages(params; probs), Int(nvocab), ids, vals, breakers, MT19937(s), MT19937(s), MT19937(s),
        2.0f0 * params.mirostat_tau, Candidate[], Int32[], Candidates(Candidate[], false, false, 0), Dict{Int32, Int32}(),
    )
end

function penalized(x::Candidate, count::Int32, p::SamplingParams)
    l = x.logit
    l = l <= 0 ? l * p.repeat_penalty : l / p.repeat_penalty
    l -= Float32(count) * p.frequency_penalty + Float32(count > 0) * p.presence_penalty
    return Candidate(x.id, l, x.p)
end

function apply_chain_penalties!(c::Candidates, ch::SamplerChain, history)
    p = ch.params
    n = p.penalty_last_n
    (n <= 0 || !has_penalties(p) || isempty(history)) && return c
    counts = empty!(ch.counts)
    for t in Iterators.drop(history, max(length(history) - n, 0))
        0 <= t < ch.nvocab || throw(ArgumentError(lazy"history token $t outside the vocabulary 0:$(ch.nvocab - 1)"))
        counts[t] = get(counts, t, Int32(0)) + Int32(1)
    end
    if c.identity
        for (t, count) in counts
            c.data[t + 1] = penalized(c.data[t + 1], count, p)
        end
    else
        for i in eachindex(c.data)
            count = get(counts, c.data[i].id, Int32(0))
            iszero(count) || (c.data[i] = penalized(c.data[i], count, p))
        end
    end
    c.sorted = false
    return c
end

function apply_chain_dry!(c::Candidates, ch::SamplerChain, history)
    p = ch.params
    dry_enabled(p) || return c
    h = view(history, max(firstindex(history), lastindex(history) - p.dry_penalty_last_n + 1):lastindex(history))
    last_n_repeat = length(h)
    last_n_repeat <= p.dry_allowed_length && return c
    rat(i) = h[end - i]
    # The longest repetition is limited by the latest restart sequence in the context.
    rep_limit = last_n_repeat
    for i in 0:(last_n_repeat - 1)
        tails = get(ch.breakers, Int32(rat(i)), nothing)
        isnothing(tails) && continue
        longest = -1
        for tail in tails
            seq_len = length(tail)
            if seq_len > longest && seq_len <= i
                matches = true
                for offset in 0:(seq_len - 1)
                    if tail[offset + 1] != rat(i - offset - 1)
                        matches = false
                        break
                    end
                end
                matches && (longest = seq_len)
            end
        end
        if longest >= 0
            rep_limit = i - longest
            break
        end
    end
    rep_limit < p.dry_allowed_length && return c
    # The length of the suffix of the context that also ends at each position (Z algorithm, backwards).
    counts = zeros(Int, last_n_repeat)
    last = last_n_repeat - 1
    rt = 0
    lt = 0
    for k in 1:(last_n_repeat - 1)
        if k > rt
            n = 0
            while n + k < last_n_repeat && rat(n) == rat(n + k)
                n += 1
            end
            counts[last - k + 1] = min(n, rep_limit)
            if n > 0
                lt = k
                rt = k + n - 1
            end
        else
            q = k - lt
            right_part_len = rt - k + 1
            if counts[last - q + 1] < right_part_len
                counts[last - k + 1] = min(counts[last - q + 1], rep_limit)
            else
                i = rt + 1
                while i < last_n_repeat && rat(i) == rat(i - k)
                    i += 1
                end
                counts[last - k + 1] = min(i - k, rep_limit)
                lt = k
                rt = i - 1
            end
        end
    end
    # The longest repetition each token would extend.
    max_repeat = Dict{Int32, Int}()
    for i in 0:(last_n_repeat - 2)
        repeat_len = counts[i + 1]
        if repeat_len >= p.dry_allowed_length
            t = Int32(rat(last_n_repeat - 2 - i))
            max_repeat[t] = max(get(max_repeat, t, repeat_len), repeat_len)
        end
    end
    max_exponent = p.dry_base > 1.000001f0 ? trunc(Int, 88.7228391f0 / log(p.dry_base)) : 0
    for i in eachindex(c.data)
        x = c.data[i]
        rep = get(max_repeat, x.id, nothing)
        isnothing(rep) && continue
        tails = get(ch.breakers, x.id, nothing)
        # A token that is a whole breaker by itself is not penalized.
        !isnothing(tails) && any(isempty, tails) && continue
        repeat_exp = rep - p.dry_allowed_length
        max_exponent > 0 && repeat_exp > max_exponent && (repeat_exp = max_exponent)
        penalty = Float32(Float64(p.dry_multiplier) * Float64(p.dry_base)^repeat_exp)
        c.data[i] = Candidate(x.id, x.logit - penalty, x.p)
    end
    c.sorted = false
    return c
end

function mirostat!(c::Candidates, ch::SamplerChain)
    p = ch.params
    m = 100
    softmax!(c, true)
    sum_ti_bi = 0.0f0
    sum_ti_sq = 0.0f0
    n = length(c.data)
    for i in 0:(min(m - 1, n - 1) - 1)
        t_i = log(Float32(i + 2) / Float32(i + 1))
        b_i = log(c.data[i + 1].p / c.data[i + 2].p)
        sum_ti_bi += t_i * b_i
        sum_ti_sq += t_i * t_i
    end
    s_hat = sum_ti_bi / sum_ti_sq
    epsilon_hat = s_hat - 1
    k = cpow(epsilon_hat * cpow(2.0f0, ch.mu) / (1 - cpow(Float32(ch.nvocab), -epsilon_hat)), 1 / s_hat)
    # `int(k)` of a value an `int` cannot hold is INT_MIN on x86.
    ki = abs(k) < 2.0f0^31 ? trunc(Int, k) : Int(typemin(Int32))
    top_k!(c, max(ki, 1))
    softmax!(c, true)
    idx = sample_dist(c, ch.rng_mirostat)
    c.selected = idx
    observed = -log2(c.data[idx].p)
    ch.mu = ch.mu - p.mirostat_eta * (observed - p.mirostat_tau)
    return c
end

function mirostat_v2!(c::Candidates, ch::SamplerChain)
    p = ch.params
    softmax!(c, true)
    cut = findfirst(x -> -log2(x.p) > ch.mu, c.data)
    isnothing(cut) || resize!(c.data, max(cut - 1, 1))
    softmax!(c, true)
    idx = sample_dist(c, ch.rng_mirostat)
    c.selected = idx
    observed = -log2(c.data[idx].p)
    ch.mu = ch.mu - p.mirostat_eta * (observed - p.mirostat_tau)
    return c
end

"""
    chain_sample!(ch::SamplerChain, logits, history) -> token

Runs the chain over `logits` (a host vector, not changed) and returns the 0-based id of the token it
draws. `history` holds the ids of the latest tokens, prompt included, for the penalties and DRY.
"""
function chain_sample!(ch::SamplerChain, logits::AbstractVector{Float32}, history)
    length(logits) == ch.nvocab || throw(DimensionMismatch(lazy"the chain is for $(ch.nvocab) logits, got $(length(logits))"))
    p = ch.params
    resize!(ch.buffer, ch.nvocab)
    buf = ch.buffer
    for (i, l) in enumerate(logits)
        buf[i] = Candidate((i - 1) % Int32, l, 0.0f0)
    end
    c = ch.last
    c.data = buf
    c.sorted = false
    c.identity = true
    c.selected = 0
    for (t, b) in zip(ch.bias_ids, ch.bias_vals)
        x = buf[t + 1]
        buf[t + 1] = Candidate(x.id, x.logit + b, x.p)
    end
    for stage in ch.stages
        if stage === :penalties
            apply_chain_penalties!(c, ch, history)
        elseif stage === :dry
            apply_chain_dry!(c, ch, history)
        elseif stage === :top_n_sigma
            top_n_sigma!(c, p.top_n_sigma)
        elseif stage === :top_k
            top_k!(c, p.top_k)
        elseif stage === :typ_p
            typical!(c, p.typical_p, p.min_keep)
        elseif stage === :top_p
            top_p!(c, p.top_p, p.min_keep)
        elseif stage === :min_p
            min_p!(c, p.min_p, p.min_keep)
        elseif stage === :xtc
            xtc!(c, ch.rng_xtc, p.xtc_probability, p.xtc_threshold, p.min_keep)
        elseif stage === :temperature
            temp_ext!(c, p.temperature, p.dynatemp_range, p.dynatemp_exponent)
        elseif stage === :temp
            p.temperature == 1 || apply_temp!(c, p.temperature)
        elseif stage === :mirostat
            mirostat!(c, ch)
        elseif stage === :mirostat_v2
            mirostat_v2!(c, ch)
        elseif stage === :greedy
            greedy!(c)
        elseif stage === :dist
            dist!(c, ch.rng_dist)
        else
            throw(ArgumentError(lazy"unknown sampler $stage"))
        end
    end
    iszero(c.selected) && throw(ErrorException("no candidate was selected: check the sampler configuration"))
    return c.data[c.selected].id
end

"""
    chain_candidates(ch::SamplerChain) -> Vector{Candidate}

The candidates the latest [`chain_sample!`](@ref) ended with, in descending probability as
`common_sampler_get_candidates(smpl, true)` orders them (candidates the chain left in descending
logit order keep that order; others are sorted by probability, equal ones in chain order). Valid until the next
`chain_sample!`, which reuses the memory.
"""
function chain_candidates(ch::SamplerChain)
    c = ch.last
    return c.sorted ? c.data : sort(c.data; by = x -> x.p, rev = true, alg = MergeSort)
end

# `logits` is any host vector, so the policy at the end of the module cannot check the method;
# these are the instantiations a draw runs with.
@strict_function guarantees = (:typestable,) signatures = [
    (SamplerChain, Vector{Float32}, Vector{Int32}),
] chain_sample!
