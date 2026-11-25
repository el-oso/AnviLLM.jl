# --- Sampling the next token on the device ------------------------------------------------
#
# The filters run in llama.cpp's default order: penalties, top-k, top-p, min-p, then the
# temperature. Top-k and top-p each keep a prefix of the tokens ordered by descending logit
# (ties by ascending id), and min-p keeps the tokens above a logit threshold, so the kept set
# is everything at or above a cut `(logit, id)` and above the min-p threshold.
#
# The cut is found without sorting the vocabulary. Each logit gets a 32-bit key, its
# distance below the largest logit in fixed point, and a radix search over the keys' digits
# (`SAMPLE_LEVELS`) narrows down the digit range holding the cut: per level, every
# workgroup counts the keys and adds the probabilities of each digit value, and one
# workgroup finds the digit where the cumulative count reaches top-k's `k` or the cumulative
# probability reaches top-p's share. The search stops at the first level whose range holds
# at most `SAMPLE_CAP` logits; those are gathered, sorted, and the cut read off. With
# top-k, the gathered logits also include all those above the range (fewer than `k`), since
# top-p within top-k needs their probabilities; without it, the count and probability above
# the range are carried from the search.
#
# The token is drawn by the Gumbel-max rule over the kept set: the argmax of
# `logit / T + g` with `g` Gumbel noise from a hash of (seed, step, token id), which is a
# draw from the softmax of `logit / T` over that set, reproducible for a given seed.

# Keys are `m - l` in units of 2^-26, so distances below 64 have keys below 2^32; farther
# logits (probabilities below 1e-27 of the largest's) and NaN get `typemax(UInt32)`.
const SAMPLE_KEY_SCALE = 2.0f0^26
# The radix search's digits, most significant first: (shift, bits).
const SAMPLE_LEVELS = ((23, 9), (14, 9), (5, 9), (0, 5))
const SAMPLE_DIGITS = 512
# Most logits `sample!` gathers to sort.
const SAMPLE_CAP = 2048
# Probabilities relative to the largest, in units of 2^-40, so that sums of them are exact
# in any order.
const SAMPLE_MASS_SCALE = 2.0f0^40

@inline function sample_key(m, l)
    f = (m - l) * SAMPLE_KEY_SCALE
    return f < 4.2949673f9 ? unsafe_trunc(UInt32, f) : typemax(UInt32)
end

@inline sample_mass(m, l) = unsafe_trunc(UInt64, exp(l - m) * SAMPLE_MASS_SCALE)

# `w[d] += x` atomically, for the `UInt64` masses in a kernel's local memory. A backend
# without 64-bit atomic addition defines it from narrower atomics.
@inline add_mass!(w, d, x, ::KernelAbstractions.Backend) = (KernelAbstractions.@atomic w[d] += x; nothing)

# The mass the cut must reach: the fraction `p` of `total`, rounded up, and at least 1. A
# backend without `Float64` arithmetic computes it with `mass_target_integer`.
@inline mass_target(p, total, ::KernelAbstractions.Backend) = max(UInt64(1), unsafe_trunc(UInt64, ceil(Float64(p) * Float64(total))))

"""
    mass_target_integer(p::Float32, total::UInt64) -> UInt64

`max(1, unsafe_trunc(UInt64, ceil(Float64(p) * Float64(total))))`, bit for bit, for
`0 <= p < 1` (1 for any `p` that is not positive), in integer arithmetic only: `total`'s
conversion and the product are rounded to 53 significant bits, to nearest and ties to even,
as `Float64` rounds them.
"""
@inline function mass_target_integer(p::Float32, total::UInt64)
    (p > 0 && !iszero(total)) || return UInt64(1)
    mt, et = round53(UInt64(0), total)              # Float64(total) == mt * 2^et
    bits = reinterpret(UInt32, p)
    E = Int((bits >> 23) & 0xff)
    mp = UInt64(bits & 0x007fffff)                  # p == mp * 2^ep
    ep = iszero(E) ? -149 : (mp |= UInt64(0x00800000); E - 150)
    # The exact product mp * mt (below 2^77) as hi * 2^64 + lo.
    a = mp * (mt & 0xffffffff)
    b = mp * (mt >> 32)
    lo = a + (b << 32)
    hi = (b >> 32) + UInt64(lo < a)
    m, s = round53(hi, lo)                          # Float64(p) * Float64(total) == m * 2^e
    e = ep + et + s
    q = if e >= 0
        m << e
    elseif -e >= 53                                 # 0 < m * 2^e < 1
        UInt64(1)
    else
        (m >> -e) + UInt64(!iszero(m & ((UInt64(1) << -e) - UInt64(1))))
    end
    return max(UInt64(1), q)
end

# `hi * 2^64 + lo` (below 2^117) rounded to 53 significant bits, to nearest and ties to even:
# `(m, s)` with the rounded value `m * 2^s`.
@inline function round53(hi::UInt64, lo::UInt64)
    n = iszero(hi) ? 64 - leading_zeros(lo) : 128 - leading_zeros(hi)
    n <= 53 && return lo, 0
    s = n - 53
    m = (lo >> s) | (hi << (64 - s))
    rest = lo & ((UInt64(1) << s) - UInt64(1))
    half = UInt64(1) << (s - 1)
    m += UInt64(rest > half || (rest == half && isodd(m)))
    m == UInt64(1) << 53 && return UInt64(1) << 52, s + 1
    return m, s
end

# `first`, `first + step`, ... up to `last`, in kernels: a step range `first:step:last`
# with a runtime `last` compiles to an out-of-line overflow check there.
struct Strided
    first::Int
    step::Int
    last::Int
end
@inline Base.iterate(r::Strided, i = r.first) = i > r.last ? nothing : (i, i + r.step)
Base.IteratorSize(::Type{Strided}) = Base.SizeUnknown()
# A constant type, which StrictMode reports as not concrete (el-oso/StrictMode.jl#36).
@strict_exempt :typestable Base.eltype(::Type{Strided}) = Int

# Whether `(l, i)` comes before `(cl, ci)` in descending logit order, ties by ascending id.
@inline before(l, i, cl, ci) = l > cl || (l == cl && i < ci)

@inline function mix64(z::UInt64)
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

# Standard Gumbel noise for token `id` at step `step`: `-log(-log(u))` with `u` uniform in
# (0, 1) from 24 bits of a hash.
@inline function gumbel(seed::UInt64, step::UInt64, id)
    h = mix64(mix64(seed ⊻ mix64(step)) + UInt64(id))
    u = (Float32(h >> 40) + 0.5f0) * 2.0f0^-24
    return -log(-log(u))
end

@kernel function penalty_kernel!(logits, ids, counts, n, rep, freq, pres)
    j = @index(Global, Linear)
    if j <= n
        i = ids[j] + 1
        c = Float32(counts[j])
        l = logits[i]
        l = l <= 0 ? l * rep : l / rep
        logits[i] = l - (c * freq + pres)
    end
end

# The search's state between launches:
# `plan` (Int32): [1] the last level searched when its range fits, else 0; [2] the gather
# counter; [3] 1 when more than `SAMPLE_CAP` logits were gathered.
# `prefix` (UInt32): [1] the digits of the range so far.
# `above` (UInt64): [1] count and [2] mass of the logits above the range; [3] the total
# mass (top-p's target with top-k off).

# Per workgroup, at level `level` (skipped once a level fits): the count and mass of the
# keys with each digit value, among the keys in the range so far. At level 1 the farthest
# keys (`typemax`) count in a register, since most of the vocabulary has them.
@kernel function sample_digits_kernel!(ghc, ghm, logits, maxi, plan, prefix, ::Val{WG}, level, backend) where {WG}
    li = @index(Local, Linear)
    g = @index(Group, Linear)
    gl = @index(Global, Linear)
    c = @localmem UInt32 (SAMPLE_DIGITS,)
    w = @localmem UInt64 (SAMPLE_DIGITS,)
    for b in Strided(li, WG, SAMPLE_DIGITS)
        c[b] = UInt32(0)
        w[b] = UInt64(0)
    end
    @synchronize
    if isone(level) || iszero(plan[1])
        s, nbits = SAMPLE_LEVELS[level]
        mask = (UInt32(1) << nbits) - UInt32(1)
        pre = isone(level) ? UInt32(0) : prefix[1]
        m = logits[maxi[1] + 1]
        far = UInt32(0)
        for i in Strided(gl, @ndrange()[1], length(logits))
            l = logits[i]
            key = sample_key(m, l)
            if isone(level) && key == typemax(UInt32)
                far += UInt32(1)
            elseif isone(level) || (key >> (s + nbits)) == pre
                d = ((key >> s) & mask) % Int + 1
                KernelAbstractions.@atomic c[d] += UInt32(1)
                add_mass!(w, d, sample_mass(m, l), backend)
            end
        end
        if !iszero(far)
            KernelAbstractions.@atomic c[SAMPLE_DIGITS] += far
        end
    end
    @synchronize
    for b in Strided(li, WG, SAMPLE_DIGITS)
        ghc[b + (g - 1) * SAMPLE_DIGITS] = c[b]
        ghm[b + (g - 1) * SAMPLE_DIGITS] = w[b]
    end
end

# One workgroup of `SAMPLE_DIGITS`, at level `level` (skipped once a level fits): adds the
# workgroups' digit counts and masses and extends the range by the digit holding the cut,
# where the cumulative count reaches `k` (with `topk`) or the cumulative mass reaches `p`
# of the total. The level fits when the range then holds at most `cap` logits, counting
# those above it with `topk`. Level 1 also starts the state.
@kernel function sample_plan_kernel!(plan, prefix, above, ghc, ghm, ::Val{G}, level, topk, k, p, cap, backend) where {G}
    li = @index(Local, Linear)
    sc = @localmem UInt32 (SAMPLE_DIGITS,)
    sw = @localmem UInt64 (SAMPLE_DIGITS,)
    run = isone(level) || iszero(plan[1])
    cs = UInt32(0)
    ws = UInt64(0)
    for g in 1:G
        cs += ghc[li + (g - 1) * SAMPLE_DIGITS]
        ws += ghm[li + (g - 1) * SAMPLE_DIGITS]
    end
    sc[li] = cs
    sw[li] = ws
    ca = isone(level) ? UInt64(0) : above[1]
    wa = isone(level) ? UInt64(0) : above[2]
    pre = isone(level) ? UInt32(0) : prefix[1]
    @synchronize
    o = 1
    while o < SAMPLE_DIGITS
        a = li > o ? sc[li - o] : UInt32(0)
        b = li > o ? sw[li - o] : UInt64(0)
        @synchronize
        sc[li] += a
        sw[li] += b
        @synchronize
        o *= 2
    end
    total = isone(level) ? sw[SAMPLE_DIGITS] : above[3]
    @synchronize
    if run
        prevc = li > 1 ? sc[li - 1] : UInt32(0)
        prevw = li > 1 ? sw[li - 1] : UInt64(0)
        if topk
            need = UInt64(k) - ca
            hit = sc[li] >= need && prevc < need
        else
            target = mass_target(p, total, backend)
            need = target - wa
            hit = sw[li] >= need && prevw < need
        end
        if hit
            n = sc[li] - prevc
            fits = topk ? ca + prevc + n <= cap : n <= cap
            s, nbits = SAMPLE_LEVELS[level]
            prefix[1] = (pre << nbits) | ((li - 1) % UInt32)
            above[1] = ca + prevc
            above[2] = wa + prevw
            plan[1] = fits ? level % Int32 : Int32(0)
        end
        if isone(li)
            plan[2] = Int32(0)
            if isone(level)
                above[3] = total
            end
        end
    end
end

# Gathers, with their 0-based ids, the logits in the range the search ended with (and with
# `topk`, those above it), counting them in `plan[2]`; at most `CAP` are stored.
@kernel function sample_gather_kernel!(candl, candi, plan, prefix, logits, maxi, ::Val{CAP}, topk) where {CAP}
    gl = @index(Global, Linear)
    m = logits[maxi[1] + 1]
    level = max(plan[1], Int32(1))
    s = SAMPLE_LEVELS[level][1]
    pre = prefix[1]
    for i in Strided(gl, @ndrange()[1], length(logits))
        l = logits[i]
        t = sample_key(m, l) >> s
        if topk ? t <= pre : t == pre
            j = KernelAbstractions.@atomic plan[2] += Int32(1)
            if j <= CAP
                candl[j] = l
                candi[j] = (i - 1) % Int32
            end
        end
    end
end


# One step of `sample_cut_kernel!`'s prefix sum, `cum[j] + cum[j - o]` (or `cum[j]` for
# `j <= o`) for each of the lane's positions `li, li + WG, ...` up to `P`, kept in registers
# until every lane has read: no second local array is needed, so the kernel's local memory
# stays within Metal's 32 KiB.
@inline scan_step(cum, li, o, P, ::Val{WG}, ::Val{R}) where {WG, R} =
    ntuple(r -> scan_value(cum, li + (r - 1) * WG, o, P), Val(R))
@inline scan_value(cum, j, o, P) = j <= P ? (j > o ? cum[j] + cum[j - o] : cum[j]) : 0.0f0
@inline function put_scan!(cum, vs, li, P, ::Val{WG}) where {WG}
    for r in eachindex(vs)
        j = li + (r - 1) * WG
        if j <= P
            cum[j] = vs[r]
        end
    end
    return nothing
end

# One workgroup of `WG`: sorts the gathered logits and writes the last kept one to
# `cutl[1]`, `cuti[1]`: with `topk`, the gathered logits are all those above the cut's
# range too, top-k keeps the first `k`, and top-p (`p`) the fewest of those with at least
# `p` of their mass; without, top-p keeps the fewest that bring the mass above the range
# (`above[2]`) to `p` of the total (`above[3]`). Sets `plan[3]` to 1 when more than `CAP`
# were gathered, and to 0 otherwise.
@kernel function sample_cut_kernel!(
        cutl, cuti, plan, above, candl, candi, logits, maxi, ::Val{WG}, ::Val{CAP}, topk, k, p,
    ) where {WG, CAP}
    li = @index(Local, Linear)
    vl = @localmem Float32 (CAP,)
    vi = @localmem Int32 (CAP,)
    cum = @localmem Float32 (CAP,)
    sel = @localmem Int32 (1,)
    n = Int(plan[2])
    if n <= CAP && !iszero(plan[1])
        P = 1
        while P < n
            P *= 2
        end
        for j in Strided(li, WG, P)
            if j <= n
                vl[j] = candl[j]
                vi[j] = candi[j]
            else
                vl[j] = -Inf32
                vi[j] = typemax(Int32)
            end
        end
        @synchronize
        # Bitonic sort into descending logit order, ties by ascending id.
        sz = 2
        while sz <= P
            st = sz ÷ 2
            while st >= 1
                for t in Strided((li - 1), WG, (P ÷ 2 - 1))
                    j = 2 * st * (t ÷ st) + t % st
                    q = j + st
                    a, ai, b, bi = vl[j + 1], vi[j + 1], vl[q + 1], vi[q + 1]
                    swap = iszero(j & sz) ? before(b, bi, a, ai) : before(a, ai, b, bi)
                    if swap
                        vl[j + 1], vi[j + 1], vl[q + 1], vi[q + 1] = b, bi, a, ai
                    end
                end
                @synchronize
                st ÷= 2
            end
            sz *= 2
        end
        L = topk ? min(k, n) : n
        if isone(li)
            sel[1] = L % Int32
        end
        if p < 1
            # Masses relative to the largest logit, as the search's are.
            m = logits[maxi[1] + 1]
            for j in Strided(li, WG, P)
                cum[j] = j <= L ? exp(vl[j] - m) : 0.0f0
            end
            @synchronize
            o = 1
            while o < P
                vs = scan_step(cum, li, o, P, Val(WG), Val(cld(CAP, WG)))
                @synchronize
                put_scan!(cum, vs, li, P, Val(WG))
                @synchronize
                o *= 2
            end
            target = topk ? p * cum[L] : (p * Float32(above[3]) - Float32(above[2])) / SAMPLE_MASS_SCALE
            for j in Strided(li, WG, L)
                if cum[j] >= target && (isone(j) || cum[j - 1] < target)
                    sel[1] = j % Int32
                end
            end
        end
        @synchronize
        if isone(li)
            s = Int(sel[1])
            cutl[1] = vl[s]
            cuti[1] = vi[s]
            plan[3] = Int32(0)
        end
    elseif isone(li)
        plan[3] = Int32(1)
    end
end

# Per workgroup: the argmax of `logit * inv_temp + gumbel` over the kept logits: at or above
# the cut (with `use_cut`) and at least `minp_log` above the largest logit.
@kernel function sample_gumbel_kernel!(
        bestv, besti, logits, maxi, cutl, cuti, ::Val{WG}, use_cut, minp_log, inv_temp, seed, step,
    ) where {WG}
    li = @index(Local, Linear)
    g = @index(Group, Linear)
    gl = @index(Global, Linear)
    bv = @localmem Float32 (WG,)
    bi = @localmem Int32 (WG,)
    thr = isinf(minp_log) ? -Inf32 : logits[maxi[1] + 1] + minp_log
    cl = use_cut ? cutl[1] : -Inf32
    ci = use_cut ? cuti[1] : typemax(Int32)
    v = -Inf32
    idx = typemax(Int32)
    for i in Strided(gl, @ndrange()[1], length(logits))
        l = logits[i]
        id = (i - 1) % Int32
        if l >= thr && (!use_cut || before(l, id, cl, ci) || (l == cl && id == ci))
            a = l * inv_temp + gumbel(seed, step, id)
            if better(v, idx, a, id)
                v = a
                idx = id
            end
        end
    end
    bv[li] = v
    bi[li] = idx
    @synchronize
    o = WG ÷ 2
    while o >= 1
        if li <= o && better(bv[li], bi[li], bv[li + o], bi[li + o])
            bv[li] = bv[li + o]
            bi[li] = bi[li + o]
        end
        @synchronize
        o ÷= 2
    end
    if isone(li)
        bestv[g] = bv[1]
        besti[g] = bi[1]
    end
end

"""
    Sampler(params::SamplingParams, logits; seed, probs = false)

The device scratch and random stream of [`sample!`](@ref) for logits like `logits` (a
device vector, used only for its backend and length). Each `sample!` call advances the
stream by one step, so a sequence of draws is reproducible from `seed`. A configuration
the device does not run ([`needs_chain`](@ref)) gets a [`SamplerChain`](@ref) that draws on the
host, and so does any with `probs`, whose draws then leave their candidates in `chain_candidates(s.host)`.
Throws `ArgumentError` for a `logit_bias` token outside the vocabulary.
"""
mutable struct Sampler{V, I, U, W, H}
    params::SamplingParams
    seed::UInt64
    step::UInt64
    maxi::I
    bestv::V
    besti::I
    ghc::U
    ghm::W
    plan::I
    prefix::U
    above::W
    candl::V
    candi::I
    cutl::V
    cuti::I
    pids::I
    pcounts::I
    zpart::V
    bias_ids::I
    bias_vals::V
    nbias::Int
    host::H # the chain a configuration that needs one draws with, else `nothing`
    hostbuf::Vector{Float32} # the logits on the host, for the chain
    fallback::Base.RefValue{Union{Nothing, SamplerChain}} # draws a cut among too many equal keys
end

function Sampler(params::SamplingParams, logits::AbstractVector; seed::Integer, probs::Bool = false)
    f(T, n) = similar(logits, T, n)
    nd = SAMPLE_DIGITS * GREEDY_GROUPS
    # The distinct tokens of the penalty window are at most the window and the vocabulary.
    np = clamp(params.penalty_last_n, 1, length(logits))
    ids, vals = merged_bias(params.logit_bias, length(logits))
    bias_ids, bias_vals = f(Int32, max(length(ids), 1)), f(Float32, max(length(ids), 1))
    isempty(ids) || (copyto!(bias_ids, ids); copyto!(bias_vals, vals))
    host = probs || needs_chain(params) ? SamplerChain(params, length(logits); seed, probs) : nothing
    hostbuf = isnothing(host) ? Float32[] : Vector{Float32}(undef, length(logits))
    return Sampler(
        params, UInt64(seed), UInt64(0), f(Int32, 1), f(Float32, GREEDY_GROUPS), f(Int32, GREEDY_GROUPS),
        f(UInt32, nd), f(UInt64, nd), f(Int32, 3), f(UInt32, 1), f(UInt64, 3),
        f(Float32, SAMPLE_CAP), f(Int32, SAMPLE_CAP), f(Float32, 1), f(Int32, 1), f(Int32, np), f(Int32, np), f(Float32, GREEDY_GROUPS),
        bias_ids, bias_vals, length(ids), host, hostbuf, Ref{Union{Nothing, SamplerChain}}(nothing),
    )
end

# Writes the 0-based token `t` to `out[1]`.
function store_token!(out::DenseVector{<:Integer}, t::Integer)
    copyto!(out, 1, eltype(out)[t], 1, 1)
    return out
end

# Draws with the host chain over the device logits.
function host_sample!(out, logits::DenseVector{Float32}, s::Sampler, history)
    ch = s.host
    copyto!(s.hostbuf, logits)
    ch.history = collect(Int32, history)
    return store_token!(out, chain_sample!(ch, s.hostbuf, ch.history))
end

# `p` without the logit bias and the penalties, which `sample!` has applied to the logits.
function without_adjustments(p::SamplingParams)
    fields = NamedTuple{fieldnames(SamplingParams)}(sampling_fields(p))
    return SamplingParams(; merge(fields, (; penalty_last_n = 0, logit_bias = Pair{Int32, Float32}[]))...)
end

# Draws with the host chain when the device search cannot sort the cut (more than `SAMPLE_CAP`
# logits with equal keys); the logits already hold the bias and the penalties.
function tie_draw!(out, logits::DenseVector{Float32}, s::Sampler)
    ch = s.fallback[]
    if isnothing(ch)
        ch = s.fallback[] = SamplerChain(without_adjustments(s.params), length(logits); seed = s.seed)
    end
    return store_token!(out, chain_sample!(ch, Array(logits), Int32[]))
end

# The distinct tokens of `bias` (0-based ids below `V`) and the sum of each one's entries,
# added in order as `logit_bias` adds them one by one.
function merged_bias(bias::AbstractVector{<:Pair}, V::Integer)
    sums = Dict{Int32, Float32}()
    order = Int32[]
    for (t, b) in bias
        0 <= t < V || throw(ArgumentError(lazy"logit_bias token $t outside the vocabulary 0:$(V - 1)"))
        haskey(sums, t) || push!(order, t)
        sums[t] = get(sums, t, 0.0f0) + b
    end
    return order, Float32[sums[t] for t in order]
end

@kernel function bias_kernel!(logits, ids, vals, n)
    j = @index(Global, Linear)
    if j <= n
        logits[ids[j] + 1] += vals[j]
    end
end

# Adds the `logit_bias` to `logits`, then applies the penalties for `history`: the logits
# change in place, as llama.cpp's chain changes its candidates.
function adjust_logits!(s::Sampler, logits::DenseVector{Float32}, history)
    p = s.params
    backend = get_backend(logits)
    V = length(logits)
    if !iszero(s.nbias)
        bias_kernel!(backend, 64)(logits, s.bias_ids, s.bias_vals, s.nbias; ndrange = s.nbias)
    end
    if has_penalties(p) && !isempty(history)
        counts = Dict{Int32, Int32}()
        for t in Iterators.drop(history, max(length(history) - p.penalty_last_n, 0))
            0 <= t < V || throw(ArgumentError(lazy"history token $t outside the vocabulary 0:$(V - 1)"))
            counts[t] = get(counts, t, Int32(0)) + Int32(1)
        end
        n = length(counts)
        copyto!(s.pids, 1, collect(keys(counts)), 1, n)
        copyto!(s.pcounts, 1, collect(values(counts)), 1, n)
        penalty_kernel!(backend, 64)(logits, s.pids, s.pcounts, n, p.repeat_penalty, p.frequency_penalty, p.presence_penalty; ndrange = n)
    end
    return logits
end

"""
    sample!(out, logits, s::Sampler, history = ()) -> out
    sample!(st::ModelState, s::Sampler, history = ()) -> st.row

Draws the next token from `logits` with `s.params` and writes its 0-based id to `out[1]`.
`history` holds the 0-based ids of the tokens so far (prompt included), for the penalties
and DRY ([`history_window`](@ref) of them are read). The default sampler order runs on the
device: the `logit_bias` and the penalties change `logits` in place, they apply with a
temperature of zero too (which then picks the largest adjusted logit), and with top-k or
top-p `sample!` waits for the device, and draws on the host with a [`SamplerChain`](@ref) when the
cut falls among more than $SAMPLE_CAP logits with equal keys (distances from the largest logit equal
to within 2^-26). A configuration the device does not run ([`needs_chain`](@ref)) draws on the
host from a copy of `logits`, which it does not change.
"""
function sample!(out::DenseVector{<:Integer}, logits::DenseVector{Float32}, s::Sampler, history = ())
    isempty(logits) && throw(ArgumentError("no logits"))
    step = s.step
    s.step += 1
    isnothing(s.host) || return host_sample!(out, logits, s, history)
    adjust_logits!(s, logits, history)
    s.params.temperature <= 0 && return greedy!(out, logits, s.bestv, s.besti)
    use_cut, minp_log = sample_filter!(s, logits)
    return draw!(out, logits, s, use_cut, minp_log, step)
end

sample!(st::ModelState, s::Sampler, history = ()) = sample!(st.row, st.logits, s, history)

# The search for the cut of top-k and top-p, for a temperature above zero: returns whether
# a cut applies and min-p's threshold (a logit difference). The largest logit's index is
# left in `s.maxi`.
function sample_filter!(s::Sampler, logits::DenseVector{Float32}; top_k = s.params.top_k)
    p = s.params
    backend = get_backend(logits)
    V = length(logits)
    k = top_k > 0 ? min(top_k, V) : V
    topk = k < V
    use_cut = topk || p.top_p < 1
    minp_log = p.min_p > 0 ? log(p.min_p) : -Inf32
    (use_cut || !isinf(minp_log)) && greedy!(s.maxi, logits, s.bestv, s.besti)
    wg = 256
    if use_cut
        for level in eachindex(SAMPLE_LEVELS)
            sample_digits_kernel!(backend, wg)(s.ghc, s.ghm, logits, s.maxi, s.plan, s.prefix, Val(wg), level, backend; ndrange = wg * GREEDY_GROUPS)
            sample_plan_kernel!(backend, SAMPLE_DIGITS)(
                s.plan, s.prefix, s.above, s.ghc, s.ghm, Val(GREEDY_GROUPS), level, topk, k, p.top_p, SAMPLE_CAP, backend;
                ndrange = SAMPLE_DIGITS,
            )
        end
        sample_gather_kernel!(backend, wg)(s.candl, s.candi, s.plan, s.prefix, logits, s.maxi, Val(SAMPLE_CAP), topk; ndrange = wg * GREEDY_GROUPS)
        sample_cut_kernel!(backend, 1024)(
            s.cutl, s.cuti, s.plan, s.above, s.candl, s.candi, logits, s.maxi, Val(1024), Val(SAMPLE_CAP), topk, k, p.top_p;
            ndrange = 1024,
        )
    end
    return use_cut, Float32(minp_log)
end

# The Gumbel-max draw over the kept logits.
function draw!(out, logits::DenseVector{Float32}, s::Sampler, use_cut, minp_log, step; inv_temp = 1 / s.params.temperature)
    backend = get_backend(logits)
    wg = 256
    sample_gumbel_kernel!(backend, wg)(
        s.bestv, s.besti, logits, s.maxi, s.cutl, s.cuti, Val(wg), use_cut, minp_log, inv_temp, s.seed, step;
        ndrange = wg * GREEDY_GROUPS,
    )
    argmax_final_kernel!(backend, GREEDY_GROUPS)(out, s.bestv, s.besti, Val(GREEDY_GROUPS); ndrange = GREEDY_GROUPS)
    if use_cut && !iszero(Array(view(s.plan, 3:3))[1])
        return tie_draw!(out, logits, s)
    end
    return out
end

# Per workgroup: the weights `exp((logit - largest) / T)` of the kept logits (zero for the
# others) into `probs`, and their sum over the workgroup's share into `zpart`.
@kernel function sample_weights_kernel!(
        probs, zpart, logits, maxi, cutl, cuti, ::Val{WG}, ::Val{W}, use_cut, minp_log, inv_temp, backend,
    ) where {WG, W}
    li = @index(Local, Linear)
    g = @index(Group, Linear)
    gl = @index(Global, Linear)
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    m = logits[maxi[1] + 1]
    thr = isinf(minp_log) ? -Inf32 : m + minp_log
    cl = use_cut ? cutl[1] : -Inf32
    ci = use_cut ? cuti[1] : typemax(Int32)
    acc = 0.0f0
    for i in Strided(gl, @ndrange()[1], length(logits))
        l = logits[i]
        id = (i - 1) % Int32
        keep = l >= thr && (!use_cut || before(l, id, cl, ci) || (l == cl && id == ci))
        w = keep ? exp((l - m) * inv_temp) : 0.0f0
        probs[i] = w
        acc += w
    end
    total = group_sum!(buf, part, li, acc, Val(WG), Val(W), backend)
    if isone(li)
        zpart[g] = total
    end
end

@kernel function sample_normalize_kernel!(probs, zpart, ::Val{G}) where {G}
    gl = @index(Global, Linear)
    z = 0.0f0
    for j in 1:G
        z += zpart[j]
    end
    for i in Strided(gl, @ndrange()[1], length(probs))
        probs[i] /= z
    end
end

@kernel function onehot_kernel!(probs, index)
    probs[index[1] + 1] = 1.0f0
end

"""
    sample_probs!(probs, logits, s::Sampler, history = (); allowed = typemax(Int)) -> probs

The distribution `sample!` draws from, over the vocabulary, into the device vector `probs`
(the `logit_bias` and the penalties change `logits` in place, as in `sample!`). With a temperature of zero, all
the probability is on the largest logit (the first among equals). Does not advance the
sampler's random stream. `allowed` is the number of tokens that are not `-Inf` in `logits`, when some were removed with
[`apply_token_mask!`](@ref) (see [`resample!`](@ref)).
"""
function sample_probs!(probs::DenseVector{Float32}, logits::DenseVector{Float32}, s::Sampler, history = (); allowed::Integer = typemax(Int))
    isempty(logits) && throw(ArgumentError("no logits"))
    length(probs) == length(logits) || throw(DimensionMismatch(lazy"probs has $(length(probs)) values, logits $(length(logits))"))
    isnothing(s.host) || throw(ArgumentError("sample_probs! is not defined for a sampler that runs on the host"))
    backend = get_backend(logits)
    adjust_logits!(s, logits, history)
    if s.params.temperature <= 0
        greedy!(s.maxi, logits, s.bestv, s.besti)
        fill!(probs, 0.0f0)
        onehot_kernel!(backend, 1)(probs, s.maxi; ndrange = 1)
        return probs
    end
    # As in `resample!`, top-k keeps every allowed token when there are no more than k of them.
    use_cut, minp_log = sample_filter!(s, logits; top_k = allowed <= s.params.top_k ? 0 : s.params.top_k)
    use_cut || !isinf(minp_log) || greedy!(s.maxi, logits, s.bestv, s.besti)
    wg = 256
    W = default_reduction_width(backend)
    sample_weights_kernel!(backend, wg)(
        probs, s.zpart, logits, s.maxi, s.cutl, s.cuti, Val(wg), Val(W), use_cut, minp_log, 1 / s.params.temperature, backend;
        ndrange = wg * GREEDY_GROUPS,
    )
    sample_normalize_kernel!(backend, 256)(probs, s.zpart, Val(GREEDY_GROUPS); ndrange = 256 * GREEDY_GROUPS)
    return probs
end

# Sets the logits of the tokens whose bit in the words of `mask` from `offset + 1` is clear to `-Inf`. Bit
# `id & 31` of word `offset + (id >> 5) + 1` is the 0-based token `id`.
@kernel function token_mask_kernel!(logits, mask, offset)
    i = @index(Global, Linear)
    if i <= length(logits)
        id = (i - 1) % UInt32
        w = mask[offset + (id >> 5) % Int + 1]
        if iszero((w >> (id & UInt32(31))) & UInt32(1))
            logits[i] = -Inf32
        end
    end
end

"""
    apply_token_mask!(logits, mask, offset = 0) -> logits

Sets to `-Inf` the logits of the tokens that the bitset in the `UInt32` device vector
`mask` does not allow, the `cld(length(logits), 32)` words after the first `offset`: token `id`
(0-based) is allowed when bit `id & 31` of `mask[offset + (id >> 5) + 1]` is set.
"""
function apply_token_mask!(logits::AbstractVector{Float32}, mask::DenseVector{UInt32}, offset::Integer = 0)
    0 <= offset && offset + cld(length(logits), 32) <= length(mask) ||
        throw(DimensionMismatch(lazy"the $(cld(length(logits), 32)) words of a mask after offset $offset do not fit in the $(length(mask)) words of mask"))
    token_mask_kernel!(get_backend(logits), 256)(logits, mask, offset; ndrange = length(logits))
    return logits
end

# As `token_mask_kernel!`, for probabilities: the ones the mask does not allow become 0.
@kernel function probability_mask_kernel!(probs, mask, offset)
    i = @index(Global, Linear)
    if i <= length(probs)
        id = (i - 1) % UInt32
        w = mask[offset + (id >> 5) % Int + 1]
        if iszero((w >> (id & UInt32(31))) & UInt32(1))
            probs[i] = 0.0f0
        end
    end
end

"""
    mask_probabilities!(probs, mask, offset = 0) -> probs

Sets to 0 the probabilities of the tokens that the bitset `mask` at `offset` does not allow
(as [`apply_token_mask!`](@ref) does for logits); `probs` is not renormalized.
"""
function mask_probabilities!(probs::AbstractVector{Float32}, mask::DenseVector{UInt32}, offset::Integer = 0)
    0 <= offset && offset + cld(length(probs), 32) <= length(mask) ||
        throw(DimensionMismatch(lazy"the $(cld(length(probs), 32)) words of a mask after offset $offset do not fit in the $(length(mask)) words of mask"))
    probability_mask_kernel!(get_backend(probs), 256)(probs, mask, offset; ndrange = length(probs))
    return probs
end

"""
    resample!(out, logits, s::Sampler, mask, offset = 0, allowed = typemax(Int)) -> out

Draws again after a [`sample!`](@ref) whose token was not allowed: the tokens that
the bitset in `mask` at `offset` leaves out ([`apply_token_mask!`](@ref)) are removed from `logits`, and the
draw uses the filters of `s.params` and noise of its own, as llama.cpp's sampler draws again with the
constraint applied first (the filters of the first draw are not the ones of this). The penalties are
not applied again: `sample!` already changed `logits` with them. `allowed`, the number of tokens
the bitset allows, lets top-k keep them all when there are no more than `top_k`.
"""
function resample!(
        out::DenseVector{<:Integer}, logits::DenseVector{Float32}, s::Sampler, mask::DenseVector{UInt32}, offset::Integer = 0,
        allowed::Integer = typemax(Int),
    )
    s.step > 0 || throw(ArgumentError("resample! needs a sample! before it"))
    apply_token_mask!(logits, mask, offset)
    isnothing(s.host) || return host_sample!(out, logits, s, s.host.history)
    s.params.temperature <= 0 && return greedy!(out, logits, s.bestv, s.besti)
    # Top-k keeps every allowed token when there are no more than k of them; the search for its cut
    # would otherwise end among the many logits that the mask set to -Inf.
    use_cut, minp_log = sample_filter!(s, logits; top_k = allowed <= s.params.top_k ? 0 : s.params.top_k)
    step = s.step
    s.step += 1
    return draw!(out, logits, s, use_cut, minp_log, step)
end
