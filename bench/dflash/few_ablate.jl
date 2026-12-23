# Where the time of `few_kernel!` (`Val(:f16x2)`) goes at T = 16, on synthetic Q4_K weights of Muse Glimmer 1.5's
# feed-forward shapes: the kernel against cut-down kernels that keep its grid, workgroups and unit loop.
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/few_ablate.jl
#   julia --project=AnviLLMServer bench/dflash/few_ablate.jl --selfcheck     (host only)
#
# One line per (shape, variant):
#
#   ABLATE shape variant copies µs_per_launch floor_µs
#
# Variants:
# - `full`: `matmul_few!(…, Val(:f16x2))`. For down it takes the pair `(up, silu_glu)`, so one launch is
#   `few_pre_kernel!` and `few_kernel!`.
# - `pre` (down): `few_pre_kernel!` alone.
# - `few`: `few_kernel!` alone, launched as `matmul_few!` launches it (for down, on the scratch `few_pre_kernel!` wrote).
# - `stream`: each lane loads the words `few_head` and `few_qwords` load and folds them with `xor` into its first
#   sum. No activations, no tile multiply.
# - `stream_x`: `stream`, and the lane's activation loads (`few_x8`, the indices of `few_unit`) folded in too.
# - `hoist`: `few` with the activation loads of all 8 sub-blocks of a unit issued before its first tile multiply.
# - `nomin`: `few` without the minimum term (the lanes' sub-block sums, their two tile multiplies per unit).
# - `p1`: `few` with one `Float16` part per activation instead of two: half the tile multiplies and no low part.
# - `p1nomin`: `p1` without the minimum term.
# - `planes`: `nomin` with each activation load taken as two stored planes of `Float16` parts: the tile multiplies of
#   `nomin` without the split of the activations in the kernel.
# - `planes_q`: `planes` with the quants entering the tile as raw bit patterns: without their conversion to `Float16`.
#
# The cut-down variants are methods of `AnviLLM.few_lane_unit`, so `few_kernel!` itself runs them. One sample is one
# launch on each of `COPIES` distinct copies of the weight, back to back under one device synchronization, divided by
# `COPIES`: no launch finds its weights in the 64 MB last-level cache, as in the model. `µs_per_launch` is the median
# of `SAMPLES` samples after `WARM`; `floor_µs` is the weight bytes at 640 GB/s. Shapes are K × M.
using AnviLLM, Printf, Random, Statistics
using AnviLLM: KernelAbstractions as KA
using AnviLLM: few_head, few_qwords, few_x8, few_fold, few_f16, few_nibbles, mma_parts_sum, tile_parts, zero8

const T = 16
const COPIES = 52
const WARM = 3
const SAMPLES = 20
const FLOOR_GBPS = 640.0
const SHAPES = (("ffn-in", 6656, 19968, false), ("down", 19968, 6656, true), ("o", 4096, 6656, false))
const CUTS = (:stream, :stream_x, :hoist, :nomin, :p1, :p1nomin, :planes, :planes_q)

# `M` rows of `K ÷ 256` random Q4_K blocks, as the kernels' `UInt32` words (as in test/few_ref.jl).
function q4k_random(rng, M, K)
    nb = M * (K ÷ 256)
    bytes = rand(rng, UInt8, 144 * nb)
    for b in 0:(nb - 1)
        d = Float16(0.001 + 0.02 * rand(rng))
        dmin = Float16(0.001 + 0.02 * rand(rng))
        bytes[(144b + 1):(144b + 4)] = reinterpret(UInt8, [d, dmin])
    end
    return collect(reinterpret(UInt32, bytes))
end

@inline bits(v::Float32) = reinterpret(UInt32, v)
# `k` folded into the lane's first sum, which the kernel parks, adds over the wavefronts and stores.
@inline put(acc, k::UInt32) = Base.setindex(acc, reinterpret(Float32, xor(bits(acc[1]), k)), 1)

# The `xor` of the weight words a lane of half `h` loads for the block at `base`: `few_head`'s 4 and `few_qwords`'s 16.
@inline function stream_word(fmt, w, base, h)
    checkbounds(w, base + AnviLLM.block_stride(fmt))
    hd = AnviLLM.header_words(w, base)
    k = xor(hd[1].value, hd[2].value, hd[3].value, hd[4].value)
    return few_fold(k, Val(4)) do k, j
        @inline
        a, b = few_qwords(fmt, w, base, j, h)
        xor(k, a..., b...)
    end
end

# `k` and the activations `few_unit` loads for the unit whose first activation of the lane's column is at `xo`.
@inline function stream_x_word(k, x, pair, xo, h, has)
    return few_fold(k, Val(8)) do k, s
        @inline
        x0 = has ? few_x8(x, pair, xo + 32s + 8h) : zero8()
        x1 = has ? few_x8(x, pair, xo + 32s + 16 + 8h) : zero8()
        xor(k, map(bits, x0)..., map(bits, x1)...)
    end
end

# Word `o + 1` and the next `n - 1` of `ws` as 8 `Float16` bit patterns (the `n` words repeated to fill 4): a tile
# operand that costs no conversion. The values are not the product's; the kernel's time does not depend on them.
@inline raw16(ws, o, n) = ntuple(k -> reinterpret(Float16, (ws[o + ((k - 1) ÷ 2) % n + 1] >> (16 * ((k - 1) % 2))) % UInt16), Val(8))
# The tile parts of 8 activations: `Val(2)` and `Val(1)` as `tile_parts`; `Val(:planes)` takes the 8 loaded words as
# two stored planes of 8 `Float16` values, as a pass before the kernel could leave them.
@inline split(x, parts::Val) = tile_parts(x, parts)
@inline split(x, ::Val{:planes}) = (raw16(map(bits, x), 0, 4), raw16(map(bits, x), 4, 4))
# The quants of two words as the tile's second operand: converted as the kernel does, or as raw bit patterns.
@inline quants(ws, ::Val{:f16}) = few_f16(ws)
@inline quants(ws, ::Val{:raw}) = raw16(ws, 0, 2)

# Sub-block `s`'s two activation loads of `few_unit`, as a function of `s`.
@inline loader(x, pair, xo, h, has) =
    s -> (has ? few_x8(x, pair, xo + 32s + 8h) : zero8(), has ? few_x8(x, pair, xo + 32s + 16 + 8h) : zero8())
# `ld` with the loads of all 8 sub-blocks issued before the first is used.
@inline function hoisted(ld)
    xs = ntuple(s -> ld(s - 1), Val(8))
    return s -> xs[s + 1]
end

# `few_unit(::Val{:f16x2}, …)` with the activations loaded by `ld(s)` and split by `split(x, parts)` (`Val(2)` is the
# kernel's), the quants formed by `quants(ws, qv)` (`Val(:f16)` is the kernel's) and, with `minterm` `Val(false)`,
# without the minimum term. `ablate` checks on the device that `loader`, `Val(2)`, `Val(:f16)` with the minimum term
# gives `few_unit`'s output.
@inline function cut_unit(ld, acc, fmt, w, base, h, backend, parts::Val, qv::Val, minterm::Val)
    d, dmin, sm = few_head(fmt, w, base)
    q = ntuple(j -> few_qwords(fmt, w, base, j - 1, h), Val(4))
    acc, ps = few_fold((acc, zero8()), Val(8)) do (acc, ps), s
        @inline
        j, n = divrem(s, 2)
        x0, x1 = ld(s)
        c = mma_parts_sum(split(x0, parts), (quants(few_nibbles(q[j + 1][1], n), qv),), zero8(), backend)
        c = mma_parts_sum(split(x1, parts), (quants(few_nibbles(q[j + 1][2], n), qv),), c, backend)
        dsc = d * sm[s + 1][1]
        (map((a, ci) -> muladd(dsc, ci, a), acc, c), Base.setindex(ps, (sum(x0) + sum(x1)) * 0.0625f0, s + 1))
    end
    minterm isa Val{true} || return acc
    cm = mma_parts_sum(split(ps, parts), (map(t -> Float16(t[2]), sm),), zero8(), backend)
    return map((a, ci) -> muladd(-16dmin, ci, a), acc, cm)
end

@inline xoffset(fmt, r, u, K) = r * K + u * AnviLLM.block_elems(fmt)
@inline AnviLLM.few_lane_unit(::Val{:stream}, acc, fmt, w, x, pair, base, u, r, h, has, ::Val{K}, backend) where {K} =
    put(acc, stream_word(fmt, w, base, h))
@inline AnviLLM.few_lane_unit(::Val{:stream_x}, acc, fmt, w, x, pair, base, u, r, h, has, ::Val{K}, backend) where {K} =
    put(acc, stream_x_word(stream_word(fmt, w, base, h), x, pair, xoffset(fmt, r, u, K), h, has))
# (parts, quants, minimum term) of each `cut_unit` variant; `copy` is the kernel's.
cut(::Val{:copy}) = (Val(2), Val(:f16), Val(true))
cut(::Val{:nomin}) = (Val(2), Val(:f16), Val(false))
cut(::Val{:p1}) = (Val(1), Val(:f16), Val(true))
cut(::Val{:p1nomin}) = (Val(1), Val(:f16), Val(false))
cut(::Val{:planes}) = (Val(:planes), Val(:f16), Val(false))
cut(::Val{:planes_q}) = (Val(:planes), Val(:raw), Val(false))
const Cut = Union{Val{:copy}, Val{:nomin}, Val{:p1}, Val{:p1nomin}, Val{:planes}, Val{:planes_q}}
@inline AnviLLM.few_lane_unit(v::Cut, acc, fmt, w, x, pair, base, u, r, h, has, ::Val{K}, backend) where {K} =
    cut_unit(loader(x, pair, xoffset(fmt, r, u, K), h, has), acc, fmt, w, base, h, backend, cut(v)...)
@inline AnviLLM.few_lane_unit(::Val{:hoist}, acc, fmt, w, x, pair, base, u, r, h, has, ::Val{K}, backend) where {K} =
    cut_unit(hoisted(loader(x, pair, xoffset(fmt, r, u, K), h, has)), acc, fmt, w, base, h, backend, cut(Val(:copy))...)

# `few_kernel!` on `w` with `variant`, launched as `matmul_few!` launches it without a pair.
function launch_few!(y, w, xs, variant::Val)
    backend = KA.get_backend(y)
    ndrange = cld(w.M, AnviLLM.FEW_ROWS) * AnviLLM.FEW_WG
    AnviLLM.few_kernel!(backend, AnviLLM.FEW_WG)(y, w.data, xs, nothing, w.fmt, variant, T, w.M, 0, Val(w.K), Val(w.M), Val(16), backend; ndrange)
    return y
end

# Median µs per element of `ws` of `launch(w)` over all of `ws` under one synchronization.
function time_launches(launch, ws, backend)
    ts = map(1:(WARM + SAMPLES)) do _
        KA.synchronize(backend)
        t0 = time_ns()
        foreach(launch, ws)
        KA.synchronize(backend)
        (time_ns() - t0) / 1.0e3 / length(ws)
    end
    return median(ts[(WARM + 1):end])
end

# The ABLATE lines of one shape. Returns the device arrays, which the caller keeps: freeing them before the next
# shape's uploads can zero those uploads (DESIGN.md, "Freed memory and zeroed uploads").
function ablate(name, K, M, isdown, DevArray)
    rng = Xoshiro(K + M)
    fmt = AnviLLM.Q4KFormat()
    wh = q4k_random(rng, M, K)
    ws = [AnviLLM.QWeight(DevArray(wh), fmt, K, M) for _ in 1:COPIES]
    backend = KA.get_backend(ws[1].data)
    x = DevArray(randn(rng, Float32, K * T))
    y = DevArray(zeros(Float32, M * T))
    up = isdown ? DevArray(randn(rng, Float32, K * T)) : nothing
    scratch = isdown ? DevArray(zeros(Int8, AnviLLM.few_scratch_length(ws[1], T, Val(:f16x2)))) : nothing
    pair = isdown ? (up, AnviLLM.silu_glu) : nothing
    full(w) = AnviLLM.matmul_few!(y, w, x, T, Val(:f16x2); pair, scratch)
    # The scratch holds `few_pre_kernel!`'s output after the first `full`.
    y1 = Array(full(ws[1]))
    xs = isdown ? scratch : x
    all(isfinite, y1) && any(!iszero, y1) || error("$name: the product is not finite and nonzero")
    Array(full(ws[end])) == y1 || error("$name: the last weight copy gives another product than the first")
    Array(launch_few!(y, ws[1], xs, Val(:copy))) == y1 || error("$name: cut_unit with the kernel's parts, quants and minimum term differs from few_unit")
    floor_us = sizeof(wh) / (FLOOR_GBPS * 1.0e3)
    line(variant, us) = (@printf("ABLATE %s %s %d %.1f %.1f\n", name, variant, COPIES, us, floor_us); flush(stdout))
    line("full", time_launches(full, ws, backend))
    isdown && line("pre", time_launches(_ -> AnviLLM.few_pre_kernel!(backend, 256)(scratch, x, pair, T * K; ndrange = T * K), ws, backend))
    line("few", time_launches(w -> launch_few!(y, w, xs, Val(:f16x2)), ws, backend))
    for v in CUTS
        line(v, time_launches(w -> launch_few!(y, w, xs, Val(v)), ws, backend))
    end
    return ws, x, y, up, scratch
end

function main(DevArray)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    keep = Any[]
    for (name, K, M, isdown) in SHAPES
        push!(keep, ablate(name, K, M, isdown, DevArray))
    end
    return nothing
end

# The 1-based indices of the words `stream_word` loads for the block at `base`, by the arithmetic of `header_words`
# and `few_qwords`.
stream_indices(base, h) = vcat(base .+ (1:4), (base + 4 + 8j + 2h + o for j in 0:3 for o in (1, 2, 5, 6))...)

# Over every lane of `few_lane`'s grid for M = 200 and K = 19968: `stream_word` is the `xor` of the words at
# `stream_indices`, and those indices cover every word of the weight.
function selfcheck()
    M, K = 200, 19968
    fmt = AnviLLM.Q4KFormat()
    NU = K ÷ AnviLLM.block_elems(fmt)
    w = q4k_random(Xoshiro(1), M, K)
    seen = falses(length(w))
    for g in 1:cld(M, AnviLLM.FEW_ROWS), wave in 0:(AnviLLM.FEW_WAVES - 1), lane in 0:31
        r, h = lane % 16, lane ÷ 16
        row = min((g - 1) * AnviLLM.FEW_ROWS + r, M - 1)
        for u in wave:AnviLLM.FEW_WAVES:(NU - 1)
            base = (row * NU + u) * AnviLLM.block_stride(fmt)
            idx = stream_indices(base, h)
            stream_word(fmt, w, base, h) == reduce(xor, w[idx]) || error("stream_word differs from the words at stream_indices at row $row unit $u half $h")
            seen[idx] .= true
        end
    end
    all(seen) || error("the stream lanes leave $(count(!, seen)) of $(length(w)) weight words unread")
    println("selfcheck passed: the stream lanes read all $(length(w)) words of a $K × $M weight")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "--selfcheck" in ARGS
        selfcheck()
    else
        @eval using AMDGPU
        @eval main(ROCArray)
    end
end
