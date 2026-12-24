# Where the time of `few_kernel!` goes, on synthetic Q4_K weights of Muse Glimmer 1.5's feed-forward shapes: the
# kernel against cut-down kernels that keep its grid, workgroups and unit loop.
#
#   TS=3,8,16 julia -t 4 --project=AnviLLMServer bench/dflash/few_ablate.jl
#   julia --project=AnviLLMServer bench/dflash/few_ablate.jl --selfcheck     (host only)
#
# `TS` (default `16`) lists the column counts. One line per (shape, column count, variant):
#
#   ABLATE shape T variant copies µs_per_launch floor_µs
#
# Variants:
# - `full`: `matmul_few!(…, Val(:f16x2))`, the pass that stores the activations (`few_pre!`) and `few_kernel!`. For
#   down it takes the pair `(up, silu_glu)`.
# - `pre`: `few_pre!` alone.
# - `step`, `hoist`: `few_kernel!` alone on the scratch `few_pre!` wrote, with each order of the activation loads
#   (`AnviLLM.few_loads`). `matmul_few!` takes `hoist` with a pair and `step` without.
# - `stream`: each lane loads the words `few_head` and `few_qwords` load and folds them with `xor` into its first
#   sum. No activations, no tile multiply.
# - `stream_x`: `stream`, and the lane's loads of activation parts and sub-block sums folded in too.
# - `int8_full`: `matmul_few!(…, Val(:int8))`, the pass `few_quant_kernel!` and `few_kernel!`; `int8_pre` is that
#   pass alone and `int8` the kernel alone on the scratch it wrote. Its product is checked against the Float64
#   product with `Val(:int8)`'s derived bound (test/few_ref.jl, `q8_check`).
#
# `stream` and `stream_x` are methods of `AnviLLM.few_lane_unit`, so `few_kernel!` itself runs them. One sample is one
# launch on each of `COPIES` distinct copies of the weight, back to back under one device synchronization, divided by
# `COPIES`: no launch finds its weights in the 64 MB last-level cache, as in the model. `µs_per_launch` is the median
# of `SAMPLES` samples after `WARM`; `floor_µs` is the weight bytes at 640 GB/s. Shapes are K × M.
using AnviLLM, LinearAlgebra, Printf, Random, Statistics
using AnviLLM: KernelAbstractions as KA
using AnviLLM: few_qwords, few_fold, few_planes, few_sums8, few_zero_planes
# `q4k_random`, `q4k_decode` and `few_bound`.
include(joinpath(pkgdir(AnviLLM), "test", "few_ref.jl"))

const TS = parse.(Int, split(get(ENV, "TS", "16"), ","))
const COPIES = 52
const WARM = 3
const SAMPLES = 20
const FLOOR_GBPS = 640.0
const SHAPES = (("ffn-in", 6656, 19968, false), ("down", 19968, 6656, true), ("o", 4096, 6656, false))
const CUTS = (:stream, :stream_x)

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

@inline bits(v::NTuple{8, Float16}) = xor(map(t -> UInt32(reinterpret(UInt16, t)), v)...)
@inline bits(v::NTuple{8, Float32}) = xor(map(bits, v)...)

# `k` and the loads of `few_unit` for unit `u` of a lane of column `r` and half `h`: the parts of its 16 values of
# each sub-block when `has`, and the sums of its 8 columns.
@inline function stream_x_word(k, fmt, xs, u, r, h, has, T, K)
    xo = r * K + u * AnviLLM.block_elems(fmt)
    k = few_fold(k, Val(8)) do k, s
        @inline
        a0 = has ? few_planes(xs, xo + 32s + 8h) : few_zero_planes()
        a1 = has ? few_planes(xs, xo + 32s + 16 + 8h) : few_zero_planes()
        xor(k, bits(a0[1]), bits(a0[2]), bits(a1[1]), bits(a1[2]))
    end
    return few_fold((k, v) -> xor(k, bits(few_sums8(xs, T, K, min(8h + v, T - 1), u))), k, Val(8))
end

@inline AnviLLM.few_lane_unit(::Val{:stream}, acc, fmt, w, xs, pair, base, u, r, h, has, T, k::Val, loads::Val, backend) =
    put(acc, stream_word(fmt, w, base, h))
@inline AnviLLM.few_lane_unit(::Val{:stream_x}, acc, fmt, w, xs, pair, base, u, r, h, has, T, ::Val{K}, loads::Val, backend) where {K} =
    put(acc, stream_x_word(stream_word(fmt, w, base, h), fmt, xs, u, r, h, has, T, K))

# Throws unless the `Val(:int8)` product `y` (`M × T`) of the weight words `wh` with the activations `a` (`K × T`) is
# within `Val(:int8)`'s derived bound of the Float64 product on 512 rows (the first and last 16 and 480 drawn from
# `rng`), with some output at 1% of its bound or more; returns the largest ratio.
function q8_check(name, y, wh, a, rng)
    K, M = size(a, 1), size(y, 1)
    rows = sort!(unique!(vcat(1:16, (M - 15):M, rand(rng, 1:M, 480))))
    y64, bound = few_bound(Val(:int8), q4k_decode(wh, rows, K), a)
    ratio = maximum(abs.(y[rows, :] .- y64) ./ bound)
    0.01 <= ratio <= 1 || error("$name: int8 is at $ratio of its bound of the Float64 product")
    return ratio
end

# `few_kernel!` on `w` and the scratch `xs` of `T` columns with `variant` and the load order `loads`, launched as
# `matmul_few!` launches it.
function launch_few!(y, w, xs, T, variant::Val, loads::Val)
    backend = KA.get_backend(y)
    ndrange = cld(w.M, AnviLLM.FEW_ROWS) * AnviLLM.FEW_WG
    H = T <= 8 ? 8 : 16
    AnviLLM.few_kernel!(backend, AnviLLM.FEW_WG)(y, w.data, xs, nothing, w.fmt, variant, T, w.M, 0, Val(w.K), Val(w.M), Val(H), loads, backend; ndrange)
    return y
end

# The ABLATE lines of one shape at each column count of `TS`. Returns the device arrays, which the caller keeps:
# freeing them before the next shape's uploads can zero those uploads (DESIGN.md, "Freed memory and zeroed uploads").
function ablate(name, K, M, isdown, DevArray)
    rng = Xoshiro(K + M)
    fmt = AnviLLM.Q4KFormat()
    wh = q4k_random(rng, M, K)
    ws = [AnviLLM.QWeight(DevArray(wh), fmt, K, M) for _ in 1:COPIES]
    backend = KA.get_backend(ws[1].data)
    keep = Any[ws]
    floor_us = sizeof(wh) / (FLOOR_GBPS * 1.0e3)
    for T in TS
        x = DevArray(randn(rng, Float32, K * T))
        y = DevArray(zeros(Float32, M * T))
        up = isdown ? DevArray(randn(rng, Float32, K * T)) : nothing
        scratch = DevArray(zeros(Int8, AnviLLM.few_scratch_length(ws[1], T, Val(:f16x2))))
        s8 = DevArray(zeros(Int8, AnviLLM.few_scratch_length(ws[1], T, Val(:int8))))
        push!(keep, (x, y, up, scratch, s8))
        pair = isdown ? (up, AnviLLM.silu_glu) : nothing
        full(w) = AnviLLM.matmul_few!(y, w, x, T, Val(:f16x2); pair, scratch)
        # The scratch holds `few_pre!`'s output after the first `full`.
        y1 = Array(full(ws[1]))
        all(isfinite, y1) && any(!iszero, y1) || error("$name T = $T: the product is not finite and nonzero")
        Array(full(ws[end])) == y1 || error("$name T = $T: the last weight copy gives another product than the first")
        for loads in (Val(:step), Val(:hoist))
            Array(launch_few!(y, ws[1], scratch, T, Val(:f16x2), loads)) == y1 || error("$name T = $T: $loads gives another product than matmul_few!")
        end
        line(variant, us) = (@printf("ABLATE %s %d %s %d %.1f %.1f\n", name, T, variant, COPIES, us, floor_us); flush(stdout))
        line("full", time_launches(full, ws, backend))
        line("pre", time_launches(_ -> AnviLLM.few_pre!(scratch, x, pair, T, K), ws, backend))
        line("step", time_launches(w -> launch_few!(y, w, scratch, T, Val(:f16x2), Val(:step)), ws, backend))
        line("hoist", time_launches(w -> launch_few!(y, w, scratch, T, Val(:f16x2), Val(:hoist)), ws, backend))
        for v in CUTS
            line(v, time_launches(w -> launch_few!(y, w, scratch, T, Val(v), Val(:step)), ws, backend))
        end
        full8(w) = AnviLLM.matmul_few!(y, w, x, T, Val(:int8); pair, scratch = s8)
        # The scratch holds `few_quant_kernel!`'s output after the first `full8`.
        y8 = reshape(Array(full8(ws[1])), M, T)
        a = reshape(isdown ? Array(AnviLLM.silu_glu.(x, up)) : Array(x), K, T)
        @printf("Q8CHECK %s %d max err/bound %.3f\n", name, T, q8_check(name, y8, wh, a, rng))
        Array(launch_few!(y, ws[end], s8, T, Val(:int8), Val(:step))) == vec(y8) || error("$name T = $T: int8 on the last weight copy gives another product than matmul_few! on the first")
        line("int8_full", time_launches(full8, ws, backend))
        line("int8_pre", time_launches(_ -> AnviLLM.few_quant_kernel!(backend, AnviLLM.FEW_PRE_WG)(s8, x, pair, T, Val(K); ndrange = K ÷ 256 * 8 * T), ws, backend))
        line("int8", time_launches(w -> launch_few!(y, w, s8, T, Val(:int8), Val(:step)), ws, backend))
    end
    return keep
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
    if ARGS == ["--selfcheck"]
        selfcheck()
    elseif isempty(ARGS)
        @eval using AMDGPU
        @eval main(ROCArray)
    else
        error("unknown arguments $ARGS: use --selfcheck or none")
    end
end
