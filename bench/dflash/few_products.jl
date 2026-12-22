# `matmul_few!`'s two variants on every weight product of a DFlash cycle on Muse Glimmer 1.5 and its drafter
# (drafter_products.jl's list), at the column counts of verify and drafting:
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/few_products.jl TARGET DRAFTER
#
# First, for the first Q4_K weight at T = 4, each variant's compiled kernels: the counts of the int8 and Float16 tile
# multiply instructions, and the ScratchSize, NumVgprs and Occupancy lines (`ISA variant ...`). Then one line per
# (shape, T, variant):
#
#   FEW set name fmt K M T variant µs bytes floor_µs ratio max_err max_err/bound
#
# `µs` is the median of 50 calls after 5 warm ones, each between two device synchronizations; `floor_µs` is the
# weight bytes at 640 GB/s and `ratio` is `µs / floor_µs`. The error is against the Float64 product of the exactly
# dequantized weights on 64 sampled rows (all rows when there are fewer), with the variant's bound from
# test/few_ref.jl. The down product takes `pair = (up, silu_glu)`, as the drafter calls it; its reference
# activations are `silu_glu.(gate, up)` as a device broadcast computes them. A shape whose format or backend has no
# few-column kernel prints `UNAVAILABLE` and the reason. Activations are `randn`; the times do not depend on the
# values.
using AnviLLM, Printf, LinearAlgebra, Random
include(joinpath(@__DIR__, "..", "..", "test", "few_ref.jl"))

const FEW_T = (3, 4, 8, 16)
const FEW_VARIANTS = (Val(:int8), Val(:f16x2))
const FEW_SAMPLE = 64

# The weight bytes and decoded rows of up to `FEW_SAMPLE` rows of `w`, chosen with `rng`.
function sample_rows(w, rng)
    NU = w.K ÷ 256
    rows = w.M <= FEW_SAMPLE ? collect(1:w.M) : sort(randperm(rng, w.M)[1:FEW_SAMPLE])
    words = reduce(vcat, (Array(view(w.data, ((r - 1) * NU * 36 + 1):(r * NU * 36))) for r in rows))
    return rows, q4k_decode(words, eachindex(rows), w.K)
end

# Each variant's timing and error at each `T` for one product; `time_us(f, backend)` times a call.
function few_product(set, name, w, DevArray, time_us; floor_gbps = 640.0)
    (; fmt, K, M) = w
    backend = AnviLLM.KernelAbstractions.get_backend(w.data)
    Tmax = maximum(FEW_T)
    x = DevArray(randn(Float32, K * Tmax))
    y = DevArray(zeros(Float32, M * Tmax))
    isdown = name == "down"
    up = isdown ? DevArray(randn(Float32, K * Tmax)) : nothing
    pair = isdown ? (up, AnviLLM.silu_glu) : nothing
    bytes = sizeof(w.data)
    floor_us = bytes / (floor_gbps * 1.0e3)
    prefix(T, v) = "FEW $set $name $(nameof(typeof(fmt))) $K $M $T $(typeof(v).parameters[1])"
    if !AnviLLM.has_few(backend, fmt)
        for T in FEW_T, v in FEW_VARIANTS
            try
                AnviLLM.matmul_few!(y, w, x, T, v; pair, scratch = v === Val(:int8) ? DevArray(zeros(Int8, AnviLLM.few_scratch_length(w, T, v))) : nothing)
                error("matmul_few! ran where has_few is false")
            catch e
                e isa ArgumentError || rethrow()
                println(prefix(T, v), " UNAVAILABLE ", e.msg)
            end
        end
        flush(stdout)
        return nothing
    end
    rows, dec = sample_rows(w, Xoshiro(K + M))
    xa = Array(isdown ? AnviLLM.silu_glu.(x, up) : x)
    refs = Dict(v => few_bound(v, dec, reshape(xa, K, Tmax)) for v in FEW_VARIANTS)
    for T in FEW_T, v in FEW_VARIANTS
        scratch = v === Val(:int8) ? DevArray(zeros(Int8, AnviLLM.few_scratch_length(w, T, v))) : nothing
        xt, yt = view(x, 1:(K * T)), view(y, 1:(M * T))
        p = isdown ? (view(up, 1:(K * T)), AnviLLM.silu_glu) : nothing
        call() = AnviLLM.matmul_few!(yt, w, xt, T, v; pair = p, scratch)
        us = time_us(call, backend)
        call()
        yh = reshape(Array(yt), M, T)[rows, :]
        y64, bound = refs[v]
        err = abs.(yh .- y64[:, 1:T])
        @printf(
            "%s %.1f %d %.1f %.2f %.3g %.3g\n", prefix(T, v), us, bytes, floor_us, us / floor_us,
            maximum(err), maximum(err ./ bound[:, 1:T]),
        )
        flush(stdout)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    include(joinpath(@__DIR__, "drafter_products.jl"))
    # Defined once AMDGPU is loaded, for its macro.
    @eval function few_isa(w, DevArray)
        K, M, T = w.K, w.M, 4
        x, y = DevArray(randn(Float32, K * T)), DevArray(zeros(Float32, M * T))
        for v in FEW_VARIANTS
            scratch = v === Val(:int8) ? DevArray(zeros(Int8, AnviLLM.few_scratch_length(w, T, v))) : nothing
            io = IOBuffer()
            AMDGPU.@device_code_gcn io = io AnviLLM.matmul_few!(y, w, x, T, v; scratch)
            asm = String(take!(io))
            tag = "ISA variant $(typeof(v).parameters[1]):"
            println(tag, " v_wmma_i32_16x16x16_iu8 x", count("v_wmma_i32_16x16x16_iu8", asm), ", v_wmma_f32_16x16x16_f16 x", count("v_wmma_f32_16x16x16_f16", asm), ", s_swappc x", count("s_swappc", asm))
            for l in eachline(IOBuffer(asm))
                occursin(r"^\s*;\s*(ScratchSize|NumVgprs|Occupancy):", l) && println(tag, " ", strip(l))
            end
            flush(stdout)
        end
        return nothing
    end
    function few_main(target, drafter)
        println("pathof(AnviLLM) = ", pathof(AnviLLM))
        f, m = load_target(target, 64)
        head = load_dflash(read_gguf(drafter), ROCArray, m)
        AMDGPU.synchronize()
        report("after loading the drafter")
        products = product_list(f, m, head, ROCArray)
        q4k = findfirst(p -> p[3].fmt isa AnviLLM.Q4KFormat, products)
        isnothing(q4k) || few_isa(products[q4k][3], ROCArray)
        for (set, name, w) in products
            few_product(set, name, w, ROCArray, time_us)
        end
        return nothing
    end
    Base.invokelatest(few_main, ARGS[1], ARGS[2])
end
