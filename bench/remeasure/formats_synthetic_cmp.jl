# Timing of `matvec_gather!` for every format on one dense shape, against the DRAM
# streaming floor (weight bytes per launch at 640 GB/s). Weights are random bytes with the
# f16 scales made finite (the time does not depend on the values); the shape defaults to
# Qwen3.8-27B's `ffn_gate` (K 5120, M 17408) and its transpose, `ffn_down`.
#
# cold = every launch reads weights the previous launches did not (the buffer rotates
# through copies totalling at least 256 MB); hot = one fixed buffer. Protocol as `cmp.jl`:
# 3 s of GPU warm-up before every timed block, 5 reps x 2000 launches timed by
# `AMDGPU.@elapsed`, median per-launch time.
#
#   julia --startup-file=no --project=bench bench/remeasure/formats_synthetic_cmp.jl [K M]
using AMDGPU, AnviLLM, GGUFForge, Random, Statistics

const NREP = 5
const NLAUNCH = 2000
const FORMATS = (
    :Q4_K, :Q4_0, :Q8_0, :Q5_K, :Q6_K, :Float16, :Q4_1, :Q5_0, :Q5_1, :Q2_K, :Q3_K,
    :IQ4_NL, :IQ4_XS, :MXFP4, :TQ1_0, :TQ2_0, :IQ2_XXS, :IQ2_XS, :IQ2_S, :IQ3_XXS, :IQ3_S, :IQ1_S, :IQ1_M,
)

function warm(sec = 3)
    a = AMDGPU.rand(Float32, 1 << 26)
    b = similar(a)
    t0 = time()
    while time() - t0 < sec
        b .= a .* 2.0f0 .+ 1.0f0
        AMDGPU.synchronize()
    end
    return
end

function timeit(f, n)
    ts = Float64[]
    for _ in 1:NREP
        t = AMDGPU.@elapsed for i in 1:NLAUNCH
            f(mod1(i, n))
        end
        push!(ts, t / NLAUNCH)
    end
    return median(ts) * 1.0e6
end

# Random weights of `M` rows of `K` values, with finite f16 scales.
function random_weights(rng, dtype, K, M)
    fmt = quant_format(dtype)
    t = getfield(GGUFForge, Symbol("GGML_TYPE_", dtype === :Float16 ? "F16" : dtype))
    if dtype in (:IQ2_XXS, :IQ2_XS, :IQ1_S)
        # ggml cannot quantize these without an importance matrix: random bytes, with a
        # finite `d` (the first two bytes of each block).
        bb = block_bytes(fmt)
        raw = rand(rng, UInt8, M * (K ÷ block_elems(fmt)) * bb)
        for b in 0:(length(raw) ÷ bb - 1)
            h = reinterpret(UInt16, Float16(0.5 + 0.5 * rand(rng)))
            raw[b * bb + 1] = h % UInt8
            raw[b * bb + 2] = (h >> 8) % UInt8
        end
    else
        raw = AnviLLM.ggml_quantize(t, randn(rng, Float32, K, M))
    end
    return collect(reinterpret(AnviLLM.weight_eltype(fmt), raw)), fmt
end

function run_case(dtype, K, M)
    rng = MersenneTwister(7)
    wh, fmt = random_weights(rng, dtype, K, M)
    bytes = sizeof(wh)
    floor_us = bytes / 640.0e9 * 1.0e6
    x = ROCArray(randn(rng, Float32, K))
    y = AMDGPU.zeros(Float32, M)
    ncopy = cld(256 << 20, bytes)
    ws = [ROCArray(wh) for _ in 1:ncopy]
    ids = ROCArray(Int32[0])
    cold = i -> matvec_gather!(fmt, y, ws[i], x, ids, K, M, 0)
    hot = _ -> matvec_gather!(fmt, y, ws[1], x, ids, K, M, 0)
    cold(1); hot(1); AMDGPU.synchronize()
    warm(); tc = timeit(cold, ncopy)
    warm(); th = timeit(hot, 1)
    println(
        rpad("$dtype (K=$K M=$M, $(round(bytes / 2^20; digits = 1)) MiB)", 44),
        "  cold ", lpad(round(tc; digits = 2), 7), "  hot ", lpad(round(th; digits = 2), 7),
        "  floor ", lpad(round(floor_us; digits = 2), 6), " us  cold GB/s ", lpad(round(bytes / tc / 1.0e3; digits = 0), 4),
    )
    flush(stdout)
    foreach(w -> AMDGPU.unsafe_free!(w), ws)
    return nothing
end

function main()
    K = parse(Int, get(ARGS, 1, "5120"))
    M = parse(Int, get(ARGS, 2, "17408"))
    println(AMDGPU.device(), "  protocol: NREP=$NREP NLAUNCH=$NLAUNCH, 3 s warm-up per block")
    for (k, m) in ((K, M), (M, K)), dtype in FORMATS
        run_case(dtype, k, m)
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
