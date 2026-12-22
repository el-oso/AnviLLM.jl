# Kernel variants for products of a weight with T = 1..16 activation columns, on Muse
# Glimmer 1.5 30B's dense shapes (`K → M`: gate/up 6656 → 19968, down 19968 → 6656, qkv
# 6656 → 8704, o 4096 → 6656, output 6656 → 202048), in Q4_K and IQ3_XXS:
#
#   cols    `matvec_cols!`'s kernel (`mv_cols!`) with its own schedule (T <= COLS_MAX)
#   colsR1  `mv_cols!` with one row per lane, at any T
#   tile    `matmul!`'s tile path as it launches (pack, then `mm_kernel!` with
#           MM_TM × MM_TN = 64 × 128, MM_NTW = 2); `pack` and `mm` timed apart too
#   skinny  the same two kernels with TN = 16, NTW = 1 and TM = 32, 64 or 128 (one 16-token
#           tile per wavefront), parts P = 1 (and P = 2 at TM = 64, T = 16)
#
# Weights are random bytes with finite f16 scales (the time does not depend on the values).
# Each launch reads weights the previous launches did not: the buffer rotates through
# copies totalling at least 256 MB. 2 s of GPU warm-up per shape, then per variant 5 reps of
# NLAUNCH launches timed by `AMDGPU.@elapsed`, median per-launch µs. `floor` is the weight
# bytes at 640 GB/s. `err` is each variant's max |y - y_cols(T)| / max |y_cols(T)| against
# `mv_cols!` at the same T (R = 1 beyond 8), a check that the launch computes the product.
# The last table weighs each variant by Glimmer's launches per call (52 layers: gate and
# up twice, down, qkv and o once; the output head once).
#
#   julia --startup-file=no --project=bench bench/remeasure/cols16_kernels.jl [Q4_K|IQ3_XXS ...]
using AMDGPU, AnviLLM, KernelAbstractions, Random, Statistics, Printf
const A = AnviLLM

const NREP = 5
const SHAPES = ((6656, 19968, 104), (19968, 6656, 52), (6656, 8704, 52), (4096, 6656, 52), (6656, 202048, 1))

function warm(sec = 2)
    a = AMDGPU.rand(Float32, 1 << 26)
    b = similar(a)
    t0 = time()
    while time() - t0 < sec
        b .= a .* 2.0f0 .+ 1.0f0
        AMDGPU.synchronize()
    end
    return
end

function timeit(f, n, nlaunch)
    f(1)
    AMDGPU.synchronize()
    ts = Float64[]
    for _ in 1:NREP
        t = AMDGPU.@elapsed for i in 1:nlaunch
            f(mod1(i, n))
        end
        push!(ts, t / nlaunch)
    end
    return median(ts) * 1.0e6
end

# `M` rows of `K` random values' bytes, with the first two f16 of each block finite (`d`, and
# `dmin` for Q4_K).
function random_weights(rng, fmt, K, M)
    bb = A.block_bytes(fmt)
    raw = rand(rng, UInt8, M * (K ÷ A.block_elems(fmt)) * bb)
    for b in 0:(length(raw) ÷ bb - 1), h in 0:1
        u = reinterpret(UInt16, Float16(0.001 * (0.5 + rand(rng))))
        raw[b * bb + 2h + 1] = u % UInt8
        raw[b * bb + 2h + 2] = (u >> 8) % UInt8
    end
    return collect(reinterpret(A.weight_eltype(fmt), raw))
end

# `matvec_cols!`'s launch with `R` rows per lane and no limit on `T`.
function cols!(y, w, x, fmt, K, M, T, R)
    backend = get_backend(w)
    s = A.cols_schedule(fmt, K, M, T, backend)
    SK = A.split_segments(M, R, 1, s.Lphys, s.L, s.WG, A.cols_split_lanes(fmt))
    nreps = cld(s.L, s.Lphys * SK)
    groups = A.padded_groups(cld(M, s.WG ÷ s.Lphys ÷ SK * R), s.WG)
    A.mv_cols!(backend, s.WG)(y, w, x, fmt, M, 0, Val(K), Val(M), Val(T), Val(s.Lphys), Val(nreps), Val(s.WG), Val(R), Val(SK), backend; ndrange = groups * s.WG)
    return y
end

pack!(xp, x, fmt, K, T, P) = A.mm_pack_kernel!(get_backend(x), 256)(xp, x, nothing, nothing, T, fmt, Val(K), Val(A.mm_packed_length(fmt, K, P)), Val(P); ndrange = T * A.mm_packed_length(fmt, K, P))

function mm!(y, w, xp, fmt, K, M, T, P, TM, TN, NTW)
    backend = get_backend(y)
    WG = A.mm_workgroup(TM, TN, NTW)
    A.mm_kernel!(backend, (WG, 1))(
        y, w, xp, nothing, nothing, fmt, T, T, M, 0, Val(K), Val(M), Val(A.mm_packed_length(fmt, K, P)), Val(P), Val(TM), Val(TN), Val(NTW), backend;
        ndrange = (cld(M, TM) * WG, cld(T, TN)),
    )
    return y
end

# Each variant: (name, T, f(y, w, x, xp)), `xp` the packed activations of the variant's parts.
function variants(fmt, K, M)
    v = Any[]
    for T in (1, 2, 4, 8)
        R = A.cols_schedule(fmt, K, M, T, ROCBackend()).R
        push!(v, ("cols R=$R", T, 1, (y, w, x, xp) -> cols!(y, w, x, fmt, K, M, T, R)))
    end
    for T in (8, 12, 16)
        push!(v, ("colsR1", T, 1, (y, w, x, xp) -> cols!(y, w, x, fmt, K, M, T, 1)))
    end
    for T in (8, 16)
        push!(v, ("tile pack+mm", T, 1, (y, w, x, xp) -> (pack!(xp, x, fmt, K, T, 1); mm!(y, w, xp, fmt, K, M, T, 1, 64, 128, 2))))
        push!(v, ("tile mm", T, 1, (y, w, x, xp) -> mm!(y, w, xp, fmt, K, M, T, 1, 64, 128, 2)))
        push!(v, ("pack P=1", T, 1, (y, w, x, xp) -> pack!(xp, x, fmt, K, T, 1)))
        for TM in (32, 64, 128)
            push!(v, ("skinny TM=$TM P=1 mm", T, 1, (y, w, x, xp) -> mm!(y, w, xp, fmt, K, M, T, 1, TM, 16, 1)))
        end
    end
    push!(v, ("pack P=2", 16, 2, (y, w, x, xp) -> pack!(xp, x, fmt, K, 16, 2)))
    push!(v, ("skinny TM=64 P=2 mm", 16, 2, (y, w, x, xp) -> mm!(y, w, xp, fmt, K, M, 16, 2, 64, 16, 1)))
    return v
end

function run_shape(dtype, K, M, results)
    rng = MersenneTwister(7)
    fmt = quant_format(dtype)
    wh = random_weights(rng, fmt, K, M)
    bytes = sizeof(wh)
    floor_us = bytes / 640.0e9 * 1.0e6
    ncopy = cld(256 << 20, bytes)
    ws = [ROCArray(wh) for _ in 1:ncopy]
    Tmax = 16
    x = ROCArray(randn(rng, Float32, K * Tmax))
    y = AMDGPU.zeros(Float32, M * Tmax)
    xps = Dict(P => AMDGPU.zeros(Float16, A.matmul_scratch_length(fmt, K, Tmax; parts = P)) for P in (1, 2))
    # Reference: `mv_cols!` with its own rows per lane through T = 8, one row beyond.
    refs = Dict{Int, Vector{Float32}}()
    ref(T) = get!(refs, T) do
        R = T <= A.COLS_MAX ? A.cols_schedule(fmt, K, M, T, ROCBackend()).R : 1
        yr = AMDGPU.zeros(Float32, M * T)
        cols!(yr, ws[1], view(x, 1:(K * T)), fmt, K, M, T, R)
        Array(yr)
    end
    nlaunch = max(10, round(Int, 0.05 / (floor_us * 1.0e-6)))
    @printf("---- %s K=%d M=%d: %.1f MiB, floor %.1f µs, %d copies, %d launches per rep\n", dtype, K, M, bytes / 2^20, floor_us, ncopy, nlaunch)
    flush(stdout)
    warm()
    for (name, T, P, f) in variants(fmt, K, M)
        xv = view(x, 1:(K * T))
        xp = xps[P]
        # A pack-free mm variant reads the activations its pack would have written.
        occursin("mm", name) && !occursin("pack", name) && pack!(xp, xv, fmt, K, T, P)
        fill!(y, NaN32)
        f(y, ws[1], xv, xp)
        AMDGPU.synchronize()
        err = if occursin("pack", name) && !occursin("mm", name)
            NaN
        else
            yr = ref(T)
            maximum(abs.(Array(view(y, 1:(M * T))) .- yr)) / maximum(abs, yr)
        end
        t = timeit(i -> f(y, ws[i], xv, xp), ncopy, nlaunch)
        @printf("  %-22s T=%2d  %9.1f µs  %5.2fx floor  err %.1e\n", name, T, t, t / floor_us, err)
        flush(stdout)
        results[(dtype, K, M, name, T)] = t
    end
    foreach(AMDGPU.unsafe_free!, ws)
    AMDGPU.unsafe_free!(x); AMDGPU.unsafe_free!(y); foreach(AMDGPU.unsafe_free!, values(xps))
    return floor_us
end

function main(dtypes)
    println(AMDGPU.device(), "  pathof(AnviLLM) = ", pathof(AnviLLM), "  COLS_MAX = ", A.COLS_MAX)
    for dtype in dtypes
        results = Dict{Any, Float64}()
        floors = Dict{Any, Float64}()
        for (K, M, _) in SHAPES
            floors[(K, M)] = run_shape(dtype, K, M, results)
            GC.gc(); AMDGPU.synchronize()
        end
        println("==== $dtype: products per Glimmer call (52 layers + output head), ms")
        @printf("  %-22s T  %9s  %s\n", "floor", "", round(sum(n * floors[(K, M)] for (K, M, n) in SHAPES) / 1000; digits = 2))
        for (name, T) in sort!(unique((k[4], k[5]) for k in keys(results)); by = last)
            all(haskey(results, (dtype, K, M, name, T)) for (K, M, _) in SHAPES) || continue
            ms = sum(n * results[(dtype, K, M, name, T)] for (K, M, n) in SHAPES) / 1000
            @printf("  %-22s T=%2d  %8.2f\n", name, T, ms)
        end
        flush(stdout)
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main(isempty(ARGS) ? (:Q4_K, :IQ3_XXS) : Symbol.(ARGS))
