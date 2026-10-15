# Compile latency of AnviLLM's launch wrappers as shipped: wall time of the first call at a
# shape never seen in this process (GPU kernel compilation for that `Val` specialization),
# of a repeat call at the same shape, and of a call that changes only a runtime argument
# (the slot count, `length(ids)`), which must not recompile. Synthetic weights: compile
# time does not depend on the data.
#
#   julia --startup-file=no --project=bench bench/remeasure/compile_latency.jl | tee results/.../compile_latency.log
t_start = time()
using AMDGPU, AnviLLM, KernelAbstractions, Random
println("package load (AMDGPU + AnviLLM + extension): ", round(time() - t_start, digits = 2), " s")

const NE = 2
rng = MersenneTwister(1)

function q4k_bufs(K, M, xstride, nu)
    w = ROCArray(rand(rng, UInt32, NE * M * (K ÷ 256) * 36))
    x = ROCArray(randn(rng, Float32, iszero(xstride) ? K : xstride * nu))
    ids = ROCArray(Int32.(rand(rng, 0:(NE - 1), nu)))
    y = AMDGPU.zeros(Float32, M * nu)
    return w, x, ids, y
end
function q6k_bufs(K, M, xstride, nu)
    w = ROCArray(rand(rng, UInt8, NE * M * (K ÷ 256) * AnviLLM.block_bytes(AnviLLM.Q6KFormat())))
    x = ROCArray(randn(rng, Float32, iszero(xstride) ? K : xstride * nu))
    ids = ROCArray(Int32.(rand(rng, 0:(NE - 1), nu)))
    y = AMDGPU.zeros(Float32, M * nu)
    return w, x, ids, y
end

timed(f) = (t = @elapsed (f(); AMDGPU.synchronize()); t)
fmt(t) = t >= 0.1 ? string(round(t, digits = 3), " s") : string(round(t * 1.0e3, digits = 2), " ms")

# (K, M, xstride): Ornith up/gate, Ornith down, QwenPi dense gate (K=5120 non-power-of-two
# superblock count), and an unrelated non-power-of-two M.
const SHAPES = ((2048, 512, 0), (512, 2048, 512), (5120, 17408, 0), (1536, 100, 0))

println("\nEach row: first call at a new (K, M, xstride) shape | repeat call, same shape | same shape, nu 8 -> 4 (runtime argument)")
for (name, bufs, launch) in (
        ("matvec_gather! Q4_K (matvec)", q4k_bufs, (w, x, ids, y, K, M, xs) -> AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, x, ids, K, M, xs)),
        ("matvec_gather! Q6_K (matvec)", q6k_bufs, (w, x, ids, y, K, M, xs) -> AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), y, w, x, ids, K, M, xs)),
        ("matvec_gather2! Q4_K (gate+up fused)", q4k_bufs, (w, x, ids, y, K, M, xs) -> AnviLLM.matvec_gather2!(AnviLLM.Q4KFormat(), y, similar(y), w, w, x, ids, K, M, xs)),
        ("matvec_gather_routed! Q4_K (routed + reduce)", q4k_bufs, (w, x, ids, y, K, M, xs) -> AnviLLM.matvec_gather_routed!(AnviLLM.Q4KFormat(), y, similar(y, M), w, x, ids, ROCArray(ones(Float32, length(ids))), K, M, xs)),
        ("matvec_gather_routed! Q6_K (routed + reduce)", q6k_bufs, (w, x, ids, y, K, M, xs) -> AnviLLM.matvec_gather_routed!(AnviLLM.Q6KFormat(), y, similar(y, M), w, x, ids, ROCArray(ones(Float32, length(ids))), K, M, xs)),
    )
    println("\n", name)
    for (K, M, xs) in SHAPES
        w, x, ids, y = bufs(K, M, xs, 8)
        t1 = timed(() -> launch(w, x, ids, y, K, M, xs))
        t2 = timed(() -> launch(w, x, ids, y, K, M, xs))
        w4, x4, ids4, y4 = bufs(K, M, xs, 4)
        t3 = timed(() -> launch(w4, x4, ids4, y4, K, M, xs))
        println("  K=$K M=$M xstride=$xs: first ", fmt(t1), " | repeat ", fmt(t2), " | nu=4 ", fmt(t3))
        flush(stdout)
    end
end
# Steady-state host allocation per launch (bytes), after the shape is compiled: what the
# StrictMode `@noalloc` heuristic warning on `matvec_gather!` corresponds to in practice.
println("\nSteady-state host allocation per call (bytes), Ornith up/gate shape, nu=8:")
let (K, M, xs) = (2048, 512, 0)
    w, x, ids, y = q4k_bufs(K, M, xs, 8)
    w6, x6, ids6, y6 = q6k_bufs(512, 2048, 512, 8)
    y2 = similar(y); yout = similar(y, M); rw = ROCArray(ones(Float32, 8))
    yout6 = similar(y6, 2048)
    for (name, f) in (
            ("matvec_gather! Q4_K", () -> AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y, w, x, ids, K, M, xs)),
            ("matvec_gather2! Q4_K", () -> AnviLLM.matvec_gather2!(AnviLLM.Q4KFormat(), y, y2, w, w, x, ids, K, M, xs)),
            ("matvec_gather_routed! Q4_K", () -> AnviLLM.matvec_gather_routed!(AnviLLM.Q4KFormat(), y, yout, w, x, ids, rw, K, M, xs)),
            ("matvec_gather! Q6_K", () -> AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), y6, w6, x6, ids6, 512, 2048, 512)),
            ("matvec_gather_routed! Q6_K", () -> AnviLLM.matvec_gather_routed!(AnviLLM.Q6KFormat(), y6, yout6, w6, x6, ids6, rw, 512, 2048, 512)),
            ("check_matvec_args (host checks only)", () -> AnviLLM.check_matvec_args(K, M, xs, 8, length(w) * 4, 144, 256, length(x), length(y))),
        )
        f(); f(); AMDGPU.synchronize()
        a = [(@allocated f()) for _ in 1:5]
        AMDGPU.synchronize()
        println("  ", rpad(name, 40), " allocated per call: ", a, " bytes")
    end
end
println("\ntotal wall time: ", round(time() - t_start, digits = 1), " s")
