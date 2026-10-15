# Isolates where the Q4_K down routed+reduce hot-case regression (12.86us pre-KA -> 17.98us
# current) actually lives: the matvec-with-routing-weight step alone, the reduce step alone,
# or the combination, on the current (post-fix) AnviLLM only. Same protocol as cmp.jl.
#
#   julia --startup-file=no --project=bench bench/remeasure/rw_regression_probe.jl

using AMDGPU, AnviLLM, GGUFForge, Random, Statistics
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)
include(joinpath(@__DIR__, "preka.jl"))
using .PreKA

const ORNITH = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf"
const NREP = 5
const NLAUNCH = 4000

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

function timeit(f)
    ts = Float64[]
    for _ in 1:NREP
        t = AMDGPU.@elapsed for _ in 1:NLAUNCH
            f()
        end
        push!(ts, t / NLAUNCH)
    end
    return median(ts) * 1.0e6, ts .* 1.0e6
end

println("# rw_regression_probe.jl  (hot case only, fixed id set)")
println(AMDGPU.device())

f = read_gguf(ORNITH)
wh, _, K, M = load_expert_weights(f, "blk.5.ffn_down_exps.weight")
w = ROCArray(wh)
rng = MersenneTwister(99)
idsh = Int32[3, 40, 130, 250]
nu = length(idsh)
ids = ROCArray(idsh)
x = ROCArray(randn(rng, Float32, K))
rw = ROCArray(rand(rng, Float32, nu))
ystage = AMDGPU.zeros(Float32, M * nu)
yout = AMDGPU.zeros(Float32, M)
y_plain = AMDGPU.zeros(Float32, M * nu)

println("shape K=$K M=$M nu=$nu")

warm()
t_mv, reps_mv = timeit(() -> AnviLLM.matvec_gather!(AnviLLM.Q4KFormat(), y_plain, w, x, ids, K, M, 0))
println("plain matvec (matvec_gather! Q4_K):            $(round(t_mv, digits = 2)) us/launch  $(round.(reps_mv, digits = 2))")

warm()
t_rw_only, reps_rw_only = timeit() do
    AnviLLM.matvec_gather_routed!(AnviLLM.Q4KFormat(), ystage, yout, w, x, ids, rw, K, M, 0)
end
println("full routed+reduce (matvec_gather_routed! Q4_K):   $(round(t_rw_only, digits = 2)) us/launch  $(round.(reps_rw_only, digits = 2))")

# Matvec-with-rw step alone and reduce step alone, same single-@elapsed-around-the-whole-loop
# style as `timeit`'s other callers above (no per-iteration sync, so these are comparable to
# the plain-matvec and full-combo numbers rather than inflated by forced round trips).
L = 4 * (K ÷ 256)
backend = AnviLLM.KernelAbstractions.get_backend(w)
Lphys, nreps = AnviLLM.tiling(L, backend)
WG = AnviLLM.workgroup(AnviLLM.Q4KFormat())
rows_per_wg = WG ÷ Lphys
gx = cld(M, rows_per_wg)
kern_rw = AnviLLM.q4k_mv_id_rw!(backend, (WG, 1))

warm()
t_mv_rw, reps_mv_rw = timeit() do
    kern_rw(ystage, w, x, ids, rw, Val(K), Val(M), Val(0), Val(Lphys), Val(nreps), Val(WG), backend; ndrange = (gx * WG, nu))
end
println("matvec-with-rw step alone:         $(round(t_mv_rw, digits = 2)) us/launch  $(round.(reps_mv_rw, digits = 2))")

kern_reduce = AnviLLM.reduce_experts_kernel!(backend, 256)
warm()
t_reduce, reps_reduce = timeit() do
    kern_reduce(yout, ystage, Val(M), nu; ndrange = M)
end
println("reduce step alone:                 $(round(t_reduce, digits = 2)) us/launch  $(round.(reps_reduce, digits = 2))")

println()
println("sum of parts (mv-rw alone + reduce alone, each already synced) = $(round(t_mv_rw + t_reduce, digits = 2)) us")
println("measured combo (matvec_gather_routed! Q4_K, single AMDGPU.@elapsed around both) = $(round(t_rw_only, digits = 2)) us")

# Is the reduce step's cost from the deliberate NU-as-runtime-arg choice (made earlier this
# project to avoid a ~150ms recompile stall on a new batch size), rather than anything from
# today's Q4_K/Q6_K edits? Compare against a Val(NU)-specialized version of the same kernel,
# unrolling the same loop at compile time, at this exact small M.
using KernelAbstractions: @kernel, @index
@kernel function reduce_experts_kernel_val!(yout, ystage, ::Val{Mv}, ::Val{NUv}) where {Mv, NUv}
    M = Mv
    gidx = @index(Global, Linear)
    r = gidx - 1
    if r < M
        acc = 0.0f0
        for s in 0:(NUv - 1)
            acc += ystage[s * M + r + 1]
        end
        yout[r + 1] = acc
    end
end
kern_reduce_val = reduce_experts_kernel_val!(backend, 256)
warm()
t_reduce_val, reps_reduce_val = timeit() do
    kern_reduce_val(yout, ystage, Val(M), Val(nu); ndrange = M)
end
println("reduce step, Val(NU) specialized:  $(round(t_reduce_val, digits = 2)) us/launch  $(round.(reps_reduce_val, digits = 2))")

# Same split, but for the preserved pre-KA (`@roc`) implementation, for a true apples-to-apples
# comparison against the KA split above.
ystage_p = AMDGPU.zeros(Float32, M * nu)
yout_p = AMDGPU.zeros(Float32, M)
L_p = 4 * (K ÷ 256)
Lphys_p, nreps_p = PreKA.tiling(L_p)
rows_per_wg_p = 256 ÷ Lphys_p
gx_p = cld(M, rows_per_wg_p)

warm()
t_preka_combo, reps_preka_combo = timeit() do
    PreKA.launch_rw!(ystage_p, yout_p, w, x, ids, rw, K, M, 0)
end
println("pre-KA full routed+reduce:         $(round(t_preka_combo, digits = 2)) us/launch  $(round.(reps_preka_combo, digits = 2))")

warm()
t_preka_mv, reps_preka_mv = timeit() do
    AMDGPU.@roc groupsize = 256 gridsize = (gx_p, nu) PreKA.q4k_mv_id_rw!(
        ystage_p, w, x, ids, rw, Val(K), Val(M), Val(0), Val(Lphys_p), Val(nreps_p)
    )
end
println("pre-KA matvec-with-rw alone:       $(round(t_preka_mv, digits = 2)) us/launch  $(round.(reps_preka_mv, digits = 2))")

warm()
t_preka_reduce, reps_preka_reduce = timeit() do
    AMDGPU.@roc groupsize = 256 gridsize = cld(M, 256) PreKA.reduce_experts!(yout_p, ystage_p, Val(M), Val(nu))
end
println("pre-KA reduce alone:               $(round(t_preka_reduce, digits = 2)) us/launch  $(round.(reps_preka_reduce, digits = 2))")

# Would fusing matvec+reduce via atomic-add into yout actually cut dispatch count? Only if
# zeroing yout first is cheaper than a real kernel dispatch -- check that directly rather
# than assuming either way.
warm()
t_fill, reps_fill = timeit() do
    fill!(yout, 0.0f0)
end
println("fill!(yout, 0f0) alone:            $(round(t_fill, digits = 2)) us/launch  $(round.(reps_fill, digits = 2))")
