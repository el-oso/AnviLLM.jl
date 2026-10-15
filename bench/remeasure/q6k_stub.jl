# Isolation experiment for the Q6_K matvec: times `AnviLLM.matvec_gather!(Q6KFormat(), ...)`
# against a stub kernel that issues the same loads (header bytes through bounds-checked indexing, the
# lane's 16 ql bytes and 16 qh bytes as 128-bit vectors at 2-byte alignment, its 16
# activations as four aligned 128-bit vectors), the same grid, lane tiling and shuffle
# reduction, but replaces the dequantize-and-dot arithmetic with an xor of the loaded words.
# If the stub runs near the streaming-read floor, the remaining cost of the real kernel is
# its arithmetic and lane tiling, not its memory traffic. Same protocol as `cmp.jl`.
#
#   julia --startup-file=no --project=bench bench/remeasure/q6k_stub.jl
using AMDGPU, AnviLLM, GGUFForge, KernelAbstractions, Random, Statistics
using KernelAbstractions: @kernel, @index, @localmem

const ORNITH = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf"
const NE = 256
const NU = 8
const NREP = 5
const NLAUNCH = 4000
const BB = AnviLLM.block_bytes(AnviLLM.Q6KFormat())

@inline function stub_row_dot(w, x, e, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)
    bp = reinterpret(Core.LLVMPtr{UInt8, 1}, pointer(w))
    xp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(x))
    h = UInt32(0)
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        if lane < L
            sb, c = divrem(lane, 16)
            half, cp = divrem(c, 8)
            qv, is = divrem(cp, 2)
            base = ((e * M + r) * NSB + sb) * BB
            ql_base = base + half * 64
            qh_base = base + 128 + half * 32
            sc_base = base + 192 + half * 8
            d_base = base + 208
            d16 = UInt16(w[d_base + 1]) | (UInt16(w[d_base + 2]) << 8)
            scb = w[sc_base + is + 2 * qv + 1]
            xoff = slot * XSTRIDE + sb * 256 + half * 128 + qv * 32 + is * 16
            qloff = iseven(qv) ? 0 : 32
            qlv = unsafe_load(reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, bp + (ql_base + qloff + is * 16)), 1, Val(2))
            qhv = unsafe_load(reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, bp + (qh_base + is * 16)), 1, Val(2))
            h ⊻= UInt32(d16) ⊻ UInt32(scb)
            Base.Cartesian.@nexprs 4 k -> (h ⊻= qlv[k].value ⊻ qhv[k].value)
            Base.Cartesian.@nexprs 4 v -> begin
                xv = unsafe_load(xp, (xoff >> 2) + v, Val(16))
                Base.Cartesian.@nexprs 4 b -> (h ⊻= xv[b].value)
            end
        end
    end
    return Float32(h)
end

@kernel function stub_mv_id!(y, w, x, ids, ::Val{Kv}, ::Val{Mv}, ::Val{XSv}, ::Val{Lpv}, ::Val{NRv}, backend) where {Kv, Mv, XSv, Lpv, NRv}
    K = Kv; M = Mv; XSTRIDE = XSv; Lphys = Lpv; nreps = NRv
    NSB = K ÷ 256
    L = 16 * NSB
    rows_per_wg = 256 ÷ Lphys
    li = @index(Local, Linear)
    gi, gj = @index(Group, NTuple)
    tid = li - 1
    slot = gj - 1
    rloc, plane = divrem(tid, Lphys)
    r = (gi - 1) * rows_per_wg + rloc
    buf = @localmem Float32 (256,)
    acc = r < M ? stub_row_dot(w, x, Int(ids[slot + 1]), r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps) : 0.0f0
    acc = AnviLLM.tree_reduce!(buf, li, plane, Lphys, acc, backend)
    if r < M && iszero(plane)
        y[slot * M + r + 1] = acc
    end
end

function launch_stub!(y, w, x, ids, K, M, xstride)
    nu = length(ids)
    AnviLLM.check_matvec_args(K, M, xstride, nu, length(w), BB, 256, length(x), length(y))
    L = 16 * (K ÷ 256)
    backend = KernelAbstractions.get_backend(w)
    Lphys, nreps = AnviLLM.tiling(L, backend)
    gx = cld(M, 256 ÷ Lphys)
    stub_mv_id!(backend, (256, 1))(y, w, x, ids, Val(K), Val(M), Val(xstride), Val(Lphys), Val(nreps), backend; ndrange = (gx * 256, nu))
    return nothing
end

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

function timeit(f, idlist)
    n = length(idlist)
    ts = Float64[]
    for _ in 1:NREP
        t = AMDGPU.@elapsed for i in 1:NLAUNCH
            f(idlist[mod1(i, n)])
        end
        push!(ts, t / NLAUNCH)
    end
    return median(ts) * 1.0e6, ts .* 1.0e6
end

function main()
    println(AMDGPU.device(), "  wavefront=", AMDGPU.HIP.wavefrontsize(AMDGPU.device()))
    println("protocol: NREP=$NREP NLAUNCH=$NLAUNCH, 3 s clock warm-up before every timed block; cold = 32 disjoint 8-expert sets rotated per launch, hot = 1 fixed set")
    println("host load (1/5/15 min): ", Sys.loadavg())
    f = read_gguf(ORNITH)
    w6, d6, K, M = load_expert_weights(f, "blk.0.ffn_down_exps.weight")
    @assert d6 === :Q6_K && (K, M) == (512, 2048)
    rng = MersenneTwister(2026)
    w = ROCArray(w6)
    x = ROCArray(randn(rng, Float32, K * NU))
    ya = AMDGPU.zeros(Float32, M * NU); yb = AMDGPU.zeros(Float32, M * NU)
    perm = randperm(rng, NE) .- 1
    cold = [ROCArray(Int32.(perm[(8i + 1):(8i + 8)])) for i in 0:31]
    hot = [cold[1]]
    kernel = ids -> AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), ya, w, x, ids, K, M, K)
    stub = ids -> launch_stub!(yb, w, x, ids, K, M, K)
    kernel(hot[1]); stub(hot[1]); AMDGPU.synchronize()
    println("\n== Q6_K down (K=$K, M=$M, xstride=$K): real kernel vs load-only stub ==")
    for pass in 1:2, (label, idlist) in (("cold", cold), ("hot ", hot)), (impl, g) in (("real", kernel), ("stub", stub))
        warm()
        tm, ts = timeit(g, idlist)
        println("  pass $pass $label $impl: ", round(tm, digits = 2), " us/launch  (reps: ", join(round.(ts, digits = 2), " "), ")")
        flush(stdout)
    end
    println("\nhost load at end: ", Sys.loadavg())
    return nothing
end

main()
