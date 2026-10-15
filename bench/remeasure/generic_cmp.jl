# Timing of the shipped, descriptor-driven Q6_K `row_dot` (src/quant/generic.jl) against a
# hand-written Q6_K row dot kept here as a performance reference:
#
#   hand    — `ref_q6k_row_dot` below, launched through the same `@kernel` path
#              (`launch_mv_id!`) via a proxy singleton that reuses Q6_K's own
#              `chunks_per_block`/`block_bytes`/`workgroup` traits unchanged;
#   generic — `AnviLLM.matvec_gather!(Q6KFormat(), ...)`, as shipped.
#
# cold/hot and pass 1/pass 2 follow `cmp.jl`'s own protocol: 3 s of GPU warm-up before every
# timed block, 5 reps x 4000 launches timed by `AMDGPU.@elapsed`, median per-launch time.
#
#   julia --startup-file=no --project=bench bench/remeasure/generic_cmp.jl
using AMDGPU, AnviLLM, GGUFForge, Random, Statistics
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)

# block_q6_K layout (ggml-common.h): ql[128] qh[64] scales[16] d(f16), 256 values/block.
# Each superblock splits into 2 halves of 128 values. Within a half, position l in 0:31
# produces 4 outputs l, l+32, l+64, l+96 from ql[l] (low nibble, then high nibble),
# ql[l+32] (likewise) and the four 2-bit fields of qh[l]; output l+32g takes int8 scale
# `sc[2g + l ÷ 16]`. Each logical chunk (lane index 0:L-1) covers 4 consecutive positions
# and all 4 of their output groups: lane -> sb, c = divrem(lane, 16); half = c >> 3;
# l0 = 4 * (c & 7). A lane reads its 8 ql bytes and 4 qh bytes exactly once, as three
# 32-bit words, and unpacks the four 6-bit values of each output group with fixed
# byte-parallel masks (the work split of ggml-vulkan's mul_mat_vec_q6_k.comp).
@inline function ref_q6k_row_dot(w, x, e, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)
    BB = AnviLLM.block_bytes(AnviLLM.Q6KFormat())
    bp = reinterpret(Core.LLVMPtr{UInt8, 1}, pointer(w))
    xp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{Float32}}, 1}, pointer(x))
    acc = 0.0f0
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        if lane < L
            sb, c = divrem(lane, 16)
            half = c >> 3
            l0 = 4 * (c & 7)
            base = ((e * M + r) * NSB + sb) * BB
            ql_base = base + half * 64 + l0
            qh_base = base + 128 + half * 32 + l0
            sc_base = base + 192 + half * 8 + (l0 >> 4)
            d_base = base + 208
            # Bounds-checked loads of the superblock's last two bytes trap on an
            # out-of-range expert id before the unchecked loads below.
            d16 = UInt16(w[d_base + 1]) | (UInt16(w[d_base + 2]) << 8)
            d = Float32(reinterpret(Float16, d16))
            sc = ntuple(g -> Float32(reinterpret(Int8, unsafe_load(bp + (sc_base + 2 * (g - 1))))), Val(4))
            # The 210-byte stride guarantees only 2-byte alignment across superblocks.
            ql0 = unsafe_load(reinterpret(Core.LLVMPtr{UInt32, 1}, bp + ql_base), 1, Val(2))
            ql32 = unsafe_load(reinterpret(Core.LLVMPtr{UInt32, 1}, bp + (ql_base + 32)), 1, Val(2))
            qh = unsafe_load(reinterpret(Core.LLVMPtr{UInt32, 1}, bp + qh_base), 1, Val(2))
            # Byte b of q[g] is the 6-bit value of position l0 + b in output group g.
            q = (
                (ql0 & 0x0f0f0f0f) | ((qh & 0x03030303) << 4),
                (ql32 & 0x0f0f0f0f) | ((qh & 0x0c0c0c0c) << 2),
                ((ql0 >> 4) & 0x0f0f0f0f) | (qh & 0x30303030),
                ((ql32 >> 4) & 0x0f0f0f0f) | ((qh & 0xc0c0c0c0) >> 2),
            )
            # `xoff` is a multiple of 4, so each group's 4 activations are one aligned
            # 128-bit vector.
            xoff = slot * XSTRIDE + sb * 256 + half * 128 + l0
            dot = 0.0f0
            Base.Cartesian.@nexprs 4 g -> begin
                xv = unsafe_load(xp, (xoff >> 2) + 8 * (g - 1) + 1, Val(16))
                s = 0.0f0
                Base.Cartesian.@nexprs 4 b -> begin
                    qval = Float32((q[g] >> (8 * (b - 1))) & 0xff) - 32.0f0
                    s = muladd(qval, xv[b].value, s)
                end
                dot = muladd(s, sc[g], dot)
            end
            acc = muladd(d, dot, acc)
        end
    end
    return acc
end

struct HandQ6K <: AnviLLM.AbstractQuantFormat end

AnviLLM.block_elems(::HandQ6K) = AnviLLM.block_elems(AnviLLM.Q6KFormat())
AnviLLM.block_bytes(::HandQ6K) = AnviLLM.block_bytes(AnviLLM.Q6KFormat())
AnviLLM.chunks_per_block(::HandQ6K) = AnviLLM.chunks_per_block(AnviLLM.Q6KFormat())
AnviLLM.workgroup(::HandQ6K) = AnviLLM.workgroup(AnviLLM.Q6KFormat())
AnviLLM.row_dot(::HandQ6K, w, x, e, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps) =
    ref_q6k_row_dot(w, x, e, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)

const ORNITH = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf"
const NE = 256
const NU = 8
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

# Max |hand - generic| relative to max |hand| over the whole output buffer — the same
# metric `cmp.jl` uses for its pre-vs-current check.
reldiff(a, b) = (ah = Array(a); bh = Array(b); maximum(abs.(ah .- bh)) / maximum(abs.(bh)))

function expert_sets(rng)
    perm = randperm(rng, NE) .- 1
    cold = [ROCArray(Int32.(perm[(8i + 1):(8i + 8)])) for i in 0:31]
    hot = [cold[1]]
    return cold, hot
end

function run_case(name, hand, generic, check, rng)
    println("\n== ", name, " ==")
    cold, hot = expert_sets(rng)
    hand(hot[1]); generic(hot[1]); AMDGPU.synchronize()
    println("  hand-vs-generic max rel diff: ", round(check(), sigdigits = 3))
    for pass in 1:2, (label, idlist) in (("cold", cold), ("hot ", hot)), (impl, f) in (("hand   ", hand), ("generic", generic))
        warm()
        tm, ts = timeit(f, idlist)
        println("  pass $pass $label $impl: ", round(tm, digits = 2), " us/launch  (reps: ", join(round.(ts, digits = 2), " "), ")")
        flush(stdout)
    end
    return nothing
end

function main()
    println(AMDGPU.device(), "  wavefront=", AMDGPU.HIP.wavefrontsize(AMDGPU.device()))
    println("protocol: NREP=$NREP NLAUNCH=$NLAUNCH, 3 s clock warm-up before every timed block; cold = 32 disjoint 8-expert sets rotated per launch, hot = 1 fixed set")
    println("host load (1/5/15 min): ", Sys.loadavg())
    f = read_gguf(ORNITH)
    rng = MersenneTwister(2026)

    w6, d6, K6, M6 = load_expert_weights(f, "blk.0.ffn_down_exps.weight")
    @assert d6 === :Q6_K && (K6, M6) == (512, 2048)
    println("tensor: blk.0 ffn_down_exps (Q6_K, K=$K6 M=$M6)")
    w = ROCArray(w6)
    xd = ROCArray(randn(rng, Float32, K6 * NU))
    za = AMDGPU.zeros(Float32, M6 * NU); zb = AMDGPU.zeros(Float32, M6 * NU)

    run_case(
        "Q6_K down single matvec (K=$K6, M=$M6, xstride=$K6)",
        ids -> AnviLLM.launch_mv_id!(HandQ6K(), za, w, xd, ids, K6, M6, K6),
        ids -> AnviLLM.matvec_gather!(AnviLLM.Q6KFormat(), zb, w, xd, ids, K6, M6, K6),
        () -> reldiff(za, zb), rng
    )
    println("\nhost load at end: ", Sys.loadavg())
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
