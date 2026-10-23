# A pipelined form of the extension's `packed_mm_kernel!` (one part): threadgroups of 256
# threads in which SIMD-groups 0–3 run the tensor operation on one weight buffer while
# SIMD-groups 4–7 dequantize the next step's weights into the other, against the extension's
# kernel, in which every thread dequantizes and then runs the operation. Median of 5 timed
# runs after a warm-up, 3 interleaved rounds, packing excluded.
#
#   julia --project=<env with AnviLLM, Metal> bench/remeasure/metal_matmul_pipelined.jl MODEL.gguf T [names...]
using AnviLLM, GGUFForge, Metal, Statistics, Printf
using Metal: MtlThreadGroupArray, MtlInlineTensor, TensorOpsMatmul2D, matmul2d_descriptor, matmul2d_multiply_accumulate
const X = Base.get_extension(AnviLLM, :AnviLLMMetalExt)

# Rows `r0 .+ (0:TM-1)`' chunks of step `k0`, by the 128 threads `pi` (1-based) of the producers.
@inline function stage!(ws, wt, fmt, w, r0, k0, pi, ::Val{K}, ::Val{M}, ::Val{TM}, ::Val{BK}) where {K, M, TM, BK}
    CV = AnviLLM.mm_chunk_values(fmt)
    CPS = BK ÷ CV
    NSB = K ÷ AnviLLM.block_elems(fmt)
    nch = AnviLLM.mm_chunks(fmt, K)
    job = pi - 1
    while job < TM * CPS
        rr, go = divrem(job, CPS)
        g = k0 ÷ CV + go
        obase = rr * BK + go * CV
        if r0 + rr < M && g < nch
            sb, j = divrem(g, AnviLLM.chunks_per_block(fmt))
            AnviLLM.chunk_values!(fmt, ws, w, ((r0 + rr) * NSB + sb) * AnviLLM.block_stride(fmt), j, obase, AnviLLM.mm_group_values(fmt))
        else
            for i in 1:CV
                wt[obase + i] = zero(Float16)
            end
        end
        job += 128
    end
    return nothing
end

function pipelined_mm_kernel!(y, w, xp, fmt, T, ldy, yoff, KT, ::Val{K}, ::Val{M}, ::Val{TM}, ::Val{TN}, ::Val{BK}) where {K, M, TM, TN, BK}
    li = Int(thread_position_in_threadgroup().x)
    producer = li > 128
    gm, gt = Int(threadgroup_position_in_grid().x), Int(threadgroup_position_in_grid().y)
    r0 = (gm - 1) * TM
    t0 = (gt - 1) * TN
    wa = MtlThreadGroupArray(Float16, (BK, TM))
    wb = MtlThreadGroupArray(Float16, (BK, TM))
    ct = MtlThreadGroupArray(Float32, (TM, TN))
    for e in li:256:(TM * TN)
        ct[e] = 0.0f0
    end
    sa = AnviLLM.PartsStore{1}((wa,))
    sb = AnviLLM.PartsStore{1}((wb,))
    ta = MtlInlineTensor(wa)
    tb = MtlInlineTensor(wb)
    tc = MtlInlineTensor(ct)
    tx = MtlInlineTensor(xp, (KT, T))
    nt = min(TN, T - t0)
    op = TensorOpsMatmul2D(matmul2d_descriptor(TM, TN, BK; transpose_left = true, mode = matmul2d_multiply_accumulate), Val(4))
    producer && stage!(sa, wa, fmt, w, r0, 0, li - 128, Val(K), Val(M), Val(TM), Val(BK))
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    s = 0
    NS = KT ÷ BK
    while s < NS
        if producer
            if s + 1 < NS
                if iseven(s)
                    stage!(sb, wb, fmt, w, r0, (s + 1) * BK, li - 128, Val(K), Val(M), Val(TM), Val(BK))
                else
                    stage!(sa, wa, fmt, w, r0, (s + 1) * BK, li - 128, Val(K), Val(M), Val(TM), Val(BK))
                end
            end
        else
            xv = view(tx, (s * BK + 1, t0 + 1), (BK, nt))
            if iseven(s)
                op(ta, xv, tc)
            else
                op(tb, xv, tc)
            end
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        s += 1
    end
    for e in li:256:(TM * TN)
        tok, rr = divrem(e - 1, TM)
        if r0 + rr < M && tok < nt
            y[(t0 + tok) * ldy + yoff + r0 + rr + 1] = ct[e]
        end
    end
    return nothing
end

path = ARGS[1]
T = parse(Int, ARGS[2])
names = length(ARGS) > 2 ? ARGS[3:end] : ["blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_qkv.weight"]
f = read_gguf(path)
function timed(g)
    g(); Metal.synchronize()
    return median(
        map(1:5) do _
            t0 = time_ns(); g(); Metal.synchronize(); (time_ns() - t0) / 1.0e3
        end
    )
end
for name in names
    wq = AnviLLM.QWeight(f, name, MtlArray)
    K, M, fmt = wq.K, wq.M, wq.fmt
    x = MtlArray(Float32.(sin.(1:(K * T)) .* 0.5))
    KT = AnviLLM.mm_packed_length(fmt, K, 1)
    xp = Metal.zeros(Float16, AnviLLM.matmul_scratch_length(fmt, K, T; parts = 1))
    AnviLLM.mm_pack_kernel!(MetalBackend(), 256)(xp, x, nothing, nothing, T, fmt, Val(K), Val(KT), Val(1); ndrange = T * KT)
    ys = [Metal.zeros(Float32, M * T) for _ in 1:3]
    runs = [
        ("ext 32x128", () -> @metal threads = 128 groups = (cld(M, 32), cld(T, 128)) X.packed_mm_kernel!(ys[1], wq.data, xp, fmt, T, M, 0, KT, Val(K), Val(M), Val(1), Val(32), Val(128), Val(64))),
        ("pipelined 32x128", () -> @metal threads = 256 groups = (cld(M, 32), cld(T, 128)) pipelined_mm_kernel!(ys[2], wq.data, xp, fmt, T, M, 0, KT, Val(K), Val(M), Val(32), Val(128), Val(64))),
        ("pipelined 64x64", () -> @metal threads = 256 groups = (cld(M, 64), cld(T, 64)) pipelined_mm_kernel!(ys[3], wq.data, xp, fmt, T, M, 0, KT, Val(K), Val(M), Val(64), Val(64), Val(64))),
    ]
    ts = [[timed(r) for (_, r) in runs] for _ in 1:3]
    ref = Array(ys[1])
    @printf("%s K=%d M=%d T=%d\n", name, K, M, T)
    for (i, (label, _)) in enumerate(runs)
        t = [ts[k][i] for k in 1:3]
        @printf(
            "  %-18s %s µs (best %5.2f TFLOP/s)  max diff %.1e\n", label, join((@sprintf("%6.0f", v) for v in t), " "),
            2.0 * M * K * T / minimum(t) / 1.0e6, maximum(abs.(Array(ys[i]) .- ref)) / maximum(abs.(ref))
        )
    end
    flush(stdout)
end
