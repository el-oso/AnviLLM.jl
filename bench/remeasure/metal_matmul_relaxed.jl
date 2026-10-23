# The extension's `packed_mm_kernel!` with Metal's relaxed precision (`relaxed_precision` of
# the operation's descriptor), for comparison only: AnviLLM runs the operation in full
# precision. Median of 5 timed runs after a warm-up, 3 interleaved rounds, packing excluded,
# 32 × 128 tiles, one part.
#
#   julia --project=<env with AnviLLM, Metal> bench/remeasure/metal_matmul_relaxed.jl MODEL.gguf T [names...]
using AnviLLM, GGUFForge, Metal, Statistics, Printf
using Metal: MtlThreadGroupArray, MtlInlineTensor, TensorOpsMatmul2D, matmul2d_descriptor, matmul2d_multiply_accumulate
const X = Base.get_extension(AnviLLM, :AnviLLMMetalExt)
const MMT_THREADS = X.MMT_THREADS

function relaxed_mm_kernel!(y, w, xp, fmt, T, ldy, yoff, KT, ::Val{K}, ::Val{M}, ::Val{P}, ::Val{TM}, ::Val{TN}, ::Val{BK}, ::Val{RELAXED}) where {K, M, P, TM, TN, BK, RELAXED}
    li = Int(thread_position_in_threadgroup().x)
    gm, gt = Int(threadgroup_position_in_grid().x), Int(threadgroup_position_in_grid().y)
    r0 = (gm - 1) * TM
    t0 = (gt - 1) * TN
    # Each row's `BK` values of the step contiguous: the operation's left operand transposed.
    wh = MtlThreadGroupArray(Float16, (BK, TM))
    wl = MtlThreadGroupArray(Float16, (BK, P == 2 ? TM : 1))
    ct = MtlThreadGroupArray(Float32, (TM, TN))
    for e in li:MMT_THREADS:(TM * TN)
        ct[e] = 0.0f0
    end
    ws = AnviLLM.PartsStore{P}(P == 2 ? (wh, wl) : (wh,))
    th = MtlInlineTensor(wh)
    tl = MtlInlineTensor(wl)
    tc = MtlInlineTensor(ct)
    tx = MtlInlineTensor(xp, (KT, P * T))
    nt = min(TN, T - t0)
    op = TensorOpsMatmul2D(matmul2d_descriptor(TM, TN, BK; transpose_left = true, relaxed_precision = RELAXED, mode = matmul2d_multiply_accumulate), Val(MMT_THREADS ÷ 32))
    CV = AnviLLM.mm_chunk_values(fmt)
    CPS = BK ÷ CV
    NSB = K ÷ AnviLLM.block_elems(fmt)
    nch = AnviLLM.mm_chunks(fmt, K)
    k0 = 0
    while k0 < KT
        job = li - 1
        while job < TM * CPS
            rr, go = divrem(job, CPS)
            g = k0 ÷ CV + go
            obase = rr * BK + go * CV
            if r0 + rr < M && g < nch
                sb, j = divrem(g, AnviLLM.chunks_per_block(fmt))
                base = ((r0 + rr) * NSB + sb) * AnviLLM.block_stride(fmt)
                AnviLLM.chunk_values!(fmt, ws, w, base, j, obase, AnviLLM.mm_group_values(fmt))
            else
                for i in 1:CV
                    ws[obase + i] = 0.0f0
                end
            end
            job += MMT_THREADS
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        xh = view(tx, (k0 + 1, t0 + 1), (BK, nt))
        op(th, xh, tc)
        if P == 2
            op(th, view(tx, (k0 + 1, T + t0 + 1), (BK, nt)), tc)
            op(tl, xh, tc)
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        k0 += BK
    end
    for e in li:MMT_THREADS:(TM * TN)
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
    ys = [Metal.zeros(Float32, M * T) for _ in 1:2]
    runs = [(r ? "relaxed" : "full precision", () -> @metal threads = 128 groups = (cld(M, 32), cld(T, 128)) relaxed_mm_kernel!(ys[i], wq.data, xp, fmt, T, M, 0, KT, Val(K), Val(M), Val(1), Val(32), Val(128), Val(64), Val(r))) for (i, r) in enumerate((false, true))]
    ts = [[timed(r) for (_, r) in runs] for _ in 1:3]
    ref = Array(ys[1])
    @printf("%s K=%d M=%d T=%d\n", name, K, M, T)
    for (i, (label, _)) in enumerate(runs)
        t = [ts[k][i] for k in 1:3]
        @printf(
            "  %-15s %s µs (best %5.2f TFLOP/s)  max diff from full precision %.1e\n", label, join((@sprintf("%6.0f", v) for v in t), " "),
            2.0 * M * K * T / minimum(t) / 1.0e6, maximum(abs.(Array(ys[i]) .- ref)) / maximum(abs.(ref))
        )
    end
    flush(stdout)
end
