# Variants of the Metal tensor-operation product against the extension's
# `packed_mm_kernel!` (32 × 128 tiles, 64 values of K per step): `prefetch_mm_kernel!`
# stages each pass of `mm_kp(1)` = 128 values with the AMD kernel's `mm_loads`/`mm_stores!`,
# which load the next pass's weights before this pass's products and pad each row by 8
# values. Median of 5 timed runs after a warm-up, 3 interleaved rounds, packing excluded.
#
#   julia --project=<env with AnviLLM, Metal> bench/remeasure/metal_matmul_prefetch.jl MODEL.gguf T [names...]
using AnviLLM, GGUFForge, Metal, Statistics, Printf
using Metal: MtlThreadGroupArray, MtlInlineTensor, TensorOpsMatmul2D, matmul2d_descriptor, matmul2d_multiply_accumulate
const X = Base.get_extension(AnviLLM, :AnviLLMMetalExt)

function prefetch_mm_kernel!(y, w, xp, fmt, T, ldy, yoff, KT, ::Val{K}, ::Val{M}, ::Val{TM}, ::Val{TN}) where {K, M, TM, TN}
    WG = 128
    li = Int(thread_position_in_threadgroup().x)
    gm, gt = Int(threadgroup_position_in_grid().x), Int(threadgroup_position_in_grid().y)
    r0 = (gm - 1) * TM
    t0 = (gt - 1) * TN
    KP = AnviLLM.mm_kp(1)
    KPAD = AnviLLM.mm_kpad(1)
    wh = MtlThreadGroupArray(Float16, (KPAD * TM,))
    ct = MtlThreadGroupArray(Float32, (TM, TN))
    for e in li:WG:(TM * TN)
        ct[e] = 0.0f0
    end
    ws = AnviLLM.PartsStore{1}((wh,))
    tw = MtlInlineTensor(wh, (KP, TM), (1, KPAD))
    tc = MtlInlineTensor(ct)
    tx = MtlInlineTensor(xp, (KT, T))
    nt = min(TN, T - t0)
    op = TensorOpsMatmul2D(matmul2d_descriptor(TM, TN, KP; transpose_left = true, mode = matmul2d_multiply_accumulate), Val(4))
    NP = KT ÷ KP
    loads = AnviLLM.mm_loads(fmt, w, 0, li, r0, 0, M, Val(K), Val(1), Val(TM), Val(WG))
    p = 0
    while p < NP
        AnviLLM.mm_stores!(ws, fmt, loads, li, Val(1), Val(TM), Val(WG))
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        p + 1 < NP && (loads = AnviLLM.mm_loads(fmt, w, p + 1, li, r0, 0, M, Val(K), Val(1), Val(TM), Val(WG)))
        op(tw, view(tx, (p * KP + 1, t0 + 1), (KP, nt)), tc)
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        p += 1
    end
    for e in li:WG:(TM * TN)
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
    ys = [Metal.zeros(Float32, M * T) for _ in 1:5]
    runs = [
        ("ext 32x128 BK64", () -> @metal threads = 128 groups = (cld(M, 32), cld(T, 128)) X.packed_mm_kernel!(ys[1], wq.data, xp, fmt, T, M, 0, KT, Val(K), Val(M), Val(1), Val(32), Val(128), Val(64))),
        ("prefetch 32x128 pad", () -> @metal threads = 128 groups = (cld(M, 32), cld(T, 128)) prefetch_mm_kernel!(ys[2], wq.data, xp, fmt, T, M, 0, KT, Val(K), Val(M), Val(32), Val(128))),
        ("prefetch 16x256 pad", () -> @metal threads = 128 groups = (cld(M, 16), cld(T, 256)) prefetch_mm_kernel!(ys[3], wq.data, xp, fmt, T, M, 0, KT, Val(K), Val(M), Val(16), Val(256))),
    ]
    ts = [[timed(r) for (_, r) in runs] for _ in 1:3]
    ref = Array(ys[1])
    @printf("%s K=%d M=%d T=%d\n", name, K, M, T)
    for (i, (label, _)) in enumerate(runs)
        t = [ts[k][i] for k in 1:3]
        @printf(
            "  %-22s %s µs (best %5.2f TFLOP/s)  max diff %.1e\n", label, join((@sprintf("%6.0f", v) for v in t), " "),
            2.0 * M * K * T / minimum(t) / 1.0e6, maximum(abs.(Array(ys[i]) .- ref)) / maximum(abs.(ref))
        )
    end
    flush(stdout)
end
