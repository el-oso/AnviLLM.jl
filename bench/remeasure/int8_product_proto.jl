# Prototype of an 8-bit integer product: int8 weight rows staged in local memory with a
# Float32 scale per row per 32 values, int8 activations with a scale per token per 32
# values, RDNA4's 16x16x16 iu8 tile multiplies summed in Int32 over 32 values, then scaled
# into Float32 sums. Random int8 data, no quantization format: it measures the inner loop
# only (DESIGN.md, "Quantized matrix products for prompt chunks").
#
#   Base.include(AnviLLM, "bench/remeasure/int8_product_proto.jl")
#   AnviLLM.mm9!(y, w8, wscale, x8, xscale, K, M, T)   # w8, x8: Int32 words of 4 int8
#
const IU8_IR = """
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v2i32(i1 immarg, <2 x i32>, i1 immarg, <2 x i32>, <8 x i32>, i1 immarg)
define <8 x i32> @entry(<2 x i32> %a, <2 x i32> %b, <8 x i32> %c) #0 {
  %r = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v2i32(i1 true, <2 x i32> %a, i1 true, <2 x i32> %b, <8 x i32> %c, i1 false)
  ret <8 x i32> %r
}
attributes #0 = { alwaysinline }
"""
@inline wmma_iu8(a::NTuple{2, VecElement{Int32}}, b::NTuple{2, VecElement{Int32}}, c::NTuple{8, VecElement{Int32}}) =
    Base.llvmcall((IU8_IR, "entry"), NTuple{8, VecElement{Int32}}, Tuple{NTuple{2, VecElement{Int32}}, NTuple{2, VecElement{Int32}}, NTuple{8, VecElement{Int32}}}, a, b, c)

@inline w2(a, i) = (VecElement(a[i + 1]), VecElement(a[i + 2]))
@inline i8_step(it::NTuple{N}, as::NTuple{2}, bs::NTuple{NTW}) where {N, NTW} = ntuple(Val(N)) do t
    i, j = divrem(t - 1, NTW)
    wmma_iu8(as[i + 1], bs[j + 1], it[t])
end
@inline scale_add(acc::NTuple{8, Float32}, it, ws::NTuple{8, Float32}, xs) = ntuple(k -> muladd(Float32(it[k].value), ws[k] * xs, acc[k]), Val(8))
@inline scale_all(acc::NTuple{N}, it, ws::NTuple{2}, xs::NTuple{NTW}) where {N, NTW} = ntuple(Val(N)) do t
    i, j = divrem(t - 1, NTW)
    scale_add(acc[t], it[t], ws[i + 1], xs[j + 1])
end
@inline zi8() = ntuple(_ -> VecElement(Int32(0)), Val(8))

@inline function i8_half(it, wl, x8, toks::NTuple{NTW}, ra, ko, p, ::Val{K}, ::Val{KP}, ::Val{RW}) where {NTW, K, KP, RW}
    as = (w2(wl, ra * RW + ko ÷ 4), w2(wl, (ra + 16) * RW + ko ÷ 4))
    bs = ntuple(j -> w2(x8, (toks[j] * K + p * KP + ko) ÷ 4), Val(NTW))
    return i8_step(it, as, bs)
end

# One block of 32 values: two iu8 tile multiplies per tile, then the scales.
@inline function i8_block(acc, wl, sl, x8, xs, toks::NTuple{NTW}, ra, half, b, p, ::Val{K}, ::Val{KP}, ::Val{RW}) where {NTW, K, KP, RW}
    it = i8_half(ntuple(_ -> zi8(), Val(2NTW)), wl, x8, toks, ra, b * 32 + 8half, p, Val(K), Val(KP), Val(RW))
    it = i8_half(it, wl, x8, toks, ra, b * 32 + 16 + 8half, p, Val(K), Val(KP), Val(RW))
    r8 = ra - (ra % 16) + 8half
    ws = (ntuple(k -> sl[(r8 + k - 1) * (KP ÷ 32) + b + 1], Val(8)), ntuple(k -> sl[(r8 + 16 + k - 1) * (KP ÷ 32) + b + 1], Val(8)))
    xsc = ntuple(j -> xs[toks[j] * (K ÷ 32) + p * (KP ÷ 32) + b + 1], Val(NTW))
    return scale_all(acc, it, ws, xsc)
end

@kernel function mm9_kernel!(y, w8, wsg, x8, xs, T, ::Val{K}, ::Val{M}, ::Val{TM}, ::Val{TN}, ::Val{NTW}) where {K, M, TM, TN, NTW}
    li = @index(Local, Linear)
    gm, gt = @index(Group, NTuple)
    t0 = (gt - 1) * TN
    WG = (TM ÷ 32) * (TN ÷ (16NTW)) * 32
    r0 = (gm - 1) * TM
    wave, lane = divrem(li - 1, 32)
    wn, wm = divrem(wave, TM ÷ 32)
    r = lane % 16
    half = lane ÷ 16
    wl = @localmem Int32 (TM * 36,)
    sl = @localmem Float32 (TM * 4,)
    toks = mm_tokens(t0 + wn * 16 * NTW + r, T, Val(NTW))
    acc = ntuple(_ -> ntuple(_ -> 0.0f0, Val(8)), Val(2 * NTW))
    for p in 0:(K ÷ 128 - 1)
        for job in (li - 1):WG:(TM * 32 - 1)
            rr, c = divrem(job, 32)
            wl[rr * 36 + c + 1] = w8[((r0 + rr) * K + p * 128) ÷ 4 + c + 1]
        end
        for job in (li - 1):WG:(TM * 4 - 1)
            rr, c = divrem(job, 4)
            sl[job + 1] = wsg[(r0 + rr) * (K ÷ 32) + p * 4 + c + 1]
        end
        @synchronize
        for b in 0:3
            acc = i8_block(acc, wl, sl, x8, xs, toks, wm * 32 + r, half, b, p, Val(K), Val(128), Val(36))
        end
        @synchronize
    end
    for i in 0:1, j in 0:(NTW - 1)
        tok = t0 + wn * 16 * NTW + 16 * j + r
        c = acc[i * NTW + j + 1]
        for k in 1:8
            row = r0 + wm * 32 + 16 * i + 8 * half + k - 1
            if row < M && tok < T
                y[tok * M + row + 1] = c[k]
            end
        end
    end
end

function mm9!(y, w8, wsg, x8, xs, K, M, T; TM = 64, TN = 128, NTW = 2)
    backend = get_backend(y)
    WG = (TM ÷ 32) * (TN ÷ (16NTW)) * 32
    return mm9_kernel!(backend, (WG, 1))(y, w8, wsg, x8, xs, T, Val(K), Val(M), Val(TM), Val(TN), Val(NTW); ndrange = (cld(M, TM) * WG, cld(T, TN)))
end
