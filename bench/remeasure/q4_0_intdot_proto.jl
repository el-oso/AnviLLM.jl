# Prototype: Q4_0 matvec with an integer dot product (activations quantized to int8 in
# 32-value blocks, as ggml's MMVQ path does), against the shipped float path, on
# gemma-4-26B's dense Q4_0 tensors. The int path runs inside the same `@kernel` launch
# (`launch_mv_id!`) through a stand-in format whose `row_dot` reads the packed activation
# buffer: K÷4 words of int8 quants, then K÷32 float scales, then K÷32 int32 quant sums.
# One slot, `xstride = 0` only. Same cold/hot protocol as `format_cmp.jl`.
#
#   julia --startup-file=no --project=bench bench/remeasure/q4_0_intdot_proto.jl
include(joinpath(@__DIR__, "format_cmp.jl"))
using Core: LLVMPtr
using KernelAbstractions

struct Q40Int <: AnviLLM.AbstractQuantFormat end
for f in (:block_elems, :block_bytes, :chunks_per_block, :workgroup, :weight_eltype)
    @eval AnviLLM.$f(::Q40Int) = AnviLLM.$f(Q4_0Format())
end

# v_dot4_i32_iu8: c + Σ a.byte[i] * b.byte[i], a unsigned (nibbles), b signed (int8 quants).
@inline sudot4(a::Int32, b::Int32, c::Int32) = Base.llvmcall(
    (
        """
        declare i32 @llvm.amdgcn.sudot4(i1, i32, i1, i32, i32, i1)
        define i32 @entry(i32 %a, i32 %b, i32 %c) #0 {
            %r = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %a, i1 true, i32 %b, i32 %c, i1 false)
            ret i32 %r
        }
        attributes #0 = { alwaysinline }
        """, "entry",
    ), Int32, Tuple{Int32, Int32, Int32}, a, b, c
)

@inline function AnviLLM.row_dot(::Q40Int, w, x, e, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)
    bp = reinterpret(LLVMPtr{UInt8, 1}, pointer(w))
    xp = pointer(x) + slot * XSTRIDE * sizeof(Float32)
    xv = reinterpret(LLVMPtr{NTuple{4, VecElement{Int32}}, 1}, xp)
    xf = reinterpret(LLVMPtr{Float32, 1}, xp)
    nqw = NSB * 8
    acc = 0.0f0
    for rep in 0:(nreps - 1)
        b = plane + rep * Lphys
        if b < L
            base = ((e * M + r) * NSB + b) * 18
            d = Float32(reinterpret(Float16, UInt16(w[base + 1]) | (UInt16(w[base + 2]) << 8)))
            q = ntuple(i -> unsafe_load(reinterpret(LLVMPtr{UInt32, 1}, bp + (base + 2 + 4 * (i - 1))), 1, Val(2)), Val(4))
            lo = unsafe_load(xv, 2b + 1, Val(16))
            hi = unsafe_load(xv, 2b + 2, Val(16))
            s = Int32(0)
            Base.Cartesian.@nexprs 4 k -> begin
                s = sudot4((q[k] & 0x0f0f0f0f) % Int32, lo[k].value, s)
                s = sudot4(((q[k] >> 4) & 0x0f0f0f0f) % Int32, hi[k].value, s)
            end
            dx = unsafe_load(xf, nqw + b + 1)
            sx = reinterpret(Int32, unsafe_load(xf, nqw + NSB + b + 1))
            acc = muladd(d * dx, Float32(s - Int32(8) * sx), acc)
        end
    end
    return acc
end

# Packs `x` as described above, padded to K floats so the shared argument checks pass.
# Rounds half away from zero, as ggml's `quantize_row_q8_1` does.
function pack_q8(x)
    K = length(x)
    nb = K ÷ 32
    qx = zeros(Int8, K)
    dx = zeros(Float32, nb)
    sx = zeros(Int32, nb)
    for b in 0:(nb - 1)
        blk = view(x, (32b + 1):(32b + 32))
        amax = maximum(abs, blk)
        d = amax / 127
        dx[b + 1] = d
        inv = iszero(d) ? 0.0f0 : 1 / d
        for i in 1:32
            qx[32b + i] = round(Int8, blk[i] * inv, RoundNearestTiesAway)
        end
        sx[b + 1] = sum(Int32, view(qx, (32b + 1):(32b + 32)))
    end
    buf = zeros(Float32, K)
    buf[1:(K ÷ 4)] .= reinterpret(Float32, qx)
    buf[(K ÷ 4 + 1):(K ÷ 4 + nb)] .= dx
    buf[(K ÷ 4 + nb + 1):(K ÷ 4 + 2nb)] .= reinterpret(Float32, sx)
    return buf
end

# The same packing on the GPU: `x` holds `nslot` vectors of length K back to back, `xq`
# receives `nslot` packed buffers of K floats each. Eight work-items per 32-value block,
# four values each; the block's maximum and quant sum are reduced through local memory.
# Every work-item reaches both barriers: the ones past the last block only skip the loads
# and stores.
const PACK_WG = 256

@kernel function pack_q8_kernel!(xq, x, ::Val{K}) where {K}
    li = @index(Local, Linear)
    g0, s0 = @index(Global, NTuple)
    s = s0 - 1
    t = g0 - 1                      # 4-value group within the slot's vector
    b, sub = divrem(t, 8)
    lb = (li - 1) - sub             # first local index of this block's eight work-items
    active = t < K ÷ 4
    red = @localmem Float32 (PACK_WG,)
    xo = s * K + 4t
    v = active ? (x[xo + 1], x[xo + 2], x[xo + 3], x[xo + 4]) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
    red[li] = max(abs(v[1]), abs(v[2]), abs(v[3]), abs(v[4]))
    @synchronize
    amax = red[lb + 1]
    for j in 2:8
        amax = max(amax, red[lb + j])
    end
    d = amax / 127
    inv = iszero(d) ? 0.0f0 : 1 / d
    q = map(a -> unsafe_trunc(Int8, round(a * inv, RoundNearestTiesAway)), v)
    @synchronize
    red[li] = reinterpret(Float32, Int32(q[1]) + Int32(q[2]) + Int32(q[3]) + Int32(q[4]))
    @synchronize
    if active
        word = UInt32(q[1] % UInt8) | (UInt32(q[2] % UInt8) << 8) | (UInt32(q[3] % UInt8) << 16) | (UInt32(q[4] % UInt8) << 24)
        xq[s * K + t + 1] = reinterpret(Float32, word)
        if iszero(sub)
            sm = Int32(0)
            for j in 1:8
                sm += reinterpret(Int32, red[lb + j])
            end
            xq[s * K + K ÷ 4 + b + 1] = d
            xq[s * K + K ÷ 4 + K ÷ 32 + b + 1] = reinterpret(Float32, sm)
        end
    end
end

function pack_q8!(xq, x, K)
    nslot = length(x) ÷ K
    length(xq) >= nslot * K || throw(DimensionMismatch("xq holds $(length(xq)) floats, needs $(nslot * K)"))
    pack_q8_kernel!(AMDGPU.ROCBackend(), (PACK_WG, 1))(xq, x, Val(K); ndrange = (cld(K ÷ 4, PACK_WG) * PACK_WG, nslot))
    return xq
end

function proto_case(name)
    f = read_gguf(joinpath(MODELS, GEMMA))
    wh, dt, K, M = load_expert_weights(f, name)
    @assert dt === :Q4_0
    rng = MersenneTwister(7)
    xh = randn(rng, Float32, K)
    xf = ROCArray(xh)
    xq = ROCArray(pack_q8(xh))
    ids = ROCArray(Int32[0])
    yf = AMDGPU.zeros(Float32, M)
    yq = AMDGPU.zeros(Float32, M)
    ws = [ROCArray(wh) for _ in 1:cld(256 << 20, sizeof(wh))]
    fl = i -> matvec_gather!(Q4_0Format(), yf, ws[i], xf, ids, K, M, 0)
    it = i -> AnviLLM.launch_mv_id!(Q40Int(), yq, ws[i], xq, ids, K, M, 0)
    fl(1); it(1); AMDGPU.synchronize()
    a, c = Array(yf), Array(yq)
    nf, nq = findall(!isfinite, a), findall(!isfinite, c)
    (isempty(nf) && isempty(nq)) || println("  NON-FINITE rows: float ", length(nf), " ", first(nf, 5), "  int ", length(nq), " ", first(nq, 5))
    zf, zq = count(iszero, a), count(iszero, c)
    (iszero(zf) && iszero(zq)) || println("  ZERO rows: float ", zf, " of ", M, "  int ", zq, " of ", M)
    err = maximum(abs.(c .- a)) / maximum(abs.(a))
    println("$name (K=$K M=$M): int-vs-float max rel diff ", round(err, sigdigits = 3))
    for (label, g) in (("float", fl), ("int8 ", it))
        warm(); tc = timeit(g, length(ws))
        warm(); th = timeit(_ -> g(1), 1)
        println("  $label  cold ", round(tc, digits = 2), "  hot ", round(th, digits = 2), " us")
    end
    return nothing
end

function proto_main()
    println(AMDGPU.device())
    for name in ("blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_q.weight", "blk.0.attn_output.weight")
        proto_case(name)
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && proto_main()
