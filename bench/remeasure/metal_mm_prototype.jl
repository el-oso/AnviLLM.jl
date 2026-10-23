# Prototypes, not used by AnviLLM: Q4_K × Float32 matrix products for prompt chunks on Metal,
# with SIMD-group matrices (8 × 8) and with Metal 4 tensor operations, each checked against
# `matmul!` (which on Metal runs one matvec per column) and timed beside it and beside the
# chunks of `COLS_MAX` columns that `prefill!` runs on backends without `mma_tile`
# (`matvec_cols!`).
#
#   julia --project=<env with AnviLLM, Metal> bench/remeasure/metal_mm_prototype.jl MODEL.gguf [tensor] [T]
#
# Every kernel runs threadgroups of 128 threads (4 SIMD-groups) and needs M and T to be
# multiples of its tile. `q4k_mm!`: a 32-row × 32-column tile of Y = W X per threadgroup; per
# 32 values of K it dequantizes the tile's 32 × 32 weights and copies the 32 × 32 activations
# into threadgroup memory, and each SIMD-group accumulates a 16 × 16 quarter of the tile as
# 2 × 2 8 × 8 matrices.
using AnviLLM, GGUFForge, Metal, Statistics, Printf

const BM = 32
const BN = 32
const BK = 32

@inline function scale_min(w, sb0, j)
    q(i) = w[sb0 + 4 + i + 1]   # the 12 scale bytes start at byte 4 of the superblock
    if j < 4
        return q(j) & 0x3f, q(j + 4) & 0x3f
    else
        return (q(j + 4) & 0x0f) | ((q(j - 4) >> 6) << 4), (q(j + 4) >> 4) | ((q(j) >> 6) << 4)
    end
end

function q4k_mm!(y, w, x, K, M)
    tid = Int(thread_position_in_threadgroup().x) - 1
    sg = tid ÷ 32
    m0 = (Int(threadgroup_position_in_grid().x) - 1) * BM
    t0 = (Int(threadgroup_position_in_grid().y) - 1) * BN
    Wt = MtlThreadGroupArray(Float32, (BM, BK))
    Xt = MtlThreadGroupArray(Float32, (BK, BN))
    sr = (sg ÷ 2) * 16
    sc = (sg % 2) * 16
    c00 = c01 = c10 = c11 = Metal.simdgroup_matrix_init_filled(0.0f0)
    nsb = K ÷ 256
    # This thread's share of the tile loads: row (or column) `tid ÷ 4`, 8 values from `l0`.
    r = tid ÷ 4
    l0 = (tid % 4) * 8
    k0 = 0
    while k0 < K
        # Weights: row m0 + r, values k0 + l0 .. k0 + l0 + 7 (one 32-value sub-block of Q4_K).
        sb, within = divrem(k0, 256)
        j = within ÷ 32
        sb0 = ((m0 + r) * nsb + sb) * 144
        d = Float32(reinterpret(Float16, UInt16(w[sb0 + 1]) | (UInt16(w[sb0 + 2]) << 8)))
        dmin = Float32(reinterpret(Float16, UInt16(w[sb0 + 3]) | (UInt16(w[sb0 + 4]) << 8)))
        s, mn = scale_min(w, sb0, j)
        a = d * Float32(s)
        b = dmin * Float32(mn)
        qb = sb0 + 16 + 32 * (j ÷ 2) + l0
        for i in 1:8
            byte = w[qb + i]
            q = iseven(j) ? byte & 0x0f : byte >> 4
            Wt[r + 1, l0 + i] = a * Float32(q) - b
        end
        # Activations: column t0 + r, values k0 + l0 .. k0 + l0 + 7.
        for i in 1:8
            Xt[l0 + i, r + 1] = x[(t0 + r) * K + k0 + l0 + i]
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        for kk in 0:8:(BK - 8)
            a0 = simdgroup_load(Wt, (sr + 1, kk + 1))
            a1 = simdgroup_load(Wt, (sr + 9, kk + 1))
            b0 = simdgroup_load(Xt, (kk + 1, sc + 1))
            b1 = simdgroup_load(Xt, (kk + 1, sc + 9))
            c00 = simdgroup_multiply_accumulate(a0, b0, c00)
            c01 = simdgroup_multiply_accumulate(a0, b1, c01)
            c10 = simdgroup_multiply_accumulate(a1, b0, c10)
            c11 = simdgroup_multiply_accumulate(a1, b1, c11)
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        k0 += BK
    end
    Y = reshape(y, M, length(y) ÷ M)
    simdgroup_store(c00, Y, (m0 + sr + 1, t0 + sc + 1))
    simdgroup_store(c01, Y, (m0 + sr + 1, t0 + sc + 9))
    simdgroup_store(c10, Y, (m0 + sr + 9, t0 + sc + 1))
    simdgroup_store(c11, Y, (m0 + sr + 9, t0 + sc + 9))
    return
end


# The same product with a `TM` × `TN` tile per threadgroup (each SIMD-group a `TM/2` × `TN/2`
# quarter, as `TM/16` × `TN/16` 8 × 8 matrices), threadgroup tiles of element type `E` and
# accumulators of type `A` (Float32 and Float32, Float16 and Float16, or Float16 and
# Float32, the mixed product MSL provides).
@inline function mma_step(c, as, bs, ::Val{NR}, ::Val{NC}) where {NR, NC}
    return ntuple(Val(NR * NC)) do ij
        i = (ij - 1) % NR + 1
        j = (ij - 1) ÷ NR + 1
        simdgroup_multiply_accumulate(as[i], bs[j], c[ij])
    end
end

# Float16 inputs and a Float32 accumulator, as MSL's simdgroup_multiply_accumulate allows
# (Metal.jl wraps only the single-type forms).
@inline mma_mixed(a::NTuple{64, VecElement{Float16}}, b::NTuple{64, VecElement{Float16}}, c::NTuple{64, VecElement{Float32}}) =
    ccall(
    "extern air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32", llvmcall, NTuple{64, VecElement{Float32}},
    (NTuple{64, VecElement{Float16}}, NTuple{64, VecElement{Float16}}, NTuple{64, VecElement{Float32}}), a, b, c
)
@inline mma_step(c::NTuple{N, NTuple{64, VecElement{Float32}}}, as::NTuple{NR, NTuple{64, VecElement{Float16}}}, bs, ::Val{NR}, ::Val{NC}) where {N, NR, NC} =
    ntuple(ij -> mma_mixed(as[(ij - 1) % NR + 1], bs[(ij - 1) ÷ NR + 1], c[ij]), Val(NR * NC))

function q4k_mm_tiled!(y, w, x, K, M, ::Val{TM}, ::Val{TN}, ::Type{E}, ::Type{A}) where {TM, TN, E, A}
    NR = TM ÷ 16
    NC = TN ÷ 16
    tid = Int(thread_position_in_threadgroup().x) - 1
    sg = tid ÷ 32
    m0 = (Int(threadgroup_position_in_grid().x) - 1) * TM
    t0 = (Int(threadgroup_position_in_grid().y) - 1) * TN
    Wt = MtlThreadGroupArray(E, (TM, BK))
    Xt = MtlThreadGroupArray(E, (BK, TN))
    sr = (sg ÷ 2) * (TM ÷ 2)
    sc = (sg % 2) * (TN ÷ 2)
    c = ntuple(_ -> Metal.simdgroup_matrix_init_filled(zero(A)), Val((TM ÷ 16) * (TN ÷ 16)))
    nsb = K ÷ 256
    VW = TM * BK ÷ 128          # weights per thread and step
    VX = TN * BK ÷ 128          # activations per thread and step
    rw, lw = divrem(tid * VW, BK)
    cx, lx = divrem(tid * VX, BK)
    k0 = 0
    while k0 < K
        sb, within = divrem(k0, 256)
        j = within ÷ 32
        sb0 = ((m0 + rw) * nsb + sb) * 144
        d = Float32(reinterpret(Float16, UInt16(w[sb0 + 1]) | (UInt16(w[sb0 + 2]) << 8)))
        dmin = Float32(reinterpret(Float16, UInt16(w[sb0 + 3]) | (UInt16(w[sb0 + 4]) << 8)))
        s, mn = scale_min(w, sb0, j)
        a = d * Float32(s)
        b = dmin * Float32(mn)
        qb = sb0 + 16 + 32 * (j ÷ 2) + lw
        for i in 1:VW
            byte = w[qb + i]
            q = iseven(j) ? byte & 0x0f : byte >> 4
            Wt[rw + 1, lw + i] = E(a * Float32(q) - b)
        end
        for i in 1:VX
            Xt[lx + i, cx + 1] = E(x[(t0 + cx) * K + k0 + lx + i])
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        for kk in 0:8:(BK - 8)
            as = ntuple(i -> simdgroup_load(Wt, (sr + 8 * (i - 1) + 1, kk + 1)), Val(TM ÷ 16))
            bs = ntuple(j -> simdgroup_load(Xt, (kk + 1, sc + 8 * (j - 1) + 1)), Val(TN ÷ 16))
            c = mma_step(c, as, bs, Val(TM ÷ 16), Val(TN ÷ 16))
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        k0 += BK
    end
    # Through threadgroup memory (reused), since `y` is Float32 and `E` may not be.
    Ct = MtlThreadGroupArray(A, (TM, TN))
    for ij in 1:(NR * NC)
        i = (ij - 1) % NR + 1
        jj = (ij - 1) ÷ NR + 1
        simdgroup_store(c[ij], Ct, (sr + 8 * (i - 1) + 1, sc + 8 * (jj - 1) + 1))
    end
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    for e in (tid + 1):128:(TM * TN)
        rr, cc = divrem(e - 1, TM)
        y[(t0 + rr) * M + m0 + cc + 1] = Float32(Ct[cc + 1, rr + 1])
    end
    return
end

# The product with Metal 4 tensor operations (`Metal.TensorOpsMatmul2D`, MSL's
# `tensor_ops::matmul2d`), as llama.cpp's `kernel_mul_mm` does when the device has them: per
# 32 values of K the threadgroup dequantizes its `TM` × 32 weights into threadgroup memory as
# Float16, and the operation multiplies them by the activations read from device memory as
# Float32, adding into a `TM` × `TN` Float32 tile in threadgroup memory (llama.cpp keeps that
# tile in registers as a cooperative tensor, which Metal.jl does not provide).
function q4k_mm_tensor!(y, w, x, K, M, T, ::Val{TM}, ::Val{TN}, ::Val{RELAXED}) where {TM, TN, RELAXED}
    tid = Int(thread_position_in_threadgroup().x) - 1
    m0 = (Int(threadgroup_position_in_grid().x) - 1) * TM
    t0 = (Int(threadgroup_position_in_grid().y) - 1) * TN
    Wt = MtlThreadGroupArray(Float16, (TM, BK))
    Ct = MtlThreadGroupArray(Float32, (TM, TN))
    for e in (tid + 1):128:(TM * TN)
        Ct[e] = 0.0f0
    end
    tW = Metal.MtlInlineTensor(Wt)
    tC = Metal.MtlInlineTensor(Ct)
    tX = Metal.MtlInlineTensor(x, (K, T))
    op = Metal.TensorOpsMatmul2D(Metal.matmul2d_descriptor(TM, TN, BK; relaxed_precision = RELAXED, mode = Metal.matmul2d_multiply_accumulate), Val(4))
    nsb = K ÷ 256
    VW = TM * BK ÷ 128
    rw, lw = divrem(tid * VW, BK)
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    k0 = 0
    while k0 < K
        sb, within = divrem(k0, 256)
        j = within ÷ 32
        sb0 = ((m0 + rw) * nsb + sb) * 144
        d = Float32(reinterpret(Float16, UInt16(w[sb0 + 1]) | (UInt16(w[sb0 + 2]) << 8)))
        dmin = Float32(reinterpret(Float16, UInt16(w[sb0 + 3]) | (UInt16(w[sb0 + 4]) << 8)))
        s, mn = scale_min(w, sb0, j)
        a = d * Float32(s)
        b = dmin * Float32(mn)
        qb = sb0 + 16 + 32 * (j ÷ 2) + lw
        for i in 1:VW
            byte = w[qb + i]
            q = iseven(j) ? byte & 0x0f : byte >> 4
            Wt[rw + 1, lw + i] = Float16(a * Float32(q) - b)
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        op(tW, view(tX, (k0 + 1, t0 + 1), (BK, TN)), tC)
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        k0 += BK
    end
    for e in (tid + 1):128:(TM * TN)
        rr, cc = divrem(e - 1, TM)
        y[(t0 + rr) * M + m0 + cc + 1] = Ct[cc + 1, rr + 1]
    end
    return
end

# The same with the Float32 tile in `y` itself (device memory, zeroed beforehand), so that
# tiles larger than threadgroup memory holds can be tried.
function q4k_mm_tensor_dev!(y, w, x, K, M, T, ::Val{TM}, ::Val{TN}, ::Val{RELAXED}) where {TM, TN, RELAXED}
    tid = Int(thread_position_in_threadgroup().x) - 1
    m0 = (Int(threadgroup_position_in_grid().x) - 1) * TM
    t0 = (Int(threadgroup_position_in_grid().y) - 1) * TN
    Wt = MtlThreadGroupArray(Float16, (TM, BK))
    tW = Metal.MtlInlineTensor(Wt)
    tC = view(Metal.MtlInlineTensor(y, (M, T)), (m0 + 1, t0 + 1), (TM, TN))
    tX = Metal.MtlInlineTensor(x, (K, T))
    op = Metal.TensorOpsMatmul2D(Metal.matmul2d_descriptor(TM, TN, BK; relaxed_precision = RELAXED, mode = Metal.matmul2d_multiply_accumulate), Val(4))
    nsb = K ÷ 256
    VW = TM * BK ÷ 128
    rw, lw = divrem(tid * VW, BK)
    k0 = 0
    while k0 < K
        sb, within = divrem(k0, 256)
        j = within ÷ 32
        sb0 = ((m0 + rw) * nsb + sb) * 144
        d = Float32(reinterpret(Float16, UInt16(w[sb0 + 1]) | (UInt16(w[sb0 + 2]) << 8)))
        dmin = Float32(reinterpret(Float16, UInt16(w[sb0 + 3]) | (UInt16(w[sb0 + 4]) << 8)))
        s, mn = scale_min(w, sb0, j)
        a = d * Float32(s)
        b = dmin * Float32(mn)
        qb = sb0 + 16 + 32 * (j ÷ 2) + lw
        for i in 1:VW
            byte = w[qb + i]
            q = iseven(j) ? byte & 0x0f : byte >> 4
            Wt[rw + 1, lw + i] = Float16(a * Float32(q) - b)
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        op(tW, view(tX, (k0 + 1, t0 + 1), (BK, TN)), tC)
        threadgroup_barrier(Metal.MemoryFlagThreadGroup | Metal.MemoryFlagDevice)
        k0 += BK
    end
    return
end
path = ARGS[1]
name = get(ARGS, 2, "blk.0.ffn_gate.weight")
T = parse(Int, get(ARGS, 3, "512"))
f = read_gguf(path)
wq = AnviLLM.QWeight(f, name, MtlArray)
wq.fmt isa AnviLLM.Q4KFormat || error("$name is not Q4_K")
K, M = wq.K, wq.M
@assert M % BM == 0 && T % BN == 0
wbytes = MtlArray(GGUFForge.raw_tensor_bytes(f, name))
x = MtlArray(Float32.(sin.(1:(K * T)) .* 0.5))
yref = Metal.zeros(Float32, M * T)
y = Metal.zeros(Float32, M * T)
ycols = Metal.zeros(Float32, M * T)

ref!() = AnviLLM.matmul!(yref, wq.data, x, wq.fmt, K, M)
proto!() = @metal threads = 128 groups = (M ÷ BM, T ÷ BN) q4k_mm!(y, wbytes, x, K, M)
C = AnviLLM.COLS_MAX
cols!() = foreach(0:C:(T - 1)) do t
    AnviLLM.matvec_cols!(view(ycols, (t * M + 1):((t + C) * M)), wq, view(x, (t * K + 1):((t + C) * K)), C)
end

function timed(f)
    f(); Metal.synchronize()
    ts = map(1:5) do _
        t0 = time_ns(); f(); Metal.synchronize(); (time_ns() - t0) / 1.0e3
    end
    return median(ts)
end
ta, tb, tc = timed(ref!), timed(proto!), timed(cols!)
r, p, c = Array(yref), Array(y), Array(ycols)
relerr(a) = maximum(abs.(a .- r)) / maximum(abs.(r))
flops = 2.0 * M * K * T
@printf("%s, Q4_K, K = %d, M = %d, T = %d columns\n", name, K, M, T)
@printf("matmul! (matvec per column):   %9.0f µs  %6.2f TFLOP/s\n", ta, flops / ta / 1.0e6)
@printf("matvec_cols! in chunks of %d:   %9.0f µs  %6.2f TFLOP/s  max rel. diff %.2e\n", C, tc, flops / tc / 1.0e6, relerr(c))
@printf("SIMD-group matrix prototype:   %9.0f µs  %6.2f TFLOP/s  max rel. diff %.2e\n", tb, flops / tb / 1.0e6, relerr(p))
for (TM, TN, E, A) in ((64, 32, Float32, Float32), (64, 64, Float32, Float32), (64, 64, Float16, Float16), (64, 64, Float16, Float32), (64, 32, Float16, Float32), (32, 64, Float16, Float32))
    y2 = Metal.zeros(Float32, M * T)
    run!() = @metal threads = 128 groups = (M ÷ TM, T ÷ TN) q4k_mm_tiled!(y2, wbytes, x, K, M, Val(TM), Val(TN), E, A)
    tt = timed(run!)
    @printf("tiled %2d x %2d, %-7s tiles, %-7s sums: %9.0f µs  %6.2f TFLOP/s  max rel. diff %.2e\n", TM, TN, E, A, tt, flops / tt / 1.0e6, relerr(Array(y2)))
end
for (TM, TN, RELAXED) in ((64, 32, false), (64, 64, false), (32, 64, false), (64, 64, true))
    y3 = Metal.zeros(Float32, M * T)
    run!() = @metal threads = 128 groups = (M ÷ TM, T ÷ TN) q4k_mm_tensor!(y3, wbytes, x, K, M, T, Val(TM), Val(TN), Val(RELAXED))
    tt = timed(run!)
    @printf("tensor ops %2d x %2d%s:  %9.0f µs  %6.2f TFLOP/s  max rel. diff %.2e\n", TM, TN, RELAXED ? ", relaxed" : "", tt, flops / tt / 1.0e6, relerr(Array(y3)))
end
for (TM, TN, RELAXED) in ((64, 64, true), (64, 128, true), (128, 64, true), (128, 128, true), (64, 128, false))
    y4 = Metal.zeros(Float32, M * T)
    run!() = (fill!(y4, 0.0f0); @metal threads = 128 groups = (M ÷ TM, T ÷ TN) q4k_mm_tensor_dev!(y4, wbytes, x, K, M, T, Val(TM), Val(TN), Val(RELAXED)))
    tt = timed(run!)
    @printf("tensor ops %3d x %3d%s, sums in y:  %9.0f µs  %6.2f TFLOP/s  max rel. diff %.2e\n", TM, TN, RELAXED ? ", relaxed" : "", tt, flops / tt / 1.0e6, relerr(Array(y4)))
end
