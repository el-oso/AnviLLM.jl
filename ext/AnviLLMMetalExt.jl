# Metal extension (Apple GPUs): the SIMD-group width, cross-lane reductions and lane
# exchanges by SIMD-group shuffles, the device memory left to allocate, and the matrix
# products of prompt chunks by Metal 4 tensor operations (`has_chunk_matmul`).
#
# The other backend hooks keep their generic fallbacks. `mma_tile` is not provided: Metal's
# SIMD-group matrices are 8 × 8 values whose distribution over the lanes is opaque (they are
# only loaded from and stored to memory), not `mma_tile`'s 16 × 16 tile held as 8 values per
# lane, so the kernels other than `matmul!` take their paths without matrix instructions.
# There are no recorded steps (`has_graphs`) and no persistent kernels (`has_grid_sync`):
# Metal does not guarantee that the threadgroups of one dispatch run concurrently, which a
# grid-wide wait needs.
#
# Kernels that use, after a `@synchronize`, a value computed before it are miscompiled on
# Metal with Metal.jl 1.12.0-DEV (main at e40ff729), Apple M6, macOS 27.0.1:
# KernelAbstractions' bounds-checked segments leave LLVM phi nodes with an `undef` incoming
# value, and the compiled kernel behaves as if every thread took it: each workgroup of
# `greedy!`'s first kernel writes slot 1. The AIR Metal.jl passes on still holds those phis
# intact (as far as LLVM reads it back), which points to Metal's own compiler. Replacing the
# `undef` incoming values with zero in Metal.jl's `finish_ir!` (a valid refinement) avoids it;
# `__init__` checks for it.
module AnviLLMMetalExt

using AnviLLM: AnviLLM
using AnviLLM.KernelAbstractions: @kernel, @index, @localmem, @synchronize, synchronize
using Metal: Metal, MetalBackend, @metal, MtlThreadGroupArray, MtlDeviceArray, MtlInlineTensor, AS, TensorOpsMatmul2D, matmul2d_descriptor, matmul2d_multiply_accumulate,
    thread_position_in_threadgroup, threadgroup_position_in_grid, threadgroup_barrier

# Each workgroup writes, after a barrier, a value it computed before it: workgroup `g` stores
# `g` in slot `g`. With the miscompilation above, every workgroup writes slot 1.
@kernel function barrier_probe!(out, ::Val{WG}) where {WG}
    li = @index(Local, Linear)
    g = @index(Group, Linear)
    buf = @localmem Float32 (WG,)
    buf[li] = Float32(g)
    @synchronize
    if isone(li)
        out[g] = buf[WG]
    end
end

# The probe's failure, if it failed. Julia only logs an error thrown by an extension's
# `__init__` and goes on loading, with this extension's methods already defined, so
# `free_device_memory`, which `load_model` calls before it uploads anything, throws it again.
const MISCOMPILED = Ref{Union{Nothing, ErrorException}}(nothing)

function __init__()
    Metal.functional() || return
    out = Metal.fill(-1.0f0, 4)
    barrier_probe!(MetalBackend(), 32)(out, Val(32); ndrange = 4 * 32)
    synchronize(MetalBackend())
    got = Array(out)
    got == 1:4 && return nothing
    MISCOMPILED[] = ErrorException(
        "this Metal.jl miscompiles kernels that use a value across @synchronize (a phi node with an " *
            "undef incoming value; see the header of ext/AnviLLMMetalExt.jl), so AnviLLM's kernels would " *
            "give wrong results: four workgroups wrote $got instead of [1.0, 2.0, 3.0, 4.0]"
    )
    throw(MISCOMPILED[])
end

# A threadgroup holds 32 KiB of threadgroup memory (Apple's documented limit); kernels whose
# `@localmem` needs more take their smaller path or throw before launching.
AnviLLM.workgroup_memory_bytes(::MetalBackend) = 32768

# Every Apple GPU runs SIMD-groups of 32 threads.
AnviLLM.default_reduction_width(::MetalBackend) = 32

# Butterfly shuffle reduction of `acc` across the lane's `Lphys`-wide segment, as in the
# AMDGPU extension: segments never straddle a SIMD-group (`Lphys` is capped at the width),
# so XOR masks below `Lphys` pair lanes within one segment. Every lane ends with the
# segment's sum; no threadgroup memory or barrier is used.
@inline function AnviLLM.tree_reduce!(buf, li, plane, Lphys, acc, ::MetalBackend)
    o = Lphys ÷ 2
    while o >= 1
        acc += Metal.simd_shuffle_xor(acc, o)
        o ÷= 2
    end
    return acc
end

@inline AnviLLM.lane_xor(v::Float32, mask, ::MetalBackend) = Metal.simd_shuffle_xor(v, mask)
@inline AnviLLM.lane_xor(v::Float32, ::Val{M}, b::MetalBackend) where {M} = AnviLLM.lane_xor(v, M, b)
AnviLLM.has_lane_xor(::MetalBackend) = true

# Several tokens to a workgroup: one per launch, Ornith-1.5-9B's 512-token prefill spent 130 ms in
# attention on an Apple M6.
AnviLLM.batched_attention(::MetalBackend) = true

# Metal has no 64-bit atomic addition: the low word is added first, and an addition that
# wraps it carries one into the high word, so once every lane has added, the pair holds the
# 64-bit sum (modulo 2^64, as a 64-bit atomic would), whatever the order. Apple GPUs are
# little-endian: the low word comes first.
@inline function AnviLLM.add_mass!(w, d, x::UInt64, ::MetalBackend)
    p = reinterpret(Core.LLVMPtr{UInt32, Metal.AS.ThreadGroup}, pointer(w, d))
    lo = x % UInt32
    old = Metal.atomic_fetch_add_explicit(p, lo)
    hi = (x >> 32) % UInt32 + UInt32(old + lo < old)
    iszero(hi) || Metal.atomic_fetch_add_explicit(p + 4, hi)
    return nothing
end

# One slot's Q4_K and Q6_K matvecs and Q4_K gate+up pairs run in the llama.cpp-shaped kernels
# below (`single_matvec!`, `pair_matvec!`), so `mv_id!`'s and `mv_id2!`'s lane and row traits
# keep their generic values here: they only shape products of several slots.

# --- One-slot Q4_K matvecs in the structure of llama.cpp's kernel_mul_mv_q4_K_f32 ----------

# A SIMD-group takes two rows (`q4k_rows`); its lanes split into 4 groups of 8, group `ix`
# taking blocks `ix, ix + 4, ...`, and lane `it` of a group 32 of the block's activations (16
# of each half: 8 at `64iq + 8ir` and 8 at `+32`, `iq, ir = divrem(it, 4)`) together with the
# matching quants of both rows, read as 16-bit words, so each activation is read once for
# both. A threadgroup holds `MV4_SG` SIMD-groups. The sums use ggml's arrangement: the low and
# high nibbles of a 16-bit word scaled apart (`1/256`, `1/16`), and the minima as
# `dmin * min * sum(x)`.
const MV4_SG = 2

@inline function q4k_scales(w16, u, iq)
    s0 = unsafe_load(w16, u + 2 + iq + 1)
    s2 = unsafe_load(w16, u + 2 + iq + 3)
    s4 = unsafe_load(w16, u + 2 + iq + 5)
    a = s0 & 0x3f3f
    b = s2 & 0x3f3f
    c = ((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)
    d = ((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)
    lo(v) = Float32(v & 0x00ff)
    hi(v) = Float32(v >> 8)
    return (lo(a), hi(a), lo(b), hi(b), lo(c), hi(c), lo(d), hi(d))
end

# Row `row` (of expert `e`) times the lane's activations of block `ib`: the lane's part of the
# row's dot product with that block, `w16` the weights as 16-bit words.
@inline function q4k_block_dot(w16, e, M, nb, row, ib, iq, ir, yl, yh, s1, s2, s3, s4)
    u = ((e * M + row) * nb + ib) * 72   # 16-bit words of the block (144 bytes)
    d = Float32(reinterpret(Float16, unsafe_load(w16, u + 1)))
    dmin = Float32(reinterpret(Float16, unsafe_load(w16, u + 2)))
    sc = q4k_scales(w16, u, iq)
    q1 = u + 8 + 16 * iq + 4 * ir
    a1 = (0.0f0, 0.0f0, 0.0f0, 0.0f0)
    a2 = (0.0f0, 0.0f0, 0.0f0, 0.0f0)
    for i in 0:3
        v1 = unsafe_load(w16, q1 + i + 1)
        v2 = unsafe_load(w16, q1 + 32 + i + 1)
        a1 = (
            muladd(yl[2i + 1], Float32(v1 & 0x000f), a1[1]), muladd(yl[2i + 2], Float32(v1 & 0x0f00), a1[2]),
            muladd(yl[2i + 9], Float32(v1 & 0x00f0), a1[3]), muladd(yl[2i + 10], Float32(v1 & 0xf000), a1[4]),
        )
        a2 = (
            muladd(yh[2i + 1], Float32(v2 & 0x000f), a2[1]), muladd(yh[2i + 2], Float32(v2 & 0x0f00), a2[2]),
            muladd(yh[2i + 9], Float32(v2 & 0x00f0), a2[3]), muladd(yh[2i + 10], Float32(v2 & 0xf000), a2[4]),
        )
    end
    return d * (
        (a1[1] + a1[2] / 256.0f0) * sc[1] + (a1[3] + a1[4] / 256.0f0) * sc[2] / 16.0f0 +
            (a2[1] + a2[2] / 256.0f0) * sc[5] + (a2[3] + a2[4] / 256.0f0) * sc[6] / 16.0f0
    ) - dmin * (s1 * sc[3] + s2 * sc[4] + s3 * sc[7] + s4 * sc[8])
end

# The rows a SIMD-group takes: two consecutive rows of `w1` (`PAIR` false), or the same row of
# `w1` and of `w2` (`PAIR` true, gate and up), as (matrix, expert, row) for each.
@inline q4k_rows(::Val{false}, w1, w2, e1, e2, gs, M) = ((w1, e1, min(2gs, M - 1)), (w1, e1, min(2gs + 1, M - 1)))
@inline q4k_rows(::Val{true}, w1, w2, e1, e2, gs, M) = ((w1, e1, min(gs, M - 1)), (w2, e2, min(gs, M - 1)))

@inline function q4k_store!(::Val{false}, y1, y2, epi, gs, M, s)
    2gs < M && (y1[2gs + 1] = s[1])
    2gs + 1 < M && (y1[2gs + 2] = s[2])
    return nothing
end
@inline function q4k_store!(::Val{true}, y1, y2, ::Nothing, gs, M, s)
    if gs < M
        y1[gs + 1] = s[1]
        y2[gs + 1] = s[2]
    end
    return nothing
end
@inline function q4k_store!(::Val{true}, y1, y2, epi, gs, M, s)
    gs < M && (y1[gs + 1] = epi(s[1], s[2]))
    return nothing
end

function q4k_mv_kernel!(y1, y2, w1, w2, x, ids, epi, halves, ::Val{K}, ::Val{M}, ::Val{PAIR}) where {K, M, PAIR}
    lane = Int(Metal.thread_index_in_simdgroup()) - 1
    sg = Int(Metal.simdgroup_index_in_threadgroup()) - 1
    gs = (Int(threadgroup_position_in_grid().x) - 1) * MV4_SG + sg
    nb = K ÷ 256
    ix, it = divrem(lane, 8)
    iq, ir = divrem(it, 4)
    e1, e2 = AnviLLM.expert_pair(halves, Int(ids[1]))
    rows = q4k_rows(Val(PAIR), w1, w2, e1, e2, gs, M)
    # The rows' first and last words, behind ordinary bounds checks: an expert id past the
    # weights traps here instead of reading past them below.
    for (w, e, row) in rows
        checkbounds(w, (e * M + row) * nb * 36 + 1)
        checkbounds(w, (e * M + row + 1) * nb * 36)
    end
    ptrs = map(((w, e, row),) -> (reinterpret(Core.LLVMPtr{UInt16, Metal.AS.Device}, pointer(w)), e, row), rows)
    acc = (0.0f0, 0.0f0)
    ib = ix
    while ib < nb
        y0 = ib * 256 + 64 * iq + 8 * ir
        yl = ntuple(i -> x[y0 + (i <= 8 ? i : i + 24)], Val(16))
        yh = ntuple(i -> x[y0 + 128 + (i <= 8 ? i : i + 24)], Val(16))
        s1 = sum(ntuple(i -> yl[i], Val(8)))
        s2 = sum(ntuple(i -> yl[8 + i], Val(8)))
        s3 = sum(ntuple(i -> yh[i], Val(8)))
        s4 = sum(ntuple(i -> yh[8 + i], Val(8)))
        acc = let acc = acc, yl = yl, yh = yh, s1 = s1, s2 = s2, s3 = s3, s4 = s4, ib = ib
            ntuple(Val(2)) do j
                w16, e, row = ptrs[j]
                acc[j] + q4k_block_dot(w16, e, M, nb, row, ib, iq, ir, yl, yh, s1, s2, s3, s4)
            end
        end
        ib += 4
    end
    sums = map(acc) do s
        o = 16
        while o >= 1
            s += Metal.simd_shuffle_xor(s, o)
            o ÷= 2
        end
        s
    end
    iszero(lane) && q4k_store!(Val(PAIR), y1, y2, epi, gs, M, sums)
    return nothing
end

function AnviLLM.single_matvec!(::AnviLLM.Q4KFormat, y, w, x, ids, K, M, ::MetalBackend)
    isone(length(ids)) || return false
    @metal threads = 32 * MV4_SG groups = cld(M, 2MV4_SG) q4k_mv_kernel!(y, y, w, w, x, ids, nothing, Val(false), Val(K), Val(M), Val(false))
    return true
end

function AnviLLM.pair_matvec!(::AnviLLM.Q4KFormat, y1, y2, w1, w2, x, ids, K, M, epi, halves, ::MetalBackend)
    isone(length(ids)) || return false
    @metal threads = 32 * MV4_SG groups = cld(M, MV4_SG) q4k_mv_kernel!(y1, y2, w1, w2, x, ids, epi, halves, Val(K), Val(M), Val(true))
    return true
end

# One-slot Q6_K in the structure of llama.cpp's kernel_mul_mv_q6_K_f32: a SIMD-group takes
# two rows, its lanes in pairs taking blocks `ix, ix + 2, ...` (`ix` the lane's parity), lane
# pair `tid` 16 of a block's activations (4 from each quarter, at `128ip + 4il`) with the
# matching 6-bit quants of both rows, read as bytes.
function q6k_mv_kernel!(y, w, x, ids, ::Val{K}, ::Val{M}) where {K, M}
    lane = Int(Metal.thread_index_in_simdgroup()) - 1
    sg = Int(Metal.simdgroup_index_in_threadgroup()) - 1
    gs = (Int(threadgroup_position_in_grid().x) - 1) * MV4_SG + sg
    nb = K ÷ 256
    tid, ix = divrem(lane, 2)
    ip, il = divrem(tid, 8)
    l0 = 4il
    is = 8ip + l0 ÷ 16
    e = Int(ids[1])
    rows = (min(2gs, M - 1), min(2gs + 1, M - 1))
    # The rows' first and last bytes, behind ordinary bounds checks: an expert id past the
    # weights traps here instead of reading past them below.
    for row in rows
        checkbounds(w, (e * M + row) * nb * 210 + 1)
        checkbounds(w, (e * M + row + 1) * nb * 210)
    end
    p = reinterpret(Core.LLVMPtr{UInt8, Metal.AS.Device}, pointer(w))
    acc = (0.0f0, 0.0f0)
    i = ix
    while i < nb
        y0 = i * 256 + 128ip + l0
        yl = ntuple(k -> x[y0 + 32 * ((k - 1) % 4) + (k - 1) ÷ 4 + 1], Val(16))
        acc = let acc = acc, yl = yl, i = i
            ntuple(Val(2)) do j
                b = ((e * M + min(2gs + j - 1, M - 1)) * nb + i) * 210
                q1 = b + 64ip + l0
                qh = b + 128 + 32ip + l0
                sc = b + 192 + is
                d = Float32(reinterpret(Float16, UInt16(unsafe_load(p, b + 209)) | (UInt16(unsafe_load(p, b + 210)) << 8)))
                s = (0.0f0, 0.0f0, 0.0f0, 0.0f0)
                for l in 0:3
                    a = unsafe_load(p, q1 + l + 1)
                    c = unsafe_load(p, q1 + 32 + l + 1)
                    h = unsafe_load(p, qh + l + 1)
                    v(q) = Float32(reinterpret(Int8, q)) - 32.0f0
                    s = (
                        muladd(yl[4l + 1], v((a & 0x0f) | ((h & 0x03) << 4)), s[1]),
                        muladd(yl[4l + 2], v((c & 0x0f) | ((h & 0x0c) << 2)), s[2]),
                        muladd(yl[4l + 3], v((a >> 4) | (h & 0x30)), s[3]),
                        muladd(yl[4l + 4], v((c >> 4) | ((h & 0xc0) >> 2)), s[4]),
                    )
                end
                scale(k) = Float32(reinterpret(Int8, unsafe_load(p, sc + k + 1)))
                acc[j] + d * (s[1] * scale(0) + s[2] * scale(2) + s[3] * scale(4) + s[4] * scale(6))
            end
        end
        i += 2
    end
    sums = map(acc) do s
        o = 16
        while o >= 1
            s += Metal.simd_shuffle_xor(s, o)
            o ÷= 2
        end
        s
    end
    if iszero(lane)
        2gs < M && (y[2gs + 1] = sums[1])
        2gs + 1 < M && (y[2gs + 2] = sums[2])
    end
    return nothing
end

function AnviLLM.single_matvec!(::AnviLLM.Q6KFormat, y, w, x, ids, K, M, ::MetalBackend)
    isone(length(ids)) || return false
    @metal threads = 32 * MV4_SG groups = cld(M, 2MV4_SG) q6k_mv_kernel!(y, w, x, ids, Val(K), Val(M))
    return true
end

# --- Matrix products of a prompt chunk: Metal 4 tensor operations --------------------------

# On a device with Metal 4 tensor operations, `matmul!` multiplies the activations it packed
# (`Float16` parts in pass order, see src/quant/matmul.jl) by the weights with MSL's
# `tensor_ops::matmul2d` in full precision. A threadgroup (`mmt_shape`: at most `MMT_THREADS`
# threads) takes `MMT_TM` weight rows by up to `MMT_TN` columns; per `MMT_BK` values of K it
# dequantizes its rows' chunks into threadgroup memory as `P` `Float16` parts, in pass order
# (`chunk_values!`), and the operation adds their products with the parts of the columns'
# packed activations, read from device memory, to `Float32` sums held in the threads'
# registers (a cooperative destination tensor, as llama.cpp's kernel_mul_mm keeps them),
# stored to `y` at the end. With two parts it adds the products of the parts `mma_parts_sum`
# takes (both first parts, and each first part with the other's second). Partial tiles (rows
# past M, columns past T) are zero weights and columns the operation does not read; neither
# is stored.
const MMT_TM = 64
const MMT_TN = 256
const MMT_BK = 64
const MMT_THREADS = 256
# Measured on an Apple M6 (Ornith-1.5-9B, 512 columns, one part, best of 3 rounds,
# bench/remeasure/metal_matmul_tiles.jl): 64 × 256 with 256 threads takes ffn_gate in 3.6 ms,
# ffn_down 4.2 ms and attn_qkv 2.7 ms; 64 × 128 with 256 threads 3.5, 4.8 and 3.0; 64 × 128
# with 128 threads 3.5, 5.6 and 3.5; 32 × 128 with 128 threads 3.7, 5.8 and 3.1; 128 × 256 or
# 64 × 512 with 512 threads 4.5, 5.2–5.5 and 3.2–3.4. With the sums in threadgroup memory
# (32 × 128, 128 threads, the most that memory holds beside the weights) the products take
# 4.6, 5.6 and 3.8. With `Float16` operands the operation's relaxed precision gives the same
# sums in the same time (metal_matmul_relaxed.jl); metal_matmul_split.jl times the products
# and the dequantization apart.

# The columns and threads of a threadgroup for a product of `T` columns: a tile costs about
# as much however few of its columns are used, so the tile is as narrow as `T` allows, down to
# 32 columns. Measured as above: ffn_gate and ffn_down at 16 columns take 0.56 and 1.12 ms
# with 32 columns per tile against 1.87 and 2.42 with 256; at 64, 0.64 and 1.46 with 64
# against 1.87 and 2.43; at 128, 1.03 and 1.43 with 128 against 1.88 and 2.43.
mmt_shape(T) = T <= 32 ? (32, 128) : T <= 64 ? (64, 128) : T <= 128 ? (128, 256) : (MMT_TN, MMT_THREADS)

# The bytes of cooperative-destination storage each thread holds: the operation's tile of
# sums spread over the threads. `check_storage` checks it against what the device asks.
mmt_store(TN, NT) = 4 * MMT_TM * TN ÷ NT

# The cooperative-destination functions of MetalPerformancePrimitives (macOS 26.2 and later),
# in the form Apple's Metal frontend emits for them (as the AIR of the MPSNDArray framework's
# metallib calls them): the descriptor flattened into its fields where MSL passes it by value
# and by reference to `run`; tensors as inline tensor descriptors (type 2); the activations
# the left operand and the weights the right one in Apple's order, which `apple` swaps from
# `MtlInlineTensor`'s (see `TensorOpsMatmul2D`).
const TOPS_F16 = Int32(0x10000010)
const TOPS_F32 = Int32(0x10000020)
const TOPS_INLINE = Int32(2)
const TOPS_DESTINATION = Int32(2)
apple(d) = matmul2d_descriptor(d.n, d.m, d.k, d.transpose_right, d.transpose_left, d.relaxed_precision, d.matmul_mode)
@inline coop_bytes(d, threads) = ccall(
    "extern __tensorops_impl_matmul2d_op_cooperative_tensor_data_size", llvmcall, Int64,
    (Int32, Int32, Int32, Int32, Int8, Int8, Int8, Int32, Int32, Int32, Int32, Int32),
    TOPS_DESTINATION, d.m, d.n, d.k, d.transpose_left, d.transpose_right, d.relaxed_precision, Int32(d.matmul_mode),
    TOPS_F16, TOPS_F16, TOPS_F32, threads,
)
@inline coop_init!(st, d, threads) = ccall(
    "extern __tensorops_impl_matmul2d_op_cooperative_tensor_init", llvmcall, Cvoid,
    (Int32, Int32, Int32, Int32, Int8, Int8, Int8, Int32, Ptr{Cvoid}, Int32, Int32, Int32, Int32),
    TOPS_DESTINATION, d.m, d.n, d.k, d.transpose_left, d.transpose_right, d.relaxed_precision, Int32(d.matmul_mode),
    st, TOPS_F16, TOPS_F16, TOPS_F32, threads,
)
@inline coop_run!(d, x::MtlInlineTensor, w::MtlInlineTensor, st, threads) = ccall(
    "extern __tensorops_impl_matmul2d_op_run_cooperative_dv_f16_tg_f16_f32_v2", llvmcall, Cvoid,
    (
        Ref{matmul2d_descriptor}, Ref{Metal.TensorDescriptor}, Int32, Int32, Int32, Int32, Int32, Int32,
        Ref{Metal.TensorDescriptor}, Int32, Int32, Int32, Int32, Int32, Int32, Ptr{Cvoid}, Int32,
    ),
    d, x.storage, TOPS_INLINE, Int32(0), Int32(0), Int32(0), Int32(-1), Int32(-1),
    w.storage, TOPS_INLINE, Int32(0), Int32(0), Int32(0), Int32(-1), Int32(-1), st, threads,
)
@inline coop_store!(d, st, y::MtlInlineTensor, threads) = ccall(
    "extern __tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32", llvmcall, Cvoid,
    (Int32, Int32, Int32, Int32, Int8, Int8, Int8, Int32, Ptr{Cvoid}, Ref{Metal.TensorDescriptor}, Int32, Int32, Int32, Int32, Int32),
    TOPS_DESTINATION, d.m, d.n, d.k, d.transpose_left, d.transpose_right, d.relaxed_precision, Int32(d.matmul_mode),
    st, y.storage, TOPS_INLINE, TOPS_F16, TOPS_F16, TOPS_F32, threads,
)

mmt_descriptor(TM, TN, BK) = apple(matmul2d_descriptor(TM, TN, BK; transpose_left = true, mode = matmul2d_multiply_accumulate))

function coop_bytes_kernel!(out, ::Val{TN}, ::Val{NT}) where {TN, NT}
    out[1] = coop_bytes(mmt_descriptor(MMT_TM, TN, MMT_BK), Int32(NT))
    return nothing
end

# The tile shapes whose storage `check_storage` has checked.
const MMT_CHECKED = Set{Tuple{Int, Int}}()
# Throws unless the device asks for at most `mmt_store(TN, NT)` bytes of storage per thread.
function check_storage(TN, NT)
    (TN, NT) in MMT_CHECKED && return nothing
    out = Metal.zeros(Int64, 1)
    @metal threads = 1 coop_bytes_kernel!(out, Val(TN), Val(NT))
    n = only(Array(out))
    n <= mmt_store(TN, NT) || error(lazy"the tensor operation's sums take $n bytes per thread, more than the $(mmt_store(TN, NT)) the kernel holds")
    push!(MMT_CHECKED, (TN, NT))
    return nothing
end

AnviLLM.has_chunk_matmul(::MetalBackend) = Metal.tensor_matmul_capable() && Metal.macos_version() >= v"26.2"

function packed_mm_kernel!(y, w, xp, fmt, T, ldy, yoff, KT, ::Val{K}, ::Val{M}, ::Val{P}, ::Val{TM}, ::Val{TN}, ::Val{BK}, ::Val{NT}) where {K, M, P, TM, TN, BK, NT}
    li = Int(thread_position_in_threadgroup().x)
    gm, gt = Int(threadgroup_position_in_grid().x), Int(threadgroup_position_in_grid().y)
    r0 = (gm - 1) * TM
    t0 = (gt - 1) * TN
    D = mmt_descriptor(TM, TN, BK)
    ST = 4 * TM * TN ÷ NT
    # Each row's `BK` values of the step contiguous: the operation's weight operand transposed.
    wh = MtlThreadGroupArray(Float16, (BK, TM))
    wl = MtlThreadGroupArray(Float16, (BK, P == 2 ? TM : 1))
    ws = AnviLLM.PartsStore{P}(P == 2 ? (wh, wl) : (wh,))
    th = MtlInlineTensor(wh)
    tl = MtlInlineTensor(wl)
    tx = MtlInlineTensor(xp, (KT, P * T))
    nt = min(TN, T - t0)
    CV = AnviLLM.mm_chunk_values(fmt)
    CPS = BK ÷ CV
    NSB = K ÷ AnviLLM.block_elems(fmt)
    nch = AnviLLM.mm_chunks(fmt, K)
    st = Ref{NTuple{ST, UInt8}}()
    GC.@preserve st begin
        sp = Base.unsafe_convert(Ptr{Cvoid}, Base.unsafe_convert(Ptr{NTuple{ST, UInt8}}, st))
        coop_init!(sp, D, Int32(NT))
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
                job += NT
            end
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
            xh = view(tx, (k0 + 1, t0 + 1), (BK, nt))
            coop_run!(Ref(D), xh, th, sp, Int32(NT))
            if P == 2
                coop_run!(Ref(D), view(tx, (k0 + 1, T + t0 + 1), (BK, nt)), th, sp, Int32(NT))
                coop_run!(Ref(D), xh, tl, sp, Int32(NT))
            end
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
            k0 += BK
        end
        # Rows `yoff .+ (0:M-1)` of each column: the store writes no row past `M` or column past `T`.
        ty = MtlInlineTensor(y, (yoff + M, T), (1, ldy))
        coop_store!(D, sp, view(ty, (yoff + r0 + 1, t0 + 1), (min(TM, M - r0), nt)), Int32(NT))
    end
    return nothing
end

# `mm_pack_kernel!`'s conversion (all of `x`'s columns in order) with `U` consecutive values
# of one sub-group per thread, which are consecutive in `x` too, and 32-bit index arithmetic:
# Apple GPUs have no 64-bit integer multiply. Value `i` of a column, in pass order, is in
# chunk `i ÷ CV` of its row. Measured on an Apple M6 for 512 columns, alone: 0.47 ms instead
# of 0.70 for ffn_gate's activations (K = 4096, Q4_K), 0.65 instead of 2.55 for ffn_down's
# (K = 12288, Q6_K) (bench/remeasure/metal_pack.jl).
@kernel function pack_kernel!(xp, x, pair, T, fmt, ::Val{K}, ::Val{KT}, ::Val{P}, ::Val{U}) where {K, KT, P, U}
    g = (@index(Global, Linear) - 1) % Int32
    tok, iu = divrem(g, Int32(KT ÷ U))
    if tok < T
        i0 = iu * Int32(U)
        go, rem = divrem(i0, Int32(AnviLLM.mm_chunk_values(fmt)))
        s, e = divrem(rem, Int32(AnviLLM.mm_group_values(fmt)))
        sb, j = divrem(go, Int32(AnviLLM.chunks_per_block(fmt)))
        k = sb * Int32(AnviLLM.block_elems(fmt)) + AnviLLM.chunk_xoffset(fmt, j) % Int32 + s * Int32(AnviLLM.subgroup_xstride(fmt)) + e
        valid = go < Int32(AnviLLM.mm_chunks(fmt, K))
        base = tok * Int32(K) + k
        for d in Int32(0):Int32(U - 1)
            v = valid ? AnviLLM.mm_value(x, pair, base + d + Int32(1)) : 0.0f0
            hi = Float16(v)
            xp[tok * Int32(KT) + i0 + d + Int32(1)] = hi
            if P == 2
                xp[(T + tok) * Int32(KT) + i0 + d + Int32(1)] = Float16(v - hi)
            end
        end
    end
end

function AnviLLM.packed_matmul!(y, w, x, pair, xp, fmt, K, M, T, KT, parts, ldy, yoff, backend::MetalBackend)
    parts * T * KT < typemax(Int32) || throw(ArgumentError(lazy"$T columns of $KT packed values are more than 32-bit indices reach"))
    U = min(AnviLLM.mm_group_values(fmt), 8)
    pack_kernel!(backend, 256)(xp, x, pair, Int32(T), fmt, Val(K), Val(KT), Val(parts), Val(U); ndrange = T * KT ÷ U)
    TN, NT = mmt_shape(T)
    check_storage(TN, NT)
    @metal threads = NT groups = (cld(M, MMT_TM), cld(T, TN)) packed_mm_kernel!(
        y, w, xp, fmt, T, ldy, yoff, KT, Val(K), Val(M), Val(parts), Val(MMT_TM), Val(TN), Val(MMT_BK), Val(NT)
    )
    return y
end

# --- Attention of several tokens: Metal 4 tensor operations --------------------------------

# `attention_tokens_kernel!`'s partial sums with tensor operations, for attention over every
# earlier position (`window` 0, so no chunk wraps around the cache) from a `MetalCache`. A
# threadgroup takes key/value head `kvh`, chunk `c` of `ATN_C` positions and `ATN_ROWS`
# query rows (the `G` heads of `kvh` for `ATN_ROWS ÷ G` tokens, the rest zero): the queries
# as two `Float16` parts in threadgroup memory, their scores with the chunk's keys (read from
# the cache) by an operation per part, the weights `exp(score - m)` of the positions each
# row's token attends as two `Float16` parts, and their products with the chunk's values by
# an operation per part, so that queries and weights keep about 22 significant bits; each
# row's sums, `m` and total weight `z` go to `part` as `attention_tokens_kernel!` writes them.
const ATN_ROWS = 16
const ATN_C = AnviLLM.ATTN_CHUNK
const ATN_THREADS = 128

# The caches Metal's attention kernels read: `Float16` values, or block rows (`BlockRows`),
# which the kernels read `KV_TILE ÷ HD` positions at a time, dequantized to `Float16` in a
# threadgroup tile (`block_tile`) that the tensor operations then read as they read a
# `Float16` cache. The values are rounded to `Float16` there, as a `Float16` cache rounds
# them when written.
const MetalCache = Union{Metal.MtlVector{Float16}, AnviLLM.BlockRows{<:AnviLLM.KVBlockFormat, <:Metal.MtlVector{UInt8}}}
const KV_TILE = 2048

# The tile for block caches of formats `kfmt` and `vfmt`: none when both are `nothing`.
@inline block_tile(::Nothing, ::Nothing, ::Val) = nothing
@inline block_tile(kfmt, vfmt, ::Val{HD}) where {HD} = MtlThreadGroupArray(Float16, (HD, KV_TILE ÷ HD))

# Positions `u0 .+ (0:n-1)` of key/value head `kvh` of the block cache `data` as the first
# `n` columns of `tile`, each position's `HD` values contiguous. Positions are slots: the
# kernels attend every earlier position (no window), so none wraps around the cache. A
# thread decodes 8 values of one block at a time (`cache_load8`, the block's fields read
# once): one value per thread through `cache_value` takes about three times as long
# (Ornith-1.5-9B's shape, 512 tokens at 4096 positions, Q8_0).
@inline function stage_block_rows!(tile, data, fmt, u0, n, kvh, li, ::Val{HD}, ::Val{NKV}, ::Val{NT}) where {HD, NKV, NT}
    for job in (li - 1):NT:(HD ÷ 8 * n - 1)
        u, d8 = divrem(job, HD ÷ 8)
        vals = AnviLLM.cache_load8(data, fmt, ((u0 + u) * NKV + kvh) * HD + 8 * d8)
        for k in 1:8
            tile[8 * d8 + k, u + 1] = Float16(vals[k])
        end
    end
    return nothing
end

# The scores of the `R` query rows `qh` + `ql` (the queries' two `Float16` parts) with
# positions `c0 .+ (0:nc-1)` of key head `kvh` of a block cache, into the first `nc` columns
# of `ts`, `tile`'s width of positions at a time.
@inline function block_scores!(ts, qh, ql, data, fmt, tile, c0, nc, kvh, li, ::Val{HD}, ::Val{NKV}, ::Val{R}, ::Val{NT}) where {HD, NKV, R, NT}
    CS = KV_TILE ÷ HD
    NS = NT ÷ 32
    tt = MtlInlineTensor(tile)
    s0 = 0
    while s0 < nc
        n = min(CS, nc - s0)
        stage_block_rows!(tile, data, fmt, c0 + s0, n, kvh, li, Val(HD), Val(NKV), Val(NT))
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        tk = view(tt, (1, 1), (HD, n))
        tsc = view(ts, (1, s0 + 1), (R, n))
        TensorOpsMatmul2D(matmul2d_descriptor(R, CS, HD; transpose_left = true), Val(NS))(qh, tk, tsc)
        TensorOpsMatmul2D(matmul2d_descriptor(R, CS, HD; transpose_left = true, mode = matmul2d_multiply_accumulate), Val(NS))(ql, tk, tsc)
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        s0 += CS
    end
    return nothing
end

# Adds to `to` (`R` rows of `HD` sums) the weights' two parts (columns `1:nc` and
# `C .+ (1:nc)` of `tp`) times positions `c0 .+ (0:nc-1)` of value head `kvh` of a block
# cache, `tile`'s width of positions at a time.
@inline function block_values!(to, tp, data, fmt, tile, c0, nc, kvh, li, ::Val{HD}, ::Val{NKV}, ::Val{R}, ::Val{C}, ::Val{NT}) where {HD, NKV, R, C, NT}
    CS = KV_TILE ÷ HD
    tt = MtlInlineTensor(tile)
    value = TensorOpsMatmul2D(matmul2d_descriptor(R, HD, -1; transpose_right = true, mode = matmul2d_multiply_accumulate), Val(NT ÷ 32))
    s0 = 0
    while s0 < nc
        n = min(CS, nc - s0)
        stage_block_rows!(tile, data, fmt, c0 + s0, n, kvh, li, Val(HD), Val(NKV), Val(NT))
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        tv = view(tt, (1, 1), (HD, n))
        value(view(tp, (1, s0 + 1), (R, n)), tv, to)
        value(view(tp, (1, C + s0 + 1), (R, n)), tv, to)
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        s0 += CS
    end
    return nothing
end

function attention_tensor_kernel!(part, q, kcache, vcache, kfmt, vfmt, lastp, nchunks, ntok, qstride, ::Val{HD}, ::Val{NH}, ::Val{NKV}) where {HD, NH, NKV}
    li = Int(thread_position_in_threadgroup().x)
    kvh = Int(threadgroup_position_in_grid().x) - 1
    c = Int(threadgroup_position_in_grid().y) - 1
    G = NH ÷ NKV
    TQ = ATN_ROWS ÷ G
    t0 = (Int(threadgroup_position_in_grid().z) - 1) * TQ
    wave, lane = divrem(li - 1, 32)
    # The value sums `os`, and before them, in the same memory, the queries' two parts (rows
    # `1:ATN_ROWS` of `qs` the first, the next `ATN_ROWS` the second), each row's `HD`
    # values contiguous.
    os = MtlThreadGroupArray(Float32, (ATN_ROWS, HD))
    qs = MtlDeviceArray{Float16, 2, AS.ThreadGroup}((HD, 2 * ATN_ROWS), reinterpret(Core.LLVMPtr{Float16, AS.ThreadGroup}, pointer(os)))
    sc = MtlThreadGroupArray(Float32, (ATN_ROWS, ATN_C))
    # The weights' two parts: columns `1:ATN_C` the first, the next `ATN_C` the second.
    ps = MtlThreadGroupArray(Float16, (ATN_ROWS, 2 * ATN_C))
    mz = MtlThreadGroupArray(Float32, (2, ATN_ROWS))
    tile = block_tile(kfmt, vfmt, Val(HD))
    c0 = c * ATN_C
    c1 = min(c0 + ATN_C - 1, AnviLLM.last_position(lastp, min(t0 + TQ, ntok) - 1))
    nc = c1 - c0 + 1
    for i in li:ATN_THREADS:(HD * ATN_ROWS)
        r, d = divrem(i - 1, HD)
        t = t0 + r ÷ G
        v = r < TQ * G && t < ntok ? q[t * qstride + (kvh * G + r % G) * HD + d + 1] : 0.0f0
        hi = Float16(v)
        qs[d + 1, r + 1] = hi
        qs[d + 1, ATN_ROWS + r + 1] = Float16(v - hi)
    end
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    NS = ATN_THREADS ÷ 32
    if nc > 0 && isnothing(kfmt)
        # Each position's keys (values) of all heads as one column of the cache.
        tk = view(MtlInlineTensor(kcache, (NKV * HD, length(kcache) ÷ (NKV * HD))), (kvh * HD + 1, c0 + 1), (HD, nc))
        tq = MtlInlineTensor(qs)
        ts = view(MtlInlineTensor(sc), (1, 1), (ATN_ROWS, nc))
        TensorOpsMatmul2D(matmul2d_descriptor(ATN_ROWS, ATN_C, HD; transpose_left = true), Val(NS))(view(tq, (1, 1), (HD, ATN_ROWS)), tk, ts)
        TensorOpsMatmul2D(matmul2d_descriptor(ATN_ROWS, ATN_C, HD; transpose_left = true, mode = matmul2d_multiply_accumulate), Val(NS))(
            view(tq, (1, ATN_ROWS + 1), (HD, ATN_ROWS)), tk, ts
        )
    elseif nc > 0
        tq = MtlInlineTensor(qs)
        block_scores!(
            MtlInlineTensor(sc), view(tq, (1, 1), (HD, ATN_ROWS)), view(tq, (1, ATN_ROWS + 1), (HD, ATN_ROWS)), kcache, kfmt, tile, c0, nc, kvh, li,
            Val(HD), Val(NKV), Val(ATN_ROWS), Val(ATN_THREADS)
        )
    end
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    r = wave
    while r < ATN_ROWS
        last = AnviLLM.last_position(lastp, min(t0 + r ÷ G, ntok - 1))
        live = r < TQ * G
        m = -Inf32
        for k in 0:(ATN_C ÷ 32 - 1)
            u = lane + 32k
            live && u < nc && c0 + u <= last && (m = max(m, sc[r + 1, u + 1]))
        end
        m = AnviLLM.wave_reduce(max, m, MetalBackend())
        z = 0.0f0
        for k in 0:(ATN_C ÷ 32 - 1)
            u = lane + 32k
            p = live && u < nc && c0 + u <= last ? exp(sc[r + 1, u + 1] - m) : 0.0f0
            hi = Float16(p)
            ps[r + 1, u + 1] = hi
            ps[r + 1, ATN_C + u + 1] = Float16(p - hi)
            z += p
        end
        z = AnviLLM.wave_reduce(+, z, MetalBackend())
        if iszero(lane)
            mz[1, r + 1] = m
            mz[2, r + 1] = z
        end
        r += NS
    end
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    if nc > 0 && isnothing(vfmt)
        tv = view(MtlInlineTensor(vcache, (NKV * HD, length(vcache) ÷ (NKV * HD))), (kvh * HD + 1, c0 + 1), (HD, nc))
        tp = MtlInlineTensor(ps)
        to = MtlInlineTensor(os)
        TensorOpsMatmul2D(matmul2d_descriptor(ATN_ROWS, HD, -1; transpose_right = true), Val(NS))(view(tp, (1, 1), (ATN_ROWS, nc)), tv, to)
        TensorOpsMatmul2D(matmul2d_descriptor(ATN_ROWS, HD, -1; transpose_right = true, mode = matmul2d_multiply_accumulate), Val(NS))(
            view(tp, (1, ATN_C + 1), (ATN_ROWS, nc)), tv, to
        )
    else
        for i in li:ATN_THREADS:(ATN_ROWS * HD)
            os[i] = 0.0f0
        end
        if nc > 0
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
            block_values!(
                MtlInlineTensor(os), MtlInlineTensor(ps), vcache, vfmt, tile, c0, nc, kvh, li, Val(HD), Val(NKV), Val(ATN_ROWS), Val(ATN_C), Val(ATN_THREADS)
            )
        end
    end
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    for i in li:ATN_THREADS:(HD * ATN_ROWS)
        r, d = divrem(i - 1, HD)
        t = t0 + r ÷ G
        if r < TQ * G && t < ntok
            part[t * nchunks * NH * (HD + 2) + (c * NH + kvh * G + r % G) * HD + d + 1] = os[r + 1, d + 1]
        end
    end
    if li <= TQ * G
        r = li - 1
        t = t0 + r ÷ G
        if t < ntok
            moff = t * nchunks * NH * (HD + 2) + nchunks * NH * HD
            part[moff + 2 * (c * NH + kvh * G + r % G) + 1] = mz[1, r + 1]
            part[moff + 2 * (c * NH + kvh * G + r % G) + 2] = mz[2, r + 1]
        end
    end
    return nothing
end

function AnviLLM.attention_partials!(
        part, q, kcache::MetalCache, vcache::MetalCache, last_from, window, nchunks, tokens, qstride, hd, nh, nkv, ns, ::MetalBackend
    )
    G = nh ÷ nkv
    iszero(window) && hd <= 256 && iszero(hd % 16) && G <= ATN_ROWS && AnviLLM.has_chunk_matmul(MetalBackend()) || return false
    @metal threads = ATN_THREADS groups = (nkv, nchunks, cld(tokens, ATN_ROWS ÷ G)) attention_tensor_kernel!(
        part, q, AnviLLM.cache_data(kcache), AnviLLM.cache_data(vcache), AnviLLM.cache_block_format(kcache), AnviLLM.cache_block_format(vcache),
        last_from, nchunks, tokens, qstride, Val(hd), Val(nh), Val(nkv)
    )
    return true
end

# The query rows' two `Float16` parts into `qs`: rows `1:R` the rounding, `R+1:2R` the rounded
# remainder, each row's `HD` values contiguous; rows past the block's tokens are zero.
@inline function stage_queries!(qs, q, t0, ntok, qstride, kvh, G, TQ, li, ::Val{HD}, ::Val{R}, ::Val{NT}) where {HD, R, NT}
    for i in li:NT:(HD * R)
        r, d = divrem(i - 1, HD)
        t = t0 + r ÷ G
        v = r < TQ * G && t < ntok ? q[t * qstride + (kvh * G + r % G) * HD + d + 1] : 0.0f0
        hi = Float16(v)
        qs[d + 1, r + 1] = hi
        qs[d + 1, R + r + 1] = Float16(v - hi)
    end
    return nothing
end

# Attention of many tokens straight to `out` (no partial sums), under the same conditions as
# `attention_tensor_kernel!`: a threadgroup of `NT` threads takes key/value head `kvh` and
# `R` query rows (the heads of `R ÷ G` tokens), their two `Float16` parts held in
# threadgroup memory throughout, over every chunk of `C` positions up to the last its tokens
# attend. It keeps each row's running largest score `m` and total weight `z` in the
# registers of the SIMD-group that owns the row (rows `wave .+ (0:NS:R-1)`) and the row's
# sums of weighted values in threadgroup memory. Per chunk it multiplies the queries' parts
# with the chunk's keys, raises `m`, rescales the sums and `z` by `exp(m_old - m)`, and adds
# the weights' two parts times the chunk's values; at the end it writes `sums / z`.
#
# Measured on an Apple M6 (Ornith-1.5-9B, prefill of 8192 tokens in chunks of 512, attention
# alone): 8 rows, 128 positions, 128 threads 1.7 s; 64 positions 2.1 s; 256 positions 2.5 s;
# 256 threads 1.7 s; 4 rows 3.4 s. 16 rows with the queries staged anew for each part and
# chunk (to fit in threadgroup memory) took 3.9 s, and `attention_tensor_kernel!`'s partial
# sums for 8 tokens at a time 4.5 s.
const FLASH_ROWS = 8
const FLASH_C = 128
const FLASH_THREADS = 128

function attention_flash_kernel!(out, q, kcache, vcache, kfmt, vfmt, lastp, ntok, qstride, ::Val{HD}, ::Val{NH}, ::Val{NKV}, ::Val{R}, ::Val{C}, ::Val{NT}) where {HD, NH, NKV, R, C, NT}
    li = Int(thread_position_in_threadgroup().x)
    kvh = Int(threadgroup_position_in_grid().x) - 1
    G = NH ÷ NKV
    TQ = R ÷ G
    t0 = (Int(threadgroup_position_in_grid().y) - 1) * TQ
    wave, lane = divrem(li - 1, 32)
    NS = NT ÷ 32
    RW = R ÷ NS
    qs = MtlThreadGroupArray(Float16, (HD, 2R))
    os = MtlThreadGroupArray(Float32, (R, HD))
    sc = MtlThreadGroupArray(Float32, (R, C))
    ps = MtlThreadGroupArray(Float16, (R, 2 * C))
    tile = block_tile(kfmt, vfmt, Val(HD))
    for i in li:NT:(R * HD)
        os[i] = 0.0f0
    end
    tq_ = MtlInlineTensor(qs)
    stage_queries!(qs, q, t0, ntok, qstride, kvh, G, TQ, li, Val(HD), Val(R), Val(NT))
    qh = view(tq_, (1, 1), (HD, R))
    ql = view(tq_, (1, R + 1), (HD, R))
    to = MtlInlineTensor(os)
    tp = MtlInlineTensor(ps)
    kall = isnothing(kfmt) ? MtlInlineTensor(kcache, (NKV * HD, length(kcache) ÷ (NKV * HD))) : nothing
    vall = isnothing(vfmt) ? MtlInlineTensor(vcache, (NKV * HD, length(vcache) ÷ (NKV * HD))) : nothing
    tlast = AnviLLM.last_position(lastp, min(t0 + TQ, ntok) - 1)
    # This SIMD-group's rows' last positions, running maxima and total weights.
    lasts = ntuple(j -> AnviLLM.last_position(lastp, min(t0 + (wave + (j - 1) * NS) ÷ G, ntok - 1)), Val(RW))
    ms = ntuple(_ -> -Inf32, Val(RW))
    zs = ntuple(_ -> 0.0f0, Val(RW))
    c0 = 0
    while c0 <= tlast
        nc = min(C, tlast - c0 + 1)
        if isnothing(kfmt)
            tk = view(kall, (kvh * HD + 1, c0 + 1), (HD, nc))
            ts = view(MtlInlineTensor(sc), (1, 1), (R, nc))
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
            TensorOpsMatmul2D(matmul2d_descriptor(R, C, HD; transpose_left = true), Val(NS))(qh, tk, ts)
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
            TensorOpsMatmul2D(matmul2d_descriptor(R, C, HD; transpose_left = true, mode = matmul2d_multiply_accumulate), Val(NS))(ql, tk, ts)
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        else
            block_scores!(MtlInlineTensor(sc), qh, ql, kcache, kfmt, tile, c0, nc, kvh, li, Val(HD), Val(NKV), Val(R), Val(NT))
        end
        ms, zs = let ms = ms, zs = zs, c0 = c0, nc = nc
            new = ntuple(Val(RW)) do j
                r = wave + (j - 1) * NS
                live = r < TQ * G
                last = lasts[j]
                mc = -Inf32
                for k in 0:(C ÷ 32 - 1)
                    u = lane + 32k
                    live && u < nc && c0 + u <= last && (mc = max(mc, sc[r + 1, u + 1]))
                end
                mc = AnviLLM.wave_reduce(max, mc, MetalBackend())
                m = max(ms[j], mc)
                scale = m == -Inf32 ? 1.0f0 : exp(ms[j] - m)
                z = 0.0f0
                for k in 0:(C ÷ 32 - 1)
                    u = lane + 32k
                    p = live && u < nc && c0 + u <= last ? exp(sc[r + 1, u + 1] - m) : 0.0f0
                    hi = Float16(p)
                    ps[r + 1, u + 1] = hi
                    ps[r + 1, C + u + 1] = Float16(p - hi)
                    z += p
                end
                z = AnviLLM.wave_reduce(+, z, MetalBackend())
                for d in (lane + 1):32:HD
                    os[r + 1, d] *= scale
                end
                (m, muladd(zs[j], scale, z))
            end
            (map(first, new), map(last, new))
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        if isnothing(vfmt)
            tv = view(vall, (kvh * HD + 1, c0 + 1), (HD, nc))
            value = TensorOpsMatmul2D(matmul2d_descriptor(R, HD, -1; transpose_right = true, mode = matmul2d_multiply_accumulate), Val(NS))
            value(view(tp, (1, 1), (R, nc)), tv, to)
            value(view(tp, (1, C + 1), (R, nc)), tv, to)
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        else
            block_values!(to, tp, vcache, vfmt, tile, c0, nc, kvh, li, Val(HD), Val(NKV), Val(R), Val(C), Val(NT))
        end
        c0 += C
    end
    for j in 1:RW
        r = wave + (j - 1) * NS
        t = t0 + r ÷ G
        if r < TQ * G && t < ntok
            for d in (lane + 1):32:HD
                out[(t * NH + kvh * G + r % G) * HD + d] = os[r + 1, d] / zs[j]
            end
        end
    end
    return nothing
end

AnviLLM.direct_attention(::MetalBackend, kcache::MetalCache, window, hd, nh, nkv) =
    iszero(window) && hd <= 256 && iszero(hd % 16) && nh ÷ nkv <= FLASH_ROWS && AnviLLM.has_chunk_matmul(MetalBackend())

function AnviLLM.attention_direct!(out, q, kcache, vcache, last_from, hd, nh, nkv, ns, tokens, qstride, ::MetalBackend)
    @metal threads = FLASH_THREADS groups = (nkv, cld(tokens, FLASH_ROWS ÷ (nh ÷ nkv))) attention_flash_kernel!(
        out, q, AnviLLM.cache_data(kcache), AnviLLM.cache_data(vcache), AnviLLM.cache_block_format(kcache), AnviLLM.cache_block_format(vcache),
        last_from, tokens, qstride, Val(hd), Val(nh), Val(nkv), Val(FLASH_ROWS), Val(FLASH_C), Val(FLASH_THREADS)
    )
    return out
end

# Metal has no `Float64`.
@inline AnviLLM.mass_target(p, total, ::MetalBackend) = AnviLLM.mass_target_integer(p, total)

# The GPU shares system memory with the CPU and with every other process, so what this
# process can allocate is bounded both by Metal's working-set budget for the device (less
# what this process holds) and by the memory the system can hand out without paging:
# `available_system_memory`.
function AnviLLM.free_device_memory(::MetalBackend)
    isnothing(MISCOMPILED[]) || throw(MISCOMPILED[])
    return min(Metal.free_memory(), available_system_memory())
end

# Free, inactive, speculative and purgeable pages (Mach `host_statistics64`, `vm_stat`'s
# counters), in bytes. `Sys.free_memory()` counts only the free pages, a small part of what
# macOS reclaims on demand: the inactive pages are the bulk of it.
function available_system_memory()
    info = zeros(UInt32, 38)  # HOST_VM_INFO64_COUNT: sizeof(vm_statistics64) ÷ 4
    count = Ref{UInt32}(length(info))
    host = ccall(:mach_host_self, UInt32, ())
    kr = ccall(:host_statistics64, Cint, (UInt32, Cint, Ptr{UInt32}, Ref{UInt32}), host, 4, info, count)  # HOST_VM_INFO64
    iszero(kr) || error(lazy"host_statistics64 failed: kern_return_t $kr")
    # natural_t fields: free_count 1, inactive_count 3, purgeable_count 23, speculative_count 24
    pages = Int(info[1]) + Int(info[3]) + Int(info[23]) + Int(info[24])
    return pages * Int(ccall(:getpagesize, Cint, ()))
end

end # module AnviLLMMetalExt
