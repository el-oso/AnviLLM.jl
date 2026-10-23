# Probe: the cooperative destination tensors of `tensor_ops::matmul2d` (the accumulator held
# in the threads' registers, as llama.cpp's kernel_mul_mm keeps it), called from Julia
# through MetalPerformancePrimitives' `__tensorops_impl_*` functions in the form Apple's
# frontend emits for macOS 26.2 and later (read from the AIR of MPSNDArray's metallib): the
# descriptor flattened into its fields where it is passed by value, by reference to `run`.
# Prints the per-thread storage size and checks a product against Float32.
using Metal, Statistics, Printf
using Metal: MtlInlineTensor, matmul2d_descriptor, matmul2d_multiply_accumulate, TensorDescriptor
const F16 = Int32(0x10000010)
const F32 = Int32(0x10000020)
const INLINE = Int32(2)
const DEST = Int32(2)

# Apple's operand order: left = activations (B), right = weights (A); m and n swapped.
apple(d) = matmul2d_descriptor(d.n, d.m, d.k, d.transpose_right, d.transpose_left, d.relaxed_precision, d.matmul_mode)

@inline coop_size(d, threads) = ccall(
    "extern __tensorops_impl_matmul2d_op_cooperative_tensor_data_size", llvmcall, Int64,
    (Int32, Int32, Int32, Int32, Int8, Int8, Int8, Int32, Int32, Int32, Int32, Int32),
    DEST, d.m, d.n, d.k, d.transpose_left, d.transpose_right, d.relaxed_precision, Int32(d.matmul_mode), F16, F16, F32, threads
)

function size_kernel!(out, ::Val{D}) where {D}
    out[1] = coop_size(apple(D), Int32(128)) % Int32
    return
end

@inline coop_init!(st, d, threads) = ccall(
    "extern __tensorops_impl_matmul2d_op_cooperative_tensor_init", llvmcall, Cvoid,
    (Int32, Int32, Int32, Int32, Int8, Int8, Int8, Int32, Ptr{Cvoid}, Int32, Int32, Int32, Int32),
    DEST, d.m, d.n, d.k, d.transpose_left, d.transpose_right, d.relaxed_precision, Int32(d.matmul_mode), st, F16, F16, F32, threads
)
@inline coop_run!(d, b::MtlInlineTensor, a::MtlInlineTensor, st, threads) = ccall(
    "extern __tensorops_impl_matmul2d_op_run_cooperative_dv_f16_tg_f16_f32_v2", llvmcall, Cvoid,
    (Ref{matmul2d_descriptor}, Ref{TensorDescriptor}, Int32, Int32, Int32, Int32, Int32, Int32, Ref{TensorDescriptor}, Int32, Int32, Int32, Int32, Int32, Int32, Ptr{Cvoid}, Int32),
    d, b.storage, INLINE, Int32(0), Int32(0), Int32(0), Int32(-1), Int32(-1), a.storage, INLINE, Int32(0), Int32(0), Int32(0), Int32(-1), Int32(-1), st, threads
)
@inline coop_store!(d, st, c::MtlInlineTensor, threads) = ccall(
    "extern __tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32", llvmcall, Cvoid,
    (Int32, Int32, Int32, Int32, Int8, Int8, Int8, Int32, Ptr{Cvoid}, Ref{TensorDescriptor}, Int32, Int32, Int32, Int32, Int32),
    DEST, d.m, d.n, d.k, d.transpose_left, d.transpose_right, d.relaxed_precision, Int32(d.matmul_mode), st, c.storage, INLINE, F16, F16, F32, threads
)

const STORE = 512

# C[TM, TN] (device, column-major, ld M) = A[TM rows of M, K] (staged in threadgroup memory, K fastest) * B[K, TN].
function coop_kernel!(c, a, b, K, M, N, ::Val{TM}, ::Val{TN}, ::Val{BK}) where {TM, TN, BK}
    li = Int(thread_position_in_threadgroup().x)
    r0 = (Int(threadgroup_position_in_grid().x) - 1) * TM
    t0 = (Int(threadgroup_position_in_grid().y) - 1) * TN
    D = apple(matmul2d_descriptor(TM, TN, BK; transpose_left = true, mode = matmul2d_multiply_accumulate))
    st = Ref{NTuple{STORE, UInt8}}()
    GC.@preserve st begin
        p = Base.unsafe_convert(Ptr{Cvoid}, Base.unsafe_convert(Ptr{NTuple{STORE, UInt8}}, st))
        coop_init!(p, D, Int32(128))
        wt = MtlThreadGroupArray(Float16, (BK, TM))
        tw = MtlInlineTensor(wt)
        tb = MtlInlineTensor(b, (K, N))
        k0 = 0
        while k0 < K
            for e in li:128:(BK * TM)
                wt[e] = a[(r0 + (e - 1) ÷ BK) * K + k0 + (e - 1) % BK + 1]
            end
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
            coop_run!(Ref(D), view(tb, (k0 + 1, t0 + 1), (BK, TN)), tw, p, Int32(128))
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
            k0 += BK
        end
        tc = view(MtlInlineTensor(c, (M, N)), (r0 + 1, t0 + 1), (TM, TN))
        coop_store!(D, p, tc, Int32(128))
    end
    return
end

D0 = matmul2d_descriptor(64, 128, 64; transpose_left = true, mode = matmul2d_multiply_accumulate)
out = Metal.zeros(Int32, 1)
@metal threads = 1 size_kernel!(out, Val(D0))
println("cooperative destination storage per thread, 64 x 128, 128 threads: ", Array(out)[1], " bytes")
K, M, N = 512, 128, 256
ah = Float16.(randn(M, K) ./ 8); bh = Float16.(randn(K, N) ./ 8)
a = MtlArray(vec(permutedims(ah)))   # row-major A: row r at r * K
b = MtlArray(vec(bh))
c = Metal.zeros(Float32, M * N)
@metal threads = 128 groups = (M ÷ 64, N ÷ 128) coop_kernel!(c, a, b, K, M, N, Val(64), Val(128), Val(64))
ref = Float32.(ah) * Float32.(bh)
got = reshape(Array(c), M, N)
@printf("max rel diff from Float32 product: %.2e\n", maximum(abs.(got .- ref)) / maximum(abs.(ref)))
