# CUDA extension (NVIDIA GPUs): the device memory the driver has left to allocate, the
# release of what CUDA.jl's memory pool keeps for reuse, the workgroup memory limit, the
# compiler options of the package's kernels, recorded steps (CUDA graphs), and product schedules.
#
# The other backend hooks keep their generic fallbacks, so the generic KernelAbstractions
# kernels run as they are. `mma_tile` is not provided: no mapping of its 16 × 16 tile onto
# NVIDIA's matrix instructions is written here, so the kernels take their paths without matrix
# instructions and prompt chunks are at most `SHORT_MAX` positions wide (`COLS_MAX` with offloaded
# experts). `has_grid_sync` stays false, and there is no expert offload (`host_alloc` and the copies
# and captures of src/offload.jl).
#
# A block holds 48 KiB of static shared memory; more needs dynamic shared memory, which
# KernelAbstractions' `@localmem` does not allocate. The generic limit is 64 KiB.
module AnviLLMCUDAExt

using AnviLLM: AnviLLM
using CUDA: CUDA, CUDABackend

# The driver's count. It treats what CUDA.jl's memory pool has cached as used, so it undercounts
# what can be allocated until `reclaim_device_memory!` returns the pool's cache to the driver.
AnviLLM.free_device_memory(::CUDABackend) = Int(first(CUDA.memory_info()))
AnviLLM.reclaim_device_memory!(::CUDABackend) = (CUDA.reclaim(); nothing)

AnviLLM.workgroup_memory_bytes(::CUDABackend) = 49152

# Recorded steps: CUDA graphs. `CUDA.capture` records on a stream of its own, which is the task's stream while
# `f` runs, so the launches go into the graph. An executable graph is updated in place when the driver accepts
# the new graph (the same nodes with new grids or arguments), else instantiated anew.
AnviLLM.has_graphs(::CUDABackend) = true
AnviLLM.graph_handle(::CUDABackend) = CUDA.CuGraphExec
# The captured graph is destroyed once the executable graph holds its launches: until then it keeps the memory of
# every array they use allocated.
function AnviLLM.record_launches(f, ::CUDABackend, old)
    graph = CUDA.capture(f)
    try
        !isnothing(old) && CUDA.update(old, graph; throw_error = false) && return old
        return CUDA.instantiate(graph)
    finally
        finalize(graph)
    end
end
AnviLLM.replay!(exec::CUDA.CuGraphExec, ::CUDABackend) = (CUDA.launch(exec); nothing)

# Kernels compile with every call inlined, as AMDGPU.jl always compiles them. Without it the closures that
# the quantized products map over rows, columns and lanes stay calls that pass their tuples through local
# memory, and a product runs several times slower (`mv_cols!` of 8 columns about 10 times).
AnviLLM.launch_backend(b::CUDABackend) = CUDABackend(; b.prefer_blocks, always_inline = true, b.fastmath, b.rdc)

# Reduction across the calling lane's `Lphys`-wide segment by warp shuffles, without workgroup memory or
# barriers: segments never straddle a warp (`Lphys` is at most the reduction width, 32), so XOR with a power of
# two below `Lphys` pairs lanes of one segment. The sums are added in the generic method's order. The shuffles name
# the segment's lanes, which all reach the call (`tree_reduce!`'s contract), and wait for them, so the result does not
# depend on how the warp happens to be converged.
@inline function AnviLLM.tree_reduce!(buf, li, plane, Lphys, acc, ::CUDABackend)
    first = (CUDA.laneid() - 1) & -Lphys
    mask = (Lphys == 32 ? 0xffffffff : (UInt32(1) << Lphys) - UInt32(1)) << first
    o = Lphys ÷ 2
    while o >= 1
        acc += CUDA.shfl_xor_sync(mask, acc, o)
        o ÷= 2
    end
    return acc
end

# Q4_K and Q6_K product schedules from a sweep on an RTX 4070 (sm_89) over workgroup size, lanes per row,
# rows per lane and segments per row, at dory2's shapes (K = 3072 or 12288, M = 1536 to 131072) with the
# weights read from memory. Q4_K keeps the generic 4 lanes per row; above one column it takes one segment per
# row (3072→3072, 8 columns: 88 µs with one segment, 198 with the generic 4). Q6_K takes 16 lanes and 2 rows in
# 64 threads, with 4 segments at one column (12288→3072: 70 µs against 80 to 96 with the generic schedules).
function AnviLLM.cols_schedule(fmt::AnviLLM.Q4KFormat, K, M, T, backend::CUDABackend)
    s = invoke(AnviLLM.cols_schedule, Tuple{Any, Any, Any, Any, Any}, fmt, K, M, T, backend)
    isone(T) || return (; s..., SK = 1)
    # At one column the best schedule depends on how many workgroups the 2-segment schedule gives per
    # multiprocessor. Under 2: up to 4 segments, no more than the row's chunks fill, and a power of 2, which the
    # workgroup's lane groups divide into (3072→96: 6.3 µs against 9.6; 3072→512: 8.2 against 10.1). Under 8:
    # workgroups of 32 (3072→1536: 11.3 against 13.0; 3072→3072: 17.1 against 18.3). Above: 4 rows per lane
    # (3072→9216: 41.7 against 45.3).
    groups = cld(M, s.WG ÷ s.Lphys ÷ 2 * s.R) / AnviLLM.multiprocessor_count(backend)
    groups < 2 && return (; s..., SK = prevpow(2, clamp(s.L ÷ s.Lphys, 1, 4)))
    groups < 8 && return (; s..., WG = 32, SK = clamp(s.L ÷ s.Lphys, 1, 2))
    return (; s..., R = 4, SK = clamp(s.L ÷ s.Lphys, 1, 2))
end
function AnviLLM.cols_schedule(fmt::AnviLLM.Q6KFormat, K, M, T, ::CUDABackend)
    L = AnviLLM.chunks_per_block(fmt) * (K ÷ AnviLLM.block_elems(fmt))
    return (; L, Lphys = 16, WG = 64, R = 2, SK = q6k_segments(L, T))
end
q6k_segments(L, T) = isone(T) ? prevpow(2, clamp(L ÷ 16, 1, 4)) : 1

# One slot (`mv_id!`): the same schedules at one column, Q4_K with 4 lanes per row in place of 8, and 4 rows per
# lane in one segment where that still leaves 4 workgroups per multiprocessor (3072→12288: 58.6 µs against 67.9
# with 2 rows; with fewer workgroups 4 rows lose, 3072→3072: 26.9 against 20.5).
function AnviLLM.mv_schedule(fmt::AnviLLM.Q4KFormat, K, M, nu, backend::CUDABackend)
    s = invoke(AnviLLM.mv_schedule, Tuple{Any, Any, Any, Any, Any}, fmt, K, M, nu, backend)
    isone(nu) || return s
    Lphys, WG = 4, 64
    cld(M, WG ÷ Lphys * 4) >= 4 * AnviLLM.multiprocessor_count(backend) && return (; s..., Lphys, WG, R = 4, SK = 1)
    R = 2
    sk = AnviLLM.split_segments(M, R, 1, Lphys, s.L, WG, AnviLLM.cols_split_lanes(fmt))
    return (; s..., Lphys, WG, R, SK = min(sk, 2))
end
AnviLLM.multiprocessor_count(::CUDABackend) = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
function AnviLLM.mv_schedule(fmt::AnviLLM.Q6KFormat, K, M, nu, backend::CUDABackend)
    s = invoke(AnviLLM.mv_schedule, Tuple{Any, Any, Any, Any, Any}, fmt, K, M, nu, backend)
    isone(nu) || return s
    return (; s..., Lphys = 16, WG = 64, R = 2, SK = q6k_segments(s.L, 1))
end

end
