# CUDA extension (NVIDIA GPUs): the device memory the driver has left to allocate, the
# release of what CUDA.jl's memory pool keeps for reuse, and the workgroup memory limit.
#
# The other backend hooks keep their generic fallbacks, so the generic KernelAbstractions
# kernels run as they are. `mma_tile` is not provided: no mapping of its 16 × 16 tile onto
# NVIDIA's matrix instructions is written here, so the kernels take their paths without matrix
# instructions and prompt chunks are at most `SHORT_MAX` positions wide (`COLS_MAX` with offloaded experts). `has_graphs` stays false:
# no recording of a step into a CUDA graph is written here, so steps launch one kernel at a
# time. `has_grid_sync` stays false likewise.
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

end
