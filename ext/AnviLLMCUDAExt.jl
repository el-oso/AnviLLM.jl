# CUDA extension (NVIDIA GPUs): the device memory the driver has left to allocate, and the
# release of what CUDA.jl's memory pool keeps for reuse.
#
# The other backend hooks keep their generic fallbacks. `mma_tile` is not provided, so the
# kernels take their paths without matrix instructions, and prompt chunks are at most
# `COLS_MAX` columns wide. There are no recorded steps (`has_graphs`) and no persistent
# kernels (`has_grid_sync`).
module AnviLLMCUDAExt

using AnviLLM: AnviLLM
using CUDA: CUDA, CUDABackend

# The driver's count, which includes what other processes hold and what CUDA.jl's pool has
# cached; `reclaim_device_memory!` returns the pool's cache to the driver.
AnviLLM.free_device_memory(::CUDABackend) = Int(first(CUDA.memory_info()))
AnviLLM.reclaim_device_memory!(::CUDABackend) = (CUDA.reclaim(); nothing)

end
