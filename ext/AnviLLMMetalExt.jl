# Metal extension (Apple GPUs): the SIMD-group width, cross-lane reductions and lane
# exchanges by SIMD-group shuffles, and the device memory left to allocate.
#
# The other backend hooks keep their generic fallbacks. `mma_tile` is not provided: Metal's
# SIMD-group matrices are 8 × 8 values whose distribution over the lanes is opaque (they are
# only loaded from and stored to memory), not `mma_tile`'s 16 × 16 tile held as 8 values per
# lane, so the kernels take their paths without matrix instructions. There are no recorded
# steps (`has_graphs`) and no persistent kernels (`has_grid_sync`): Metal does not guarantee
# that the threadgroups of one dispatch run concurrently, which a grid-wide wait needs.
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
using Metal: Metal, MetalBackend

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

# 16 lanes per Q6_K row instead of 32 for one slot. Measured on an Apple M6 (Ornith-1.5-9B):
# the output head (K = 4096, M = 248320) takes 5.6 ms instead of 10.5 ms (150 GB/s instead of
# 79) and an ffn_down (K = 12288, M = 4096) 0.43 ms instead of 0.70, and greedy decoding runs
# at 23.3 tokens/s instead of 18.4. With 8 lanes the head takes 7.4 ms.
AnviLLM.mv_lanes(fmt::AnviLLM.Q6KFormat, nu, ::MetalBackend) = isone(nu) ? 16 : AnviLLM.mv_lanes(fmt, nu)
# Gate+up pairs keep the reduction width (32 lanes) per row: the narrower AMDGPU setting
# (`mv2_lanes`) is not measured here.
AnviLLM.mv2_lanes(fmt, nu, ::MetalBackend) = typemax(Int)

# One row per segment for Q4_K with one slot, not two: greedy decoding of
# Ornith-1.5-9B runs at 24.1 tokens/s instead of 23.3 on an Apple M6 (4 rows: 22.1; 1 row
# with 4 or 16 lanes instead of 8: 23.7).
AnviLLM.rows_per_segment(fmt::AnviLLM.Q4KFormat, K, M, nu, ::MetalBackend) =
    isone(nu) ? 1 : AnviLLM.rows_per_segment(fmt, K, M, nu)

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
