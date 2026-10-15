# MWE: KernelAbstractions.jl host-side launch overhead vs AMDGPU.jl's native `@roc`,
# for an otherwise-empty kernel. Run after a warm-up launch so JIT compilation is
# excluded; both figures below are the steady-state cost of repeated dispatch.
#
#   julia --project=@. ka_vs_roc_launch_overhead_mwe.jl
#
# Environment this was observed on:
#   Julia 1.13.1, KernelAbstractions 0.9.44, AMDGPU 2.8.0, ROCm/HIP 7.1.52801
#   AMD Radeon AI PRO R9700 (gfx1201, RDNA4)

using AMDGPU, KernelAbstractions
using KernelAbstractions: @kernel, @index

@kernel function ka_nop!(y)
    i = @index(Global, Linear)
    if i == typemax(Int)  # never true; keeps the kernel body non-empty
        y[1] = 1.0f0
    end
end

function roc_nop!(y)
    if workitemIdx().x == UInt32(typemax(Int32))  # never true
        y[1] = 1.0f0
    end
    return
end

const N = 131072
const WG = 256
y = AMDGPU.zeros(Float32, N)
backend = ROCBackend()

ka!() = ka_nop!(backend, WG)(y; ndrange = N)
roc!() = @roc groupsize = WG gridsize = N ÷ WG roc_nop!(y)

function bench(f, nreps = 4000)
    f()
    AMDGPU.synchronize()
    th = 0.0
    tg = AMDGPU.@elapsed begin
        t0 = time_ns()
        for _ in 1:nreps
            f()
        end
        th = (time_ns() - t0) / nreps / 1.0e3  # host enqueue time, us/launch
    end
    return th, tg / nreps * 1.0e6  # (host enqueue us/launch, GPU-side us/launch)
end

for (name, f) in (("KernelAbstractions.jl", ka!), ("AMDGPU.jl @roc       ", roc!))
    th, tg = bench(f)
    println("$name: host enqueue $(round(th, digits = 2)) us/launch, GPU $(round(tg, digits = 2)) us/launch")
end
