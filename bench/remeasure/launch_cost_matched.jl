# Host cost of one launch through KernelAbstractions versus `AMDGPU.@roc`, with the
# workgroupsize a compile-time constant (as AnviLLM's own kernels use it, e.g.
# `WG = workgroup(fmt)` in src/quant/common.jl's launches) rather than a runtime parameter.
# `launch_cost.jl` sweeps workgroupsize as a function argument for convenience, which costs
# KA extra kernel-object-construction time unrelated to AMDGPU.jl's launch_config bug (KA
# needs the workgroupsize known at compile time to take its cheapest construction path);
# this script isolates the dispatch-path cost alone, matching AnviLLM's actual call pattern.
#
#   julia --startup-file=no --project=bench bench/remeasure/launch_cost_matched.jl
using AMDGPU, KernelAbstractions
using KernelAbstractions: @kernel, @index

@kernel function nop!(y, w, x, ids)
    i = @index(Global, Linear)
    if i == typemax(Int)  # never true; keeps the store (and the kernel) non-empty
        y[1] = 1.0f0
    end
end

function nop_roc!(y, w, x, ids)
    if workitemIdx().x == UInt32(typemax(Int32))  # never true
        y[1] = 1.0f0
    end
    return
end

const y = AMDGPU.zeros(Float32, 4096)
const w = AMDGPU.zeros(UInt32, 16)
const x = AMDGPU.zeros(Float32, 16)
const ids = AMDGPU.zeros(Int32, 8)
const backend = ROCBackend()
const N = 4096
const WG = 256

ka!() = nop!(backend, WG)(y, w, x, ids; ndrange = N)
roc!() = @roc groupsize = WG gridsize = N ÷ WG nop_roc!(y, w, x, ids)

function bench(f, nreps = 4000)
    f()
    AMDGPU.synchronize()
    th = 0.0
    tg = AMDGPU.@elapsed begin
        t0 = time_ns()
        for _ in 1:nreps
            f()
        end
        th = (time_ns() - t0) / nreps / 1.0e3
    end
    return th, tg / nreps * 1.0e6
end

for (name, f) in (("KA  (4 args, WG const)", ka!), ("@roc(4 args, WG const)", roc!))
    th, tg = bench(f)
    println("$name: host enqueue $(round(th, digits = 2)) us/launch, GPU $(round(tg, digits = 2)) us/launch")
end
