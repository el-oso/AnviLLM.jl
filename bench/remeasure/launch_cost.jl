# Host cost of one launch of an empty kernel through KernelAbstractions versus `AMDGPU.@roc`,
# 4000 back-to-back launches: host enqueue time per launch (wall clock around the launch
# loop) and GPU time per launch (`AMDGPU.@elapsed`). When the two agree, the launch loop is
# host-bound and the GPU figure is the host launch cost, not kernel time. Both kernels take
# the same four array arguments over the same 1-D ndrange, so the only difference measured
# is the dispatch path itself, not argument count or iteration-space shape.
#
#   julia --startup-file=no --project=bench bench/remeasure/launch_cost.jl
using AMDGPU, KernelAbstractions
using KernelAbstractions: @kernel, @index
@kernel function nop!(y, w, x, ids)
    i = @index(Global, Linear)
    if i == -7  # never true; keeps the store (and the kernel) non-empty
        y[1] = 1.0f0
    end
end
function nop_roc!(y, w, x, ids)
    if workitemIdx().x == UInt32(2000)
        y[1] = 1.0f0
    end
    return
end
const y = AMDGPU.zeros(Float32, 4096); const w = AMDGPU.zeros(UInt32, 16)
const x = AMDGPU.zeros(Float32, 16); const ids = AMDGPU.zeros(Int32, 8)
const backend = ROCBackend()
ka(WG) = nop!(backend, WG)(y, w, x, ids; ndrange = 4096)
rk(WG) = @roc groupsize = WG gridsize = 4096 ÷ WG nop_roc!(y, w, x, ids)
for (name, f) in (("KA", ka), ("@roc", rk)), WG in (64, 256, 64, 256)
    f(WG); AMDGPU.synchronize()
    th = 0.0
    tg = AMDGPU.@elapsed begin
        t0 = time_ns(); for i in 1:4000
            f(WG)
        end; th = (time_ns() - t0) / 4000 / 1.0e3
    end
    println("$name nop WG=$WG ($(4096 ÷ WG) groups): host enqueue $(round(th, digits = 2)) us/launch, GPU $(round(tg / 4000 * 1.0e6, digits = 2)) us/launch")
end
