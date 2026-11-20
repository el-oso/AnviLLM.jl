# Repro for the first-copy stall that `prime_pools!` (src/offload.jl) avoids: a host-to-device copy
# into a buffer, issued from another task's stream while a kernel on the main stream spins on a host
# flag, takes as long as the spin when it is the first copy into that buffer since a kernel read it,
# and about 0.2 ms otherwise. Prints the copy latencies; the cause is not known.
#
#   julia -t 2 --project=bench bench/remeasure/hip_first_copy_stall.jl
using AMDGPU, KernelAbstractions, Printf
const HIP = AMDGPU.HIP
const UA = AMDGPU.UnsafeAtomics

@kernel function spin!(flag, cap)
    i = @index(Local, Linear)
    if i == 1
        n = 0
        while UA.load(pointer(flag), UA.acquire, UA.system) == Int32(0) && n < cap
            AMDGPU.Device.device_sleep(Int32(1)); n += 1
        end
    end
end
@kernel function touch!(a, out)
    i = @index(Global, Linear)
    out[1] = Float32(a[1])
end

r = Ref{Ptr{Cvoid}}(); HIP.hipHostMalloc(r, 4096, HIP.hipHostMallocCoherent)
hflag = unsafe_wrap(Array, Ptr{Int32}(r[]), 1024)
dflag = unsafe_wrap(ROCArray, pointer(hflag), (1024,))
rs = Ref{Ptr{Cvoid}}(); HIP.hipHostMalloc(rs, 4 << 20, 0)
stage = rs[]
backend = ROCBackend()
out = AMDGPU.zeros(Float32, 1)
const CAP = 1 << 19      # about 0.7 s of spinning

ch = Channel{Any}(Inf); res = Channel{Float64}(Inf)
Threads.@spawn begin
    AMDGPU.device!(AMDGPU.device())
    for dst in ch
        t0 = time_ns()
        HIP.hipMemcpyAsync(pointer(dst), stage, 1 << 21, HIP.hipMemcpyHostToDevice, AMDGPU.stream())
        HIP.hipStreamSynchronize(AMDGPU.stream())
        put!(res, (time_ns() - t0) / 1.0e3)
    end
end
copy_to(dst) = (put!(ch, dst); take!(res))

hflag[1] = 1
let w = ROCArray{UInt32}(undef, 1 << 10)
    touch!(backend, 64)(w, out; ndrange = 64); spin!(backend, 64)(dflag, CAP; ndrange = 64); AMDGPU.synchronize()
end

# A copy into `a` while a spinning kernel runs, `reps` times.
function copy_during_spin(a, reps)
    return map(1:reps) do _
        hflag[1] = 0
        spin!(backend, 64)(dflag, CAP; ndrange = 64)
        sleep(0.05)
        l = copy_to(a)
        hflag[1] = 1
        AMDGPU.synchronize()
        l
    end
end
fmt(v) = join((@sprintf("%.0f", x) for x in v), ", ")

a = ROCArray{UInt32}(undef, 1 << 24); a[1:1] .= UInt32(1); AMDGPU.synchronize()
touch!(backend, 64)(a, out; ndrange = 64); AMDGPU.synchronize()
@printf("a direct kernel read the buffer, then copies during a spin (us): %s\n", fmt(copy_during_spin(a, 3)))
touch!(backend, 64)(a, out; ndrange = 64); AMDGPU.synchronize()
copy_to(a)
@printf("a direct kernel read it, then one copy with nothing running, then copies during a spin (us): %s\n", fmt(copy_during_spin(a, 3)))
