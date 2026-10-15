# The Julia form of rocm_free_repro.cpp: 1 GiB filled and freed, a 4-byte memset, then 20
# small uploads; prints the ones that read back wrong (buffers 1-13 zero when it fails).
# V0: as described. V1: the 1 GiB allocated but never written. V2: the 4-byte buffer
# uploaded instead of memset. V3: the 1 GiB not freed. Only V0 and V2 fail (gfx1201).
#
#   julia --project=test bench/remeasure/rocm_free_repro.jl V0
using AMDGPU
v = ARGS[1]
big = [v == "V1" ? ROCArray{Float32}(undef, 256 << 20) : AMDGPU.fill(1.5f0, 256 << 20) for _ in 1:4]
AMDGPU.synchronize()
if v != "V3"
    foreach(AMDGPU.unsafe_free!, big); big = nothing
end
AMDGPU.synchronize()
dummy = v == "V2" ? ROCArray(Float32[0]) : AMDGPU.zeros(Float32, 1)
AMDGPU.synchronize()
hosts = [fill(Float32(k) + 0.5f0, 300k) for k in 1:20]
up = [ROCArray(h) for h in hosts]
AMDGPU.synchronize()
println(v, " wrong: ", [k for k in 1:20 if Array(up[k]) != hosts[k]])
