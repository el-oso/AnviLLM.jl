# StrictMode's value-free verdicts on the host launch path, split so the allocation finding
# can be attributed: the argument-check helpers alone, a dispatch-only wrapper with the
# checks removed, and the shipped `matvec_gather!(Q4KFormat(), ...)` (checks + dispatch).
#
#   julia --startup-file=no --project=bench bench/remeasure/strict_findings.jl | tee results/.../strict_findings.log
using AMDGPU, KernelAbstractions, AnviLLM, StrictMode
using AnviLLM: q4k_mv_id!, tiling

function launch_nocheck!(y, w, x, ids, K, M, xstride)
    L = 4 * (K ÷ 256)
    backend = KernelAbstractions.get_backend(w)
    Lphys, nreps = tiling(L, backend)
    rows_per_wg = 256 ÷ Lphys
    gx = cld(M, rows_per_wg)
    nu = length(ids)
    kern = q4k_mv_id!(backend, (256, 1))
    kern(y, w, x, ids, Val(K), Val(M), Val(xstride), Val(Lphys), Val(nreps), backend; ndrange = (gx * 256, nu))
    return nothing
end

println("StrictMode ", pkgversion(StrictMode), "  checks_enabled = ", StrictMode.checks_enabled())
R = ROCArray{Float32, 1, AMDGPU.Runtime.Mem.HIPBuffer}
W = ROCArray{UInt32, 1, AMDGPU.Runtime.Mem.HIPBuffer}
I = ROCArray{Int32, 1, AMDGPU.Runtime.Mem.HIPBuffer}
for (nm, f, types) in (
        ("check_matvec_args (host checks only)", AnviLLM.check_matvec_args, (Int, Int, Int, Int, Int, Int, Int, Int, Int)),
        ("check_routed_args (host checks only)", AnviLLM.check_routed_args, (Int, Int, Int, Int, Int)),
        ("launch_nocheck! (dispatch only)", launch_nocheck!, (R, W, R, I, Int, Int, Int)),
        ("AnviLLM.matvec_gather! Q4_K (checks + dispatch)", AnviLLM.matvec_gather!, (AnviLLM.Q4KFormat, R, W, R, I, Int, Int, Int)),
    )
    fs = findings(f, types)
    println("== ", nm, ": ", length(fs), " findings")
    for x in fs
        println("   ", x.guarantee, " ", x.status, ": ", x.reason)
    end
end
