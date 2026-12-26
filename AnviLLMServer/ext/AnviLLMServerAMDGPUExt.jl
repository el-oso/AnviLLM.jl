# AMDGPU extension: engines load their models into `ROCArray`s when ANVILLM_DEVICE is "amdgpu".
module AnviLLMServerAMDGPUExt

using AnviLLMServer: AnviLLMServer
using AMDGPU: ROCArray

function __init__()
    get(ENV, "ANVILLM_DEVICE", "amdgpu") == "amdgpu" && (AnviLLMServer.DEVICE[] = ROCArray)
    return nothing
end

end # module AnviLLMServerAMDGPUExt
