# CUDA extension: engines load their models into `CuArray`s when ANVILLM_DEVICE is "cuda".
module AnviLLMServerCUDAExt

using AnviLLMServer: AnviLLMServer
using CUDA: CuArray

function __init__()
    get(ENV, "ANVILLM_DEVICE", "amdgpu") == "cuda" && (AnviLLMServer.DEVICE[] = CuArray)
    return nothing
end

end # module AnviLLMServerCUDAExt
