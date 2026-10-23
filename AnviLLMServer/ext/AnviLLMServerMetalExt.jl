# Metal extension: engines load their models into `MtlArray`s when ANVILLM_DEVICE is "metal".
module AnviLLMServerMetalExt

using AnviLLMServer: AnviLLMServer
using Metal: MtlArray

function __init__()
    get(ENV, "ANVILLM_DEVICE", "amdgpu") == "metal" && (AnviLLMServer.DEVICE[] = MtlArray)
    return nothing
end

end # module AnviLLMServerMetalExt
