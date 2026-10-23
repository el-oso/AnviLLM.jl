# The device the tests run on, chosen by the environment variable ANVILLM_TEST_BACKEND:
# "amdgpu" (the default) or "metal". The chosen GPU package must be in the test
# environment; the other need not be. ANVILLM_TEST_MODELS is the directory of the GGUF files
# the tests read.
@testmodule Dev begin
    export DevArray, devzeros, devones, devfill, devsync, DEV_BACKEND, DEV_TRAP, MODELS

    const MODELS = get(ENV, "ANVILLM_TEST_MODELS", "/home/el_oso/Documents/claude/ornith15/models")
    const NAME = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu")
    if NAME == "amdgpu"
        using AMDGPU
        const DevArray = ROCArray
        const devzeros = AMDGPU.zeros
        const devones = AMDGPU.ones
        const devfill = AMDGPU.fill
        const devsync = AMDGPU.synchronize
        const DEV_BACKEND = ROCBackend()
        const DEV_TRAP = ErrorException  # what a kernel that traps throws
    elseif NAME == "metal"
        using Metal
        const DevArray = MtlArray
        const devzeros = Metal.zeros
        const devones = Metal.ones
        const devfill = Metal.fill
        const devsync = Metal.synchronize
        const DEV_BACKEND = MetalBackend()
        const DEV_TRAP = Metal.KernelException
    else
        error("ANVILLM_TEST_BACKEND is $(repr(NAME)), not \"amdgpu\" or \"metal\"")
    end
end
