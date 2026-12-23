# The device the tests run on, chosen by the environment variable ANVILLM_TEST_BACKEND:
# "amdgpu" (the default), "cuda", "metal" or "cpu" (KernelAbstractions' CPU backend, in an
# environment without the GPU packages). The chosen GPU package must be in the test
# environment; the other need not be. ANVILLM_TEST_MODELS is the directory of the GGUF files
# the tests read.
@testmodule Dev begin
    export DevArray, devzeros, devones, devfill, devsync, DEV_BACKEND, DEV_TRAP, MODELS, relmax, top2_margin, tokens_agree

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
        const DEV_TRAP = AMDGPU.KernelException  # what a kernel that traps throws
    elseif NAME == "cuda"
        using CUDA
        const DevArray = CuArray
        const devzeros = CUDA.zeros
        const devones = CUDA.ones
        const devfill = CUDA.fill
        const devsync = CUDA.synchronize
        const DEV_BACKEND = CUDABackend()
        const DEV_TRAP = parentmodule(CuArray).KernelException  # CUDACore's; what a kernel that traps throws
    elseif NAME == "metal"
        using Metal
        const DevArray = MtlArray
        const devzeros = Metal.zeros
        const devones = Metal.ones
        const devfill = Metal.fill
        const devsync = Metal.synchronize
        const DEV_BACKEND = MetalBackend()
        const DEV_TRAP = Metal.KernelException
    elseif NAME == "cpu"
        using KernelAbstractions
        const DevArray = Array
        const devzeros = zeros
        const devones = ones
        const devfill = fill
        devsync() = nothing
        const DEV_BACKEND = CPU()
        const DEV_TRAP = Exception
    else
        error("ANVILLM_TEST_BACKEND is $(repr(NAME)), not \"amdgpu\", \"metal\" or \"cpu\"")
    end

    # Largest difference of `a` and `b` over the larger of their largest magnitudes; zero when
    # they do not differ, including when both are all zeros.
    function relmax(a, b)
        d = maximum(abs, a .- b)
        return iszero(d) ? d : d / max(maximum(abs, a), maximum(abs, b))
    end

    # Gap between the largest and the second-largest value of `v`.
    function top2_margin(v)
        i = argmax(v)
        return v[i] - maximum(v[j] for j in eachindex(v) if j != i)
    end

    # Greedy token sequences from two paths whose logits each lie within `tol` (relative to the
    # largest logit) of the exact ones. The tokens differ legitimately only where the reference
    # logits' top-2 gap, `margins[i]` over the largest logit, is at most `2tol`: each path may be
    # `tol` off in opposite directions. The first `min_agree` tokens must agree whatever their
    # gaps, so a path that is wrong from the first token is not excused by a small gap there;
    # callers choose `min_agree` within the prefix whose gaps exceed `2tol`. Past a legitimate
    # difference the sequences are different texts and are not compared.
    function tokens_agree(got, want, margins, tol; min_agree)
        length(got) == length(want) || return false
        min_agree <= length(want) || throw(ArgumentError("min_agree = $min_agree exceeds the $(length(want)) tokens"))
        got[1:min_agree] == want[1:min_agree] || return false
        i = findfirst(i -> got[i] != want[i], eachindex(want))
        return isnothing(i) || margins[i] <= 2tol
    end
end
