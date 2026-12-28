# The device the tests run on, chosen by the environment variable ANVILLM_TEST_BACKEND:
# "amdgpu" (the default), "cuda", "metal" or "cpu" (KernelAbstractions' CPU backend, in an
# environment without the GPU packages). The chosen GPU package must be in the test
# environment; the others need not be. ANVILLM_TEST_MODELS is the directory of the GGUF files
# the tests read.
@testmodule Dev begin
    using AnviLLM: AnviLLM
    export DevArray, devzeros, devones, devfill, devsync, DEV_BACKEND, DEV_TRAP, MODELS, relmax, same_cols_order, same_chunk_order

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
        const DEV_TRAP = CUDA.CUDACore.KernelException  # what a kernel that traps throws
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

    # Whether chunks of `T` and of `j` positions add each column of every quantized product reachable from `m` in the
    # same order: each weight's `matvec_cols!` schedule (`cols_schedule`) is the same at both column counts. Where it
    # is not, the columns can differ in their last bits (`cols_project!`).
    same_cols_order(m, T, j) = all(w -> cols_schedule(w, T) == cols_schedule(w, j), quantized_weights(m))
    cols_schedule(w, T) = AnviLLM.cols_schedule(w.fmt, w.K, w.M, T, DEV_BACKEND)
    # Whether chunks of `T` and of `j` positions run the same kernels in the same order: `same_cols_order`, and the same
    # attention kernel. A backend with `batched_attention` attends several positions of a chunk together
    # (`attention_tokens_kernel!`) and a single position alone, and the two can differ in their last bits.
    # It holds for chunks of up to `COLS_MAX` positions; more can take other routes (`attention_direct!`, Metal's
    # `attention_partials!`).
    same_chunk_order(m, T, j) = same_cols_order(m, T, j) && (!AnviLLM.batched_attention(DEV_BACKEND) || (T > 1) == (j > 1))
    function quantized_weights(x, seen = Base.IdSet{Any}(), found = AnviLLM.QWeight[])
        (isbits(x) || x isa Union{Module, Type, Function, AbstractString, Symbol} || x in seen) && return found
        push!(seen, x)
        if x isa AnviLLM.QWeight
            push!(found, x)
        elseif x isa AbstractArray
            isbitstype(eltype(x)) || foreach(y -> quantized_weights(y, seen, found), x)
        else
            foreach(i -> isdefined(x, i) && quantized_weights(getfield(x, i), seen, found), 1:nfields(x))
        end
        return found
    end
end
