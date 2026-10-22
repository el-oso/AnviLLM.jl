# AnviLLM.jl

AnviLLM is a Julia engine for running large language models on AMD GPUs. Its kernels
are written once with [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl)
and specialized by the Julia compiler to each model's tensor shapes and quantization
formats. AMDGPU.jl is a weak dependency: the package loads without it, and the AMDGPU
extension supplies the backend-specific pieces (cross-lane reductions, launch recording,
device-scope atomics).

Models and quantization formats are data. The `general.architecture` entry of a GGUF
file selects a recipe that builds a [`Model`](@ref) from generic blocks, and each weight's
GGUF tensor type selects an [`AbstractQuantFormat`](@ref). See [Architecture](architecture.md)
and [Quantization](quantization.md).

Recipes exist for the `gemma4`, `qwen35`, `qwen35moe` and `muse-glimmer` architectures; see
[Models](models.md). Any other architecture makes [`load_model`](@ref) throw an `ArgumentError`.

## Hardware

The package is developed and tested on one AMD Radeon AI PRO R9700 (gfx1201, RDNA4,
32 GB). Measurements in `DESIGN.md` are from that device. The package requires
KernelAbstractions 0.10.1 or later.

## Example

```julia
using AnviLLM, GGUFForge, AMDGPU

f = read_gguf("gemma-4-31B-it-qat-UD-Q4_K_XL.gguf")
tok = GGUFTokenizer(f)
m = load_model(f, ROCArray)

# `chunk > 0` allocates the buffers `prefill!` needs.
st = ModelState(m, ROCArray; nctx = 2048, chunk = 512)

ids = tokenize(tok, "The capital of France is")
prefill!(st, m, ids)            # fills the caches; logits are in st.logits
pos = length(ids)

out = Int32[]
for _ in 1:32
    greedy!(st)                 # st.row = argmax(st.logits), on the device
    t = only(Array(st.row))
    is_eog(tok, t) && break
    push!(out, t)
    forward!(st, m, pos)        # runs the token in st.row at position pos
    pos += 1
end
println(detokenize(tok, out))
release!(st)
release!(m)             # frees the weights
```

Token ids are 0-based. `forward!(st, m, token, pos)` takes the token as an argument
instead of reading `st.row`. Without a `chunk`, feed a prompt one token at a time with
`forward!`.
