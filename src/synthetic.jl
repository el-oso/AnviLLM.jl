# Small GGUF files built in memory, for compiling a recipe's loading and forward pass
# without a model file (the precompile workload). Each recipe provides
# `synthetic_ggufs(::Val{arch})`: files with the metadata and tensors it reads, small
# sizes, and each quantized format AnviLLM has a kernel for in each weight's place.

"""
    synthetic_gguf(metadata, tensors) -> GGUFForge.GGUFFile

A GGUF file in memory, of the same type as `read_gguf` returns. `tensors` lists
`(name, dtype, dims)`: `dtype` as `GGUFForge.tensor_meta` reports it (`:Q4_K`, `:Float32`,
...), `dims` in GGUF order (the first dimension fastest). Quantized tensors are zeros,
`Float32` tensors ones, so a forward pass on the file computes finite values.
"""
function synthetic_gguf(metadata::Dict{String, Any}, tensors)
    alignment = 32
    infos = GGUFForge.GGUFTensorInfo[]
    nbytes = 0
    for (name, dtype, dims) in tensors
        fmt = quant_format(dtype)
        isnothing(fmt) && throw(ArgumentError(lazy"AnviLLM has no kernel for ggml type $dtype (tensor $name)"))
        gtype = dtype === :Float32 ? GGUFForge.GGML_TYPE_F32 : dtype === :Float16 ? GGUFForge.GGML_TYPE_F16 : dtype === BF16_DTYPE ? GGUFForge.GGML_TYPE_BF16 : getfield(GGUFForge, Symbol(:GGML_TYPE_, dtype))
        push!(infos, GGUFForge.GGUFTensorInfo(name, collect(Int, dims), gtype, UInt64(nbytes)))
        nbytes += cld(prod(dims) * block_bytes(fmt) ÷ block_elems(fmt), alignment) * alignment
    end
    bytes = zeros(UInt8, nbytes)
    for ((_, dtype, dims), info) in zip(tensors, infos)
        dtype === :Float32 && fill!(reinterpret(Float32, view(bytes, Int(info.offset) .+ (1:(4 * prod(dims))))), 1.0f0)
    end
    index = Dict(info.name => i for (i, info) in enumerate(infos))
    return GGUFForge.GGUFFile(metadata, infos, index, view(bytes, firstindex(bytes):lastindex(bytes)), UInt32(alignment))
end

# `GGUFForge.tensor_meta` names BF16 tensors this.
const BF16_DTYPE = Symbol("Core.BFloat16")

# The quantized formats synthetic layers take, in order. Some recipes build one layer per entry
# and others cycle through the tuple by layer, so a new entry changes the layer count or the
# format assignment of every synthetic recipe, which is why FQ4_G256 is not among them.
const SYNTHETIC_FORMATS = (:Q4_0, :Q4_K, :Q5_K, :Q6_K, :Q8_0)

function synthetic_ggufs end
@strict_exempt synthetic_ggufs reason = "writes test model files"

# The architectures with a recipe (the methods of `recipe` for one `Val`; the fallback for
# any `Val{A}` is a `UnionAll`).
@strict_exempt reason = "reads the methods of `recipe`" recipe_archs() = [m.sig.parameters[2].parameters[1] for m in methods(recipe) if m.sig isa DataType]
