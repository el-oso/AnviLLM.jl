# Reference rows from ggml's own C dequantizers (`AnviLLM.libggml_base()`, so
# `ANVILLM_LIBGGML_BASE` selects the library), called through `ccall`: an oracle independent
# of both AnviLLM's kernels and the transcription of ggml's dequantizers in `refcpu_setup.jl`.
# A libggml-base from llama.cpp's HIP build links its own libamdhip64; if that is not the HIP
# runtime AMDGPU.jl loads, the process holds two runtimes and AMDGPU finds no device.

using Libdl
using AnviLLM: libggml_base

const LIBGGML_BASE = libggml_base()

# ggml's symbol for a GGUF type name: `:Q4_K` -> `dequantize_row_q4_K`, `:IQ4_XS` ->
# `dequantize_row_iq4_xs`, BFloat16 -> `ggml_bf16_to_fp32_row` and Float16 ->
# `ggml_fp16_to_fp32_row` (the same signature).
ggml_dequant_symbol(dtype::Symbol) = dtype === Symbol("Core.BFloat16") ? :ggml_bf16_to_fp32_row :
    dtype === :Float16 ? :ggml_fp16_to_fp32_row :
    Symbol("dequantize_row_", replace(lowercase(String(dtype)), r"_k$" => "_K"))

"""
    ggml_row(raw, dtype, offset, K, rowbytes) -> Vector{Float32}

The `K` values of the weight row stored in `raw[offset+1:offset+rowbytes]`, dequantized by
ggml (`Float32` rows are returned as stored).
"""
function ggml_row(raw::AbstractVector{UInt8}, dtype::Symbol, offset::Integer, K::Integer, rowbytes::Integer)
    bytes = Vector{UInt8}(raw[(offset + 1):(offset + rowbytes)])
    dtype === :Float32 && return copy(reinterpret(Float32, bytes))
    out = Vector{Float32}(undef, K)
    f = Libdl.dlsym(Libdl.dlopen(LIBGGML_BASE), ggml_dequant_symbol(dtype))
    GC.@preserve bytes out ccall(f, Cvoid, (Ptr{UInt8}, Ptr{Float32}, Int64), bytes, out, K)
    return out
end

"""
    ggml_row_dot(raw, dtype, row, K, rowbytes, x) -> Float64

Dot product of weight row `row` (0-based, counting rows across every expert) with `x`, in
`Float64`, from ggml's dequantization of that row.
"""
ggml_row_dot(raw, dtype, row, K, rowbytes, x) =
    sum(Float64(a) * Float64(b) for (a, b) in zip(ggml_row(raw, dtype, row * rowbytes, K, rowbytes), x))
