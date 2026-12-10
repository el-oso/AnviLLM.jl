# Hugging Face checkpoints (config.json + safetensors) read into the form a GGUF file gives
# the recipes: a `GGUFForge.GGUFFile` with llama.cpp's tensor names, layouts, metadata and
# quantization formats. Each architecture's conversion (`hf_conversion`) is a table of rules
# taken from llama.cpp's converter (`convert_hf_to_gguf.py` and `conversion/`); this file
# applies such a table and quantizes each tensor: F32 and Q8_0 in Julia, the formats without
# a Julia quantizer with ggml's own C code (libggml-base).

"""
    libggml_base() -> String

The ggml library that quantizes the formats `load_hf` has no pure-Julia quantizer for: the
environment variable `ANVILLM_LIBGGML_BASE` if set, otherwise `build/bin/libggml-base.so` of
a llama.cpp checkout at `~/Documents/claude/llama.cpp`. Throws `ArgumentError` if there is no
such file.
"""
function libggml_base()
    path = get(() -> joinpath(homedir(), "Documents", "claude", "llama.cpp", "build", "bin", "libggml-base.so"), ENV, "ANVILLM_LIBGGML_BASE")
    isfile(path) || throw(ArgumentError(lazy"no libggml-base at $path: build llama.cpp there, or set ANVILLM_LIBGGML_BASE to its libggml-base.so"))
    return path
end
@strict_exempt :noalloc libggml_base reason = "builds a path"

"""
    HFRule(pattern, name, transform = identity)

One tensor of a conversion table: a checkpoint tensor whose (renamed) name matches `pattern`
becomes the GGUF tensor `name` (a substitution string for `pattern`). `transform(x, hp)`
maps the tensor's values, as Float32 in ggml's dimension order (the first dimension
contiguous; a matrix's columns are its rows in the checkpoint), with `hp` the model's
hyperparameters, to the values stored.
"""
struct HFRule{F}
    pattern::Regex
    name::SubstitutionString{String}
    transform::F
end
HFRule(pattern, name) = HFRule(pattern, name, (x, hp) -> x)

"""
    hf_default_type(wtype) -> (name, dims) -> GGMLType

llama.cpp's converter's choice of storage type: Float32 for vectors, norms, the delta-net
convolution and tensors not named `*.weight`; `wtype` for the other matrices.
"""
function hf_default_type(wtype::GGUFForge.GGMLType)
    return function (name, dims)
        f32 = length(dims) <= 1 || endswith(name, "_norm.weight") || occursin("ssm_conv1d", name) || !endswith(name, ".weight")
        return f32 ? GGUFForge.GGML_TYPE_F32 : wtype
    end
end

# The checkpoint's values as Float32 in ggml's dimension order (the reverse of the
# checkpoint's row-major shape).
function ggml_order(a::AbstractArray)
    x = Array{Float32}(undef, reverse(size(a)))
    permutedims!(x, a, ndims(a):-1:1)
    return x
end

"""
    ggml_quantize(t::GGMLType, x::AbstractArray{Float32}; libggml = nothing) -> Vector{UInt8}

The bytes ggml stores for `x` (first dimension contiguous: the rows) in type `t`. The formats
with a pure-Julia quantizer (F32, Q8_0) are encoded directly; the rest go to ggml's
`ggml_quantize_chunk` in libggml-base, loaded only when such a type is met. `libggml` points
that fallback at a specific library, and defaults to `libggml_base()`.
"""
function ggml_quantize(t::GGUFForge.GGMLType, x::AbstractArray{Float32}; libggml = nothing)
    return ggml_quantize_bytes(quant_format(ggml_dtype(t)), x, t, libggml)
end

# The quantizers, dispatched on the format singleton. F32 and Q8_0 are pure Julia; the
# GGMLType and libggml feed the ggml fallback for the formats without one.
ggml_quantize_bytes(::F32Format, x, _, _) = reinterpret(UInt8, vec(Array{Float32}(x)))
ggml_quantize_bytes(::Q8_0Format, x, _, _) = quantize_q8_0_ggml(x)
ggml_quantize_bytes(::AbstractQuantFormat, x, t, libggml) = ggml_quantize_chunk(t, x; libggml)
ggml_quantize_bytes(::Nothing, x, t, libggml) = ggml_quantize_chunk(t, x; libggml)

"""
    quantize_q8_0_ggml(x::AbstractArray{Float32}) -> Vector{UInt8}

ggml's Q8_0 bytes for `x`: per 32-value block a Float16 scale and 32 signed 8-bit quants,
the scale `amax / 127` and each quant `x * 127 / amax` rounded ties away from zero — the
bytes ggml's `quantize_row_q8_0_ref` produces. The row length must be a multiple of 32.
"""
function quantize_q8_0_ggml(x::AbstractArray{Float32})
    K = size(x, 1)
    iszero(K % 32) || throw(ArgumentError(lazy"rows of $K values do not fill blocks of 32 for Q8_0"))
    nrows = length(x) ÷ K
    xc = vec(x)
    nblk = K ÷ 32
    rowbytes = nblk * 34
    out = Vector{UInt8}(undef, nrows * rowbytes)
    for r in 0:(nrows - 1), b in 0:(nblk - 1)
        q8_0_block!(out, r * rowbytes + b * 34 + 1, xc, r * K + b * 32 + 1)
    end
    return out
end

function q8_0_block!(out::Vector{UInt8}, o::Int, x::Vector{Float32}, xi::Int)
    amax = 0.0f0
    @inbounds for j in 0:31
        amax = max(amax, abs(x[xi + j]))
    end
    d = amax / 127.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    u = reinterpret(UInt16, Float16(d))
    out[o] = UInt8(u & 0xff)
    out[o + 1] = UInt8(u >> 8)
    @inbounds for j in 0:31
        out[o + 2 + j] = reinterpret(UInt8, unsafe_trunc(Int8, round(x[xi + j] * id, RoundNearestTiesAway)))
    end
    return out
end

"""
    ggml_quantize_chunk(t::GGMLType, x::AbstractArray{Float32}; libggml = nothing) -> Vector{UInt8}

ggml's `ggml_quantize_chunk` over `x` without an importance matrix; rows split across
threads. `libggml` defaults to `libggml_base()`, resolved here so a format with a Julia
quantizer never loads the library.
"""
function ggml_quantize_chunk(t::GGUFForge.GGMLType, x::AbstractArray{Float32}; libggml = nothing)
    isnothing(libggml) && (libggml = libggml_base())
    x = Array(x)
    K = size(x, 1)
    nrows = length(x) ÷ K
    blk, tsz = GGUFForge.ggml_blck_size(t), GGUFForge.ggml_type_size(t)
    iszero(K % blk) || throw(ArgumentError(lazy"rows of $K values do not fill blocks of $blk for $t"))
    rowbytes = K ÷ blk * tsz
    out = Vector{UInt8}(undef, nrows * rowbytes)
    fn = Libdl.dlsym(Libdl.dlopen(libggml), :ggml_quantize_chunk)
    chunks = collect(Iterators.partition(0:(nrows - 1), cld(nrows, Threads.nthreads())))
    Threads.@threads for rows in chunks
        n = GC.@preserve x out ccall(
            fn, Csize_t, (Cint, Ptr{Float32}, Ptr{UInt8}, Int64, Int64, Int64, Ptr{Float32}),
            Integer(t), x, out, first(rows) * K, length(rows), K, C_NULL,
        )
        n == length(rows) * rowbytes || error("ggml_quantize_chunk wrote $n bytes for $(length(rows)) rows of $t")
    end
    return out
end

"""
    hf_conversion(::Val{architecture}) -> (; rename, rules, metadata)

The conversion of checkpoints whose config.json names `architecture`: `rename(name, hp;
mtp)` gives the checkpoint tensor's name for the `rules` (`nothing` to skip it), `rules` is
a vector of `HFRule`, and `metadata(hp; mtp)` the GGUF metadata the recipes read.
"""
function hf_conversion end

"""
    load_hf(dir, path; type = hf_default_type(GGML_TYPE_Q8_0), mtp = true, libggml = nothing) -> GGUFFile

The Hugging Face checkpoint in `dir` as a GGUF file's tensors and metadata, for the recipes
(`load_model`). Tensor data goes to `path` (overwritten), one tensor at a time, and is
memory-mapped back; `type(name, dims)` picks each tensor's GGML type from its GGUF name and
ggml dimensions. `mtp = false` leaves out the next-token-prediction layers, as llama.cpp's
`--no-mtp` does. Tokenizer metadata is not produced.
"""
function load_hf(
        dir::AbstractString, path::AbstractString;
        type = hf_default_type(GGUFForge.GGML_TYPE_Q8_0), mtp::Bool = true, libggml = nothing,
    )
    src = GGUFForge.HFModelSource(dir)
    cfg = src.config
    hp = merge(cfg, get(cfg, "text_config", Dict{String, Any}()))
    conv = hf_conversion(Val(Symbol(only(cfg["architectures"]))))
    md = conv.metadata(hp; mtp)
    alignment = UInt32(32)
    infos = GGUFForge.GGUFTensorInfo[]
    names = sort(GGUFForge.tensor_names(src); by = n -> (src.shard_of[n], n))
    open(path, "w") do io
        for hfname in names
            name = conv.rename(hfname, hp; mtp)
            isnothing(name) && continue
            i = findfirst(r -> occursin(r.pattern, name), conv.rules)
            isnothing(i) && throw(ArgumentError(lazy"no conversion rule for $hfname (as $name)"))
            rule = conv.rules[i]
            gname = replace(name, rule.pattern => rule.name)
            x = rule.transform(ggml_order(GGUFForge.tensor_data(src, hfname)), hp)
            dims = collect(Int, size(x))
            t = type(gname, dims)
            bytes = ggml_quantize(t, x; libggml)
            push!(infos, GGUFForge.GGUFTensorInfo(gname, dims, t, UInt64(position(io))))
            write(io, bytes)
            write(io, zeros(UInt8, GGUFForge._align_up(position(io), alignment) - position(io)))
        end
    end
    index = Dict(info.name => i for (i, info) in pairs(infos))
    length(index) == length(infos) || throw(ArgumentError("two checkpoint tensors convert to the same GGUF name"))
    # A view, as `read_gguf` gives: `raw_tensor_bytes` of it then has Int lengths, which the
    # device copies require (a plain Vector's UInt64-ranged view has UInt64 lengths).
    data = Mmap.mmap(path)
    return GGUFForge.GGUFFile(md, infos, index, @view(data[1:end]), alignment)
end
