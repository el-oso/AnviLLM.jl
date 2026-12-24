# Quantized key/value cache rows: the stored bytes of one head's row of `hd` values in a
# 32-value block format (`Q8_0Format`, `Q4_0Format`, `Q4_1Format`, `Q5_0Format`,
# `Q5_1Format`, `IQ4_NLFormat`, `F8E4M3Format`), as ggml's `quantize_row_*_ref` writes them
# and `dequantize_row_*` reads them. IQ4_NL follows the cache copy of llama.cpp's GPU
# backends (CUDA/HIP `quantize_f32_iq4_nl_block`, Vulkan `copy_to_quant.comp`), which differs
# from ggml's CPU quantizer for that format. The block functions run on the host and in
# kernels.

"""
    F8E4M3Format

OCP FP8 E4M3 (1 sign, 4 exponent and 3 mantissa bits, bias 7, largest finite value 448, NaN
at 0x7F and 0xFF): one byte per value, no scale, as ggml's `GGML_TYPE_F8_E4M3` stores it. A
key and value cache format only, in blocks of 32 values and 32 bytes; not an
[`AbstractQuantFormat`](@ref), which are the formats of weights.
"""
struct F8E4M3Format end
block_elems(::F8E4M3Format) = 32
block_bytes(::F8E4M3Format) = 32

const KVBlockFormat = Union{Q8_0Format, Q4_0Format, Q4_1Format, Q5_0Format, Q5_1Format, IQ4_NLFormat, F8E4M3Format}

# The formats `cache_k` and `cache_v` take: any `AbstractQuantFormat` that a cache can hold
# (`F16Format`, `F32Format`) or `KVBlockFormat`; others are refused where the cache is made.
const KVFormat = Union{AbstractQuantFormat, F8E4M3Format}

"""
    kv_row_bytes(fmt, hd) -> Int

Bytes of one `hd`-value row stored in `fmt`. `hd` must be a whole number of blocks.
"""
function kv_row_bytes(fmt::KVFormat, hd::Integer)
    iszero(hd % block_elems(fmt)) ||
        throw(ArgumentError(lazy"row of $hd values does not fill blocks of $(block_elems(fmt)) for $(typeof(fmt))"))
    return hd ÷ block_elems(fmt) * block_bytes(fmt)
end

"""
    BlockRows(fmt, data)

A key or value cache stored in `fmt` blocks (a `KVBlockFormat`): `data` holds the bytes of
the cache's rows one after another, each row a whole number of blocks.
"""
struct BlockRows{F <: KVBlockFormat, A <: AbstractVector{UInt8}}
    fmt::F
    data::A
    function BlockRows{F, A}(fmt, data) where {F, A}
        iszero(length(data) % block_bytes(fmt)) ||
            throw(ArgumentError(lazy"$(length(data)) bytes are not whole blocks of $(block_bytes(fmt)) for $(typeof(fmt))"))
        return new{F, A}(fmt, data)
    end
end
BlockRows(fmt::KVBlockFormat, data::AbstractVector{UInt8}) = BlockRows{typeof(fmt), typeof(data)}(fmt, data)

# A cache argument of the kernels: plain values or block rows.
const KVRows = Union{DenseVec{<:AbstractFloat}, BlockRows{<:KVBlockFormat, <:DenseVec{UInt8}}}

# Values a cache array holds.
cache_length(c::AbstractVector) = length(c)
cache_length(c::BlockRows) = length(c.data) ÷ block_bytes(c.fmt) * block_elems(c.fmt)

# What a kernel indexes, and the block format it reads or writes (`nothing`: plain values).
cache_data(c::AbstractVector) = c
cache_data(c::BlockRows) = c.data
cache_block_format(::AbstractVector) = nothing
cache_block_format(c::BlockRows) = c.fmt
# What a cache holds, for keys of tuned settings: the element type, or the block format.
cache_kind(c::AbstractVector) = eltype(c)
cache_kind(c::BlockRows) = typeof(c.fmt)

Base.copy(c::BlockRows) = BlockRows(c.fmt, copy(c.data))
function Base.copyto!(dst::BlockRows, src::BlockRows)
    dst.fmt === src.fmt || throw(ArgumentError(lazy"cannot copy a $(typeof(src.fmt)) cache into a $(typeof(dst.fmt)) one"))
    copyto!(dst.data, src.data)
    return dst
end

# Throws unless a row of `hd` values is a whole number of the cache's blocks.
check_cache_rows(::AbstractVector, hd) = nothing
check_cache_rows(c::BlockRows, hd) = (kv_row_bytes(c.fmt, hd); nothing)

@inline bits(v::Float16) = reinterpret(UInt16, v)
@inline bits(v::Unsigned) = v

# Writes `v`'s bytes, little-endian, to `dst` after index `i`.
@inline function put_bytes!(dst, i, v)
    u = bits(v)
    for k in 1:sizeof(u)
        dst[i + k] = (u >> (8 * (k - 1))) % UInt8
    end
    return dst
end

# The `T` whose little-endian bytes follow index `i` of `src`.
Base.@propagate_inbounds function get_bytes(::Type{T}, src, i) where {T}
    U = typeof(bits(zero(T)))
    u = zero(U)
    for k in 1:sizeof(U)
        u |= U(src[i + k]) << (8 * (k - 1))
    end
    return reinterpret(T, u)
end

# ggml's `(int8_t)(x)` of a value in range: truncation toward zero.
@inline trunc8(x::Float32) = unsafe_trunc(Int8, x)

"""
    quantize_kv_row!(dst, fmt, x) -> dst

Stores the `Float32` values `x` in `fmt` blocks in `dst` (`kv_row_bytes(fmt, length(x))`
bytes), with ggml's rounding. Throws `ArgumentError` on a non-finite value.
"""
function quantize_kv_row!(dst::AbstractVector{UInt8}, fmt::KVBlockFormat, x::AbstractVector{Float32})
    Base.require_one_based_indexing(dst, x)
    length(dst) == kv_row_bytes(fmt, length(x)) ||
        throw(DimensionMismatch(lazy"$(length(dst)) bytes for $(length(x)) values of $(typeof(fmt))"))
    all(isfinite, x) || throw(ArgumentError("cannot quantize a non-finite value into a cache row"))
    bb, be = block_bytes(fmt), block_elems(fmt)
    for b in 0:(length(x) ÷ be - 1)
        quantize_kv_block!(dst, b * bb, fmt, x, b * be)
    end
    return dst
end

# Each `quantize_kv_block!(y, yo, fmt, x, xo)` stores the 32 values after `x[xo]` as the
# block after `y[yo]`.

function quantize_kv_block!(y, yo, ::Q8_0Format, x, xo)
    amax = 0.0f0
    for j in 1:32
        amax = max(amax, abs(x[xo + j]))
    end
    d = amax / 127.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    put_bytes!(y, yo, Float16(d))
    for j in 1:32
        y[yo + 2 + j] = reinterpret(UInt8, unsafe_trunc(Int8, round(x[xo + j] * id, RoundNearestTiesAway)))
    end
    return y
end

# The value of largest magnitude among the 32 after `x[xo]`, with its sign; the first one
# on ties.
@inline function signed_max(x, xo)
    amax, m = 0.0f0, 0.0f0
    for j in 1:32
        v = x[xo + j]
        if amax < abs(v)
            amax, m = abs(v), v
        end
    end
    return m
end

@inline function block_extrema(x, xo)
    lo, hi = floatmax(Float32), -floatmax(Float32)
    for j in 1:32
        v = x[xo + j]
        lo, hi = min(lo, v), max(hi, v)
    end
    return lo, hi
end

function quantize_kv_block!(y, yo, ::Q4_0Format, x, xo)
    d = signed_max(x, xo) / -8.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    put_bytes!(y, yo, Float16(d))
    for j in 1:16
        xi0 = min(15, trunc8(x[xo + j] * id + 8.5f0))
        xi1 = min(15, trunc8(x[xo + j + 16] * id + 8.5f0))
        y[yo + 2 + j] = UInt8(xi0) | UInt8(xi1) << 4
    end
    return y
end

function quantize_kv_block!(y, yo, ::Q4_1Format, x, xo)
    lo, hi = block_extrema(x, xo)
    d = (hi - lo) / 15.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    put_bytes!(y, yo, Float16(d))
    put_bytes!(y, yo + 2, Float16(lo))
    for j in 1:16
        xi0 = min(15, trunc8((x[xo + j] - lo) * id + 0.5f0))
        xi1 = min(15, trunc8((x[xo + j + 16] - lo) * id + 0.5f0))
        y[yo + 4 + j] = UInt8(xi0) | UInt8(xi1) << 4
    end
    return y
end

function quantize_kv_block!(y, yo, ::Q5_0Format, x, xo)
    d = signed_max(x, xo) / -16.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    put_bytes!(y, yo, Float16(d))
    qh = UInt32(0)
    for j in 1:16
        xi0 = UInt8(min(31, trunc8(x[xo + j] * id + 16.5f0)))
        xi1 = UInt8(min(31, trunc8(x[xo + j + 16] * id + 16.5f0)))
        y[yo + 6 + j] = (xi0 & 0x0f) | (xi1 & 0x0f) << 4
        qh |= UInt32((xi0 & 0x10) >> 4) << (j - 1)
        qh |= UInt32((xi1 & 0x10) >> 4) << (j - 1 + 16)
    end
    put_bytes!(y, yo + 2, qh)
    return y
end

function quantize_kv_block!(y, yo, ::Q5_1Format, x, xo)
    lo, hi = block_extrema(x, xo)
    d = (hi - lo) / 31.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    put_bytes!(y, yo, Float16(d))
    put_bytes!(y, yo + 2, Float16(lo))
    qh = UInt32(0)
    for j in 1:16
        xi0 = UInt8(trunc8((x[xo + j] - lo) * id + 0.5f0))
        xi1 = UInt8(trunc8((x[xo + j + 16] - lo) * id + 0.5f0))
        y[yo + 8 + j] = (xi0 & 0x0f) | (xi1 & 0x0f) << 4
        qh |= UInt32((xi0 & 0x10) >> 4) << (j - 1)
        qh |= UInt32((xi1 & 0x10) >> 4) << (j - 1 + 16)
    end
    put_bytes!(y, yo + 4, qh)
    return y
end

# ggml's `ggml_fp32_to_f8_e4m3`: round to nearest, ties to even; magnitudes of 448 and more
# (and infinities) saturate to ±448 (0x7E); NaN becomes 0x7F; no scale.
@inline function f8_e4m3_encode(x::Float32)
    u = reinterpret(UInt32, x)
    sign = ((u >> 24) & 0x80) % UInt8
    a = u & 0x7fffffff
    a > 0x7f800000 && return 0x7f
    a >= reinterpret(UInt32, 448.0f0) && return sign | 0x7e
    # Below the smallest normal 2^-6 the code is the count of 2^-9 steps.
    a < reinterpret(UInt32, 0.015625f0) && return sign | unsafe_trunc(UInt8, round(reinterpret(Float32, a) * 512.0f0, RoundNearest))
    # Rounding the 23 mantissa bits to 3 at bit 20, a carry reaching the exponent; the
    # exponent bias changes from 127 to 7.
    r = a + 0x0007ffff + ((a >> 20) & 0x01)
    return sign | ((r >> 20) - UInt32(120 << 3)) % UInt8
end

# ggml's `ggml_f8_e4m3_to_fp32`, exactly: the code's magnitude bits placed as a Float16's
# exponent and mantissa (bias 15) scale by 2^8 to the bias 7 value, subnormals included.
@inline function f8_e4m3_decode(b::UInt8)
    m = UInt16(b & 0x7f)
    m == 0x7f && return NaN32
    return Float32(reinterpret(Float16, m << 7 | UInt16(b & 0x80) << 8)) * 256.0f0
end

# The bytes of `f8_e4m3_encode` of four values as a word, the first in the low byte. `y` is the
# array they are stored in; a backend with a hardware conversion adds a method for its type.
@inline f8_e4m3_encode4(y, x1, x2, x3, x4) = UInt32(f8_e4m3_encode(x1)) | UInt32(f8_e4m3_encode(x2)) << 8 | UInt32(f8_e4m3_encode(x3)) << 16 | UInt32(f8_e4m3_encode(x4)) << 24

# The value of byte `b` of an FP8 cache array `y`, and four values from the bytes of the
# word `w` (the first in the low byte). `y` is the cache array, or the tuple of bytes of a
# row loaded into registers. A backend with a hardware conversion adds methods for these.
@inline f8_e4m3_decode(y, b::UInt8) = f8_e4m3_decode(b)
@inline f8_e4m3_decode4(y, w::UInt32) = ntuple(k -> f8_e4m3_decode(UInt8((w >> (8 * (k - 1))) & 0xff)), Val(4))
# Whether `backend` decodes FP8 with hardware conversions that the methods above are
# specialized for (the method is defined in the backend's extension, for the device's
# architecture only).
has_fp8_decode(::KernelAbstractions.Backend) = false

function quantize_kv_block!(y, yo, ::F8E4M3Format, x, xo)
    for j in 0:4:28
        put_bytes!(y, yo + j, f8_e4m3_encode4(y, x[xo + j + 1], x[xo + j + 2], x[xo + j + 3], x[xo + j + 4]))
    end
    return y
end

# The codebook entry nearest `x`, 0-based; the lower one when `x` is equally far from two.
@inline function iq4nl_index(x::Float32)
    v = IQ4NL_VALUES
    x <= v[1] && return 0
    x >= v[16] && return 15
    lo, hi = 0, 15
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        x < v[mid + 1] ? (hi = mid) : (lo = mid)
    end
    return x - v[hi] < v[hi + 1] - x ? hi - 1 : hi
end

# Nearest codes for the scale that maps the largest-magnitude value to the codebook's first
# entry, then the scale refitted by least squares weighted by each value's square.
function quantize_kv_block!(y, yo, ::IQ4_NLFormat, x, xo)
    d = signed_max(x, xo) / Float32(IQ4NL_VALUES[1])
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    sumqx, sumq2 = 0.0f0, 0.0f0
    for j in 1:16
        x0, x1 = x[xo + j], x[xo + j + 16]
        i0, i1 = iq4nl_index(x0 * id), iq4nl_index(x1 * id)
        y[yo + 2 + j] = UInt8(i0) | UInt8(i1) << 4
        v0, v1 = Float32(IQ4NL_VALUES[i0 + 1]), Float32(IQ4NL_VALUES[i1 + 1])
        w0, w1 = x0 * x0, x1 * x1
        sumqx += w0 * v0 * x0 + w1 * v1 * x1
        sumq2 += w0 * v0 * v0 + w1 * v1 * v1
    end
    put_bytes!(y, yo, Float16(sumq2 > 0 ? sumqx / sumq2 : d))
    return y
end

# `quantize_kv_block!` for a kernel, which cannot throw on a non-finite value. A Q8_0, Q4_0,
# Q5_0 or IQ4_NL block then gets a NaN scale and a Q4_1 or Q5_1 block a NaN scale and
# minimum, so every value read back from it is NaN. FP8 has no scale: a NaN element is stored
# as 0x7F (reads back NaN) and an infinity saturates to ±448, as in ggml; the block's other
# values are unaffected.
@inline function quantize_cache_block!(y, yo, fmt, x, xo)
    quantize_kv_block!(y, yo, fmt, x, xo)
    finite = true
    for j in 1:32
        finite &= isfinite(x[xo + j])
    end
    nan_block!(y, yo, fmt, finite)
    return y
end

# Rewrites the block's scale (and minimum) as NaN unless `finite`, as a select rather than a
# branch. With a branch on `finite` here, PoCL 7.2 (the CPU backend) builds `attn_heads_kernel!`
# with a work-item loop that has no exit, and the kernel writes far outside the cache; with
# the select it does not. On an AMD R9700 the select is no slower than the branch.
@inline nan_scale(y, o, finite) = put_bytes!(y, o, ifelse(finite, get_bytes(Float16, y, o), NaN16))
@inline nan_block!(y, yo, ::Union{Q8_0Format, Q4_0Format, Q5_0Format, IQ4_NLFormat}, finite) = nan_scale(y, yo, finite)
@inline nan_block!(y, yo, ::Union{Q4_1Format, Q5_1Format}, finite) = (nan_scale(y, yo, finite); nan_scale(y, yo + 2, finite))
# FP8 has no scale: `f8_e4m3_encode` already stores a NaN as a NaN and saturates infinities.
@inline nan_block!(y, yo, ::F8E4M3Format, finite) = y

"""
    dequantize_kv_row!(x, fmt, src) -> x

The `Float32` values that `quantize_kv_row!` stored in `src`, as ggml's `dequantize_row_*`
computes them.
"""
function dequantize_kv_row!(x::AbstractVector{Float32}, fmt::KVBlockFormat, src::AbstractVector{UInt8})
    Base.require_one_based_indexing(x, src)
    length(src) == kv_row_bytes(fmt, length(x)) ||
        throw(DimensionMismatch(lazy"$(length(src)) bytes for $(length(x)) values of $(typeof(fmt))"))
    bb, be = block_bytes(fmt), block_elems(fmt)
    for b in 0:(length(x) ÷ be - 1)
        dequantize_kv_block!(x, b * be, fmt, src, b * bb)
    end
    return x
end

# Writes the block after `y[yo]` to the 32 values after `x[xo]`.
function dequantize_kv_block!(x, xo, fmt, y, yo)
    for j in 0:31
        x[xo + j + 1] = block_value(fmt, y, yo, j)
    end
    return x
end

# The formats whose values are 4-bit codes, the fifth bit apart.
const NibbleFormat = Union{Q4_0Format, Q4_1Format, IQ4_NLFormat, Q5_0Format, Q5_1Format}

# Value `j` (0-based) of the block after `y[yo]`.
Base.@propagate_inbounds block_value(fmt, y, yo, j) = field_value(fmt, y, yo, j, block_fields(fmt, y, yo))
# Values `j0 .+ (0:7)` of the block after `y[yo]` (`j0` a multiple of 8), its fields read
# once.
Base.@propagate_inbounds function block_values8(fmt, y, yo, j0)
    p = block_fields(fmt, y, yo)
    return Base.Cartesian.@ntuple 8 k -> field_value(fmt, y, yo, j0 + k - 1, p)
end
# For 4-bit codes the 8 values' codes are 8 consecutive bytes, all low or all high nibbles:
# indexed from one base with one shift, so the compiler can read them together.
Base.@propagate_inbounds function block_values8(fmt::NibbleFormat, y, yo, j0)
    p = fields_from(fmt, block_fields(fmt, y, yo), j0)
    i = yo + code_offset(fmt) + j0 % 16
    s = 4 * (j0 ÷ 16) & 7  # 0 or 4; the mask spares the check for shifts of 8 or more
    return Base.Cartesian.@ntuple 8 k -> code_value(fmt, (y[i + k] >> s) & 0x0f, k - 1, p)
end
# One block of FP8 values is 32 bytes: 8 values are two words.
Base.@propagate_inbounds function block_values8(::F8E4M3Format, y, yo, j0)
    return (f8_e4m3_decode4(y, get_bytes(UInt32, y, yo + j0))..., f8_e4m3_decode4(y, get_bytes(UInt32, y, yo + j0 + 4))...)
end
# The fields `p` as `code_value` reads them for values numbered from `j0`: the high bits
# shifted once, not per value.
@inline fields_from(fmt, p, j0) = p
@inline fields_from(::Q5_0Format, p, j0) = (p[1], p[2] >> j0)
@inline fields_from(::Q5_1Format, p, j0) = (p[1], p[2], p[3] >> j0)

# The 4-bit code of value `j` in codes that start after `y[i]`: the low nibbles hold values
# 0–15 and the high nibbles 16–31.
Base.@propagate_inbounds nibble(y, i, j) = (y[i + j % 16 + 1] >> (4 * (j ÷ 16) & 7)) & 0x0f
# Bit `j` of `qh` as the fifth bit of a code.
@inline high_bit(qh, j) = UInt8((qh >> (j & 31)) & 0x01) << 4
Base.@propagate_inbounds block_scale(y, yo) = Float32(get_bytes(Float16, y, yo))

# Each `block_fields(fmt, y, yo)` is the block's scale, and its minimum and high bits where
# it has them; `field_value(fmt, y, yo, j, p)` is value `j` from them and its code.
Base.@propagate_inbounds block_fields(::Union{Q8_0Format, Q4_0Format, IQ4_NLFormat}, y, yo) = (block_scale(y, yo),)
Base.@propagate_inbounds block_fields(::Q4_1Format, y, yo) = (block_scale(y, yo), block_scale(y, yo + 2))
Base.@propagate_inbounds block_fields(::Q5_0Format, y, yo) = (block_scale(y, yo), get_bytes(UInt32, y, yo + 2))
Base.@propagate_inbounds block_fields(::Q5_1Format, y, yo) = (block_scale(y, yo), block_scale(y, yo + 2), get_bytes(UInt32, y, yo + 4))
@inline block_fields(::F8E4M3Format, y, yo) = ()

Base.@propagate_inbounds field_value(::Q8_0Format, y, yo, j, p) = Float32(reinterpret(Int8, y[yo + 3 + j])) * p[1]
Base.@propagate_inbounds field_value(::F8E4M3Format, y, yo, j, p) = f8_e4m3_decode(y, y[yo + 1 + j])
Base.@propagate_inbounds field_value(fmt::NibbleFormat, y, yo, j, p) = code_value(fmt, nibble(y, yo + code_offset(fmt), j), j, p)

# A `NibbleFormat` block's codes start after `y[yo + code_offset(fmt)]`; `code_value(fmt, q,
# j, p)` is value `j` from its 4-bit code `q` and the block's fields `p`.
code_offset(::Union{Q4_0Format, IQ4_NLFormat}) = 2
code_offset(::Q4_1Format) = 4
code_offset(::Q5_0Format) = 6
code_offset(::Q5_1Format) = 8
@inline code_value(::Q4_0Format, q, j, p) = (Float32(q) - 8.0f0) * p[1]
@inline code_value(::Q4_1Format, q, j, p) = Float32(q) * p[1] + p[2]
@inline code_value(::IQ4_NLFormat, q, j, p) = p[1] * elem_value(IQ4NL_TABLE, q)
@inline code_value(::Q5_0Format, q, j, p) = (Float32(q | high_bit(p[2], j)) - 16.0f0) * p[1]
@inline code_value(::Q5_1Format, q, j, p) = Float32(q | high_bit(p[3], j)) * p[1] + p[2]

# Value `i` (1-based) of a kernel's cache argument: the array `c` indexed directly, or the
# values its blocks hold. A block's bytes are bounds-checked once, not byte by byte: with a
# check per byte the prompt attention kernel for a Q8_0 cache is 347 KB of code instead of
# 74 KB and takes three times as long on the R9700.
@inline cache_value(c, ::Nothing, i) = c[i]
@inline function cache_value(c, fmt::KVBlockFormat, i)
    b, j = divrem(i - 1, block_elems(fmt))
    yo = check_block(c, fmt, b)
    return @inbounds block_value(fmt, c, yo, j)
end
# The offset of block `b` (0-based) of `c`, which must hold all its bytes.
@inline function check_block(c, fmt, b)
    yo = b * block_bytes(fmt)
    checkbounds(c, (yo + 1):(yo + block_bytes(fmt)))
    return yo
end
