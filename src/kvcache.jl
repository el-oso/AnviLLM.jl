# Quantized key/value cache rows: the stored bytes of one head's row of `hd` values in a
# 32-value block format (`Q8_0Format`, `Q4_0Format`, `Q4_1Format`, `Q5_0Format`,
# `Q5_1Format`, `IQ4_NLFormat`), as ggml's `quantize_row_*_ref` writes them and
# `dequantize_row_*` reads them. IQ4_NL follows the cache copy of llama.cpp's GPU backends
# (CUDA/HIP `quantize_f32_iq4_nl_block`, Vulkan `copy_to_quant.comp`), which differs from
# ggml's CPU quantizer for that format. The block functions run on the host and in kernels.

const KVBlockFormat = Union{Q8_0Format, Q4_0Format, Q4_1Format, Q5_0Format, Q5_1Format, IQ4_NLFormat}

"""
    kv_row_bytes(fmt, hd) -> Int

Bytes of one `hd`-value row stored in `fmt`. `hd` must be a whole number of blocks.
"""
function kv_row_bytes(fmt::AbstractQuantFormat, hd::Integer)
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
const KVRows = Union{DenseVector{<:AbstractFloat}, BlockRows{<:KVBlockFormat, <:DenseVector{UInt8}}}

# Values a cache array holds.
cache_length(c::AbstractVector) = length(c)
cache_length(c::BlockRows) = length(c.data) ÷ block_bytes(c.fmt) * block_elems(c.fmt)

# What a kernel indexes, and the block format it reads or writes (`nothing`: plain values).
cache_data(c::AbstractVector) = c
cache_data(c::BlockRows) = c.data
cache_block_format(::AbstractVector) = nothing
cache_block_format(c::BlockRows) = c.fmt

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
@inline function get_bytes(::Type{T}, src, i) where {T}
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

# `quantize_kv_block!` for a kernel, which cannot throw on a non-finite value: such a block
# gets a NaN scale (and minimum), so every value read back from it is NaN.
@inline function quantize_cache_block!(y, yo, fmt, x, xo)
    quantize_kv_block!(y, yo, fmt, x, xo)
    finite = true
    for j in 1:32
        finite &= isfinite(x[xo + j])
    end
    finite || nan_block!(y, yo, fmt)
    return y
end

nan_block!(y, yo, ::Union{Q8_0Format, Q4_0Format, Q5_0Format, IQ4_NLFormat}) = put_bytes!(y, yo, NaN16)
nan_block!(y, yo, ::Union{Q4_1Format, Q5_1Format}) = (put_bytes!(y, yo, NaN16); put_bytes!(y, yo + 2, NaN16))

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

# Each `dequantize_kv_block!(x, xo, fmt, y, yo)` writes the block after `y[yo]` to the 32
# values after `x[xo]`.

function dequantize_kv_block!(x, xo, ::Q8_0Format, y, yo)
    d = Float32(get_bytes(Float16, y, yo))
    for j in 1:32
        x[xo + j] = Float32(reinterpret(Int8, y[yo + 2 + j])) * d
    end
    return x
end

function dequantize_kv_block!(x, xo, ::Q4_0Format, y, yo)
    d = Float32(get_bytes(Float16, y, yo))
    for j in 1:16
        x[xo + j] = Float32(Int(y[yo + 2 + j] & 0x0f) - 8) * d
        x[xo + j + 16] = Float32(Int(y[yo + 2 + j] >> 4) - 8) * d
    end
    return x
end

function dequantize_kv_block!(x, xo, ::Q4_1Format, y, yo)
    d = Float32(get_bytes(Float16, y, yo))
    m = Float32(get_bytes(Float16, y, yo + 2))
    for j in 1:16
        x[xo + j] = Float32(y[yo + 4 + j] & 0x0f) * d + m
        x[xo + j + 16] = Float32(y[yo + 4 + j] >> 4) * d + m
    end
    return x
end

function dequantize_kv_block!(x, xo, ::IQ4_NLFormat, y, yo)
    d = Float32(get_bytes(Float16, y, yo))
    for j in 1:16
        x[xo + j] = d * Float32(IQ4NL_VALUES[(y[yo + 2 + j] & 0x0f) + 1])
        x[xo + j + 16] = d * Float32(IQ4NL_VALUES[(y[yo + 2 + j] >> 4) + 1])
    end
    return x
end

function dequantize_kv_block!(x, xo, ::Q5_0Format, y, yo)
    d = Float32(get_bytes(Float16, y, yo))
    qh = get_bytes(UInt32, y, yo + 2)
    for j in 1:16
        h0 = ((qh >> (j - 1)) << 4) & 0x10
        h1 = (qh >> (j - 1 + 12)) & 0x10
        x[xo + j] = Float32(Int((y[yo + 6 + j] & 0x0f) | h0) - 16) * d
        x[xo + j + 16] = Float32(Int((y[yo + 6 + j] >> 4) | h1) - 16) * d
    end
    return x
end

function dequantize_kv_block!(x, xo, ::Q5_1Format, y, yo)
    d = Float32(get_bytes(Float16, y, yo))
    m = Float32(get_bytes(Float16, y, yo + 2))
    qh = get_bytes(UInt32, y, yo + 4)
    for j in 1:16
        h0 = ((qh >> (j - 1)) << 4) & 0x10
        h1 = (qh >> (j - 1 + 12)) & 0x10
        x[xo + j] = Float32(Int((y[yo + 8 + j] & 0x0f) | h0)) * d + m
        x[xo + j + 16] = Float32(Int((y[yo + 8 + j] >> 4) | h1)) * d + m
    end
    return x
end
