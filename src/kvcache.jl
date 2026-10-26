# Quantized key/value cache rows: the stored bytes of one head's row of `hd` values in a
# 32-value block format (`Q8_0Format`, `Q4_0Format`, `Q4_1Format`, `Q5_0Format`,
# `Q5_1Format`, `IQ4_NLFormat`), as ggml's `quantize_row_*_ref` writes them and
# `dequantize_row_*` reads them. IQ4_NL follows the cache copy of llama.cpp's GPU backends
# (CUDA/HIP `quantize_f32_iq4_nl_block`, Vulkan `copy_to_quant.comp`), which differs from
# ggml's CPU quantizer for that format. Host reference implementations, one block at a time.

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

# Writes `v`'s bytes to `dst` from index `i` (native order: little-endian on every supported
# host); returns the index after them.
@inline function put_bytes!(dst, i, v)
    for (k, b) in enumerate(reinterpret(UInt8, [v]))
        dst[i + k - 1] = b
    end
    return i + sizeof(v)
end

@inline get_bytes(::Type{T}, src, i) where {T} = only(reinterpret(T, src[i:(i + sizeof(T) - 1)]))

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
        quantize_kv_block!(view(dst, (b * bb + 1):((b + 1) * bb)), fmt, view(x, (b * be + 1):((b + 1) * be)))
    end
    return dst
end

function quantize_kv_block!(y, ::Q8_0Format, x)
    amax = maximum(abs, x)
    d = amax / 127.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    put_bytes!(y, 1, Float16(d))
    for j in 1:32
        y[2 + j] = reinterpret(UInt8, unsafe_trunc(Int8, round(x[j] * id, RoundNearestTiesAway)))
    end
    return y
end

# The value of largest magnitude, with its sign; the first one on ties.
function signed_max(x)
    amax, m = 0.0f0, 0.0f0
    for v in x
        if amax < abs(v)
            amax, m = abs(v), v
        end
    end
    return m
end

function quantize_kv_block!(y, ::Q4_0Format, x)
    d = signed_max(x) / -8.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    put_bytes!(y, 1, Float16(d))
    for j in 1:16
        xi0 = min(15, trunc8(x[j] * id + 8.5f0))
        xi1 = min(15, trunc8(x[j + 16] * id + 8.5f0))
        y[2 + j] = UInt8(xi0) | UInt8(xi1) << 4
    end
    return y
end

function quantize_kv_block!(y, ::Q4_1Format, x)
    lo, hi = extrema(x)
    d = (hi - lo) / 15.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    put_bytes!(y, 1, Float16(d))
    put_bytes!(y, 3, Float16(lo))
    for j in 1:16
        xi0 = min(15, trunc8((x[j] - lo) * id + 0.5f0))
        xi1 = min(15, trunc8((x[j + 16] - lo) * id + 0.5f0))
        y[4 + j] = UInt8(xi0) | UInt8(xi1) << 4
    end
    return y
end

function quantize_kv_block!(y, ::Q5_0Format, x)
    d = signed_max(x) / -16.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    put_bytes!(y, 1, Float16(d))
    qh = UInt32(0)
    for j in 1:16
        xi0 = UInt8(min(31, trunc8(x[j] * id + 16.5f0)))
        xi1 = UInt8(min(31, trunc8(x[j + 16] * id + 16.5f0)))
        y[6 + j] = (xi0 & 0x0f) | (xi1 & 0x0f) << 4
        qh |= UInt32((xi0 & 0x10) >> 4) << (j - 1)
        qh |= UInt32((xi1 & 0x10) >> 4) << (j - 1 + 16)
    end
    put_bytes!(y, 3, qh)
    return y
end

function quantize_kv_block!(y, ::Q5_1Format, x)
    lo, hi = extrema(x)
    d = (hi - lo) / 31.0f0
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    put_bytes!(y, 1, Float16(d))
    put_bytes!(y, 3, Float16(lo))
    qh = UInt32(0)
    for j in 1:16
        xi0 = UInt8(trunc8((x[j] - lo) * id + 0.5f0))
        xi1 = UInt8(trunc8((x[j + 16] - lo) * id + 0.5f0))
        y[8 + j] = (xi0 & 0x0f) | (xi1 & 0x0f) << 4
        qh |= UInt32((xi0 & 0x10) >> 4) << (j - 1)
        qh |= UInt32((xi1 & 0x10) >> 4) << (j - 1 + 16)
    end
    put_bytes!(y, 5, qh)
    return y
end

# The codebook entry nearest `x`, 0-based; the lower one when `x` is equally far from two.
function iq4nl_index(x::Float32)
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
function quantize_kv_block!(y, ::IQ4_NLFormat, x)
    d = signed_max(x) / Float32(IQ4NL_VALUES[1])
    id = iszero(d) ? 0.0f0 : 1.0f0 / d
    sumqx, sumq2 = 0.0f0, 0.0f0
    for j in 1:16
        x0, x1 = x[j], x[j + 16]
        i0, i1 = iq4nl_index(x0 * id), iq4nl_index(x1 * id)
        y[2 + j] = UInt8(i0) | UInt8(i1) << 4
        v0, v1 = Float32(IQ4NL_VALUES[i0 + 1]), Float32(IQ4NL_VALUES[i1 + 1])
        w0, w1 = x0 * x0, x1 * x1
        sumqx += w0 * v0 * x0 + w1 * v1 * x1
        sumq2 += w0 * v0 * v0 + w1 * v1 * v1
    end
    put_bytes!(y, 1, Float16(sumq2 > 0 ? sumqx / sumq2 : d))
    return y
end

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
        dequantize_kv_block!(view(x, (b * be + 1):((b + 1) * be)), fmt, view(src, (b * bb + 1):((b + 1) * bb)))
    end
    return x
end

function dequantize_kv_block!(x, ::Q8_0Format, y)
    d = Float32(get_bytes(Float16, y, 1))
    for j in 1:32
        x[j] = Float32(reinterpret(Int8, y[2 + j])) * d
    end
    return x
end

function dequantize_kv_block!(x, ::Q4_0Format, y)
    d = Float32(get_bytes(Float16, y, 1))
    for j in 1:16
        x[j] = Float32(Int(y[2 + j] & 0x0f) - 8) * d
        x[j + 16] = Float32(Int(y[2 + j] >> 4) - 8) * d
    end
    return x
end

function dequantize_kv_block!(x, ::Q4_1Format, y)
    d = Float32(get_bytes(Float16, y, 1))
    m = Float32(get_bytes(Float16, y, 3))
    for j in 1:16
        x[j] = Float32(y[4 + j] & 0x0f) * d + m
        x[j + 16] = Float32(y[4 + j] >> 4) * d + m
    end
    return x
end

function dequantize_kv_block!(x, ::IQ4_NLFormat, y)
    d = Float32(get_bytes(Float16, y, 1))
    for j in 1:16
        x[j] = d * Float32(IQ4NL_VALUES[(y[2 + j] & 0x0f) + 1])
        x[j + 16] = d * Float32(IQ4NL_VALUES[(y[2 + j] >> 4) + 1])
    end
    return x
end

function dequantize_kv_block!(x, ::Q5_0Format, y)
    d = Float32(get_bytes(Float16, y, 1))
    qh = get_bytes(UInt32, y, 3)
    for j in 1:16
        h0 = ((qh >> (j - 1)) << 4) & 0x10
        h1 = (qh >> (j - 1 + 12)) & 0x10
        x[j] = Float32(Int((y[6 + j] & 0x0f) | h0) - 16) * d
        x[j + 16] = Float32(Int((y[6 + j] >> 4) | h1) - 16) * d
    end
    return x
end

function dequantize_kv_block!(x, ::Q5_1Format, y)
    d = Float32(get_bytes(Float16, y, 1))
    m = Float32(get_bytes(Float16, y, 3))
    qh = get_bytes(UInt32, y, 5)
    for j in 1:16
        h0 = ((qh >> (j - 1)) << 4) & 0x10
        h1 = (qh >> (j - 1 + 12)) & 0x10
        x[j] = Float32(Int((y[8 + j] & 0x0f) | h0)) * d + m
        x[j + 16] = Float32(Int((y[8 + j] >> 4) | h1)) * d + m
    end
    return x
end
