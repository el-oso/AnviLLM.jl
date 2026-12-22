# The product of a quantized weight with 3 to 16 activation columns (`matmul_few!`), with the
# weights read once, straight from global memory into the tile multiplies.
#
# A workgroup takes 16 weight rows and its 4 wavefronts split `K` in units of one block (256
# values): wavefront `w` takes units `w, w + 4, …`. Lane `l` of a wavefront decodes row `l % 16`
# of each unit into the second operand of the tile multiply (`mma_tile`'s B: column `l % 16`,
# values `8 * (l ÷ 16) .+ (0:7)` of each 16-value step) and supplies column `l % 16` of the
# activations as the first operand (A), so the lane's sums are its own row's, for the columns
# `8 * (l ÷ 16) .+ (0:7)`, and the scales of the row it decoded apply to them in the lane. The
# 4-bit quants enter the tile as they are; each 32-value sub-block's scale `d * sc` and minimum
# `dmin * m` are applied in `Float32`. The wavefronts' sums are added in local memory at the end.
#
# Two variants differ in how the activations enter the tile:
# - `Val(:int8)`: a pass (`few_quant_kernel!`) rounds each 32 values of a column to `Int8` with
#   one `Float32` scale and stores the scaled sum of the rounded values; the tile multiply is
#   `mma_tile_i8`, exact in `Int32`, and the minimum term is `dmin * m` times the stored sum.
# - `Val(:f16x2)`: the lanes read the `Float32` activations and split each into two `Float16`
#   parts (`tile_parts`), two tile multiplies per 16-value step. The minimum term is one more
#   pair of tile multiplies per unit: the lanes' sums of their 16 values of each sub-block times
#   the row's 8 sub-block minimums `m`, then `dmin`.
# With at most 8 columns (`H = 8`), the lanes of columns 8 to 15 load no activations.

const FEW_ROWS = 16
const FEW_WAVES = 4
const FEW_COLS = 3:16
# The few-column variant DFlash multiplies with.
const FEW_VARIANT = Val(:f16x2)
const FEW_WG = 32 * FEW_WAVES
# Bytes of one unit of `Val(:int8)` activations: for each of the 8 sub-blocks, 16 columns of 32
# quants, then the 8 × 16 scales and the 8 × 16 scaled sums (`Float32`).
const FEW_UNIT_BYTES = 8 * 16 * 32 + 2 * 8 * 16 * 4
const FEW_SCALES = 8 * 16 * 32
const FEW_SUMS = FEW_SCALES + 8 * 16 * 4

"""
    has_mma_tile_i8(backend) -> Bool

Whether `backend` defines `mma_tile_i8`, the integer form of `mma_tile`.
"""
has_mma_tile_i8(::KernelAbstractions.Backend) = false

# `D = A * B + C` over one wavefront in the lane layout of `mma_tile`, with 8 values of A (signed)
# and of B (unsigned) per lane packed as bytes into 2 words, value `i` (0-based) in byte `i % 4` of
# word `i ÷ 4`, and C and D in `Int32`.
function mma_tile_i8 end

# The formats with a few-column kernel.
few_format(fmt) = false
few_format(::Q4KFormat) = true

"""
    has_few(backend, fmt) -> Bool

Whether `matmul_few!` multiplies a `fmt` weight on `backend`: a format with a few-column
kernel, on a backend with `mma_tile` and `mma_tile_i8` and 32-lane wavefronts.
"""
has_few(backend, fmt) = few_format(fmt) && has_mma_tile(backend) && has_mma_tile_i8(backend) && default_reduction_width(backend) == 32

"""
    few_scratch_length(w::QWeight, T, variant) -> Int

Length of the activation scratch `matmul_few!` needs: for `Val(:int8)`, `Int8` values holding
the activations rounded per 32 values with their scales and sums; for `Val(:f16x2)`, `Int8`
values holding the `T` columns of activations as `Float32`, which a call with a `pair` needs.
"""
few_scratch_length(w::QWeight, T::Integer, ::Val{:int8}) = w.K ÷ block_elems(w.fmt) * FEW_UNIT_BYTES
few_scratch_length(w::QWeight, T::Integer, ::Val{:f16x2}) = 4 * T * w.K
few_scratch_length(w::QWeight, T::Integer, v::Val) = throw(ArgumentError(lazy"unknown few-column variant $v: use Val(:int8) or Val(:f16x2)"))

# --- Per-lane pieces, shared with the host emulation in the tests ------------------------

# Q4_K block at `base` (in `UInt32` words): `d`, `dmin` and the 8 sub-blocks' `(sc, m)`.
@inline function few_head(fmt::Q4KFormat, w, base)
    checkbounds(w, base + block_stride(fmt))
    h = header_words(w, base)
    dm = h[1].value
    d = Float32(reinterpret(Float16, dm % UInt16))
    dmin = Float32(reinterpret(Float16, (dm >> 16) % UInt16))
    return d, dmin, ntuple(s -> scale_min(h[2].value, h[3].value, h[4].value, s - 1), Val(8))
end

# The quants of chunk `j` (sub-blocks `2j` and `2j + 1`) a lane of half `h` multiplies: bytes
# `8h .+ (0:7)` and `16 + 8h .+ (0:7)` of the chunk's 32, as two words each.
@inline function few_qwords(::Q4KFormat, w, base, j, h)
    p = reinterpret(Core.LLVMPtr{NTuple{2, VecElement{UInt32}}, 1}, pointer(w))
    o = (base + 4 + 8j + 2h) ÷ 2
    return (map(v -> v.value, unsafe_load(p, o + 1, Val(8))), map(v -> v.value, unsafe_load(p, o + 3, Val(8))))
end

# Sub-block `n` (0 low, 1 high nibbles) of a chunk's words, one quant per byte.
@inline few_nibbles(ws::NTuple{2, UInt32}, n) = map(v -> (v >> (4n)) & 0x0f0f0f0f, ws)
# The 8 bytes of two words as `Float16` values.
@inline few_f16(ws::NTuple{2, UInt32}) = ntuple(k -> Float16((ws[(k - 1) ÷ 4 + 1] >> (8 * ((k - 1) % 4))) & 0xff), Val(8))

# 8 activations after `i0`, as a 16-byte-aligned vector load: from `x`, or from the `Float32`
# activations `few_pre_kernel!` leaves in an `Int8` scratch.
@inline few_x8(x, ::Nothing, i0) = vload8(x, i0)
@inline few_x8(xs::AbstractVector{Int8}, ::Nothing, i0) = few_f32x8(xs, 4i0)

# `f(…f(f(acc, 0), 1)…, N - 1)`, written out: a recursion over the steps would defeat inference.
@generated function few_fold(f, acc, ::Val{N}) where {N}
    ex = :acc
    for s in 0:(N - 1)
        ex = :(f($ex, $s))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end

# One unit's products added to the lane's sums `acc`, `Val(:f16x2)`: `base` is the row's block,
# `xo` the 0-based index of the unit's first activation of the lane's column, which it reads when
# `has`. Per sub-block: four tile multiplies (two steps, two parts) into a fresh sum, scaled by
# `d * sc` into `acc`; then the minimum term of the whole unit.
@inline function few_unit(::Val{:f16x2}, acc, fmt, w, x, pair, base, xo, h, has, backend)
    d, dmin, sm = few_head(fmt, w, base)
    q = ntuple(j -> few_qwords(fmt, w, base, j - 1, h), Val(4))
    acc, ps = few_fold((acc, zero8()), Val(8)) do (acc, ps), s
        @inline
        j, n = divrem(s, 2)
        x0 = has ? few_x8(x, pair, xo + 32s + 8h) : zero8()
        x1 = has ? few_x8(x, pair, xo + 32s + 16 + 8h) : zero8()
        c = mma_parts_sum(tile_parts(x0), (few_f16(few_nibbles(q[j + 1][1], n)),), zero8(), backend)
        c = mma_parts_sum(tile_parts(x1), (few_f16(few_nibbles(q[j + 1][2], n)),), c, backend)
        dsc = d * sm[s + 1][1]
        (map((a, ci) -> muladd(dsc, ci, a), acc, c), Base.setindex(ps, (sum(x0) + sum(x1)) * 0.0625f0, s + 1))
    end
    # A's column `8h + s` is this lane's sum of sub-block `s` divided by 16, B's row `8h + s` its
    # row's `m`: the product sums both halves' sums of each sub-block times `m`. The division keeps a
    # sum of 16 values below 65504 in `Float16` wherever the values are.
    cm = mma_parts_sum(tile_parts(ps), (map(t -> Float16(t[2]), sm),), zero8(), backend)
    return map((a, ci) -> muladd(-16dmin, ci, a), acc, cm)
end

# One unit, `Val(:int8)`: `xs` is the rounded activations, `ub` the unit's first byte there.
@inline function few_unit(::Val{:int8}, acc, fmt, w, xs, pair, base, ub, h, has, r, backend)
    d, dmin, sm = few_head(fmt, w, base)
    q = ntuple(j -> few_qwords(fmt, w, base, j - 1, h), Val(4))
    p8 = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(xs))
    return few_fold(acc, Val(8)) do acc, s
        @inline
        j, n = divrem(s, 2)
        a = has ? map(v -> v.value, unsafe_load(p8, (ub + (s * 16 + r) * 32 + 16h) ÷ 16 + 1, Val(16))) : (0x00000000, 0x00000000, 0x00000000, 0x00000000)
        c0 = mma_tile_i8((a[1], a[2]), few_nibbles(q[j + 1][1], n), ntuple(_ -> Int32(0), Val(8)), backend)
        c = mma_tile_i8((a[3], a[4]), few_nibbles(q[j + 1][2], n), c0, backend)
        dx = few_f32x8(xs, ub + FEW_SCALES + (s * 16 + 8h) * 4)
        sx = few_f32x8(xs, ub + FEW_SUMS + (s * 16 + 8h) * 4)
        dsc = d * sm[s + 1][1]
        dm = dmin * sm[s + 1][2]
        ntuple(v -> muladd(-dm, sx[v], muladd(dsc * dx[v], Float32(c[v]), acc[v])), Val(8))
    end
end

# The 8 `Float32` values at byte `b` (a multiple of 32) of `xs`.
@inline function few_f32x8(xs, b)
    p = reinterpret(Core.LLVMPtr{NTuple{8, VecElement{Float32}}, 1}, pointer(xs))
    return map(v -> v.value, unsafe_load(p, b ÷ 32 + 1, Val(16)))
end

# The sums of lane `lane` of wavefront `wave` of the workgroup whose first row is `row0`: its row
# `row0 + lane % 16` (the last row for lanes past `M`) times the columns `8 * (lane ÷ 16) .+ (0:7)`,
# over the wavefront's units.
@inline function few_lane(variant::Val, fmt, w, xs, pair, row0, wave, lane, T, ::Val{K}, ::Val{M}, ::Val{H}, backend) where {K, M, H}
    NU = K ÷ block_elems(fmt)
    r = lane % 16
    h = lane ÷ 16
    row = min(row0 + r, M - 1)
    has = r < min(T, H)
    acc = zero8()
    u = wave
    while u < NU
        base = (row * NU + u) * block_stride(fmt)
        acc = few_lane_unit(variant, acc, fmt, w, xs, pair, base, u, r, h, has, Val(K), backend)
        u += FEW_WAVES
    end
    return acc
end
@inline few_lane_unit(v::Val{:f16x2}, acc, fmt, w, x, pair, base, u, r, h, has, ::Val{K}, backend) where {K} =
    few_unit(v, acc, fmt, w, x, pair, base, r * K + u * block_elems(fmt), h, has, backend)
@inline few_lane_unit(v::Val{:int8}, acc, fmt, w, xs, pair, base, u, r, h, has, ::Val{K}, backend) where {K} =
    few_unit(v, acc, fmt, w, xs, pair, base, u * FEW_UNIT_BYTES, h, has, r, backend)

# Wavefronts 1 to 3 leave their sums in `part`; wavefront 0 adds them to its own in wavefront order.
@inline function few_park!(part, acc, wave, lane)
    if wave > 0
        ntuple(v -> (part[((wave - 1) * 8 + v - 1) * 32 + lane + 1] = acc[v]; nothing), Val(8))
    end
    return nothing
end
@inline few_total(part, acc, lane) =
    ntuple(v -> ((acc[v] + part[(v - 1) * 32 + lane + 1]) + part[(8 + v - 1) * 32 + lane + 1]) + part[(16 + v - 1) * 32 + lane + 1], Val(8))

# Column `8h + v - 1` of the lane's row goes to `y[col * ldy + yoff + row + 1]`.
@inline function few_store!(y, tot, row0, lane, T, ldy, yoff, M)
    row = row0 + lane % 16
    h = lane ÷ 16
    ntuple(Val(8)) do v
        col = 8h + v - 1
        row < M && col < T && (y[col * ldy + yoff + row + 1] = tot[v])
        nothing
    end
    return nothing
end

@kernel function few_kernel!(y, w, xs, pair, fmt, variant, T, ldy, yoff, ::Val{K}, ::Val{M}, ::Val{H}, backend) where {K, M, H}
    li = @index(Local, Linear)
    g = @index(Group, Linear)
    wave, lane = divrem(li - 1, 32)
    part = @localmem Float32 (3 * 8 * 32,)
    row0 = (g - 1) * FEW_ROWS
    acc = few_lane(variant, fmt, w, xs, pair, row0, wave, lane, T, Val(K), Val(M), Val(H), backend)
    few_park!(part, acc, wave, lane)
    @synchronize
    if iszero(wave)
        few_store!(y, few_total(part, acc, lane), row0, lane, T, ldy, yoff, M)
    end
end

# `f(x[i], u[i])` as `Float32` at byte `4(i - 1)` of `xs`, for `Val(:f16x2)` with a pair: the product
# kernel reads only `Float32` activations.
@kernel function few_pre_kernel!(xs, x, pair, n)
    i = @index(Global, Linear)
    i <= n && few_pre_store!(xs, x, pair, i)
end
@inline function few_pre_store!(xs, x, pair, i)
    unsafe_store!(reinterpret(Core.LLVMPtr{Float32, 1}, pointer(xs)), mm_value(x, pair, i), i)
    return nothing
end

# `Val(:int8)`'s activations: column `t`'s sub-block `s` of unit `u` (thread `(u * 8 + s) * T + t`)
# rounded to `Int8` with scale `amax / 127`, stored with its scale and the scale times the sum of
# the rounded values. The quants are stored in the order `0:7, 16:23, 8:15, 24:31`, so lane half
# `h` reads its two steps' 8 values as 16 contiguous bytes at `16h`.
@kernel function few_quant_kernel!(xs, x, pair, T, ::Val{K}) where {K}
    i = @index(Global, Linear) - 1
    us, t = divrem(i, T)
    u, s = divrem(us, 8)
    if u < K ÷ 256
        few_quant_sub!(xs, x, pair, t, u, s, K)
    end
end

@inline function few_quant_sub!(xs, x, pair, t, u, s, K)
    d, q = few_round(ntuple(k -> mm_value(x, pair, t * K + u * 256 + 32s + k), Val(32)))
    o = u * FEW_UNIT_BYTES + (s * 16 + t) * 32
    ntuple(Val(32)) do k
        xs[o + few_slot(k - 1) + 1] = q[k] % Int8
        nothing
    end
    p = reinterpret(Core.LLVMPtr{Float32, 1}, pointer(xs))
    f = (u * FEW_UNIT_BYTES + FEW_SCALES) ÷ 4 + s * 16 + t
    unsafe_store!(p, d, f + 1)
    unsafe_store!(p, d * Float32(few_fold((a, k) -> a + q[k + 1], Int32(0), Val(32))), f + 8 * 16 + 1)
    return nothing
end

# The stored position of value `k` (0-based) of a sub-block: `0:7` and `24:31` stay, `8:15` and
# `16:23` swap.
@inline few_slot(k) = ifelse(8 <= k < 24, xor(k, 24), k)

# 32 values rounded to `Int32` quants in `-127:127` with scale `d = amax / 127`. A scale below
# `floatmin` (`1 / d` overflows below about 2.9e-39) makes the block zeros (`d = 0`, every quant 0). A NaN keeps
# `d = NaN` (`max` propagates it), so the block's column of the product comes out NaN.
@inline function few_round(v::NTuple{32, Float32})
    # Folds and `ntuple` rather than `map` and `maximum`: Base takes tuples of 32 or more
    # values through a `Vector{Any}`.
    d = few_fold((a, k) -> max(a, abs(v[k + 1])), 0.0f0, Val(32)) / 127.0f0
    tiny = d < floatmin(Float32)
    id = tiny ? 0.0f0 : 1.0f0 / d
    return ifelse(tiny, 0.0f0, d), ntuple(k -> tiny ? Int32(0) : unsafe_trunc(Int32, round(v[k] * id)), Val(32))
end

# Throws unless `scratch` is a 16-byte-aligned `Int8` vector of at least `need` values.
function few_check_scratch(scratch, need, what)
    scratch isa DenseVec{Int8} && length(scratch) >= need ||
        throw(ArgumentError(lazy"$what needs an Int8 scratch of at least $need values, got $(summary(scratch))"))
    iszero(UInt(pointer(scratch)) % 16) || throw(ArgumentError("the scratch must be 16-byte aligned"))
    return nothing
end

"""
    matmul_few!(y, w::QWeight, x, T, variant; ldy = w.M, yoff = 0, pair = nothing, scratch) -> y

`y[t * ldy + yoff .+ (1:w.M)] = W * x[t * w.K .+ (1:w.K)]` for the `T` columns `t = 0:(T - 1)`
of `x`, with `3 <= T <= 16`, on a backend with [`has_few`](@ref) for `w.fmt`. With
`pair = (u, f)` the activations are `f.(x, u)`.

`variant` is `Val(:int8)`, which rounds each 32 activations to `Int8` with a `Float32` scale
into `scratch` (an `Int8` vector of at least [`few_scratch_length`](@ref) values) before the
products, or `Val(:f16x2)`, which multiplies the activations as two `Float16` parts each. With a
`pair`, `Val(:f16x2)` first forms `f.(x, u)` in `scratch` (an `Int8` vector of at least
`few_scratch_length` values); without one it does not use `scratch`, which may be `nothing`.
`FEW_VARIANT` is the variant DFlash uses.

For `Val(:f16x2)` the activations must lie below 65504 in magnitude: they enter the tile as
`Float16` parts. `Val(:int8)` takes any finite activations; a 32-value block whose largest
magnitude is below `127 * floatmin(Float32)` multiplies as zeros. With either variant a NaN
activation makes its column of `y` NaN. Throws `ArgumentError` for a `T`, format or backend without a
few-column kernel and for mismatched sizes.
"""
function matmul_few!(
        y::DenseVec{Float32}, w::QWeight, x::DenseVec{Float32}, T::Integer, variant::Val;
        ldy::Integer = w.M, yoff::Integer = 0, pair::Union{Nothing, Tuple{DenseVec{Float32}, Any}} = nothing, scratch,
    )
    (; fmt, K, M) = w
    variant in (Val(:int8), Val(:f16x2)) || throw(ArgumentError(lazy"unknown few-column variant $variant: use Val(:int8) or Val(:f16x2)"))
    T in FEW_COLS || throw(ArgumentError(lazy"T = $T is outside the few-column range $FEW_COLS"))
    few_format(fmt) || throw(ArgumentError(lazy"matmul_few! has no kernel for $(nameof(typeof(fmt)))"))
    backend = get_backend(y)
    has_few(backend, fmt) || throw(ArgumentError(lazy"matmul_few! needs has_few, which $(nameof(typeof(backend))) does not provide for $(nameof(typeof(fmt)))"))
    nu, rem = divrem(K, block_elems(fmt))
    nu > 0 && iszero(rem) || throw(ArgumentError(lazy"K = $K is not a positive multiple of $(block_elems(fmt))"))
    length(x) >= T * K || throw(ArgumentError(lazy"x has $(length(x)) values, $T columns of K = $K need $(T * K)"))
    isnothing(pair) || length(first(pair)) >= T * K || throw(DimensionMismatch(lazy"the pair's u has $(length(first(pair))) values, $T columns of K = $K need $(T * K)"))
    ldy >= M && yoff >= 0 || throw(ArgumentError(lazy"ldy = $ldy must be at least M = $M and yoff = $yoff not negative"))
    length(y) >= (T - 1) * ldy + yoff + M || throw(ArgumentError(lazy"y has $(length(y)) values but $T columns of M = $M need $((T - 1) * ldy + yoff + M)"))
    check_weight_eltype(fmt, w.data)
    sizeof(w.data) >= M * nu * block_bytes(fmt) || throw(ArgumentError(lazy"w has $(sizeof(w.data)) bytes but $M rows need $(M * nu * block_bytes(fmt))"))
    H = T <= 8 ? 8 : 16
    ndrange = cld(M, FEW_ROWS) * FEW_WG
    if variant === Val(:int8)
        few_check_scratch(scratch, few_scratch_length(w, T, variant), "Val(:int8)")
        few_quant_kernel!(backend, 256)(scratch, x, pair, Int(T), Val(Int(K)); ndrange = nu * 8 * T)
        few_kernel!(backend, FEW_WG)(y, w.data, scratch, nothing, fmt, variant, Int(T), Int(ldy), Int(yoff), Val(Int(K)), Val(Int(M)), Val(H), backend; ndrange)
    else
        if isnothing(pair)
            iszero(UInt(pointer(x)) % 16) || throw(ArgumentError("x must be 16-byte aligned"))
            few_kernel!(backend, FEW_WG)(y, w.data, x, nothing, fmt, variant, Int(T), Int(ldy), Int(yoff), Val(Int(K)), Val(Int(M)), Val(H), backend; ndrange)
        else
            few_check_scratch(scratch, few_scratch_length(w, T, variant), "Val(:f16x2) with a pair")
            few_pre_kernel!(backend, 256)(scratch, x, pair, Int(T * K); ndrange = T * K)
            few_kernel!(backend, FEW_WG)(y, w.data, scratch, nothing, fmt, variant, Int(T), Int(ldy), Int(yoff), Val(Int(K)), Val(Int(M)), Val(H), backend; ndrange)
        end
    end
    return y
end

# --- Product routes ---------------------------------------------------------------------------

# The path each (format, K, M, T) product takes on the device the logs were measured on: for each
# measured shape, the fastest of the paths measured for it, with its time in µs and the log it
# comes from (`ROUTE_LOGS`). `:few` is `matmul_few!` with `FEW_VARIANT`, `:cols` is
# `matvec_cols!` and `:tile` is `matmul!`. Generated by `bench/remeasure/route_table.jl`.
const ROUTE_LOGS = (
    G0 = "bench/remeasure/dflash7b/G0_products.log",
    G2 = "bench/remeasure/dflash7b/G2_few.log",
    G3pre = "bench/remeasure/dflash7b/G3_few_pre.log",
    X5 = "bench/remeasure/dflash7b/X5_route_all_T.log",
)
const PRODUCT_ROUTES = Dict{Tuple{Symbol, Int, Int, Int}, @NamedTuple{route::Symbol, us::Float64, log::Symbol}}(
    (:BF16Format, 6656, 256, 1) => (route = :cols, us = 38.3, log = :G0),
    (:BF16Format, 6656, 256, 2) => (route = :cols, us = 39.1, log = :G0),
    (:BF16Format, 6656, 256, 3) => (route = :cols, us = 44.5, log = :G0),
    (:BF16Format, 6656, 256, 4) => (route = :cols, us = 46.1, log = :G0),
    (:BF16Format, 6656, 256, 8) => (route = :cols, us = 58.2, log = :G0),
    (:BF16Format, 6656, 256, 9) => (route = :tile, us = 212.6, log = :G0),
    (:BF16Format, 6656, 256, 12) => (route = :tile, us = 212.7, log = :G0),
    (:BF16Format, 6656, 256, 16) => (route = :tile, us = 211.6, log = :G0),
    (:BF16Format, 6656, 1664, 1) => (route = :cols, us = 52.2, log = :G0),
    (:BF16Format, 6656, 1664, 2) => (route = :cols, us = 55.6, log = :G0),
    (:BF16Format, 6656, 1664, 3) => (route = :cols, us = 65.5, log = :G0),
    (:BF16Format, 6656, 1664, 4) => (route = :cols, us = 74.1, log = :G0),
    (:BF16Format, 6656, 1664, 8) => (route = :cols, us = 152.0, log = :G0),
    (:BF16Format, 6656, 1664, 9) => (route = :tile, us = 207.4, log = :G0),
    (:BF16Format, 6656, 1664, 12) => (route = :tile, us = 209.7, log = :G0),
    (:BF16Format, 6656, 1664, 16) => (route = :tile, us = 187.6, log = :G0),
    (:Q4KFormat, 4096, 6656, 1) => (route = :cols, us = 50.4, log = :G0),
    (:Q4KFormat, 4096, 6656, 2) => (route = :cols, us = 52.9, log = :G0),
    (:Q4KFormat, 4096, 6656, 3) => (route = :cols, us = 59.1, log = :G0),
    (:Q4KFormat, 4096, 6656, 4) => (route = :cols, us = 63.9, log = :G0),
    (:Q4KFormat, 4096, 6656, 8) => (route = :cols, us = 76.4, log = :G0),
    (:Q4KFormat, 4096, 6656, 9) => (route = :tile, us = 286.0, log = :G0),
    (:Q4KFormat, 4096, 6656, 12) => (route = :tile, us = 284.6, log = :G0),
    (:Q4KFormat, 4096, 6656, 16) => (route = :few, us = 74.3, log = :G2),
    (:Q4KFormat, 6656, 256, 1) => (route = :cols, us = 38.1, log = :G0),
    (:Q4KFormat, 6656, 256, 2) => (route = :cols, us = 38.9, log = :G0),
    (:Q4KFormat, 6656, 256, 3) => (route = :cols, us = 44.1, log = :G0),
    (:Q4KFormat, 6656, 256, 4) => (route = :cols, us = 45.7, log = :G0),
    (:Q4KFormat, 6656, 256, 8) => (route = :few, us = 49.1, log = :G2),
    (:Q4KFormat, 6656, 256, 9) => (route = :tile, us = 219.7, log = :G0),
    (:Q4KFormat, 6656, 256, 12) => (route = :tile, us = 219.4, log = :G0),
    (:Q4KFormat, 6656, 256, 16) => (route = :few, us = 49.5, log = :G2),
    (:Q4KFormat, 6656, 1024, 1) => (route = :cols, us = 41.1, log = :G0),
    (:Q4KFormat, 6656, 1024, 2) => (route = :cols, us = 44.5, log = :G0),
    (:Q4KFormat, 6656, 1024, 3) => (route = :few, us = 50.4, log = :G2),
    (:Q4KFormat, 6656, 1024, 4) => (route = :few, us = 50.2, log = :G2),
    (:Q4KFormat, 6656, 1024, 8) => (route = :few, us = 50.7, log = :G2),
    (:Q4KFormat, 6656, 1024, 9) => (route = :tile, us = 218.5, log = :G0),
    (:Q4KFormat, 6656, 1024, 12) => (route = :tile, us = 218.0, log = :G0),
    (:Q4KFormat, 6656, 1024, 16) => (route = :few, us = 52.0, log = :G2),
    (:Q4KFormat, 6656, 4096, 1) => (route = :cols, us = 50.2, log = :G0),
    (:Q4KFormat, 6656, 4096, 2) => (route = :cols, us = 53.3, log = :G0),
    (:Q4KFormat, 6656, 4096, 3) => (route = :cols, us = 59.5, log = :G0),
    (:Q4KFormat, 6656, 4096, 4) => (route = :cols, us = 62.3, log = :G0),
    (:Q4KFormat, 6656, 4096, 8) => (route = :cols, us = 77.8, log = :G0),
    (:Q4KFormat, 6656, 4096, 9) => (route = :tile, us = 276.4, log = :G0),
    (:Q4KFormat, 6656, 4096, 12) => (route = :tile, us = 279.2, log = :G0),
    (:Q4KFormat, 6656, 4096, 16) => (route = :few, us = 83.4, log = :G2),
    (:Q4KFormat, 6656, 19968, 1) => (route = :cols, us = 116.4, log = :G0),
    (:Q4KFormat, 6656, 19968, 2) => (route = :cols, us = 130.0, log = :G0),
    (:Q4KFormat, 6656, 19968, 3) => (route = :cols, us = 148.4, log = :G0),
    (:Q4KFormat, 6656, 19968, 4) => (route = :cols, us = 168.0, log = :G0),
    (:Q4KFormat, 6656, 19968, 8) => (route = :few, us = 223.8, log = :G2),
    (:Q4KFormat, 6656, 19968, 9) => (route = :tile, us = 1117.5, log = :G0),
    (:Q4KFormat, 6656, 19968, 12) => (route = :tile, us = 1112.6, log = :G0),
    (:Q4KFormat, 6656, 19968, 16) => (route = :few, us = 234.2, log = :G2),
    (:Q4KFormat, 6656, 202048, 1) => (route = :cols, us = 1323.0, log = :G0),
    (:Q4KFormat, 6656, 202048, 2) => (route = :cols, us = 1333.0, log = :G0),
    (:Q4KFormat, 6656, 202048, 3) => (route = :cols, us = 1338.1, log = :G0),
    (:Q4KFormat, 6656, 202048, 4) => (route = :cols, us = 1377.3, log = :G0),
    (:Q4KFormat, 6656, 202048, 8) => (route = :few, us = 2052.2, log = :G2),
    (:Q4KFormat, 6656, 202048, 9) => (route = :tile, us = 10988.0, log = :G0),
    (:Q4KFormat, 6656, 202048, 12) => (route = :tile, us = 10984.8, log = :G0),
    (:Q4KFormat, 6656, 202048, 16) => (route = :few, us = 2141.3, log = :G2),
    (:Q4KFormat, 19968, 6656, 1) => (route = :cols, us = 127.8, log = :G0),
    (:Q4KFormat, 19968, 6656, 2) => (route = :cols, us = 134.4, log = :G0),
    (:Q4KFormat, 19968, 6656, 3) => (route = :cols, us = 155.6, log = :G0),
    (:Q4KFormat, 19968, 6656, 4) => (route = :cols, us = 181.4, log = :G0),
    (:Q4KFormat, 19968, 6656, 8) => (route = :cols, us = 371.5, log = :G0),
    (:Q4KFormat, 19968, 6656, 9) => (route = :tile, us = 1314.5, log = :G0),
    (:Q4KFormat, 19968, 6656, 12) => (route = :tile, us = 1312.9, log = :G0),
    (:Q4KFormat, 19968, 6656, 16) => (route = :few, us = 258.5, log = :G3pre),
    (:Q4KFormat, 33280, 6656, 1) => (route = :cols, us = 248.4, log = :G0),
    (:Q4KFormat, 33280, 6656, 2) => (route = :cols, us = 264.1, log = :G0),
    (:Q4KFormat, 33280, 6656, 3) => (route = :cols, us = 292.3, log = :G0),
    (:Q4KFormat, 33280, 6656, 4) => (route = :cols, us = 323.7, log = :G0),
    (:Q4KFormat, 33280, 6656, 8) => (route = :few, us = 380.0, log = :G2),
    (:Q4KFormat, 33280, 6656, 9) => (route = :tile, us = 2240.8, log = :G0),
    (:Q4KFormat, 33280, 6656, 12) => (route = :tile, us = 2138.2, log = :G0),
    (:Q4KFormat, 33280, 6656, 16) => (route = :few, us = 419.0, log = :G2),
)

# Whether `route` can multiply `w` by `T` columns on `backend`.
function route_available(route::Symbol, w::QWeight, T::Integer, backend)
    route === :tile && return true
    route === :cols && return 0 < T <= COLS_MAX
    route === :few && return T in FEW_COLS && has_few(backend, w.fmt) && iszero(w.K % block_elems(w.fmt))
    throw(ArgumentError(lazy"unknown product route $route: use :few, :cols or :tile"))
end

"""
    product_route(w::QWeight, T, backend) -> Symbol

The path that multiplies `w` by `T` columns: `:few`, `:cols` or `:tile`. A measured shape takes
the fastest path measured for it (`PRODUCT_ROUTES`) when `backend` can run it; any other product
takes `:cols` for `T <= COLS_MAX` and `:tile` (`matmul!`) beyond.
"""
function product_route(w::QWeight, T::Integer, backend)
    r = get(PRODUCT_ROUTES, (nameof(typeof(w.fmt)), Int(w.K), Int(w.M), Int(T)), nothing)
    isnothing(r) || route_available(r.route, w, T, backend) || (r = nothing)
    return isnothing(r) ? (T <= COLS_MAX ? :cols : :tile) : r.route
end

# The path `dflash_product!` takes: `prefer` where `w` and `T` allow it, else `product_route`.
resolve_route(w::QWeight, T::Integer, backend, prefer) =
    !isnothing(prefer) && route_available(prefer, w, T, backend) ? prefer : product_route(w, T, backend)

"""
    dflash_product!(y, w::QWeight, x, T, scratch; pair = nothing, ldy = w.M, yoff = 0, parts = 2, prefer = nothing) -> y

`y[t * ldy + yoff .+ (1:w.M)] = w * x[t * w.K .+ (1:w.K)]` for the `T` columns `t = 0:(T - 1)` of `x`
(`T * w.K` values), by the path `product_route` gives; `prefer` names a path to take instead where
`w` and `T` allow it. With `pair = (u, f)` the activations are `f.(x, u)`: formed by the
product on `:few` (into `scratch.few`) and `:tile`, apart on `:cols` (into `scratch.act`).

`scratch` has the fields `packed` (the `Float16` vector `matmul!` takes), `act` (`Float32`, `T * w.K`
values, used by `:cols` with a `pair`) and `few` (`Int8`, [`few_scratch_length`](@ref) values, used
by `:few` with a `pair`); a field the call does not use may be `nothing`.
"""
function dflash_product!(y, w::QWeight, x, T::Integer, scratch; pair = nothing, ldy::Integer = w.M, yoff::Integer = 0, parts::Integer = 2, prefer = nothing)
    route = resolve_route(w, T, get_backend(y), prefer)
    if route === :few
        isnothing(pair) ? matmul_few!(y, w, x, T, FEW_VARIANT; ldy, yoff, scratch = nothing) :
            matmul_few!(y, w, x, T, FEW_VARIANT; ldy, yoff, pair, scratch = scratch.few)
    elseif route === :cols
        if isnothing(pair)
            matvec_cols!(y, w, x, T; ldy, yoff)
        else
            act = view(scratch.act, 1:(w.K * T))
            act .= last(pair).(x, first(pair))
            matvec_cols!(y, w, act, T; ldy, yoff)
        end
    else
        matmul!(y, w.data, x, w.fmt, w.K, w.M; parts, packed = scratch.packed, ldy, yoff, pair)
    end
    return y
end
