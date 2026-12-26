# The product of a quantized weight with 3 to 16 activation columns (`matmul_few!`), with the
# weights read once, straight from global memory into the tile multiplies.
#
# A workgroup takes 16 weight rows and its 4 wavefronts split `K` in units of one block (256
# values): wavefront `w` takes units `w, w + 4, …`. Lane `l` of a wavefront decodes row `l % 16`
# of each unit into the second operand of the tile multiply (`mma_tile`'s B: column `l % 16`,
# values `8 * (l ÷ 16) .+ (0:7)` of each 16-value step) and supplies column `l % 16` of the
# activations as the first operand (A), so the lane's sums are its own row's, for the columns
# `8 * (l ÷ 16) .+ (0:7)`, and the scales of the row it decoded apply to them in the lane. The
# 4-bit quants enter the tile as they are; each 32-value sub-block's scale and minimum are
# applied in `Float32`. The wavefronts' sums are added in local memory at the end.
#
# Two variants differ in how the activations enter the tile:
# - `Val(:int8)`: a pass (`few_quant_kernel!`) rounds each 32 values of a column to `Int8` with
#   one `Float32` scale `dx` and stores `sx`, `dx` times the sum of the rounded values; the tile
#   multiply is `mma_tile_i8`, exact in `Int32`. Per sub-block the integer dot `c` times the
#   integer scale `sc` is converted to `Float32` once (exact: below 2^24) and added times `dx`
#   into `sd`, and `m * sx` into `sm`; per unit the lane's sums take `- dmin * sm` and then
#   `+ d * sd` (the order of llama.cpp's `mul_mat_q_few_wmma`).
# - `Val(:f16x2)`: a pass (`few_pre_kernel!`) splits each activation into two `Float16` parts
#   (`mma_parts`) and stores the `Float32` sum of each 32 values of a column; the lanes read
#   the parts, two tile multiplies per 16-value step. The minimum term is `dmin` times the
#   row's 8 sub-block minimums `m` times the stored sums, in `Float32`. With `Val(:hoist)` a
#   lane issues a unit's 16 loads of parts before its first tile multiply, with `Val(:step)`
#   each sub-block's 2 before that sub-block's (`few_loads`).
# With at most 8 columns (`H = 8`), the lanes of columns 8 to 15 load no activations.
#
# A BF16 weight takes `Val(:f16x2)` only, in units of 256 values of a row as well. Per 16-value
# step a lane loads its row's 8 values `8 * (l ÷ 16) .+ (0:7)` (one 16-byte load), widens them to
# `Float32` and rounds each to one `Float16` part (`few_bf16_parts`); two tile multiplies,
# by the activations' two parts, add straight into the lane's sums, with no scale and no minimum
# term.

const FEW_ROWS = 16
const FEW_WAVES = 4
const FEW_COLS = 3:16
# Values of a row in one unit, and the unit's `UInt32` words: one Q4_K block, or 256 BF16 values.
const FEW_UNIT_VALUES = 256
few_unit_words(fmt::Q4KFormat) = block_stride(fmt)
few_unit_words(::BF16Format) = FEW_UNIT_VALUES ÷ 2
# The few-column variant DFlash multiplies with.
const FEW_VARIANT = Val(:f16x2)
const FEW_WG = 32 * FEW_WAVES
# Workgroup size of the activation passes (`few_quant_kernel!`, `few_pre_kernel!`).
const FEW_PRE_WG = 256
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
few_format(::BF16Format) = true

"""
    has_few(backend, fmt) -> Bool

Whether `matmul_few!` multiplies a `fmt` weight on `backend`: a format with a few-column
kernel, on a backend with `mma_tile` and `mma_tile_i8` and 32-lane wavefronts.
"""
has_few(backend, fmt) = few_format(fmt) && has_mma_tile(backend) && has_mma_tile_i8(backend) && default_reduction_width(backend) == 32

"""
    few_scratch_length(w, T, variant) -> Int

Length of the activation scratch `matmul_few!` needs: for `Val(:int8)`, `Int8` values holding
the activations rounded per 32 values with their scales and sums; for `Val(:f16x2)`, `Int8`
values holding the `T` columns of activations as two `Float16` parts each (`4 * T * w.K`
bytes), then the `Float32` sum of each 32 values of each column.
"""
few_scratch_length(w, T::Integer, ::Val{:int8}) = w.K ÷ block_elems(w.fmt) * FEW_UNIT_BYTES
few_scratch_length(w, T::Integer, ::Val{:f16x2}) = 4 * T * w.K + 4 * T * (w.K ÷ 32)
few_scratch_length(w, T::Integer, v::Val) = throw(ArgumentError(lazy"unknown few-column variant $v: use Val(:int8) or Val(:f16x2)"))

# The longest `FEW_VARIANT` scratch a `T`-column product of one of the weights `ws` needs; a weight
# whose format has no few-column kernel needs none.
few_scratch(ws, T::Integer) = maximum(w -> few_format(w.fmt) ? few_scratch_length(w, T, FEW_VARIANT) : 0, ws; init = 0)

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

# The two `Float16` parts of the 8 activations after `i0` (a multiple of 8) in a `Val(:f16x2)`
# scratch: 32 bytes at byte `4i0`, the 8 first parts and then the 8 second parts.
@inline function few_planes(xs, i0)
    p = reinterpret(Core.LLVMPtr{NTuple{16, VecElement{Float16}}, 1}, pointer(xs))
    v = unsafe_load(p, i0 ÷ 8 + 1, Val(16))
    return (ntuple(k -> v[k].value, Val(8)), ntuple(k -> v[k + 8].value, Val(8)))
end
@inline few_zero_planes() = (ntuple(_ -> Float16(0), Val(8)), ntuple(_ -> Float16(0), Val(8)))

# The `Float32` sum of a sub-block's 32 activations, added in pairs (5 roundings deep): its error enters the
# minimum term of every output of the column.
@inline few_sub_sum(v::NTuple{32, Float32}) = few_halve(few_halve(few_halve(few_halve(few_halve(v)))))[1]
@inline few_halve(v::NTuple{N, Float32}) where {N} = ntuple(i -> v[2i - 1] + v[2i], Val(N ÷ 2))

# The stored sums of the 8 sub-blocks of unit `u` of column `col`, in a `Val(:f16x2)` scratch
# of `T` columns of `K` activations: after the parts, column after column.
@inline few_sums8(xs, T, K, col, u) = few_f32x8(xs, 4 * T * K + 4 * (col * (K ÷ 32) + 8u))

# When a `Val(:f16x2)` lane issues a unit's loads of activation parts: `Val(:hoist)`, all before
# the unit's first tile multiply, for the gated product; `Val(:step)`, each sub-block's before
# its own, otherwise.
few_loads(::Nothing) = Val(:step)
few_loads(pair) = Val(:hoist)
@inline few_loader(load, ::Val{:step}) = load
@inline function few_loader(load, ::Val{:hoist})
    loaded = ntuple(s -> load(s - 1), Val(8))
    return s -> loaded[s + 1]
end

# `f(…f(f(acc, 0), 1)…, N - 1)`, written out: a recursion over the steps would defeat inference.
@generated function few_fold(f, acc, ::Val{N}) where {N}
    ex = :acc
    for s in 0:(N - 1)
        ex = :(f($ex, $s))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end

# One unit's products added to the lane's sums `acc`, `Val(:f16x2)`: `base` is the row's block
# of unit `u`, `xs` the scratch of `T` columns of `K` activations, of which the lane reads the
# parts of column `r` when `has`. Per sub-block: four tile multiplies (two steps, two parts) into
# a fresh sum, scaled by `d * sc` into `acc`; then the minimum term of the whole unit, for each
# of the lane's 8 columns the row's `m` times that column's stored sums. A column past `T`
# takes column `T - 1`'s sums: its result is not stored.
@inline function few_unit(::Val{:f16x2}, acc, fmt, w, xs, base, u, r, h, has, T, ::Val{K}, loads::Val, backend) where {K}
    d, dmin, sm = few_head(fmt, w, base)
    q = ntuple(j -> few_qwords(fmt, w, base, j - 1, h), Val(4))
    xo = r * K + u * block_elems(fmt)
    ld = few_loader(loads) do s
        @inline
        has ? (few_planes(xs, xo + 32s + 8h), few_planes(xs, xo + 32s + 16 + 8h)) : (few_zero_planes(), few_zero_planes())
    end
    acc = few_fold(acc, Val(8)) do acc, s
        @inline
        j, n = divrem(s, 2)
        a0, a1 = ld(s)
        c = mma_parts_sum(a0, (few_f16(few_nibbles(q[j + 1][1], n)),), zero8(), backend)
        c = mma_parts_sum(a1, (few_f16(few_nibbles(q[j + 1][2], n)),), c, backend)
        dsc = d * sm[s + 1][1]
        map((a, ci) -> muladd(dsc, ci, a), acc, c)
    end
    cm = ntuple(Val(8)) do v
        @inline
        S = few_sums8(xs, T, K, min(8h + v - 1, T - 1), u)
        few_fold((c, s) -> muladd(sm[s + 1][2], S[s + 1], c), 0.0f0, Val(8))
    end
    return map((a, ci) -> muladd(-dmin, ci, a), acc, cm)
end

# The `Float16` parts a BF16 weight enters the tile as. A second part would always be 0: a BF16 value's 8
# significant bits fit in `Float16`'s 11 from 2^-17 to 65280, and below 2^-17 the remainder, at most 2^-25, rounds to 0.
few_bf16_parts(backend) = Val(1)

# One unit of a BF16 row, `Val(:f16x2)`: `base` is the unit's first word. Per step `s`, the lane's
# 8 weights `16s + 8h .+ (0:7)` of the unit, as `Float32`, as `few_bf16_parts` parts, times the
# activations' two parts: two tile multiplies into `acc`. The activations' loads follow each
# step whatever `loads` says.
@inline function few_unit(::Val{:f16x2}, acc, fmt::BF16Format, w, xs, base, u, r, h, has, T, ::Val{K}, loads::Val, backend) where {K}
    checkbounds(w, base + few_unit_words(fmt))
    p = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(w))
    xo = r * K + u * FEW_UNIT_VALUES
    return few_fold(acc, Val(16)) do acc, s
        @inline
        ws = map(v -> v.value, unsafe_load(p, (base + 8s + 4h) ÷ 4 + 1, Val(16)))
        wf = ntuple(k -> reinterpret(Float32, gather_byte(fmt, ws[(k - 1) ÷ 2 + 1], 0, (k - 1) % 2)), Val(8))
        a = has ? few_planes(xs, xo + 16s + 8h) : few_zero_planes()
        mma_parts_sum(a, tile_parts(wf, few_bf16_parts(backend)), acc, backend)
    end
end

# Q4_K's scales (`ksc` 0 and 1) or minimums (2 and 3) of 4 sub-blocks, one per byte, from the three words `s` of the
# block's scales field (ggml's `unpack_scales_q45_K`).
@inline few_unpack(s::NTuple{3, UInt32}, ksc) =
    ((s[ksc % 2 + (ksc != 0) + 1] >> (4 * (ksc & (ksc ÷ 2)))) & 0x0f0f0f0f) | ((s[ksc ÷ 2 + 1] >> (2 * (ksc % 2))) & 0x30303030)

# One unit, `Val(:int8)`: `xs` is the rounded activations, `ub` the unit's first byte there. Per sub-block: two
# integer tile multiplies on the nibbles as loaded; the integer dot times the integer scale, converted once, times the
# activations' scale into `sd`; the minimum times the stored sum into `sm`. Then `acc - dmin * sm + d * sd`. A chunk's
# quants and a sub-block's scale and minimum are taken where they are used. A lane without `has` loads no
# activation quants and multiplies zeros.
@inline function few_unit(::Val{:int8}, acc, fmt, w, xs, pair, base, ub, h, has, r, backend)
    checkbounds(w, base + block_stride(fmt))
    hd = map(v -> v.value, header_words(w, base))
    d = Float32(reinterpret(Float16, hd[1] % UInt16))
    dmin = Float32(reinterpret(Float16, (hd[1] >> 16) % UInt16))
    sw = (hd[2], hd[3], hd[4])
    p8 = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(xs))
    # All 8 sub-blocks' activation quants before the first tile multiply: with the branch on `has` in each
    # sub-block instead, the kernel measured 236 vector registers (6 waves per SIMD) on gfx1201, against 138 (10).
    ld = few_loader(Val(:hoist)) do s
        @inline
        has ? map(v -> v.value, unsafe_load(p8, (ub + (s * 16 + r) * 32 + 16h) ÷ 16 + 1, Val(16))) : (0x00000000, 0x00000000, 0x00000000, 0x00000000)
    end
    sd, sm = few_fold((zero8(), zero8()), Val(8)) do (sd, sm), s
        @inline
        j, n = divrem(s, 2)
        qa, qb = few_qwords(fmt, w, base, j, h)
        ls = ((few_unpack(sw, s ÷ 4) >> (8 * (s % 4))) & 0xff) % Int32
        m = Float32((few_unpack(sw, 2 + s ÷ 4) >> (8 * (s % 4))) & 0xff)
        a = ld(s)
        c0 = mma_tile_i8((a[1], a[2]), few_nibbles(qa, n), ntuple(_ -> Int32(0), Val(8)), backend)
        c = mma_tile_i8((a[3], a[4]), few_nibbles(qb, n), c0, backend)
        dx = few_f32x8(xs, ub + FEW_SCALES + (s * 16 + 8h) * 4)
        sx = few_f32x8(xs, ub + FEW_SUMS + (s * 16 + 8h) * 4)
        (ntuple(v -> muladd(dx[v], Float32(c[v] * ls), sd[v]), Val(8)), ntuple(v -> muladd(m, sx[v], sm[v]), Val(8)))
    end
    return ntuple(v -> muladd(d, sd[v], muladd(-dmin, sm[v], acc[v])), Val(8))
end

# The 8 `Float32` values at byte `b` (a multiple of 32) of `xs`.
@inline function few_f32x8(xs, b)
    p = reinterpret(Core.LLVMPtr{NTuple{8, VecElement{Float32}}, 1}, pointer(xs))
    return map(v -> v.value, unsafe_load(p, b ÷ 32 + 1, Val(16)))
end

# The sums of lane `lane` of wavefront `wave` of the workgroup whose first row is `row0`: its row
# `row0 + lane % 16` (the last row for lanes past `M`) times the columns `8 * (lane ÷ 16) .+ (0:7)`,
# over the wavefront's units.
@inline function few_lane(variant::Val, fmt, w, xs, pair, row0, wave, lane, T, ::Val{K}, ::Val{M}, ::Val{H}, loads::Val, backend) where {K, M, H}
    NU = K ÷ FEW_UNIT_VALUES
    r = lane % 16
    h = lane ÷ 16
    row = min(row0 + r, M - 1)
    has = r < min(T, H)
    acc = zero8()
    u = wave
    while u < NU
        base = (row * NU + u) * few_unit_words(fmt)
        acc = few_lane_unit(variant, acc, fmt, w, xs, pair, base, u, r, h, has, T, Val(K), loads, backend)
        u += FEW_WAVES
    end
    return acc
end
@inline few_lane_unit(v::Val{:f16x2}, acc, fmt, w, xs, pair, base, u, r, h, has, T, k::Val, loads::Val, backend) =
    few_unit(v, acc, fmt, w, xs, base, u, r, h, has, T, k, loads, backend)
@inline few_lane_unit(v::Val{:int8}, acc, fmt, w, xs, pair, base, u, r, h, has, T, k::Val, loads::Val, backend) =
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

@kernel function few_kernel!(y, w, xs, pair, fmt, variant, T, ldy, yoff, ::Val{K}, ::Val{M}, ::Val{H}, loads, backend) where {K, M, H}
    li = @index(Local, Linear)
    g = @index(Group, Linear)
    wave, lane = divrem(li - 1, 32)
    part = @localmem Float32 (3 * 8 * 32,)
    row0 = (g - 1) * FEW_ROWS
    acc = few_lane(variant, fmt, w, xs, pair, row0, wave, lane, T, Val(K), Val(M), Val(H), loads, backend)
    few_park!(part, acc, wave, lane)
    @synchronize
    if iszero(wave)
        few_store!(y, few_total(part, acc, lane), row0, lane, T, ldy, yoff, M)
    end
end

# `Val(:f16x2)`'s activations: one thread per 32 values of a column (`nsub` of them, column after
# column), see `few_pre_sub!`.
@kernel function few_pre_kernel!(xs, x, pair, nsub)
    i = @index(Global, Linear)
    i <= nsub && few_pre_sub!(xs, x, pair, i - 1, nsub)
end

# The activations `32i .+ (1:32)` (`f(x, u)` with a pair) into the scratch `xs` of `nsub`
# sub-blocks: each 8 values as their 8 first `Float16` parts and then their 8 second parts
# (`mma_parts`), value `j` (0-based) at `Float16` positions `16 * (j ÷ 8) + j % 8` and 8 further;
# and their `Float32` sum at byte `128nsub + 4i`, after all the parts.
@inline function few_pre_sub!(xs, x, pair, i, nsub)
    v = ntuple(k -> mm_value(x, pair, 32i + k), Val(32))
    p16 = reinterpret(Core.LLVMPtr{Float16, 1}, pointer(xs))
    ntuple(Val(32)) do k
        hi, lo = mma_parts(v[k])
        o = 64i + 16 * ((k - 1) ÷ 8) + (k - 1) % 8
        unsafe_store!(p16, hi, o + 1)
        unsafe_store!(p16, lo, o + 9)
        nothing
    end
    unsafe_store!(reinterpret(Core.LLVMPtr{Float32, 1}, pointer(xs)), few_sub_sum(v), 32nsub + i + 1)
    return nothing
end

# `Val(:f16x2)`'s scratch for `T` columns of `K` activations `x` (`f.(x, u)` with `pair = (u, f)`).
function few_pre!(scratch, x, pair, T, K)
    nsub = Int(T * K ÷ 32)
    few_pre_kernel!(get_backend(scratch), FEW_PRE_WG)(scratch, x, pair, nsub; ndrange = nsub)
    return scratch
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
    matmul_few!(y, w::QWeight, x, T, variant; ldy = w.M, yoff = 0, pair = nothing, scratch, stored = false) -> y

`y[t * ldy + yoff .+ (1:w.M)] = W * x[t * w.K .+ (1:w.K)]` for the `T` columns `t = 0:(T - 1)`
of `x`, with `3 <= T <= 16`, on a backend with [`has_few`](@ref) for `w.fmt`. With
`pair = (u, f)` the activations are `f.(x, u)`.

`variant` is `Val(:int8)`, which rounds each 32 activations to `Int8` with a `Float32` scale,
or `Val(:f16x2)`, which multiplies the activations as two `Float16` parts each. `Val(:int8)`
multiplies the quants exactly in `Int32`. For each 256-value block of a row (scales `d` and
`dmin`; per 32 values the weight's `sc` and `m`, the activations' scale `dx` and scaled sum `sx`)
it sums `dx * (c * sc)`, with `c` the integer dot, into `sd` and `m * sx` into `sm` in `Float32`,
then adds `-dmin * sm` and then `d * sd` to the output. A `BF16Format` weight takes
`Val(:f16x2)` only, each weight rounded to one `Float16` (`few_bf16_parts`). Either forms
its activations in `scratch` (a 16-byte-aligned `Int8` vector of at least
[`few_scratch_length`](@ref) values) before the products. `FEW_VARIANT` is the variant DFlash
uses. With `stored = true` the product reads the activations `scratch` holds and forms none: those of the
last call with the same `variant`, activations, `T` and `w.K`, which nothing has written over since.

For `Val(:f16x2)` the activations, and BF16 weights, must lie below 65504 in magnitude: they
enter the tile as `Float16` parts. `Val(:int8)` takes any finite activations; a 32-value block whose largest
magnitude is below `127 * floatmin(Float32)` multiplies as zeros. With either variant a NaN
activation makes its column of `y` NaN. Throws `ArgumentError` for a `T`, format or backend without a
few-column kernel and for mismatched sizes.
"""
function matmul_few!(
        y::DenseVec{Float32}, w::QWeight, x::DenseVec{Float32}, T::Integer, variant::Val;
        ldy::Integer = w.M, yoff::Integer = 0, pair::Union{Nothing, Tuple{DenseVec{Float32}, Any}} = nothing, scratch, stored::Bool = false,
    )
    (; fmt, K, M) = w
    variant in (Val(:int8), Val(:f16x2)) || throw(ArgumentError(lazy"unknown few-column variant $variant: use Val(:int8) or Val(:f16x2)"))
    T in FEW_COLS || throw(ArgumentError(lazy"T = $T is outside the few-column range $FEW_COLS"))
    few_format(fmt) || throw(ArgumentError(lazy"matmul_few! has no kernel for $(nameof(typeof(fmt)))"))
    variant === Val(:f16x2) || fmt isa Q4KFormat || throw(ArgumentError(lazy"matmul_few! has no $variant kernel for $(nameof(typeof(fmt)))"))
    backend = get_backend(y)
    has_few(backend, fmt) || throw(ArgumentError(lazy"matmul_few! needs has_few, which $(nameof(typeof(backend))) does not provide for $(nameof(typeof(fmt)))"))
    nu, rem = divrem(K, FEW_UNIT_VALUES)
    nu > 0 && iszero(rem) || throw(ArgumentError(lazy"K = $K is not a positive multiple of $FEW_UNIT_VALUES"))
    length(x) >= T * K || throw(ArgumentError(lazy"x has $(length(x)) values, $T columns of K = $K need $(T * K)"))
    isnothing(pair) || length(first(pair)) >= T * K || throw(DimensionMismatch(lazy"the pair's u has $(length(first(pair))) values, $T columns of K = $K need $(T * K)"))
    ldy >= M && yoff >= 0 || throw(ArgumentError(lazy"ldy = $ldy must be at least M = $M and yoff = $yoff not negative"))
    length(y) >= (T - 1) * ldy + yoff + M || throw(ArgumentError(lazy"y has $(length(y)) values but $T columns of M = $M need $((T - 1) * ldy + yoff + M)"))
    check_weight_eltype(fmt, w.data)
    sizeof(w.data) >= M * nu * 4 * few_unit_words(fmt) || throw(ArgumentError(lazy"w has $(sizeof(w.data)) bytes but $M rows need $(M * nu * 4 * few_unit_words(fmt))"))
    H = T <= 8 ? 8 : 16
    ndrange = cld(M, FEW_ROWS) * FEW_WG
    if variant === Val(:int8)
        few_check_scratch(scratch, few_scratch_length(w, T, variant), "Val(:int8)")
        stored || few_quant_kernel!(backend, FEW_PRE_WG)(scratch, x, pair, Int(T), Val(Int(K)); ndrange = nu * 8 * T)
    else
        few_check_scratch(scratch, few_scratch_length(w, T, variant), "Val(:f16x2)")
        stored || few_pre!(scratch, x, pair, T, K)
    end
    few_kernel!(backend, FEW_WG)(y, w.data, scratch, nothing, fmt, variant, Int(T), Int(ldy), Int(yoff), Val(Int(K)), Val(Int(M)), Val(H), few_loads(pair), backend; ndrange)
    return y
end

# --- Product routes ---------------------------------------------------------------------------

# The path each (format, K, M, T) product takes on the device the logs were measured on: for each
# measured shape, the fastest of the paths measured for it, with its time in µs and the log it
# comes from (`ROUTE_LOGS`). `:few` is `matmul_few!` with `FEW_VARIANT`, `:cols` is
# `cols_project!` (launches of at most `COLS_MAX` columns of `matvec_cols!`) and `:tile` is `matmul!`. Generated by `bench/remeasure/route_table.jl`.
const ROUTE_LOGS = (
    T3r = "bench/remeasure/dflash7b/T3r_route_all_T.log",
    T6r = "bench/remeasure/dflash7b/T6r_route_glimmer_qkv.log",
    D2r = "bench/remeasure/dflash7b/D2r_route_bf16.log",
)
const PRODUCT_ROUTES = Dict{Tuple{Symbol, Int, Int, Int}, @NamedTuple{route::Symbol, us::Float64, log::Symbol}}(
    (:BF16Format, 6656, 256, 1) => (route = :cols, us = 41.2, log = :D2r),
    (:BF16Format, 6656, 256, 2) => (route = :cols, us = 41.3, log = :D2r),
    (:BF16Format, 6656, 256, 3) => (route = :cols, us = 46.8, log = :D2r),
    (:BF16Format, 6656, 256, 4) => (route = :cols, us = 48.8, log = :D2r),
    (:BF16Format, 6656, 256, 5) => (route = :cols, us = 52.4, log = :D2r),
    (:BF16Format, 6656, 256, 6) => (route = :cols, us = 51.6, log = :D2r),
    (:BF16Format, 6656, 256, 7) => (route = :cols, us = 55.9, log = :D2r),
    (:BF16Format, 6656, 256, 8) => (route = :cols, us = 58.2, log = :D2r),
    (:BF16Format, 6656, 256, 9) => (route = :few, us = 59.6, log = :D2r),
    (:BF16Format, 6656, 256, 10) => (route = :few, us = 59.5, log = :D2r),
    (:BF16Format, 6656, 256, 11) => (route = :few, us = 59.3, log = :D2r),
    (:BF16Format, 6656, 256, 12) => (route = :few, us = 57.1, log = :D2r),
    (:BF16Format, 6656, 256, 13) => (route = :few, us = 57.1, log = :D2r),
    (:BF16Format, 6656, 256, 14) => (route = :few, us = 57.4, log = :D2r),
    (:BF16Format, 6656, 256, 15) => (route = :few, us = 57.3, log = :D2r),
    (:BF16Format, 6656, 256, 16) => (route = :few, us = 57.4, log = :D2r),
    (:BF16Format, 6656, 1664, 1) => (route = :cols, us = 52.5, log = :D2r),
    (:BF16Format, 6656, 1664, 2) => (route = :cols, us = 55.9, log = :D2r),
    (:BF16Format, 6656, 1664, 3) => (route = :few, us = 64.4, log = :D2r),
    (:BF16Format, 6656, 1664, 4) => (route = :few, us = 64.0, log = :D2r),
    (:BF16Format, 6656, 1664, 5) => (route = :few, us = 64.2, log = :D2r),
    (:BF16Format, 6656, 1664, 6) => (route = :few, us = 64.5, log = :D2r),
    (:BF16Format, 6656, 1664, 7) => (route = :few, us = 64.8, log = :D2r),
    (:BF16Format, 6656, 1664, 8) => (route = :few, us = 64.8, log = :D2r),
    (:BF16Format, 6656, 1664, 9) => (route = :few, us = 66.2, log = :D2r),
    (:BF16Format, 6656, 1664, 10) => (route = :few, us = 64.9, log = :D2r),
    (:BF16Format, 6656, 1664, 11) => (route = :few, us = 63.3, log = :D2r),
    (:BF16Format, 6656, 1664, 12) => (route = :few, us = 63.5, log = :D2r),
    (:BF16Format, 6656, 1664, 13) => (route = :few, us = 63.5, log = :D2r),
    (:BF16Format, 6656, 1664, 14) => (route = :few, us = 63.5, log = :D2r),
    (:BF16Format, 6656, 1664, 15) => (route = :few, us = 63.8, log = :D2r),
    (:BF16Format, 6656, 1664, 16) => (route = :few, us = 65.8, log = :D2r),
    (:Q4KFormat, 4096, 6656, 1) => (route = :cols, us = 50.4, log = :T3r),
    (:Q4KFormat, 4096, 6656, 2) => (route = :cols, us = 53.0, log = :T3r),
    (:Q4KFormat, 4096, 6656, 3) => (route = :cols, us = 58.0, log = :T3r),
    (:Q4KFormat, 4096, 6656, 4) => (route = :cols, us = 63.1, log = :T3r),
    (:Q4KFormat, 4096, 6656, 5) => (route = :few, us = 65.5, log = :T3r),
    (:Q4KFormat, 4096, 6656, 6) => (route = :few, us = 66.3, log = :T3r),
    (:Q4KFormat, 4096, 6656, 7) => (route = :few, us = 66.1, log = :T3r),
    (:Q4KFormat, 4096, 6656, 8) => (route = :few, us = 66.1, log = :T3r),
    (:Q4KFormat, 4096, 6656, 9) => (route = :few, us = 66.7, log = :T3r),
    (:Q4KFormat, 4096, 6656, 10) => (route = :few, us = 66.3, log = :T3r),
    (:Q4KFormat, 4096, 6656, 11) => (route = :few, us = 66.4, log = :T3r),
    (:Q4KFormat, 4096, 6656, 12) => (route = :few, us = 67.1, log = :T3r),
    (:Q4KFormat, 4096, 6656, 13) => (route = :few, us = 67.2, log = :T3r),
    (:Q4KFormat, 4096, 6656, 14) => (route = :few, us = 67.3, log = :T3r),
    (:Q4KFormat, 4096, 6656, 15) => (route = :few, us = 67.6, log = :T3r),
    (:Q4KFormat, 4096, 6656, 16) => (route = :few, us = 70.0, log = :T3r),
    (:Q4KFormat, 6656, 256, 1) => (route = :cols, us = 37.8, log = :T3r),
    (:Q4KFormat, 6656, 256, 2) => (route = :cols, us = 39.0, log = :T3r),
    (:Q4KFormat, 6656, 256, 3) => (route = :cols, us = 44.2, log = :T3r),
    (:Q4KFormat, 6656, 256, 4) => (route = :cols, us = 48.1, log = :T3r),
    (:Q4KFormat, 6656, 256, 5) => (route = :cols, us = 48.6, log = :T3r),
    (:Q4KFormat, 6656, 256, 6) => (route = :cols, us = 50.1, log = :T3r),
    (:Q4KFormat, 6656, 256, 7) => (route = :cols, us = 53.0, log = :T3r),
    (:Q4KFormat, 6656, 256, 8) => (route = :cols, us = 54.3, log = :T3r),
    (:Q4KFormat, 6656, 256, 9) => (route = :few, us = 58.1, log = :T3r),
    (:Q4KFormat, 6656, 256, 10) => (route = :few, us = 57.5, log = :T3r),
    (:Q4KFormat, 6656, 256, 11) => (route = :few, us = 57.6, log = :T3r),
    (:Q4KFormat, 6656, 256, 12) => (route = :few, us = 55.3, log = :T3r),
    (:Q4KFormat, 6656, 256, 13) => (route = :few, us = 55.9, log = :T3r),
    (:Q4KFormat, 6656, 256, 14) => (route = :few, us = 55.7, log = :T3r),
    (:Q4KFormat, 6656, 256, 15) => (route = :few, us = 56.0, log = :T3r),
    (:Q4KFormat, 6656, 256, 16) => (route = :few, us = 56.3, log = :T3r),
    (:Q4KFormat, 6656, 1024, 1) => (route = :cols, us = 41.4, log = :T3r),
    (:Q4KFormat, 6656, 1024, 2) => (route = :cols, us = 43.0, log = :T3r),
    (:Q4KFormat, 6656, 1024, 3) => (route = :cols, us = 50.9, log = :T3r),
    (:Q4KFormat, 6656, 1024, 4) => (route = :cols, us = 53.6, log = :T3r),
    (:Q4KFormat, 6656, 1024, 5) => (route = :cols, us = 59.0, log = :T3r),
    (:Q4KFormat, 6656, 1024, 6) => (route = :few, us = 59.6, log = :T3r),
    (:Q4KFormat, 6656, 1024, 7) => (route = :few, us = 59.7, log = :T3r),
    (:Q4KFormat, 6656, 1024, 8) => (route = :few, us = 59.6, log = :T3r),
    (:Q4KFormat, 6656, 1024, 9) => (route = :few, us = 60.4, log = :T3r),
    (:Q4KFormat, 6656, 1024, 10) => (route = :few, us = 59.7, log = :T3r),
    (:Q4KFormat, 6656, 1024, 11) => (route = :few, us = 58.8, log = :T3r),
    (:Q4KFormat, 6656, 1024, 12) => (route = :few, us = 57.8, log = :T3r),
    (:Q4KFormat, 6656, 1024, 13) => (route = :few, us = 57.6, log = :T3r),
    (:Q4KFormat, 6656, 1024, 14) => (route = :few, us = 58.0, log = :T3r),
    (:Q4KFormat, 6656, 1024, 15) => (route = :few, us = 58.0, log = :T3r),
    (:Q4KFormat, 6656, 1024, 16) => (route = :few, us = 57.9, log = :T3r),
    (:Q4KFormat, 6656, 2048, 1) => (route = :cols, us = 51.2, log = :D3r),
    (:Q4KFormat, 6656, 2048, 2) => (route = :cols, us = 53.3, log = :D3r),
    (:Q4KFormat, 6656, 2048, 3) => (route = :cols, us = 55.3, log = :D3r),
    (:Q4KFormat, 6656, 2048, 4) => (route = :cols, us = 53.6, log = :D3r),
    (:Q4KFormat, 6656, 2048, 5) => (route = :cols, us = 56.6, log = :D3r),
    (:Q4KFormat, 6656, 2048, 6) => (route = :cols, us = 64.7, log = :D3r),
    (:Q4KFormat, 6656, 2048, 7) => (route = :few, us = 65.2, log = :D3r),
    (:Q4KFormat, 6656, 2048, 8) => (route = :few, us = 64.5, log = :D3r),
    (:Q4KFormat, 6656, 2048, 9) => (route = :few, us = 65.6, log = :D3r),
    (:Q4KFormat, 6656, 2048, 10) => (route = :few, us = 59.0, log = :D3r),
    (:Q4KFormat, 6656, 2048, 11) => (route = :few, us = 57.7, log = :D3r),
    (:Q4KFormat, 6656, 2048, 12) => (route = :few, us = 56.0, log = :D3r),
    (:Q4KFormat, 6656, 2048, 13) => (route = :few, us = 56.5, log = :D3r),
    (:Q4KFormat, 6656, 2048, 14) => (route = :few, us = 56.5, log = :D3r),
    (:Q4KFormat, 6656, 2048, 15) => (route = :few, us = 56.2, log = :D3r),
    (:Q4KFormat, 6656, 2048, 16) => (route = :few, us = 56.4, log = :D3r),
    (:Q4KFormat, 6656, 4096, 1) => (route = :cols, us = 49.5, log = :T3r),
    (:Q4KFormat, 6656, 4096, 2) => (route = :cols, us = 52.9, log = :T3r),
    (:Q4KFormat, 6656, 4096, 3) => (route = :cols, us = 57.5, log = :T3r),
    (:Q4KFormat, 6656, 4096, 4) => (route = :cols, us = 61.1, log = :T3r),
    (:Q4KFormat, 6656, 4096, 5) => (route = :cols, us = 63.9, log = :T3r),
    (:Q4KFormat, 6656, 4096, 6) => (route = :cols, us = 68.6, log = :T3r),
    (:Q4KFormat, 6656, 4096, 7) => (route = :few, us = 69.0, log = :T3r),
    (:Q4KFormat, 6656, 4096, 8) => (route = :few, us = 69.8, log = :T3r),
    (:Q4KFormat, 6656, 4096, 9) => (route = :few, us = 69.7, log = :T3r),
    (:Q4KFormat, 6656, 4096, 10) => (route = :few, us = 70.1, log = :T3r),
    (:Q4KFormat, 6656, 4096, 11) => (route = :few, us = 70.0, log = :T3r),
    (:Q4KFormat, 6656, 4096, 12) => (route = :few, us = 69.9, log = :T3r),
    (:Q4KFormat, 6656, 4096, 13) => (route = :few, us = 70.7, log = :T3r),
    (:Q4KFormat, 6656, 4096, 14) => (route = :few, us = 70.8, log = :T3r),
    (:Q4KFormat, 6656, 4096, 15) => (route = :few, us = 70.8, log = :T3r),
    (:Q4KFormat, 6656, 4096, 16) => (route = :few, us = 71.0, log = :T3r),
    (:Q4KFormat, 6656, 8704, 1) => (route = :cols, us = 81.9, log = :T6r),
    (:Q4KFormat, 6656, 8704, 2) => (route = :cols, us = 91.1, log = :T6r),
    (:Q4KFormat, 6656, 8704, 3) => (route = :cols, us = 100.5, log = :T6r),
    (:Q4KFormat, 6656, 8704, 4) => (route = :few, us = 110.0, log = :T6r),
    (:Q4KFormat, 6656, 8704, 5) => (route = :few, us = 109.9, log = :T6r),
    (:Q4KFormat, 6656, 8704, 6) => (route = :few, us = 105.8, log = :T6r),
    (:Q4KFormat, 6656, 8704, 7) => (route = :few, us = 106.2, log = :T6r),
    (:Q4KFormat, 6656, 8704, 8) => (route = :few, us = 106.3, log = :T6r),
    (:Q4KFormat, 6656, 8704, 9) => (route = :few, us = 115.1, log = :T6r),
    (:Q4KFormat, 6656, 8704, 10) => (route = :few, us = 110.7, log = :T6r),
    (:Q4KFormat, 6656, 8704, 11) => (route = :few, us = 107.1, log = :T6r),
    (:Q4KFormat, 6656, 8704, 12) => (route = :few, us = 106.3, log = :T6r),
    (:Q4KFormat, 6656, 8704, 13) => (route = :few, us = 106.7, log = :T6r),
    (:Q4KFormat, 6656, 8704, 14) => (route = :few, us = 111.7, log = :T6r),
    (:Q4KFormat, 6656, 8704, 15) => (route = :few, us = 115.6, log = :T6r),
    (:Q4KFormat, 6656, 8704, 16) => (route = :few, us = 118.4, log = :T6r),
    (:Q4KFormat, 6656, 19968, 1) => (route = :cols, us = 108.3, log = :T3r),
    (:Q4KFormat, 6656, 19968, 2) => (route = :cols, us = 120.4, log = :T3r),
    (:Q4KFormat, 6656, 19968, 3) => (route = :cols, us = 138.7, log = :T3r),
    (:Q4KFormat, 6656, 19968, 4) => (route = :cols, us = 159.1, log = :T3r),
    (:Q4KFormat, 6656, 19968, 5) => (route = :few, us = 184.0, log = :T3r),
    (:Q4KFormat, 6656, 19968, 6) => (route = :few, us = 183.5, log = :T3r),
    (:Q4KFormat, 6656, 19968, 7) => (route = :few, us = 184.8, log = :T3r),
    (:Q4KFormat, 6656, 19968, 8) => (route = :few, us = 186.9, log = :T3r),
    (:Q4KFormat, 6656, 19968, 9) => (route = :few, us = 189.3, log = :T3r),
    (:Q4KFormat, 6656, 19968, 10) => (route = :few, us = 194.5, log = :T3r),
    (:Q4KFormat, 6656, 19968, 11) => (route = :few, us = 190.2, log = :T3r),
    (:Q4KFormat, 6656, 19968, 12) => (route = :few, us = 188.2, log = :T3r),
    (:Q4KFormat, 6656, 19968, 13) => (route = :few, us = 192.5, log = :T3r),
    (:Q4KFormat, 6656, 19968, 14) => (route = :few, us = 195.3, log = :T3r),
    (:Q4KFormat, 6656, 19968, 15) => (route = :few, us = 195.6, log = :T3r),
    (:Q4KFormat, 6656, 19968, 16) => (route = :few, us = 193.4, log = :T3r),
    (:Q4KFormat, 6656, 202048, 1) => (route = :cols, us = 1324.3, log = :T3r),
    (:Q4KFormat, 6656, 202048, 2) => (route = :cols, us = 1329.2, log = :T3r),
    (:Q4KFormat, 6656, 202048, 3) => (route = :cols, us = 1337.3, log = :T3r),
    (:Q4KFormat, 6656, 202048, 4) => (route = :cols, us = 1379.7, log = :T3r),
    (:Q4KFormat, 6656, 202048, 5) => (route = :few, us = 1478.0, log = :T3r),
    (:Q4KFormat, 6656, 202048, 6) => (route = :few, us = 1485.7, log = :T3r),
    (:Q4KFormat, 6656, 202048, 7) => (route = :few, us = 1490.5, log = :T3r),
    (:Q4KFormat, 6656, 202048, 8) => (route = :few, us = 1520.3, log = :T3r),
    (:Q4KFormat, 6656, 202048, 9) => (route = :few, us = 1561.2, log = :T3r),
    (:Q4KFormat, 6656, 202048, 10) => (route = :few, us = 1633.8, log = :T3r),
    (:Q4KFormat, 6656, 202048, 11) => (route = :few, us = 1657.4, log = :T3r),
    (:Q4KFormat, 6656, 202048, 12) => (route = :few, us = 1673.0, log = :T3r),
    (:Q4KFormat, 6656, 202048, 13) => (route = :few, us = 1686.6, log = :T3r),
    (:Q4KFormat, 6656, 202048, 14) => (route = :few, us = 1705.1, log = :T3r),
    (:Q4KFormat, 6656, 202048, 15) => (route = :few, us = 1724.9, log = :T3r),
    (:Q4KFormat, 6656, 202048, 16) => (route = :few, us = 1726.6, log = :T3r),
    (:Q4KFormat, 19968, 6656, 1) => (route = :cols, us = 127.8, log = :T3r),
    (:Q4KFormat, 19968, 6656, 2) => (route = :cols, us = 133.7, log = :T3r),
    (:Q4KFormat, 19968, 6656, 3) => (route = :cols, us = 159.9, log = :T3r),
    (:Q4KFormat, 19968, 6656, 4) => (route = :few, us = 172.5, log = :T3r),
    (:Q4KFormat, 19968, 6656, 5) => (route = :few, us = 178.0, log = :T3r),
    (:Q4KFormat, 19968, 6656, 6) => (route = :few, us = 180.4, log = :T3r),
    (:Q4KFormat, 19968, 6656, 7) => (route = :few, us = 181.8, log = :T3r),
    (:Q4KFormat, 19968, 6656, 8) => (route = :few, us = 180.1, log = :T3r),
    (:Q4KFormat, 19968, 6656, 9) => (route = :few, us = 186.2, log = :T3r),
    (:Q4KFormat, 19968, 6656, 10) => (route = :few, us = 185.3, log = :T3r),
    (:Q4KFormat, 19968, 6656, 11) => (route = :few, us = 184.8, log = :T3r),
    (:Q4KFormat, 19968, 6656, 12) => (route = :few, us = 189.7, log = :T3r),
    (:Q4KFormat, 19968, 6656, 13) => (route = :few, us = 194.1, log = :T3r),
    (:Q4KFormat, 19968, 6656, 14) => (route = :few, us = 197.7, log = :T3r),
    (:Q4KFormat, 19968, 6656, 15) => (route = :few, us = 198.0, log = :T3r),
    (:Q4KFormat, 19968, 6656, 16) => (route = :few, us = 198.9, log = :T3r),
    (:Q4KFormat, 33280, 6656, 1) => (route = :cols, us = 248.9, log = :T3r),
    (:Q4KFormat, 33280, 6656, 2) => (route = :cols, us = 263.2, log = :T3r),
    (:Q4KFormat, 33280, 6656, 3) => (route = :cols, us = 291.0, log = :T3r),
    (:Q4KFormat, 33280, 6656, 4) => (route = :cols, us = 315.9, log = :T3r),
    (:Q4KFormat, 33280, 6656, 5) => (route = :few, us = 335.8, log = :T3r),
    (:Q4KFormat, 33280, 6656, 6) => (route = :few, us = 349.7, log = :T3r),
    (:Q4KFormat, 33280, 6656, 7) => (route = :few, us = 358.1, log = :T3r),
    (:Q4KFormat, 33280, 6656, 8) => (route = :few, us = 357.6, log = :T3r),
    (:Q4KFormat, 33280, 6656, 9) => (route = :few, us = 362.2, log = :T3r),
    (:Q4KFormat, 33280, 6656, 10) => (route = :few, us = 357.6, log = :T3r),
    (:Q4KFormat, 33280, 6656, 11) => (route = :few, us = 359.7, log = :T3r),
    (:Q4KFormat, 33280, 6656, 12) => (route = :few, us = 361.0, log = :T3r),
    (:Q4KFormat, 33280, 6656, 13) => (route = :few, us = 362.3, log = :T3r),
    (:Q4KFormat, 33280, 6656, 14) => (route = :few, us = 366.8, log = :T3r),
    (:Q4KFormat, 33280, 6656, 15) => (route = :few, us = 364.3, log = :T3r),
    (:Q4KFormat, 33280, 6656, 16) => (route = :few, us = 357.5, log = :T3r),
)

# Whether `route` can multiply `w` by `T` columns on `backend`.
function route_available(route::Symbol, w::QWeight, T::Integer, backend)
    route === :tile && return true
    route === :cols && return 0 < T <= SHORT_MAX
    route === :few && return T in FEW_COLS && has_few(backend, w.fmt) && iszero(w.K % FEW_UNIT_VALUES)
    throw(ArgumentError(lazy"unknown product route $route: use :few, :cols or :tile"))
end

"""
    product_route(w::QWeight, T, backend) -> Symbol

The path that multiplies `w` by `T` columns: `:few`, `:cols` or `:tile`. A measured shape takes
the fastest path measured for it (`PRODUCT_ROUTES`) when `backend` can run it; any other product
takes `:cols` for `T <= COLS_MAX` and `:tile` (`matmul!`) beyond.
"""
function product_route(w::QWeight, T::Integer, backend)
    r = measured_route(w, T, backend)
    return isnothing(r) ? (T <= COLS_MAX ? :cols : :tile) : r
end

# The route `PRODUCT_ROUTES` measured for `w` at `T` columns when `backend` can run it, else `nothing`.
function measured_route(w::QWeight, T::Integer, backend)
    r = get(PRODUCT_ROUTES, (nameof(typeof(w.fmt)), Int(w.K), Int(w.M), Int(T)), nothing)
    return !isnothing(r) && route_available(r.route, w, T, backend) ? r.route : nothing
end

# The longest `FEW_VARIANT` scratch the products of the weights `ws` need at up to `T` columns on `backend`: that of
# the largest column count at which a weight's measured route is `:few` (`PRODUCT_ROUTES`), 0 without one.
few_route_scratch(ws, T::Integer, backend) = maximum(w -> few_route_scratch(w, T, backend), ws; init = 0)
few_route_scratch(w::QWeight, T::Integer, backend) =
    maximum(t -> measured_route(w, t, backend) === :few ? few_scratch_length(w, t, FEW_VARIANT) : 0, first(FEW_COLS):min(T, last(FEW_COLS)); init = 0)

# The path `dflash_product!` takes: `prefer` where `w` and `T` allow it, else `product_route`.
resolve_route(w::QWeight, T::Integer, backend, prefer) =
    !isnothing(prefer) && route_available(prefer, w, T, backend) ? prefer : product_route(w, T, backend)

# `cols_project!` of the activations `f.(x, u)` for `pair = (u, f)`, formed `COLS_MAX` columns at a time in `act`.
function cols_paired!(y, w::QWeight, x, T, act, (u, f); ldy, yoff)
    for t0 in 0:COLS_MAX:(T - 1)
        nc = min(COLS_MAX, T - t0)
        cols = (t0 * w.K + 1):((t0 + nc) * w.K)
        a = view(act, 1:(w.K * nc))
        a .= f.(view(x, cols), view(u, cols))
        matvec_cols!(view(y, (t0 * ldy + 1):length(y)), w, a, nc; ldy, yoff)
    end
    return y
end

# Whether `dflash_product!` of `w` leaves in `scratch.few` the activations its product of `next` takes, for the
# same activations and `T`: both take `:few`, with the same `K`.
few_stored(w::QWeight, next::QWeight, T::Integer, backend, prefer) =
    w.K == next.K && resolve_route(w, T, backend, prefer) === :few && resolve_route(next, T, backend, prefer) === :few

"""
    dflash_product!(y, w::QWeight, x, T, scratch; pair = nothing, ldy = w.M, yoff = 0, parts = 2, prefer = nothing, stored = false) -> y

`y[t * ldy + yoff .+ (1:w.M)] = w * x[t * w.K .+ (1:w.K)]` for the `T` columns `t = 0:(T - 1)` of `x`
(`T * w.K` values), by the path `product_route` gives; `prefer` names a path to take instead where
`w` and `T` allow it. With `pair = (u, f)` the activations are `f.(x, u)`: formed by the
product on `:few` and `:tile`, apart on `:cols` (into `scratch.act`, `COLS_MAX` columns at a time). `:cols` is `cols_project!`: launches of at most `COLS_MAX` columns.

`scratch` has the fields `packed` (the `Float16` vector `matmul!` takes), `act` (`Float32`, `min(T, COLS_MAX) * w.K`
values, used by `:cols` with a `pair`) and `few` (`Int8`, [`few_scratch_length`](@ref) values, which `:few`
forms its activations in); a field the call does not use may be `nothing`. `stored = true` is for a product that
follows one of the same activations, `T` and `w.K`: on `:few` it reads the activations `scratch.few` holds, as
`matmul_few!` does, where `few_stored` says the product before left them.
"""
function dflash_product!(y, w::QWeight, x, T::Integer, scratch; pair = nothing, ldy::Integer = w.M, yoff::Integer = 0, parts::Integer = 2, prefer = nothing, stored::Bool = false)
    route = resolve_route(w, T, get_backend(y), prefer)
    if route === :few
        matmul_few!(y, w, x, T, FEW_VARIANT; ldy, yoff, pair, scratch = scratch.few, stored)
    elseif route === :cols
        isnothing(pair) ? cols_project!(y, w, x, T; ldy, yoff) : cols_paired!(y, w, x, T, scratch.act, pair; ldy, yoff)
    else
        matmul!(y, w.data, x, w.fmt, w.K, w.M; parts, packed = scratch.packed, ldy, yoff, pair)
    end
    return y
end
