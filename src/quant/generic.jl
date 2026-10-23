# A layout descriptor plus a derived schedule for each format, consumed by one generic
# row-dot driver (`row_dot`, below) rather than a per-format hand-written bit-unpacking
# body. Every function here is a trait of the format singleton — a handful of integers,
# offsets and small decode rules, dispatched on `fmt`'s type and never branching on which
# format it is — transcribed from `ggml-common.h`'s `block_*` layouts.

# How one logical chunk (`row_dot`'s unit of work for one lane — one of
# `chunks_per_block(fmt)` per block) splits into scale/min sub-groups, each of
# `elems_per_word(fmt) * words_per_subgroup(fmt)` elements: the quantized formats pack 4
# elements (one per byte) into each loaded 32-bit word, BF16 two, F32 one.
elems_per_word(::AbstractQuantFormat) = 4
elems_per_word(::F32Format) = 1
elems_per_word(::BF16Format) = 2
nsubgroups(::Union{Q4KFormat, Q5KFormat, Q4_0Format}) = 2
nsubgroups(::Q6KFormat) = 4
nsubgroups(::Union{Q8_0Format, F32Format, BF16Format}) = 1
words_per_subgroup(::Union{Q4KFormat, Q5KFormat, Q8_0Format}) = 8
words_per_subgroup(::Q6KFormat) = 1
words_per_subgroup(::Q4_0Format) = 4
words_per_subgroup(::F32Format) = 32
words_per_subgroup(::BF16Format) = 16

# `block_bytes(fmt)` counted in `w`'s own element type.
block_stride(fmt::AbstractQuantFormat) = block_bytes(fmt) ÷ sizeof(weight_eltype(fmt))

# Super-scale(s) of the block starting at `base` (in `block_stride(fmt)` units), behind an
# ordinary bounds check (do not `@inbounds` it): an out-of-range expert id makes `base`
# point past `w`, and this is the first access of each block, so it throws before any
# unchecked load below runs. `w` holds whole blocks (checked at launch) and `base` is
# block-aligned, so one checked index proves every other byte of the block in range.
@inline function superscale(fmt::Union{Q4KFormat, Q5KFormat}, w, base)
    checkbounds(w, base + block_stride(fmt))
    dm = header_words(w, base)[1].value
    return Float32(reinterpret(Float16, UInt16(dm & 0xffff))), Float32(reinterpret(Float16, UInt16(dm >> 16)))
end
# Q4_K's and Q5_K's first 16 bytes (`d`, `dmin` and the 12-byte `scales` field) as one
# 128-bit load; 144- and 176-byte blocks keep every block 16-byte aligned.
@inline function header_words(w, base)
    wp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(w))
    return unsafe_load(wp, (base >> 2) + 1, Val(16))
end
@inline function superscale(::Q6KFormat, w, base)
    d16 = UInt16(w[base + block_bytes(Q6KFormat()) - 1]) | (UInt16(w[base + block_bytes(Q6KFormat())]) << 8)
    return Float32(reinterpret(Float16, d16)), 0.0f0
end
@inline function superscale(::Union{Q4_0Format, Q8_0Format}, w, base)
    d16 = UInt16(w[base + 1]) | (UInt16(w[base + 2]) << 8)
    return Float32(reinterpret(Float16, d16)), 0.0f0
end
# F32 and BF16 have no scale; the read is only the block's bounds check.
@inline function superscale(::Union{F32Format, BF16Format}, w, base)
    w[base + 1]
    return 1.0f0, 0.0f0
end

# How a sub-group's decoded (scale, dot, min, Σx) combine into the row's accumulator.
# `AffineMin` (Q4_K and Q5_K here; also Q2_K) applies the min term over the sub-group's
# summed activations; `Offset{C}` (Q6_K here; also Q3_K) instead folds a per-element additive
# constant into the dot product itself via `elem_value`, so no min term is needed;
# `Signed8` (Q8_0) reads each quant as a two's-complement byte; `Plain` (F32, BF16) reads each
# value as the `Float32` bits `gather_byte` gives.
struct AffineMin end
struct Offset{C} end
struct Signed8 end
struct Plain end
value_rule(::Union{Q4KFormat, Q5KFormat}) = AffineMin()
value_rule(::Q6KFormat) = Offset{32}()
value_rule(::Q4_0Format) = Offset{8}()
value_rule(::Q8_0Format) = Signed8()
value_rule(::Union{F32Format, BF16Format}) = Plain()

@inline elem_value(::AffineMin, q) = Float32(q)
@inline elem_value(::Offset{C}, q) where {C} = Float32(q) - Float32(C)
@inline elem_value(::Signed8, q) = Float32(reinterpret(Int8, q % UInt8))
@inline elem_value(::Plain, q) = reinterpret(Float32, q)

# `AffineMin` accumulates with plain `+`/`*`; the other rules by fused multiply-add
# throughout. Switching either form changes the rounding of every value `row_dot` produces.
@inline accum(::AffineMin, acc, a, b) = acc + a * b
@inline accum(::Union{Offset, Signed8, Plain}, acc, a, b) = muladd(a, b, acc)
@inline combine(::AffineMin, d, dmin, sc_dot, mn_xs, acc) = acc + (d * sc_dot - dmin * mn_xs)
@inline combine(::Union{Offset, Signed8, Plain}, d, dmin, sc_dot, mn_xs, acc) = muladd(d, sc_dot, acc)

# This chunk's base activation index (0-based, within one block): `j` is the
# chunk's position among its `chunks_per_block(fmt)` siblings. Q4_K's and Q5_K's chunks are
# 64 contiguous elements; Q6_K's lane covers 4 consecutive positions within one 128-value
# half of the superblock. Q4_0, Q8_0 and F32 have one chunk per block.
@inline chunk_xoffset(::Union{Q4KFormat, Q5KFormat}, j) = j * 64
@inline function chunk_xoffset(::Q6KFormat, j)
    half, c = divrem(j, 8)
    return 128 * half + 4 * c
end
@inline chunk_xoffset(::Union{Q4_0Format, Q8_0Format, F32Format, BF16Format}, j) = 0

# Spacing, in activation elements, between this format's sub-groups (an element's full
# activation index is `chunk_xoffset(fmt, j) + s * subgroup_xstride(fmt) + l`). Q4_K's and
# Q5_K's 32-element sub-groups tile contiguously; Q6_K's 4-element output groups are 32
# apart by construction (ggml's `e = 128n + 32g + l`); Q4_0's low nibbles are elements
# 0–15 and its high nibbles 16–31. Q8_0 and F32 have one sub-group.
subgroup_xstride(::AbstractQuantFormat) = 32
subgroup_xstride(::Q4_0Format) = 16

# One chunk's raw weight words, loaded once per chunk and reused by every sub-group and
# element it covers.
@inline function load_words(::Q4KFormat, w, base, j)
    wp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(w))
    qoff = base + 4 + j * 8
    return (unsafe_load(wp, (qoff >> 2) + 1, Val(16)), unsafe_load(wp, (qoff >> 2) + 2, Val(16)))
end
# Q5_K: chunk `j`'s 64 nibbles (words 12 + 8j onward) and all 32 `qh` bytes (words 4–11),
# whose bits `2j` and `2j + 1` are the high bits of this chunk's two sub-groups; `j` rides
# along so `group_word` can select them.
@inline function load_words(::Q5KFormat, w, base, j)
    wp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(w))
    qoff = base + 12 + j * 8
    hoff = base + 4
    qs = (unsafe_load(wp, (qoff >> 2) + 1, Val(16)), unsafe_load(wp, (qoff >> 2) + 2, Val(16)))
    qh = (unsafe_load(wp, (hoff >> 2) + 1, Val(16)), unsafe_load(wp, (hoff >> 2) + 2, Val(16)))
    return (qs, qh, j)
end
# F32: the block's 32 floats as eight aligned 128-bit loads (128-byte blocks).
@inline function load_words(::F32Format, w, base, j)
    wp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(w))
    return ntuple(i -> unsafe_load(wp, (base >> 2) + i, Val(16)), Val(8))
end
# BF16: the block's 32 values as four aligned 128-bit loads (64-byte blocks).
@inline function load_words(::BF16Format, w, base, j)
    wp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(w))
    return ntuple(i -> unsafe_load(wp, (base >> 2) + i, Val(16)), Val(4))
end
@inline function load_words(::Q6KFormat, w, base, j)
    bp = reinterpret(Core.LLVMPtr{UInt8, 1}, pointer(w))
    half, c = divrem(j, 8)
    l0 = 4 * c
    ql_base = base + half * 64 + l0
    qh_base = base + 128 + half * 32 + l0
    ql0 = unsafe_load(reinterpret(Core.LLVMPtr{UInt32, 1}, bp + ql_base), 1, Val(2))
    ql32 = unsafe_load(reinterpret(Core.LLVMPtr{UInt32, 1}, bp + (ql_base + 32)), 1, Val(2))
    qh = unsafe_load(reinterpret(Core.LLVMPtr{UInt32, 1}, bp + qh_base), 1, Val(2))
    return (ql0, ql32, qh)
end
# The 2-byte `d` precedes the quants, and 18- and 34-byte blocks guarantee only 2-byte
# alignment; Q4_0's two sub-groups share its 4 words.
@inline function load_words(fmt::Union{Q4_0Format, Q8_0Format}, w, base, j)
    bp = reinterpret(Core.LLVMPtr{UInt8, 1}, pointer(w))
    return ntuple(i -> unsafe_load(reinterpret(Core.LLVMPtr{UInt32, 1}, bp + (base + 2 + 4 * (i - 1))), 1, Val(2)), Val(words_per_subgroup(fmt)))
end

# Unpacks one of Q4_K's 8 (scale, min) pairs from its packed 12-byte `scales` field, held
# as the little-endian words `s0, s1, s2` (ggml's `get_scale_min_k4`): the first 4 pairs
# store plain 6-bit values in bytes `jj` and `jj + 4`; the last 4 take their low 4 bits
# from byte `jj + 4` and their high 2 bits from the top bits of bytes `jj - 4` and `jj`.
# `jj` differs between neighboring lanes, so both forms are computed and selected rather
# than branched on.
@inline function scale_min(s0, s1, s2, jj)
    sh = 8 * (jj & 3)
    a = s0 >> sh
    b = s1 >> sh
    c = s2 >> sh
    lo = jj < 4
    sc = ifelse(lo, a & 0x3f, (c & 0x0f) | ((a >> 2) & 0x30))
    mn = ifelse(lo, b & 0x3f, ((c >> 4) & 0x0f) | ((b >> 2) & 0x30))
    return Float32(sc), Float32(mn)
end

# Sub-group `s`'s (scale, min) pair, decoded from the superblock's packed scale field.
@inline function decode_sub(::Union{Q4KFormat, Q5KFormat}, w, base, j, s)
    h = header_words(w, base)
    return scale_min(h[2].value, h[3].value, h[4].value, 2j + s)
end
@inline function decode_sub(::Q6KFormat, w, base, j, s)
    half, c = divrem(j, 8)
    is = c >> 2
    sc_base = base + 192 + half * 8 + is
    sc = Float32(reinterpret(Int8, unsafe_load(reinterpret(Core.LLVMPtr{UInt8, 1}, pointer(w)) + (sc_base + 2 * s))))
    return sc, 0.0f0
end
@inline decode_sub(::Union{Q4_0Format, Q8_0Format, F32Format, BF16Format}, w, base, j, s) = (1.0f0, 0.0f0)

# Sub-group `s`'s word `wi` (0-based, `words_per_subgroup(fmt)` of them per sub-group),
# packed 4 elements to a byte. Q4_K's and Q4_0's sub-group `s` is the low (`s = 0`) or high
# nibble of each byte of the loaded words, masked out of the whole word at once, so the
# conversions read whole bytes; Q5_K adds each value's high bit from `qh` as bit 4 of its
# byte; Q6_K's 6-bit values are assembled from `ql`/`qh` by byte-parallel masks, one word
# per output group `s`.
@inline function group_word(::Q4KFormat, words, s, wi)
    qi, vi = divrem(wi, 4)
    return (words[qi + 1][vi + 1].value >> (4 * s)) & 0x0f0f0f0f
end
# Branch-free in `s`: group `s` takes its low nibble from `ql0` or `ql32` by `s`'s parity
# (low or high half by `s >> 1`) and its high 2 bits from `qh` under `0x03030303 << 2s`, so
# no per-`s` case split is needed even when `s` is not a compile-time literal.
@inline function group_word(::Q5KFormat, words, s, wi)
    qi, vi = divrem(wi, 4)
    qs, qh, j = words
    q = qs[qi + 1][vi + 1].value
    h = qh[qi + 1][vi + 1].value
    return ((q >> (4 * s)) & 0x0f0f0f0f) | (((h >> (2 * j + s)) & 0x01010101) << 4)
end
@inline function group_word(::Q6KFormat, words, s, wi)
    ql0, ql32, qh = words
    sh = 2 * s
    low_src = ifelse(isodd(s), ql32, ql0)
    low = (low_src >> (4 * (s >> 1))) & 0x0f0f0f0f
    high = ((qh & (0x03030303 << sh)) >> sh) << 4
    return low | high
end
@inline group_word(::Q4_0Format, words, s, wi) = (words[wi + 1] >> (4 * s)) & 0x0f0f0f0f
@inline group_word(::Q8_0Format, words, s, wi) = words[wi + 1]
@inline function group_word(::Union{F32Format, BF16Format}, words, s, wi)
    qi, vi = divrem(wi, 4)
    return words[qi + 1][vi + 1].value
end

# Raw quant value of byte `b` (0-based) of a sub-group's word, whose bytes already hold one
# value each (`group_word`).
@inline gather_byte(::Union{Q4KFormat, Q5KFormat, Q6KFormat, Q4_0Format, Q8_0Format}, word, s, b) = (word >> (8 * b)) & 0xff
@inline gather_byte(::F32Format, word, s, b) = word
# BF16 value `b` of a word, widened to the bits of the `Float32` it is.
@inline gather_byte(::BF16Format, word, s, b) = (word >> (16 * b)) << 16

# One chunk's weight data: super-scale(s), sub-group (scale, min) pairs and raw words, all
# read from `w` before any activation, so a caller can issue the next chunk's loads before
# computing this one.
@inline chunk_fetch(fmt::AbstractQuantFormat, w, base, j) =
    (superscale(fmt, w, base), ntuple(i -> decode_sub(fmt, w, base, j, i - 1), Val(nsubgroups(fmt))), load_words(fmt, w, base, j))

# One fetched chunk's (super-scale-weighted dot, super-scale-weighted min-sum) pair against
# the activations at `xbase`.
@inline function chunk_parts(fmt::AbstractQuantFormat, fetched, xp, xbase)
    rule = value_rule(fmt)
    nsg = nsubgroups(fmt)
    nwp = words_per_subgroup(fmt)
    epw = elems_per_word(fmt)
    xstride_g = subgroup_xstride(fmt)
    (d, dmin), scmn, words = fetched
    sc_dot = 0.0f0
    mn_xs = 0.0f0
    for s in 0:(nsg - 1)
        sc, mn = scmn[s + 1]
        dot = 0.0f0
        xs = 0.0f0
        xoff0 = xbase + s * xstride_g
        for wi in 0:(nwp - 1)
            word = group_word(fmt, words, s, wi)
            for b in 0:(epw - 1)
                qraw = gather_byte(fmt, word, s, b)
                xv = unsafe_load(xp, xoff0 + wi * epw + b + 1)
                dot = accum(rule, dot, elem_value(rule, qraw), xv)
                xs += xv
            end
        end
        sc_dot = accum(rule, sc_dot, sc, dot)
        mn_xs += mn * xs
    end
    return d, dmin, sc_dot, mn_xs
end

# Weight offset, chunk index and activation offset of logical chunk `lane` of row `r` of
# expert `e`, for activation slot `slot`.
@inline function chunk_at(fmt::AbstractQuantFormat, e, r, M, NSB, XSTRIDE, slot, lane)
    sb, j = divrem(lane, chunks_per_block(fmt))
    return ((e * M + r) * NSB + sb) * block_stride(fmt), j, slot * XSTRIDE + sb * block_elems(fmt) + chunk_xoffset(fmt, j)
end

"""
    row_dot(fmt, w, x, e, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)

One row's dot product against `fmt`'s weight data, computed entirely from this format's
layout descriptor (`superscale`, `decode_sub`, `load_words`, `group_word`, `gather_byte`,
`value_rule`) and the schedule fixed by `chunks_per_block`/`block_stride`. Each lane loads
its next chunk's weights before computing the current one, so two chunks' loads are in
flight per lane; past the row's last chunk, the next-chunk load rereads that chunk and is
unused.
"""
@inline function row_dot(fmt::AbstractQuantFormat, w, x, e, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)
    xp = reinterpret(Core.LLVMPtr{Float32, 1}, pointer(x))
    rule = value_rule(fmt)
    base, j, xbase = chunk_at(fmt, e, r, M, NSB, XSTRIDE, slot, min(plane, L - 1))
    cur = chunk_fetch(fmt, w, base, j)
    acc = 0.0f0
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        nbase, nj, nxbase = chunk_at(fmt, e, r, M, NSB, XSTRIDE, slot, min(lane + Lphys, L - 1))
        nxt = chunk_fetch(fmt, w, nbase, nj)
        if lane < L
            d, dmin, sc_dot, mn_xs = chunk_parts(fmt, cur, xp, xbase)
            acc = combine(rule, d, dmin, sc_dot, mn_xs, acc)
        end
        cur = nxt
        xbase = nxbase
    end
    return acc
end

"""
    row_dots(fmt, w, x, e, r0, Val(R), M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps) -> NTuple{R}

`row_dot` of rows `r0 .+ (0:R-1)` together, each row's arithmetic exactly as `row_dot`'s:
the rows read the same activation values at the same chunk, so each value is loaded once
for all `R` (the loads are identical, with no store between them). Rows at or past `M`
read row `M - 1`'s weights; their results are not meaningful.
"""
@inline function row_dots(fmt::AbstractQuantFormat, w, x, e, r0, ::Val{R}, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps) where {R}
    xp = reinterpret(Core.LLVMPtr{Float32, 1}, pointer(x))
    rule = value_rule(fmt)
    rows = ntuple(i -> min(r0 + i - 1, M - 1), Val(R))
    j, xbase = chunk_at(fmt, e, r0, M, NSB, XSTRIDE, slot, min(plane, L - 1))[2:3]
    cur = map(r -> chunk_fetch(fmt, w, chunk_at(fmt, e, r, M, NSB, XSTRIDE, slot, min(plane, L - 1))[1], j), rows)
    acc = ntuple(_ -> 0.0f0, Val(R))
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        nj, nxbase = chunk_at(fmt, e, r0, M, NSB, XSTRIDE, slot, min(lane + Lphys, L - 1))[2:3]
        nxt = map(r -> chunk_fetch(fmt, w, chunk_at(fmt, e, r, M, NSB, XSTRIDE, slot, min(lane + Lphys, L - 1))[1], nj), rows)
        if lane < L
            acc = accumulate_rows(fmt, rule, acc, cur, xp, xbase)
        end
        cur = nxt
        xbase = nxbase
    end
    return acc
end


# Up to `FETCH_ALL_MAX` chunks per lane: every chunk's weights are fetched before any is
# computed, so all of the lane's loads are in flight at once; each row's chunks are
# accumulated in the same order as above, so the results are the same. With more chunks,
# `PF` chooses between fetching each next chunk ahead (above) and fetching a chunk only
# when it is multiplied (`row_dots_each`).
const FETCH_ALL_MAX = 4
@inline function row_dots(fmt::AbstractQuantFormat, w, x, e, r0, ::Val{R}, M, NSB, XSTRIDE, slot, plane, Lphys, L, ::Val{NR}, ::Val{PF} = Val(true)) where {R, NR, PF}
    NR > FETCH_ALL_MAX && return (PF ? row_dots : row_dots_each)(fmt, w, x, e, r0, Val(R), M, NSB, XSTRIDE, slot, plane, Lphys, L, NR)
    xp = reinterpret(Core.LLVMPtr{Float32, 1}, pointer(x))
    rows = ntuple(i -> min(r0 + i - 1, M - 1), Val(R))
    chunks = ntuple(Val(NR)) do k
        lane = min(plane + (k - 1) * Lphys, L - 1)
        j, xb = chunk_at(fmt, e, r0, M, NSB, XSTRIDE, slot, lane)[2:3]
        (xb, map(r -> chunk_fetch(fmt, w, chunk_at(fmt, e, r, M, NSB, XSTRIDE, slot, lane)[1], j), rows))
    end
    return accumulate_chunks(fmt, value_rule(fmt), ntuple(_ -> 0.0f0, Val(R)), chunks, xp, plane, Lphys, L, 0)
end
# `row_dots` with each chunk fetched only when it is multiplied, so a lane holds one chunk
# per row; the results are the same.
@inline function row_dots_each(fmt::AbstractQuantFormat, w, x, e, r0, ::Val{R}, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps) where {R}
    xp = reinterpret(Core.LLVMPtr{Float32, 1}, pointer(x))
    rule = value_rule(fmt)
    rows = ntuple(i -> min(r0 + i - 1, M - 1), Val(R))
    acc = ntuple(_ -> 0.0f0, Val(R))
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        if lane < L
            j, xbase = chunk_at(fmt, e, r0, M, NSB, XSTRIDE, slot, lane)[2:3]
            cur = map(r -> chunk_fetch(fmt, w, chunk_at(fmt, e, r, M, NSB, XSTRIDE, slot, lane)[1], j), rows)
            acc = accumulate_rows(fmt, rule, acc, cur, xp, xbase)
        end
    end
    return acc
end
# `row_dots_each` of rows `r0 .+ (0:R-1)` of expert `e1` of `w1` and of expert `e2` of `w2`
# together, for a gate+up fusion: the `2R` rows read the same activations at each chunk, so
# each value is loaded once for all of them.
@inline function row_dots2_each(fmt::AbstractQuantFormat, w1, w2, x, e1, e2, r0, ::Val{R}, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps) where {R}
    xp = reinterpret(Core.LLVMPtr{Float32, 1}, pointer(x))
    rule = value_rule(fmt)
    rows = ntuple(i -> min(r0 + i - 1, M - 1), Val(R))
    acc = ntuple(_ -> 0.0f0, Val(2R))
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        if lane < L
            j, xbase = chunk_at(fmt, e1, r0, M, NSB, XSTRIDE, slot, lane)[2:3]
            cur1 = map(r -> chunk_fetch(fmt, w1, chunk_at(fmt, e1, r, M, NSB, XSTRIDE, slot, lane)[1], j), rows)
            cur2 = map(r -> chunk_fetch(fmt, w2, chunk_at(fmt, e2, r, M, NSB, XSTRIDE, slot, lane)[1], j), rows)
            acc = accumulate_rows(fmt, rule, acc, (cur1..., cur2...), xp, xbase)
        end
    end
    return acc
end

@inline accumulate_chunks(fmt, rule, acc, ::Tuple{}, xp, plane, Lphys, L, k) = acc
@inline function accumulate_chunks(fmt, rule, acc, chunks::Tuple, xp, plane, Lphys, L, k)
    xb, cur = first(chunks)
    acc = plane + k * Lphys < L ? accumulate_rows(fmt, rule, acc, cur, xp, xb) : acc
    return accumulate_chunks(fmt, rule, acc, Base.tail(chunks), xp, plane, Lphys, L, k + 1)
end
# Each row's accumulator after one more chunk (`cur`, one fetched chunk per row).
@inline accumulate_rows(fmt, rule, acc, cur, xp, xbase) =
    map((a, c) -> combine(rule, chunk_parts(fmt, c, xp, xbase)..., a), acc, cur)

"""
    row_dot2(fmt, w1, w2, x, e1, e2, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)

Two-matrix twin of `row_dot`, for a gate+up fusion sharing one activation buffer: the
same decode, applied to row `r` of expert `e1` of `w1` and of expert `e2` of `w2` at the
same chunk, with the same next-chunk loads.
"""
@inline function row_dot2(fmt::AbstractQuantFormat, w1, w2, x, e1, e2, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)
    xp = reinterpret(Core.LLVMPtr{Float32, 1}, pointer(x))
    rule = value_rule(fmt)
    base1, j, xbase = chunk_at(fmt, e1, r, M, NSB, XSTRIDE, slot, min(plane, L - 1))
    base2 = chunk_at(fmt, e2, r, M, NSB, XSTRIDE, slot, min(plane, L - 1))[1]
    cur1 = chunk_fetch(fmt, w1, base1, j)
    cur2 = chunk_fetch(fmt, w2, base2, j)
    acc1 = 0.0f0
    acc2 = 0.0f0
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        nbase1, nj, nxbase = chunk_at(fmt, e1, r, M, NSB, XSTRIDE, slot, min(lane + Lphys, L - 1))
        nbase2 = chunk_at(fmt, e2, r, M, NSB, XSTRIDE, slot, min(lane + Lphys, L - 1))[1]
        nxt1 = chunk_fetch(fmt, w1, nbase1, nj)
        nxt2 = chunk_fetch(fmt, w2, nbase2, nj)
        if lane < L
            d1, dmin1, sc_dot1, mn_xs1 = chunk_parts(fmt, cur1, xp, xbase)
            d2, dmin2, sc_dot2, mn_xs2 = chunk_parts(fmt, cur2, xp, xbase)
            acc1 = combine(rule, d1, dmin1, sc_dot1, mn_xs1, acc1)
            acc2 = combine(rule, d2, dmin2, sc_dot2, mn_xs2, acc2)
        end
        cur1 = nxt1
        cur2 = nxt2
        xbase = nxbase
    end
    return acc1, acc2
end
