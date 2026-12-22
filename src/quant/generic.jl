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
elems_per_word(::Union{BF16Format, F16Format}) = 2
# The formats whose chunk is a run of 16-value halves: low nibbles (or the first groups) in
# sub-group 0, high in sub-group 1.
const HalvesFormat = Union{Q4_0Format, Q4_1Format, Q5_0Format, Q5_1Format, IQ4_NLFormat, IQ4_XSFormat, MXFP4Format, IQ2_XSFormat, IQ2_SFormat, IQ1_MFormat}
nsubgroups(::Union{Q4KFormat, Q5KFormat, HalvesFormat}) = 2
nsubgroups(::Union{Q6KFormat, Q2KFormat, Q3KFormat, TQ2_0Format}) = 4
nsubgroups(::Union{Q8_0Format, F32Format, BF16Format, F16Format, TQ1_0Format, FQ4_G256Format, IQ2_XXSFormat, IQ3_XXSFormat, IQ3_SFormat, IQ1_SFormat}) = 1
words_per_subgroup(::Union{Q4KFormat, Q5KFormat, Q8_0Format, IQ2_XXSFormat, IQ3_XXSFormat, IQ3_SFormat, IQ1_SFormat}) = 8
words_per_subgroup(::Union{Q6KFormat, Q2KFormat, Q3KFormat, TQ1_0Format, TQ2_0Format}) = 1
words_per_subgroup(::HalvesFormat) = 4
words_per_subgroup(::FQ4_G256Format) = 16
words_per_subgroup(::F32Format) = 32
words_per_subgroup(::Union{BF16Format, F16Format}) = 16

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
# `Signed8` (Q8_0, and the IQ2/IQ3 codebook formats, whose `group_word` applies the signs)
# reads each quant as a two's-complement byte; `Plain` (F32, BF16, F16) reads each value as
# the `Float32` bits `gather_byte` gives; `Table` (IQ4_NL, IQ4_XS, MXFP4) looks each nibble up
# in a 16-entry table of signed bytes, entries 0–7 in `LO` and 8–15 in `HI` (little-endian);
# `IQ1Delta` (IQ1_S, IQ1_M) reads bits 0–1 as a value in -1, 0, 1 (3 encodes -1) and bit 2 as
# the sign of a ±1/8 shift. Q4_1 and Q5_1 (`d * q + m`) are `AffineMin` with the minimum
# negated into `dmin` and unit sub-group scales.
# `ScaledOffset` (FQ4_G256) adds the block's offset, which `superscale` returns in place of
# `dmin`, to each code before the multiply-add.
struct AffineMin end
struct Offset{C} end
struct Signed8 end
struct Plain end
struct Table{LO, HI} end
struct IQ1Delta end
struct ScaledOffset end
Table(values) = Table{pack_bytes(values[1:8]), pack_bytes(values[9:16])}()
pack_bytes(bytes) = foldr((b, acc) -> (acc << 8) | (reinterpret(UInt8, Int8(b)) % UInt64), bytes; init = UInt64(0))
const IQ4NL_VALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
const IQ4NL_TABLE = Table(IQ4NL_VALUES)
# E2M1 values, doubled (the E8M0 scale is halved to match).
const FP4_TABLE = Table((0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12))
value_rule(::Union{Q4KFormat, Q5KFormat, Q2KFormat, Q4_1Format, Q5_1Format}) = AffineMin()
value_rule(::Q6KFormat) = Offset{32}()
value_rule(::Q4_0Format) = Offset{8}()
value_rule(::Q5_0Format) = Offset{16}()
value_rule(::Q3KFormat) = Offset{4}()
value_rule(::Union{TQ1_0Format, TQ2_0Format}) = Offset{1}()
value_rule(::Union{Q8_0Format, IQ2_XXSFormat, IQ2_XSFormat, IQ2_SFormat, IQ3_XXSFormat, IQ3_SFormat}) = Signed8()
value_rule(::Union{F32Format, BF16Format, F16Format}) = Plain()
value_rule(::Union{IQ4_NLFormat, IQ4_XSFormat}) = IQ4NL_TABLE
value_rule(::MXFP4Format) = FP4_TABLE
value_rule(::Union{IQ1_SFormat, IQ1_MFormat}) = IQ1Delta()
value_rule(::FQ4_G256Format) = ScaledOffset()

@inline elem_value(::AffineMin, q) = Float32(q)
@inline elem_value(::Offset{C}, q) where {C} = Float32(q) - Float32(C)
@inline elem_value(::Signed8, q) = Float32(reinterpret(Int8, q % UInt8))
@inline elem_value(::Plain, q) = reinterpret(Float32, q)
@inline elem_value(::Table{LO, HI}, q) where {LO, HI} = Float32(reinterpret(Int8, (ifelse(q < 8, LO, HI) >> (8 * (q & 7))) % UInt8))
@inline elem_value(::IQ1Delta, q) = Float32(Int32((q + 1) & 3) - Int32(1)) + ifelse(iszero(q & 4), 0.125f0, -0.125f0)
# The value of code `q` in a block whose super-scales are `(d, dmin)`. Only `ScaledOffset`
# reads `dmin`; for every other rule this is `elem_value(rule, q)`, and `chunk_parts` compiles
# to the same code either way (`code_typed`, and `code_llvm` and `code_native` on x86, for
# Q4_K, IQ3_S, Q4_0, Q8_0 and F32).
@inline elem_value(rule, q, dmin) = elem_value(rule, q)
@inline elem_value(::ScaledOffset, q, o) = Float32(q) + o

# `AffineMin` accumulates with plain `+`/`*`; the other rules by fused multiply-add
# throughout. Switching either form changes the rounding of every value `row_dot` produces.
const FMARule = Union{Offset, Signed8, Plain, Table, IQ1Delta, ScaledOffset}
@inline accum(::AffineMin, acc, a, b) = acc + a * b
@inline accum(::FMARule, acc, a, b) = muladd(a, b, acc)
@inline combine(::AffineMin, d, dmin, sc_dot, mn_xs, acc) = acc + (d * sc_dot - dmin * mn_xs)
@inline combine(::FMARule, d, dmin, sc_dot, mn_xs, acc) = muladd(d, sc_dot, acc)

# This chunk's base activation index (0-based, within one block): `j` is the
# chunk's position among its `chunks_per_block(fmt)` siblings. Q4_K's and Q5_K's chunks are
# 64 contiguous elements; Q6_K's lane covers 4 consecutive positions within one 128-value
# half of the superblock. Q4_0, Q8_0 and F32 have one chunk per block.
@inline chunk_xoffset(::Union{Q4KFormat, Q5KFormat}, j) = j * 64
@inline function chunk_xoffset(::Q6KFormat, j)
    half, c = divrem(j, 8)
    return 128 * half + 4 * c
end
@inline chunk_xoffset(::Block32Format, j) = 0

# Spacing, in activation elements, between this format's sub-groups (an element's full
# activation index is `chunk_xoffset(fmt, j) + s * subgroup_xstride(fmt) + l`). Q4_K's and
# Q5_K's 32-element sub-groups tile contiguously; Q6_K's 4-element output groups are 32
# apart by construction (ggml's `e = 128n + 32g + l`); Q4_0's low nibbles are elements
# 0–15 and its high nibbles 16–31. Q8_0 and F32 have one sub-group.
subgroup_xstride(::AbstractQuantFormat) = 32
subgroup_xstride(::HalvesFormat) = 16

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
@inline decode_sub(::Union{Q4_0Format, Q8_0Format, F32Format, BF16Format, F16Format}, w, base, j, s) = (1.0f0, 0.0f0)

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
@inline gather_byte(::AbstractQuantFormat, word, s, b) = (word >> (8 * b)) & 0xff
@inline gather_byte(::F32Format, word, s, b) = word
# BF16 value `b` of a word, widened to the bits of the `Float32` it is.
@inline gather_byte(::BF16Format, word, s, b) = (word >> (16 * b)) << 16
# F16 value `b` of a word, converted to the bits of the `Float32` it is.
@inline gather_byte(::F16Format, word, s, b) = reinterpret(UInt32, f16(word >> (16 * b)))

# --- The remaining formats, on byte buffers --------------------------------------------
#
# Each follows the same pattern as above: `superscale` makes the block's one checked read
# and decodes the block scale(s); `decode_sub` reads sub-group `s`'s scale; `load_words` reads
# the chunk's quant bytes; `group_word` turns them into one 32-bit word of 4 values, one per
# byte, which the format's `value_rule` interprets. Byte offsets are those of ggml's
# `block_*` structs. The unchecked loads declare the alignment the block size guarantees.

@inline byte_ptr(w) = reinterpret(Core.LLVMPtr{UInt8, 1}, pointer(w))
@inline load_u8(w, off) = unsafe_load(byte_ptr(w) + off)
@inline load_u16(w, off, ::Val{A}) where {A} = unsafe_load(reinterpret(Core.LLVMPtr{UInt16, 1}, byte_ptr(w) + off), 1, Val(A))
@inline load_u32(w, off, ::Val{A}) where {A} = unsafe_load(reinterpret(Core.LLVMPtr{UInt32, 1}, byte_ptr(w) + off), 1, Val(A))
@inline f16(u) = Float32(reinterpret(Float16, u % UInt16))
# The f16 at bytes `off`, `off + 1` of the block at `base`, read through the bounds check.
@inline checked_f16(w, base, off) = f16(UInt16(w[base + off + 1]) | (UInt16(w[base + off + 2]) << 8))

# F16: BF16's layout with a different conversion.
@inline load_words(::F16Format, w, base, j) = load_words(BF16Format(), w, base, j)
@inline group_word(::F16Format, words, s, wi) = group_word(BF16Format(), words, s, wi)
@inline superscale(::F16Format, w, base) = superscale(BF16Format(), w, base)

# Q4_1, Q5_0, Q5_1: 32-value blocks of `d` (and `m`), Q5's 32 high bits `qh`, and 16 nibble
# bytes as 4 words; low nibbles are values 0–15, high nibbles 16–31 (as Q4_0). The high bit
# of value `e` is bit `e` of `qh`: `(h * 0x02040810) & 0x10101010` moves the 4 bits of `h`
# to bit 4 of each byte (the partial products do not overlap).
@inline superscale(fmt::Union{Q4_1Format, Q5_1Format}, w, base) = (checked_f16(w, base, 0), -checked_f16(w, base, 2))
@inline superscale(::Q5_0Format, w, base) = (checked_f16(w, base, 0), 0.0f0)
@inline load_words(::Q4_1Format, w, base, j) = ntuple(i -> load_u32(w, base + 4i, Val(4)), Val(4))
@inline load_words(::Q5_0Format, w, base, j) = (load_u32(w, base + 2, Val(2)), ntuple(i -> load_u32(w, base + 2 + 4i, Val(2)), Val(4))...)
@inline load_words(::Q5_1Format, w, base, j) = (load_u32(w, base + 4, Val(4)), ntuple(i -> load_u32(w, base + 4 + 4i, Val(4)), Val(4))...)
@inline group_word(::Q4_1Format, words, s, wi) = (words[wi + 1] >> (4 * s)) & 0x0f0f0f0f
@inline function group_word(::Union{Q5_0Format, Q5_1Format}, words, s, wi)
    h = (words[1] >> (4 * wi + 16 * s)) & 0x0f
    return ((words[wi + 2] >> (4 * s)) & 0x0f0f0f0f) | ((h * 0x02040810) & 0x10101010)
end
@inline decode_sub(::Union{Q4_1Format, Q5_0Format, Q5_1Format}, w, base, j, s) = (1.0f0, 1.0f0)

# Q2_K and Q3_K: value `e = 128n + 32s + 16h + l` is bits `2s` of quant byte `32n + 16h + l`;
# a chunk takes 4 consecutive `l` of one `(n, h)`, so one quant word serves its 4 sub-groups
# `s` (ggml's shift). Q3_K's third bit is bit `4n + s` of high-mask byte `16h + l`, inverted
# (`Offset{4}` subtracts the 4 it adds). The scale of sub-group `s` is scale index
# `8n + 2s + h`: Q2_K's a byte of nibbles (scale, min); Q3_K's 6 bits spread over 12 bytes,
# low nibble in byte `is` (`is < 8`) or the high nibble of byte `is - 8`, high 2 bits at bits
# `2 (is ÷ 4)` of byte `8 + is % 4`.
@inline superscale(::Q2KFormat, w, base) = (checked_f16(w, base, 80), checked_f16(w, base, 82))
@inline superscale(::Q3KFormat, w, base) = (checked_f16(w, base, 108), 0.0f0)
@inline function chunk_xoffset(::Union{Q2KFormat, Q3KFormat}, j)
    n, c = divrem(j, 8)
    return 128 * n + 16 * (c >> 2) + 4 * (c & 3)
end
@inline load_words(::Q2KFormat, w, base, j) = (load_u32(w, base + 16 + 4 * j, Val(4)),)
@inline function load_words(::Q3KFormat, w, base, j)
    n, c = divrem(j, 8)
    return (load_u32(w, base + 32 + 4 * j, Val(2)), load_u32(w, base + 4 * c, Val(2)), n)
end
@inline group_word(::Q2KFormat, words, s, wi) = (words[1] >> (2 * s)) & 0x03030303
@inline function group_word(::Q3KFormat, words, s, wi)
    qs, hm, n = words
    return ((qs >> (2 * s)) & 0x03030303) | (((hm >> (4 * n + s)) & 0x01010101) << 2)
end
@inline function decode_sub(::Q2KFormat, w, base, j, s)
    n, c = divrem(j, 8)
    b = load_u8(w, base + 8 * n + 2 * s + (c >> 2))
    return Float32(b & 0x0f), Float32(b >> 4)
end
@inline function decode_sub(::Q3KFormat, w, base, j, s)
    n, c = divrem(j, 8)
    is = 8 * n + 2 * s + (c >> 2)
    lo = is < 8 ? load_u8(w, base + 96 + is) & 0x0f : load_u8(w, base + 96 + is - 8) >> 4
    hi = (load_u8(w, base + 104 + (is & 3)) >> (2 * (is >> 2))) & 0x03
    return Float32(Int32(lo | (hi << 4)) - Int32(32)), 0.0f0
end

# IQ4_NL and MXFP4: Q4_0's layout (MXFP4's scale is one byte, the E8M0 exponent of half the
# scale: 2^(e - 128), with 2^-128 and 2^-127 as `Float32` subnormals) with table values.
@inline superscale(::IQ4_NLFormat, w, base) = (checked_f16(w, base, 0), 0.0f0)
@inline function superscale(::MXFP4Format, w, base)
    e = w[base + 1]
    return reinterpret(Float32, ifelse(e < 0x02, 0x00200000 << e, UInt32(e - 0x01) << 23)), 0.0f0
end
@inline load_words(::IQ4_NLFormat, w, base, j) = load_words(Q4_0Format(), w, base, j)
@inline load_words(::MXFP4Format, w, base, j) = ntuple(i -> load_u32(w, base + 4i - 3, Val(1)), Val(4))
@inline group_word(::Union{IQ4_NLFormat, MXFP4Format}, words, s, wi) = group_word(Q4_0Format(), words, s, wi)
@inline decode_sub(::Union{IQ4_NLFormat, MXFP4Format}, w, base, j, s) = (1.0f0, 0.0f0)

# IQ4_XS: `d`, then the 8 sub-blocks' 6-bit scales (low nibbles in `scales_l` at 4–7, high 2
# bits at bits `2j` of the `scales_h` word at 2), then 16 nibble bytes per sub-block as Q4_0.
@inline superscale(::IQ4_XSFormat, w, base) = (checked_f16(w, base, 0), 0.0f0)
@inline load_words(::IQ4_XSFormat, w, base, j) = ntuple(i -> load_u32(w, base + 8 + 16 * j + 4 * (i - 1), Val(4)), Val(4))
@inline group_word(::IQ4_XSFormat, words, s, wi) = group_word(Q4_0Format(), words, s, wi)
@inline function decode_sub(::IQ4_XSFormat, w, base, j, s)
    lo = (load_u8(w, base + 4 + (j >> 1)) >> (4 * (j & 1))) & 0x0f
    hi = (load_u16(w, base + 2, Val(2)) >> (2 * j)) & 0x03
    return Float32(Int32(lo | (hi << 4)) - Int32(32)), 0.0f0
end

# TQ2_0: value `e = 128n + 32s + m` is bits `2s` of quant byte `32n + m`; a chunk takes 4
# consecutive `m` of one `n`, as Q2_K. TQ1_0: five values to a byte in base 3, the chunk
# `j`'s 4 values `4j + b` from 4 consecutive bytes with the same digit position `n`: values
# below 160 are digit `e ÷ 32` of byte `e % 32`, values 160–239 digit `(e - 160) ÷ 16` of byte
# `32 + (e - 160) % 16`, values 240–255 digit `(e - 240) ÷ 4` of byte `48 + (e - 240) % 4`.
# Digit `n` of byte `q` is `(q * 3^n % 256) * 3 ÷ 256`.
@inline superscale(::TQ2_0Format, w, base) = (checked_f16(w, base, 64), 0.0f0)
@inline superscale(::TQ1_0Format, w, base) = (checked_f16(w, base, 52), 0.0f0)
@inline chunk_xoffset(::TQ2_0Format, j) = 128 * (j >> 3) + 4 * (j & 7)
@inline chunk_xoffset(::TQ1_0Format, j) = 4 * j
@inline load_words(::TQ2_0Format, w, base, j) = (load_u32(w, base + 4 * j, Val(2)),)
@inline function load_words(::TQ1_0Format, w, base, j)
    e = 4 * j
    n, off = e < 160 ? divrem(e, 32) : e < 240 ? (divrem(e - 160, 16) .+ (0, 32)) : (divrem(e - 240, 4) .+ (0, 48))
    return (load_u32(w, base + off, Val(2)), ((0x0000f3511b090301 >> (8 * n)) & 0xff) % UInt32)
end
@inline group_word(::TQ2_0Format, words, s, wi) = (words[1] >> (2 * s)) & 0x03030303
@inline function group_word(::TQ1_0Format, words, s, wi)
    q, p = words
    digit(b) = ((((q >> (8 * b)) & 0xff) * p & 0xff) * 0x03) >> 8
    return digit(0) | (digit(1) << 8) | (digit(2) << 16) | (digit(3) << 24)
end
@inline decode_sub(::Union{TQ1_0Format, TQ2_0Format}, w, base, j, s) = (1.0f0, 0.0f0)

# The codebook formats: a chunk is one 32-value sub-block (ggml's `ib32`), 4 groups `l` of 8
# values (IQ2, IQ1) or 8 groups of 4 (IQ3); word `wi` holds values `4wi`–`4wi + 3`, that is
# half `k = wi & 1` of group `l = wi ÷ 2` of 8 (IQ3's group `wi`). A group's magnitudes come
# from its grid entry, and `signed_bytes` negates the bytes whose sign bit is set. IQ2_XXS,
# IQ2_XS and IQ3_XXS store 7 sign bits per group of 8 and the eighth as their parity
# (`signs8`). The IQ1 formats' grid values are -1, 0, 1, encoded for `IQ1Delta` with the
# group's shift sign in bit 2 of each byte.
@inline function signed_bytes(mags::UInt32, signs4::UInt32)
    m = ((signs4 * 0x00204081) & 0x01010101) * 0xff
    return (mags ⊻ m) + (m & 0x01010101)
end
@inline signs8(s7::UInt32) = s7 | (UInt32(count_ones(s7) & 1) << 7)
@inline grid_half(g::UInt64, k) = (g >> (32 * k)) % UInt32
@inline delta_bytes(g::UInt32, negative) = (g & 0x03030303) | ifelse(negative, 0x04040404, 0x00000000)
const CodebookFormat = Union{IQ2_XXSFormat, IQ2_XSFormat, IQ2_SFormat, IQ3_XXSFormat, IQ3_SFormat, IQ1_SFormat, IQ1_MFormat}
@inline chunk_xoffset(::Union{IQ4_XSFormat, CodebookFormat}, j) = 32 * j
@inline superscale(::Union{IQ2_XXSFormat, IQ2_XSFormat, IQ2_SFormat, IQ3_XXSFormat, IQ3_SFormat, IQ1_SFormat}, w, base) = (checked_f16(w, base, 0), 0.0f0)

# IQ2_XXS: per sub-block two words at `2 + 8j`: 4 grid indices (bytes), then 4 × 7 sign bits
# and the 4-bit scale `s` in the top bits; the scale is `(0.5 + s) / 4`.
@inline load_words(::IQ2_XXSFormat, w, base, j) = (load_u32(w, base + 2 + 8 * j, Val(2)), load_u32(w, base + 6 + 8 * j, Val(2)))
@inline function group_word(::IQ2_XXSFormat, words, s, wi)
    idx, sg = words
    l, k = divrem(wi, 2)
    g = IQ2XXS_GRID[((idx >> (8 * l)) & 0xff) + 1]
    return signed_bytes(grid_half(g, k), (signs8((sg >> (7 * l)) & 0x7f) >> (4 * k)) & 0x0f)
end
@inline decode_sub(::IQ2_XXSFormat, w, base, j, s) = ((0.5f0 + Float32(load_u32(w, base + 6 + 8 * j, Val(2)) >> 28)) * 0.25f0, 0.0f0)

# IQ2_XS and IQ2_S: a scale nibble per 16 values (two groups) at byte `66 + j` (IQ2_XS) or
# `74 + j` (IQ2_S), `(0.5 + s) / 4`. IQ2_XS packs each group's 9-bit index and 7 sign bits in
# one 16-bit word at `2 + 8j`; IQ2_S has an index byte at `2 + 4j`, 2 high index bits at bits
# `2l` of byte `66 + j` and 8 sign bits at byte `34 + 4j + l`.
@inline function load_words(::IQ2_XSFormat, w, base, j)
    return (load_u32(w, base + 2 + 8 * j, Val(2)), load_u32(w, base + 6 + 8 * j, Val(2)))
end
@inline function group_word(::IQ2_XSFormat, words, s, wi)
    l = 2 * s + (wi >> 1)
    k = wi & 1
    q = (words[(l >> 1) + 1] >> (16 * (l & 1))) & 0xffff
    g = IQ2XS_GRID[(q & 0x01ff) + 1]
    return signed_bytes(grid_half(g, k), (signs8(q >> 9) >> (4 * k)) & 0x0f)
end
@inline function load_words(::IQ2_SFormat, w, base, j)
    return (load_u32(w, base + 2 + 4 * j, Val(2)), load_u32(w, base + 34 + 4 * j, Val(2)), UInt32(load_u8(w, base + 66 + j)))
end
@inline function group_word(::IQ2_SFormat, words, s, wi)
    idx, sg, qh = words
    l = 2 * s + (wi >> 1)
    k = wi & 1
    g = IQ2S_GRID[(((idx >> (8 * l)) & 0xff) | (((qh >> (2 * l)) & 0x03) << 8)) + 1]
    return signed_bytes(grid_half(g, k), ((sg >> (8 * l)) >> (4 * k)) & 0x0f)
end
@inline function decode_sub(fmt::Union{IQ2_XSFormat, IQ2_SFormat}, w, base, j, s)
    b = load_u8(w, base + (fmt isa IQ2_XSFormat ? 66 : 74) + j)
    return (0.5f0 + Float32((b >> (4 * s)) & 0x0f)) * 0.25f0, 0.0f0
end

# IQ3_XXS: 8 index bytes per sub-block at `2 + 8j`, and a word at `66 + 4j` of 4 × 7 sign bits
# (per group of 8, two grid entries) and the 4-bit scale `s` on top, `(0.5 + s) / 2`. IQ3_S:
# the same index bytes, their ninth bit at bit `wi` of byte `66 + j`, 8 sign bits per group of
# 8 at byte `74 + 4j + l`, and a scale nibble per sub-block at byte `106 + j ÷ 2`, `1 + 2s`.
@inline load_words(::IQ3_XXSFormat, w, base, j) = (load_u32(w, base + 2 + 8 * j, Val(2)), load_u32(w, base + 6 + 8 * j, Val(2)), load_u32(w, base + 66 + 4 * j, Val(2)))
@inline function group_word(::IQ3_XXSFormat, words, s, wi)
    q0, q1, sg = words
    l, k = divrem(wi, 2)
    g = IQ3XXS_GRID[(((wi < 4 ? q0 : q1) >> (8 * (wi & 3))) & 0xff) + 1]
    return signed_bytes(g, (signs8((sg >> (7 * l)) & 0x7f) >> (4 * k)) & 0x0f)
end
@inline decode_sub(::IQ3_XXSFormat, w, base, j, s) = ((0.5f0 + Float32(load_u32(w, base + 66 + 4 * j, Val(2)) >> 28)) * 0.5f0, 0.0f0)
@inline function load_words(::IQ3_SFormat, w, base, j)
    return (load_u32(w, base + 2 + 8 * j, Val(2)), load_u32(w, base + 6 + 8 * j, Val(2)), UInt32(load_u8(w, base + 66 + j)), load_u32(w, base + 74 + 4 * j, Val(2)))
end
@inline function group_word(::IQ3_SFormat, words, s, wi)
    q0, q1, qh, sg = words
    l, k = divrem(wi, 2)
    g = IQ3S_GRID[((((wi < 4 ? q0 : q1) >> (8 * (wi & 3))) & 0xff) | (((qh >> wi) & 0x01) << 8)) + 1]
    return signed_bytes(g, ((sg >> (8 * l)) >> (4 * k)) & 0x0f)
end
@inline function decode_sub(::IQ3_SFormat, w, base, j, s)
    b = load_u8(w, base + 106 + (j >> 1))
    return Float32(1 + 2 * Int32((b >> (4 * (j & 1))) & 0x0f)), 0.0f0
end

# IQ1_S: per sub-block 4 index bytes at `2 + 4j` and a 16-bit word at `34 + 2j`: 3 high index
# bits per group at bits `3l`, the 3-bit scale `s` at bit 12 (`2s + 1`) and the shift sign at
# bit 15. IQ1_M: 4 index bytes at `4j`, two bytes at `32 + 2j` each holding two groups' 3 high
# index bits and shift sign (bits 0–3, 4–7), and the four 16-bit scale words at 48: group pair
# `s` of sub-block `j`'s 3-bit scale at bits `6 (j % 2) + 3s` of word `j ÷ 2`, and the f16
# block scale assembled from the words' top nibbles.
@inline load_words(::IQ1_SFormat, w, base, j) = (load_u32(w, base + 2 + 4 * j, Val(2)), UInt32(load_u16(w, base + 34 + 2 * j, Val(2))))
@inline function group_word(::IQ1_SFormat, words, s, wi)
    idx, qh = words
    l, k = divrem(wi, 2)
    g = IQ1S_GRID[(((idx >> (8 * l)) & 0xff) | (((qh >> (3 * l)) & 0x07) << 8)) + 1]
    return delta_bytes(grid_half(g, k), !iszero(qh & 0x8000))
end
@inline decode_sub(::IQ1_SFormat, w, base, j, s) = (Float32(2 * ((load_u16(w, base + 34 + 2 * j, Val(2)) >> 12) & 0x07) + 1), 0.0f0)
@inline function superscale(::IQ1_MFormat, w, base)
    checkbounds(w, base + 56)
    sc = ntuple(i -> load_u16(w, base + 46 + 2i, Val(2)), Val(4))
    return f16((sc[1] >> 12) | ((sc[2] >> 8) & 0x00f0) | ((sc[3] >> 4) & 0x0f00) | (sc[4] & 0xf000)), 0.0f0
end
@inline load_words(::IQ1_MFormat, w, base, j) = (load_u32(w, base + 4 * j, Val(4)), UInt32(load_u16(w, base + 32 + 2 * j, Val(2))))
@inline function group_word(::IQ1_MFormat, words, s, wi)
    idx, qh = words
    l = 2 * s + (wi >> 1)
    k = wi & 1
    h = (qh >> (8 * (l >> 1) + 4 * (l & 1))) & 0x0f
    g = IQ1S_GRID[(((idx >> (8 * l)) & 0xff) | ((h & 0x07) << 8)) + 1]
    return delta_bytes(grid_half(g, k), !iszero(h & 0x08))
end
@inline function decode_sub(::IQ1_MFormat, w, base, j, s)
    sc = load_u16(w, base + 48 + 2 * (j >> 1), Val(2))
    return Float32(2 * ((sc >> (6 * (j & 1) + 3 * s)) & 0x07) + 1), 0.0f0
end

# FQ4_G256: `d` and `o` (f16), then 128 code bytes, byte `i` holding value `2i` in its low
# nibble and `2i + 1` in its high one. A chunk is 64 values, 32 code bytes at `4 + 32j`, read
# as 8 words (132-byte blocks keep 4-byte alignment) and taken as one sub-group of 16 words of
# 4 values: word `wi` is code bytes `2wi`, `2wi + 1`, their 4 nibbles spread to one byte each
# in value order.
@inline superscale(::FQ4_G256Format, w, base) = (checked_f16(w, base, 0), checked_f16(w, base, 2))
@inline chunk_xoffset(::FQ4_G256Format, j) = 64 * j
@inline load_words(::FQ4_G256Format, w, base, j) = ntuple(i -> load_u32(w, base + 4 + 32 * j + 4 * (i - 1), Val(4)), Val(8))
@inline function group_word(::FQ4_G256Format, words, s, wi)
    u = (words[(wi >> 1) + 1] >> (16 * (wi & 1))) & 0x0000ffff
    u = (u | (u << 8)) & 0x00ff00ff
    return (u | (u << 4)) & 0x0f0f0f0f
end
@inline decode_sub(::FQ4_G256Format, w, base, j, s) = (1.0f0, 0.0f0)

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
                xv = xload(xp, xoff0 + wi * epw + b + 1)
                # `dmin` changes the value only under `ScaledOffset` (see `elem_value`).
                dot = accum(rule, dot, elem_value(rule, qraw, dmin), xv)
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

# The activations a dot product reads: a device array (through a raw pointer) or an `ActivationTile`
# a kernel has staged in workgroup memory. `xload(xp, i)` is the 1-based `i`th value.
@inline act_pointer(x) = reinterpret(Core.LLVMPtr{Float32, 1}, pointer(x))
# With its natural alignment: a `Core.LLVMPtr` load is 1-byte aligned unless told otherwise, which NVPTX splits
# into four byte loads.
@inline xload(xp::Core.LLVMPtr{Float32, 1}, i) = unsafe_load(xp, i, Val(4))

"""
    ActivationTile(buf)

A matvec's activations held in the workgroup memory `buf` that the launching kernel filled, read
by `row_dots` in place of a device vector.
"""
struct ActivationTile{B}
    buf::B
end
@inline act_pointer(t::ActivationTile) = t
@inline xload(t::ActivationTile, i) = t.buf[i]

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
read row `M - 1`'s weights; their results are not meaningful. Row `i` is `r0 + (i - 1) * rstride`.
"""
@inline function row_dots(fmt::AbstractQuantFormat, w, x, e, r0, ::Val{R}, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps, rstride = 1) where {R}
    xp = act_pointer(x)
    rule = value_rule(fmt)
    rows = ntuple(i -> min(r0 + (i - 1) * rstride, M - 1), Val(R))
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
@inline function row_dots(fmt::AbstractQuantFormat, w, x, e, r0, ::Val{R}, M, NSB, XSTRIDE, slot, plane, Lphys, L, ::Val{NR}, ::Val{PF} = Val(true), rstride = 1) where {R, NR, PF}
    NR > FETCH_ALL_MAX && return (PF ? row_dots : row_dots_each)(fmt, w, x, e, r0, Val(R), M, NSB, XSTRIDE, slot, plane, Lphys, L, NR, rstride)
    chunks = fetch_chunks(fmt, w, e, r0, Val(R), M, NSB, XSTRIDE, slot, plane, Lphys, L, Val(NR), rstride)
    return dot_chunks(fmt, chunks, x, plane, Lphys, L, Val(R))
end

# The weights of the `NR <= FETCH_ALL_MAX` chunks of a lane for `R` rows, and `dot_chunks` of them with the
# activations `x`: `row_dots` in two steps, so that a kernel can issue the weight loads before it has the activations.
@inline function fetch_chunks(fmt::AbstractQuantFormat, w, e, r0, ::Val{R}, M, NSB, XSTRIDE, slot, plane, Lphys, L, ::Val{NR}, rstride = 1) where {R, NR}
    rows = ntuple(i -> min(r0 + (i - 1) * rstride, M - 1), Val(R))
    return ntuple(Val(NR)) do k
        lane = min(plane + (k - 1) * Lphys, L - 1)
        j, xb = chunk_at(fmt, e, r0, M, NSB, XSTRIDE, slot, lane)[2:3]
        (xb, map(r -> chunk_fetch(fmt, w, chunk_at(fmt, e, r, M, NSB, XSTRIDE, slot, lane)[1], j), rows))
    end
end
@inline dot_chunks(fmt::AbstractQuantFormat, chunks, x, plane, Lphys, L, ::Val{R}) where {R} =
    accumulate_chunks(fmt, value_rule(fmt), ntuple(_ -> 0.0f0, Val(R)), chunks, act_pointer(x), plane, Lphys, L, 0)
# `row_dots` with each chunk fetched only when it is multiplied, so a lane holds one chunk
# per row; the results are the same.
@inline function row_dots_each(fmt::AbstractQuantFormat, w, x, e, r0, ::Val{R}, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps, rstride = 1) where {R}
    xp = act_pointer(x)
    rule = value_rule(fmt)
    rows = ntuple(i -> min(r0 + (i - 1) * rstride, M - 1), Val(R))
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
