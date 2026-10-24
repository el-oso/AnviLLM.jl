# AnviLLM.jl — Quantization formats as data: a scoping proposal

Status: §7's Phase 0, Phase 1 and Phase 2 are implemented for every ggml weight format,
including the class D codebook formats and TQ1_0 that §6 below scoped out: they fit the
first descriptor kind after all, by having `group_word` do the grid lookup and apply the
signs so that each word holds 4 signed bytes (`DESIGN.md` §6.0 has the outcome and the
log references). Everything else below is as originally proposed and reflects the working
tree on 2026-10-11, before Phase 0/1 landed; ggml facts were read from the llama.cpp
checkout at `../llama.cpp` (paths below are relative to `../llama.cpp/ggml/src/`).
Performance figures quoted from `DESIGN.md` carry their log names there.

## 1. The gap

AnviLLM specializes kernels per *shape* from a model's GGUF metadata: `K`, `M`, `xstride`,
lane tiling and workgroup size travel as `Val` type parameters and the compiler emits one
kernel per shape (`DESIGN.md` §1, §3.8). The *quantization format* axis is handled the
opposite way. `src/quant/q4k.jl` and `src/quant/q6k.jl` are two complete, hand-written
kernels, each with its own bit-unpacking arithmetic, its own `@kernel` bodies (plain,
routing-weight-fused, and for Q4_K a gate+up fused variant), its own launch wrappers and
its own workgroup size. The parts that are already shared live in `src/quant/common.jl`:
the lane tiling (`tiling`), the cross-lane reduction (`tree_reduce!` and its AMDGPU
override), the cross-expert combine kernel, and the host-side argument checks.

Adding Q5_K today means a third copy of all of it. Ornith already mixes Q4_K and Q6_K
within one tensor family (`ffn_down_exps`, `DESIGN.md` §1), and two of the ten local GGUF
files are unusable because they are Q4_0 (`DESIGN.md` §3.8). The question this document
scopes is whether the format axis can be made declarative — a per-format description
consumed by one generic kernel body — and, separately, whether a kernel produced that way
can be *fast*, not only correct.

## 2. What exists today, format by format

The two kernels share a structure and differ in exactly the places a descriptor would
have to cover:

| | Q4_K (`q4k.jl`) | Q6_K (`q6k.jl`) |
|---|---|---|
| weight buffer eltype | `UInt32` (144-byte block, 36 words) | `UInt8` (210-byte block; not word-aligned) |
| logical chunks per superblock | 4 (`L = 4·NSB`); a chunk is 64 elements, two 32-element sub-blocks | 16 (`L = 16·NSB`); a chunk is 4 positions × 4 output groups = 16 elements |
| weight loads per chunk | two 16-byte vector loads (`unsafe_load(..., Val(16))`) | three 32-bit loads declared 2-byte aligned |
| activation loads per chunk | 16 × 16-byte vectors | 4 × 16-byte vectors |
| scale decode | `scale_min(s0, s1, s2, jj)`: two 6-bit pairs per chunk, branch-free select | four `Int8` scales per chunk |
| value rule | `d·sc·q − dmin·m`, with the min term applied as `m·Σx` per sub-block | `d·sc·(q − 32)`, offset applied per element |
| bounds-checked trap load | header word `w[base+1]` | last two bytes `w[d_base+1:2]` |
| workgroup size | 64 (`Q4K_GROUPSIZE`, measured) | 256 |

Everything below the `row_dot` function — the `@kernel` wrapper that maps `(group, local)`
indices to `(row, slot, plane)`, the reduction, the `y` store, the routed-store variant and
the launch wrapper — is the same code twice with the constants above substituted. Of the
~390 lines in the two files, the format-specific arithmetic is `q4k_row_dot` (~40 lines),
`q4k_row_dot2` (its two-matrix twin), `scale_min`, and `q6k_row_dot` (~50 lines). The
`AbstractQuantFormat` contract (`src/contracts.jl`) already presents the format as a
singleton that the rest of the package dispatches on; `load_expert_weights`
(`src/gguf_bridge.jl`) branches on the GGUF dtype symbol to pick the buffer eltype.

The test oracle (`test/refcpu_setup.jl`) is a scalar transcription of ggml's
`dequantize_row_q4_K` / `dequantize_row_q6_K`, one function per format. It is the second
place a new format has to be written by hand.

## 3. Survey: how diverse is ggml's format vocabulary really?

Sources: block structs in `ggml-common.h` lines 180–460; reference dequantizers in
`ggml-quants.c` (`dequantize_row_q4_0` 459, `q5_0` 500, `q8_0` 553, `q2_K` 961, `q3_K`
1305, `q4_K` 1529, `q5_K` 1731, `q6_K` 1939, `iq2_xxs` 2488, `iq4_nl` 2725, `iq4_xs` 2743;
`get_scale_min_k4` 880). GGUFForge's `types.jl` lists the same block sizes and byte sizes
(`_GGML_BLCK_SIZE`, `_GGML_TYPE_SIZE`) and nothing else about any quantized type.

### 3.1 Per-format layout facts

Element index `e` runs over one block. Byte offsets are from the start of the block.
"n, h, l" style decompositions are the index arithmetic the reference dequantizer uses.

| format | elems | bytes | fields (offset: name) | super-scale | sub-block | sub-scale / min encoding | where element `e`'s bits are | value rule |
|---|---|---|---|---|---|---|---|---|
| Q4_0 | 32 | 18 | 0: d f16; 2: qs[16] | d | 32 | none | nibble: byte `qs[e%16]`, bit `4·(e÷16)` | `d·(q − 8)` |
| Q4_1 | 32 | 20 | d, m f16; qs[16] | d, m | 32 | none | as Q4_0 | `d·q + m` |
| Q5_0 | 32 | 22 | 0: d; 2: qh[4]; 6: qs[16] | d | 32 | none | nibble as Q4_0; bit 4 = bit `e` of the 32-bit `qh` word | `d·(q − 16)` |
| Q5_1 | 32 | 24 | d, m; qh; qs | d, m | 32 | none | as Q5_0 | `d·q + m` |
| Q8_0 | 32 | 34 | 0: d; 2: qs[32] i8 | d | 32 | none | signed byte `qs[e]` | `d·q` |
| Q2_K | 256 | 84 | 0: scales[16]; 16: qs[64]; 80: d, dmin | d, dmin | 16 | per 16: `sc = b & 0xF`, `m = b >> 4` (one byte) | 2 bits: byte `qs[32n + 16h + l]`, bit `2j`, with `e = 128n + 32j + 16h + l` | `d·sc·q − dmin·m` |
| Q3_K | 256 | 110 | 0: hmask[32]; 32: qs[64]; 96: scales[12]; 108: d | d | 16 | 6-bit, split 4+2 across the 12 bytes (`ggml-quants.c:1324`), minus 32 | 2 bits as Q2_K; bit 2 = bit `4n + j` of `hmask[16h + l]`, *inverted sense*: `q = lo2 − (hbit ? 0 : 4)` | `d·(sc − 32)·q` |
| Q4_K | 256 | 144 | 0: d, dmin; 4: scales[12]; 16: qs[128] | d, dmin | 32 | 6-bit sc and 6-bit m, `get_scale_min_k4` 12-byte packing | nibble: byte `qs[32n + l]`, bit `4h`, with `e = 64n + 32h + l` | `d·sc·q − dmin·m` |
| Q5_K | 256 | 176 | 0: d, dmin; 4: scales[12]; 16: qh[32]; 48: qs[128] | d, dmin | 32 | as Q4_K | nibble as Q4_K; bit 4 = bit `2n + h` of `qh[l]` | `d·sc·q − dmin·m` |
| Q6_K | 256 | 210 | 0: ql[128]; 128: qh[64]; 192: scales[16] i8; 208: d | d | 16 | plain `Int8` | nibble: byte `ql[64n + 32(g&1) + l]`, bit `4(g>>1)`; bits 4–5 = bits `2g, 2g+1` of `qh[32n + l]`, with `e = 128n + 32g + l` | `d·sc·(q − 32)` |
| TQ2_0 | 256 | 66 | 0: qs[64]; 64: d | d | 256 | none | 2 bits: byte `qs[32(e÷128) + e%32]`, bit `2·((e%128)÷32)` | `d·(q − 1)` |
| IQ4_NL | 32 | 18 | 0: d; 2: qs[16] | d | 32 | none | nibble as Q4_0 | `d·LUT16[q]` |
| IQ4_XS | 256 | 136 | 0: d; 2: scales_h u16; 4: scales_l[4]; 8: qs[128] | d | 32 | 6-bit: low nibble from `scales_l`, 2 high bits from `scales_h`, minus 32 | nibble: byte `qs[16·ib + j]`, bit `4·hi`, with `e = 32ib + 16hi + j` | `d·(ls − 32)·LUT16[q]` |
| MXFP4 | 32 | 17 | 0: e u8 (E8M0); 1: qs[16] | `2^(e−127)` | 32 | none | nibble as Q4_0 | `scale·FP4[q]` |
| IQ2_XXS | 256 | 66 | 0: d; 2: qs[32] u16 | d | 32 | 4 bits in the top of each 32-bit sign word: `d·(0.5 + s)/4` | per 8 elements: an 8-bit index into a 256-entry 64-bit grid; 7 sign bits + a parity bit | `db · ±grid[idx][k]` |
| IQ2_XS | 256 | 74 | d; qs[32] u16; scales[8] | d | 16 | nibbles | 9-bit index into a 512-entry grid + 7 sign bits per 8 elements | as above |
| IQ2_S | 256 | 82 | d; qs[64]; qh[8]; scales[8] | d | 16 | nibbles | 8 + 2 index bits (1024-entry grid), separate sign bytes | as above |
| IQ3_XXS | 256 | 98 | d; qs[96] | d | 32 | 4 bits in sign word | 8-bit index per 4 elements (256-entry 32-bit grid) + sign words | as above |
| IQ3_S | 256 | 110 | d; qs[64]; qh[8]; signs[32]; scales[4] | d | 32 | nibbles | 8 + 1 index bits (512-entry grid) | as above |
| IQ1_S | 256 | 50 | d; qs[32]; qh[16] u16 | d | 32 | 3 bits in `qh` | 11-bit index per 8 elements into a 2048-entry grid, plus a ±0.125 delta | `dl·(grid + δ)` |
| IQ1_M | 256 | 56 | qs[32]; qh[16]; scales[8] | f16 assembled from the top nibbles of `scales` | 16 | 3 bits | as IQ1_S | as IQ1_S |
| TQ1_0 | 256 | 54 | qs[48] base-3 packed; qh[4]; d | d | 256 | none | 5 ternary digits per byte (×3 multiply-extract, not a bit field) | `d·(t − 1)` |

Q1_0 and Q2_0 (`ggml-common.h:180–192`) are new sign-bit / 2-bit affine blocks of 128 and
64 elements; they fit the same pattern as Q4_0 and are not discussed further. Q8_K and
Q8_1 are activation-side formats and not weight formats.

### 3.2 Four classes

Grouping by what a kernel actually has to do per element:

- **Class A — legacy affine, one scale per block.** Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, TQ2_0,
  Q1_0, Q2_0. `q` is one fixed-width bit field, possibly assembled from two arrays (`qs`
  plus a high-bit word), then `d·(q − c)` or `d·q + m`. Block is 32 elements (TQ2_0: 256),
  so a 256-wide chunk spans 8 blocks and 8 scales.
- **Class B — K-quant superblocks, affine with packed sub-scales.** Q2_K, Q3_K, Q4_K,
  Q5_K, Q6_K. `q` is a fixed-width field assembled from one or two arrays; the sub-block
  scale (and for Q2_K/Q4_K/Q5_K the sub-block min) is itself a small packed field with a
  per-format packing; value is `d·sc·q − dmin·m` or `d·sc·(q − c)`. The three sub-scale
  packings (one byte nibble-split; 12-byte 4+2 split; 12-byte `get_scale_min_k4`; plain
  `Int8`) are the only genuinely irregular part.
- **Class C — scalar codebook.** IQ4_NL, IQ4_XS, MXFP4 (and NVFP4). Identical to A/B
  except that `q` indexes a 16-entry table instead of being used as a number, and MXFP4's
  super-scale is an E8M0 exponent rather than an f16. This is a one-line difference in the
  value rule: `LUT[q]` in place of `q − c`.
- **Class D — vector codebook with sign bits.** IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
  IQ1_S, IQ1_M. The unit of decoding is a *group* of 4 or 8 elements: an index of 8–11 bits
  selects a 32- or 64-bit entry from a 256–2048-entry grid, a sign word (with a parity bit
  to be reconstructed by `popcount`, for the XXS variants) flips each byte, and the group
  scale sits in the high bits of the sign word. There is no per-element bit field to
  describe; the table *is* the format.
- **Class E — not bit-addressable.** TQ1_0 packs five base-3 digits per byte.

A, B and C share one decoding model: `value(e) = S(sub(e)) · T(gather(e)) + Mn(sub(e))`,
where `gather(e)` concatenates one or two fixed-position bit fields, `T` is identity-minus-
constant or a 16-entry table, `S` and `Mn` are decoded from fixed-position fields of the
block. That is what a declarative descriptor can cover. D and E need different kernel
shapes and are scoped separately in §6.

### 3.3 What the incumbents do about this

Two production engines have already faced the same decision; their choices are evidence
about where the line between "generic" and "hand-written" falls in practice.

- **ggml-vulkan.** `vulkan-shaders/vulkan-shaders-gen.cpp:737` routes every `*_k` type,
  every `iq1_*`/`iq2_*`/`iq3_*` type and `tq2_0` to a dedicated shader
  (`mul_mat_vec_<type>.comp`) and *everything else* — all of class A, IQ4_NL, IQ4_XS,
  MXFP4, NVFP4 — through one generic shader, `mul_mat_vec.comp`, whose inner loop calls a
  per-format `dequantize4(ib, iqs)` / `get_dm(ib)` pair from `dequant_funcs.glsl`. The
  generic shader fixes the schedule (8 elements per thread per iteration for quantized
  types, `K_PER_ITER`) and the format supplies only the per-element decode. The same file
  (`dequant_funcs.glsl:593–741`) *also* contains two-element-at-a-time decoders for
  Q2_K…Q6_K, used by the dequantize-then-matmul path — so a generic-path formulation of
  every K-quant exists in the incumbent, and the dedicated matvec shaders exist because
  that formulation was not fast enough for the decode matvec. Within the dedicated
  shaders the work split is uniform (16 threads per superblock, `tid%16`) but what each
  thread does differs: Q4_K/Q5_K threads cover 4 positions in each of 4 output groups with
  two 32-bit loads and byte-parallel masks (`mul_mat_vec_q4_k.comp:37–65`); Q2_K, Q3_K and
  Q6_K additionally stage the 16 sub-scales of each superblock in shared memory with a
  barrier (`sccache`, `mul_mat_vec_q2_k.comp:8`, `q3_k:8`, `q6_k:9`); Q3_K pre-inverts the
  `hmask` word per thread. Dispatch-side, rows per workgroup are per format family *and*
  per vendor: `rm_stdq` (class A) 1, `rm_kq` (K-quants) 2, `rm_iq` 4, doubled on AMD GCN
  and Intel (`ggml-vulkan.cpp:5190–5206`); two workgroup sizes are compiled per pipeline
  (`DMMV_WG_SIZE_SUBGROUP`, `_LARGE`). Whether to use the integer-dot MMVQ path at all is
  a per-vendor, per-type, per-K rule (`ggml_vk_should_use_mmvq`, `ggml-vulkan.cpp:9434`).
- **ggml-cuda.** `ggml-cuda/mmvq.cu` is one generic matvec template for *all* formats
  including class D. The format supplies a `vec_dot_<type>_q8_1` device function
  (`vecdotq.cuh`) and a per-format constant `VDR_<TYPE>_Q8_1_MMVQ` (how many 32-bit words
  of quants a thread processes per step: 1 for Q2_K/Q3_K/Q6_K, 2 for Q4_K/Q5_K/Q4_0/Q8_0,
  4 for NVFP4). Launch parameters come from a per-architecture table
  (`get_device_table_id`: RDNA2/3/4, GCN, Turing, …) and the MUL_MAT_ID batch cutoffs are a
  per-type, per-architecture table (`mmvq.cu:120–160`).

The pattern in both: the *driver* (indexing, reduction, launch) is generic; the
*per-element decode* is hand-written per format but small (10–40 lines); the *schedule*
(elements per thread, load width, rows per workgroup, shared-memory staging) is a small
set of per-format-family, per-vendor constants that someone chose by measurement. Neither
engine derives the schedule from the layout.

## 4. Proposed architecture: a layout descriptor plus a schedule record

The proposal separates two things that the current kernels fuse, because they have
different owners:

1. **Layout** — pure data, transcribed once from `ggml-common.h` and the reference
   dequantizer, and sufficient for correctness. The compiler specializes on it.
2. **Schedule** — how lanes are laid over a block and how bytes are loaded. Sufficient for
   performance. Derived from the layout by default; overridable per format; the thing a
   human (or a sweep) tunes.

The `AbstractQuantFormat` singleton stays the dispatch key; both records are trait
functions of the singleton so that every call constant-folds at compile time, the same
way `Val(K)` does today.

### 4.1 Layout descriptor

Sketch, as trait methods on the format singleton (a `struct` held as a type parameter
would work equally; trait methods on a singleton are what the package already does for
`block_bytes`):

```julia
# Shape of one block.
block_elems(::Q5KFormat) = 256
block_bytes(::Q5KFormat) = 176            # must equal GGUFForge.ggml_type_size (test)
sub_elems(::Q5KFormat)   = 32             # elements per sub-scale

# Super-scales: (byte offset, decoder). `F16At` reads two bytes as Float16.
superscale(::Q5KFormat)  = (d = F16At(0), dmin = F16At(2))

# Quant bits of element e, low to high: each contribution is (byte, bit, width).
# The tuple is a pure function of e and of compile-time constants, so an unrolled loop
# over a lane's elements sees literal offsets, shifts and masks.
@inline function qbits(::Q5KFormat, e)
    n, r = divrem(e, 64); h, l = divrem(r, 32)
    return (Bits(48 + 32n + l, 4h, 4),      # nibble from qs
            Bits(16 + l, 2n + h, 1))         # fifth bit from qh
end

# Sub-block index of element e, and how its scale and min are decoded.
sub_index(::Q5KFormat, e) = e ÷ 32
subscale(::Q5KFormat)     = ScaleMinK4(4)   # ggml get_scale_min_k4 over scales[12] at 4

# Value rule: how q becomes a weight. Exactly one of these per format.
value_rule(::Q5KFormat)   = AffineMin()     # d·sc·q − dmin·m, min applied as m·Σx
value_rule(::Q6KFormat)   = Offset(32)      # d·sc·(q − 32), applied per element
value_rule(::IQ4XSFormat) = Table(kvalues_iq4nl)
```

Fields the descriptor needs, with the formats that exercise each:

| field | values seen in A/B/C | notes |
|---|---|---|
| `block_elems`, `block_bytes` | 32/256; 17–210 | also drives `check_matvec_args` (`K % block_elems`) and the buffer eltype (`UInt32` when `block_bytes % 4 == 0`, else `UInt8`) |
| `superscale` | `d` f16; `d, dmin` f16; `d, m` f16; E8M0 byte | position and decoder |
| `sub_elems` | 16, 32, or the whole block | |
| `qbits(e)` | 1 or 2 contributions of width 1, 2, 4, 8 | Q3_K's inverted high bit is `Bits(..., invert=true)` or, equivalently, `Offset(4)` applied after `lo2 + 4·hbit` with the bit sense flipped; the descriptor must say which, because they differ in the per-element arithmetic |
| `subscale` | none; `Nibbles` (Q2_K); `Split4p2(12)` (Q3_K, IQ4_XS variant); `ScaleMinK4(12)` (Q4_K/Q5_K); `Int8` (Q6_K); `Int8` with −32 (Q3_K, IQ4_XS) | four decoders cover all of B and C; each is ~5 lines and branch-free |
| `value_rule` | `AffineMin`, `Offset(c)`, `Table(T)`, `Plain` | numerically distinct, see below |

Two things the descriptor must state explicitly rather than let a generator decide:

- **Where the offset is applied.** `d·sc·(q − c)` can be computed per element or as
  `d·sc·(Σ q·x − c·Σx)`. They are algebraically equal and numerically different; the
  current Q6_K kernel does the former, Q4_K's min term does the latter (`m·Σx`), and the
  oracle (`test/refcpu_setup.jl`) does both per element in `Float64`. The descriptor's
  `value_rule` fixes the choice so the test tolerance is a property of the format, not of
  the generator's mood.
- **Which super-scale multiplies which term.** Q2_K/Q4_K/Q5_K use `d` for the scale term
  and `dmin` for the min term; Q4_1/Q5_1 add `m` unscaled. `AffineMin` vs `AffineAdd`.

Consistency gates that fall out for free: `block_bytes(F) == GGUFForge.ggml_type_size(t)`
and `block_elems(F) == GGUFForge.ggml_blck_size(t)` for the mapped type; every byte offset
in `qbits`, `subscale` and `superscale` lies in `0:block_bytes−1`; the union over `e` of
`qbits(F, e)` touches every bit of the quant fields exactly once. These are host-side
tests of the descriptor alone and would catch most transcription errors before any kernel
runs.

### 4.2 Schedule record

```julia
# How one row's work is cut into lanes. All compile-time constants.
struct Schedule
    lanes_per_block::Int     # Q4_K today: 4;  Q6_K today: 16;  Vulkan K-quants: 16
    elems(lane) -> NTuple    # the element indices one lane covers (pure function)
    loads::Tuple             # (byte offset, width, alignment) per lane, relative to block
    scale_staging::Symbol    # :per_lane (today, both) or :shared (Vulkan Q2_K/Q3_K/Q6_K)
    workgroup::Int           # 64 (Q4_K) or 256 (Q6_K) today
end
```

`lanes_per_block` and `elems(lane)` replace today's `L = 4·NSB` / `L = 16·NSB` and the
`divrem(lane, 4)` / `divrem(lane, 16)` index arithmetic. `loads` replaces the hand-placed
`unsafe_load(wp, …, Val(16))` and `Val(2)`-aligned word loads; the generator extracts each
element's bits from the loaded words rather than from memory. A default schedule can be
derived from the layout: 16 lanes per 256-element block, each lane covering the elements
whose bytes form the smallest number of contiguous runs, loads coalesced into the widest
aligned word the block stride permits (`gcd(block_bytes, 16)`: 16 for Q4_K and Q5_K, 2 for
Q6_K and Q3_K, 4 for Q2_K and IQ4_XS). Whether that default is good is exactly what §5
measures.

### 4.3 The generic kernel body

One `row_dot(F, w, x, e, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)` method for
all `F <: AbstractQuantFormat` with a descriptor, replacing `q4k_row_dot` and
`q6k_row_dot`:

```
for each logical chunk this lane owns (as today: plane + rep·Lphys < L):
    block, lane = divrem(chunk, lanes_per_block(F))
    base = ((e·M + r)·NSB + block) · block_bytes(F)
    bounds-checked load of the super-scale bytes          # the expert-id trap, as today
    words = (unsafe_load(base + off, width, align) for (off, width, align) in loads(F))
    for each sub-block s this lane touches:              # unrolled, constant count
        sc, mn = decode(subscale(F), words, s)
        dot = Σ_{e in elems(lane) ∩ sub s}  T(gather(words, qbits(F, e))) · x[e]
        xs  = Σ x[e]                                      # only if value_rule is AffineMin
        acc += combine(value_rule(F), d, dmin, sc, mn, dot, xs)
```

The `@kernel` wrappers (`*_mv_id!`, `*_mv_id_rw!`, `*_mv_id2!`), the launch wrappers and
the contract methods become one parametric set over `F`, with `Val(workgroup(F))` where
`Q4K_GROUPSIZE` / `256` are hard-coded now. The gate+up fusion generalizes to any `F`
with no further work, since it only duplicates the weight side of the loop.

Constant folding: everything in `qbits`, `elems`, `loads` is a pure function of small
integers and singleton traits, which Julia's compiler folds when the loop over elements
is unrolled with a `Val`-carried count (`Base.Cartesian.@nexprs`, as `q4k.jl` already
does). If inspection of the ISA (`bench/remeasure/isa_dump.jl`) shows that it does not —
non-constant shifts, per-byte loads — the fallback is a `@generated` `row_dot` that emits
the unrolled body with literal constants; GPUCompiler compiles generated functions
(KernelAbstractions itself relies on them). Which of the two is needed is a prototype
finding, not a design decision to make now.

### 4.4 What this changes outside the kernels

- `load_expert_weights` picks the buffer eltype from `block_bytes(F) % 4` instead of
  branching on the dtype symbol, and the GGUF-type → singleton map (`DESIGN.md` §6.1, M2)
  becomes a table whose entries are the descriptors; an unmapped type still errors with the
  tensor name.
- `check_matvec_args` takes `block_elems(F)` in place of the literal 256; class A
  formats make `K % 32` the real constraint.
- The oracle can be generated from the same descriptor (a scalar `Float64` loop over `e`
  using `qbits`/`subscale`/`value_rule`), which removes the second hand-written copy —
  *but* then the oracle shares the descriptor with the kernel and no longer checks its
  transcription. `DESIGN.md` §5 already flags that the current oracle shares the scale
  formulas with the kernels. The proposal is to keep a hand-transcribed oracle per format
  (30 lines; it is the cheapest independent check available) and add, as a one-time gate
  per format, the comparison against ggml's own C `dequantize_row_*` through `libggml-base`
  that `DESIGN.md` §5 describes but does not automate.

## 5. The performance question, answered as far as the evidence allows

### 5.1 What this repository's own history says

`DESIGN.md` §3.5 records what it took to bring Q6_K from 35.80 µs to 15.93 µs cold (the
streaming floor is 15.6) and Q4_K from 16.06 to 12.11 (floor 12.2):

| change | kind | effect |
|---|---|---|
| Q6_K: `Int32` offset instead of untyped `32` | decode arithmetic | 35.80 → 23.88 (with the next row) |
| Q6_K: four aligned 128-bit activation loads instead of 16 bounds-checked reads | load plan | (same step) |
| Q6_K: lane covers 4 positions × 4 groups, reads 8 `ql` + 4 `qh` bytes once as three words, byte-parallel masks | **schedule** | 23.88 → 15.93 |
| Q4_K: branch-free `scale_min` select | decode arithmetic | 16.06 → 12.43 |
| Q4_K: 64-thread workgroups | schedule | 12.43 → 12.11 |

Read against §4: the two decode-arithmetic wins are properties a generator gets by
construction if it is written once correctly (typed integer arithmetic; branch-free
select for lane-varying field positions). The 16-bounds-check fix is the generic load
plan. The 1.5× Q6_K step is a *schedule* choice — it changed which elements a lane owns so
that every weight byte is loaded by exactly one lane instead of 2–4 — and the workgroup
size is a schedule constant. The `q6k_stub` isolation (`DESIGN.md` §3.5: same loads, no
arithmetic, 15.68 µs) shows that once the schedule is right the memory traffic alone sits
at the floor, so the remaining risk is arithmetic that the compiler fails to fold.

### 5.2 What the incumbents' structure says

§3.3: neither ggml-vulkan nor ggml-cuda derives the schedule from the layout. Vulkan's
generic shader serves class A and C with one fixed schedule and hand-writes every class B
and D kernel; CUDA's generic driver takes a hand-chosen `VDR` per format and a
per-architecture launch table. Both hand-tune rows-per-workgroup per family per vendor.
That is two independent teams concluding that a generic driver plus small per-format
hand-written pieces plus per-format tuning constants is the workable point.

### 5.3 Verdict

The honest claim this project can make for formats in classes A, B and C is:

> **Automatic and correct from the layout descriptor alone; competitive only once the
> schedule record has been set — by a human or by a measured sweep — and that has been
> measured.**

"Automatic and competitive" is *not* claimable from the descriptor. The evidence in §5.1
is that a schedule derived mechanically can be 1.5× off on a format whose layout is fully
specified, and nothing in a layout says which of several valid lane splits keeps every
byte loaded once *and* keeps VGPRs under the occupancy knee (Q4_K's branch-free select
cost 7 VGPRs, `DESIGN.md` §3.5). What the design *does* buy, and what makes the claim
weaker than the project's shape claim but still useful:

- The per-format human effort shrinks from "a kernel" (two files, ~390 lines, two
  `@kernel` variants, launch wrappers, contract methods) to "a descriptor (~15 lines of
  constants transcribed from `ggml-common.h`), an oracle (~30 lines), and possibly a
  schedule override (~5 constants)". The schedule override is the only part that needs
  measurement to write.
- The schedule space is small and discrete (lanes per block ∈ {4, 8, 16, 32}, element
  assignment ∈ a handful of patterns, workgroup ∈ {64, 128, 256}), compilation of one
  variant costs 0.25–0.45 s (`DESIGN.md` §3.8) and a `cmp.jl`-style timing a few seconds.
  A sweep over ~20 schedules per format is minutes of machine time. Whether a sweep finds
  the hand-tuned point — or whether the good points are reachable in that space at all —
  is unmeasured and is the second question the prototype answers. Until it is measured,
  "automatic" means "the human writes constants, not kernels", not "no human".
- A hand-written `row_dot` override remains available through the same contract (the
  singleton dispatches to it), so a format for which the generator falls short costs no
  more than it costs today.

There are also things this design cannot address and should not be read as addressing:
the 0.8 µs Q4_K gap to Vulkan where Vulkan uses the integer-dot MMVQ algorithm
(`DESIGN.md` §3.6) is a different algorithm (quantize activations to q8_1, integer dot
products), not a schedule; the ~10 µs KA launch cost (§3.1) and the per-launch host
allocation (§3.9) are independent of the format axis.

## 6. Class D (vector codebook) and class E: scoped out of the first version

*Outcome: both classes are implemented within the first descriptor kind (`src/quant/
generic.jl`). A codebook format's chunk is one 32-value sub-block; its `group_word` looks
the group's grid entry up in a tuple constant (`src/quant/iq_grids.jl`) and negates the
bytes whose sign bit is set, byte-parallel, so the word holds 4 signed bytes for the
`Signed8` rule (IQ1_S and IQ1_M encode their -1/0/1 values and shift sign for an
`IQ1Delta` rule); the per-group scale comes through `decode_sub`. TQ1_0's chunk is the 4
values sharing a byte position, extracted by the base-3 multiply. The rest of this section
is the analysis as it stood before.*

Class D formats (`iq1_*`, `iq2_*`, `iq3_*`) need a kernel shape the descriptor in §4.1
does not express:

- a **grid table** of 256–2048 entries × 4 or 8 bytes that every lane indexes with a
  data-dependent index. ggml-vulkan stages it in shared memory once per workgroup
  (`init_iq_shmem`, `types.glsl:918–1856`, invoked at `mul_mat_vec.comp:252` and in each
  `mul_mat_vec_iq*.comp`); ggml-cuda keeps it in constant/global memory. On this card the
  right choice (shared vs. constant vs. register-resident for the 16-entry class C tables)
  is unmeasured.
- a **group decode**: index bits + sign bits + a parity bit reconstructed by `popcount`
  (XXS variants) → 8 signed bytes → 8 products. The unit is the group, not the element, and
  the "unpack" is a load from the table followed by conditional negation.
- **per-group scale packed in the sign word** (XXS) or a separate nibble array.

This is a second descriptor kind (`GroupCodebook{IndexBits, SignBits, Table}`) and a
second generic body, not an extension of the first. It is proposed as an explicit
**non-goal for the first version**, with these reasons: no local model uses these types
(`DESIGN.md` §3.8 lists the ten files' types as Q4_K/Q6_K/Q4_0/F32); the contract seam
means a hand-written IQ kernel can be added later without touching the A/B/C path; and the
value of the first version is settled by §7 before this work would start. Class E (TQ1_0)
is out of scope with no proposed path. MXFP4 (class C) is *in* scope once IQ4_XS is, at
the cost of one super-scale decoder (E8M0); it is the format `gpt-oss` GGUFs ship in, so
it may matter sooner than any class D type.

Also explicitly out of scope: the MMVQ integer-dot algorithm (a different kernel family,
with its own per-format `repack`/`mul_q8_1` pieces in `mul_mat_vecq_funcs.glsl`), the
dequantize-then-matmul prefill path, and Q8_K/Q8_1 activation quantization.

## 7. First prototype and its success criterion

The prototype retrofits the two existing formats, whose hand-tuned numbers and logs
exist, before any new format is attempted. It is split so that each step has a pass/fail
that does not depend on the next.

### Phase 0 — factor the kernel bodies over the singleton (no descriptor)

Make `*_mv_id!`, `*_mv_id_rw!`, `*_mv_id2!`, the launch wrappers and the contract methods
one parametric set over `F`, with `row_dot(F, …)`, `chunks_per_block(F)`, `block_bytes(F)`
and `workgroup(F)` as the only format-specific inputs; `q4k_row_dot` and `q6k_row_dot`
stay as they are. This is code motion. Pass criterion: outputs bit-identical to the
current kernels over whole buffers (`cmp.jl`'s comparison), ISA identical apart from
symbol names (`isa_dump.jl`), `Pkg.test()` green. It is worth doing on its own even if
Phase 1 fails, because it removes the boilerplate half of the per-format cost, and the
gate+up fusion becomes available to Q6_K for free.

### Phase 1 — descriptor-driven `row_dot` for Q4_K and Q6_K

Write the layout descriptors for both, the default schedule derivation, and the generic
`row_dot`; keep the hand-written `row_dot`s under different names for comparison.

Correctness criterion (hard): matches `RefCPU` to the suite's 1e-4 relative tolerance on
every existing test item, and over whole output buffers matches the hand-written kernel to
≤ 2e-7 relative (bit-identical if the summation order is reproduced; `DESIGN.md` §3.1 has
the Q6_K kernels already at 1.6e-7 against their predecessors for an order change). The
expert-id trap check (`trap_check.jl`) passes for every wrapper.

Performance criterion (the actual question), measured with `bench/remeasure/cmp.jl` under
its existing protocol (cold and hot, two passes that agree, median of five):

| kernel | hand-written cold (`DESIGN.md` §3.4) | **pass** | **reportable gap** |
|---|---|---|---|
| Q4_K up/gate (K=2048, M=512) | 12.11 µs | ≤ 12.7 (within 5 %) | any value above, reported with the ISA diff |
| Q4_K down (K=512, M=2048) | 13.91 | ≤ 14.6 | |
| Q4_K gate+up fused | 21.40 | ≤ 22.5 | |
| Q6_K down (K=512, M=2048) | 15.93 | ≤ 16.7 | |

with the schedule first at its *derived default*, then with a per-format override if the
default misses. The report distinguishes the two: "default schedule" numbers measure how
automatic the design is; "overridden schedule" numbers measure whether the design can
reach the hand-tuned point at all. Alongside the timings, the ISA summary
(`isa_summary.log` style: VGPRs, `global_load_*` count, `s_wait` count) of generic vs.
hand-written is the attributed cause of any gap — a load-count mismatch means the schedule
or load plan is wrong; a VGPR or branch-count mismatch means the decode did not fold.

Decision rule, fixed now so it is not rationalized later:

- Both formats pass on the default schedule → the design supports the claim "automatic
  and correct, competitive by default for these two; new formats are expected to need at
  most a schedule override". Proceed to Phase 2.
- Both pass only with an override → claim "automatic and correct; competitive with a
  per-format schedule record". Proceed to Phase 2, and the schedule sweep becomes a
  Phase 2 deliverable.
- Either format fails by more than 5 % with any schedule in the record's space → the
  descriptor is kept for correctness and the hand-written `row_dot` stays the shipped
  path for that format. The report says so, with the number. The design is still useful
  (new formats are correct on day one and the hand-written override is the documented
  path to speed), but the project does not claim performance from it.

Phase 1 touches `q4k.jl` and `q6k.jl`, which a separate performance pass may be editing;
it should start from whatever those files are after that pass lands, with the pass's
numbers as the new baseline.

### Phase 2 — the first new format

Q4_0 first: it is `DESIGN.md`'s M5 candidate, it unlocks the two gemma files on this
machine, and it tests the `block_elems = 32` generalization (`check_matvec_args`, the
8-blocks-per-chunk schedule) that no K-quant exercises. Q5_K second: it is Q4_K plus one
bit from `qh`, and it tests the claim that a sibling format is a 15-line descriptor; its
correctness oracle is a 10-line delta on `ref_dot_q4k`. Whether any local GGUF contains a
Q5_K, Q3_K or Q2_K tensor is not known (the `shape_keys.jl` scan only reported Q4_K/Q6_K
keys); if none does, correctness is gated on a tensor quantized by `llama-quantize` and
checked against `libggml-base`'s `dequantize_row_*`, and the performance reference is the
streaming floor for that format's byte count plus a `GGML_VK_PERF_LOGGER` capture of
whichever model uses it.

Success for a new format: descriptor consistency tests pass; oracle matches
`libggml-base`; kernel matches oracle; cold time within 5 % of its streaming floor *or*
within the Vulkan dispatch time for the same shape, whichever is reported — and the
schedule used (default or override) is stated.

## 8. Summary of the proposal

- Split the format axis into a **layout descriptor** (data transcribed from
  `ggml-common.h`; correctness) and a **schedule record** (lane split, load plan,
  workgroup; performance), both as traits on the existing `AbstractQuantFormat`
  singleton, consumed by one parametric kernel body in place of two hand-written files.
- Scope: classes A, B, C (legacy affine, K-quants, scalar codebook) — 13 of ggml's weight
  formats, including every one the local models use. Class D (vector codebook) and E are
  explicit non-goals for the first version.
- Honest performance stance: correctness is automatic; competitiveness needs a schedule
  that is set per format and measured. The claim is "constants, not kernels", not "no
  human".
- First prototype: Phase 0 (factor bodies over the singleton; bit-identical, ISA-identical
  gate), Phase 1 (descriptor-driven Q4_K and Q6_K; pass = within 5 % of 12.11 / 13.91 /
  21.40 / 15.93 µs cold under `cmp.jl`; gaps reported with ISA attribution; decision rule
  fixed in advance), Phase 2 (Q4_0, then Q5_K).
- Nothing here is implemented; `DESIGN.md` §6 would reference this document once it is
  approved.
