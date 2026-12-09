# Plan: quantized KV cache

Implements `INFERENCE_PLAN.md` item 8(a). The caches hold `Float16` today; llama.cpp offers
`-ctk`/`-ctv` types f32, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 and f8_e4m3, with K and V chosen
separately. The gain is context: Qwen3.8-27B on the R9700 serves 151552 positions (81920 with a
draft head); llama.cpp with `-ctk q8_0 -ctv q4_0` serves 262144.

## Gates

Each type is accepted only when all hold, measured against llama.cpp at the same cache types
on the same model:

1. Perplexity within the spread of the existing `bench/remeasure/ppl.jl` comparison (0.2% on
   Qwen at 8K–128K for `Float16`).
2. Greedy output equal to llama.cpp's for 32 tokens on the prompts of `bench/remeasure`,
   or the first divergence explained by a near-tie in the logits.
3. Decode tokens/s at 8K, 32K, 64K and 128K no lower than `Float16`'s, and prompt tokens/s
   within 5% of it. A type that loses speed is still shipped if the context gain is
   its purpose, but the loss is recorded in `DESIGN.md`.
4. The context `fit_context` reports equals what loads: no over-subscription (a failed
   allocation on this stack does not raise an out-of-memory error).
5. Prefix-reuse snapshots restore bit for bit, as for `Float16`.
6. KL drift against `Float16` (`bench/remeasure/kl.jl`): full-vocabulary per-position KL,
   top-1 agreement, Δlog p and Δlse, two cache types of one loaded model teacher-forced
   in lockstep. The harness self-validates before any type is judged: f16 against f16 must
   give KL exactly 0 and 100% top-1; f16 against f32 must give a small non-zero KL (on
   Qwen4-35B-A3B-Q4_K_M, 230 scored positions of `bench/remeasure/kl_corpus.txt`: mean
   0.0066, median 0.00024, max 0.234, top-1 98.26%). A candidate type's KL against f16
   must not exceed the accepted baseline's on the same corpus; `kl.jl record` writes a
   per-position golden (`test/data/qwen4exp_35b_kl_f16_ref.txt`) and `kl.jl compare`
   diffs goldens to catch drift after kernel changes. Baseline — the shipped sidecar
   combination q8_0/q4_0 on that model and corpus: mean KL 0.0204, median 0.0020, max
   0.393, top-1 96.96%, perplexity 2.7446 against f16's 2.7990.

## What the code does today (read, not yet measured)

- `state_for(::Attention, ...)` (`src/blocks.jl`) allocates `KVCache(k, v, nslots)` from two
  `kv_array`s of one `kv_eltype <: AbstractFloat`; `tune_attention!` keys its timings on
  `eltype(kcache)` and `eltype(vcache)`.
- `attn_heads_kernel!` (`src/ops.jl`) norms, rotates and writes each head's key row, and
  writes the value row, at `((pos % NS) * NKV + kvh) * HD`.
- Cache reads are in four kernel families, each indexing `kcache`/`vcache` as arrays of
  scalars: `attention_head_kernel!`, `attention_chunk_kernel!` and `attention_tokens_kernel!`
  (scalar and strided loads), `attention_mma_kernel!` (`vload8` for K, `tile_load8` for V),
  and `chunk_attention!` (`chunk_scores`, V through `tile_load8`). The transposed V load and
  the `tr` flag require `eltype(vcache) === Float16`.
- `ext/AnviLLMMetalExt.jl` has its own attention kernels reading the same arrays.
- The server sizes memory with `KV_BYTES = 2` in `AnviLLMServer/src/router.jl`
  (`state_layout`); `Engine` calls `load_model(f, DEVICE[]; nctx = ctx)` without `kv_eltype`.
- A `Snapshot` copies sliding-window rings (`KVCache`s with `nslots < nctx`) through
  `saved_state`/`transfer_state!`; full caches are rolled back by position.

## Design decisions to settle first

1. **Storage.** A quantized cache is an array of ggml blocks along the head dimension
   (block of 32 values; `hd` is 128, 256 or 512 in the supported models, all multiples of
   32). A position's head row is then a whole number of blocks and a write never touches a
   neighbor's block. Check: the block layouts of `src/quant/` are the ggml ones and are
   reusable for the cache types.
2. **Types.** `KVCache{K, V}` already carries two array types. The new part is a cache
   *format* object (element type or block format, values per block, bytes per block) in
   place of `kv_eltype`, one for K and one for V, so dispatch picks the quantize and
   dequantize code. `Float16` stays the default and its kernels must not slow down.
3. **Write path.** Quantize inside `attn_heads_kernel!` after norm and rope, one head row per
   workgroup, with the same rounding as ggml's `quantize_row_*`. Open: whether the
   row's reduction width allows a block-wise max in the existing reduction.
4. **Read path.** Each kernel family dequantizes into the registers or tiles it already
   uses, so the arithmetic after the load is unchanged. The V tile path needs a dequantizing
   `tile_load8`; where the transposed load cannot read blocks, the first version dequantizes
   into a `Float16` tile in local memory.
5. **Order of types.** q8_0 for K and V first (nearest to `Float16`, smallest accuracy risk),
   then q4_0 (the pair llama.cpp is quoted with), then q4_1, iq4_nl, q5_0, q5_1, f8_e4m3 (a conversion, no scale), and
   f32/bf16 last because they need no quantizer.
6. **Interfaces.** Server flags `--cache-type-k` and `--cache-type-v` (llama.cpp's
   `-ctk`/`-ctv`), keys in `NAME.anvillm.toml`, a field for the draft head's cache
   (llama.cpp has `--cache-type-k-draft`), and `state_layout` taking bytes per position from
   the format instead of `KV_BYTES`.
7. **Metal.** Ported, including Metal's own kernels: the generic write and decode kernels
   run there, and the extension's tensor-operation attention kernels read block caches
   through `Float16` tiles (status below).

## Work, in order

Marked **CPU** when it needs no GPU and **GPU** when it does.

1. **Reference quantizers (CPU).** Julia `quantize_row`/`dequantize_row` for each cache type,
   compared bit for bit with ggml's C routines through `test/ggml_ref.jl`. Confirm what
   that harness can call.
2. **Format object and memory arithmetic (CPU).** The format type, `kv_array` for it,
   `bytes_per_position`, and `state_layout`/`fit_context` using it; unit tests on the sizing
   against the context numbers quoted above (151552 and 262144 on the R9700 need the real
   free-memory figure, so that check is **GPU**).
3. **Server plumbing (CPU).** The flags, override keys, `Engine` → `load_model` →
   `ModelState` path, `/props` reporting the types, and the load-time error for
   unsupported combinations (llama.cpp requires flash attention for a quantized V cache;
   AnviLLM always has it).
4. **Write kernel (GPU).** Quantize in `attn_heads!`; test the stored blocks against the
   reference quantizer on fixed inputs.
5. **Read kernels (GPU).** One family at a time, each tested against the `Float16` kernel
   fed the dequantized cache: decode (`attention!`), then `chunk_attention!`, then the mma
   path and its tuning key. The result must equal attention over the dequantized values
   to rounding.
6. **Model-level checks (GPU).** Float64 reference with a dequantizing cache, greedy
   tokens and perplexity against llama.cpp (gates 1 and 2), snapshot round trip (gate 5).
7. **Speed and context (GPU).** Decode and prompt tokens/s at depth, tuning, and the context
   gained (gates 3 and 4). Record results in `DESIGN.md`.
8. **Draft head and speculation.** The head's cache takes its own type; check `rollback!`
   and the per-position trail with a quantized cache.

Steps 1 and 2 are done: `src/kvcache.jl` (`quantize_kv_row!`, `dequantize_kv_row!`,
`kv_row_bytes` for Q8_0, Q4_0, Q4_1, Q5_0 and Q5_1, equal to ggml's CPU routines byte for
byte on the rows of `test/kvcache_tests.jl`) and `cache_k`/`cache_v` in the router's
`state_layout` and `memory_layout`. IQ4_NL follows llama.cpp's GPU cache copy (CUDA/HIP and
Vulkan agree), not ggml's CPU quantizer for that format; with no host routine to compare
against, its codes and scale are checked against a nearest search and a least-squares fit.

The oracle is ggml's CPU code; llama.cpp's Vulkan cache copy (`copy_to_quant.comp`) runs the
same algorithm, but GLSL leaves `round` ties, division precision and contraction to the
implementation, so its blocks can differ from these at rounding boundaries. Gate 2's
near-tie clause covers that.

Step 4's write is in `attn_heads!`: a `BlockRows` cache (a format and its bytes) is
written from the normed, rotated head in local memory, one block per thread, by the same
block functions as the host reference; a block holding a non-finite value gets a NaN scale.
On the R9700 and on KernelAbstractions' CPU backend its bytes equal `quantize_kv_row!` of
the values a `Float32` cache receives, for every format. The `Float16` path's decode speed
is unchanged by it: `bench/remeasure/decode.jl Float16 separate qwenpi`, three runs each
before and after, interleaved, gave 33.25–33.27 tokens/s at positions 12–75 before and
31.89, 33.20 and 33.25 after (the low run unexplained), and 32.98–33.05 at 1000–1031 both
before and after.

Step 5's decode reads are in `attention!`'s head, chunk and tokens kernels: each cached value
of a `BlockRows` cache is read by `cache_value` (`block_value` of its block, the same code
`dequantize_kv_row!` runs); over several chunks a block cache takes the mma path (below).
The result equals Float64 attention over the dequantized values to a relative 1e-5 for every
format, on the R9700 and on the CPU
backend (where attention of several tokens fails for any cache: the per-token `view`s are
not `DenseVector`s). For the `Float16` decode, 18 interleaved runs of
`decode.jl Float16 separate qwenpi` gave 32.85–32.99 tokens/s at 1000–1031 before and
32.88–33.01 after, except one run at 32.52. At 12–75, 9 runs before gave 33.09–33.26 and 7 of 9 after
33.16–33.26, but 2 after gave 29.28 and 29.4; the step-4 runs had one such run after
(31.89) and none before. Not yet explained.

`chunk_attention!` (prefill) reads `BlockRows` caches too: keys through `cache_load8`, which
decodes 8 values of one block with its scale fields read once, and values through the
staged tile load (`tile_load8` takes only `Float16`). It equals `attention!` over the same
caches within 3e-5 for every format on the R9700, at head sizes 256 and 512. A block's
bytes are bounds-checked once per read, not byte by byte. At Qwen3.8-27B's shape (head size
256, 24 query and 4 key/value heads), 512 tokens at position 130000, median of 10 on the
R9700: 86.5 ms for f16, 147.9 for f32 (the staged value load without decoding), 177.2 for
q8_0, 664.3 for q4_0, 589.5 for q4_1 and 780.1 for q5_1; the first call (compile plus one
run) takes 2.0, 1.9, 4.1, 4.9, 5.2 and 6.7 s. With a check per byte read the q8_0 kernel
was 347 KB of code (15 KB for f16, 74 KB now) and took 548 ms, q4_0 1039. The 4-bit formats'
time is not yet explained: their codes are still read byte by byte, while q8_0's loads
merge.

On Metal (Apple M6) the block-cache write in `attn_heads!` and the generic decode kernels
run unchanged, and the extension's own kernels read `BlockRows` caches:
`attention_tensor_kernel!` (`attention_partials!`, several tokens) and
`attention_flash_kernel!` (`attention_direct!`, more than `COLS_MAX` tokens) dequantize each
chunk `KV_TILE ÷ hd` positions at a time into a `Float16` threadgroup tile, which the same
tensor operations then read; `chunk_attention!` and the mma path need `mma_tile`, which
Metal lacks. The tiles round the values to `Float16`, so these kernels are tested against
Float64 attention over the dequantized values rounded to `Float16`: within 2.8e-6 of the
largest output for every format and for Q8_0 keys with Q4_0 values, at head sizes 128 and
256 (rtol 1e-5 in `test/kvcache_tests.jl`); against the unrounded values the error is
5e-4 to 1.4e-3 for Q8_0. On Ornith-1.5-9B with `Float16` caches, six interleaved processes
before (9ca7fff) and after, three timed runs each, gave the same speeds within the run-to-run
spread: prompt of 512 in one chunk 821–840 tokens/s before and 833–840 after; of 4096 in
chunks of 512, 706–783 and 728–776; of 512 in chunks of 8, 83–95 and 76–93; decode of 128
from position 16, 21.5–27.7 and 23.6–27.7 (the spread unexplained; it is as wide before as
after). With block caches, through `cache_k`/`cache_v` (`speedc.jl` with the formats passed to
`load_model` and `ModelState`), two processes each interleaved with `Float16`: the prompt of
512 in one chunk takes 759–764 tokens/s for Q8_0 and 758–762 for Q4_0 (833–839 `Float16`), of
4096 in chunks of 512 447–450 and 439–441 (773–782); decode from position 16 is 26.9–27.5 and
26.8–27.3 (27.5–28.0). In `attention_flash_kernel!` alone (512 tokens ending at 4096
positions, Ornith-1.5-9B's shape) a `Float16` cache takes 13 ms and Q8_0 152 ms. Of the
staged path, the tensor operations on 8-position tiles with the staging left out take 58 ms
and the staging with the operations left out 61 ms; tiles of 16 or 4 positions are slower
(159 and 223 ms). Each threadgroup takes 2 tokens and stages every position they attend, so
the cache is decoded once per pair of tokens.

`ModelState`, `load_model`, `DraftState` and `Engine` take the caches' formats as
`cache_k` and `cache_v` (`F16Format()` by default, `F32Format()`, or a block format, K and V
independent) in place of `kv_eltype`; the server's `--cache-type-k`/`--cache-type-v` reach
them, and only `bf16` is refused before loading. On the R9700 the synthetic models of every
recipe decode with (f16, f16), (q8_0, q4_0) and (f32, q5_1) caches, and a snapshot of
Qwen3.8-27B-pi and of gemma4-v2-Q6_K with q8_0 keys and q4_0 values restores bit for bit
(gate 5), the restored prompt's logits equal to a fresh prefill's. The generic kernel for
`attention!` of several tokens takes at most 16 query rows per workgroup for block caches
(Metal's compiler does not finish the kernel for Q5_1 at 32).

Gates 1 and 2 on Qwen3.8-27B-pi (R9700) with q8_0 keys and q4_0 values. Perplexity by
`bench/remeasure/ppl.jl` (`CACHE=q8_0,q4_0`) on the first 620,000 bytes of Julia 1.13.3's
`base/*.jl` concatenated in sorted order (198,013 tokens, identical to llama.cpp's): 2.1652,
1.9785, 1.9242 and 2.2214 at 8K, 32K, 64K and 128K, against 2.1639, 1.9772, 1.9231 and
2.2193 with f16 caches (at most +0.09%); llama-perplexity Vulkan at 8K gives 2.1695 with
q8_0/q4_0 and 2.1661 with f16. Greedy tokens (`bench/remeasure/greedy.jl` against
`greedy_llamacpp.cpp`, llama.cpp Vulkan with flash attention, 32 tokens of
`activation_prompt.txt`, `layer_prompt.txt` and `muse_prompt.txt`): equal to llama.cpp's
for all three prompts with q8_0/q8_0, q8_0/q4_0 and q4_0/q4_0 caches; with f16 caches one
prompt diverges at token 11, where both engines' top two logits are within 0.07. The same
perplexity runs took 92.6, 281, 468 and 1684 s with block caches against 51.5, 87, 99 and
242 s with f16 (the 8K figure includes compiling; measured at a7f5261, before cache reads were
checked once per block): `chunk_attention!` over block caches is the slow part (its times above).

`bench/remeasure/needle.sh` through the server with `--cache-type-k q8_0 --cache-type-v q4_0`
(Qwen3.8-27B-pi, context 139264, the same `base/*.jl` text as filler): 12 of 12 passphrases
retrieved at 7.8K, 32K, 66K and 121K prompt tokens and 10, 50 and 90% depth, the 121K
prompts in 598 s each; `/props` reports the two types.

The other block formats, the same type for keys and values, on Qwen3.8-27B-pi at 8K (four
chunks), AnviLLM against llama-perplexity Vulkan: q4_1 2.1677 / 2.1703, q5_0 2.1651 /
2.1690, q5_1 2.1653 / 2.1674, iq4_nl 2.1672 / 2.1680. Greedy tokens on the three prompts:
equal for q5_1; for q4_1, q5_0 and iq4_nl one prompt diverges at token 11, the position
where f16 caches leave the top two logits within 0.07: AnviLLM gives token 2086 there with
every cache type, llama.cpp 2086 or 4602 depending on the type.

Gemma-4-31B (gemma-4-31B-it-qat-UD-Q4_K_XL), the same text (209,920 tokens, identical to
llama.cpp's with `--no-escape`), at 8K: AnviLLM 13.037 (f32), 13.031 (f16), 12.985
(q8_0/q8_0) and 12.824 (q8_0/q4_0); llama-perplexity Vulkan 12.767 (f16), 12.841
(q8_0/q8_0) and 12.864 (q8_0/q4_0); at 32K AnviLLM 8.596 (f16) and 8.282 (q8_0/q4_0). The
f16 gap to llama.cpp (+2.1%) is within the 0.1–2.5% measured before on Gemma, and f32 shows
it is not the f16 rounding. Not explained: AnviLLM's perplexity falls as the value cache
gets coarser (−0.35% for q8_0, −1.6% for q4_0 values at 8K, −3.7% at 32K), llama.cpp's
rises. Greedy tokens on the three prompts: with f16 caches one prompt diverges at token 20
(top-two gaps 0.14 and 0.21); with block caches every first divergence is at a position
where one engine's top two logits are within 0.25 (most within 0.05).

Gate 4 on Qwen3.8-27B-pi without a draft head (`bench/remeasure/fit_probe.jl`, context
`auto`): f16 caches fit 176128 positions (states 12.2 GiB; 28.17 GiB of 31.86 in use at
the peak, 3.7 s evicted); q8_0/q4_0 caches 262144, the model's trained context and
llama.cpp's with the same types (states 8.2 GiB; 24.16 GiB in use at the peak, 0.44 s
evicted), and a passphrase is retrieved at 10, 50 and 90% of 32K and 189K tokens, the 189K
prompts in 1309 s each.

Decode (`bench/remeasure/decode.jl`, Qwen3.8-27B-pi, separate launches, two interleaved runs
each): f16 33.17–33.3 tokens/s at positions 12–75 and 33.01–33.1 at 1000–1031; q8_0 33.07
and 32.22; q8_0/q4_0 32.71–32.88 and 32.21–32.3; q4_0 32.76–32.8 and 32.15–32.22. The block
caches decode 1–3% slower at these positions (before the mma path took them; at depth below).

The mma decode path takes block caches (keys through `cache_load8`, values through the
staged tile load), and `tune_attention!` keys its choice on the formats (`cache_kind`), so
the rest of step 5 is done. Gate 3 (`bench/remeasure/longctx.jl`, Qwen3.8-27B-pi, q8_0 keys
and q4_0 values against f16): decode 32.0 / 29.3 / 26.4 / 22.1 tokens/s at 8K / 32K / 64K /
128K against 32.3 / 29.8 / 27.1 / 22.7, within 3%; prompt 983 / 750 / 565 / 377 against
1046 / 914 / 782 / 610, 6–38% slower. The prompt loss is recorded in DESIGN.md (3.20), as
gate 3 asks for a type whose purpose is the context it gains.

Steps 1–3 can be built and tested while the GPU is busy. Steps 4–8 need the device and must
run through `gpu_safe.sh`, one model at a time.

## FP8 cache (`f8_e4m3`)

llama.cpp v1.0 offers one FP8 cache type, `f8_e4m3` (`GGML_TYPE_F8_E4M3`; no E5M2), for K and
V. It is OCP E4M3 (bias 7, largest finite value 448, NaN at 0x7F and 0xFF), one byte per
value with no scale. `ggml_fp32_to_f8_e4m3` rounds to nearest, ties to even, saturates
magnitudes of 448 and more and infinities to ±448 (0x7E) and stores a NaN as 0x7F. The CPU
and the HIP device conversions are this algorithm in software (CUDA uses `__nv_cvt_float_to_fp8`
with saturation). Its flash attention exists in the CUDA/HIP backend
only, and the HIP build of llama.cpp at `~/Documents/claude/llama.cpp-v1` compiles it for K and V both
`f8_e4m3` (`GGML_CUDA_FA_QUANTS`). Vulkan v1.0 does not accept the type: its flash attention does not
list it as a cache type and `SET_ROWS` into it is missing; `llama-bench` and
`llama-perplexity` abort (`pre-allocated tensor (cache_k_l3 (view)) in a buffer (Vulkan0) that cannot run the
operation (SET_ROWS)`).

`F8E4M3Format` is a `KVBlockFormat` of 32 values in 32 bytes with no fields, so the write in
`attn_heads!`, the decode, chunk and mma reads and the snapshot copies are those of the other
block formats. `f8_e4m3_encode` and `f8_e4m3_decode` equal ggml's `quantize_row_f8_e4m3_ref`
and `dequantize_row_f8_e4m3` bit for bit on all 256 byte values, on every Float16 value, on a
million random Float32 bit patterns and on every rounding tie and its neighbors
(`test/kvcache_tests.jl`; a NaN input stores 0x7F as ggml does, and the host row functions
still refuse a non-finite value). gfx1201 has `v_cvt_pk_f32_fp8` and `v_cvt_f32_fp8`
(`llvm.amdgcn.cvt.pk.f32.fp8`), which decode all 256 bytes as ggml does apart from the
payload of a NaN (gfx942's decode FNUZ and gfx11 and gfx90a lack them, so the extension defines
the methods using them only on gfx12); it uses them where the decode reads the cache array or a key
row's bytes. Its `v_cvt_pk_fp8_f32` encodes like ggml up to 464 but gives NaN (0x7F) above it and for
infinities, where ggml saturates, so the write keeps the integer encoder. The one-token
attention kernel over `f8_e4m3` caches (Qwen3.8-27B's 24 heads of 256 over 4 key/value
heads, position 4000) took 585 µs with the key row decoded in software (and the value reads
using the hardware instructions) and 566 µs with both in software, against 74 µs with both
in hardware: the software decode of a key row needs more registers than the device has (1746
spilled).

Perplexity, `bench/remeasure/ppl.jl` and llama.cpp v1.0 `llama-perplexity` (HIP build,
`-fa on`), 4 chunks of 8192 tokens of the first 620,000 bytes of Julia 1.13.4's `base/*.jl`
in sorted order (197,920 tokens by AnviLLM's tokenizer; llama-perplexity tokenizes the text
itself and its token count was not compared; the f16 perplexities agree to 0.01% on Qwen and
to 0.06–0.2% on Ornith); K and V of one type:

| model | cache | AnviLLM | llama.cpp HIP |
|:--|:--|--:|--:|
| Qwen3.8-27B-pi | f16 | 2.36463 | 2.3648 (Vulkan 2.3643) |
| | f8_e4m3 | 2.36521 | 2.3657, 2.3653 (two runs) |
| | q8_0 | 2.36446 | 2.3649 |
| Ornith-1.5-35B | f16 | 2.58651 | 2.5920 (Vulkan 2.5881) |
| | f8_e4m3 | 2.58645 | 2.5870 |
| | q8_0 | 2.58450 | 2.5899 |

The standard error of each is 0.034 (Qwen) and 0.040 (Ornith); llama.cpp's HIP and Vulkan
f16 differ by 0.02% and 0.15%.

Speed (`bench/remeasure/cache_speed.jl`, Qwen3.8-27B-pi and Ornith-1.5-35B, median of 5 runs
in one process each, `ModelState` with chunk 512; decode of 64 tokens after the 13-token test
prompt (positions 12–75) and of 32 after 4000 prompt tokens; `prefill!` of 512 and of 2048
tokens), K and V of one type, tokens/s:

| model | cache | decode 12–75 | decode 4000 | pp512 | pp2048 |
|:--|:--|--:|--:|--:|--:|
| Qwen | f16 (master) | 33.23, 33.11 | 32.74, 32.67 | 1127, 1101 | 1147, 1136 |
| | f16 (this branch) | 33.21, 33.14 | 32.77, 32.64 | 1162, 1101 | 1149, 1135 |
| | f8_e4m3 | 33.14 | 32.52 | 1152 | 1141 |
| | q8_0 | 33.09 | 32.72 | 1101 | 1137 |
| | q4_0 | 32.99 | 32.77 | 1101 | 1134 |
| Ornith | f16 (master) | 145.3, 143.7 | 141.8, 141.3 | 4448, 4486 | 4386, 4420 |
| | f16 (this branch) | 143.3, 145.7 | 142.1, 141.5 | 4443, 4479 | 4398, 4415 |
| | f8_e4m3 | 142.9 | 133.8 | 4488 | 4408 |
| | q8_0 | 141.7 | 140.4 | 4455 | 4397 |
| | q4_0 | 141.9 | 140.0 | 4450 | 4403 |

(The pp512 medians of 1100 are runs whose first repetitions were slow; the fastest of each
set is 1147–1164.) At 8K and 32K on Qwen3.8-27B-pi (`longctx.jl`, one run each): prompt
1121 / 970 tokens/s with f16, 1099 / 945 with f8_e4m3, 1094 / 938 with q8_0; decode 32.25 /
29.80 with f16, 31.93 / 29.70 with f8_e4m3, 32.33 / 30.73 with q8_0; the state takes 18.49 /
20.81 GB with f16 and 18.13 / 19.47 GB with f8_e4m3.

On Ornith-1.5-35B (16 query heads over 2 key/value heads of 256) the one-token attention
over `f8_e4m3` block caches (`attention_block_token_kernel!`) takes 92–98 µs at position 4000
against 69 µs for q8_0 and 58 µs for f16 (the mma path); its code uses all 256 vector
registers and spills 150 of them. Grouping the queries by 4 heads or loading the key row
in halves leaves the spills and the time unchanged, and a scheduling barrier between steps
raises the spills to 1952; the cause is unknown. At Qwen3.8-27B's 6 heads per
key/value head it spills 21 registers and takes 74 µs against 72 for q8_0.

llama.cpp v1.0 `llama-bench` (K and V of one type, `-fa 1`, Qwen3.8-27B-pi, tokens/s, 3
repetitions; pp128 is the cold first test): Vulkan f16 pp512 1161, pp2048 1155, tg64 32.1, tg32
at depth 4000 31.3; Vulkan q8_0 1150, 1143, 31.9, 31.3; Vulkan q4_0 1137, 1122, 31.8, 31.3;
HIP f16 1194, 1185, 30.4, 29.9; HIP f8_e4m3 1187, 1181, 29.7, 29.4; HIP q8_0 1182, 1175, 29.8,
28.9; HIP q4_0 1180, 1173, 29.8, 29.3; Vulkan f8_e4m3 aborts. Ornith-1.5-35B: Vulkan f16 pp512 2335
(2293 and 2676 in a repeat), pp2048 3515 (3491, 3645), tg64 129.2, depth 4000 123.5; Vulkan q8_0
4337, 4220, 130.1, 123.4; Vulkan q4_0 4307, 4170, 130.1, 123.8; HIP f16 2329, 3742, 91.4, 90.2;
HIP f8_e4m3 4146, 4080, 92.7, 88.8; HIP q8_0 3929, 4015, 90.1, 84.1; HIP q4_0 3745, 3976, 90.5,
87.5; Vulkan f8_e4m3 aborts.

## Risks

- Quantizing at write adds rounding that `Float16` does not have; attention sinks and
  long-context retrieval (`bench/remeasure/needle.sh`) are the likely places for it to
  show, so the needle test is part of gate 1.
- The mma and chunk kernels are tuned around `Float16` tiles; a dequantizing load may move
  the tuned workgroup counts, so tuning keys must include the format.
- Head size 512 on Gemma global layers has the least register room; q4 formats there are
  the likeliest place for the first version to be slower.
- The cache placement rule in `cache_array` (256 bytes past a multiple of 512) was found for
  16-bit rows and must be re-measured for block rows.
