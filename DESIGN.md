# AnviLLM.jl — Design

Quantized MoE expert-matvec kernels for GGUF models, written once in KernelAbstractions.jl
and specialized per quantization format and per weight shape. Every performance figure in
this document is backed by a log under `bench/results/`. Logs of the current kernels are in
`bench/results/2026-10-11-kernel-fixes/` (written `fixes/…` below); all other paths are
relative to `bench/results/2026-10-11-remeasure/` unless stated otherwise. Figures quoted
from earlier sessions whose log survives are kept under `prior-session-artifacts/`; figures
with no surviving log are not quoted.

## 1. Scope and the question the package answers

The package exists to test one premise: that a Julia compiler can produce the per-model,
per-shape specialized kernels an LLM decode loop needs from a model's own GGUF metadata,
with the human writing one generic kernel per quantization format instead of one hand-tuned
kernel per model. The reference engine on this machine is llama.cpp's Vulkan backend
(RADV), which already runs the target model well; the package's kernels are measured
against the dispatches that backend actually issues.

Hardware: one AMD Radeon AI PRO R9700 (gfx1201, RDNA4, 32 GB, ~640 GB/s). Target model:
Ornith-1.5-35B-A3B (`qwen35moe`, 41 blocks of which 40 run in decode and one is the MTP
`nextn` block; 256 experts, 8 used; `n_embd` 2048, expert FFN 512). Its routed expert
tensors are `ffn_gate_exps`/`ffn_up_exps` in Q4_K (K=2048, M=512) and `ffn_down_exps` in
Q4_K for 20 blocks and Q6_K for 21 (K=512, M=2048); the 21st Q6_K one belongs to the MTP
block, so a decode token runs 20 of each.

## 2. What exists

- `src/contracts.jl`: the `AbstractQuantFormat` singletons (`Q4KFormat`, `Q6KFormat`,
  `Q5KFormat`, `Q4_0Format`, `Q8_0Format`, `F32Format`), `quant_format` (ggml type to singleton, `nothing` when
  unsupported), their per-format traits (`block_elems`, `block_bytes`, `weight_eltype`,
  `chunks_per_block`, `workgroup`), and the format-generic public API
  (`matvec_gather!`, `matvec_gather_routed!`, `matvec_gather2!`, which takes a format
  singleton plus the buffers and validates every shape argument and the weight eltype
  before dispatching). Q4_K launches use 64-thread workgroups, the others 256.
- `src/quant/common.jl`: the one parametric `@kernel` set for every format — matvec-gather
  (`y[:, slot] = W[ids[slot]]' * x`), a routing-weight-fused variant that sums the slots' scaled
  rows within the launch, and a gate+up fused variant that loads the activation once for two weight
  matrices — plus the per-row lane tiling (`Lphys = min(width, nextpow(2, L))`,
  `nreps = cld(L, Lphys)`, so a row's chunk count need not be a power of two or fit one
  reduction group), and the generic `@localmem` tree reduction.
- `src/quant/generic.jl`: the layout descriptor (each format's block layout as trait data,
  including Q4_K's branch-free `scale_min` unpacking) and `row_dot`/`row_dot2`, the one
  row-dot implementation every format uses. No source file is specific to one format. Each
  lane loads its next chunk's weights (`chunk_fetch`) before computing the current one
  (`chunk_parts`), so two chunks' loads are in flight per lane: on gemma-4-31B's Q4_0
  matrices this raised the matvec from 557 to 574 GB/s over a whole token (the R9700 reads
  at most 637 GB/s); loading two or more chunks ahead, or several rows per wavefront, was
  slower.
- `ext/AnviLLMAMDGPUExt.jl` (weak dependency on AMDGPU): overrides the reduction width with
  the device's `HIP.wavefrontsize` and the tree reduction with a `shfl_xor` butterfly.
- `src/contracts.jl`: the `AbstractQuantFormat` contract (TypeContracts + StrictMode),
  singletons `Q4KFormat`/`Q6KFormat`, `n_experts`, `check_expert_ids`.
- `src/gguf_bridge.jl`: `load_expert_weights(f, name)` reads a tensor's raw bytes through
  GGUFForge and returns the `Vector{UInt32}`/`Vector{UInt8}` the kernels expect;
  `load_fused_weights(f, names)` concatenates tensors that share a type, `K` and expert
  count into one matrix (per expert, each tensor's rows in turn), so tensors reading the
  same input (q/k/v, gate/up) take one matvec launch instead of one each (§6.0).
- `src/ops.jl`: the per-row and element-wise operations of a layer as KernelAbstractions
  kernels:
  - `dequant_rows!` (any format, built from the same format traits as the matvec; equal to
    ggml's `dequantize_row_*` within a few ulp for Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, F32);
  - `rmsnorm!`, and `residual_norm!`, which in one single-workgroup launch adds a normalized
    sublayer output to the residual, scales it, and normalizes the result for the next
    sublayer (each lane loads all its inputs first, so the kernel waits on memory once);
  - `attn_heads!`: per-head norm and NEOX rotation of q and k, the weightless norm of v,
    and the write of k and v to their cache slot, in one launch;
  - `attention!`: one query position over the cache. Up to 64 positions, one workgroup per
    query head; beyond, workgroups per (key/value head, 64-position chunk), so a grouped
    key/value head is read once for all its query heads, then a combine launch. Caches
    are rings (position `p` in slot `p % ns`) of any float type. On a backend with a
    16×16 tile multiply (`has_mma_tile`; RDNA4 through AMDGPU.jl's `WMMA_RDNA4`) the
    chunks' scores and weighted values run on it: each input enters as Float16 parts
    that sum to it (`mma_parts`: one part for Float16, two for wider floats, 22
    significant bits), accumulated in Float32, so a Float32 cache stays within 2e-6 of
    a float64 reference (5e-7 without the tile multiply);
  - `greedy!`: argmax on the device (two launches), so decoding copies 4 bytes per token
    to the host instead of the logits.
- Models as data: `src/model.jl`, `src/blocks.jl`, `src/recipes/`. A recipe
  (`recipe(::Val{:gemma4}, file, to_device)`, chosen by `general.architecture` in
  `load_model`) reads the file's metadata and tensors into blocks and returns a `Model`; it
  contains no kernels and no forward code. Blocks are small types whose sizes and options
  are type parameters (`Attention{S}` with an `AttentionSpec`, `GLU`), each a first
  operation on the normalized input (writing `buf.y`), a middle, and a last matvec; a
  layer is a tuple of `Sublayer`s (block, norm weights before and after, residual scale).
  Layers of the same concrete type form a kind: the 31B has two (50 sliding-window, 10
  global), stored as a tuple of vectors with the layer order, and `forward!` reaches each
  layer through a chain of comparisons over the kinds, so each kind's code is compiled
  once and called directly. The forward pass is written once: between two blocks a
  junction runs the first block's last matvec, the residual step (`residual_norm!`) and
  the next block's first operation (or the output head after the last layer).
- Mixture of experts (gemma-4 26B-A4B): the feed-forward sublayer is
  `Parallel(GLU, MoE, post_norm_1, post_norm_2)`, normalized with three weights at once
  (`residual_norm!` with a tuple of weights writes one normalized copy per weight into
  `ModelState.h`): the dense GLU reads the first, the experts the second, the router the
  third (`ffn_gate_inp.scale / sqrt(n_embd)`). `MoE` runs on the device without host
  synchronization: router matvec (F32), `route_topk!` (one workgroup: top-k by repeated
  argmax, softmax renormalized over the k, times `ffn_down_exps.scale`), the experts'
  fused gate/up rows with the GELU-gated product formed in the same launch (`glu_gather!`),
  and the down rows by `matvec_gather_routed!` (each expert's output scaled by its weight, then
  summed). The block has no last matvec of its own, so the junction after it starts at the
  residual step, which normalizes the two branches and sums them as `norm_add!` would
  within the same launch (`residual_norm_add!`). Layer 0's feed-forward sublayer, given llama.cpp's own input
  (`attn_out-0`), equals a Float64 computation to 2e-7 with the same experts at all 13
  prompt positions; llama.cpp's output there is 0.13–1.1% from the Float64 one, and
  several positions have router margins (8th vs 9th logit) of 0.002–0.01, so its int8
  activations can choose a different expert.
- Hybrid recurrent models (`qwen35`, Qwen3.8-27B, `src/recipes/qwen35.jl`): 48 of 64
  layers mix with `GatedDeltaNet` (the gated delta rule), every fourth with attention;
  both sublayers are pre-norm only (`NoNorm()` as the output norm: the output is added to
  the residual unnormalized). The general pieces this needed:
  - a block's first operation may be a tuple of projections whose outputs follow one
    another (`projections` stacks consecutive tensors of one format into one weight and
    can reorder rows: qwen35's query projection gives queries and gate interleaved per
    head, regrouped at load); `GLU` takes gate and up in different formats (then up runs
    in the middle);
  - `AttentionSpec` options: rotation of the first `rot` values of each head (qwen35's
    multi-section rope is this for text, every section's position being the token's), no
    value norm, a score scale (applied to q after its rotation, so the attention kernels
    are unchanged), an output gate (`sigmoid`, given after the queries);
  - `GatedDeltaNet{DeltaNetSpec}` with a `RecurrentState` (the convolution's last inputs
    and the per-head state matrices, Float32): `conv_step!` (depthwise causal
    convolution, SiLU), `l2norm!` on q and k, `delta_step!`, `rmsnorm!` per head with a
    SiLU gate. `delta_step!` gives each lane one value column and a 16-row chunk of the
    key dimension in registers (one read and one write of the state, partial sums through
    workgroup memory): 23 µs per layer, from 62 µs with one lane per column walking all
    128 rows.

  Given llama.cpp's own layer inputs, a gated attention layer (3) and a delta-net layer
  (0, all 12 prompt positions, recurrence included) are within 2.6e-7 and 3.1e-7 of
  Float64 computations; llama.cpp's own outputs are 2.4% and 0.13% from them. Over the
  whole pass, AnviLLM's top token equals llama.cpp's at every prompt position (top-5
  within 0.118) and its 32 greedy tokens equal llama.cpp's, with either cache type and
  either junction path. Against a Float64 forward pass of the whole model
  (`bench/remeasure/qwen35_f64_reference.jl`, weights dequantized by ggml's C code,
  `test/data/qwen35_27b_f64_ref.txt`): the 32 greedy tokens are the exact ones (llama.cpp's
  too, on this prompt); the perplexity of DESIGN.md (3 chunks of 1024, no BOS) is 7.8577,
  8.9591, 9.2606 for both to the fourth decimal; per scored position |Δ log p| has median
  8.1e-7 and maximum 3.4e-5.
- Hybrid recurrent models with experts (`qwen35moe`, Ornith-1.5-35B-A3B, the same recipe):
  the feed-forward sublayer is `Parallel(GLU, MoE, NoNorm(), NoNorm(); gate)`, llama.cpp's
  `qwen35moe.cpp`: the routed experts (softmax over the top 8 of 256, renormalized) beside a
  shared SiLU-gated expert scaled by `sigmoid(ffn_gate_inp_shexp · h)`, summed without
  norms. The gate is a one-row F32 matvec on the sublayer's input; the residual step
  (`residual_norm_add!`) applies its sigmoid and the sum in its own launch. The shared
  expert's gate/up pair is the block's first operation; the experts' gate and up tensors are
  stacked per expert at load, their down tensors are Q4_K or Q6_K by layer. A `MoE` chunk
  of at most `COLS_MAX` positions runs position by position (`moe_column!`): with
  `matmul_experts!`'s `Float16` parts, single-token chunks moved the logits by up to 1.1
  from `forward!`'s through changed experts and broke speculative decoding's equality with
  plain decoding; position by position they stay within 1.1e-3 over 110 steps.

  Given llama.cpp's own layer inputs (Vulkan build, 12 prompt positions), delta-net layers
  0 and 18, attention layers 3 and 39 and the feed-forward sublayers of layers 0, 3, 17 and
  39 are within 1.3e-6 of Float64 computations; llama.cpp Vulkan's outputs are 0.4–1.0% from
  them, its ROCm build's 4–11%. AnviLLM's top token equals llama.cpp Vulkan's at every
  prompt position (top-5 within 1.12), and its 40 greedy tokens equal Vulkan's; the ROCm
  build leaves them at the sixth, where the Float64 reference's top two logits are 0.013
  apart. Against the Float64 forward pass (`qwen35_f64_reference.jl 35b`,
  `test/data/qwen35moe_35b_f64_ref.txt`): the 32 greedy tokens are the exact ones (top logit
  within 5.7e-6 with an F32 cache, 1.3e-3 with F16). Perplexity of this file at commit
  7a339f2 (3 chunks of 1024, no BOS), running values:

  | | chunk 1 | 2 | 3 |
  |---|---|---|---|
  | Float64 reference | 13.2345 | 14.9116 | 15.0927 |
  | AnviLLM, F32 cache | 13.2345 | 14.9116 | 15.0757 |
  | llama.cpp Vulkan | 13.0415 | 14.8685 | 15.0577 |
  | llama.cpp ROCm | 13.1361 | 14.9739 | 15.1341 |

  Per scored position |Δ log p| has median 1.9e-6; the positions above 0.01 are all in
  chunk 3 from position 796, after position 795 where layer 7's 8th and 9th router logits
  are equal in Float32.

  Speed (F16 cache, fresh processes interleaved with llama-bench, Vulkan, `-fa 1`):
  decode 143.2–143.8 tokens/s at positions 12–75 and 143.6–144.2 at 1000–1031 against
  130.8–131.2 (tg128) and 124.3 (tg32 `-d 1000`); prompts of 512 and 2048 random tokens
  3013–3016 and 3019–3022 tokens/s (1 part; 1744–1786 with 2) against 3217–3222 (pp512) and
  3128–3139 (pp2048). With the model's own next-token-prediction block drafting
  (`MODEL=35b speculate.jl`, 128 tokens, outputs equal to plain decoding): 144.8 tokens/s
  plain, 171.7 with one draft (84% kept), 143.2 with two (52%), 115.6 with three;
  llama-server's draft-mtp (`speculate_llamacpp.sh`) 124.2, 150.4 (81%) and 129.1 (48%).
  A draft chained on a draft is rarely kept by either (llama.cpp's draft-mtp: 54 of 65
  drafts kept with one on the first test prompt, 59 of 119 with two; AnviLLM 54 of 65 and
  60 of 118). gemma-4-26B-A4B decode with the gated `Parallel`: 158.6–159.8 and
  150.7–151.4 tokens/s against 158.5–160.2 and 151.2–151.8 before it.
- `src/junction.jl`: the junction as one persistent kernel, on a backend with device-scope
  atomics (`has_grid_sync`; the AMDGPU extension provides it), with
  `ModelState(...; persistent = true)`; separate launches are the default. The kernel has no
  grid barriers: each wave takes items (rows, or 256-value ranges of the residual vector)
  from per-stage counters and waits only for the previous stage's completed-item count, so
  every wait is for work held by a running wave and no wait depends on how many workgroups
  are resident. Stages: the last matvec; four partial sums per range (y1², x², x·y1n,
  y1n²), which give both norms before x changes, as
  sum(xn²) = scale² (sum(x²) + 2 s1 sum(x y1n) + s1² sum(y1n²)), combined in Float64; x and
  h together; the next matvec (two rows per segment for one matrix, one for a gate/up pair).
  64-thread workgroups, at most 12 per WGP. A block without a last matvec runs its junction
  as separate launches. Deterministic, within 1e-7 of the separate launches.

  It is not faster than separate launches. Per-token GPU time (events at every `observe`,
  median of 32 tokens, two rounds): Qwen3.8-27B 33.89–33.90 ms against 33.65–33.81 as
  separate launches, gemma-4-26B-A4B 7.55–7.79 against 7.36–7.55, gemma-4-31B 33.12–33.13
  against 32.88. Per junction (Qwen, 35 layers cycled): 182.4 µs after the FFN against
  184.6, 233.1 after the mixer against 227.2. Its norm stages alone take ~14 µs against
  5.1 µs for one `residual_norm!` launch, which weighs most on the 26B. Measured and dropped:
  partial sums folded into the last matvec (each 256-row range summed by the wave that
  completes it; both junctions 10–13 µs slower, cause not found), more rows per item (Q = 2,
  4: slower on all three models), grids from the occupancy HIP reports (up to 32 per WGP for
  gemma-4's kernels: up to 25% slower), counters on separate cache lines (no change). An
  earlier version with grid barriers (four 256-thread workgroups per WGP, one below HIP's
  occupancy) was 2.5% faster than separate launches on the 31B and 2% slower on Qwen, but
  its barriers wait for every workgroup of the grid and time out when fewer are resident
  than launched: at HIP's six 256-thread workgroups per WGP, and with 64-thread
  workgroups at 11 of HIP's 12. Hardware counters could
  not be read: Ubuntu's ROCm 7.1 runtime has no `rocprofiler-register` hook, so
  `rocprofv3` sees no kernels.
- Recorded steps (`ModelState`'s `graphs`, the default on AMDGPU unless `persistent`): a
  step's launches are captured once as a HIP graph and replayed. A step's launch grids
  depend on the position only through `grid_keys` (attention: its number of 64-position
  chunks), so the graph is replayed while those stay the same; the attention kernels read
  the position from `ModelState.pos` on the device (`attention!`'s `last_from`), and the
  span from it and the window, rather than from launch arguments. A step at a new key runs
  directly, then is recorded: the graph is updated in place when HIP accepts it (two
  chunks to three) or instantiated anew (one chunk to two, other kernels). Such a step
  costs 0–1.2 ms more than a direct one. A step with `observe` runs directly. The logits
  equal the direct launches' exactly at every position 0–1099 on all three models
  (`bench/remeasure/graph_check.jl`). Decode speed, F16 cache, two fresh processes each
  (`decode.jl`, graphs against `direct`):

  | model | positions 13–76 | positions 1000–1031 |
  |---|---|---|
  | gemma-4-26B-A4B | 154.14–154.40 tokens/s against 145.68–146.11 (+5.7%) | 144.55–144.86 against 136.51–136.81 (+5.9%) |
  | Qwen3.8-27B (12–75) | 30.73–30.77 against 30.36–30.45 (+1.1%) | 30.56–30.70 against 29.04–30.03 |
  | gemma-4-31B | 31.30–31.37 against 31.13–31.18 (+0.6%) | 29.44–29.47 against 28.99–29.04 (+1.5%) |

  The gain is largest where a token takes least time (the 26B, about 7 ms), as a fixed
  cost per launch would be; where that cost goes (the host issuing launches, or the GPU
  between kernels) was not measured. Replaying one fixed step showed the
  same: 5.3% less time per token on the 26B, 2.2% on Qwen, 1.4% on the 31B
  (`bench/remeasure/graph_probe.jl`).
- `ModelState` holds one sequence: each block's state (`state_for`: a key/value cache for
  attention) and scratch buffers merged by name from what each block declares
  (`buffers`). Each weight is a `QWeight` carrying its own format. q/k/v are one stacked
  weight (one launch); gate and up run as one launch whose epilogue writes
  `gelu(gate·x) * (up·x)` (`mv_id2!` with an epilogue function). Sliding-window layers
  keep a ring of `window` cache slots, global layers one slot per position; caches hold
  Float16 by default (`cache_k = cache_v = F32Format()` keeps the pass within ~1e-5 of Float64). Checked against
  llama.cpp's intermediates (`bench/remeasure/dump_layer_outputs.cpp`) on gemma-4-31B: each
  layer, given llama.cpp's input, matches it to 0.4% (median; 1.8% worst), and a float64
  CPU computation of the same layer to 5e-7, so the difference is llama.cpp's int8
  activations in its matmuls. Over the 60 layers that difference compounds; the top token
  agrees at every prompt position, the top-5 logits within 0.30, and greedy decoding for
  19 tokens, until a near tie (top-2 margin 0.12). The ring cache gives bit-identical
  logits to a cache of every position, checked to position 1149.

  Against a Float64 CPU forward pass of the same model (`bench/remeasure/gemma4_f64_reference.jl`:
  weights dequantized by ggml's C code, Float64 throughout, `test/data/gemma4_31b_f64_ref.txt`):
  AnviLLM's 32 greedy tokens are the exact greedy tokens, its top logit within 7.6e-6 at
  each step, while llama.cpp leaves the exact path at token 20, the near tie. The
  perplexity of DESIGN.md by llama-perplexity's protocol (3 chunks of 1024, running
  values):

  | | chunk 1 | 2 | 3 |
  |---|---|---|---|
  | Float64 reference | 2246.24 | 2259.38 | 2486.35 |
  | AnviLLM, F32 cache | 2246.24 | 2259.33 | 2486.33 |
  | AnviLLM, F16 cache | 2245.30 | 2258.58 | 2485.56 |
  | llama.cpp Vulkan | 1971.97 | 2084.01 | 2299.15 |
  | llama.cpp ROCm | 2320.10 | 2312.63 | 2547.19 |

  Per scored position, AnviLLM's log-probability of the next token is within 1.5e-5 of
  the reference (median; 0.011 at most).

  Decode speed on galen (warm, greedy on the device):

  | context | AnviLLM (the default: separate launches, recorded as graphs) | AnviLLM, direct launches | AnviLLM, `persistent = true` | llama.cpp Vulkan | llama.cpp ROCm |
  |---|---|---|---|---|---|
  | positions 13–76 | 31.30–31.37 tokens/s (F16 cache) | 31.13–31.23 (F16), 31.19 (F32) | 29.77–31.30 (F16) | 30.9 (tg64) | 29.6 (tg64) |
  | positions 1000–1031 | 29.44–29.47 (F16) | 28.99–29.09 (F16), 27.87 (F32) | 28.08–28.20 (F16) | 29.4 (tg64 `-d 1000`) | |

  (`bench/remeasure/decode.jl`, a fresh process per run; llama.cpp commit f280b26,
  `llama-bench -p 0 -n 64`. The F16 AnviLLM runs had the CPU clock fixed at 3.7 GHz
  without boost; the F32 ones are from an earlier series.) With `persistent = true`,
  reading the error flag at the start of each `forward!` costs 56 µs, about 0.1% of a
  token.

  Qwen3.8-27B (`ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf`, F16 cache, fresh process, CPU at
  3.7 GHz without boost): 30.73–30.77 tokens/s at positions 12–75 and 30.56–30.70 at
  1000–1031 with graphs (the default); 30.35–30.52 with direct separate launches
  and 29.06–29.10 at 1000–1031 (with the header loads, the combine kernel and the
  fetch-all schedule below); with `persistent = true` 30.41–30.43, and 29.09–30.12 at
  1000–1031, against 30.38–30.43 and 29.01–29.13 separate in the same series. The
  1000-position figure varies by about ±0.5 tokens/s between runs of the
  same code. llama.cpp Vulkan: 30.98 (tg64), 30.83 (`-d 1000`); ROCm 26.46 and 26.44. Its matvecs are Q4_K, Q5_K, Q6_K and
  Q8_0, read at 476–568 GB/s (cycling all layers' matrices, by format and shape), below
  the Q4_0 matvecs' rate, and the F32 projections (`ssm_alpha`/`ssm_beta`, 96
  rows) at 181 GB/s.

  Where the K-quant matvecs lose time, against a kernel that only reads the same weight
  bytes (all of a shape's matrices cycled): Q4_K 17408→5120 takes 102.9 µs against 83.8;
  with its per-chunk arithmetic replaced by a fold of the loaded words, 89.6 (the access
  pattern); with the arithmetic kept but no activation loads, 91.2. So most of the loss is
  the activations: each row rereads all of `x` from cache, 68 KB per row at K = 17408
  against 9.8 KB of weights. `mv_id!` therefore computes `R` rows per segment, each
  activation value loaded once for all of them (`row_dots`; each row's arithmetic is
  `row_dot`'s, so results are bit-identical), with `R = 2` for Q4_K single-slot launches
  at K ≥ 8192 (`rows_per_segment`): 104.4 → 91.8 µs. At K = 5120 two rows change Q4_K,
  Q6_K and Q8_0 by under ±4%, and gemma-4's Q4_0 at K = 21504 not at all; four rows are
  slower everywhere. Masking a word's nibbles at once, fused accumulation for Q4_K, and
  segment widths chosen to minimize idle lanes measured no gain. Matrices with too few rows
  to fill the device split each row's chunks across up to 8 segments (`split_segments`,
  until 32 768 lanes are busy), their partial sums added through workgroup memory: the
  96-row F32 projection 13.3 → 8.2–10.8 µs (summation order changes: 6e-8 relative).

  Summed over every matrix a Qwen3.8-27B token reads (`model_survey.jl`'s cold times per
  shape), the matvecs take 31.3 ms against 25.7 ms of streaming floor, and Q4_K holds 3.8 ms
  of the difference, mostly its K = 5120 shapes at 73–82% of the floor. Q4_0 at the same
  shape (5120 → 17408: the same 2880 weight bytes per row and the same activation reads)
  runs at 91%, so the activations do not limit Q4_K there. A row of 80 Q4_K chunks fills
  32-lane segments only 80 of 96 lane-passes; 16-lane segments (5 passes, none idle) make
  the hot timings 21–24% faster (attn_gate 29.8 → 23.6 µs, ffn_gate 77.7 → 59.1) and leave
  the cold ones unchanged (38.0 → 38.0, 96.1 → 97.4), so decode, which reads weights from
  memory, is limited by how the weights are read rather than by the arithmetic. The same
  argument applies to int8 activations, which reduce arithmetic and activation reads only.

  Each Q4_K/Q5_K chunk reads its block's 16-byte header (`d`, `dmin`, the scales) as one
  128-bit load behind an explicit bounds check (`header_words`), not as four checked 4-byte
  reads: Qwen3.8-27B decode 29.55–29.71 → 30.25–30.31 tokens/s with separate launches
  (28.21–28.22 → 28.83–28.84 at 1000 positions; interleaved fresh processes, CPU at 3.7 GHz),
  outputs unchanged. The same treatment measured slower for Q6_K's scale bytes (one
  2-byte-aligned 8-byte load: 29.62–29.74 against 29.90–30.33) and made no difference for
  Q4_0's `d` on gemma-4-26B (143.3–143.6 against 143.9–146.1).

  When a lane has at most `FETCH_ALL_MAX` (4) chunks of a row, `mv_id!` fetches all of
  them before computing any, instead of one ahead (`row_dots` with `Val(nreps)`; the same
  arithmetic in the same order, so the same results): Qwen3.8-27B 30.19–30.30 → 30.35–30.52
  tokens/s (its K = 5120 rows are three chunks per lane), gemma-4-26B 144.1–145.2 →
  144.3–146.3 (K = 2816, three chunks), three interleaved pairs each, every pair faster.

  gemma-4-26B-A4B (F16 cache, fresh process per run):

  | context | AnviLLM (the default: separate launches, recorded as graphs) | AnviLLM, direct launches | AnviLLM, `persistent = true` | llama.cpp Vulkan | llama.cpp ROCm |
  |---|---|---|---|---|---|
  | positions 13–76 | 154.14–154.40 tokens/s | 143.98–146.29 | 139.27–139.56 | 135.7 (tg64) | 96.2 (tg64) |
  | positions 1000–1031 | 144.55–144.86 | 136.24–137.01 | 132.40 (one run gave 105.06) | 126.9 (tg64 `-d 1000`) | 99.7 |

  (CPU at 3.7 GHz without boost for the AnviLLM runs. One run of the separate launches,
  before the fetch-all schedule, gave 108.73 at 1000–1031, against 136.39–138.21 in the
  others; it was not reproduced.)

  Per token (6.9 ms) the host spends 2.7 ms issuing the separate launches, so the GPU
  stays the limit.

  Against the Float64 reference (`gemma4_f64_reference.jl 26b`): AnviLLM's 32 greedy
  tokens are the exact ones (top logit within 5.7e-6 with an F32 cache, 0.053 with F16);
  llama.cpp leaves the exact path at the third token (margin 0.45) and then repeats a
  three-token loop. Perplexity of DESIGN.md (as it stood for that run; the 3 chunks of
  1024 by llama-perplexity's protocol), reference vs AnviLLM with an F32 cache: 812.37 vs
  812.37, 1220.77 vs 1222.34, 1351.05 vs 1352.21. The per-position |Δ log p| has median
  1.7e-5; the 50 positions above 0.01 (at most 1.22) are all in chunk 2, from position
  696 and in a run from 883, where AnviLLM's router margins between the 8th and 9th
  expert are 3.7e-5 and 1.9e-6 (the two smallest near there): Float32 logits cannot
  order such a near tie the way Float64 does, so that position's expert set differs, and
  the positions after it read its different keys and values.

  Per token, the matvecs take about 30 ms of the 32 ms at short context. At 1000 positions
  attention takes about 3 ms (F16 cache) to 4 ms (F32). A sliding layer's attention alone,
  repeated back to back, takes 46 µs with an F32 cache (33 MB read, close to the 637 GB/s
  peak) and 43 µs with F16, whose score and value phases are limited by their loads rather
  than by bytes (each lane reads the values one position per load, 8 loads per tile).

  Past one 64-position chunk, `attention!` adds the chunks' partial results in a second
  kernel. With Qwen3.8-27B's 24 query heads over 4 key/value heads (head size 256, F16
  cache, back to back), that step took 4.0, 11.0 and 18.5 µs at 64, 1000 and 2000
  positions when one workgroup per head ran three loops over the chunks; it takes 5.1–6.2
  µs at 256–2000 positions with each workgroup taking 64 of a head's values, its lanes
  finding the chunks' largest score and total weight together and splitting the chunks
  four ways (`attention_combine_kernel!`): the whole attention at 1000 positions 26.2 →
  21.6 µs, at 2000 38.2 → 25.8. Timing every sublayer of a Qwen token with GPU events
  (`forward!`'s `observe`), a token's GPU time grows 0.33 ms from position 64 to 1000 with
  it and 0.76 ms before; `decode.jl`'s 1000-position rate, which varies by about ±0.5
  tokens/s between runs of the same code, does not resolve the difference (medians 28.93
  and 28.88 tokens/s over five interleaved runs each).
- `src/tokenizer.jl`: `GGUFTokenizer`, the gemma4 tokenizer built from GGUF metadata, giving
  llama.cpp's token ids (checked on 70 cases in `test/data/gemma4_tokenizer_ref.txt` and on
  a 64 MB, 19.8M-token corpus). Text is cut into units only between characters that are
  adjacent in no vocabulary string, tested at spaces and common punctuation found by a
  64-byte `vpmovmskb` scan (`llvmcall`); each unit is looked up in direct-mapped front
  caches (keys and values in separate arrays, as in Gigatoken's SentencePiece encoder),
  then a pair-probed table, then a shared seed holding the BPE of every vocabulary token,
  then BPE: units of up to 128 bytes by `merge_short!` (described with the qwen35 scheme
  below; it merges the 668k first-time units of a cold gemma4 pass in 301 ms, where the
  general merge takes 454 ms), longer ones by a heap. Tables probed at random sit on 2 MiB
  pages (`HugeVector`). The common path (a front hit) is written inline in the scan
  loop; every other path is a `@noinline` tail call, so neither carries a GC frame or
  spills; `@inbounds` is used only where the index is in range by construction (each site
  states why) and the suite runs under `--check-bounds=yes`. Texts of 1 MiB or more are cut
  after newline runs and tokenized on all threads. `tokenize!`/`detokenize!` are
  allocation-free once warm, under the `AbstractTokenizer` contract in `src/contracts.jl`
  (`test/tokenizer_tests.jl`); `src/precompile.jl` compiles the tokenizer at precompile time
  with a synthetic vocabulary.

  On galen's Ryzen 9 5900X (clock fixed at 3.7 GHz, boost off; processes pinned with
  `taskset` to cores 6–11), against Gigatoken (Rust, commit fac0114, Python bindings
  removed, gemma-4 `tokenizer.json`, `encode_raw_with` writing every id), on the 64 MB corpus
  made valid UTF-8, where both give the same 19,769,748 ids (ours with
  `parse_special = true`, after BOS), and against llama.cpp's `llama_tokenize`
  (`bench/remeasure/tokenize_ref.cpp`), fresh processes (`bench/remeasure/tokenizer_speed.jl`):

  | | ours | Gigatoken | llama.cpp |
  |---|---|---|---|
  | 1 thread, cold cache | 86.4–97.6 MB/s | 74.9–85.3 MB/s | ~2.2 MB/s |
  | 1 thread, warm cache | 304–315 MB/s | 240–267 MB/s | |
  | 6 threads, the same text again | 1,185–1,217 MB/s | 215–263 MB/s | |

  With several threads each worker keeps its own workspace and always takes the same chunks
  of a text (chunk w, w + n, ...), so a repeated text finds every unit cached and a warm call
  that reuses its output vector allocates only its tasks (no GC).

  Memory, measured on the 64 MB corpus (process RSS): the tokenizer's own tables take about
  95 MiB (merges 16, seed 16, metadata-derived lookups). A single-task workspace has 17 MiB of
  front caches and learned caches capped by a 64 MiB budget (`BPEWorkspace(tok; budget)`,
  `learned_bytes`, `forget!`); each of the 16 parallel workers has 2.2 MiB of front caches
  and a 16 MiB budget. With 16 threads, all workspaces together held 137 MiB and the chunk
  buffers 75 MiB; process peak 864 MiB. `release!(tok)` drops the workspaces and chunk
  buffers, unmaps their huge-page tables and calls `malloc_trim`, collecting them and
  returning 186 MiB to the system (process RSS 864 → 678 MiB).

  On an Apple M6 (arm64, macOS) the same code gives the same ids at 150 MB/s cold and
  599 MB/s warm, single-threaded.

  **Byte-level BPE (qwen35).** `GGUFTokenizer` picks its scheme from the GGUF metadata:
  `tokenizer.ggml.model = "gemma4"` (space-marker BPE) or `"gpt2"` with
  `tokenizer.ggml.pre = "qwen35"` (GPT-2 byte alphabet); any other combination is an error.
  The pre-tokenizer reproduces llama.cpp's `unicode_regex_split_custom_qwen35` and its
  Unicode tables (`src/tokenizer_unicode.jl`, generated by
  `bench/remeasure/unicode_flags_gen.jl`). Word starts in ASCII text come from Gigatoken's
  64-byte block bit-mask method; a scalar splitter handles everything else, and a test
  checks that the two agree. Words are processed in batches of 256: a first pass splits
  them, keys each word of up to 15 bytes and starts loading its cache slot; a second pass
  looks the words up in a per-workspace cache whose entries hold up to 4 token ids, with a
  branch-free hit test. A word longer than 15 bytes carries a key that no entry can match
  (its length, above 15, in the top byte) instead of a zero key and a separate test: in the
  package image the zero-key constants occupied registers in the lookup loops and cost 6%.
  Misses go through the same learned caches as gemma4; first-time BPE of units of up to
  128 bytes (both schemes) runs Gigatoken's short merge (a linked list in fixed arrays, a
  scan for the lowest rank) over its pair-rank layout: a dense 2^11 × 2^11 grid of ranks
  (16 MiB per tokenizer) and a flat table of 8-byte slots for all pairs, with symbols
  numbered in merge order so that the grid holds the common pairs (for gemma4 the grid
  answers 90% of the first lookups instead of 7% with vocabulary ids) and the merged
  symbol read from the rank. BOS/EOS follow `add_bos_token`/`add_eos_token` (none
  for Qwen). On the 64.5 MB mixed corpus the ids equal llama.cpp's (18,065,980 with special
  tokens parsed, 18,066,082 without) and Gigatoken's; 102 reference cases in
  `test/data/qwen35_tokenizer_ref.txt`.

  Throughput on the same machine and conditions as the gemma4 table (3.7 GHz fixed,
  pinned, fresh processes, runs interleaved with Gigatoken's; Gigatoken's
  `encode_with_added_tokens_flat` writing every id, with the vocabulary converted by
  `bench/remeasure/gguf_tokenizer_json.jl`):

  | | ours | Gigatoken | llama.cpp |
  |---|---|---|---|
  | 1 thread, cold cache | 218.9–283.4 MB/s | 263.8–272.2 MB/s | ~2.4 MB/s |
  | 1 thread, warm cache | 414–417 MB/s | 406–408 MB/s | |
  | 6 threads, the same text again | 1,866–1,895 MB/s | 1,610–1,940 MB/s (medians) | |

  Gigatoken's 6-thread passes vary widely within a run (0.42–2.1 GB/s); the medians of its
  warm passes in three runs were 1.61, 1.94 and 1.93 GB/s, so on 6 threads ours is
  0.96–1.18× Gigatoken. The low ends of the cold rows in both tables (ours 218.9 and
  86.4–89.9, Gigatoken's 74.9) come from single runs whose own passes spread unusually
  widely (ours 201–268 and 65–97 MB/s); in the other runs ours was 282.8–283.4 (qwen35) and
  96.6–97.6 MB/s (gemma4) cold, Gigatoken's 263.8–272.2 and 82.6–85.3. The llama.cpp figures in both tables are from earlier runs that
  were neither pinned nor at the fixed clock.
- `test/`: TestItems suite on real tensors of five models against two oracles (a Julia
  transcription of ggml's dequantizers, and ggml's own C dequantizers called from
  `libggml-base` through `ccall`, `test/ggml_ref.jl`), argument validation, the contract
  check, and an inlining check.
- `bench/`: a reproducible environment and the scripts that produced this document's
  numbers (`bench/remeasure/`).

Not present: kernels for Q2_K/Q3_K or the IQ family; SSM kernels; an expert (MoE) gemma-4
layer stack; prompt chunks (`prefill!`) for models with `MoE`, `Parallel` or `GatedDeltaNet`
blocks, whose prompts run one position at a time; sampling other than greedy; a second GPU
vendor.

## 3. Measurements

### 3.1 Method

All kernel timings: real Ornith weights loaded from the GGUF (`blk.5` for Q4_K gate/up/down,
`blk.0` for Q6_K down), 8 expert slots per launch, GPU clocks raised by 3 s of streaming
work before every timed block, then 5 repetitions × 4000 back-to-back launches timed with
`AMDGPU.@elapsed` (GPU events); the number reported is the median per-launch time of the
five. Two expert-selection protocols:

- **cold**: 32 disjoint 8-expert sets covering all 256 experts, rotated one per launch, so
  each launch streams weights the previous launches did not touch (the decode pattern; the
  rotating working set is 151 MB per Q4_K matrix, 220 MB for Q6_K, beyond the 64 MB on-die
  cache);
- **hot**: one fixed 8-expert set reused on every launch (4.7 MB Q4_K / 6.9 MB Q6_K,
  cache-resident).

The whole cold/hot sequence runs twice and the second pass is quoted. Both implementations
are run in the same process on the same buffers and their outputs compared over the whole
output buffer: the Q4_K kernels match the pre-KA kernels to the bit (`pre-vs-current max
rel diff: 0.0`); the Q6_K kernels sum in a different order and differ by at most 1.6e-7
relative (`fixes/cmp_q6k_step2.log`). Script: `bench/remeasure/cmp.jl`.

Two properties of this machine bound what the protocol can resolve:

- **Host launch cost.** 4000 back-to-back launches of an empty kernel cost 9.9–10.1 µs
  each through KernelAbstractions and 2.6–2.7 µs through `AMDGPU.@roc` on AMDGPU.jl 2.8.0
  (`fixes/launch_cost.log`); host enqueue time and GPU time agree, so the loop is
  host-bound. The cause: `AMDGPU.jl`'s `KA.launch_config(::KA.Kernel{ROCBackend}, ...)`
  (`src/ROCKernels.jl`) reassigns `ndrange` and then builds an `ntuple` closure that
  captures it, so Julia boxes it (`Union{Int64, Core.Box}`), and the dynamic dispatch
  cascades through the rest of the launch path. CUDA.jl and Metal.jl's equivalent methods
  never had this: both already pass `ndrange` straight through as the preliminary
  workgroupsize instead of building a closure over it. Fixed upstream on AMDGPU.jl's
  master branch (commit `2b298097`, PR #1115, merged 2026-10-01; not yet in a tagged
  release — latest is v2.8.0).

  Re-measured against that master, pinned locally via `bench/Project.toml`'s `[sources]`
  entry, with the workgroupsize a compile-time constant on both paths — the same pattern
  AnviLLM's own kernels use (`WG = workgroup(fmt)` in `src/quant/common.jl`'s launches, a
  compile-time constant per format, not a runtime argument): KernelAbstractions and `@roc` land within noise
  of each other, 1.87–1.88 µs host / 2.73–2.79 µs GPU
  (`bench/remeasure/launch_cost_matched.jl`,
  `bench/results/2026-10-11-amdgpu-master-launch-fix/launch_cost_matched.log`) — the ~7.4 µs
  gap is gone, not just reduced. `launch_cost.jl` (the original reproduction script) sweeps
  workgroupsize as a runtime function parameter instead, which still shows a ~1.0–1.3 µs
  KA-vs-`@roc` gap after the fix
  (`bench/results/2026-10-11-amdgpu-master-launch-fix/launch_cost.log`); that gap is real but
  unrelated to the AMDGPU bug — KernelAbstractions needs the workgroupsize known at compile
  time to take its cheapest kernel-construction path, and a runtime `WG` argument forecloses
  that regardless of the launch_config fix. AnviLLM's actual launch wrappers never pass a
  runtime workgroupsize, so this second cost should not apply to them, but that is not yet
  confirmed against the real matvec/reduce kernels (§7).

  The main package still declares AMDGPU as a weak/extension dependency pinned to the
  registered v2.8.0 (`Project.toml`); the master override exists only in
  `bench/Project.toml` and `test/Project.toml` until a release containing the fix ships.
- **An intermittent slow state.** Some timed blocks of the single-matrix Q4_K launches run
  at 20–33 µs instead of 10–16 µs, for the same code and buffers: one `cmp.jl q4k` run
  measured the up/gate matvec at 12.51 µs cold in pass 1 and 20.13 µs in pass 2
  (`fixes/cmp_q4k_branchless.log`); a repeat run measured 12.64 and 12.43
  (`fixes/cmp_q4k_branchless_run2.log`); `fixes/clock_probe_branchless.log` measured the
  same loop at 24.43 and then 10.48 µs in one process, with the shader clock at 2.6–3.3 GHz
  in nearly every sample of both. The cause is not identified; the GPU's clock levels
  cannot be pinned without root. Every kernel timing quoted below as a result comes from a
  run whose two passes agree.

"pre-KA" is the hand-written `@roc` kernel generation preserved in
`bench/remeasure/preka.jl`: the lane tiling, loads and arithmetic the package's kernels had
before the changes in §3.5, dispatched directly through `AMDGPU.@roc`, reduced with
`shfl_xor` inside the body, no host-side argument validation. "current" is the package as
loaded (KernelAbstractions kernels, the AMDGPU extension's shuffle reduction, host
validation).

Host load (1-minute average, printed at the start and end of each log) was 0.3–3.7 during
the runs in `fixes/`; the launch loop is single-threaded on a 24-thread host.

### 3.2 End-to-end baseline (llama.cpp, Vulkan)

Invocation, run twice back to back; the first run starts from an idle GPU and doubles as
the clock warm-up:

    /home/el_oso/Documents/claude/llama.cpp/build-vulkan/bin/llama-bench \
        -m /home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf \
        -ngl 99 -fa 1 -p 0 -n 128 -r 5

| run | tg128 | log |
|---|---|---|
| 1 (from idle) | 123.98 ± 5.39 tok/s | `llama_bench_tg128_fa1_run1.log` |
| **2 (clocks warm)** | **131.24 ± 0.43 tok/s** | `llama_bench_tg128_fa1_run2.log` |

Build `f280b26`, flash attention on, no prompt phase, 128 generated tokens, 5 repetitions.
Per-token budget at the warm figure: **7620 µs**. (Surviving earlier logs for context:
tg64 128.13 ± 0.80 with default `fa`, `prior-session-artifacts/ornith_vk_bench_f280b26.log`;
tg128 98.08 ± 0.50 with the perf logger attached, `prior-session-artifacts/bench_moe.out`.)

### 3.3 What Vulkan dispatches for the MoE core

`prior-session-artifacts/perflog_moe.txt` is a `GGML_VK_PERF_LOGGER=1` capture of a tg128
run (385 per-token timing blocks; the first block is the warm-up token at 28.6 ms and is
excluded). Per-dispatch GPU times, median over blocks of each block's mean:

| Vulkan dispatch | per token | median µs |
|---|---|---|
| `MUL_MAT_ID_VEC q4_K m=512 n=8 k=2048` (gate or up, unfused) | 80 | 11.32 (min 11.20, max 12.59) |
| `MUL_MAT_ID_MUL MUL_MAT_ID_VEC q4_K m=2048 n=8 k=512` (down, routing scale fused) | 20 | 13.13 |
| `MUL_MAT_ID_MUL MUL_MAT_ID_VEC q6_K m=2048 n=8 k=512` (down, routing scale fused) | 20 | 18.80 |
| `MULTI_ADD` (cross-expert combine and other adds) | 80 | 3.88 (mean) |

Per token: logged GPU time median 8862 µs; the three `MUL_MAT_ID` families sum to 1544 µs
(17.4 % of logged GPU time); adding every `MULTI_ADD` gives 1854 µs (20.9 %). Median
dispatch count 1483 per token. The logger run decoded at 98.08 tok/s against 131.24 without
it, so these per-dispatch times include the logger's own per-dispatch cost; they are the
only per-dispatch incumbent numbers available and are used as such.

The device banner in every Vulkan log reads `AMD Radeon AI PRO R9700 (RADV GFX1201) …
warp size: 64`, printed by ggml's own device query.

### 3.4 Kernel timings, cold and hot

µs per launch (per pair for the gate+up rows), Ornith shapes, real weights, second pass of
`fixes/cmp_q4k_final.log` and `fixes/cmp_q6k_step2.log`. "Floor" is the cold time of a
streaming-read kernel that reads the same number of bytes (4.72 MB per Q4_K matrix's 8
experts, 6.82 MB for Q6_K) with four independent 16-byte loads per thread, at its best grid
of the five tried (`hip-vs-vulkan/hip_floor2.log`).

| kernel | pre-KA cold | current cold | floor cold | pre-KA hot | current hot | Vulkan (§3.3) |
|---|---|---|---|---|---|---|
| Q4_K up/gate, one matrix (K=2048, M=512) | 14.53 | 12.11 | 12.2 | 11.47 | 10.67 | 11.32 |
| Q4_K down, one matrix (K=512, M=2048) | 14.61 | 13.91 | 12.2 | 9.84 | 9.87 | 13.13 (scale fused) |
| Q4_K gate+up, fused, one dispatch | 23.84 | 21.40 | | 15.69 | 14.64 | 22.64 (two dispatches) |
| Q4_K gate+up, two dispatches | 29.22 | 24.42 | | 23.14 | 21.33 | 22.64 |
| Q4_K down, routed + combine (2 dispatches) | 18.42 | 18.82 | | 12.91 | 17.93 | 13.13 + 3.88 = 17.01 |
| Q6_K down, one matrix (K=512, M=2048) | 33.02 | 15.93 | 15.6 | 32.48 | 14.27 | 18.80 (scale fused) |
| Q6_K down, routed + combine (2 dispatches) | 36.45 | 21.09 | | 35.34 | 19.56 | 18.80 + 3.88 = 22.68 |

Read-out:

- In the decode (cold) pattern the Q4_K up/gate matvec runs at the streaming floor (12.11
  vs 12.2 µs) and the Q6_K matvec 0.3 µs above it (15.93 vs 15.6). Q4_K down is 1.7 µs
  above the floor.
- Against Vulkan's logged dispatches: Q6_K is faster (15.93 vs 18.80 single, 21.09 vs
  22.68 routed), the fused gate+up dispatch is faster than Vulkan's unfused pair (21.40 vs
  22.64), and the remaining single-matrix Q4_K rows are slower: up/gate by 0.8 µs (12.11 vs
  11.32), down by 0.8 µs (13.91 vs 13.13, which includes Vulkan's routing scale), the
  routed path by 1.8 µs (18.82 vs 17.01).
- The current kernels beat the pre-KA kernels in every cold row except the two-launch Q4_K
  routed path (18.82 vs 18.42): the kernel code is faster, and each extra KA launch costs
  host time (§3.1). The pre-KA kernels carry the older arithmetic, so this column no longer
  isolates the cost of the port.
- Hot rows are bounded below by the ~10 µs KA launch cost (§3.1), so they do not measure
  kernel time; the routed paths, two KA launches each, show it most (17.93 and 19.56 µs
  hot against 12.91 for two `@roc` launches). Vulkan's numbers come from a real decode,
  i.e. the cold pattern, so hot-vs-Vulkan is not a like-for-like comparison.
- **The Q4_K routed path's hot number, decomposed** (`bench/remeasure/rw_regression_probe.jl`,
  `fixes/rw_regression_probe.log`): splitting the combine into its two dispatches and timing
  each alone, at the same K=512/M=2048/nu=4 shape, pre-KA vs current —

  | step | pre-KA | current |
  |---|---|---|
  | matvec-with-rw alone | 7.1 | 11.0 |
  | reduce alone | 3.2 | 8.3 |
  | sum of parts | 10.3 | 19.2 |
  | measured combo | 10.1 | 18.1 |

  Both steps cost more, by almost exactly the per-launch KA/`@roc` gap already named in
  §3.1/§7 (≈3.9 µs and ≈5.1 µs — this is where that gap lands, not a defect from this
  session's Q6_K/Q4_K arithmetic changes, which touch neither kernel's dispatch mechanics).
  Ruled out directly rather than assumed: specializing the reduce kernel's slot count back to
  a compile-time `Val` (undoing the earlier, deliberate runtime-`NU` fix) changes nothing —
  8.56 µs `Val`-specialized vs 8.24 µs with the runtime argument, so the cost is the KA launch
  itself, not the loop bound. A fused single-dispatch alternative (atomic-add each slot's
  scaled row directly into `yout`, skipping `ystage`/the separate reduce) was costed, not
  built: it still needs `yout` zeroed before the atomic adds (concurrent atomic adds and a
  plain write to the same location race, so every slot must write atomically, which needs a
  zeroed accumulator first), and `fill!(yout, 0f0)` alone measures 4.0 µs — about half of the
  reduce dispatch it would replace, for a projected ≈15 µs combo against today's 18.1,
  while trading a sequential same-order sum for an atomic, order-unspecified one. A ~17 %
  gain against a real correctness-sensitive rewrite is not a clean win; not pursued.

  Re-measured against AMDGPU.jl master with the launch_config fix (§3.1, §7):
  `bench/results/2026-10-11-amdgpu-master-launch-fix/cmp_q4k.log`. The Q4_K down
  routed+reduce hot case — the regression this decomposition explains — now measures 13.2–
  13.23 µs current against 12.7–13.05 µs pre-KA, both passes: the gap from the fix-table
  above (18.1 current vs 10.1 pre-KA, a ~8 µs regression) is gone, down to ~0.2–0.5 µs,
  consistent with closing the per-launch KA/`@roc` gap for both of this path's dispatches.
  `pre-vs-current max rel diff: 0.0` on every row in that log — no numeric change, only
  dispatch cost. The atomic-combine alternative's ≈17 % projected gain was computed against
  the 18.1 µs pre-fix number and would be smaller now; it was already not pursued, and this
  removes the main reason anyone would revisit it.

### 3.5 What moved the kernels to the floor

Each step below was followed by `Pkg.test()` (42 of 42 passing: `fixes/pkgtest_step1.log`,
`fixes/pkgtest_step2.log`, `fixes/pkgtest_step3.log`) and a full `cmp.jl` run. Register and
load counts are from the device code (`bench/remeasure/isa_dump.jl`), saved under
`fixes/isa/` and summarized in `fixes/isa_summary.log`. Cold / hot µs, second pass.

| kernel | before | Q6_K: Int32 offset, vector x loads | Q6_K: packed-word work split | Q4_K: branchless `scale_min` | Q4_K: 64-thread workgroups |
|---|---|---|---|---|---|
| Q6_K down | 35.80 / 34.29 | 23.88 / 20.84 | 15.93 / 14.27 | | |
| Q6_K routed | 39.96 / 39.19 | 28.45 / 25.36 | 21.09 / 19.56 | | |
| Q4_K up/gate | 16.06 / 11.94 | | | 12.43 / 10.76 | 12.11 / 10.67 |
| Q4_K down | 15.97 / 10.39 | | | 14.34 / 10.09 | 13.91 / 9.87 |
| Q4_K gate+up fused | 25.98 / 16.24 | | | 21.56 / 14.70 | 21.40 / 14.64 |
| Q4_K gate+up, two | 31.93 / 24.33 | | | 24.95 / 21.96 | 24.42 / 21.33 |
| Q4_K routed | 22.37 / 18.03 | | | 19.28 / 18.04 | 18.82 / 17.93 |

Logs, in column order: `cmp_q6k.log` and `fixes/cmp_q4k_before.log`;
`fixes/cmp_q6k_step1.log`; `fixes/cmp_q6k_step2.log`; `fixes/cmp_q4k_branchless_run2.log`;
`fixes/cmp_q4k_final.log`.

- **Q6_K arithmetic width and activation loads.** The 6-bit offset is subtracted as an
  `Int32` (an untyped `32` promoted the subtraction to `Int64`: 16 `sitofp i64` per lane,
  now 0), and the 16 activations are four aligned 128-bit loads through the raw pointer
  instead of 16 bounds-checked `x[i]` reads (`check_matvec_args` validates the x span on
  the host). VGPRs 85 → 72; `icmp` in the optimized IR 34 → 18. The bounds-checked loads
  of the superblock's `d` field stay: they are the device trap for an out-of-range expert
  id, and `bench/remeasure/trap_check.jl` confirms ids 256, -1 and 10^6 raise a GPU kernel
  exception on all four Q4_K/Q6_K launch wrappers while in-range ids complete
  (`fixes/trap_check_step1.log`, `_step2`, `_step3`; now also a gated `@testitem`, §5).
- **Q6_K isolation.** A stub of the step-1 kernel with the same loads (confirmed in its
  ISA), grid, tiling and reduction, but an xor of the loaded words in place of the
  dequantize-and-dot arithmetic, ran at 15.68 µs cold / 12.88 hot against the real
  kernel's 24.18 / 20.99 (`fixes/q6k_stub.log`, `bench/remeasure/q6k_stub.jl`): the
  memory traffic alone sits at the floor, so the remaining cost was arithmetic and lane
  tiling.
- **Q6_K work split.** Each lane previously produced one output group and read 16 `ql` and
  16 `qh` bytes, so every `ql` byte was loaded by 2 lanes and every `qh` byte by 4. Each
  lane now covers 4 positions in all four groups (§2), reading 8 + 4 weight bytes once;
  VGPRs 72 → 41. The three weight words are `load i32, align 2` in the IR, and the backend
  emits `global_load_b32` for them (gfx1201 accepts unaligned global loads); half of all
  superblocks start at an address ≡ 2 (mod 4), and the tests and the whole-buffer
  comparison in `cmp.jl` cover them.
- **Q4_K `scale_min`.** `jj` varies across neighboring lanes, so the `jj < 4` branch was
  divergent. Selecting between both formulas removes 4 of 33 conditional branches and 7 of
  18 full load waits (`s_wait_loadcnt 0x0`); VGPRs rise 96 → 103, which lowers the
  occupancy bound from 16 to 12 waves per SIMD. Results are bit-identical.
- **Q4_K workgroup size** (`bench/remeasure/q4k_groupsize.jl`,
  `fixes/q4k_groupsize_branchless.log`; per-thread work fixed, 64 to 1024 threads per
  workgroup, 2048 to 128 workgroups). Cold, second pass: up/gate 12.40 / 12.30 / 12.51 /
  13.11 / 13.75 µs for 64 / 128 / 256 / 512 / 1024 threads; down 14.18 / 14.35 / 14.61 /
  14.77 / 15.76; fused 21.44 / 21.47 / 21.59 / 21.90 / 23.14. Hot, the single-matrix rows
  are 11.5–11.8 µs at every size and the fused row 14.7–14.9 µs up to 256 threads, 15.4
  and 16.7 at 512 and 1024. In both passes 64 threads gives the lowest cold time for down
  and fused and is within 0.35 µs of the lowest (128 threads) for up/gate. The same
  sweep with the branching `scale_min` (`fixes/q4k_groupsize.log`, and
  `fixes/q4k_groupsize_64only.log` for 64 threads alone in a fresh process) put every
  single-matrix launch at sizes other than 256 at 31–33 µs cold and 28 µs hot, with ISA
  identical apart from the workgroup
  constants (`fixes/isa_wg64_vs_wg256_branching.log`); that is the magnitude of the slow
  state in §3.1, and the branchless sweep does not show it.

### 3.6 Gate+up fusion against the incumbent

Fusing gate and up into one dispatch beats the package's own two dispatches: 21.40 vs
24.42 µs cold (1.14×), 14.64 vs 21.33 µs hot (1.46×) (`fixes/cmp_q4k_final.log`). It also
beats the pair it would replace in Vulkan's decode, 22.64 µs (§3.3), by 5.5 %. The original
hand-written fused kernel (24.29 µs cold, `prior-session-artifacts/q4k_fusion_run1.log`)
was 7.6 % slower than that pair: 24.29 / 22.58 = 1.076.

The remaining Q4_K gap to Vulkan is in the single-matrix rows (0.8 µs each, §3.4). For the
up/gate shape Vulkan uses a different algorithm: on an AMD device with integer dot products
(`int dot: 1` in its banner) and K ≥ 2048 it quantizes the activation to q8_1 and runs an
integer-dot matvec (MMVQ); it never does so for Q6_K on AMD, nor for K = 512
(`ggml_vk_should_use_mmvq` in llama.cpp's `ggml-vulkan.cpp`). The down matvecs therefore
compare like for like and the up/gate one does not. An MMVQ path for Q4_K is identified and
not built.

### 3.7 How much end-to-end speed the MoE core can buy

Let f be the share of per-token time spent in the dispatches these kernels replace. From
§3.3, f = 1854 / 8862 = 0.209 of logged GPU time (0.174 without the `MULTI_ADD` combine).
Amdahl's bound for replacing that fraction with a kernel of zero cost:

    S_max = 1 / (1 − f) = 1 / 0.791 = 1.264        (1.211 with f = 0.174)

so the ceiling on end-to-end decode speed from any MoE-core kernel alone is **+26 %**:
131.24 → at most 166 tok/s. Projecting the measured kernels the same way (scale f onto the
7620 µs token, replace that 1594 µs slice by the kernels' per-token totals: 40 fused
gate+up pairs + 20 Q4_K routed + 20 Q6_K routed, from the second pass of
`fixes/cmp_q4k_final.log` and `fixes/cmp_q6k_step2.log`):

| MoE core | per token | projected tok/s | vs baseline |
|---|---|---|---|
| Vulkan (logged, rescaled) | 1594 µs | 131.2 | — |
| AnviLLM current, cold | 1654 µs | 130.2 | −0.8 % |
| AnviLLM current, hot | 1335 µs | 135.8 | +3.5 % |
| AnviLLM pre-KA, cold | 2051 µs | 123.8 | −5.7 % |
| zero-cost kernel (Amdahl ceiling) | 0 | 165.9 | +26 % |

This is an arithmetic projection, not a measured decode: it assumes everything outside the
MoE core is unchanged and that per-dispatch GPU times add linearly. Its use is to bound what
the kernel work can achieve, and the bound is modest. A milestone that swaps these kernels
into llama.cpp's decode loop (§7, M3) is therefore an integration and correctness exercise
whose speed upside is capped at +26 % even in the limit and projects to −0.8 % with
today's kernels in the decode pattern; it is still worth doing for a real measured
number, provided it is not described as a speed milestone.

### 3.8 Compile latency on the shipped kernels

`bench/remeasure/compile_latency.jl`, log `compile_latency.log` (measured on the kernel
source before the changes in §3.5, not re-measured since). Package load (AMDGPU + AnviLLM
+ extension) 2.1 s. First call of a launch wrapper at a shape it has not seen:

| | first kernel in the process | later new (K, M, xstride) | repeat, same shape | slot count 8 → 4 |
|---|---|---|---|---|
| `launch!` | 1.94 s | 0.25–0.30 s | 0.1–1.9 ms | no recompile |
| first use of each other wrapper | 0.45–0.83 s | 0.29–0.43 s | 0.1–3.5 ms | no recompile |

The 1.9 s first call includes backend and LLVM initialization; a new shape of an
already-compiled kernel costs 0.25–0.45 s; the slot count is a runtime argument and
recompiles nothing. (The earlier toy-kernel measurement in
`prior-session-artifacts/compile_latency_toykernel.log`, 2.10 s then 0.40 s per shape, was
of a different kernel and is superseded.)

How many shapes a realistic model set needs (`bench/remeasure/shape_keys.jl`,
`shape_keys.log`): over the ten GGUF files on this machine, every Q4_K/Q6_K weight tensor
maps to one of **53** distinct (type, K, M, expert-axis) keys, 9–17 per model; a key needs
at most two `xstride` variants and at most five wrapper kinds. Two of the ten files
(`gemma-4-26B-A4B` and `gemma-4-31B`, despite their `Q4_K_XL` names) contain only Q4_0 and
F32 tensors, for which the package has no kernel. At 0.3 s per specialization the whole set
of 53 keys compiles in well under a minute of process time, and one model in seconds; this
is paid once per process. GPUCompiler also ships an on-disk kernel cache behind the
`disk_cache` preference (default off; it does not cover kernels compiled at run time, §3.13). Compile
latency is therefore not a bottleneck that justifies new caching machinery (§6.3).

### 3.9 Host allocation per launch

Steady state, after compilation (`compile_latency.log`, same kernel source as §3.8):
`launch!` 2672 B, `launch2!` 2960 B, `launch_rw!` 4704 B, `launch_q6k!` 2688 B,
`launch_rw_q6k!` 4720 B per call; the host-side argument checks alone 0 B. The allocation is
in the KernelAbstractions/AMDGPU dispatch path: a dispatch-only wrapper with the checks
removed trips StrictMode's same allocation heuristic and the check helpers pass it
(`bench/remeasure/strict_findings.jl`, `strict_findings.log`). At ~2.7 KB and one launch
per 10–40 µs this is tens of MB/s of garbage per stream, which a decode loop built on these
wrappers would have to tolerate or remove. The same dispatch path costs about 10 µs of host
time per launch (§3.1).

### 3.10 A dispatch-size penalty in the ROCm stack

A one-dimensional dispatch whose thread count is a multiple of 65536 takes over 20 µs on
this machine regardless of its work; a few threads more and it is back to its normal cost.
A plain HIP C++ copy kernel reproduces it (`bench/remeasure/dispatch_band.hip`), so the
cause is below AMDGPU.jl: Ubuntu's ROCm 7.1 runtime, the kernel driver or the GPU firmware.
Per-launch times of that copy kernel:

| workgroup | threads | time | threads | time |
|---|---|---|---|---|
| 256 | 65 536 (256 groups) | 22.3 µs | 65 792 (257 groups) | 3.3 µs |
| 256 | 131 072 (512 groups) | 23.4 µs | 131 328 (513 groups) | 3.6 µs |
| 64 | 65 536 (1024 groups) | 22.2 µs | 65 600 (1025 groups) | 3.3 µs |

For workgroups of 256 or more threads the slow band extends a little below each multiple
(253–256 groups of 256; at least 126–128 groups of 512); for 32–128 it is the multiple alone.
Gemma-4's dense `attn_q` (Q4_0, M = 4096, one slot: 512 workgroups of 256) measured 33.3 µs
cold before the fix and 16.7 µs after it. The launch code now pads the x-dimension
workgroup count past any multiple of 65536 threads it would land within 2048 threads of
(`padded_groups`, `src/quant/common.jl`); the extra workgroups' rows are past `M`.

Two-dimensional grids are affected when their total thread count is 65 536: an empty
kernel on a grid of 4096 × 16 threads takes 23.5 µs, on 4352 × 16 or 4096 × 17 about 4 µs,
and on 4096 × 32 3.6 µs. `attention!`'s chunk kernels at 16 chunks of 16 key/value heads
land there, so they add one idle column of workgroups (`padded_groups`). Ornith's
eight-slot launches sit exactly on such multiples in x (Q4_K down: 1024 groups of
64; Q6_K down: 256 groups of 256) but total 8 × 65 536 threads and are unaffected: adding a workgroup
changed none of their `cmp.jl` timings, so §3.4's figures stand. The intermittent slow
state in §3.1 is a different effect, since it varies run to run for one shape while this
one is fixed per shape.

Unexplained and separate: with 64-thread workgroups, gemma's `attn_q` stays slow (28 µs)
even when padded, and M = 4097 with 64-thread workgroups takes 21.5 µs against 11.8 µs with
128, although the HIP copy kernel is fast at those counts. Q4_K's dense launches use
64-thread workgroups, so large dense Q4_K tensors need measuring.

### 3.11 Every weight tensor of ten models

`bench/remeasure/model_survey.jl` takes a GGUF file and runs every weight tensor (two or
more dimensions) through AnviLLM: a matvec on the GPU, up to 8 expert slots, checked on
sampled rows against ggml's own C dequantization (`test/ggml_ref.jl`), then a cold and hot
time for each distinct shape. Over the ten local models (`model_survey.log`, one process
per model):

| model | weight tensors | run and checked | max rel. error vs ggml | not run |
|---|---|---|---|---|
| Ornith-1.5-35B | 514 | 484 | 3.8e-6 | 30 conv (K = 4) |
| Ornith-1.5-9B | 274 | 250 | 2.1e-6 | 24 conv |
| Qwen3.8-27B-pi | 546 | 498 | 4.8e-6 | 48 conv |
| Qwen3.8-27B-thinkingcap-abliterated | 554 | 506 | 5.2e-6 | 48 conv |
| Swift-1.5-27B | 554 | 506 | 4.5e-6 | 48 conv |
| Swift-1.5-27B UD | 554 | 426 | 3.9e-6 | 48 conv; 70 IQ4_XS, 6 IQ4_NL, 3 Q3_K, 1 IQ3_S |
| ThinkingCap-27B | 554 | 506 | 5.0e-6 | 48 conv |
| gemma-4-26B-A4B | 296 | 296 | 8.5e-7 | — |
| gemma-4-31B | 411 | 411 | 1.1e-6 | — |
| gemma4-v2-Q6_K | 329 | 329 | 8.3e-7 | — |

The "conv" tensors are `ssm_conv1d` weights (K = 4): a depthwise convolution's taps, not a
matrix-vector product, so not a matvec kernel's job. Every tensor that is a matvec runs,
except in the one model that uses the IQ types and Q3_K.

Timing per distinct shape, ThinkingCap-27B (dense; µs per launch, one slot;
`model_survey_thinkingcap_master_clean.log`):

| type | K | M | cold | hot | floor | floor/cold |
|---|---|---|---|---|---|---|
| Q4_0 | 5120 | 17408 | 89.7 | 56.8 | 78.3 | 87% |
| Q4_0 | 17408 | 5120 | 92.3 | 60.0 | 78.3 | 85% |
| Q4_K | 5120 | 17408 | 95.9 | 80.0 | 78.3 | 82% |
| Q4_K | 17408 | 5120 | 116.9 | 107.6 | 78.3 | 67% |
| Q5_K | 17408 | 5120 | 164.7 | 158.5 | 95.7 | 58% |
| Q6_K | 5120 | 17408 | 124.2 | 106.7 | 114.2 | 92% |
| Q6_K | 17408 | 5120 | 130.3 | 103.9 | 114.2 | 88% |
| Q8_0 | 5120 | 17408 | 158.2 | 155.3 | 148.0 | 94% |
| Q8_0 | 17408 | 5120 | 160.5 | 159.0 | 148.0 | 92% |
| Q4_K | 5120 | 248320 | 1257.6 | 1257.8 | 1117.4 | 89% |
| Q6_K | 5120 | 248320 | 1673.5 | 1673.8 | 1629.6 | 97% |

Large dense shapes run at 80–97% of the streaming floor, except Q4_K and Q5_K at large K
(17408): 67% and 58%, and slow even hot, so not memory-bound there. Those two are the
formats launched with 64-thread workgroups, measured as best only on Ornith's expert shapes
(§3.5). Small shapes (M ≤ 1024, or the 48-row F32 `ssm_alpha`) are bounded by the ~4 µs
launch cost, not by bytes.

Two candidate causes of the Q4_K/Q5_K gap at K = 17408 were measured (with AMDGPU.jl
v2.8.0 plus the `launch_config` fix, §3.12; `kquant_wg.log`, `kquant_fma_ab_*.log`):

- **Workgroup size** (`bench/remeasure/kquant_wg.jl`): 64, 128 and 256 threads are within
  1% of each other on every shape, dense and expert. Not the cause.
- **Plain versus fused accumulation.** `AffineMin` accumulates the inner dot with separate
  multiply and add, the other rules with `muladd`. Fusing it
  (`kquant_fma_variant.diff`) cuts K = 17408 by 15% (Q4_K 118.4 → 101.3 µs cold) and 13%
  (Q5_K 166.2 → 145.1), changes the dense shapes at K ≤ 12288 by −8% to +5%, and makes
  Ornith-35B's eight-slot expert launches 2.3× slower cold (12.2 → 28.8 µs and
  12.4 → 28.4 µs) while their hot times stay put. The fused kernel uses fewer registers
  (95 versus 100 VGPRs), raising occupancy from 12 to 16 waves; why that hurts the expert
  pattern is not established. Not shipped: Ornith's experts are most of its decode time.
  Fusing only the per-sub-group combine and min terms changes nothing.

### 3.12 An intermittent device trap introduced by AMDGPU.jl #1115

On AMDGPU.jl master, the ThinkingCap-27B survey (§3.11) aborts in most runs with a GPU
kernel exception raised partway through a timing loop: thousands of identical
`matvec_gather!` launches of a dense Q4_K tensor, one of which fails a bounds check (the
two checked reads in the compiled kernel are `ids[slot + 1]` and each block's first weight
read). The same launch, buffers and ids succeed before and after it; no ECC errors are
reported (`ras/umc_err_count` is 0); every correctness check in the same runs passes. A
loop of the same launches alone (200 000 of them) does not trap: it needs the survey's
history of loading and freeing hundreds of tensors first. The survey now synchronizes and
checks the device's exception flag after each step (`checkpoint`), since AMDGPU.jl reports
a trap at the next launch, whichever kernel that is.

Surveys of ThinkingCap-27B that trapped, by AMDGPU.jl build, each in its own process with
the same dependencies (`bench/results/2026-10-12-formats/trap_ab/`):

| AMDGPU.jl | trapped |
|---|---|
| v2.8.0 (registered) | 0 of 10 |
| v2.8.0 plus only the `launch_config` boxing fix | 0 of 10 |
| f0d05021, the commit before #1115 | 0 of 10 |
| 2b298097, #1115 "Launch args no tuple limits" | 3 of 10 |
| 6f37fdfb, fd7292e1 (later commits) | 2 of 7 each |
| master (8e8e3fe3) | 6 of 8 |
| master with the launch argument boxes forced onto the heap (`heap_boxes_patch.diff`) | 9 of 10 |

So #1115 introduced it, and neither of its two obvious candidates is the cause on its own:
the `launch_config` boxing fix (clean when backported alone) and the stack allocation of
the launch argument boxes (still trapping with heap boxes; the compiled launch path also
fills the boxes before `hipModuleLaunchKernel` and keeps them live across it). What
remains is #1115's restructured launch path: KernelAbstractions launches calling
`Runtime.launch_tuple` with a `prepend(ctx, args)` tuple, and the tuple-based argument
conversion in `hip-execution.jl` and `@roc`. The mechanism is not identified. A `git
bisect` with three clean runs per verdict was misled by the lower trap rate of
intermediate commits and blamed #1116; ten runs per commit were needed.

The project's `test/` and `bench/` environments track AMDGPU.jl master for #1115's
launch-cost fix (§3.1). v2.8.0 with only the `launch_config` fix backported has the same
launch cost and has not trapped.

### 3.13 Startup

`bench/remeasure/startup.jl` times each phase of a fresh process, `bench/remeasure/ttft.jl`
(run under `time`) the whole of it up to the first token. The weights come from SATA SSDs
(about 500 MB/s here), so reading a 14–17 GB file that is not in the page cache takes
about 30 s, which nothing below affects; with 30 GB of memory, one model's file at a time
stays cached, and not always all of it (the runs below that started with part of the file
on disk took 25–55 s, with or without the changes).

**Loading.** `load_model` copies each weight from the mapped file into one of two reused
64 MiB host buffers and from there to the device (`WeightLoader` in `src/gguf_bridge.jl`):
no copy of the whole model is made in host memory. Device copies straight from the mapped
pages were as fast (14.2 GB in 1.15–1.6 s) but stalled a process that loaded models after
a large one had run (the main thread spinning in a HIP call, the GPU idle; the same test
sequence passed with the host-copy loader and with the staging buffers); the cause was not
identified. Copying a 26B from the page cache takes 2.9 s.

**Compilation.** The AMDGPU extension's precompile workload loads each recipe's synthetic
GGUF files (`synthetic_ggufs` beside each recipe, built by `synthetic_gguf` in
`src/synthetic.jl`: small sizes, every quantized format in each weight's place) and runs 66
token steps on them, when the system has a usable GPU. Compile-related time of a fresh
process (`load_model`'s compilation, `ModelState`, the first step, the first `greedy!` and
position 64, where attention takes a second chunk), without and with the workload:

| model | without | with |
|---|---|---|
| gemma-4-26B-A4B | 18.1 s | 9.6 s |
| Qwen3.8-27B | 22.2 s | 14.5 s |
| gemma-4-31B | 13.9 s | 8.2 s |

What remains is specialized on the model's sizes: `--trace-compile` of a 26B start lists
mostly kernel launches whose types carry the sizes (`Val` arguments, static workgroup
sizes, the cache size `nctx`) and methods on the model's own layer types
(`Attention{AttentionSpec(hd=256, ...)}`), which a synthetic model cannot produce, plus the
GPU code generation for those kernels. GPUCompiler's `disk_cache` stores only kernels whose
inferred code comes from a package image (`cache_file` in its `src/execution.jl`), so it
does not cover these either. The workload adds about 35 s to the extension's
precompilation.

**Overlap.** `load_model` (`warm = true`) allocates and zeroes the weights, then runs the
launches of one token step of a throwaway state with the caller's `nctx` and cache formats on
another thread while the copies run, and records that step's graph after them (a HIP
stream capture forbids other threads' copies).

Time to first token, four threads, the runs with the file (nearly) all in the page cache
(llama.cpp's HIP build, `llama-simple -n 1`, for comparison):

| model | before (workload only) | `load_model` as above | llama.cpp HIP |
|---|---|---|---|
| gemma-4-26B-A4B | 25.8 s | 13.4 s | 2.9–3.2 s |
| gemma-4-31B | 24.8 s | 12.2–12.4 s | 4.0–4.3 s |
| Qwen3.8-27B | 31.3–32.9 s | 17.1–19.2 s | 3.8–4.0 s |

With one Julia thread the 26B takes 15.5 s. Of the 26B's 13.4 s, 2.3 s is loading the
packages and most of the rest is the step's compilation; llama.cpp ships compiled kernels.

### 3.14 Freed memory and zeroed uploads

A ROCm bug on the R9700 (gfx1201): after a large amount of written device memory is freed
through HIP's stream-ordered allocator, small buffers uploaded from pageable host memory
read back correctly at first, then all of them turn to zeros at once. Nothing reports an
error. It reproduces in plain HIP C++ with no Julia involved
(`bench/remeasure/rocm_free_repro.cpp`; the Julia form is `rocm_free_repro.jl`).
`settle_frees!` (below) prevents it; why it does is not known.

**The sequence.** `hipMallocAsync` 4 × 256 MiB, write them (`hipMemsetD32Async`, or a
copy), `hipFreeAsync` them, synchronize. Then allocate 20 buffers of 1200·k bytes
(k = 1…20) from the same pool and upload each from a `malloc`'d host array
(`hipMemcpyHtoDAsync`). Every buffer reads back correctly after its own upload, until the
upload of buffer 14 (16 800 bytes, the first one over 16 KiB): it zeroes buffers 1–13, which
are all of the memory allocated so far (offsets 0x100–0x1bf00 of a new allocation, about
112 KB). Buffer 14 and the later ones keep their data, and a buffer uploaded again
afterwards keeps it too (`rocm_free_when.cpp` prints the state after each upload). The
zeros are in device memory: kernels read them, a read into pinned host memory reads them,
and buffers filled with a pattern before their upload also end up zero, so the upload
writes zeros or its data never lands. The value written into the freed memory (1.5) never
appears.

**What decides it** (C++ reproducer, 3–20 runs each; "fails" = buffers 1–13 zero):

| variant | result |
|---|---|
| as above | fails, every run |
| the 1 GiB allocated but never written | passes |
| the 1 GiB not freed | passes |
| `hipMalloc` / `hipFree` instead of the stream-ordered pool | passes |
| upload from `hipHostMalloc` (pinned) memory | passes |
| synchronize after every upload | fails |
| the 1 GiB written by a copy instead of a memset | fails (2 of 3) |
| no 4-byte memset before the uploads | fails |
| copies kept off the DMA engine (`HSA_ENABLE_SDMA=0`) | fails |
| one 4 KiB `hipHostMalloc`/`hipHostFree` after the frees | passes |
| one 4 KiB `hipMalloc`/`hipFree` after the frees and a synchronize | passes |
| a 4 KiB `hipMalloc`/`hipFree` right after each free, no synchronize | fails |
| a 4 KiB `hipHostMalloc`/`hipHostFree` right after each free | passes |
| HIP's API log on (`AMD_LOG_LEVEL=3`) | passes (timing) |

In Julia (`rocm_free_repro.jl`, through AMDGPU.jl) it needs a synchronize after the frees to
fail reliably (7 of 10 runs with it); without one it failed 0 of 10 when AnviLLM was loaded
first.

**Where it reproduces.** R9700 (gfx1201): ROCm 7.1.0 (Ubuntu 26.04) on kernels 7.0.0-34 and
7.0.0-38; ROCm 7.2.3 (AMD's `noble` packages) on 7.0.0-38; ROCm 7.14 preview libraries on
7.0.0-38; and all three on mainline kernel 7.2.6. Radeon 860M iGPU (gfx1152): passes with
ROCm 7.1 and 7.14 on 7.0.0-34, and with ROCm 7.2.4 on 7.2.8, so an iGPU cannot test a fix.

**How it showed up here.** A test item running after the 26B test item failed with its
inputs zero: the 26B item frees about 16 GB, HIP returns much of it to the driver (the pool
releases freed memory when the freed bytes exceed the used ones, whatever the release
threshold), and the next item's small uploads hit the sequence above. The kernel launch was
blamed at first because the zeroing coincided with loading a new kernel module; it also
happened during a garbage collection, and in an idle process polling the buffers. The
recorded-graph commit changed the test sequence enough that the failure stopped (6 of 10
runs before it, 0 of 10 after) without changing its cause.

**Hypotheses, none verified.**
- Stale GPU address translations: the pool hands out the freed virtual range again (seen in
  the addresses), the GPU still translates it to the old pages, uploads and reads agree with
  each other, and whatever the first staged copy over 16 KiB does flushes the translations,
  after which the new pages (zero) show. Never-written memory has no cached translations,
  which fits the passing "never written" variant; new mappings (a pinned or device
  allocation) would flush early, which fits the passing flushes. It does not explain why a
  device allocation right after each free does not help.
- State inside HIP's copy path: pageable copies over 16 KiB take a different staging path
  (`DmaBlitManager::getBuffer` in CLR's `rocblit.cpp`) than smaller ones (`sdmaCopyThreshold_`
  from `GPU_FORCE_BLIT_COPY_SIZE`); the first use of that path after the release may reset or
  reuse something that aliases the new buffers.
- Release timing: CLR's `MemoryPool::FreeMemory` (`hip_mempool_impl.cpp`) releases free
  allocations to the device allocator from inside a later free; the bug needs the frees to
  have completed (the synchronize), which suggests the release itself matters.

**Next experiments, if this is picked up.** Build CLR from `rocm-systems` with logging around
`EraseAllocation`, the staging buffer acquisition and the >16 KiB path, and record which
allocations and mappings happen between the frees and buffer 14's upload; vary the
threshold with `GPU_FORCE_BLIT_COPY_SIZE` and the staging size with
`GPU_STAGING_BUFFER_SIZE` and see whether the failing upload moves; check with the amdgpu
driver's TLB-flush tracepoints (needs root) whether a flush coincides with buffer 14's
upload; try `hipMemPoolTrimTo` and a pool with `hipMemPoolAttrReleaseThreshold` raised, to
see whether the release-on-free path is required.

**What AnviLLM does.** `settle_frees!(backend)` synchronizes the device and makes one 4 KiB
pinned host allocation and free (about 0.1 ms; nothing on other backends). `release!` calls
it after freeing a state, and `load_model` before uploading anything. It is measured to
prevent the zeroing in the sequence above (0 of 10 runs, 7 of 10 without). It does not cover
memory the garbage collector frees later at an arbitrary point, such as a model that is
dropped while another is loaded and used. Adding it to AMDGPU.jl's own free path would
cover every free, but costs 90–100 µs per free (15 µs without), and the variant without a
synchronize (a device allocation after each free) does not prevent the bug, so it was not
proposed there.

### 3.15 Quantized matrix products for prompt chunks

`matmul!` (`src/quant/matmul.jl`) multiplies a quantized weight matrix by T tokens'
activations on the WMMA units. It handles every format through the same decode description
the matvec uses (`chunk_values!`), with no per-format code. llama.cpp's prompt processing,
the target, on this card (`llama-bench -p`, HIP build):

| model | 512-token prompt | 2048-token prompt |
|---|---|---|
| gemma-4-26B-A4B | 2477 tokens/s | 2387 |
| gemma-4-31B | 645 | 604 |
| Qwen3.8-27B | 1020 | 1012 |

The 31B's figure is about 40 TFLOP/s over the whole model. `mma_tile` itself reaches
172 TFLOP/s on registers (8 independent accumulators per wavefront).

**Structure.** The activations are first converted, once per product, into their `Float16`
parts in pass order (`mm_pack_kernel!`, 0.04–0.13 ms). A workgroup takes 64 weight rows and
128 tokens, eight wavefronts of 32 rows × 32 tokens (4 accumulator tiles each; see
"Wavefront layout" below). It works through K in passes of 128 values with one part and 64
with two (see "Pass length"). Each pass dequantizes its rows' chunks into local memory
as `Float16` parts, and the wavefronts read their tokens' fragments straight from the packed
activations, one 16-byte load each. Within a pass a chunk's values are stored together and
the activations are packed in the same order. So a pass needs no particular arrangement of
a format's values along K: Q6_K's chunks, which interleave across 128 values, need no
special case.

**What each step bought** (31B `attn_q`, Q4_0, 8192 × 5376, 512 tokens, 1 part):

| version | time | TFLOP/s |
|---|---|---|
| matvec once per token | 13.6 ms | 3.3 |
| 64 × 32 tiles, Float32 tiles in local memory, activations staged per workgroup | 16.1 ms | 2.8 |
| 64 × 128 tiles, Float16 parts in local memory | 6.9 ms | 6.5 |
| activations converted once, fragments read from the packed copy | 1.06 ms | 42 |

Switching parts of the second-to-last version off showed where its time went: staging the
activations 4.4 ms, the multiplies 0.6 ms, dequantization 0.2 ms. Every one of the 128 row
tiles had re-read and re-converted the same activations. In the current version
dequantization is mostly hidden behind the multiplies, which take most of the time
(1.05 ms with dequantization off). Two changes did not help: 128 rows per workgroup (−8% to
+3%), and dropping the per-pass sum with one part (fewer registers, 198 instead of 245, but
1.27 ms instead of 1.06).

Single products with 4 wavefronts of 32 rows × 64 tokens (the layout before the one below),
512 tokens:

| weight | 1 part | 2 parts |
|---|---|---|
| 31B `attn_q` (Q4_0, 8192 × 5376) | 1.06 ms, 42 TFLOP/s | 1.91 ms, 23 |
| 31B `ffn_down` (Q4_0, 5376 × 21504) | 3.56 ms, 33 | 5.58 ms, 21 |
| Qwen `ffn_down` (Q5_K, 5120 × 17408) | 2.70 ms, 34 | 4.13 ms, 22 |
| Qwen `ffn_gate` (Q4_K, 17408 × 5120) | 2.42 ms, 38 | 3.86 ms, 24 |

**Wavefront layout.** All of a 512-token chunk's products on the 31B (30 TFLOP), by rows
per workgroup and 16-token tiles per wavefront (`MM_NTW`); every layout gave the same
bits:

| rows, token tiles | wavefronts | 1 part | 2 parts |
|---|---|---|---|
| 64, 4 | 4 | 854 ms, 35 TFLOP/s | 1623 ms, 18.5 |
| **64, 2** | **8** | **518 ms, 58** | **1200 ms, 25** |
| 64, 1 | 16 | 587 ms, 51 | 1535 ms, 20 |
| 128, 2 | 16 | 549 ms, 55 | 1247 ms, 24 |
| 128, 4 | 8 | 801 ms, 38 | 1486 ms, 20 |
| 128, 1 | 32 | 724 ms, 41 | 1811 ms, 17 |

In its machine code the 4-tile layout issues a pass's 16 activation loads, then waits on
them before its 32 multiplies, and uses about 245 registers per lane (occupancy 5–6). Why
the 2-tile layout does better was not examined; more wavefronts to hide those waits is the
likely reason.

**Pass length.** All of a 512-token chunk's products on the 31B with the 8-wavefront layout:

| pass | 1 part | 2 parts |
|---|---|---|
| 64 values | 518 ms | **1200 ms** |
| 128 values | **464 ms**, and 414 ms in a later session | 1250 ms |

The two measurements of 128-value passes with one part were 464 and 414 ms in separate
sessions, more than the 2% between runs within a session; the cause was not found. The
largest 2-part error grew from 2.3e-6 to 3.0e-6 (Q5_K, K = 17408) with 128-value passes. 256 tokens
per workgroup instead of 128 (16 wavefronts) measured 404 ms with one part and 1158 ms with
two, against 414 and 1171 with 128 in another session: inside the variation between
sessions, so not adopted.The kernel uses 240–253 registers per lane (occupancy 5–6) and reports 260 bytes of
scratch. Whether that scratch is only the bounds-error path has not been checked.

**Precision.** With 2 parts every input is split into its `Float16` rounding and remainder
(about 22 significant bits) and the tiles multiply three part pairs. With 1 part they
multiply once. Errors against a Float64 product of the same dequantized rows, largest over
the output relative to its largest value, T = 37:

| format (K) | 1 part | 2 parts, one sum over K (first version) | 2 parts, sum restarted per pass | matvec |
|---|---|---|---|---|
| Q4_K (512) | 3.0e-4 | 2.3e-6 | 4.1e-7 | 3.9e-7 |
| Q8_0 (5120) | 3.6e-4 | 2.1e-5 | 9.2e-7 | 1.3e-7 |
| Q5_K (17408) | 4.4e-4 | 9.3e-5 | 2.3e-6 | 5.6e-7 |

With one sum carried through `mma_tile` over all of K, the error grew in proportion to K.
Restarting the sum every pass and adding the passes in ordinary `Float32` removed that
growth, so `mma_tile`'s own accumulation loses accuracy over long chains (whether it
truncates was not checked). Multiplying the weights by 2^10 before the split, in case small
weights lost bits as `Float16` subnormals, changed nothing.

**Scratch, not allocations.** `matmul!` takes its packed-activation buffer from the caller
(`packed`, sized by `matmul_scratch_length`). Allocating and freeing it on every call
triggers the bug of §3.14 for whatever is uploaded next. The test item for `matmul!`
failed 4 of 4 runs from its own freed reference buffers until it called `settle_frees!`.

**Where a product's time goes** (Qwen3.8-27B's Q4_K 17408 × 5120 at 512 tokens, 1 part,
random inputs, one session): the kernel 1.46–1.51 ms; with the dequantizing replaced by a
constant fill 1.26 ms; without the tile multiplies (dequantizing only) 0.46 ms. Variants
that did not help, all with the same results:

| variant | time |
|---|---|
| wavefronts of 64 rows × 32 tokens (4 row tiles), workgroups 64 × 128 | 1.54 ms |
| the same, workgroups 128 × 128 | 1.66 ms |
| workgroups 64 × 64 (4 wavefronts) | 1.57 ms |
| 16-byte local-memory reads of the weight fragments | 1.48 ms |
| a pass's activation fragments loaded before its dequantizing | 1.52 ms |
| two local-memory buffers, dequantizing the next pass during the multiplies (all of Qwen's products: 502 against 426–439 ms) | |

The compiled kernel uses 197 registers (occupancy 7 per SIMD); the multiplies of a pass
issue all 16 of its activation loads, then the 32 tile multiplies. Why the multiply phase
runs at about 87 TFLOP/s against `mma_tile`'s 172 from registers is not known.

**The next pass's weights loaded ahead.** `chunk_values!` is `chunk_store!` of `chunk_load`:
the kernel loads the next pass's chunks into registers (`mm_loads`) before multiplying the
current pass, and decodes them into local memory (`mm_stores!`) after it. Qwen3.8-27B's
products at 512 tokens with one part, one session, results bit-identical:

| weight | loaded during the pass | loaded ahead |
|---|---|---|
| Q4_K 12288 × 5120 | 1.069 ms | 0.989 |
| Q4_K 17408 × 5120 | 1.514 ms | 1.351 |
| Q4_K 5120 × 17408 | 1.611 ms | 1.444 |
| Q6_K 17408 × 5120 | 1.516 ms | 1.339 |
| Q6_K 10240 × 5120 | 0.868 ms | 0.774 |
| Q6_K 6144 × 5120 | 0.531 ms | 0.484 |
| Q6_K 5120 × 17408 | 1.571 ms | 1.420 |
| Q8_0 6144 × 5120 | 0.424 ms | 0.449 |
| Q8_0 10240 × 5120 | 0.698 ms | 0.734 |
| Q8_0 5120 × 6144 | 0.439 ms | 0.467 |

Q8_0 is 5–6% slower this way; both compile to about 200 registers at occupancy 7, and why
Q8_0 differs is not known. Over Qwen3.8-27B's products the K-quants dominate.

**Chunk size and llama.cpp's batch** (Qwen3.8-27B, one part, tokens/s; llama.cpp
`llama-bench -b 2048 -ub <batch> -mmp 0`, its prompt in micro-batches of `-ub`):

| chunk or `-ub` | AnviLLM, 512 tokens | llama.cpp, 512 | AnviLLM, 2048 tokens | llama.cpp, 2048 |
|---|---|---|---|---|
| 256 | 959 | | 941 | |
| 512 (before loading ahead) | 1014 | 1016 | 992 | 1010 |
| 1024 (before loading ahead) | | 1028 | 1022 | 1053 |
| 2048 (before loading ahead) | | 1023 | 1026 | 1052 |
| 512 | 1080 | 1016 | 1061 | 1010 |
| 2048 | | 1023 | 1094 | 1052 |

Enqueueing a 512-token chunk takes the host 3.4–3.8 ms against 510 ms on the device, so the
launches never wait for the host.

**8-bit integer products** (measured, not adopted): RDNA4's 16×16×16 `iu8` tile multiply
runs at 334 TOPS from registers against 168 TFLOP/s for `Float16` (same benchmark, four
independent sums per wavefront). A product kernel on that instruction
(bench/remeasure/int8_product_proto.jl: int8 weights and activations, a scale per row and
per token for each 32 values, sums in `Int32` per 32 values then scaled into `Float32`;
within 9e-8 of a Float64 product) took, on the 17408 × 5120 × 512 shape above:

| variant | time |
|---|---|
| as written | 3.22 ms |
| without the per-32 scaling (wrong sums: the floor of the multiplies and loads) | 2.53 ms |
| fragments read as unchecked 8-byte loads | 9.13 ms |

against 1.46–1.51 ms for `matmul!` with one `Float16` part. Each block of 32 values costs a
conversion, a multiply and an add per sum on top of the two tile multiplies, and the
staged weights need no decoding here (a real format would add it).

### 3.16 Prompt chunks

`prefill!(st, m, tokens, pos)` runs a prompt `chunk` positions at a time, for states made
with `ModelState(m, to_device; chunk, prefill_parts)`. It covers models built from
`Attention` and `GLU` blocks (gemma-4 31B). The steps of a chunk mirror `forward!`:
- the embedding rows of the chunk's tokens;
- per sublayer, the first products (`matmul!`), the middle, the tail product, and
  `residual_norm!` over the chunk's columns;
- the output head for the last token only.

The attention middle writes each projection into its rows of an R × T matrix (`matmul!`'s
`ldy`, `yoff`). `attn_heads!` then normalizes, rotates and caches every token's heads, and
`chunk_attention!` attends from the caches. The state is left as `forward!` over the same
tokens would leave it, so decoding continues from it.

**Sliding windows.** A chunk writes all its keys before its first position attends, so a
sliding window's ring holds `window + chunk - 1` positions instead of `window`. At
`chunk = 512` that is 511 positions more in each of the 31B's 50 sliding layers, about
410 MB with a Float16 cache (computed from the shapes, not measured). A state made without
`chunk` keeps rings of `window` slots and no chunk buffers.

**Chunk attention** (`chunk_attention!`, `src/ops.jl`). Each wavefront takes 16 query rows of
one key/value head, a row being a (token, query head) pair, so any number of query heads per
key/value head works. It goes through the keys its rows can see 16 at a time, with no
workgroup synchronization. Scores are computed as keys × queries: a lane holds 8 keys of one
row and the lane `xor 16` the other 8, so one lane exchange (`lane_xor`) gives the row's
maximum and sum for an online softmax, which rescales the running output by
`exp(m_old - m_new)`. The weights are then already in the layout of the weights × values
product's second input. Each tile's product starts from zero and is added in `Float32`. A
head of 512 dimensions is split between two wavefronts, each keeping 16 output tiles.
A first version, with 16 query rows per workgroup, 64-key blocks shared by its four
wavefronts and the softmax on 16 lanes, took 1.25–1.6 times as long. A third version, in
which the four wavefronts of a workgroup step through the same keys and stage each 16-key
tile of keys and values in local memory (values then read across keys from there, not
gathered from the cache), gave the same results and took 2.4–3.2 times as long (160–660 ms
per chunk); where that time went was not measured. Against `attention!` for each position it differs by 3.0e-6–3.6e-6
(head sizes 128–512, 2–6 query heads per key/value head, a sliding window, and contexts up
to 1000). For a head size of 512 the difference is 1.1e-5; there the chunk kernel is 1.4e-5
from a Float64 attention and `attention!` 8.7e-6.

**Accuracy on the 31B** (the test prompt in chunks of 4 or 16, the same results for both).
Columns: the largest last-token logit difference from `forward!` over the same tokens
(largest logit 26.8); the largest top-logit difference from the Float64 reference over the
32-token greedy continuation (all 32 tokens equal in every case):

| cache, parts | against `forward!` | against Float64 |
|---|---|---|
| Float32, 2 | 2.4e-4 | 1.4e-4 |
| Float32, 1 | 1.4e-2 | 1.1e-2 |
| Float16, 2 | 7.3e-3 | 4.5e-3 |
| Float16, 1 | — | 2.2e-2 |

`forward!` with a Float32 cache is 7.6e-6 from Float64, and with a Float16 cache 7.1e-3. With
a Float16 cache and 2 parts the chunk path is 30 times further from `forward!` than with a
Float32 cache. In the first layer's caches 249 of 53248 keys differ between the two paths, by
one or two `Float16` steps, the rest being equal: consistent with differences near 1e-6
changing the rounding of a cached value by a step (about 5e-4), which then propagates; not
shown beyond that.

A 1300-token prompt (longer than the 1024-position window) in chunks of 512, Float32 cache,
2 parts: last-token logits 1.4e-2 from `forward!` (largest 22), the same top token and the
same next token.

**Speed** on the 31B, `chunk = 512`, Float16 cache, random token ids, warm:

| | 512-token prompt | 2048-token prompt |
|---|---|---|
| 1 part | 983 tokens/s | 829 |
| 2 parts | 401 | 372 |
| llama.cpp (§3.15) | 645 | 604 |
| `forward!` per token | about 31 | about 31 |

A chunk at positions 0–511 with 1 part takes 521 ms: 414 ms of products and 67 ms of chunk
attention (each kind timed alone over all 60 layers, in separate sessions), 40 ms for the
rest. Chunk attention grows with
the positions a chunk attends:

| chunk from position | chunk attention | global layers (10) | sliding layers (50) |
|---|---|---|---|
| 0 | 67 ms | 15 | 52 |
| 512 | 150 ms | 36 | 113 |
| 1024 | 186 ms | 57 | 129 |
| 1536 | 207 ms | 79 | 128 |

Counting its multiply-adds, that is about 7 TFLOP/s. The weights × values product reads each
value fragment as 8 scalar loads (8 keys of one dimension, `hd` values apart in the cache).

The queries' fragments are now read with one 16-byte load each where the layout allows (`R`
and `qo` multiples of 8, as every recipe's are), instead of 8 checked loads, and each
wavefront turns its 16 × 16 value tiles through its own local memory (one 16-byte load per
lane, no barrier). Per Qwen3.8-27B attention layer (24 query heads of 256, 4 key/value
heads), 512 positions, by the chunk's first position, results bit-identical:

| from position | before | values staged | and queries in one load |
|---|---|---|---|
| 0 | 0.77 ms | 0.55 | 0.38 |
| 512 | 1.64 ms | 1.41 | 0.78 |
| 1024 | 2.35 ms | 2.17 | 1.21 |
| 1536 | 3.21 ms | 3.04 | 1.59 |

Qwen3.8-27B prompts went from 986 to 1003 tokens/s at 512 tokens and from 941 to 977 at
2048 (1 part; llama.cpp 1020 and 1012).

Chunk attention takes `prefill_parts` parts of its inputs too (`chunk_attention!`'s `parts`):
with one, 0.31 against 0.38 ms from position 0 and 1.36 against 1.64 from 1536, its output
5.4e-3–5.8e-3 (relative to the largest value) from two parts'.

Each lane keeps its query row's fragments (`HD ÷ 16` tiles of its `parts`) for all of the
row's keys instead of reading them for every 16 keys: per Qwen3.8-27B layer, one part,
bit-identical, measured in one session:

| from position | queries read per 16 keys | queries kept |
|---|---|---|
| 0 | 0.33 ms | 0.26 |
| 512 | 0.73 ms | 0.56 |
| 1024 | 1.19 ms | 0.87 |
| 1536 | 1.65 ms | 1.22 |

`ModelState`'s `prefill_parts` is 1 by default: the faster choice, faster than llama.cpp's
prompt path on gemma-4-31B and gemma-4-26B-A4B, and still giving the Float64 reference's
greedy continuation on every test prompt (§3.16–3.18). Two parts remain for comparing a
prompt's logits or states with `forward!` or a reference (about 1e-4 from `forward!` against
1e-2), and for a mixture of experts that must route as `forward!` does.

### 3.17 Prompt chunks through experts

A `MoE` block runs a chunk as: the router's products for every token (`matmul!`, always 2
parts, since they choose the experts), `route_topk!` per column, then `expert_slots!` (one
workgroup) groups the `k × T` assignments by expert, in token order within an expert, and
lists runs of at most `tn` slots of one expert (32 when an expert averages at most 16 slots, else
`MM_TN_E = 64`). `matmul_experts!` is `mm_kernel!` over that list, with one 16-token tile per
wavefront (`MM_NTW_E = 1`): each workgroup column takes one run, reads its expert's rows (`e × M` rows
into the stacked weights) and its tokens' packed activations (gathered by token for the
first product, in slot order for the second). `moe_combine!` sums each token's `k` outputs
with their routing weights. `Parallel` runs both branches over the chunk and `norm_add!`
over columns. Without `mma_tile` a `MoE` runs the chunk one position at a time
(`moe_column!`, the same operations as `forward!`).

`matmul_experts!` equals `matmul!` on each expert's slice exactly (both parts, gathered and
not). On gemma-4-26B-A4B, the 13-token test prompt, then the 32-token greedy continuation:

| cache, parts | last logits from `forward!` | top logits from the Float64 reference | continuation |
|---|---|---|---|
| Float32, 2 | 9.7e-5 | 1.9e-5 | equal |
| Float16, 2 | 5.2e-3 | 3.4e-2 | equal |
| Float32, 1 | 1.2e-2 | 0.37 | equal |
| Float16, 1 | 4.9e-2 | 0.37 | equal |

With 1 part the dense products' rounding changes some tokens' choice of experts: on a
300-token random prompt, 16 of 64 tokens chose a different set of 8 experts in the last
layer than with 2 parts, and the last logits moved by up to 7.2 (largest 25). The values
entering the products are not near `Float16`'s range limits (largest 77; 1.4% of the
experts' inputs below the normal range). llama.cpp's prompt path rounds activations to 8
bits, coarser than one `Float16` part.

**Speed** on the 26B, `chunk = 512`, Float16 cache, random token ids, warm, median of 3:

| | 512-token prompt | 2048-token prompt |
|---|---|---|
| 1 part | 3544 tokens/s | 2991 |
| 2 parts | 2000 | 1831 |
| llama.cpp HIP (`-p`) | 2477 | 2387 |

### 3.18 Prompt chunks through delta nets

A `GatedDeltaNet` runs a chunk with its projections as `matmul!`, then:

- `conv_chunk!`: one lane per position and channel (a position's inputs are all known, so
  positions need no order), then one lane per channel for the new state; equal to
  `conv_step!` position by position, bit for bit. 0.235 ms per layer when one lane took a
  channel through the chunk's 512 positions in order, 0.165 ms this way.
- the queries' and keys' `l2norm!` over the whole chunk at once.
- `delta_chunk!`: the delta rule position by position. A workgroup takes 32 value columns of
  one head, 8 lanes per column with 16 rows of state each in registers from the chunk's first
  position to its last; the workgroup stages 16 positions at a time in local memory (queries,
  keys, values, and the head's decay and `sigmoid(beta)` computed once per position), and a
  column's 8 partial dot products meet by lane exchanges. Measured per layer on Qwen3.8-27B
  (48 heads of 128 × 128), 512 positions:

  | layout | per layer |
  |---|---|
  | `delta_step!`'s layout looped over positions, 5 barriers per position | 1.66 ms |
  | 1 lane per column, 128 rows in registers | 24.8 ms (the tuple is put in memory, through a host call) |
  | 8 lanes per column, lane exchanges, inputs from device memory | 3.27 ms |
  | the same, the next position's inputs loaded ahead | 2.15 ms |
  | 8 lanes per column, 16 positions staged in local memory | 1.49 ms |
  | the same, sums of halves in the dot products | 1.32 ms (10 runs; the rows above 5 runs, in another session) |
  | the same, the staged rows read without bounds checks | 1.22 ms (against 1.36 in the same session) |
  | the same, the lane exchanges by DPP (`row_xmask`) instead of `ds_bpermute` (random inputs of the same shapes) | 1.15 ms (against 1.23, bit-identical) |
  | block by block (the WY form, blocks of 16 positions; Float32 arithmetic, random inputs of the same shapes; 1.17 ms for the kernel above on the same inputs) | 2.82 ms |
  | 4 lanes per column (32 rows) / 16 lanes (8 rows) | 1.74 ms / 2.8 ms |
  | 4 columns per lane | 1.67 ms (the tuples are put in memory, through a host call) |

  Without the lane exchanges the staged kernel took 1.35 ms; without the exponentials 1.46
  ms against 2.13 (before they were computed once per position): the remaining time is
  neither. Its multiply-adds come to about 2 TFLOP/s.

  The kernel in use drops the local-memory staging. A first kernel (`delta_gates_kernel!`)
  converts every position's `alpha` and `beta` into the decay and `sigmoid(beta)`; then a
  workgroup takes 32 value columns of one head, 8 lanes per column with 16 rows of state each
  (rows `lane`, `lane + 8`, ...), and each lane reads its rows of the position's queries and
  keys straight from device memory, with no barrier; the dot products are chains of fused
  multiply-adds. 0.47 ms per layer on the same shapes (1.17 ms for the staged kernel), the
  chunk's outputs within 1.5e-8 of it. The reads are unchecked (`@inbounds`): with the
  bounds checks the same kernel took 1.59 ms, each read a branch of its own. A 512-token chunk
  on Qwen3.8-27B went from 467 to 434 ms, on Ornith-1.5-35B-A3B from 148 to 134. llama.cpp's
  Vulkan `gated_delta_net` does the same per-position structure (8 lanes per column, inputs
  read per position, no local memory) in 0.27 ms per layer.

  The block form: per block of 16 positions, a workgroup builds `β_t e^{c_t - c_i} k_t·k_i` and
  `e^{c_t - c_i} q_t·k_i` (16 × 16), the state's products `S₀ᵀk_t` and `S₀ᵀq_t`, solves the
  triangular system for the block's updates one lane per column, then forms the outputs and
  the new state (all decays `e^{c_t - c_i} ≤ 1`). Its results were within 3e-7 of
  `delta_step!`. Per layer: 2.82 ms; without the 16 × 16 matrices 2.91, without the state's
  products 1.98, without the new state 2.55, without all three 0.86 (staging, the solve and
  the outputs alone). In Float32 the block form does as much arithmetic as the position-by-
  position kernel plus serial work per block; it can only gain with the state's products on
  the tile multiplies, the state split into `Float16` parts.
- the gated norm over the chunk, reading the output gate `z` from each position's column of
  projections (`rmsnorm!`'s `gate_cols`) instead of a copy of it.

A `GLU`'s last product forms `act.(gate, up)` as it converts its input (`matmul!`'s `pair`),
instead of a pass over the chunk writing them first (0.19 ms per layer on Qwen3.8-27B).

On Qwen3.8-27B, the 12-token test prompt, then the 32-token greedy continuation:

| cache, parts | last logits from `forward!` | top logits from the Float64 reference | continuation |
|---|---|---|---|
| Float32, 2 | 1.2e-4 | 4.4e-5 | equal |
| Float16, 2 | 6.7e-4 | 6.3e-4 | equal |
| Float16, 1 | 4.1e-3 | 1.4e-3 | equal |

**Speed** on Qwen3.8-27B, `chunk = 512`, Float16 cache, random token ids, warm, median of 3:

| | 512-token prompt | 2048-token prompt |
|---|---|---|
| 1 part | 971 tokens/s | 928 |
| 2 parts | 442 | 431 |
| llama.cpp HIP (`-p`) | 1020 | 1012 |

A 512-token chunk with 1 part took 531 ms: 384 ms of products (71 TFLOP/s), 72 ms of
`delta_chunk!` (48 layers), 20 ms of residual norms (128), 12 ms of the GLU activations
(since folded into the products), 21 ms of the delta nets' other operations, 18 ms of
attention (16 layers).

### 3.19 Decode kernels against llama.cpp's ops

`bench/remeasure/kernel_times.jl` times every kernel of a decode step with HIP events around
its launch (the step launched directly, behind a 30 ms kernel so the launches are queued
first). The events add 4.5–6 µs to each launch; that cost, taken from the step time of
recorded steps, is subtracted ("net"). llama.cpp's side is `GGML_VK_PERF_LOGGER=1
llama-bench -p 0 -n 32` summarized by `bench/remeasure/vk_perflog_ops.sh`, its logger's cost
(0.6–0.8 µs per dispatch, from `llama-bench` without it) subtracted the same way. µs per
token, R9700, llama.cpp f280b26:

| | AnviLLM | llama.cpp Vulkan |
|:--|--:|--:|
| Ornith-1.5-35B-A3B, whole step | 7044 (626 launches) | 7634 (1483 dispatches) |
| experts' gate+up (Q4_K) | 835 | 839 |
| experts' down with routing weights and the sum over experts | 683 | 848 (with MULTI_ADD) |
| output (Q6_K, 248320 rows) | 694 | 686 |
| Muse Glimmer 30B, whole step | 30486 | 29499 |
| gate+up (Q4_K, 6656 → 2 × 19968) | 13520 | 12475 |
| down (Q6_K, 26 layers) | 5092 | 4754 |
| norms, residuals, attention (sums of their kernels) | about 2090 | about 3060 |
| Qwen3.8-27B-pi, whole step | 30435 | 31240 |
| gate+up (Q4_K, 5120 → 2 × 17408) | 10991 | 11064 |

Ornith is ahead through fewer launches: llama.cpp spends about 2 ms per token on separate
elementwise dispatches (MUL, SIGMOID, GET_ROWS, MULTI_ADD, GLU, ADD, CPY, CONCAT) that
AnviLLM's junctions fold into their neighbors. Muse was behind in its dense gate+up pair,
read at 575 GB/s against llama.cpp's 623 with 32 lanes per row; 16 lanes per row with two
rows of each matrix per lane (`mv2_lanes`) takes it to 12769 µs and the model to 33.99–34.05
tokens/s (from 32.62–32.85; llama.cpp 33.90).

### 3.20 Quantized key/value caches

`cache_k`/`cache_v` (`ModelState`, `load_model`, the server's `--cache-type-k/-v`) store a
cache as ggml's 32-value blocks (`BlockRows`, `src/kvcache.jl`), written by `attn_heads!`
with the rounding of ggml's CPU quantizers and read by every attention kernel through the
same block functions. Accuracy against llama.cpp, the needle test and snapshots are in
`KV_QUANT_PLAN.md`. Qwen3.8-27B-pi on the R9700 fits 262144 positions with q8_0 keys and q4_0
values, against 176128 with f16 caches.

**Speed** (Qwen3.8-27B-pi, `bench/remeasure/longctx.jl`, tokens/s; q8_0 keys, q4_0 values):

| | 8K | 32K | 64K | 128K |
|:--|--:|--:|--:|--:|
| prompt, f16 | 1046 | 914 | 782 | 610 |
| prompt, q8_0/q4_0 | 1038 | 897 | 760 | 585 |
| decode, f16 | 32.3 | 29.8 | 27.1 | 22.7 |
| decode, q8_0/q4_0 | 32.0 | 29.3 | 26.4 | 22.1 |

Decode is within 3% of f16, the prompt within 1% at 8K and 4% at 128K. The prompt's
`chunk_attention!` reads block caches through staging (`staging`, buffers of the state's
prompt chunks): `STAGE_POSITIONS` (4096) positions of both caches at a time turned into
`Float16` (0.8 ms per cache for all of 130000 positions), attended as `Float16` caches, and
the ranges' results merged. Over 512 tokens at position 130000 with one part, as prompts take
it: 32 ms for q4_0 and q8_0 staged, against 114 and 99 read directly and 29–30 with f16
caches of the same values (41 with f16 caches of zeros). The merge has to come after a
launch's key loop: a kernel that carried the previous range's maximum, sum and output into
the loop took 243–256 vector registers against 238 and was 45–70% slower over the same keys
(why, beyond the registers, not measured). Staging rounds a range's weights against that
range's maximum: at 130000 positions the staged output's largest difference from
`attention!`'s, relative to its largest value, is 4.6e-4 against 5.9e-4 read directly, and
the perplexity (`bench/remeasure/ppl.jl` on the text of `KV_QUANT_PLAN.md`) 1.97856 at 32K and 2.22097 at 128K
against 1.97847 and 2.22138. The staging takes 30 MB for Qwen3.8-27B, as much again for its
MTP head's state; served with q4_0 caches and three proposals it fits 245760 positions.

Read directly (two parts, and decode's `attention!`): `chunk_attention!` over 512 tokens at
position 130000 with two parts takes 87 ms with f16 caches, 178 with q8_0, 231–256 with the
4-bit formats and 336–373 with the 5-bit ones, and 148 with f32, which reads values through
the same staged load as the block formats. The f16 kernel reads each lane's values with the
transposed tile load; block values are decoded into a `Float32` tile in local memory and
read back transposed. How the time divides between that staging and the decoding is not
measured (f32 also reads twice the bytes of f16). The code reading the blocks has to avoid costs
that are not visible in the source: a bounds check per byte read (the q8_0 kernel 347 KB of
code instead of 74, three times as slow, and its first call 18 s instead of 4) and, for
4-bit codes, per-value index and shift arithmetic that keeps the byte loads from merging,
64-bit integer conversions, and shifts checked for widths past 8.

### 3.21 Mistral 5 Nano on the tiered expert store (2026-12-22)

Model `Mistral-5-Nano-95B-A7B-IQ3_M.gguf` (45 GB) on the R9700 (31.86 GiB), static tier 22528 MiB,
LRU 4096 MiB, host tier 11264 MiB, calibrated expert counts, `bench/nano/accept.jl` modes `decode`
and `speed` (greedy, logits read back every step, `-t 4`). The process ran in a scope with
`MemoryMax=20G`.

**Memory** (4096 greedy tokens of lessons_07): the scope's `memory.peak` is 12.926 GiB after load
and 12.99 GiB at the end; `low`, `high`, `max`, `oom` and `oom_kill` events are all 0. File
cache is 11.525 GiB after load and 11.157 to 11.175 GiB at every 512-token report (flat), anon
1.30 to 1.38 GiB. The `speed` run (prompts of 1K and 8K tokens) peaks at 15.521 GiB with file
cache 13.4 GiB, also with zero events.

**Speed** (`speed` mode; decode passes of 64 tokens, pass 1 discarded, passes 2 and 3 listed;
the "8K" context is 8192 tokens). "same" prefills text from `src/model.jl`, "other" text from
`src/offload.jl`. The first row's prompt time includes first-use compilation.

| context | prompt | prompt tok/s | decode pass 2 tok/s | decode pass 3 tok/s |
|---|---|---|---|---|
| 1K | same | 58.3 | 50.57 | 57.83 |
| 1K | other | 214.8 | 44.56 | 54.59 |
| 8K | same | 226.0 | 47.27 | 55.53 |
| 8K | other | 224.5 | 46.03 | 41.87 |

Per decoded token:

| context, prompt, pass | ms/token | demand misses | host misses | disk reads | wait ms | sync ms | ms/token minus wait |
|---|---|---|---|---|---|---|---|
| 1K same, 2 | 19.77 | 2.8 | 2.2 | 0.6 | 4.82 | 17.41 | 14.95 |
| 1K same, 3 | 17.29 | 2.3 | 2.0 | 0.2 | 2.19 | 14.70 | 15.10 |
| 1K other, 2 | 22.44 | 6.7 | 5.8 | 1.0 | 6.34 | 20.06 | 16.10 |
| 1K other, 3 | 18.32 | 3.3 | 2.9 | 0.3 | 2.83 | 15.77 | 15.48 |
| 8K same, 2 | 21.16 | 3.6 | 3.2 | 0.5 | 4.24 | 18.42 | 16.91 |
| 8K same, 3 | 18.01 | 1.5 | 1.3 | 0.1 | 1.62 | 15.52 | 16.39 |
| 8K other, 2 | 21.72 | 4.6 | 4.0 | 0.6 | 4.76 | 19.29 | 16.96 |
| 8K other, 3 | 23.88 | 5.2 | 4.2 | 0.9 | 6.94 | 21.10 | 16.94 |

Static-tier hits are 248 to 268 per token; prefetch and prediction counters are 0. Demand waits
are 1.6 to 6.9 ms of the 17 to 24 ms per token. The remainder (15 to 17 ms) varies little with
context or prompt; the 4096-token run's totals give `sync_ns` 14.5 ms and `wait_ns` 1.36 ms per
token. The counters do not separate device compute from host launch time inside that remainder.
Pass-to-pass spread is large (41.9 to 57.8 tok/s) and follows the number of misses per token.

llama.cpp's greedy transcripts ran at 26.7 to 27.1 tok/s (`bench/nano/llamacpp/RUNS.md`) and its
server at 30.6 tok/s; every pass here is 1.4 to 1.9 times 30.6.

Strata's published single-GPU Nano base decode (upstream
`docs/benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md`, section 3A; RTX 3090 at 280 W,
Q4_K_M) is 58.34 tok/s at 512 tokens of context, 66.91 at 2K and 62.32 at 32K. This engine's
41.9 to 57.8 tok/s at 1K and 8K is below those figures in every pass. The setups differ: Strata
had 125 GiB of host RAM (51.89 GiB of experts in host memory, 76 to 84 percent of expert accesses
hit VRAM) and Q4_K_M weights; this run has a 20 GiB scope and IQ3_M weights, with part of the
experts read from disk. It is not a like-for-like comparison.

### 3.22 The few-column product's activations (2026-12-23)

`matmul_few!` (`Val(:f16x2)`, `src/quant/few.jl`) multiplies a Q4_K weight by 3 to 16 columns with
each activation as two `Float16` parts. A pass before the product (`few_pre_kernel!`, one thread
per 32 values of a column) stores the parts and the `Float32` sum of each 32 values in an `Int8`
scratch of `4 T K + 4 T (K ÷ 32)` bytes: each 8 activations as their 8 first parts and then their 8
second parts, so a lane's 32-byte load is the two operands of its tile multiplies; then the sums,
column after column. `few_kernel!` reads the parts, and takes the minimum term of a unit as the
row's 8 sub-block minimums times the stored sums of each of the lane's 8 columns, in `Float32`.
The sums are added in pairs: the error of a sum enters every output of its column. With a pair
(the gated down product) a lane issues a unit's 16 loads of parts before its first tile multiply;
without one, each sub-block's 2 before that sub-block's.

Splitting the activations inside the product kernel instead costs registers and time: that kernel
measures 222 vector registers (6 waves per SIMD) and 211.3 µs per launch on the 6656 × 19968
weight in the model.

**In the model** (Muse Glimmer 1.5 Q4_K with its drafter, `bench/dflash/verify_kernels.jl`,
`SHAPE_LABELS=1 DEPTHS=1024 VERIFY_T=16`, state `capture`; device time per launch, mean over the
launches of one verify pass):

| product (K × M) | launches | `few_kernel!` µs | `few_pre_kernel!` µs | sum µs |
|---|---|---|---|---|
| gate, up (6656 × 19968) | 104 | 170.3 | 10.5 (one per layer) | 351.1 per layer |
| down (19968 × 6656), paired | 52 | 160.5 | 15.2 | 175.7 |
| o (4096 × 6656) | 52 | 47.1 | 10.6 | 57.7 |
| output (6656 × 202048) | 1 | 1466.2 | 10.5 | 1476.7 |

A layer's gate and up products multiply the same activations, so the pass runs once for the two (`stored = true`
for up, where `few_stored` holds): its launches of 3328 sub-blocks are the 52 layers' and the output's (53).
`WALL 1024 16 capture` is 45.44 ms.

**On synthetic weights** (`bench/dflash/few_ablate.jl`, 52 copies of each weight, µs per launch):

| variant | 6656 × 19968 | 19968 × 6656, paired | 4096 × 6656 |
|---|---|---|---|
| `full` (pass and product) | 175.6 | 174.6 | 47.9 |
| `pre` | 5.1 | 8.0 | 4.8 |
| `step` | 172.3 | 179.9 | 42.6 |
| `hoist` | 181.3 | 176.4 | 40.9 |
| `stream` (weight loads only) | 132.9 | 126.4 | 31.6 |
| `stream_x` (and the activation loads) | 178.1 | 179.8 | 47.8 |

`stream_x` folds every loaded value with `xor`, so it is not a floor for the product: it costs as
much as the product itself on the two large shapes.

**`Val(:int8)`** (2026-12-24) rounds each 32 activations of a column to `Int8` with a `Float32`
scale `dx` and stores `dx` times their sum (`few_quant_kernel!`), and follows llama.cpp's
`mul_mat_q_few_wmma` for Q4_K: per sub-block two integer tile multiplies on the nibbles as loaded,
`sd += dx * Float32(c * sc)` and `sm += m * sx`; per unit `acc - dmin * sm + d * sd`. A lane of a
column past `T` loads no activations; it issues its 8 sub-blocks' loads of activations before the
first tile multiply. With one branch on that per sub-block instead, between the tile multiplies,
the kernel measured 236 vector registers (6 waves per SIMD) and 171.5 µs on the 6656 × 19968
weight at T = 16.

`Val(:int8)` is not the default: on Muse Glimmer 1.5 over six prompts (`bench/dflash/stepcheck.jl`,
1024 tokens, `DRAFT_MAX` 3, 7 and 15), its routed chunks' p99 of the relative top-2 gap difference
to plain decoding (`dgap_rel`) is 2.39e-2 against f16x2's 3.90e-4, with 49 argmax disagreements
against 2, while every one of its products stays within its derived bound.

Three rewrites of the unit that keep its products bitwise were measured against it, alternating
in one process (6 rounds, median difference): loading each chunk's quant words once for both of
its sub-blocks, and unpacking the 8 scales and minimums once per unit, compile to the same
instructions (138 registers, 10 waves), because the compiler already shares those loads and
unpackings. The `has` branch as a select on loads every lane issues takes 145 registers (9 waves)
and moves the time by shape: −0.4 µs on 6656 × 19968 and −1.7 µs on 4096 × 6656, but +1.6 µs on
19968 × 6656 at T = 16, and +2.8 to +2.9 µs there at T = 3 and 8. The run-to-run spread is 0.3 µs.

| T = 16, gfx1201 | `Val(:int8)` | `Val(:f16x2)` (`step`) | llama.cpp `mul_mat_q_few_wmma<Q4_K,false>` |
|---|---|---|---|
| vector registers | 138 | 150 | 106 |
| waves per SIMD | 10 | 9 | 12 |
| tile multiplies per unit | 16 `iu8` | 32 `f16` | 16 `iu8` |
| `v_cvt_*` | 72 | 272 | 73 |
| global loads | 41 b128 + 8 b64 | 49 b128 + 8 b64 | 25 b128 + 16 b64 |

µs per launch (`bench/dflash/few_ablate.jl`, `TS=3,8,16`; `int8` is the product alone on the
scratch the pass wrote, `int8_full` the pass and the product):

| T | 6656 × 19968 `int8` / `int8_full` / f16x2 `full` | 19968 × 6656, paired | 4096 × 6656 |
|---|---|---|---|
| 3 | 132.8 / 137.2 / 160.4 | 133.7 / 142.9 / 153.2 | 34.9 / 41.2 / 44.4 |
| 8 | 136.2 / 140.5 / 174.7 | 136.5 / 145.4 / 168.8 | 35.7 / 42.1 / 43.8 |
| 16 | 138.6 / 143.2 / 176.4 | 138.3 / 149.2 / 174.1 | 36.2 / 42.5 / 47.8 |

**BF16 weights** (2026-12-25). `matmul_few!` takes BF16 weights with `Val(:f16x2)`, in units of 256
values of a row. Per 16-value step a lane loads its row's 8 weights in one 16-byte load, widens them
to `Float32` and rounds each to one `Float16`. A BF16 value's 8 significant bits fit in `Float16`'s
11 from 2^-17 to 65280, and below 2^-17 the remainder, at most 2^-25, rounds to 0, so the second
part of the split is always 0. The one-part product is bitwise equal to the two-part one on the host
emulation and on the R9700. Two tile multiplies per step, by the activations' two parts, add
straight into the lane's sums. On a backend whose tile products split weights into `Float16` parts
(`has_mma_tile`, gfx12), loading a BF16 weight the products take (`QWeight(f, name, to_device)`, the fused
`QWeight(f, names, to_device)`, `projections`, `output_rows`, and the experts of `ExpertOffload` and `ExpertStore`
when their bytes are read from the file: at load without a store, at `fill_tiers!` for the static and host tiers, at
each miss for the disk tier) refuses a magnitude of
65504 or more, or a NaN; tables read by rows only (an untied `token_embd`, the drafter's selector tables)
are not checked, and other backends check nothing.

The drafter's BF16 products (`bench/dflash/route_products.jl`, `NAMES=conv_proj,selector`,
`bench/remeasure/dflash7b/D2r_route_bf16.log`, µs per call, the pass included on `few`):

| T | 6656 × 1664 (conv_proj) tile / cols / few | 6656 × 256 (selector) tile / cols / few |
|---|---|---|
| 3 | 138.6 / 65.7 / 64.4 | 128.7 / 46.8 / 58.8 |
| 8 | 140.2 / 155.9 / 64.8 | 134.2 / 58.2 / 59.5 |
| 16 | 130.5 / 256.9 / 65.8 | 125.2 / 75.1 / 57.4 |

The conv_proj shape takes `few` from T = 3 and the selector shape from T = 9 (`PRODUCT_ROUTES`).
The second side of each block convolution adds into the residual in the convolution kernel
(`block_conv!(…; accumulate = true)`), with no separate add.

In `bench/dflash/draft_stages.jl` (Muse Glimmer 1.5 with its drafter, d = 15, three prompts, device
busy ms per cycle at T = 16 over the 5 layers), against a run with the conv_proj products
on `:tile` and a separate add:

| stage | before | BF16 `few`, add folded |
|---|---|---|
| attn norm+conv_proj+conv | 0.808 | 0.481 |
| o product+conv+add | 0.389 | 0.342 |
| ffn norm+conv_proj+conv | 0.803 | 0.478 |
| down product+conv+add | 0.994 | 0.952 |
| sum | 2.994 | 2.253 |

The all-T mean of an unsynchronized `cycle!` goes from 41.85 to 41.13 ms, and `bench/dflash/accept.jl` (six
prompts, 1024 tokens) gives 65.38 / 75.50 / 79.95 tok/s at d = 3 / 7 / 15, from 65.11 / 74.42 / 78.64, with the same
accepted drafts per cycle (1.886 / 2.587 / 2.935).

### 3.23 DFlash verify and cycle against llama.cpp (2026-12-24)

Muse Glimmer 1.5 30B Q4_K with its drafter, six prompts, `P_MIN=0.5`, `NTOKENS=1024`,
`bench/dflash/cycle_breakdown.jl` and `accept.jl`. The verify chunk at T = 16 (the last token and
15 drafts), mean of the six prompts' medians, `cycle_breakdown.jl` at `DRAFT_MAX=15`: 45.7 ms replayed
and 47.3 ms recorded; the sweep below measures 53.1 and 54.0 ms with the earlier few-column product. With
the drafter and the other phases (11.9 ms), the T = 16 cycle is 57.7 ms replayed and 58.8 ms
recorded, against 66.9 and 67.2 ms.

Verify time at every T (two prompts, 30 rounds, mean of the prompts' medians, replayed path):

| T | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| ms before | 29.65 | 30.33 | 32.08 | 36.07 | 40.72 | 43.28 | 48.20 | 50.31 | 53.06 |
| ms now | 29.57 | 30.23 | 32.06 | 35.52 | 37.45 | 38.24 | 41.88 | 43.41 | 45.78 |

T = 1 to 3 do not use `few_kernel!` and are unchanged to 0.3 percent; T = 5 to 16 are 8 to 15
percent faster.

Decode speed of `accept.jl dflash` (mean over the six prompts) against llama.cpp's means:

| `DRAFT_MAX` | tok/s | llama.cpp tok/s | accepted drafts per cycle (AnviLLM, llama.cpp) |
|---|---|---|---|
| 3 | 62.35 | 63.69 | 1.866, 1.939 |
| 7 | 70.60 | 77.33 | 2.628, 2.723 |
| 15 | 74.97 | 81.20 | 3.070, 3.193 |

Acceptance is within 4 percent of llama.cpp's at every `DRAFT_MAX`, and the first draft equals
llama.cpp's on all 18 prompt and `DRAFT_MAX` pairs. A fixed reference-margin limit (such as 2e-3
for a near-tie) does not decide accuracy: it is not a bound on how far two valid paths differ. The
accuracy check is `bench/dflash/stepcheck.jl`. It measures, at
every step of teacher-forced paths (chunks as routed, all-`:cols` chunks, DFlash cycles verifying
against the reference tokens), the change of plain decoding's top-2 gap over its largest logit
(`dgap_rel`) and whether the path's top token is plain's. It compares every matrix product of
sampled chunks with its derived bound. The products gate on their bounds; the routed chunks gate
on the spread of the all-`:cols` pairs, a statistical comparison, not a derived bound.

The drafter's attention (`block_attention!`) runs on verify's `attention_mma_kernel!` in its block
mode, in which every row's span ends at the block's last position, then
`attention_combine_kernel!`; `block_attention_kernel!` remains for backends without `mma_tile`.
Measured with `bench/dflash/draft_stages.jl` (three prompts, `DRAFT_MAX=15`, prompt date pinned,
device busy time per draft, five layers): block attention 0.374 ms, against 2.887 and 2.901 ms
with `block_attention_kernel!` (by kernel: `attention_mma_kernel!` 0.171 ms, the combine 0.196 ms).
The draft phase falls from 9.89 to 7.47 ms (median), and the mean unsynchronized `cycle!` from
44.29 to 41.82 ms. `accept.jl dflash` (six prompts) gives 65.27 / 74.35 / 78.55 tok/s at `DRAFT_MAX`
3 / 7 / 15 (from 62.99 / 71.78 / 74.35), with the same accepted drafts per cycle (1.886 / 2.587 /
2.935) and llama.cpp at 63.69 / 77.33 / 81.20.

Verify's `attention_mma_kernel!` runs with block mode off and takes no block-end argument. At
verify's T = 16 shapes it compiles to the same machine code as without block mode (gfx1201: 101
VGPRs, 58 SGPRs, 25472 bytes of LDS, no scratch, 5 workgroups per multiprocessor), and stepcheck's
table16 rows are identical. Verify's time still depends on the drafter that runs just before it in
the cycle: with the mma-path drafter, the verify sweep (`cycle_breakdown.jl`, two prompts) measures
0.18 ms more on average over T = 2 to 16 than with `block_attention_kernel!` in the drafter (44.44
against 44.00 ms replayed at T = 16); T = 1 is unchanged. The cause (cache contents or clock state)
is not measured. The cycle figures above include it: the mean `cycle!` is 2.47 ms shorter.

The drafter loads each layer's `attn_q`, `attn_k` and `attn_v` into one buffer (`mats.qkv`), and `q`, `k`, `v` and
`kv` (the key rows, then the value rows) are views of it, each starting on a 16-byte boundary; their products equal
those of separately loaded weights bit for bit. Two uses of that layout were measured and are not used. Injecting
through one `kv` product per layer (Q4_K, 6656 × 2048: `:cols` at T = 1 to 6, 51 to 65 µs; `:few` at T = 7 to 16,
56 to 66 µs, 56.4 µs at T = 16) took the inject stage of `draft_stages.jl` from 0.505 to 0.470 ms (median over all
T) and from 0.824 to 0.705 ms at T = 16. The `kv` product at T = 16 takes as long as the two products it replaces
(27.4 µs each): 7.7 MB in 56.4 µs is 0.136 TB/s, so only the saved launches
count. Choosing the k + 1 verify tokens with one batched argmax (two launches in place of two per row) took the
accept stage from 0.155 to 0.132 ms (all T) and from 0.321 to 0.165 ms at T = 16. With both, the mean
unsynchronized `cycle!` was 41.07 ms against 41.13 ms; `accept.jl dflash` gave 65.60 /
75.78 / 80.07 tok/s at `DRAFT_MAX` 3 / 7 / 15 (from 65.38 / 75.50 / 79.95) with the same accepted drafts per cycle.
The targets were inject 0.40 / 0.62 ms and accept 0.05 / 0.06 ms (all T / T = 16).

The drafter's `attn_conv_base` and `ffn_conv_base` have ggml dimensions `[E, kernel, 2]` (channel
fastest, then tap, then side), the order `block_conv_kernel!` indexes; `load_dflash` reads every
per-layer vector through `ggml_order`, since `GGUFForge.tensor_data` returns the dimensions
reversed. With the bases in that order, `accept.jl dflash` (six prompts, `P_MIN=0.5`) accepts 1.967 /
2.757 / 3.097 drafts per cycle at `DRAFT_MAX` 3 / 7 / 15 (from 1.886 / 2.587 / 2.935 with the
reversed order) and runs at 67.51 / 79.25 / 84.46 tok/s, against llama.cpp's 1.906 / 2.729 / 3.159
and 62.78 / 78.72 / 81.61 tok/s on the same pinned prompts.

Stopping the walk before the token that takes the product of its probabilities below `p_cum` = 0.2 (with `p_min` 0)
runs `accept.jl dflash` at 71.38 / 84.44 / 91.59 tok/s at `DRAFT_MAX` 3 / 7 / 15 against 68.17 / 79.91 / 85.04 with
`p_min` 0.5 in the same job, faster on each of the six prompts at each `DRAFT_MAX` (mean gain 3.21 / 4.53 / 6.55
tok/s, standard error 0.29 / 0.47 / 1.44), with 1.863 / 2.600 / 2.988 drafts accepted per cycle; these are the
server's defaults (`DFLASH_P_MIN`, `DFLASH_P_CUM`).

## 4. Two wavefront facts that are both true

- RADV reports **warp size 64** for this card to ggml (device banner in every Vulkan log,
  §3.3); the Vulkan shaders that produce §3.3's numbers run under that subgroup size.
- HIP reports a **wavefront of 32** for the same card (`AMDGPU.HIP.wavefrontsize`, printed
  at the top of `cmp_q4k.log`/`cmp_q6k.log`; `Wave Size: 32` in
  `prior-session-artifacts/Ornith-1.5-35B-Q4_K_M_hip_bench.log`), and forcing the `@roc`
  kernels to wave64 measured slower (`q4k_fusion_run1.log`: 14.37 → 15.11 µs cold up/gate,
  14.24 → 15.05 µs cold down).

These describe different code paths on one device and do not contradict each other. The
package's reduction width follows the HIP value through the AMDGPU extension, so its
reduction segments never exceed 32 lanes; the RADV figure is a fact about the incumbent's
shaders, not a lever for this package.

## 5. What is verified, and by what

- **Correctness oracle.** The test suite's `RefCPU` module (`test/refcpu_setup.jl`) is a
  scalar transcription of ggml's `dequantize_row_q4_K` / `dequantize_row_q6_K` into Julia,
  accumulated in Float64. It shares no vector loads, lane tiling or reduction order with the
  kernels, so it checks that machinery; it does share the scale/min bit-unpacking
  expressions with the kernels (they are the same formulas), so it is not independent of
  that arithmetic. A fully independent check exists outside the suite: ggml's own C
  `dequantize_row_*` (compiled from a small C program against `libggml-base`) produced the
  Float32 reference dumps the hand-written kernels were validated against. Every kernel
  matches `RefCPU` to better than 1e-4 relative error on sampled rows; over whole output
  buffers the current Q4_K kernels reproduce the pre-KA kernels bit for bit and the Q6_K
  kernels agree with them to 1.6e-7 relative (§3.1). That independent check is now in the
  suite and in the model survey: `test/ggml_ref.jl` calls ggml's compiled
  `dequantize_row_*` from `libggml-base` through `ccall`, and every supported format agrees
  with it on real tensors to 1e-5 of the largest output (`bench/remeasure/model_survey.jl`
  checks every runnable tensor of a model this way).
- **StrictMode gating.** `StrictMode.checks_enabled()` is `true` under `Pkg.test()`
  (StrictMode ≥ 0.4 defaults to enabled; no preference in this repository overrides it; the
  test log prints `StrictMode: checks ENABLED — reporting tier`; 54 of 54 tests pass on
  the current source, `fixes/pkgtest_final.log`), and both StrictMode test items assert
  `StrictMode.assert_enabled()` so a disarmed run fails instead of passing vacuously.
  Within `@verify_strict`, type stability gates (throws); allocation freedom and owned
  scratch are value-free IR heuristics that report (warn) and both fire on every
  `matvec_gather*!` call, consistent with §3.9. The proof tier (`StrictModeTest`, which
  runs AllocCheck and JET) cannot be installed next to the GPU stack: AllocCheck 0.2
  requires GPUCompiler 0.27–1.23 and AMDGPU 2.8.0 requires GPUCompiler ≥ 2.2.3 (Pkg
  resolver log). So "type stable" is an automated gate; "allocation-free" is a reported
  heuristic plus the direct `@allocated` measurement in §3.9, and the measurement says the
  wrappers allocate.
- **Shape generalization.** QwenPi's dense `ffn_gate` (K=5120, M=17408; 20 superblocks per
  row, not a power of two) is a test item; `tiling` is what makes it correct.
- **Argument validation.** Every launch checks K, M, xstride, the slot count, and every
  buffer length against the span the launch touches, before dispatch; `DenseVector`
  arguments reject views and offset arrays at dispatch. Out-of-range expert ids trap on the
  device (bounds-checked header loads precede the unchecked loads of the same superblock):
  the `@testitem "launch wrappers trap on out-of-range expert ids (no host check)"`
  (`test/quant_tests.jl`, `tags = [:gpu_trap]`) runs every Q4_K and Q6_K launch wrapper with
  ids 256, -1 and 10^6 against a 256-expert tensor, with `check_expert_ids` deliberately not
  called, and asserts each raises — a gated regression test, not just the standalone script
  it started as (`bench/remeasure/trap_check.jl`, kept as a quick manual check). Placed last
  in its file: a GPU Kernel Exception leaves a `SharedSignalPool` signal leaked on this
  toolchain (seen independently of this test too, §9), and isolating it to the end of the
  run keeps that leak from landing in front of an unrelated item on a reused test worker.
  `check_expert_ids` gives a named error at the cost of one device-to-host copy.

## 6. Proposed directions (proposals, not decisions)

### 6.0 Quantization format as data

`QUANT_FORMAT_DESIGN.md` scopes making the format axis declarative (a layout descriptor
plus a schedule record on `AbstractQuantFormat`) instead of two hand-written kernel files.
Its Phase 0 (factor the kernel bodies over the singleton, no descriptor) is done: `src/
quant/common.jl` holds one parametric `mv_id!`/`mv_id2!`/`mv_id_rw!` kernel set and launch
functions, driven by `chunks_per_block(fmt)`, `workgroup(fmt)`, `block_bytes(fmt)` and a
generic `row_dot`/`row_dot2` dispatching to the untouched `q4k_row_dot`/`q6k_row_dot`
arithmetic (`src/contracts.jl`, `src/quant/q4k.jl`, `src/quant/q6k.jl`). Verified
bit-identical and performance-identical to the pre-refactor kernels: a fixed-seed synthetic
snapshot (`bench/remeasure/phase0_snapshot.jl`) matches byte-for-byte, `Pkg.test()` is
54/54 unchanged, and a real-model `cmp.jl q4k` re-run shows `max rel diff: 0.0` with cold/
hot numbers matching the pre-refactor baseline within noise.

Phase 1 (the layout descriptor itself, `src/quant/generic.jl`) is done, with a mixed,
measured outcome rather than a forced win:

- **Q4_K**: `generic_row_dot`/`generic_row_dot2`, built from the descriptor and the
  default derived schedule, matched the hand-written kernel's output bit-for-bit and its
  timing within noise at every shape measured (up/gate, down, gate+up fused —
  `bench/remeasure/generic_cmp.jl` before it was trimmed, see below). `src/contracts.jl`'s
  `row_dot`/`row_dot2` for `Q4KFormat` now dispatch to the generic implementation, and the
  hand-written `q4k_row_dot`/`q4k_row_dot2` were deleted, along with `src/quant/q4k.jl`
  itself: its constants became `block_bytes`/`workgroup` trait values, `scale_min` moved
  into `generic.jl`, and the format-named launch wrappers (`launch!`, `launch2!`,
  `launch_rw!`, `launch_q6k!`, `launch_rw_q6k!`) gave way to the contract's
  format-generic `matvec_gather*` API, which now also checks the weight buffer's eltype
  against `weight_eltype(fmt)`.
- **Q6_K**: the generic path is correct (bit-identical output) but missed the suite's 5%
  performance bar by ~6.5%, both on the default schedule and with the one schedule
  override tried (a branch-free rewrite of `group_word`, still in `src/quant/generic.jl`).
  Q6_K nonetheless ships on the generic path too: `q6k_row_dot` and `src/quant/q6k.jl` were
  removed so that no format-specific row-dot code remains. The hand-written kernel survives
  only as the performance reference in `bench/remeasure/generic_cmp.jl`, which measures the
  current cost: 16.6 vs 15.6–15.8 µs cold, 15.0 vs 13.9–14.0 µs hot (6–8%), output
  bit-identical. Closing that gap inside the generic layer (e.g. by `@generated`
  specialization of the descriptor) is open work.

So "automatic and correct" holds for both formats; "automatic and competitive" holds for
Q4_K and not yet for Q6_K, the qualified claim `QUANT_FORMAT_DESIGN.md` §5.3 scoped in
advance rather than assumed.

Closing the Q6_K gap, measured with `generic_cmp.jl` (µs per launch, pass 2):

| change to the generic path | cold | hot |
|---|---|---|
| none (hand-written reference: 15.8 cold, 14.1–14.3 hot) | 16.6 | 15.0 |
| scale decode hoisted out of the sub-group loop | 16.7 | 15.1 |
| hoisted, scale bytes read unchecked (shipped) | 16.9 | 14.5 |
| scales read after each sub-group's dot | 18.0 | 15.8 |
| activations as explicit 128-bit loads | 16.9 | 14.5 |

The shipped form is at parity hot. Cold, the two kernels have the same register count (41),
occupancy, code size and instruction mix to within a few instructions, and the same loads
issued within four instructions of each other; host dispatch and benchmark order are ruled
out. The remaining 1 µs cold gap is unexplained. Hardware counters were not available: the
distribution's HSA runtime does not link `rocprofiler-register`, so rocprofiler-sdk sees no
dispatch, and with the runtime bundled in Reactant's ROCm artifact (which does) the process
aborts with heap corruption at HSA initialization. The unchecked scale reads are covered by
the one checked read of each block (`superscale`): `w` holds whole blocks and `base` is
block-aligned. Julia's `@generated` was considered for specializing the descriptor and not
used: a generator may only call methods defined before it, which a format added later
would violate; `ntuple(f, Val(n))` gives the same compile-time unrolling.

Phase 2 is done for Q4_0, Q8_0, Q5_K and F32: each is a singleton, its traits, one
`quant_format` method and its layout-descriptor methods, with no change to the kernels,
after two prerequisite generalizations: the block size became a trait (`block_elems`;
Q4_0, Q8_0 and F32 use 32-value blocks of 18, 34 and 128 bytes), and so did the number of
elements per loaded word (`elems_per_word`: 4 for the quantized formats, 1 for F32). Q5_K
reuses Q4_K's scales, sub-blocks and value rule and adds one high bit per value from its
`qh` bytes; F32 has no scale and a `Plain` value rule. All pass both oracles on real tensors (gemma-4's Q4_0 expert `ffn_down_exps` with K = 704, dense
Q4_0 and Q8_0 tensors), and Q4_0 is within reach of Vulkan on gemma-4-26B's shapes
(`format_cmp.jl`; Vulkan from `GGML_VK_PERF_LOGGER=1 llama-bench -n 32`, median over
blocks; 256-thread workgroups, the best or tied-best of 64–512 for every shape):

| Q4_0 tensor | cold | hot | floor | Vulkan |
|---|---|---|---|---|
| `ffn_gate_up_exps` (K 2816, M 1408, 8 slots) | 36.2 | 26.0 | 27.9 | 36.1 |
| `ffn_down_exps` (K 704, M 2816, 8 slots) | 25.5 | 22.5 | 13.9 | 21.1 |
| `ffn_gate` (K 2816, M 2112) | 11.9 | 9.0 | 5.2 | 9.75 |
| `ffn_down` (K 2112, M 2816) | 13.1 | 9.7 | 5.2 | 11.0 |
| `attn_q` (K 2816, M 4096) | 16.7 | 12.1 | 10.1 | 17.8 |
| `attn_output` (K 4096, M 2816) | 17.0 | 11.7 | 10.1 | 15.5 |

Q8_0 runs at 88–94% of the streaming floor on ThinkingCap-27B's large dense shapes (§3.11).

**An integer-dot path for Q4_0** (`bench/remeasure/q4_0_intdot_proto.jl`, a prototype, not
part of the package). Quantizing the activations to int8 in 32-value blocks (scale, and
sum of quants), as ggml's MMVQ path does, turns each Q4_0 block's dot product into eight
`v_dot4_i32_iu8` instructions (`llvm.amdgcn.sudot4`: unsigned nibbles times signed int8)
and one `d_w · d_x · (Σ − 8 Σq_x)` per block. Run through the same `@kernel` launch on
gemma-4-26B's four dense Q4_0 shapes (`q4_0_intdot_proto.log`, three fresh processes;
medians of the three, µs; Vulkan from §6.0's table):

| tensor | float cold | int8 cold | Vulkan | float hot | int8 hot |
|---|---|---|---|---|---|
| ffn_gate | 11.43 | 10.18 | 9.75 | 8.96 | 6.30 |
| ffn_down | 13.15 | 10.33 | 11.0 | 9.76 | 6.55 |
| attn_q | 16.74 | 16.74 | 17.8 | 12.31 | 8.78 |
| attn_output | 16.96 | 14.86 | 15.5 | 12.11 | 8.34 |

It is faster than the float path hot on every shape (by 29–33%) and cold on three, ties it
cold on attn_q, and is faster than Vulkan's logged dispatch cold on three of the four (not
ffn_gate). Its outputs differ from the float path's by 0.31–0.52% of the largest output,
identical in every run.

On real activations (`q4_0_intdot_real.jl`, `q4_0_intdot_vulkanway.log`): the inputs llama.cpp
feeds each of gemma-4-26B's weights for one 192-token prompt, saved by
`dump_matmul_inputs.cpp`, and compared with the Float64 product of ggml's dequantized
weights. Over every Q4_0 weight, the float path's relative L2 error per output vector is
at most 2.1e-7; the int8 path's has medians of 0.45–0.93% per kind of weight and
reaches 5.0% (blk.26.attn_q); the largest error of six of the ten kinds is at the
prompt's first token.

llama.cpp's Vulkan backend takes this path on AMD for every quantized type except Q6_K
(and Q8_0 outside GCN) when K ≥ 2048 (`ggml_vk_should_use_mmvq`), packs the activations in
a separate dispatch, and reuses the packed vector for consecutive matmuls that read the
same input (`prealloc_y_last_tensor_used`): q/k/v, and gate/up, whose inputs the dump
shows are identical. Done the same way here (`pack_q8!`, eight work-items per block),
packing costs 4.0 µs per vector, against 3.1 µs for a trivial kernel launch
(`q4_0_intdot_pack_floor.log`), and is still slower than the float path, cold:

| launches | float | pack + int8 |
|---|---|---|
| attn_q + attn_k + attn_v, one packing | 37.4 | 40.4 |
| ffn_gate + ffn_up, one packing | 23.5 | 24.7 |
| ffn_gate alone | 11.6 | 14.1 |
| ffn_gate_up_exps (8 slots) | 36.2 | 37.9 |
| ffn_down_exps (8 slots, 8 vectors packed) | 25.9 | 24.8 |

The int8 matvec alone saves 0.1–5.0 µs per shape (none on attn_q), less than one packing
per group in every case but ffn_down_exps.

The launches, not the kernel bodies, set most of what is left (`launch_levers.jl`,
`launch_levers.log`, cold). A kernel that only reads a buffer takes 8.6 µs for 3.2 MiB
in one launch, 13.7 µs for 6.2 MiB and 25.5 µs for 12.4 MiB: about 2 µs per launch plus
about 550 GB/s, not 640. Weights that share an input, concatenated row-wise into one Q4_0
matrix, need one launch instead of several, with outputs identical to the separate
launches (`load_fused_weights` builds that matrix; its testitem checks the identity on
gemma-4's q/k/v and gate/up and on Ornith's expert gate/up with eight slots):

| launches | float, separate | float, one launch | int8 (packed x), separate | int8 (packed x), one launch | read-only floor |
|---|---|---|---|---|---|
| attn_q + attn_k + attn_v | 37.5 | 27.9 | 36.3 | 25.7 | 25.5 |
| ffn_gate + ffn_up | 23.5 | 17.6 | 20.3 | 15.7 | 14.6 |

With the packing launch added (4.0 µs), int8 is still behind float in one launch (29.7
against 28.2, 20.0 against 17.6; `q4_0_intdot_lds.log`). Packing inside the matvec
instead (`q4_0_intdot_lds.jl`: each workgroup quantizes x into local memory, then computes
its eight rows) gives the same outputs bit for bit and is slower still, 15.2 µs against
11.7 for ffn_gate alone and 41.8 against 28.2 for q/k/v, because every workgroup repeats
the packing. The same structure applies to
every format whose quants are small integers; adopting it means an activation-quantization
step per input vector and accepting ggml's int8-activation accuracy, both decisions not
yet taken.

In two of twelve fresh-process runs of the prototype, the last shape's comparison printed
`NaN`; six further iterations in one process (`q4_0_intdot_proto_loop.log`) and three
further fresh processes (`q4_0_intdot_proto.log`), all instrumented to report non-finite
and all-zero outputs, showed neither. Whether those two runs produced all-zero outputs from
both paths (the comparison is then 0/0) or non-finite values is not known.

**Every ggml weight format.** `quant_format` covers all 25 of ggml's weight types. The
eighteen beyond the seven above (F16, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL, IQ4_XS, MXFP4,
TQ1_0, TQ2_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M) are each a singleton
with its layout as descriptor methods (`src/quant/generic.jl`), with no kernel code of their
own. `QUANT_FORMAT_DESIGN.md` §6 scoped the codebook formats and TQ1_0 out as needing a
second descriptor kind; they did not: a codebook format's chunk is one 32-value sub-block,
and its `group_word` looks the group's grid entry up in a tuple constant
(`src/quant/iq_grids.jl`, from `ggml-common.h`) and negates the bytes whose sign bit is set,
so the word holds 4 signed bytes for the `Signed8` rule (IQ1_S and IQ1_M encode their
-1/0/1 values and the group's ±1/8 shift for an `IQ1Delta` rule); the IQ4 and MXFP4
nibbles index a 16-entry `Table` rule; TQ1_0's chunk is the 4 values that share a byte
position, extracted by the base-3 multiply. Buffers are words only for blocks of a
multiple of 16 bytes (`weight_eltype`), bytes otherwise.

**FQ4_G256** (ggml type 44, Betelgeuse-AI's fork: `ggml-common.h`'s `block_fq4_g256`) is one
type beyond ggml's: per 256 values an f16 scale `d`, an f16 offset `o` and 128 code bytes,
value `2i` in the low nibble of byte `i` and `2i + 1` in the high one, each value
`(q + o) * d` (132 bytes). Its chunk is Q4_K's 64 values as one sub-group: `group_word`
spreads the 4 nibbles of two code bytes into one byte each, in value order, so the
activations are read contiguously as for Q4_K; its `ScaledOffset` rule adds `o` to each code
before the multiply-add, which keeps a product within γ(K + 1) Σ |w x| of the exact one even
where `q + o` cancels. `dequant_rows!` matches Betelgeuse's `dequantize_row_fq4_g256` bit for
bit (`test/fq4_tests.jl`). Its launch settings are Q4_K's, not measured for it.

Correctness: `dequant_rows!` of every format matches ggml's `dequantize_row_*` bit for bit
(`isequal`, every value) on 1216 random blocks per format, on ggml's own quantization of
random values, and on real tensors (mradermacher's Qwen3-0.6B-i1 files, Qwen2.5-0.5B's
fp16 file; `test/quant_tests.jl`), on the CPU backend and on gfx1201; the matvecs agree
with ggml's values within 1e-5 relative. On gfx1201 the grid tables compile to `.rodata`
constants addressed by `s_getpc_b64` and read with `global_load_b64`; no kernel spills
registers (61–95 VGPRs against Q4_K's 147) or traps.

Speed (`bench/remeasure/formats_synthetic_cmp.jl`, `fmt_cmp.log`; Qwen3.8-27B's
`ffn_gate` shape K 5120, M 17408, dense; µs per launch, median of 5 × 2000; floor = bytes at
640 GB/s). The legacy and float formats run at the floor's pace like Q4_0; every format
decoded through a table, a sign word or a sub-byte scale is compute-bound at its default
schedule (256-thread workgroups, 8 or 16 chunks per block, 32 lanes per row), hot as slow
as cold:

| format | cold | hot | floor | | format | cold | hot | floor |
|---|---|---|---|---|---|---|---|---|
| Q4_K | 86.7 | 49.4 | 78.3 | | Q2_K | 121.4 | 115.7 | 45.7 |
| Q4_1 | 94.8 | 63.5 | 87.0 | | Q3_K | 193.7 | 183.2 | 59.8 |
| Q5_0 | 104.0 | 68.7 | 95.7 | | IQ4_NL | 120.6 | 116.2 | 78.3 |
| Q5_1 | 112.6 | 71.3 | 104.5 | | IQ4_XS | 129.8 | 125.2 | 74.0 |
| F16 | 307.5 | 308.0 | 278.5 | | MXFP4 | 116.5 | 114.7 | 74.0 |
| TQ2_0 | 74.6 | 75.5 | 35.9 | | TQ1_0 | 233.8 | 225.5 | 29.4 |
| IQ2_XXS | 85.8 | 76.1 | 35.9 | | IQ3_XXS | 97.2 | 83.2 | 53.3 |
| IQ2_XS | 81.1 | 73.9 | 40.3 | | IQ3_S | 94.0 | 86.1 | 59.8 |
| IQ2_S | 83.1 | 77.2 | 44.6 | | IQ1_S | 94.6 | 88.1 | 27.2 |
| | | | | | IQ1_M | 113.9 | 107.6 | 30.5 |

The transposed shape (K 17408, M 5120) gives the same picture within 10% except IQ3_S
(129.4 cold) and IQ3_XXS (114.1). The compute-bound formats are where the schedule record
of `QUANT_FORMAT_DESIGN.md` §4.2 is still to be set by measurement; their chunk decode
(`group_word` per word, `decode_sub` per sub-group) has not been profiled.

A mixed-precision model, Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S (851 tensors in 11 types:
IQ3_S, IQ4_XS, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, Q2_K, Q4_K, BF16, F32), loads
through the qwen35 recipe and matches llama.cpp on the test prompt (its model test item);
`decode.jl swift` decodes at 31.7 tokens/s at positions 12–75 and 30.8 at 1000–1031
(Float16 cache), against llama.cpp's ROCm backend at 26.7 (`llama-bench -n 32`) and 27.0
(`-n 128`) on the same file.

### 6.1 Format selection from GGUF metadata

Built: `quant_format(ggml_type)` maps a tensor's ggml type to its format singleton, or
`nothing`; each format registers one `quant_format(::Val{:TYPE})` method beside its type, so
adding a format edits no central table. `load_expert_weights` reads any supported tensor as
its format's `weight_eltype` and throws an `ArgumentError` naming the tensor and type
otherwise. Across the ten local models, the 2-D weight tensors are Q4_K 2051, Q6_K 772,
Q4_0 693, F32 557, Q8_0 238, Q5_K 195, IQ4_XS 70, IQ4_NL 6, Q3_K 3, IQ3_S 1. Q4_K, Q5_K,
Q6_K, Q4_0, Q8_0 and F32 are supported; the rest appear only in one model (Swift UD). Not yet built: the fuzz gate over non-power-of-two (K, M) named in M2.

### 6.2 Cross-vendor extension structure

The format axis (singleton) and the vendor axis (extension) are kept orthogonal: kernel
bodies and launch wrappers in the package, one extension per vendor overriding only the
reduction width and the reduction step. Only AMD has run any of this code. Whether
`@device_override` composes the same way under CUDA.jl or Metal.jl, and whether their
shuffle primitives close the same gap the AMDGPU shuffle closed here, are questions for
when that hardware is available; nothing in this document claims portability beyond
"written against a vendor-neutral API".

### 6.3 Generated-code caching: proposed not to build

A mechanism that generates and caches per-shape kernel source through `eval` was
anticipated to avoid repeated compile cost. §3.8 measures that cost on the real kernels:
0.25–0.45 s per shape, 53 shapes across every model on this machine, paid once per process,
and GPUCompiler's on-disk cache does not cover kernels compiled at run time (§3.13). The proposal is to drop
this direction unless a measured need appears; it would also sit outside what
`TypeContracts.@verify` can check (dynamic code loading is excluded from its scope), so it
would need its own empirical gate.

### 6.4 Dead-code elimination inside load-time specialization ("mechanism 2")

This mechanism depends on `n_expert_used == n_expert`, which is false for Ornith (8 ≠ 256)
and for any model whose routing is sparse. Its **retirement is proposed** on that ground and
is pending the user's decision; it has not been retired by anyone with the standing to do
so, and no measurement bears on it.

### 6.5 Other proposals carried forward

- Speculative decoding inside AnviLLM: proposed cut; use a model's shipped MTP head and
  existing n-gram drafting elsewhere.
- `juliac --trim` compatibility: proposed cut; config-driven dispatch needs dynamic
  dispatch.
- MoE expert SSD paging, multi-GPU, a llama.cpp plugin packaging, further dispatch-fusion
  work: deferred until a measured decode profile motivates them.

## 7. Open questions and milestones

- **KA launch cost** — closed (§3.1, §3.4, M1). Root-caused to a boxing bug in AMDGPU.jl's
  `launch_config` for `ROCBackend`, fixed upstream on master (not yet released). Confirmed
  both on the isolated empty-kernel case (gap closes entirely at 1.87–1.88 µs host, with
  the workgroupsize a compile-time constant) and on the real Q4_K down routed+reduce hot
  case, which `rw_regression_probe.jl`'s decomposition had traced to this exact gap: it now
  measures 13.2 µs against pre-KA's 12.7–13.05 µs, down from the 17.98 µs regression
  (`bench/results/2026-10-11-amdgpu-master-launch-fix/cmp_q4k.log`). Q6_K shows no
  regression either: cold numbers (15.6–15.8 µs) match the already-established floor and
  routed+reduce improves slightly (20.9 vs the previously documented 21.09), with
  `pre-vs-current max rel diff` at 1.3–1.6e-7, matching the already-documented
  summation-order difference, not a new one
  (`bench/results/2026-10-11-amdgpu-master-launch-fix/cmp_q6k.log`). Not yet re-run:
  `rw_regression_probe.jl`'s own per-step decomposition — it should still hold given the
  mechanism is the same, but has no fresh log.
- **The intermittent slow state** (§3.1): single-matrix Q4_K blocks that run 2–3× slower for
  the same code and buffers; cause unknown.
- **The Q4_K gap to Vulkan** (§3.4, §3.6): 0.8 µs on the up/gate matvec, where Vulkan uses
  an integer-dot (MMVQ) algorithm, and 0.8 µs on down, where it does not; Q4_K down is
  1.7 µs above the streaming floor.
- **Host allocation per launch** (§3.9): whether the decode loop can tolerate it, or
  whether the dispatch path has to bypass the allocating layer.
- **Oracle independence** (§5) — closed: the suite checks every format against ggml's
  compiled C dequantizers.
- **IQ4_XS, IQ4_NL, Q3_K, IQ3_S**: the formats still missing (§6.1), all in one model.
- **The AMDGPU.jl #1115 trap** (§3.12): its mechanism, and whether the project's environments
  should track v2.8.0 plus the `launch_config` backport instead of master until it is fixed.
- **Q4_K and Q5_K at K = 17408** (§3.11): 67% and 58% of the streaming floor, slow hot as
  well as cold; neither workgroup size nor fused accumulation closes it without costing the
  MoE shapes.
- **64-thread workgroups on large dense grids** (§3.10): slow for a reason the ROCm dispatch
  penalty does not explain.
- **The Q6_K cold gap** (§6.0): about 1 µs per launch behind the hand-written reference.
- **Q4_0 against Vulkan** (§6.0): 10–20% behind on four of gemma-4-26B's six shapes with the
  float path; an int8-activation integer-dot prototype was faster than Vulkan on three of
  four dense shapes, but only with the activations already packed. Packed once per shared
  input as Vulkan does, it is still slower than the float path on every group but
  ffn_down_exps, and on real activations its error reaches 5% (§6.0). Vulkan's logged
  run reports `int dot: 1`, so its dispatches on the dense shapes (all K ≥ 2048) are int8
  ones and the comparison above is float against int8. Whether to adopt it, as an option, is open.
- **Two unexplained `NaN` comparisons** in the integer-dot prototype runs (§6.0).

Milestones, in order, each with what would count as done:

- **M0 — commit.** `git log` is empty; the index holds a stale snapshot (§8).
- **M1 — characterize, then close, the KA launch cost. Done.** Root-caused to a boxing bug
  in AMDGPU.jl's own `launch_config` method, not KernelAbstractions.jl, not RADV/ROCm, and
  not either kernel's arithmetic (§3.1, §7); fixed upstream (AMDGPU.jl master, commit
  `2b298097`). Confirmed on this machine at two levels: the empty-kernel gap closes
  entirely when the workgroupsize is compile-time-known (§3.1), and the real regression it
  caused — the Q4_K down routed+reduce hot case, 12.86→17.98 µs — is gone, re-measured at
  13.2 µs against pre-KA's 12.7–13.05 µs (§3.4), with `pre-vs-current max rel diff: 0.0` so
  no numeric change occurred. `AnviLLM.jl`'s own `Project.toml` still pins the registered
  v2.8.0 as a weak dependency; the master override lives only in `bench/Project.toml` and
  `test/Project.toml` until AMDGPU.jl tags a release containing the fix.
- **M2 — the format selector** (§6.1) over Ornith and QwenPi, refusing every tensor it has
  no kernel for, with a fuzz gate over non-power-of-two (K, M) against the oracle.
  **Done.** `quant_format` and `bench/remeasure/model_survey.jl` run every weight tensor of
  all ten local models, refusing by name what has no kernel (§3.11); the fuzz testitem runs
  six random (K, M, slots, xstride) cases per format on random weights against ggml's C
  dequantizers, K drawn as any multiple of the block size.
- **M3 — one measured end-to-end number** by swapping these kernels into llama.cpp's decode
  loop for the MoE-FFN sublayer only. Expected result per §3.7: within 1 % of the baseline
  with today's kernels, with a hard ceiling of +26 % for any MoE kernel. Its value is a real
  measurement in place of a projection and an integration test of the launch path; it is
  not a speed milestone.
- **M4 — Q6_K to within reach of Vulkan's 18.8 µs**, measured by `cmp.jl q6k`: met, 15.93 µs
  cold (§3.4).
- **M5 — one new format** (Q4_0 is the obvious candidate) added as one singleton plus its
  methods, with no change elsewhere, as the test of the contract's claim. **Done** for Q4_0
  and Q8_0 (§6.0), after one prerequisite change: the block size became a trait
  (`block_elems`), since both use 32-value blocks.
- **M6 — a second vendor**, correctness only, when hardware exists.

## 8. Repository state

No commit exists. The index holds a snapshot of ten paths (`.gitignore`, `Project.toml`,
`src/AnviLLM.jl`, `src/gguf_bridge.jl`, `src/quant/{common,q4k,q6k}.jl`,
`test/Project.toml`, `test/refcpu.jl`, `test/runtests.jl`); nine of them differ from the
working tree and `test/refcpu.jl` no longer exists there. `ext/`, `src/contracts.jl`,
`test/quant_tests.jl`, `test/refcpu_setup.jl`, `bench/` and this file are untracked.
`../GGUFForge.jl`, which this package depends on by path, is not a git repository.

## 9. Reproducing the numbers

    cd AnviLLM.jl
    julia --startup-file=no --project=bench bench/remeasure/cmp.jl q4k
    julia --startup-file=no --project=bench bench/remeasure/cmp.jl q6k
    julia --startup-file=no --project=bench bench/remeasure/q6k_stub.jl
    julia --startup-file=no --project=bench bench/remeasure/q4k_groupsize.jl [WG ...]
    julia --startup-file=no --project=bench bench/remeasure/launch_cost.jl
    julia --startup-file=no --project=bench bench/remeasure/launch_cost_matched.jl
    julia --startup-file=no --project=bench bench/remeasure/generic_cmp.jl
    julia --startup-file=no --project=bench bench/remeasure/format_cmp.jl
    julia --startup-file=no --project=bench bench/remeasure/model_survey.jl /path/to/*.gguf
    julia --startup-file=no --project=bench bench/remeasure/kquant_wg.jl [WG ...]
    julia --startup-file=no --project=bench bench/remeasure/q4_0_intdot_proto.jl
    bench/remeasure/vk_perflog_medians.sh <GGML_VK_PERF_LOGGER log>
    hipcc --offload-arch=gfx1201 -O2 -o dispatch_band bench/remeasure/dispatch_band.hip && ./dispatch_band
    julia --startup-file=no -t 2 --project=bench bench/remeasure/clock_probe.jl
    julia --startup-file=no --project=bench bench/remeasure/trap_check.jl
    julia --startup-file=no --project=bench bench/remeasure/rw_regression_probe.jl
    julia --startup-file=no --project=bench bench/remeasure/isa_dump.jl <outdir>
    julia --startup-file=no --project=bench bench/remeasure/compile_latency.jl
    julia --startup-file=no --project=bench bench/remeasure/shape_keys.jl /path/to/models
    <llama.cpp>/build-vulkan/bin/llama-bench -m <Ornith gguf> -ngl 99 -fa 1 -p 0 -n 128 -r 5

Run the GPU scripts one at a time; run `llama-bench` twice and quote the second run. The
Vulkan per-dispatch table comes from `GGML_VK_PERF_LOGGER=1 llama-bench … -n 128` with the
first timing block discarded.
