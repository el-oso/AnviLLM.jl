# Improvement plan: Qwen4-MoE, KV, kernels, NVIDIA

Status: proposal, 2026-12-09. No code changed by this document.
Scope: items A–I below, ordered for pickup by an agent with no prior context.
Companion reading (in order): `FEATURE_GAPS.md` (NOTE: stale on qwen4exp — see §0),
`KV_QUANT_PLAN.md` (the gate culture every KV change must follow), `DESIGN.md`,
`INFERENCE_PLAN.md`.

## 0. Context (verified 2026-12-08/09)

**Hardware.** galen: AMD Radeon AI PRO R9700 (gfx1201/RDNA4, 31.86 GiB), clock-locked —
a gate-authoritative host for performance verdicts. The `anvillm.service` unit serves
models from `~/Documents/claude/ornith15/models` (restart needs interactive sudo).
The pi coding agent no longer depends on this card (provider switched to OpenRouter),
so the GPU is available for development — subject to the discipline in §1.

**Served model.** `Qwen4-35B-A3B-Q4_K_M` (recipe `qwen4exp`): ctx 327680 pinned via
sidecar `qwen4/Qwen4-35B-A3B-Q4_K_M.anvillm.toml` (`ctx = 327680`, `cache_type_k =
"q8_0"`, `cache_type_v = "q4_0"` — the gate-measured combo from `KV_QUANT_PLAN.md`),
MTP draft auto-detected (`mtp-Qwen4-35B-A3B-Q4_0.gguf`, `--draft-max 2`), 3.99 GiB
device free at load. Measured: 95–101 tok/s decode at shallow positions, 64–67 at
125K input, TTFT ~0.15 s (prefix reuse works), 30.469 KiB/position state at f16
(15.795 q8_0/q4_0, 12.186 q4_0/q4_0), weights 20.89 GiB on device.

**What AnviLLM already has from Strata.** `src/recipes/qwen4exp.jl` (based on llama.cpp's
`src/models/qwen4exp.cpp`) implements Strata's architecture for this model: QSA sparse
attention (`src/qsa.jl` — indexer scores blocks of `compress_ratio` cells, top-k block
selection), hyper-connections (`src/hyperconn.jl`), the PLE/engram per-layer token
embedding table host-resident (`HCHost`), sigmoid-gated delta net, NEOX-reduced
multi-section rope. `FEATURE_GAPS.md` predates this recipe and lists only
gemma4/qwen35/qwen35moe/muse — update its Architecture row as part of this work.

**Strata correction (2026-12-09, HEAD = commits of 2026-12-08).** An earlier assessment
claimed Strata lacks MTP for Qwen4; that was based on `docs/QWEN4_35B.md` §5 "Not yet",
which is stale (engine 0.1.73 era). HEAD has `engine/src/q4lite/q4_mtp.{hpp,cu}`:
"a MTP drafter of Qwen4-35B-A3B (Qwen4-35B-A3B-MTP.strata: ONE hybrid full-attention
layer) and greedy speculative decoding on top of Q4Engine", with the full chain
documented: 4 residual streams (2048 each) after the last trunk layer, embedding and
hidden fc with RMSNorm (hidden normed over the FLAT 8192, one group), attention with
**own KV cache and indexer state** ("the target's QSA layer without MTP-specific
changes"), MoE with own router/256 experts + shared expert, logits through
`hyper_connection_mixer`. Draft weights plain BF16→fp32 except routed experts (Ling
FWHT-128 convention). Active development: `--mtp-q4 proj|all`, `--mtp-hnorm`,
tree (`q4_tree_bw`) and suffix (`suffix_drafter`) components. AnviLLM's remaining
spec-decode edges over Strata: rejection sampling for non-greedy output
(`src/rejection.jl` — Strata's loop is greedy-draft) and working sidecar-GGUF MTP
(Strata uses its own `.strata` pack format).

**Strata measured numbers used below** (all from their repo @ HEAD):
- Head-to-head vs llama.cpp v0.6.0, Qwen3.8-Flash-Next IQ3_XXS (177B, > RAM regime):
  decode 4.3–4.7×, prompt 1.6–8.8× (`docs/bench-results/2026-10-06-llamacpp-0.6.0/`).
  **Regime caveat:** that gap is expert *streaming* from RAM; Qwen4-35B fits entirely
  in VRAM (20.89 of 31.9 GiB), so it does not transfer. Applicable deltas are kernels,
  KV layout/paging, and spec tuning.
- EXPDEC (`docs/EXPERTDEC.md`): bitwise-identical shared-memory staging of verify-window
  expert activations; **default-on for gfx1200/gfx1201**; gate/up kernels 0.73–0.84×;
  expert kernels ≈ 20% of the critical stage → +1.1% e2e decode; documented next step:
  weight-tile staging.
- QSA_ROWS (`docs/QSAROWS.md`): queries in registers, 6 shuffles instead of 20 per
  (block, query); bitwise; +3.2% decode @131k; **CUDA-only, "the prompt path and HIP
  are not touched"**.
- KV (`docs/QWEN4_35B.md`): formats fp16/int8/fp8/k8v4/q4_0; int8 = fp16 scale per 64
  values in a "pool layout" and is the **fastest prefill** (3,604 vs 2,841 tok/s at 32K);
  KL vs fp16-KV: int8 0.0070, fp8 0.0080, k8v4 0.0101, q4_0 0.0113; k8v4 = int8 K +
  **rotated** 4-bit V; `--kv-resident` paging: 1,048,576-token context, 3.09 GiB pinned
  K/V, 1.03M-token prompt answered correctly, 110 tok/s decode, 2,883 tok/s prefill of
  new tokens with 475K reused.
- Expert cache: ranked profile (40×256), adaptive promotion, helper tiers, disjoint
  dedup (+15.5% generation, `docs/DISJOINT_EXPERT_CACHE.md`), 17 pool workers, 70.7%
  hit rate on an agent turn.

## 1. Ground rules (non-negotiable)

- **No Python, in any capacity.** Strata's harnesses are Python (`q4_drift.py`,
  `strata_bench.py`, `prepare-mtp.py`, `qwen4_engine.py`) — port the *methodology* to
  Julia; never invoke or depend on Python. (The one exception in the workspace,
  ParselTongue.jl, is irrelevant here.)
- **GPU discipline:** one model at a time; long runs through `gpu_safe.sh` where it
  applies; foreground with generous timeouts (≤900 s per call); NEVER background a long
  command and end the turn waiting — poll within the same turn or don't start it.
  Precompile deliberately before any timing (`Pkg.precompile()` first, in the
  foreground).
- **Bench hygiene:** warm up before timing; medians; `BLAS.set_num_threads` pinned where
  relevant; save every sample to `bench/results/*.json` and regenerate plots from the
  JSON alone; interleave A/B arms; record results in `DESIGN.md` the way prior gates did.
- **Julia workflow:** cold julia only for Pkg operations and the final gate;
  `Pkg.test(; julia_args = ["--check-bounds=yes"])` on Julia 1.13; `runic -i .` before
  every commit; commits under the personal identity (el_oso <15278831+el-oso@users.noreply.github.com>);
  never hand-edit `Manifest.toml` or `[deps]` — `ion add` for compat entries.
- **Gate culture (from `KV_QUANT_PLAN.md`):** every KV/quantization change passes the
  five gates — PPL within spread, greedy equality (or explained near-tie), speed
  (losses recorded), honest context fit, snapshot round-trip. Item F adds a KL gate that
  makes all of these cheaper.
- **Licensing:** Strata is MIT; study architecture and numbers, reference them, but do
  not copy their Python tooling or private golden data into this repo.

## 2. Verification pass — do this FIRST (roughly half a day, re-ranks §3)

Cheap reads and one measurement session; every item below has a "if V-n confirms" hook.

- **V1. Per-position state composition.** Read `AnviLLMServer/src/router.jl`
  (`state_layout`) and `src/qsa.jl` (`QSAState`: kv cache + indexer keys `ik`).
  Decompose the measured 30.469 KiB/pos (f16): attention KV vs `ik`, and whether
  `cache_type_k/v` quantize `ik` or it stays f16. Strata pools indexer keys as **int8**.
  If `ik` is f16 under quantized KV: ~5–10 KiB/pos recoverable ≈ +15–30% context at
  fixed VRAM — and it changes item A's arithmetic.
- **V2. Does llama.cpp v0.6.0's `qwen4exp.cpp` run QSA or dense?** The checkout lives
  in `llama.cpp/` (per FEATURE_GAPS.md's header). This decides whether "Strata's QSA
  prefill lead" applies to our llama.cpp baseline and whether our QSA is parity or a
  differentiator. Correct FEATURE_GAPS.md accordingly.
- **V3. Does `AnviLLMAMDGPUExt` already stage expert activations EXPDEC-style?**
  DESIGN.md describes chunk-pipelined matvecs (557→574 GB/s vs a 637 ceiling) and
  R-rows-per-segment for Q4_K; compare against EXPDEC's bank-conflict-free shared-memory
  entry staging, codebook staging, launch-bounds tuning. Outcome decides whether item C
  is "port" or "tune".
- **V4. AnviLLM's MTP chain vs Strata's documented chain.** Compare `src/draft.jl` /
  `src/speculate.jl` handling of qwen4exp drafts against the `q4_mtp.hpp` chain (R
  streams after the last trunk layer; flat-8192 RMSNorm grouping; own KV + indexer
  state; own router + shared expert; mixer head). Verify greedy draft equality on test
  prompts using `bench/remeasure/greedy.jl`. Any divergence is a correctness finding.
- **V5. QSA parameters of the served file.** Confirm `compress_ratio`, `indexer.top_k`,
  `kpool` read from the GGUF are honored end-to-end (recipe → `qsa.jl` → kernels), and
  that `dense_until`/`sparse_start` behave as the recipe header says.

Deliverable: a short findings memo appended to this document (or DESIGN.md), then
re-rank §3 if V1/V3 change the picture.

## 3. Items

### F. KL-drift gates (process — do before B and E; they want this gate)

**What Strata does:** per-tier exactness gates — top-1% and KL against a BF16/f16
golden, teacher-forced probes (`engine/tests/qwen4/README.md` methodology).
**Why:** KL-vs-f16 is cheaper and more sensitive than PPL+greedy alone; it caught their
KV format ordering (int8 < fp8 < k8v4 < q4_0) in one sweep.
**Steps:** new `bench/remeasure/kl.jl` (Julia, no Python): teacher-force N fixed prompts
(reuse `bench/remeasure` corpora), dump per-position log-probs, compute KL(engine ‖
f16-reference) + top-1 agreement; commit a golden under `test/data/` (pattern:
`qwen35moe_35b_f64_ref.txt`); wire into the gate tables of `KV_QUANT_PLAN.md`-style docs.
**Gate:** the harness itself — run it f16-vs-f16 (KL ≈ 0) and f16-vs-f32 (tiny, nonzero).
**Risk:** none. **Effort:** small.

### B. Quantized-KV prefill speed (pool layout) — cheapest big win

**Problem:** AnviLLM's quantized-KV prefill is 6–38% slower than f16 (gate 3,
`longctx.jl` numbers in DESIGN.md); `KV_QUANT_PLAN.md`: "The 4-bit formats' time is not
yet explained: their codes are still read byte by byte, while q8_0's loads merge."
**What Strata proves:** int8 KV with a *pool layout* (scales+codes arranged for merged
16-byte loads) is the **fastest** prefill format — 3,604 vs 2,841 tok/s at 32K.
Quantized KV need not be a prefill tax.
**Steps:**
1. Profile `chunk_attention!` block-cache reads at a deep position (the 130K-position
   benchmark in KV_QUANT_PLAN is the reference point: f16 86.5 ms vs q4_0 664.3 ms for
   512 tokens — that gap is the target).
2. Restructure q4_0/q4_1/iq4_nl cache reads into merged loads (pool layout), keeping
   the *write* path byte-equal to the ggml reference quantizers (`test/kvcache_tests.jl`
   pattern).
3. Re-run KV_QUANT_PLAN gates 1–5 on Qwen4 at 8K/32K/64K/128K, plus the new requirement:
   prefill tok/s ≥ f16 for q8_0/q4_0 (the win condition), decode unchanged within noise.
4. Record in DESIGN.md (gate 3 asks for losses to be recorded; aim for none).
**Risk:** medium (kernel surgery in the prefill path). **Effort:** medium.
**Payoff:** flips KV quantization from context-at-a-speed-cost into context-at-a-speed-
*gain*; directly valuable at 320K+ agent contexts; prerequisite comfort for A.
**Depends on:** F (the KL gate judges the restructured reads).

### D. Speculative decoding: confidence gating, lookup drafting, trees

**Current:** fixed `--draft-max`, no confidence gate, MTP-only; rejection sampling for
non-greedy output exists (`src/rejection.jl`).
**What Strata does:** `--spec N --spec-min-p P` (acceptance 0.55–0.68 vs llama.cpp's
0.42–0.59), lookup drafting without MTP, tree (`q4_tree_bw`) and suffix-drafter
components; greedy draft loop.
**Steps:**
1. Instrument acceptance rates on real agent traffic (log per-cycle proposals/accepted
   in the engine; the tok-speed log pattern is the model). Measure before tuning.
2. Adaptive proposal count / min-p-style threshold in `src/speculate.jl` (skip or shrink
   drafting when draft confidence is low; grow when high).
3. N-gram/lookup drafter: helps models without MTP heads (gemma4, muse) and repetitive
   agent output (code, tool calls) — FEATURE_GAPS gap #12.
4. Evaluate tree drafting vs the chain at low acceptance (Strata's tree components
   suggest it matters there); only if 1–3 measurements justify it.
**Gate:** greedy output byte-identical; sampled distribution preserved (existing
rejection tests); decode tok/s A/B interleaved at shallow AND deep positions.
**Risk:** low–medium. **Effort:** small for 1–2, medium for 3–4.
**Synergy:** V4 (MTP chain verification) should land first — a wrong draft chain makes
any tuning meaningless.

### C. EXPDEC-style expert staging for gfx1201

**What Strata does:** bitwise-identical kernel that stages the verify window's routed
expert activations in shared memory (bank-conflict-free layout, scales pre-converted),
R rows per lane, codebooks staged for IQ formats, launch-bounds tuned; **default-on for
gfx1200/gfx1201**; gate/up 0.73–0.84×; e2e +1.1% decode; next step documented: weight
tiles staged in shared memory with 16-byte loads.
**AnviLLM today:** matvecs 557→574 GB/s against a 637 GB/s ceiling (DESIGN.md); V3
decides the gap.
**Steps:**
1. V3 findings → if staging is absent, port the technique into the routed-expert
   kernels of `ext/AnviLLMAMDGPUExt.jl` (their `native_expert_grouped` is the reference
   shape; RDNA4 wavefront32 shuffles already exist in the ext per DESIGN.md).
2. Bitwise-equality test against the current kernel on every (format, window shape)
   cell — their `expdec_bench` pattern (memcmp all cells, exit 1 on any difference).
3. Micro-bench µs/call + e2e decode A/B (interleaved B-A-B, like their protocol).
4. Record in DESIGN.md.
**Risk:** low (bitwise discipline makes it safe by construction). **Effort:** medium.
**Payoff:** ~1–3% e2e decode, plus prefill MoE passes; modest but cheap.

### A. Host-paged KV with a resident window — the structural lever to 1M context

**What Strata does:** `--kv-resident N` cells pinned; the rest paged. Demonstrated:
1,048,576-token context, 3.09 GiB pinned K/V, a 1,035,830-token prompt answered
correctly, 110 tok/s decode, 2,883 tok/s prefill of new tokens.
**AnviLLM today:** all KV on device; `-nkvo` listed Missing (FEATURE_GAPS). The 32 GiB
card currently caps at 327680 (q8_0/q4_0) or ~426K (q4_0/q4_0, gate-unvalidated).
**Why QSA helps here:** attention reads only *selected* cells (top-k blocks) — paging
granularity aligns with selection, and the indexer (small, always resident) decides
what to fetch. This is a better starting point than dense-attention paging.
**Steps:**
1. Design doc first: where non-resident KV lives (HIP host-malloc/pinned vs a second
   device — see item I), transfer granularity (per-cell vs per-block), prefetch policy
   driven by the indexer's top-k, interaction with snapshots (`snapshots = 4`) and
   prefix-resume, and with `expert_cache_mib` (freeing weight VRAM for a bigger
   resident window).
2. Prototype the resident window + a naive paging path for QSA layers only (delta-net
   recurrent state stays resident — it is small and per-sequence).
3. Gates: needle-in-haystack at 200K/400K/1M (the `needle.sh` pattern, ported), decode
   tok/s at each depth vs all-on-device, snapshot round-trip, and honest fit reporting
   (no over-subscription — gate 4's rule).
**Risk:** high (largest effort after G); PCIe-bandwidth-bound on non-resident reads.
**Effort:** large. **Payoff:** the trained 1M ceiling reachable on a 32 GiB card —
a capability neither engine has at parity with us today.
**Depends on:** V1 (state composition), B (quantized-KV speed makes the resident window
cheaper per cell), ideally I-3 (eGPU as a paging target).

### H. QSA_ROWS-style register kernels, ported to HIP

**What Strata does:** `block_scores_rows_kernel<NQ>` keeps the window's queries in
registers and cuts per-(block,query) shuffles from 20 to 6+3; bitwise; +3.2% decode at
131k. **CUDA-only — HIP explicitly untouched.**
**Opportunity:** porting the technique to RDNA4 wavefronts would make AnviLLM *faster
than Strata on the user's own hardware* — the one item where we can lead rather than
catch up.
**Steps:**
1. Measure AnviLLM's QSA block-scores kernel at 131K+ (is the per-row shared-memory/
   shuffle cost the same shape on gfx1201? wave32 shfl_xor butterfly already exists).
2. If the profile matches: register-resident queries + reduced shuffle count, keeping
   the same addition order (their bitwise-parity discipline: same lane, same order).
3. Equality test + kernel µs/call + e2e at depth.
**Risk:** medium (ISA-specific). **Effort:** medium.

### I. NVIDIA/CUDA backend (+ the 12 GiB eGPU)

**Current state (verified 2026-12-09):** no CUDA extension exists (`ext/` has only
AMDGPU and Metal); kernels are KernelAbstractions behind capability hooks
(`has_mma_tile`, `has_tile_load`, graphs, grid sync); INFERENCE_PLAN.md:300 — "only
gfx1201 has run them" (Metal has run on M6 per DESIGN.md; that line is stale too).
**So: NVIDIA does not work today.** The eGPU (12 GiB) cannot hold Qwen4 alone (20.89
GiB weights) but is useful in four ways, in order of value:
1. **CUDA-backend validation (no second GPU needed to start):** audit the capability
   hooks; enumerate what falls back without matrix tiles; build a test matrix with a
   small model that fits 12 GiB (a 12B-class Q4 GGUF ≈ 7 GiB); fix ext gaps (reduction
   widths, shuffles, graph capture). Deliverable: an audit doc first (hardware-free),
   then a test plan on attach.
2. **Cross-vendor bitwise parity:** run the existing equality tests (quantize/
   dequantize vs ggml references, attention kernels vs Float64 references) on CUDA —
   catches HIP-specific assumptions cheaply.
3. **Second-device role for item A:** a Strata-style helper tier — experts (disjoint
   from the primary cache; their DISJOINT doc's dedup lesson applies) or the KV paging
   target for A over PCIe. Measure eGPU link width/bandwidth before betting on
   throughput; 12 GiB ≈ 600K int8-KV cells or ~8 GiB of hot experts.
4. **EXPDEC parity (item C):** Strata runs the same bitwise EXPDEC kernels on CUDA and
   HIP with per-arch defaults — the same discipline would give AnviLLM kernels verified
   on both vendors.
**Caveats:** eGPU PCIe bandwidth (x4/x8?) bounds any helper-tier throughput — measure,
don't assume; physical/power setup on galen is the owner's domain.

### E. k8v4-style rotated V quantization (optional research)

**Problem it addresses:** the V-cache quality risk discussed 2026-12-08 — ggml q4_0 V
uses a block-max scale, so one outlier channel coarsens the other 31 values.
**What Strata does:** k8v4 = int8 K + **rotated** 4-bit V; KL 0.0101 vs plain q4_0's
0.0113 (with int8 K). Which rotation they use is not stated in the docs read so far —
check their code (`q4_attn`/KV format sources) before designing ours; their MTP comments
mention an FWHT-128 domain for experts, which may or may not be related.
**Steps:** research spike (rotation choice, cost of rotating at write time — the write
path is already fused in `attn_heads!`); implement as a new cache format behind the
existing format-object interface (`KVCache{K,V}`, `cache_format`); gates: F's KL +
KV_QUANT_PLAN gates 1–5; adopt only if KL beats q4_0 at equal bytes with neutral speed.
**Risk:** research-flavored. **Effort:** medium–large. **Payoff:** better quality-per-
byte for long-context KV; optional.

### G. Parallel slots / continuous batching

**Known gap** (FEATURE_GAPS #4), not Qwen4-specific; llama.cpp has `-np` + continuous
batching; Strata measured 8 concurrent 128-token requests. One slot serializes a pi
session plus any second client.
**Steps (only if multi-client demand materializes):** design doc covering per-slot
state (KV, QSA indexer pools, delta-net recurrent state, hyper-connection streams,
snapshots), worker model, and the memory arithmetic interaction with items A and the
expert cache. Likely after A — paging changes the per-slot memory math fundamentally.
**Risk:** high (largest architectural change). **Effort:** large. **Priority: last.**

## 4. Suggested order

```
V-pass  →  F  →  B  →  D  →  C  →  A (design doc can start early)  →  H  →  I (audit now; hardware on attach)  →  E (optional)  →  G (if demanded)
```

Rationale: verification first (it re-ranks everything); F is a cheap gate that B and E
need; B is the cheapest large win; D and C are contained; A is the long pole — start its
design doc after V1/B land, implement when the card is free for a week; H is the
differentiator on our own hardware; I-1/I-2 need no hardware; E and G are optional/last.

## 5. Open questions (carry into the V-pass)

1. V1–V5 above.
2. Strata's k8v4 rotation: which transform, and is it FWHT-related? (before E)
3. Does the served GGUF's QSA geometry (compress_ratio, top_k, kpool) match what the
   recipe reads? (V5)
4. llama.cpp's QSA status for qwen4exp — parity or dense? (V2)
5. eGPU link width on galen when attached (bounds item I-3's throughput claims).

## 6. Sources

- Strata @ HEAD (commits 2026-12-08): `docs/QWEN4_35B.md` (MTP section STALE — see §0),
  `docs/EXPERTDEC.md`, `docs/QSAROWS.md`, `docs/DISJOINT_EXPERT_CACHE.md`,
  `engine/src/q4lite/q4_mtp.hpp`, `engine/src/q4lite/q4_mtp.cu`,
  `engine/include/strata/core/mtp_head_rule.hpp`,
  `docs/bench-results/2026-10-06-llamacpp-0.6.0/README.md`, `engine/tests/qwen4/README.md`.
- AnviLLM @ galen: `FEATURE_GAPS.md` (stale on qwen4exp), `KV_QUANT_PLAN.md`,
  `DESIGN.md`, `INFERENCE_PLAN.md:300`, `src/recipes/qwen4exp.jl`, `src/qsa.jl`,
  `AnviLLMServer/src/router.jl`.
- Session measurements 2026-12-08/09 (this workspace): layout probe (30.469/15.795/
  12.186 KiB/pos), load logs (ctx 327680, 3.99 GiB free), tok/s probes (95–101 shallow,
  64–67 @125K, TTFT 0.15 s), amd-smi (28829/32624 MB used).
## 2a. V-pass findings (2026-12-09)

**V1 — per-position state composition. RESOLVED; the "free context" hypothesis is dead.**
Decomposition (measured with AnviLLMServer's own `state_layout`/`indexer_bytes` on the
served file, chunk 512):

| format | KV (10 full layers) | scores slope | indexer | target total | draft head | total |
|---|---|---|---|---|---|---|
| f16/f16 | 20.00 KiB | 2.016 KiB | 3.62 KiB | 25.641 | +4.828 | 30.469 ✓ |
| q8_0/q4_0 | 8.12 KiB | 2.016 KiB | 2.16 KiB | 12.301 | +3.494 | 15.795 ✓ |
| q4_0/q4_0 | 5.62 KiB | 2.016 KiB | 1.38 KiB | 9.02 | — | — |

(totals reconcile exactly with `memory_layout`, draft head = 1 full-attention layer of
target shape + its indexer.)

Two findings re-rank the plan:
1. **The indexer keys already follow `cache_type_k`** — `indexer_bytes` (router.jl:123)
   computes rows as `kv_row_bytes(cache_k, dim)`, f16 → q8_0 shrinks the indexer
   3.62 → 2.16 KiB. The §3-A hypothesis "recover ~5–10 KiB/pos by int8-pooling a
   still-f16 `ik`" is **wrong as stated**; there is no un-quantized KV-side surface left
   except the 2.016 KiB scores slope (attention_scratch_length, a per-position term of
   the scores buffer — smaller prey, and it exists in llama.cpp too).
2. **AnviLLM's f16 KV (20.00 KiB/pos) equals Strata's quoted figure exactly** (20,480 B,
   "2 KV heads x 256", 10 layers). At q8_0/q4_0 AnviLLM is *smaller* than Strata's int8
   KV (8.12 KiB vs their 10.28 KiB = 10,560 B). Strata's per-token KV claim was KV-only;
   AnviLLM's is KV+scores+indexer. The engines are at parity per position, not behind.

**V2 — llama.cpp's QSA status. RESOLVED: llama.cpp upstream runs QSA; the local checkout
predates the model.** The sibling checkout (`~/Documents/claude/llama.cpp`, tag b10615,
commit f280b26 — the one DESIGN.md quotes) has **no qwen4exp.cpp at all**. Upstream
master has `src/models/qwen4exp.cpp` (1,518 lines) with full QSA support:
`indexer_n_head`/`indexer_head_size`/`indexer_top_k`, `compress_ratios`,
`indexer_kpool` ("QSA pools the indexer keys of blocks of compress_ratio cells").
Consequence: Strata's QSA prefill lead over llama.cpp is **kernel-level, not
architectural** — a current llama.cpp on this model would also select blocks. The §1
comparison's "Strata's lead grows with context in prompt speed (QSA and its prefill
path)" must be read as *their* prefill kernels vs llama.cpp's QSA kernels, and item B's
pool-layout target stands on AnviLLM's own measured 6–38% quantized-prefill tax alone.
(The served GGUF's compress_ratios confirm the geometry: ratio 4 on 10 of 40 layers,
0 on the 30 recurrent ones.)

**V3 — EXPDEC-equivalence. PARTIALLY RESOLVED; C is narrower than "port".** The decode
path already packs per-slot activations before the routed down-projection:
`glu_gather!` writes all k slots' gate/up results into one contiguous Float32 buffer
(`buf.act`, F·k), then `matvec_gather_routed!`/`mv_id_rw!` read them with `XSTRIDE` —
structurally the same "stage the group's entries" idea as EXPDEC, but staged in a global
buffer rather than shared memory, with the routing weight fused into the same launch
(`combine_segments!` in workgroup memory). The weight side is already chunk-pipelined
(two chunks in flight per lane; 557→574 GB/s against a 637 ceiling, DESIGN.md). What is
NOT established: whether an LDS-resident staging of the packed activations + codebook
(EXPDEC's actual deltas) would add anything on gfx1201's wavefronts — their measured
+1.1% e2e came from removing 9 scattered 4-byte global loads per entry; AnviLLM's
packed-`x` read pattern may already avoid that. **C is downgraded to "measure first":**
a micro-bench of `mv_id_rw!` (µs/call at T=1..4, real geometry) against the EXPDEC
shape decides; do not port blindly.

**V4 — MTP chain. STRUCTURALLY MATCHED.** `draft.jl` implements Strata's documented
`q4_mtp.hpp` chain element for element: `hidden_width = m.streams * m.nembd` (4×2048 =
8192 ✓), `hc_norm!` over the **flat** S·n view ("one group, not 4" ✓), the embedding
RMSNorm (`enorm`) and per-stream hidden norm concatenated `[en; hn]` into one `eh`
projection (their `fc_embedding`/`fc_hidden` fused ✓), the head running its own single
full-attention layer with its own KV cache (`DraftState`) — and `memory_layout` accounts
`indexer_bytes(...; head = true)`, i.e. the head carries its own QSA indexer state
(Strata: "own KV cache and indexer state" ✓). `spread_logits!` plays the mixer-head role.
Remaining: the empirical greedy-equality check (`bench/remeasure/greedy.jl`) — a GPU
task, deferred; the service was stopped for this work. AnviLLM's edges over Strata stand
as assessed: rejection sampling for non-greedy output (`src/rejection.jl`) and
sidecar-GGUF MTP.

**V5 — QSA geometry of the served file. CONFIRMED.** `compress_ratios = [0,0,0,4]×10`
(ratio 4 on layers 3,7,...,39; 0 on the 30 recurrent layers), indexer `key_length = 128`,
`head_count = 4`, attention `head_count = 16`, `head_count_kv = 2`,
`key_length = value_length = 256`, `block_count = 40`, `expert_count = 256`,
`hyper_connection.count = 4`, `embedding_length = 2048`, `context_length = 1048576`.
Matches the recipe header and Strata's quoted geometry ("2 KV heads x 256", top-k block
selection) — nothing to fix.

### Re-ranking after the V-pass

- **B rises** (unchanged target, cleaner justification): the 6–38% quantized-prefill tax
  is AnviLLM's own measured number and unaffected by V2; the pool-layout fix is the
  cheapest large win. F remains its prerequisite gate.
- **A's premise changes**: no free per-position win exists (V1); A is now purely "page
  the non-resident cells", and its arithmetic must start from the measured 12.301 KiB/pos
  (q8_0/q4_0) + 3.494 draft-head, not from a hoped-for reduction. The 1M-ceiling story
  stands (Strata proved 3.09 GiB pinned at 1M with int8 KV + paging) but the design doc
  should assume per-position parity with Strata and win on paging machinery alone.
- **C downgraded** to measure-first (V3): micro-bench before any port.
- **D unaffected** (V4 confirmed the chain; its step 1 measurement is now the entry
  point, and the greedy-equality check folds into D's gate work).
- **H, E, G, I unaffected.** I's eGPU roles stand; I-1 (CUDA audit) remains the
  hardware-free start.

## 2b. Measured decode baseline (2026-12-10)

Qwen4-35B-A3B Q4_K_M on the R9700, AMDGPU 2.13.1, greedy, 128 tokens, median of 3
(`bench/remeasure/qwen4_baseline.jl`); llama.cpp is `~/Documents/claude/llama.cpp-qwen4`
(c3e91d61a, HIP, which does have qwen4exp — this corrects V2's "local checkout predates
the model"), `llama-bench` tg128 at depth.

| depth | llama.cpp q8_0/q4_0 | AnviLLM q8_0/q4_0 plain | + draft head (best nmax) | AnviLLM f16 plain | + draft head |
|---|---|---|---|---|---|
| 1K | 59.9 | 95.7 | 128.0 (1) | 97.5 | 128.3 (1) |
| 4K | 58.5 | 84.7 | 116.2 (1) | 84.5 | 125.6 (2) |
| 32K | 50.2 | 82.0 | 107.7 (2) | 76.3 | 110.1 (2) |
| 64K | 42.6 | 66.5 | 97.7 (2) | 68.4 | 100.8 (2) |
| 125K | 33.9 | 79.2 | 77.9 (1) | 57.3 | 84.3 (2) |

Only the plain q8_0/q4_0 cells at 4K, 32K and 125K are measured after the radix QSA select
(0b251aa), which lifted them from 81.6/73.7/55.3 tok/s; the other cells predate it, and
the deep ones ran with the slower select and are due a rerun.
Acceptance with the draft head is 84–92% at nmax 1 and 57–72% at nmax 2. Prompt speed is
2500 tok/s at 4K (llama.cpp 2100–2500 at shallow depth) and 1346 at 125K (llama.cpp 1617).
A 32768-token draft vocabulary (N2a) changed nothing at 4K/32K (116/108 tok/s).

**Where a plain step goes** (`bench/remeasure/kernel_times.jl`, net device time, q8_0/q4_0,
after the radix select):

| family | 4K µs | 125K µs |
|---|---|---|
| matvec (routed and dense) | 7279 (51%) | 6981 (49%) |
| hyper-connection | 1908 | 1674 |
| QSA attend | 1307 | 1201 |
| router | 1001 | 932 |
| delta-net | 902 | 820 |
| output head | 891 | 888 |
| QSA score + select + index-key | 671 | 1467 |
| total | 14212 | 14183 |

The weights one token reads sum to 3273 MB (`bench/remeasure/step_weight_bytes.jl`,
computed from tensor sizes with 8 of 256 experts per layer, not counted on the device).
The output head reads 540 MB in 0.89 ms (~610 GB/s, near the card's ~640). The
hyper-connection weights read 0.52 GB in 1.9 ms (~270 GB/s). The 4K plain profile above comes from one slow run: its
recorded step is 14.2 ms, where four repeats of the same script and the decode loop give
11.9–12.1 ms (the graph-recorded step the server runs), so its absolute times are ~18% high.
Per kernel, the large matvecs (QKV gate, output head, fused q/k/v) run at 513–623 GB/s; the
matvec family reads 2.64 GB, not 2.2, and its loss is about 590 launches of 9 MB or less
that sit near a 3–6 µs per-launch floor (an empty kernel costs 2.8 µs back to back).

In an nmax 2 cycle (2.28 tokens, 22.5 ms net at 4K) the matvec family is 11.4 ms, the
router 2.5 ms (`route_topk` alone 1.4 ms over 124 one-workgroup launches) and the output
head 2.0 ms; at 125K QSA score grows to 2.2 ms.

**Speculative output equality.** Speculative greedy output can differ from plain with any
cache type. Chunk and step logits agree to ~1e-5 on identical state, but the expert router
has near-ties: on the 46-token prose prompt (f16 cache, nmax 2) layer 20's 8th and 9th
router logits at position 104 are 1.4e-5 apart, the rounding difference between a state
built by chunks and one built by steps swaps one expert, and the text first differs at
generated token 141 where the top two logits are 0.018 apart. With q8_0/q4_0 a ~1e-5
difference can also move a cache value by one quantum. This is the condition
`src/speculate.jl` states (equal wherever chunk and step logits are equal), not a bug;
exact equality would need bit-identical chunk and step kernels.

## 2c. Speculation and long prefill against Strata and llama.cpp (2026-12-11)

**Speculation.** Q4_K_M with the Q4_0 draft head, f16 cache, greedy, after the
hyper-connection fusion (ee03953). Strata's figures are its own R9700 numbers (IQ3_S, int8 KV;
no IQ3_S file of this model is available here). The 951- and 15968-token prompts are rebuilt
from Strata's prompt generator; its own long prompts are not in its repository.

| prompt | plain | nmax 1 | nmax 2 | nmax 3 | Strata `--spec 3` |
|---|---|---|---|---|---|
| code (63 tokens) | 103.1 | 137.6 | **142.7** | 125.2 | 145.9 |
| prose (46) | 103.0 | **123.9** | 118.5 | 104.8 | 127.4 |
| 951 | 102.5 | **122.5** | 117.5 | 101.5 | 143.4 |
| 15968 | 91.2 | **111.4** | 106.7 | 92.3 | 119.7 |

Tokens per cycle match Strata's; the cost per cycle does not. A verify chunk of T tokens costs
10.9 / 13.0 / 15.0 / 17.2 ms for T = 1–4, and the draft head 1.06 / 1.87 / 2.68 ms for 1–3
proposals, so each extra draft costs ~3.2 ms. A third draft is accepted 11–30% of the time
and never pays. Strata averages 1.1–1.6 drafts per cycle through its min-p gate. The levers are
a confidence stop (draft until the head's top probability falls below a threshold) and a cheaper
multi-token verify.

**Long prefill.** Prompt tok/s, q8_0/q4_0 cache: AnviLLM 2523 / 1821 / 1613 / 1337 at
4K / 32K / 64K / 125K against llama.cpp 2499 / 2290 / 2007 / 1617. With an f16 cache AnviLLM
reaches 1977 at 125K against llama.cpp's 1652, so the gap is the quantized cache. Per 512-token
chunk at 125K, q8_0/q4_0 against f16 cache, summed over the QSA layers:

| kernel | q8_0/q4_0 ms | f16 ms | llama.cpp |
|---|---|---|---|
| QSA score | 188.6 | 40.8 | ~21 (tile kernel, 8 tokens share a key tile) |
| QSA attend | 122.5 | 73.1 | 205 (dense flash attention) |
| QSA select | 38.3 | 38.3 | ~9 |

The score kernel dequantizes inside its innermost loop and reads every key once per token.
Measurement traps: inside a 20 GB memory limit the mapped GGUF's page cache crowded out the
per-layer-embedding rows (fixed for loading by fff7dd2); llama.cpp's eval callback inflates
its own timings by ~15%; its speed depends on the context size allocated.

### Where Strata is ahead (2026-12-13)

- **Decode with draft tokens:** 145.9 vs 142.7 tok/s on the code prompt, and 143.4 vs 122.5
  on the 951-token prompt. The 951-token gap is item 3 below.
- **Very long context:** Strata pages the KV cache, so it fits a 1M-token context with
  3.09 GiB pinned. AnviLLM has nothing like it yet (item A).
- **Reach:**
  - NVIDIA, Mac and a desktop app;
  - expert streaming for models larger than RAM.

  AnviLLM has expert offload, but only on AMD.

### Order after the baseline

Strata's own R9700 numbers (`docs/QWEN4_35B.md:407-415`, IQ3_S, int8 KV) are 85.4 tok/s plain
and 145.9 with three drafts: level with AnviLLM plain, ahead with drafts. Its hyper-connection
half-layer is two launches (norm+down+inject, then up+mix, with the combine folded into the
next read) where AnviLLM uses six (487 launches, ~26% of a step).

1. Hyper-connection fusion to Strata's two launches per half-layer (done: ee03953).
2. Prefill at long depth (§2c). The tiled score kernel (a907482, 16 tokens per workgroup) is
   done: score 189.5 → 29.2 ms per 125K chunk, prompt tok/s q8_0/q4_0 1338 → 1714 at 125K and
   1822 → 1940 at 32K (llama.cpp 1617 / 2290), f16 1972 → 2030 at 125K. Next: dequantization
   once per tile in attend (q8_0/q4_0 122.5 ms against f16 73.1), then a faster select
   (38.3 ms against llama.cpp's ~9); then B.
   Attend with 8-value cache loads (5ef0d2f): prompt tok/s q8_0/q4_0 3187 / 2777 / 2342 at
   4K / 32K / 125K (llama.cpp 2499 / 2297 / 1617), f16 3251 / 2893 / 2521; decode q8_0/q4_0
   94.3 at 4K, 87.5 at 125K. Left at 125K per chunk: select 38 ms, score 29, matmul 67, MoE 50.
   Next: a faster select.
3. Speculation window (§2c): find what Strata does on the 951-token prompt (143.4 against
   115.8; not lookup drafting, see below), confidence stop, cost-aware length, the draft head
   in a graph, the router's `route_topk` in a cycle, and a single-step path for lookup-only
   cycles.
4. Startup time: the service took ~29 s to listen and 127 s to load qwen4 before the first
   reply. Decompose (package load, weight reading, GPU kernel compilation, tuning, warm-up)
   before choosing precompile workloads, GPUCompiler's disk cache or loader changes.
5. Later: A, C, E (rotation measured no gain and 4–6% slower decode — decision open),
   G, H, I; the remaining ~1.5 GiB of device memory over llama.cpp.

### Results 2026-12-12

- **Device memory** (81ae841, 5ba5f6f): the dense-attention scratch of QSA layers is sized by
  `dense_until` (645 → 4 MiB in each of the target and the draft head) and the token embedding
  stays in host memory: 1798 MiB less at rest at ctx 327680, q8_0/q4_0, draft head; outputs
  and speed unchanged. About 1.5 GiB over llama.cpp's estimate remains: the draft head's own
  tensors (0.53 GiB), the QSA chunk-score scratch (0.31), recurrent copies (0.49) and ~1 GiB
  unattributed, plus 319 MiB that appear during a 125K prefill.
- **N-gram lookup drafting** (4bb25ce, c8b5417): all five llama.cpp types, with and without the
  draft head. On the four Strata prompts lookup does not beat the head alone (draft-max 2:
  142.4 / 117.1 / 115.8 / 121.0 against Strata's 145.9 / 127.4 / 143.4 / 119.7): at llama.cpp's
  defaults it drafts nothing, and smaller n-grams are accepted ~50% against the head's 60–70%.
  Lookup alone runs at 0.9x plain (10.86 ms per headless cycle against 9.8 ms per step). Verify
  chunks of 16+ tokens differ from single steps by up to ~0.1 in the logits (≤ 8 tokens: 1e-4).
- **Context checkpoints and a host prompt cache** (5fe856b–22eb3bf): `--ctx-checkpoints`,
  `--checkpoint-min-step` and `--cache-ram` as in llama-server, with checkpoints and cache
  bounded together by `--cache-ram`. A side request no longer discards the held conversation;
  a 322,800-token state parks in 1.9 s and returns in 0.4 s. Checkpoints cost ~3% of prompt
  speed; host RSS reaches 7.7 GiB with the cache full.
- **Metal** (deferred): Float16 staging of block caches and AMDGPU as a weak dependency of the
  server are on a parked branch, untested on AMD. On brutus, Qwen3.8-27B with q4_0 caches runs
  prompts at 110 / 58 tok/s at depth 16K / 32K against llama.cpp's 139 / 102; Qwen4 needs
  expert offload on Metal to fit in 32 GB.

### Mistral 5 Nano (2026-12-20)

`NANO_PLAN.md` runs before the queue above. Its measurements feed three items here: D (its MTP
draft head uses the same speculation machinery), C (Nano's decode time is mostly routed-expert
matvecs) and startup time (Nano reads 40 GB from a SATA SSD at load). Its server task budgets
`--cache-ram` together with the expert host tier.
