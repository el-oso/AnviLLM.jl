# DFlash-2 speculative decoding for Muse Glimmer 1.5 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** AnviLLM runs Muse Glimmer 1.5 30B with its DFlash-2 drafter (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) as llama.cpp's `--spec-type draft-dflash` does, and serves it.

**Architecture:** A new `dflash` drafter (`src/dflash.jl`) loads the drafter file and borrows the target's token embedding and raw output matrix. The target's chunk path copies the residual stream entering the drafter's `target_layers`; after every target chunk the drafter turns the kept rows into K/V of its own sliding-window cache (inject). To draft, it runs one non-causal block `[last token, mask × n]`, takes a top-16 per row over the vocabulary, builds the selector lattice on the device, and walks it greedily on the host (draft). `Speculator` verifies with the target's chunk path, as for the MTP head and lookups.

**Tech Stack:** Julia, KernelAbstractions, AMDGPU; GGUFForge.

**Spec:** the user's request (2026-12-20): "add dflash support" for Glimmer 1.5 (its drafter is DFlash-2, not an MTP head). Behavior reference: llama.cpp ca6e2e460, described in `bench/dflash/llamacpp-notes.md` (file:line references; Task 1 copies it and `bench/dflash/drafter-gguf.md` from `.superpowers/`). Reviewed adversarially before approval; the review's findings are folded in.

## Global Constraints

- The drafter computes what llama.cpp's DFLASH2 graph computes (notes §2), including what llama.cpp leaves out for this file: no logit scale or soft-cap on the drafter's logits, no RMS norm on the anchor embedding. Changing either needs the user's approval first, with measured acceptance numbers.
- Speculative decoding keeps the property the existing drafters have (`src/speculate.jl:1-6`): greedy output is the target alone token for token wherever the verification chunk's logits equal the target's own steps. Chunks above 8 positions use Float16 tile parts (`COLS_MAX = 8`); a divergence from plain decoding is accepted only at a near-tie (top-2 gap below the tolerance the existing speculation tests use) and is reported with its gap.
- Glimmer without a drafter, and every other recipe, are bitwise unchanged. Gate for shared-code changes: the muse-glimmer, qwen35, qwen4exp, gemma4 and speculation items.
- Tests never depend on a model file: synthetic GGUFs only. Real files appear only in `bench/dflash/`.
- Options (Task 6) extend the existing ones; existing names and defaults keep working:

  | llama.cpp | AnviLLM |
  |---|---|
  | `--spec-draft-model`, `-md`, `--model-draft` | aliases of the existing `--draft FILE` |
  | `--spec-draft-n-max` (llama.cpp default 3) | alias of the existing `--draft-max` (default stays 2) |
  | `--spec-draft-n-min` (0), `--spec-draft-p-min` (0.0) | new, same defaults |
  | `--spec-draft-sampling {greedy,probabilistic}` | new, default greedy |
  | `--spec-type draft-dflash`, `draft-dflash2` | accepted with a `dflash` draft file; `draft-dflash2` refuses a non-DFLASH2 head |
  | draft file with `general.architecture = "dflash"` | selects DFlash without `--spec-type` ("--draft is the draft-mtp type" becomes "the draft file's type") |

  `--draft-max` above `block_size - 1` is clamped with a warning. TOML `draft`/`draft_max` keep their meaning.
- Non-goals: one sequence at a time (the engine's existing model); context shift stays refused with speculation; no vision; only DFLASH2 with the BASE backbone (other variants refused naming the variant).
- Code: runic; comments in the present tense with no plan references; no `@inbounds` without a benchmark; `isnothing`; fail fast with messages that name the problem. No Python. No hand-written TOML.
- Agent commits end with `Assisted-by: Claude Sonnet <noreply@anthropic.com>`, no Co-Authored-By.
- galen: GPU and heavy CPU jobs through `gpu_safe.sh` with a timeout, one at a time; anvillm.service is not touched.

## Review Focus

1. A drafter whose `target_layers` count times the target's width is not `fc`'s input width, whose vocabulary differs from the target's, that has no `tokenizer.ggml.mask_token_id`, or whose target keeps its embedding on the host: refused at load with the numbers.
2. A rejected draft: later drafts equal those of a fresh drafter state injected with only the committed positions.
3. A request resumed from a snapshot, checkpoint or the prompt cache drafts what a fresh run of the same prefix drafts.
4. Context near its end: the block shrinks only there; elsewhere it is always `draft_max + 1` long (llama.cpp drafts the full configured block); nothing is written past the cache.
5. Prompts longer than the 2048 window: old injected cells are masked as llama.cpp's standard window does (`p1 - p0 >= n_swa`), including inside the non-causal block.

## File structure

- `src/blocks.jl`: ring tolerance for rejected chunks (Task 0).
- `src/model.jl`, `src/prefill.jl`: chunk-path layer-input capture (Task 1).
- `src/dflash.jl` (new): `DFlashHead`, `DFlashState`, loader, inject, block forward, lattice, walk (Tasks 2–4).
- `src/speculate.jl`: drafter hooks (Task 5a), DFlash drafter (Task 5b).
- `AnviLLMServer/src/{engine,checkpoints,router,server}.jl`, `src/ngram.jl`: engine state and options (Tasks 5c, 6); `docs/src/{models,server,speculative}.md`.
- `test/dflash_tests.jl` (new); `bench/dflash/`.

## Sizing (estimates from the review, to be measured in Task 7)

Drafter K/V 20 KB per position in F16, a 2048-window ring about 52 MB; selector tables 207 MB on the device; inject about 1% of the target's per-token work through the chunk `matmul!` path (required: per-position matvecs would re-read `fc` per token); Glimmer 15.7 GB + drafter 1.9 GB + caches ≈ 20 GB at 131072 context.

---

### Task 0: Speculation on sliding-window models

**Files:** `src/blocks.jl` (`enable_trail!` refusal near :629-641, ring sizing near :122), `src/speculate.jl:68`; speculation tests.

- A sliding-window ring of `window + chunk - 1` slots holds every key a later query can see after a rejected verification chunk of at most `chunk` positions; `enable_trail!` accepts such a ring for attention-only states and still refuses it where the claim does not hold (state the condition in the code).
- [ ] **Step 1: Failing test:** "lookup-only speculation on a synthetic muse-glimmer with window 64 and a context past the ring, with rejections, equals plain decoding" (chunks of at most 8, so equality is exact).
- [ ] **Step 2:** Run; it fails with the ring refusal.
- [ ] **Step 3:** Implement; update `docs/src/speculative.md:47`.
- [ ] **Step 4:** Run it, the speculation items and the gate; commit.

### Task 1: Chunk-path layer-input capture, and Glimmer 1.5 loads

**Files:** `src/model.jl` (`ModelState` constructor), `src/prefill.jl` (`chunk_layers!` near :476); `test/dflash_tests.jl`; copy `.superpowers/dflash-llamacpp-notes.md` and `.superpowers/dflash-drafter-gguf.md` to `bench/dflash/`.

**Interfaces:** `ModelState(m, ...; capture = Int[])` (0-based layer indices, ascending, each `< nlayers(m)`; refused for `m.streams > 1`); `captured(st, T) -> AbstractMatrix` (`length(capture) * nembd` rows, one column per position of the last `prefill!`, in `capture` order). The value is the residual stream entering layer `L` before its attention norm (for `L = 0`, the embedding after the target's embedding norm). Chunk path only. Recorded chunk graphs include the copy (a kernel launch if a device `copyto!` is not recordable).

- [ ] **Step 1: Failing tests:** "captured layer inputs equal the Float64 residual stream of a synthetic muse-glimmer at layers [0, 2, 3] for chunks of 5 and 13" (F32 cache, two parts, stated tolerance); "a replayed chunk graph still captures"; "without capture the logits are bitwise unchanged and the state's buffers are the same sizes".
- [ ] **Step 2:** Run; they fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them and the gate; commit.
- [ ] **Step 5: Bench** `bench/dflash/load.jl`: load `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 64 greedy tokens of one prompt, decode tok/s at 1K context. If the recipe refuses the file, stop and report.

### Task 2: The drafter file: load, synthetic writer, refusals, Float64 reference

**Files:** `src/dflash.jl`; synthetic `dflash` GGUF writer beside muse-glimmer's; `test/dflash_tests.jl` with a Float64 transcription of notes §2.2–2.7 and §3.1, written from the notes.

**Interfaces:** `load_dflash(f::GGUFFile, to_device, target::Model) -> DFlashHead` (shares `target.embed` and the target's raw output matrix, not its output norm, scale or soft-cap); variant detection as notes §0. Check that BF16 row gathers and matvecs exist and that `matmul!` accepts `K = 33280`; add what is missing here.

- [ ] **Step 1: Failing tests:** the refusals of Review Focus 1 and "a DSPARK or LILICORR file is refused naming the variant"; "the Float64 reference reproduces hand-computed values on a 2-channel, 3-token conv and a 2×2 lattice" (checks the reference itself).
- [ ] **Step 2–4:** Run (fail), implement, run; commit.

### Task 3: Inject pass and drafter state

**Files:** `src/dflash.jl`; `test/dflash_tests.jl`.

**Interfaces:** `DFlashState(head, target; ctx, chunk)` (a ring of `window + chunk - 1` cells per layer when the drafter's layers are all sliding; `chunk >= block_size`); `inject!(ds, head, feats, pos, T)` writes K/V of every drafter layer for `T` positions from `T` captured columns, through the chunk `matmul!` path.

- [ ] **Step 1: Failing test:** "inject writes the reference K/V for 20 positions starting past the window" (synthetic drafter: `target_layers = [0, 2, 3]`, 2 layers, block 8, conv kernel 2, group 4, rank 16, top-k 4, window 6).
- [ ] **Step 2–4:** Run (fail), implement, run; commit.

### Task 4: Draft block, top-k, lattice and walk

**Files:** `src/dflash.jl`, attention and top-k kernels as needed; `test/dflash_tests.jl`.

**Interfaces:** `draft_block!(ds, head, anchor, pos0, n)` runs `[anchor; mask × n]` at `pos0 .. pos0 + n`: conv on both sides of attention and FFN (coefficients from the pre-conv input, zero left pad inside the block), attention to injected cells and the whole block with the window bound `p1 - p0 < window` per query (non-causal: a per-query bound, e.g. last key `pos0 + n` and first key `max(p1 - window + 1, 0)`); logits for rows `1..n` only; top-k per row over the full vocabulary (a new kernel: `route_topk!` stops at 1024); the lattice rows on the device; `select_drafts!(drafts, ds, n; p_min = 0) -> Int` copies `n × (k + k²)` floats and walks them on the host (notes §3.1). Existing attention kernels keep their behavior.

- [ ] **Step 1: Failing tests:** "block hidden rows equal the reference at `pos0 >= window`"; "candidates equal the reference as sets by token id, and the lattice scores equal it"; "the walk, including p_min stopping, equals the reference walk".
- [ ] **Step 2–4:** Run (fail), implement, run; commit.

### Task 5a: Drafter hooks in the speculator (behavior-preserving)

**Files:** `src/speculate.jl`.

- Extract the drafter-specific parts of `Speculator` (`cycle!`'s draft, the after-chunk step, `settle!`, `first_token!`, `warm_chunks!`) into methods dispatched on the drafter type, so DFlash (and the later Nano MTP head) add methods. No behavior change.
- [ ] Run the speculation items before and after; identical results; commit.

### Task 5b: DFlash in the speculator

**Files:** `src/speculate.jl`, `src/dflash.jl`; `test/dflash_tests.jl`.

**Interfaces:** `Speculator(m, head::DFlashHead, st, ds::DFlashState; nmax, n_min = 0, p_min = 0, lookup, sampling, seed)` (positional, like the MTP form). Every target chunk (prompt chunks and verification) injects; after verification only the kept `a + 1` rows are injected (no cell removal: draft attention reads positions up to `pos0 + n` only, so stale block cells are never read). The block is always `nmax + 1` long except at the context end. Greedy under temperature uses `propose_point!` as lookup drafts do; probabilistic mode proposes q as the softmax of the chosen row's k scores at the request temperature (a sparse-q proposal). Warm the inject and block sizes in the constructor.

- [ ] **Step 1: Failing tests:**
  - "greedy DFlash speculation gives the target-alone tokens for 200 tokens with drafts accepted", with a rigged synthetic pair (a bigram target and selector tables that encode it) so acceptance is not chance;
  - "drafts after a rejection equal those of a fresh state injected with only the committed positions";
  - "sparse-q verification accepts and replaces as `verify!`'s rule says" at the `verify!` level with hand-made lattice rows;
  - "a block near the end of the context drafts fewer tokens and writes nothing past it";
  - "a cycle makes no device allocations once warm".
- [ ] **Step 2–4:** Run (fail), implement, run with the speculation items and the gate; commit.

### Task 5c: Drafter state in the engine

**Files:** `AnviLLMServer/src/engine.jl` (`Drafting`, `resume!`, `fall_back!`, snapshots), `checkpoints.jl`, `router.jl` (`memory_layout`); server tests.

- `Drafting.state` takes a `DFlashState`; snapshots, checkpoints and the prompt cache save and restore the drafter's ring (about 52 MB each) with the target's; `memory_layout` has a `dflash` branch (weights, ring, selector tables, capture buffer).
- [ ] **Step 1: Failing tests:** "a request resumed from a snapshot drafts what a fresh run of the same prefix drafts" (synthetic pair; checkpoint and prompt cache likewise); "memory_layout counts a dflash drafter's ring and tables".
- [ ] **Step 2–4:** Run (fail), implement, run; commit.

### Task 6: Server options and docs

**Files:** `AnviLLMServer/src/server.jl`, `router.jl`, `engine.jl`; `src/ngram.jl` (`spec_types_from_names`: `draft-dflash`, `draft-dflash2` become supported with a dflash draft; `draft-dspark` stays unsupported); `docs/src/models.md`, `docs/src/server.md`, `docs/src/speculative.md`; server tests.

- The table in Global Constraints. The router passes the new options to workers.
- [ ] **Step 1: Failing tests** (config level, synthetic files): "a dflash draft file selects DFlash without --spec-type"; "-md and --spec-draft-n-max are aliases of --draft and --draft-max"; "--draft-max 20 with a block-16 drafter is clamped to 15 with a warning"; "draft-dflash2 with a non-DFLASH2 drafter is refused naming the variant".
- [ ] **Step 2–4:** Run (fail), implement, run; commit.

### Task 7: Real-model acceptance

**Files:** `bench/dflash/accept.jl`; `DESIGN.md`.

- [ ] **Step 1:** Six prompts of `bench/nano/prompts/`, greedy, 1024 tokens, Glimmer 1.5 alone and with DFlash at `draft_max` 3, 7 and 15. Tokens with DFlash equal tokens without, except a first divergence at a near-tie, reported with its gap.
- [ ] **Step 2:** llama.cpp ca6e2e460 with `--spec-type draft-dflash -md <drafter>`, same prompts and `draft_max`. (a) The first cycle's draft per prompt (identical context) equals llama.cpp's token for token, near-ties aside; if llama.cpp does not log drafts, add a one-line local print in the llama.cpp worktree, not committed. (b) Mean accepted length per cycle within 5% of llama.cpp's at each `draft_max`. A miss is a bug to find before Step 3; the open questions of notes §6 are where to look first, and any change there goes to the user.
- [ ] **Step 3:** Decode tok/s for both engines, prefill tok/s with injection on a 7.8K prompt, VRAM; record in `DESIGN.md` with the best `draft_max`; commit the bench script and docs.
- [ ] **Step 4:** The full test suite as the merge gate.
