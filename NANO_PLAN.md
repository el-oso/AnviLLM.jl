# Plan: Mistral 5 Nano (`nemochonk`) with a three-tier expert store

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fast decode of Mistral 5 Nano (GGUF arch `nemochonk`, 95B total / ~6.7B active, IQ3_M) on galen's R9700. Target: at least 46 tok/s (1.5× llama.cpp's 30.6), measured. Host memory stays bounded under the 20G cgroup, the disk is never re-read in a loop, and logits are bit-for-bit equal to running entirely on the device.

**Why no quality trade:** fetching missed experts costs ≈ 1.3 ms of a 12–18 ms token. Quantizing rarely used experts more coarsely, or skipping low-weight misses, could save at most that much (≈ 8–10%), so this plan buys speed only through things that keep the numbers: the tiered store, MTP speculation (Task 9) and, in the follow-up plan, parallel branches.

**Architecture:**
- A `nemochonk` recipe built from new blocks:
  - static hyper-connections;
  - a three-update gated delta net;
  - a per-token indexer for the MQA layers;
  - a latent MoE with non-gated experts.
- `offload.jl` gains a tiered expert source:
  - Tier 1 is VRAM: a static resident set plus the existing LRU.
  - Tier 2 is a pinned anonymous host buffer, filled once at load.
  - Tier 3 is the rarest experts, read with `pread` into pinned staging on a miss.
- The GGUF is never registered or prefaulted for experts.
- Tier membership comes from a calibration file of per-layer expert counts that AnviLLM records itself.

**Tech stack:** Julia, KernelAbstractions, AMDGPU (ext), GGUFForge, the TOML stdlib, TestItems.

**Spec:** this document, plus the measurements behind it in the memory note `project_nano-offload-design`.
- 28 MoE layers, 512 experts, top-10.
- Held-out simulation, VRAM 22 GiB static + 4 GiB LRU, host 11 GiB, disk 3.5 GiB: 1.48 host misses + 0.08 disk reads per token, ≈ 1.3 ms of transfer per token (worst prompt 2.65 ms).
- llama.cpp's `src/models/nemochonk.cpp` (master ca6e2e460) is the reference for the model's math. It is not a template for the engine's design.

**Out of scope, with its own plan after Task 8 has measured the compute profile:**
- running each layer's routed-MoE branch concurrently with its attention/SSM branch (the router and `ffn_latent_down` read the streams before the mixer, `nemochonk.cpp:255`);
- cross-layer co-activation prefetch;
- seeding the LRU from prefill counts.

## Global Constraints

- No Python, in any capacity.
- Logits with the tiered store equal the all-on-device logits bit for bit. Any change to numerics needs the user's approval first.
- Host memory: the model process runs under `gpu_safe.sh` (MemoryMax=20G, MemorySwapMax=0). The cgroup's `memory.peak` during load and a 4096-token decode must stay under 18 GiB.
- The page cache must not grow by more than the staging ring during steady decode.
- The GPU is used only through `~/Documents/claude/anvillm-scratch/gpu_safe.sh LOG cmd...`, one job at a time, each with a timeout.
  - Never touch `anvillm.service`, and put no test models under `~/Documents/claude/ornith15/models`.
  - The Nano GGUF is at `~/Documents/claude/models/nano/Mistral-5-Nano-95B-A7B-IQ3_M.gguf`.
- Tests during iteration: JuliaMCP `julia_run_testitems` with a name filter and `max_workers = 1`. The full suite runs only as the gate before each merge.
- **Code:**
  - run runic;
  - comments in the present tense, with no plan references;
  - no `@inbounds` without a benchmark;
  - `isnothing`;
  - fail fast with messages that name the problem.
- No hand-written TOML: the calibration file is written with `TOML.print`.
- **Commits:**
  - to master (worktrees only for isolation);
  - agent commits end with `Assisted-by: Claude Sonnet <noreply@anthropic.com>`;
  - never commit `Pkg.test`'s Project/Manifest edits.
- Existing recipes stay bitwise unchanged. The qwen35, qwen4exp and gemma4 test items in `test/model_tests.jl` and `test/qwen4exp_tests.jl` are the gate for every shared-code change.

## Review Focus

1. Context crossing 2048 cells mid-generation, or inside a prompt chunk: the indexer switches from dense to top-2048 there, and the output must equal a Float64 reference on both sides (Task 3).
2. The host tier cannot be allocated (cgroup near its limit, or ROCm's failed-allocation VM-heap bug): load fails with an error naming the requested size and frees everything already allocated (Task 6).
3. A calibration file recorded on a different file or quant: load refuses it and names both files (Task 5).
4. A short or failed `pread` of a disk-tier expert: it throws, never uploads partial weights (Task 6).
5. Speculative rollback through the three-update recurrent state: a trail restores any position of a chunk exactly (Task 2).

---

## File structure

| File | Responsibility |
|---|---|
| `src/hcstatic.jl` (new) | Static hyper-connections: `HCRead`, `HCWrite`, and `NCBlock`, which wraps a mixer and an FFN with nemochonk's read/write order, including the extra `hc_moe_read`. |
| `src/householder_dn.jl` (new) | `HouseholderDeltaNet`: `r` delta updates per token, decay on the first, value width smaller than the state, gate before the per-head norm. |
| `src/token_indexer.jl` (new) | `TokenIndexer` / `IndexedAttention`: LayerNorm'd per-token indexer keys, relu-weighted head scores, top-2048 mask, dense when cells ≤ 2048. It reuses qsa.jl's radix selection where its contract fits. |
| `src/latent_moe.jl` (new) | `LatentMoE`: sigmoid router with score-space bias, latent down, non-gated relu² experts with clamp, routed norm, latent up, and a non-gated shared FFN. `ReluSqFFN` for the dense layers. |
| `src/recipes/nemochonk.jl` (new) | `recipe(::Val{:nemochonk}, f, to_device)`, `draft_recipe(::Val{:nemochonk}, ...)`, `nemochonk_synthetic`, and `synthetic_ggufs(::Val{:nemochonk})`. |
| `src/expert_store.jl` (new) | `ExpertStore`: calibration I/O, the tier assignment, the host buffer fill, disk reads into staging, and the per-expert source lookup. |
| `src/offload.jl` | Non-gated experts. `fill_slot!` and the uploader get sources from `ExpertStore`. A static resident segment sits outside the LRU list. The MTP layer is included. The store replaces `prefault!` and `register_range!`. |
| `src/AnviLLM.jl` | Includes the new files. |
| `AnviLLMServer/src/{engine,server,router}.jl`, `docs/src/server.md` | Server wiring for the new options. |
| `test/nemochonk_tests.jl` (new) | All new test items. |

---

### Task 1: Static hyper-connections and the nemochonk block wrapper

**Files:** create `src/hcstatic.jl`; modify `src/AnviLLM.jl`; test `test/nemochonk_tests.jl`.

**Interfaces:**
- Produces:
  - `HCRead(w::AbstractVector{Float32}, norm, eps)`: `read!(y, r::HCRead, streams, n)` computes `y = rmsnorm(Σ_k w[k] * streams[k])`.
  - `HCWrite(mix::AbstractMatrix (3×3), w)`: `write!(streams, h::HCWrite, u, n)` computes `streams'[i] = Σ_k mix[k,i] * streams[k] + w[i] * u`.
  - `NCBlock(mixer, ffn; attn_read, moe_read::Union{Nothing,HCRead}, attn_write, ffn_read, ffn_write)` with the junction order in `nemochonk.cpp:252-279`.
  - `HCHead(read::HCRead)` as the `OutputHead.pre`.
- Consumes: the `Model(streams = S)` plumbing and the `HCBlock` junction pattern from `src/hyperconn.jl`.

- [ ] **Step 1:** Read the GGUF orientation of `hc_*_mix` ({3,3}, k fastest) and confirm it against `nemochonk.cpp:246-250`. Write the finding as the docstring of `HCWrite`.
- [ ] **Step 2: Write the failing test.** Test item "nemochonk hyper-connection reads, writes and head equal a Float64 transcription of llama.cpp's graph": random streams for S = 3 and n = 64, random `w` and `mix`.
  - Assert `maximum(abs, y .- y64) ≤ 1f-5 * maximum(abs, y64)` for the read, the write and the head.
  - Assert the `moe_read` output is computed from the streams *before* the mixer's write. Use a mixer that adds a constant and check the moe read does not see it.
- [ ] **Step 3:** Run it with `julia_run_testitems` filtered to that name. Expected: fails, because `HCRead` is undefined.
- [ ] **Step 4:** Implement the types and their device kernels (one kernel per read and per write; S is a `Val`).
- [ ] **Step 5:** Run the test (pass), then the existing qwen4exp hyper-connection items (unchanged), then commit "Add static hyper-connections for nemochonk".

### Task 2: Householder gated delta net

**Files:** create `src/householder_dn.jl`; test `test/nemochonk_tests.jl`.

**Interfaces:**
- Produces:
  - `HouseholderDeltaNet(spec::HDNSpec, wq, wk, wv, wgate, walpha, wbeta, conv, dt_bias, a, norm, wo)`, where `HDNSpec(heads = 24, dk = 128, dv = 64, r = 3, conv = 4, eps_l2 = 1f-6, eps_norm)`.
  - `state_for(::HouseholderDeltaNet, ...)`, which gives the conv state of 3 × 16896 channels and an S state of `heads × dk × dv` (the graph pads values to `dk`, but the padded columns stay zero and are never read).
  - Trail and snapshot support with the same interface as `GatedDeltaNet` (`src/blocks.jl:572+`).
- The op order is `nemochonk.cpp:377-428`:
  - conv over the concatenation [q | k(r,h,d) | v(r,h,v)], then SiLU;
  - L2 norm of q and k;
  - `beta = sigmoid(wbeta*x)` with r per head;
  - `g = softplus(walpha*x + dt_bias) * a`, applied on update 1 only;
  - v zero-padded to dk;
  - q read after update r;
  - output rows 1:dv, times `1/sqrt(dk)`;
  - `out .* silu(wgate*x)`, then per-head RMSNorm, then `norm` (1536), then `wo`.

- [ ] **Step 1:** Read `ssm_a`'s sign convention and whether `decay_min` is present in the Nano GGUF and in `llama-model.cpp`'s nemochonk loader. Record both in `HDNSpec`'s docstring.
- [ ] **Step 2: Write the failing tests.**
  - "a Householder delta net step equals a Float64 transcription of llama.cpp's graph": 1, 5 and 64 tokens, relative error ≤ 1f-4 on the output and on the state.
  - "a trail rolls back the Householder delta net's state to any position of a chunk": a 37-token chunk, roll back to every position p, then re-run p+1 and compare against a fresh run. The state must be equal bit for bit.
- [ ] **Step 3:** Run them; they fail.
- [ ] **Step 4:** Implement. Reuse `delta_step!`'s kernel structure, but put the r-update loop inside one kernel launch per token chunk. Leave qwen35's `GatedDeltaNet` untouched.
- [ ] **Step 5:** Run the tests (pass), then the qwen35 delta-net items (unchanged), then commit "Add the Householder gated delta net".

### Task 3: Per-token indexer and indexed MQA

**Files:** create `src/token_indexer.jl`; test `test/nemochonk_tests.jl`.

**Interfaces:**
- Produces:
  - `TokenIndexer(wk, k_norm_w, k_norm_b, q_norm_w, q_norm_b, wq_b, proj; heads = 4, dim = 128, top = 2048, eps)`;
  - `IndexedAttention(attn::Attention, idx::TokenIndexer)`.
- Attention is MQA with nh = 16, nkv = 1, hd = 256, no rope, no q/k norm and scale `1/sqrt(256)`. Check `AttentionSpec` with `rot = 0` and the optional q/k norms first; make the norms optional if they are not.
- Indexer keys are stored per cell in the layer state.
- When cells > 2048, each position attends to the cells that win `Σ_h relu(q_h·k_j) * w_h` (with `w = proj*x / sqrt(512)`) under the causal mask, top 2048.
- Ties resolve to the lower cell, matching qsa.jl's rule.

- [ ] **Step 1: Write the failing tests.**
  - "nemochonk indexer selection and attention equal a Float64 transcription of llama.cpp's graph": cell counts 100, 2048, 2049 and 5000; token counts 1, 7 and 300.
  - "an indexed attention layer that crosses 2048 cells inside a chunk equals the per-token result" (Review Focus 1): a chunk spanning cells 2000–2100 must equal the same tokens run one at a time.
- [ ] **Step 2:** Run them; they fail.
- [ ] **Step 3:** Implement. Reuse qsa.jl's radix top-k and sparse attention kernels with a block size of 1 if their tests' contract (equal scores go to the lower index) holds; otherwise write a dedicated selection and say why in the docstring.
- [ ] **Step 4:** Run them (pass), then the QSA items (unchanged), then commit "Add the per-token indexer for nemochonk attention".

### Task 4: Latent MoE (all experts on device) and the nemochonk recipe

**Files:** create `src/latent_moe.jl` and `src/recipes/nemochonk.jl`; test `test/nemochonk_tests.jl`.

**Interfaces:**
- Produces:
  - `relusq_clamp(x) = (y = max(16f0 * tanh(x / 16f0), 0f0); y * y)`. One definition, used by every kernel.
  - `ReluSqFFN(up, down)`.
  - `LatentMoE(router, bias, latent_down, up_exps, down_exps, routed_norm, latent_up, shared::ReluSqFFN; k = 10, scale = 3.16f0)`.
  - `recipe(::Val{:nemochonk}, f, to_device)` returns a `Model`.
  - `nemochonk_synthetic(; layers = 6, experts = 16, mtp = false)` returns a path to a synthetic GGUF in a temp dir. It has the real pattern: dense, recurrent, MQA every 4th, MoE.
  - `synthetic_ggufs(::Val{:nemochonk})`.
- Routing (`llama-graph.cpp:2439-2600`):
  - `p = sigmoid(logits)`;
  - select the top-k of `p .+ bias`;
  - the weights are `p` at the selected experts, divided by `max(sum, 6.1f-5)`, times `scale`.
  - Expert e computes `down_e * relusq_clamp.(up_e * latent)`.
- The expert input is `latent_down * shortcut`, where `shortcut` is the `moe_read` from Task 1. The shared FFN reads the post-mixer `ffn_read`.
- The result is `shared + latent_up * rmsnorm(Σ w_e y_e, routed_norm)`.
- The `MoE` struct's `gate_up.M == 2*down.K` assertion stays for gated models. `LatentMoE` is a separate block with a unary-activation gather (`matvec_gather!` with `relusq_clamp`) and, for chunks, `matmul_experts!` without GLU packing.

- [ ] **Step 1: Write the failing tests.**
  - "latent MoE routing and output equal a Float64 transcription of llama.cpp's graph": include a near-tie between two biased scores, to check that the bias affects selection but not the weights.
  - "nemochonk prompt chunks run every block kind and leave the state forward! would" (pattern of `test/qwen4exp_tests.jl:327`).
  - "nemochonk greedy decoding of the synthetic model is deterministic across chunk sizes 1, 8 and 64".
- [ ] **Step 2:** Run them; they fail.
- [ ] **Step 3:** Implement `latent_moe.jl`, then the recipe, mapping every tensor named in `nemochonk.cpp`. Unknown or missing tensors throw with their names. Dense FFN goes at layers whose `feed_forward_length` > 0; MoE goes where `ffn_up_exps` exists.
- [ ] **Step 4:** Run them (pass), then commit "Add the nemochonk recipe with on-device latent MoE".

### Task 5: Expert routing counts and the calibration file

**Files:** create `src/expert_store.jl` (calibration part); modify `src/offload.jl` (trace hook); test `test/nemochonk_tests.jl`.

**Interfaces:**
- Produces:
  - `record_expert_counts(model, prompts::Vector{String}; tokens = 4096)::Matrix{Int}` (layers × experts). It counts the top-k of every generated position from the offload's routing trace.
  - `write_calibration(path, f::GGUFForge.GGUFFile, counts)`, which uses `TOML.print`. The keys are `file_size`, `tensor_data_hash` (a hash of the expert tensor headers' names, shapes and types), `layers`, `experts` and `counts` (an array of arrays).
  - `read_calibration(path, f)::Matrix{Int}`.
  - The default path is `NAME.experts.toml` beside the GGUF.

- [ ] **Step 1: Write the failing test.** "a calibration file round-trips and is refused for another file" (Review Focus 3).
  - Write and read on synthetic model A and get equal counts.
  - `read_calibration` on synthetic model B throws an error whose message contains both file paths.
- [ ] **Step 2:** Run it; it fails.
- [ ] **Step 3:** Implement.
  - Counting uses the ids the offload already copies to the host (`hids`) when `trace = true`, so it adds no device work.
  - A calibration run uses an empty static set and an LRU-only store, so it works before any file exists.
- [ ] **Step 4:** Run it (pass), then commit "Record expert routing counts to a calibration file".

### Task 6: Tiered expert store in the offload

**Files:** modify `src/expert_store.jl` and `src/offload.jl`; test `test/nemochonk_tests.jl` and `test/model_tests.jl` (existing offload gates).

**Interfaces:**
- Consumes: `read_calibration` (Task 5); `host_alloc` / `host_free` / `copy_to_device_async!` (ext).
- Produces:
  - `ExpertStore(f, counts; vram_static_bytes, host_bytes, staging = 8)`.
  - Tier assignment: experts are ranked across all layers by count per byte (descending). The static set fills `vram_static_bytes`, the host tier fills `host_bytes` with the next experts, and the disk tier is the rest. Ties go to the lower (layer, expert).
  - `source(store, layer, e)::Union{HostSrc, DiskSrc}`.
  - `load_model(...; expert_cache_mib, expert_static_mib = 0, expert_host_mib = 0, expert_calibration = nothing)`. With `expert_host_mib == 0` and no calibration, today's mmap path is unchanged.
- Offload changes:
  - Non-gated layers have `gate_len = 0`, and `up` takes the first-matrix role.
  - Static slots are preloaded at load (`key_of`, `slot_of` and `tab` set) and live outside the LRU list, so `victim`, `refill!`, `rank` and `begin_chunk!` never see them.
  - The LRU pool size is `expert_cache_mib`.
  - The MTP layer's experts join the store as one more layer.
- Host tier: filled at load by `pread` into the `host_alloc` buffer in 64 MiB chunks, with `posix_fadvise(DONTNEED)` after each chunk. Static experts are uploaded from the same chunked reads.
- Disk misses:
  - A dedicated reader task `pread`s into one of `staging` pinned buffers and hands a ready request to the uploader. The uploader never blocks on I/O.
  - A staging buffer is reused only after its copy's event is done.
  - A short read throws.

- [ ] **Step 1: Write the failing tests.**
  - "tiered expert store: chunks, decode steps and speculation equal the all-on-device model's bit for bit": synthetic nemochonk with 16 experts, calibration from a short run, static 4, LRU minimum, host 6, disk the rest. Assert `static_hits > 0`, `host_misses > 0`, `disk_reads > 0`, and that the logits hash equals the all-on-device run.
  - "a host tier that cannot be allocated fails the load with its size and frees what was allocated" (Review Focus 2). Inject a failing `host_alloc` through the ext's test hook; device memory afterwards must equal device memory before.
  - "a short read of a disk-tier expert throws and uploads nothing" (Review Focus 4). Truncate a copy of the synthetic file.
- [ ] **Step 2:** Run them; they fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the new items, then the existing offload gates. They must pass unchanged:
  - `test/model_tests.jl` "expert offload (Ornith-1.5-35B …)" and the gemma-4-26B item;
  - `test/qwen4exp_tests.jl:576`;
  - the synthetic qwen35moe offload item.
- [ ] **Step 5:** Commit "Add a tiered expert store to the MoE offload".

### Task 7: Server options

**Files:** modify `AnviLLMServer/src/engine.jl` (kwargs near :134 and :302), `server.jl` (CLI table near :733, numeric list :734, overrides :818), `router.jl` (`OVERRIDE_KEYS` :427, validation :466, `ModelEntry` :327, `memory_layout` :224 counts `expert_host_mib` as host RAM, and the `Engine` call at :945), and `docs/src/server.md`; test with the existing server tests.

**Interfaces:**
- CLI flags `--expert-static-mib`, `--expert-host-mib` and `--expert-calibration PATH`.
- Router TOML keys `expert_static_mib`, `expert_host_mib` and `expert_calibration` (a path resolved relative to the toml, like `draft`).
- `ModelEntry` gains fields, so update the positional construction at `AnviLLMServer/test/server_gpu_tests.jl:635`.

- The host prompt cache (`--cache-ram`, up to 7.7 GiB host RSS when full) and `expert_host_mib` share the process's host budget. The router refuses an entry whose `expert_host_mib + cache_ram` exceeds `host_budget_mib`, a new server option with default 16384.
- [ ] **Step 1: Write the failing tests.**
  - "router entries accept the expert store keys and reject a negative host size": extend the validation tests near `server_tests.jl:819`.
  - "a router entry whose expert host tier and prompt cache exceed the host budget is refused with both sizes in the message".
- [ ] **Step 2:** Run it; it fails.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run it (pass), then commit "Expose the tiered expert store in the server".

### Task 7a: Offload sizing by need, and counting offloaded experts

Added 2026-12-20, approved by the user, after the first real-model run could not load or calibrate.

**Files:** modify `src/offload.jl` (`build_offload`/`ExpertOffload` pool sizing, the "a prompt chunk needs at least" check), `src/expert_store.jl` (`record_expert_counts`), and the offloaded latent MoE path; test in `test/nemochonk_tests.jl` and the existing offload gates.

- Pool sizing: every pool class first gets the slots one prompt chunk needs (the `E + 8` the existing check enforces), then the remaining cache is split across classes by layer count as today. The load refuses only when the whole cache cannot cover the per-class minimums, and the message names the total needed. With one pool class (qwen35moe, qwen4exp, gemma4) the slot counts must be what they are today for any cache that loads today.
- Counting: `record_expert_counts` works on an offloaded model. The tally reads the routed ids in the offloaded latent MoE path as it does in the on-device path; the `graphs = false` guards stay.
- [ ] **Step 1: Write the failing tests.**
  - "a cache too small for a class's proportional share loads when it covers every class's chunk minimum": a synthetic nemochonk with two pool classes (one layer's down projection in a different quant).
  - "the cache-size error names the total a prompt chunk needs across classes".
  - "record_expert_counts on an offloaded nemochonk equals the counts on the all-on-device model".
- [ ] **Step 2:** Run them; they fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them, the whole nemochonk file and the offload gates (qwen4exp, the synthetic qwen35moe offload item, the mailbox items); commit.

### Task 7b: The tekken-num3 tokenizer and Nano's chat template

Added 2026-12-20, approved by the user: AnviLLM had no pre-tokenizer for `tokenizer.ggml.pre = "tekken-num3"`.

**Files:** modify `src/tokenizer.jl`; test in the tokenizer tests with a synthetic vocabulary; bench check `bench/nano/tokenize_check.jl`.

- Follow llama.cpp `src/llama-vocab.cpp` (`LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3`, at commit ca6e2e460): the tekken word classes, digits in right-aligned groups of three (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`, then `\p{N}{1,2}`), the punctuation and whitespace alternatives as for tekken, `ignore_merges = true`, `add_bos = true`, `clean_spaces = false`.
- The chat template stored in the GGUF renders through AnviLLM's existing template path; if it does not, add what it needs.
- [ ] **Step 1: Write the failing tests** (synthetic vocabulary, no model file): digit grouping ("1234567" → "1", "234", "567"), letter-case word splits, punctuation with trailing newlines and slashes, whitespace runs, and whole-word lookup before merges.
- [ ] **Step 2:** Run them; they fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them and the existing tokenizer tests; commit.
- [ ] **Step 5: Bench check on the real file.** `bench/nano/tokenize_check.jl` tokenizes the six rendered prompts and the six llama.cpp transcripts, and compares the ids with llama.cpp's `llama-tokenize` on the same text: equal everywhere. Commit the script.

### Task 8: Real-model acceptance and measurement

Run on galen through `gpu_safe.sh`, one job at a time, each with a timeout. No new code except a bench script `bench/nano/accept.jl`.

- [ ] **Step 1: Calibration.** Run `record_expert_counts` on the six eval prompts in `bench/nano/prompts/` (copied from `julia_training/eval/tasks`: dispatch_types_03, performance_05, metaprogramming_02, strings_io_dates_04, lessons_07, linalg_sparse_02), greedy, 512 tokens per prompt (about 12 min of decode at 4–5 tok/s plus a 95 s load; timeout 18 min). Print the cumulative counts after 256 and after 512 tokens of every prompt, and report how far the tier membership (the top experts per layer at the static and host sizes) agrees between the two. A larger run needs the user's approval. Write `Mistral-5-Nano-95B-A7B-IQ3_M.experts.toml`.
- [ ] **Step 2: Bitwise across tier sizes.** Greedy 512 tokens with (static 22 GiB, LRU 4, host 11) and with (static 10, LRU 4, host 11). The logits hashes must be equal: tier membership must not change the numbers.
- [ ] **Step 3: Agreement with the model's reference implementation.** Feed AnviLLM the llama.cpp greedy transcripts logged on 2026-12-20 (same prompts, teacher-forced) for the first 64 generated positions of each prompt. At each position let g = AnviLLM's largest logit minus its logit for llama.cpp's token (g = 0 where they agree). Any position with g ≥ 0.30 is a bug to fix before Step 4. Report, per prompt, the number of positions with g > 0 and the largest g. The limit is about 2.8 times the spread of llama.cpp's own top-two margin between two valid configurations (`--n-cpu-moe 28`, `-ub 16`), measured on lessons_07 with `bench/nano/logit_diff.jl`; llama.cpp fails a 0.05 first-divergence limit against itself. Also compare full-vocabulary logits on linalg_sparse_02 (one llama.cpp dump, one `logits`-mode run) with `logit_diff.jl`: steps whose RMS difference exceeds llama.cpp's own `-ub 16` self-difference on lessons_07 (0.47 at the prefill position, 0.16 at decode steps) are reported to the user.
- [ ] **Step 4: Memory.** Record the scope's `memory.peak` and `memory.events` during load and during a 4096-token decode. Expect peak under 18 GiB, zero `max` events, and page cache flat during decode.
- [ ] **Step 5: Speed.** Decode tok/s at 1K and 8K context (same-prompt and other-prompt columns) and prompt tok/s at 7.8K. Decompose per token: device compute, demand waits, disk reads. Record in `DESIGN.md`, and in `IMPROVEMENT_PLAN.md` if below llama.cpp's 30.6 tok/s.
- [ ] **Step 6:** The full test suite as the merge gate. Then commit the bench script and the doc updates.

### Task 9: MTP draft head

**Files:** modify `src/recipes/nemochonk.jl`; test `test/nemochonk_tests.jl`; add measurement to `bench/nano/accept.jl`.

**Interfaces:**
- Produces `draft_recipe(::Val{:nemochonk}, f, to_device, model)`, a `DraftHead` whose block follows `nemochonk.cpp:283-308`:
  - `x = eh_proj * [rmsnorm(embed(t), enorm); rmsnorm(h, hnorm)]`, where `h` is the trunk's `HCHead` output (read plus `output_norm`), not a stream;
  - plain residuals with no hyper-connections;
  - `IndexedAttention` with its own KV cache and indexer keys;
  - `LatentMoE` routed from `rmsnorm(x, ffn_pre_exp_norm)`;
  - then `shared_head_norm` and the shared `output`.
- Its experts are served by the store's MTP layer (Task 6). Verify-batch expert dedup comes from the existing offload break.

- [ ] **Step 1: Write the failing tests.**
  - "nemochonk's draft head speculates to the tokens plain greedy decoding gives": synthetic model with `mtp = true`, following `test/qwen4exp_tests.jl:407`.
  - "nemochonk speculation with the tiered store equals plain decoding bit for bit".
- [ ] **Step 2:** Run them; they fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them (pass).
- [ ] **Step 5:** On the real model, measure acceptance rate and decode tok/s at draft lengths 1, 2 and 3 against plain decoding. Keep speculation on by default only if it is faster on both the same-prompt and other-prompt columns. Record the numbers in `DESIGN.md`.
- [ ] **Step 6:** Commit "Add nemochonk's MTP draft head".

---

## Self-review notes

- **Spec coverage:**
  - the recipe parts (Tasks 1–4);
  - the calibration file (Task 5);
  - the three tiers, bounded host memory and bitwise equality (Tasks 6 and 8);
  - server parity (Task 7);
  - the MTP experts in the store (Task 6).
- **MTP draft head:** Task 9.
- **Speed target:** 46 tok/s is checked in Task 8 Step 5 (plain decoding) and Task 9 Step 5 (speculation). Missing it does not block the merge; the decomposition in Task 8 says where the time goes, and the parallel-branch plan starts from it.
