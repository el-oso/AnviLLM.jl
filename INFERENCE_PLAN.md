# Plan: full Julia inference, gemma-4

AnviLLM is a replacement for llama.cpp. It must first have every feature of llama.cpp that
matters for serving (remaining-work item 8 and `FEATURE_GAPS.md`); a missing llama.cpp
feature is a defect, whatever the speed. Beyond that, it uses what a static C++ engine
cannot: kernels generated and specialized at run time by Julia's compiler, and changes that
take effect without a rebuild.

Status: steps 0–6 done for the 31B (dense; greedy decoding equals a Float64 reference for
32 tokens). Generic architectures: migration steps 1, 2 and 2b done (the recipe-built
model reproduces the former `Gemma4Model` bit for bit over 3000 positions at the same
speed; 31.30–31.37 tokens/s at short context and 29.44–29.47 at 1000 positions with the
F16 cache, against llama.cpp Vulkan's 30.9 and 29.4). Step 3
(gemma-4 26B-A4B as the same recipe with `MoE` and `Parallel` blocks) done: greedy
decoding equals an extended Float64 reference for 32 tokens (llama.cpp leaves it at the
third); 154.14–154.40 tokens/s at short context and 144.55–144.86 at 1000 positions (llama.cpp
Vulkan 135.7 and 126.9). Step 4 (`qwen35`) done as a recipe with general blocks
(`GatedDeltaNet`, attention options, pre-norm-only sublayers, multi-projection first
operations): greedy decoding equals a Float64 reference for 32 tokens (perplexity equal
to the fourth decimal), and its byte-level BPE tokenizer equals llama.cpp's on a 64.5 MB
corpus. Decode speed: see DESIGN.md (K-quant matvecs: two rows per pass at large K,
split-K for small row counts).

## Remaining work, in order

1. **Persistent junction: closed.** It runs as stages fed by work counters, with no grid
   barriers (no wait depends on how many workgroups are resident), and is correct, but it
   did not beat separate launches: equal on Qwen3.8-27B, 3–4% slower on gemma-4-26B-A4B
   and up to 5% slower on gemma-4-31B in `decode.jl`. Separate launches are the default;
   `ModelState(...; persistent = true)` keeps it available. Hardware counters, which
   would show why its norm stages cost ~14 µs against 5.1 µs for one `residual_norm!`,
   are not readable with this system's ROCm (DESIGN.md).
2. **HIP graphs: done.** Each step is recorded as a HIP graph and replayed while
   attention's chunk counts stay the same (the default with separate launches); logits
   equal the direct launches' exactly; decode 5.7–5.9% faster on gemma-4-26B-A4B, 1–2% on
   Qwen3.8-27B, 0.6–1.5% on gemma-4-31B (DESIGN.md).
3. **Startup time: done.** The AMDGPU extension's precompile workload runs each recipe on
   synthetic GGUF files; compile time at startup drops from 18.1 to 9.6 s (gemma-4-26B-A4B),
   22.2 to 14.5 s (Qwen3.8-27B) and 13.9 to 8.2 s (gemma-4-31B). The rest is specialized
   on the model's sizes, and reading a file not in the page cache takes ~30 s. Loading
   through reused host buffers, with one step compiling beside the copies, brings time to
   first token to 13.4 s (gemma-4-26B-A4B), 12.2 s (gemma-4-31B) and 17.1 s (Qwen3.8-27B),
   against 3–4 s for llama.cpp (DESIGN.md).
4. **The silent first launch: worked around.** It was a ROCm bug, not a launch problem:
   after a large free, small uploads turn to zeros (DESIGN.md §3.14, reproduced in plain
   HIP C++ with ROCm 7.1–7.14 on kernels 7.0 and 7.2). `release!` and `load_model` call
   `settle_frees!`, which prevents it in the reproducer; why it does, and memory freed later
   by the garbage collector, are open. A report to ROCm is not filed yet.
5. **Batched prefill.** The prompt in chunks of tokens instead of one token at a time:
   - quantized matrix–matrix products (dequantized tiles through the WMMA units the
     attention kernel uses), checked against ggml like the matvecs: `matmul!` (DESIGN.md
     §3.15), every format, 1 or 2 `Float16` parts, checked against ggml's row dot products
     and a Float64 product; over all of a 512-token chunk's products on the 31B, 72 TFLOP/s
     with 1 part and 26 with 2. Done.
   - causal attention over a chunk, with the chunk's keys and values written to the cache:
     `attn_heads!` over a chunk's positions and `chunk_attention!` (§3.16). Done.
   - `prefill!` for models of `Attention` and `GLU` blocks (the 31B): against `forward!`
     and the Float64 reference (§3.16); 983 tokens/s at 512 tokens with 1 part, 401 with 2,
     against llama.cpp's 645 (829, 372 and 604 at 2048 tokens). Still to do: the 2-part
     products' speed, chunk attention (about 7 TFLOP/s).
   - the 26B's `MoE` and `Parallel` blocks: one position at a time without `mma_tile`,
     otherwise grouped by expert (`expert_slots!`, `matmul_experts!`, §3.17); greedy
     continuation equal to the Float64 reference with 1 or 2 parts; 3544 tokens/s at 512
     tokens with 1 part, 2000 with 2, against llama.cpp's 2477 (2991, 1831 and 2387 at
     2048). Done.
   - recurrent mixers (`GatedDeltaNet`): the convolution over all of a chunk's positions at
     once, the delta rule position by position in one kernel (`delta_chunk!`, §3.18);
     greedy continuation equal to the Float64 reference with 1 or 2 parts; 971 tokens/s at
     512 tokens with 1 part, 442 with 2, against llama.cpp's 1020 (928, 431 and 1012 at
     2048). Still to do: `delta_chunk!` (72 ms of a 531 ms chunk).
   - Qwen3.8-27B is 4–6% faster than llama.cpp with 1 part at matched batch sizes (1080 and
     1061 tokens/s at 512 and 2048 tokens with chunks of 512, against 1016 and 1010; 1094
     against 1052 with 2048), after the products load the next pass's weights ahead (§3.15). Tried: (a) 8-bit integer products through RDNA4's iu8 tile multiplies (twice
     `Float16`'s rate from registers), prototype 3.22 ms against 1.5 for `matmul!` on the
     largest product (§3.15); (b) the delta rule block by block (WY form) in Float32, 2.82 ms
     per layer against 1.17 (§3.18). Neither adopted; both kept in bench/remeasure.
   - every block's chunk path checked against the one-token path (the same logits within
     a tolerance) and against the Float64 references; prefill speed measured against
     llama.cpp's `-p` numbers.
6. **Serving coding agents.** Clients: pi and opencode first
   (both speak OpenAI's chat completions with streaming and tool calls), Anthropic's
   Messages API second. One model per server process, one request at a time.
   - **(a) Chat templates.** The GGUF files carry Jinja templates (`tokenizer.chat_template`:
     9K characters for qwen35, 19K for gemma4; `namespace()`, `for`/`if`/`set`, `loop.*`,
     `tojson`, `trim`, `is defined`, `startswith`, `split`, `raise_exception`). A Jinja-subset
     interpreter in Julia renders them; checked against llama.cpp's rendering of the same
     conversations (with tools, tool results, system prompts) for every model.
   - **(b) Sampling** on the device next to `greedy!`: temperature, top-k, top-p, min-p,
     repetition and presence penalties, a seed. Checked against exact distributions on
     fixed logits. Done (`src/sampling.jl`, `sample!`): llama.cpp's order and meanings;
     the cut is found by a radix search over keys of distance from the largest logit
     (no sort of the vocabulary), the draw is Gumbel-max with a hashed (seed, step, id)
     stream. Draws match llama.cpp's distribution by Pearson's test in eight settings
     (ties, penalties, top-p alone over 262144 flat logits). A top-k/top-p draw at 262144 logits takes
     241–253 µs, set by device time: its 13 kernels take about 11 µs each on the device and
     the host about 4.5 µs per launch, so replaying them as a HIP graph gained 0.15% of
     sampled decode and is not done; cutting it takes fewer or shorter kernels.
   - **(c) Server** on HTTP.jl directly (no web framework), JSON.jl for requests and tool
     arguments: `/v1/chat/completions` (streaming by server-sent events and not),
     `/v1/models`, Anthropic `/v1/messages` (its streaming events); stop strings, token
     counts, streamed text cut only at UTF-8 character boundaries, Qwen's thinking as
     `reasoning_content`. It lives in its own package, `AnviLLMServer` (a directory of this
     repository), depending on AnviLLM, HTTP and JSON, so the library keeps neither
     dependency. The package declares a Pkg app named `anvillm` (`[apps]`, a `@main` entry
     point), installed with `pkg> app add`/`app develop` into `~/.julia/bin`:
     `anvillm serve model.gguf --port 8080`. Checked by running pi and opencode against
     it, with their configurations documented. Done (`AnviLLMServer/src/server.jl`,
     `docs/src/server.md`): opencode 1.16 and pi 1.3 with Qwen 27B run tool calls and read
     their results.
   - **(d) Tool calls**: the model's tool-call output (as its template defines it: qwen35's
     `<tool_call>` JSON, gemma4's format) parsed into the APIs' structured calls, while
     streaming too; tool results back through the template. Done
     (`AnviLLMServer/src/reply.jl`), following llama.cpp's parsers; Gemma 4 checked on running
     gemma-4-31B and gemma-4-26B-A4B (single and parallel calls, after a tool result, thinking
     on and off, OpenAI and Anthropic, streamed and not) against llama-server and llama.cpp's
     parser.
   - **(e) Prefix reuse**: a request whose tokens extend a previous one's continues from that
     state instead of recomputing it. Attention caches roll back by position; the recurrent
     state (`GatedDeltaNet`) and sliding-window rings cannot roll back, so the server keeps
     snapshots at the end of each prompt and each answer. Checked: the same logits as
     recomputing. Done (`snapshot`/`restore!` in `src/blocks.jl`, the policy in
     `AnviLLMServer/src/engine.jl`, at most 4 snapshots by default; 150 MiB each for Qwen
     27B, 1.2 GiB for gemma-31B): logits after a restore equal a fresh prefill bit for bit
     on Qwen and Gemma at any split, once `chunk_attention!` tiles keys from multiples of
     16 positions. On an 18.5K-token opencode-sized prompt a follow-up prefills 25–50
     tokens: 0.38 s to the first token instead of 21 s.
   - **(f) Long context**: prompt and decode speed and memory at 8K, 32K, 64K and 128K tokens
     on the three models, against llama.cpp; then whatever is slow there. Measured
     (`bench/remeasure/longctx.jl`, `longctx_llamacpp.sh`; llama.cpp f280b26, F16 caches,
     flash attention, CPU clocks locked at 3.7 GHz; both engines on one CCD, 6 threads, two
     fresh processes per cell): prompt tokens/s against llama.cpp Vulkan at 8K/32K/64K/128K,
     31B 1024/831/664/474 vs 980/786/624/444, 26B 3675/3112/2571/1900 vs
     3696/2991/2357/1659, Qwen 1023/900/775/607 vs 986/865/742/582. Chunk attention loads
     value tiles with the transposed load and, at head size 512, splits the scores' dimensions
     between the two wavefronts of a row group instead of computing them twice: 134 ms per
     global layer per 512 tokens at 130K positions on the 31B, as llama.cpp Vulkan's 132.
     Memory is within 0.5 GiB of llama.cpp, everything fits at 128K. Accuracy
     (`bench/remeasure/ppl.jl`, llama-perplexity's chunking and scoring, the Julia 1.13.2
     `base/*.jl` sources as text): perplexity within 0.2% of llama.cpp Vulkan on Qwen and
     within 0.1–2.5% on Gemma at 8K–128K (128K: Qwen 1.945 vs 1.947, 31B 3.984 vs 4.016, 26B
     23.04 vs 22.62), with no rise late in the context; `bench/remeasure/needle.sh`
     retrieves a passphrase at 10/50/90% depth in all 36 cases at 7K–118K tokens, as
     llama.cpp Vulkan does. llama.cpp's HIP flash attention is wrong on Gemma at depth (31B
     128K 6.81; with `-fa off` it agrees with Vulkan and AnviLLM): on gfx1201 head size 512
     runs its tile kernel, which accumulates in `half`. Decode at
     depth: decode attention streams runs of 64-position chunks per workgroup with an online
     softmax, loads value tiles with gfx12's transposed load, and takes its grid from
     `tune_attention!` (timed per shape at model load, kept in `tuning_file()`). Decode
     tokens/s at 8K/32K/64K/128K: 31B 29.0/26.6/23.8/19.9 vs 28.3/25.9/23.3/19.4, 26B
     136.9/124.4/110.2/88.4 vs 116.5/103.9/93.1/77.0, Qwen 30.6/28.2/25.9/21.9 vs
     30.7/28.4/25.9/21.9. The
     kernel reads its cache at 606–613 GB/s at 128K; a plain read of the same bytes reaches
     628–631 (of 637), llama.cpp's attention 625. `put_partials!` in the chunk attention kernel is a
     recursion over the tuple: written as `foreach` over closures, the first kernel compiled in
     a process kept it as a call, and at head size 512 took 57 ms against 44 (512 queries at
     32K positions), which made a fresh process's 31B prompt 5–10% slower. Decode
     attention's time depends on the address the K and V caches start at: with 512-byte head
     slices (hd = 256, Float16) a cache starting at a multiple of 512 bytes takes up to 1.5 times
     as long (Qwen, 65600 positions, 128 workgroups: about 680 against 449 µs per call), one
     starting 256 bytes past it does not, and the pool places allocations at either (swept
     in 64-byte steps inside one buffer; hd = 128 and 512 shapes do not depend on it). Cache
     arrays are placed 256 bytes past a multiple of 512 (`cache_array`), which gives Qwen 64K
     decode 25.8–25.9 tokens/s whatever was allocated before (23.95–25.87 without). Uneven tuning medians (at
     105704 positions on Qwen) came from tuning beside `load_model`'s weight copies; tuning
     now runs after them, and measured alone the curve is flat (80–128 workgroups 715–720 µs).
     256 workgroups, the resident count, are 10–15% slower at depths that are multiples of
     4096 positions.
   - **(g) Speculative decoding** with the models' own next-token-prediction layer (qwen35:
     `nextn_predict_layers = 1`, now skipped by the recipe): draft tokens with it, check them
     in one chunk pass, keep the agreed prefix. Greedy output must equal decoding without
     drafts token for token; with sampling, acceptance by the standard rejection rule.
     Done (`src/draft.jl`, `src/speculate.jl`; the Qwen3.8-27B block is in the separate
     `mtp-Qwen3.8-27B-pi-Q8_0.gguf`, not the main file; Ornith-1.5-35B-A3B holds its own):
     greedy output equals plain decoding token for token, sampling uses the rejection rule
     (Pearson-tested). The recurrent state after each chunk position is left in a
     per-position trail (`enable_trail!`), so a rejected suffix costs a copy of the state at
     the last kept position (`rollback!`) rather than a snapshot and a re-run of the kept
     tokens. Library, Qwen3.8-27B-pi, 128 tokens (`bench/remeasure/speculate.jl`), tokens/s
     for plain / 2 / 3 / 4 drafts: short 31.6 / 66.6 / 75.9 / 71.3; 32K 28.3 / 60.8 / 67.1 /
     66.5; 105K 23.3 / 51.6 / 55.1 (plain / 2 / 3). Ornith-1.5-35B-A3B: 144.8 plain, 171.7
     with one draft (84% kept), 143.2 with two (52%), 115.6 with three, against llama-server
     draft-mtp's 124.2 / 150.4 / 129.1. The server uses them: `anvillm serve model.gguf
     --draft mtp.gguf [--draft-max N]` (default 2) decodes every completion with the head,
     all endpoints; greedy replies equal the replies without it token for token, the head's
     cache and the model's output at the last position travel with the prefix-reuse
     snapshots, and a reply that ends inside a cycle is settled to the state plain decoding
     would leave. Through the server (`bench/remeasure/server_speed.sh`, streamed tokens/s,
     whole replies in brackets), Qwen3.8-27B-pi: 32-token prompt 66.6 [65.9] with 2 drafts
     and 76.3 [75.2] with 3 against llama-server's 65.8 [60.5] and 76.0 [69.3]; 32159-token
     prompt 61.6 [60.8] and 68.0 [67.1] against 59.9 [52.2] and 67.2 [57.4]; plain 28.4
     [28.3] against 28.4 [27.3] at 32159 tokens. Open: Muse Glimmer has no drafting (its
     DFlash draft model is not supported).
   Order: (a), (b), (c), (d) make the server usable from pi and opencode; then (e), (f), (g).
7. **Server defects seen in use.** Each needs a reproduction, a cause and a fix:
   - **(a) Drafting through the server slower than plain decoding.** Ornith-1.5-35B-A3B
     through the server with its own head and `--draft-max 1`, the GGUF's sampling
     defaults (no temperature in the request): 63.9 tokens/s for a 473-token reply, against
     112.6 and 139.1 with `draft = false`; the library measures 171.7 with one draft
     (item 6(g)). Qwen3.8-27B with the head of `mtp-Qwen3.8-27B-pi-Q8_0.gguf`: 38.4 against
     30.1 plain (greedy, identical replies), where Qwen3.8-27B-pi with the same head runs
     66–76. Single requests on the `eval_models` server. Check greedy against sampled
     requests and the acceptance rate the server sees.
   - **(b) A segfault in `hipGraphExecUpdate`** (`record_launches` ← `launch_chunk!` ←
     `prefill_chunk!` ← `speculate!`), serving fcfusion-Q4_K_M with its head after hours of
     agent requests (exit 139; log kept as `anvillm-scratch/logs/eval_server_fcf.log`).
   - **(c) Loading Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S under `gpu_safe.sh`** made no progress
     for 300 s (the watchdog's limit) in `load_model` → `fetch(step)`, the first step's
     compilation; the same file loads when run directly.
   - **(d) Server output to a file appears late:** the log of a fresh `anvillm serve`
     stayed empty for minutes after the server answered requests. The `loaded … context`
     lines are what tells an operator the served context.
8. **llama.cpp feature parity.** AnviLLM is to have every feature of llama.cpp's server
   that matters for serving, not only its speed. `FEATURE_GAPS.md` lists 128 llama.cpp
   features against AnviLLM's code (31 present, 23 partial, 74 missing, each with its
   evidence). Each item below is compared with llama.cpp on the same model: output, memory
   and speed, as for the work above. In order:
   - **(a) A quantized KV cache** (`-ctk`/`-ctv`: q8_0, q4_0, and the other types
     llama.cpp offers). The cache holds Float16 only (`kv_eltype <: AbstractFloat`) and the
     server never sets it. With an R9700, Qwen3.8-27B gets a context of 151552 (81920 with a
     draft head), where llama.cpp with `-ctk q8_0 -ctv q4_0` serves 262144. Needs: block
     formats for K and V written as tokens arrive, attention kernels that read them, a
     `serve` option and an override key, the router's context sizing for each type.
     Gates: perplexity and greedy output against llama.cpp at the same cache types, the
     context gained, and decode speed at long context.
   - **(b) Endpoints clients and evaluations use:** `/tokenize`, `/detokenize`, token
     counting (`/v1/messages/count_tokens`, `input_tokens`); `logprobs`, `top_logprobs`
     and `n_probs`; `timings` in replies, `/metrics` and `/slots`; the web page's
     stop-reasoning control and prefill without generation (`n_predict: 0`).
   - **(c) Context overflow handling** (context shift): a prompt of `ctx` tokens or more is
     a 400 and a reply stops at a full context, so a long agent session ends instead of
     dropping old turns.
   - **(d) Grammar, `json_schema` and `response_format`:** read by no code today, and
     dropped without an error.
   - **(e) Prompt-cache reuse beyond an exact prefix** (`--cache-reuse`, several cached
     prompts): an edited earlier message or two alternating conversations re-prefill.
   - **(f) Tool calls:** parsers beyond the Qwen, Gemma and Muse formats; `tool_choice`
     `required` and named tools; `parallel_tool_calls`.
   - **(g) Several sequences:** parallel slots (`-np`) and continuous batching, each slot
     with its own caches, the number chosen from the GPU's memory.
   - **(h) Samplers:** `logit_bias`, `typical_p`, XTC, DRY, Mirostat, `ignore_eos`, `n`,
     `repeat_last_n`, sampler order, `top_k` above 2048.
   - **(i) RoPE scaling** (YaRN, linear) for contexts past the trained length.
   - **(j) The rest of `FEATURE_GAPS.md`'s ranking:** separate draft models and n-gram
     drafting, a reasoning budget and server-level chat-template options, command-line
     sampling defaults and CORS, embeddings, rerank, `/completion`, `/infill`, LoRA
     adapters, multimodal input, slot save and restore.

## Backlog (after the remaining work)

Features llama.cpp has that AnviLLM lacks, beyond item 8 (AnviLLM already loads a GGUF file
from any path with no import step):

- **A benchmark tool.** One command measuring prompt processing and generation
  separately at given lengths, repeated, after warm-up, reporting mean and spread (as
  `llama-bench` does), in place of the separate scripts in `bench/remeasure`.
- **Expert weights in host memory.** Keeping some layers' expert weights in system RAM
  (llama.cpp's `--n-cpu-moe`), for MoE models larger than the GPU's memory. Today
  `load_model` uploads every weight and `check_fits` refuses a file that does not fit.
  Needs: a `serve` option for the number of such layers, a CPU path for those layers'
  expert products (decode and prefill), activations copied between device and host at
  each of them, and `check_fits` and the router's context sizing counting only the
  weights on the device. On galen the service's `MemoryMax=20G` bounds the host share.
- **A coding exam for models.** A Julia harness rating models on Julia coding tasks
  with hidden tests: tier 1 sends each task to `/v1/chat/completions`, runs the hidden
  tests on the extracted code in a sandboxed Julia process (time and memory limits),
  several samples per task; tier 2 runs pi non-interactively in a fresh directory per
  task (`pi -p --mode json --no-session --model …`), then runs the hidden tests itself and
  reads pi's JSON log for turns, whether the model ran the tests, false success claims,
  time and tokens, and checks the diff against the house rules. Scores per model and task
  to a file. Tasks: a folder per task (prompt, starting files, hidden tests), growing from
  what models get wrong in practice.
- **LoRA training in Julia (Lux and/or Flux).** Fine-tuning models for AnviLLM without a
  Python stack: LoRA adapters trained in Julia on top of AnviLLM's forward pass. Needs:
  - LoRA layers (a low-rank `B*A` added to a frozen projection) as Lux and/or Flux layers;
  - a backward pass through AnviLLM's kernels for every operation of the supported
    recipes, including qwen35's linear-attention layers: gradients through the frozen
    weights to the activations, and to the adapter weights;
  - gradient checkpointing, an optimizer (Optimisers.jl AdamW), and a training loop that
    trains only on assistant tokens of chat-template-rendered examples;
  - saving adapters (PEFT safetensors or GGUF LoRA) and loading them in AnviLLM, merged
    into the weights or applied at run time.

  A 35B MoE in bf16 (about 70 GB) does not fit the R9700 even for LoRA, so whether the
  backward pass can run over quantized frozen weights decides what galen itself can
  train. Until this exists, fine-tuning uses the Python tools (Unsloth) in a container.
- **Every GGUF weight format: done for correctness, open for speed.** `quant_format`
  covers all 25 of ggml's weight types (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
  Q2_K–Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4,
  TQ1_0, TQ2_0), each as a layout descriptor driving the generic kernels (DESIGN.md §6.0);
  every dequantization matches ggml's bit for bit, and Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S
  (851 tensors in 11 types) loads, matches llama.cpp and decodes at 31 tokens/s against
  llama.cpp's 27. The codebook formats, Q2_K, Q3_K, the table formats and TQ run at
  untuned schedules, compute-bound at 1.5–8x the streaming floor (DESIGN.md §6.0); the
  legacy and float formats run at the floor's pace.
- **More architectures.** Recipes cover gemma4, qwen35, qwen35moe and muse-glimmer.
  Muse's own draft model (DFlash) and vision projector are not supported. Translating
  Hugging Face `modeling_*.py` (read as text) into recipes: feasibility study done,
  `load_hf` loads qwen35 checkpoints directly (checked on Qwen3.5-4B); the translator
  itself is not started.
- **Other GPU backends** (Metal, CUDA, an AMD iGPU without gfx12's matrix tiles): the
  kernels are KernelAbstractions code behind capability hooks (`has_mma_tile`,
  `has_tile_load`, graphs, grid sync), but only `AnviLLMAMDGPUExt` exists and only gfx1201
  has run them.

## Goal

Generate text with gemma-4 entirely through AnviLLM's GPU kernels on galen (R9700),
matching llama.cpp layer by layer, then measure tokens/s against llama.cpp Vulkan.

- **Milestone 1:** gemma-4-31B (dense), `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf`.
- **Milestone 2:** gemma-4-26B-A4B (MoE), `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`.

## What the files contain (checked, every tensor)

- **31B:** every weight matrix is Q4_0, including `token_embd` (tied LM head). Norms,
  `rope_freqs` and `layer_output_scale` are F32. All types have a kernel today.
- **26B-A4B:** the same, plus `ffn_gate_up_exps` / `ffn_down_exps` (Q4_0, 128 experts),
  `ffn_gate_inp` (F32 router), `ffn_gate_inp.scale`, `ffn_down_exps.scale`, and the extra
  norms `pre_ffw_norm_2`, `post_ffw_norm_1/2`.
- **Neither** has per-layer embeddings (`embedding_length_per_layer_input = 0`) or shared
  KV layers.

## Forward pass, per token (from llama.cpp `src/models/gemma4.cpp`)

1. `x = embed(token) * sqrt(n_embd)`: dequantize one Q4_0 row.
2. Per layer `il` (60 for the 31B):
   - `h = rmsnorm(x) * attn_norm`
   - `q = Wq h`, reshaped into heads, `rmsnorm(q) * q_norm`, RoPE.
   - On layers that have K/V: `k = Wk h`, `rmsnorm(k) * k_norm`, RoPE; `v = Wv h`, or
     `v = k` (before norm/RoPE) where `attn_v` is absent (the 10 global layers of the
     31B); `v = rmsnorm(v)` with no weight.
   - Append k, v to the cache. Attention with scale 1.0 and GQA.
   - `a = rmsnorm(Wo attn) * post_attention_norm`, then `x1 = x + a`.
   - FFN: `f = rmsnorm(x1) * ffn_norm`; `g = Wdown(gelu(Wgate f) .* (Wup f))`;
     `x = (x1 + rmsnorm(g) * post_ffw_norm) * layer_output_scale`.
3. `logits = 30 * tanh((Wemb (rmsnorm(x) * output_norm)) / 30)`.

Per-layer parameters come from GGUF metadata. For a sliding-window layer
(`sliding_window_pattern[il]`):
- window 1024;
- head dim 256;
- RoPE base 1e4, no frequency factors.

For a global layer:
- head dim 512;
- RoPE base 1e6, with `rope_freqs` factors;
- fewer KV heads (31B: 4 vs 16).

RoPE is NEOX style (`llama_model_rope_type`). GELU is ggml's tanh approximation,
which is still to be confirmed against the ggml source in step 2.

## Steps

0. **Tokenizer, in Julia, from the GGUF metadata.** The gemma4 tokenizer (llama.cpp
   `llama-vocab.cpp`, pre-type GEMMA4) is BPE with ranked merges
   (`tokenizer.ggml.merges`, 514,906 entries) on raw UTF-8:
   - match control/user-defined tokens (`token_type`) as whole strings first;
   - replace spaces with `▁`;
   - split only into runs of newlines and runs of non-newlines; a run of newlines that
     is itself a token stays whole;
   - BPE merges by rank within each piece;
   - bytes with no token fall back to `<0xXX>` tokens;
   - BOS (id 2) is always prepended.

   Decoding maps ids to strings, `▁` back to a space, and `<0xXX>` back to bytes. The
   test checks exact token-id equality with `llama-tokenize` (built at
   `llama.cpp/build/bin`) on a fixed multilingual and code corpus, plus a decode
   round-trip. `llama-tokenize` is used only by the test, as the reference.
1. **Reference dumps.** Extend `bench/remeasure/dump_matmul_inputs.cpp` (or add a sibling
   tool) to save named intermediate tensors from the eval callback (`attn_norm-N`,
   `Qcur_pos-N`, `attn_out-N`, `l_out-N`, `result_output`) for a short prompt, plus the
   prompt's token ids. Run it for the 31B.
2. **Generic ops, each a KA kernel with a testitem against the dumps:**
   - RMSNorm with an optional weight, per row (the q/k heads and the full vector);
   - NEOX RoPE with optional frequency factors;
   - GELU-gated product;
   - residual add plus scale;
   - row dequantize, used for the embedding;
   - logit softcap;
   - greedy argmax.
3. **Attention for one query token:**
   - a KV cache per layer: a ring buffer of `sliding_window` positions on SWA layers,
     and a full context on global layers (`n_ctx` is a constructor argument);
   - a decode-attention kernel: GQA, head dim 256 and 512, scale 1.0, numerically
     stable softmax.

   This is the largest new kernel.
4. **Model loading:**
   - read hyperparameters from metadata into a struct;
   - load the weights to the GPU, using `load_fused_weights` for q/k/v (or q/k on
     layers without `attn_v`) and for gate/up.
5. **Forward pass** composed from steps 2–4. Check it layer by layer against the step 1
   dumps (relative error per layer, reported, with a tolerance in the test).
6. **Generation loop:**
   - process the prompt one token at a time, then greedy decoding;
   - check that the generated token ids equal llama.cpp's greedy output for the same
     prompt over N tokens.
7. **Measure** tokens/s (decode) against llama.cpp Vulkan on the same prompt. Profile
   the per-token time split by kernel. Only after this, optimize: int8 written by the
   norm kernel, HIP graphs, and fusing the norm into the matvec.
8. **Milestone 2 (26B-A4B):**
   - add the router: rmsnorm, scale, `ffn_gate_inp.scale`, F32 matvec, softmax, top-8,
     renormalize;
   - run the expert FFN through `matvec_gather!` / `matvec_gather_routed!` with
     `ffn_down_exps.scale`;
   - add the extra norms;
   - then repeat steps 5–7.

## Generic architectures: models as data (approved)

No hand-written type or forward pass per architecture. A loaded model's type is computed
from its GGUF file, and the compiler generates its forward pass.

### What varies (from the files on disk)

| | gemma-4 31B | gemma-4 26B-A4B | Qwen3.8-27B (`qwen35`) |
|---|---|---|---|
| layer kinds | sliding / global attention | sliding / global attention | recurrent mixer (3 of 4), full attention (1 of 4) |
| attention | q/k norm, weightless v norm, v may be k, NEOX rope on all dims, rope factors on global | same | q/k norm, output gate (q projection carries it), rope on 64 of 256 dims in sections |
| FFN | GELU-GLU | GELU-GLU in parallel with 128 experts (top 8, router with scales), each with its own norms | SiLU-GLU |
| norms | pre and post around attention and FFN, layer output scale | plus `pre_ffw_norm_2`, `post_ffw_norm_1/2` | pre only |
| other | embedding scaled by sqrt(n), logit soft-cap, tied output | same | separate output weight, a next-token-prediction (MTP) layer |

So a layer kind is not a set of flags on one block: mixers differ in kind and in the
state they keep (a key/value ring or a fixed-size recurrent state), and FFNs can be
compositions.

### Structure

- **Blocks** are small parametric types whose parameters are an isbits spec (sizes and
  options): `RMSNorm{Spec}`, `Attention{Spec}` (heads, key/value heads, head size,
  q/k/v norms, values-are-keys, rope spec, window or global, output gate),
  `GLU{Act, Spec}`, `MoE{Spec}` (experts, top-k, router scales), `Parallel{A, B}`
  (two FFN branches summed), and later `GatedDeltaNet{Spec}` for `qwen35`. Each block
  holds its own weights (`QWeight`s, norm vectors) and declares its per-sequence state
  (`state_for(block, nctx, kv_eltype)`: a ring cache, a recurrent state, or nothing).
- **A layer** is `Layer{Mixer, FFN, Norms}`: `x = (x + post(mixer(pre(x)))) ...` written
  once, generic in its parts.
- **The model** is `Model{Kinds, Head}`: a tuple of the distinct layer kinds (two for
  gemma-4) holding per-kind vectors of layers, the layer → kind pattern, the embedding
  and the output head. Concrete types throughout, built from the file at load time.
- **`forward!`** is generic: embedding, then for each layer a static branch over the
  small tuple of kinds (`@generated` if-chain, so each kind's code is compiled once and
  the call is direct), then the head. 60 layers do not become 60 type parameters.
- **Fusions** stay: they are methods on adjacent block types (post-norm + residual +
  next pre-norm → `residual_norm!`; q/k/v with a shared input → one stacked weight;
  norm + rope + cache write → `attn_heads!`; gate + up + activation → `glu_matvec!`).
  A model whose blocks match a fusion gets it; others get the unfused ops.
- **Recipes** are the only per-architecture code: `recipe(::Val{:gemma4}, file)` reads
  metadata keys and tensor names and returns the block specs and tensor roles. It is
  declarative (no kernels, no forward code), tens of lines per architecture, registered
  by `general.architecture`.

### Migration and checks

1. Generic model with the gemma-4 dense recipe. It must reproduce the current
   `Gemma4Model` bit for bit (the test prompt, 3000 positions of DESIGN.md), pass the
   Float64-reference test, and decode at the same speed (±1%).
2. Remove `Gemma4Model`, `Gemma4State` and `layer!`.
2b. The junction "tail matvec → residual norm → next head matvec" as one persistent kernel
   (grid barriers between phases, row blocks claimed from an atomic counter, a grid sized
   from the kernel's occupancy, a barrier timeout raising an error), on backends with
   device-scope atomics; the separate launches elsewhere. Not bit-identical (the norm's
   sums are split across workgroups): it must pass the Float64-reference test, give the
   same 32 greedy tokens, and decode faster than step 1 in a fresh process.
3. gemma-4 26B-A4B (step 8) as a recipe plus `MoE` and `Parallel` blocks, checked
   against llama.cpp and an extended Float64 reference.
4. `qwen35` needs a new mixer (gated delta-net recurrence), the attention output gate
   and sectioned rope: a later step.

## Julia-specific choices

Each of these is kept only if a measurement shows it helps:
- **Shapes as type parameters.** Head dim, KV heads, window, `n_embd` and similar are
  passed as `Val`s (as the matvec already does). Each kernel compiles for the model's
  exact sizes, with unrolled loops and no runtime shape branches.
- **One generic kernel, many fused variants.** The row reduction (RMSNorm) and the
  elementwise ops take the epilogue as a function argument. Julia compiles each
  combination into its own kernel, for example norm → weight → residual add → scale.
  No variant is written by hand.
- **Layer kinds as types.** Sliding-window and global layers are different concrete
  types, so the choice of cache layout, RoPE and attention kernel is made by dispatch
  when the model is loaded, not inside kernels.
- **Tokenizer data structures.** Merges are keyed on token-id pairs
  (`Dict{Tuple{Int32,Int32},Int32}`), not strings. The text is walked over
  `codeunits`/`SubString` without per-piece allocation, and the code is type-stable.
- **Startup time.** A `PrecompileTools` workload covers loading and one forward pass,
  so that first-token latency is not compilation.

## Decisions needed

- **Scope of M1.** One sequence, batch 1. Greedy sampling only. Batched prompt
  processing is remaining-work item 5.

## Out of scope

- Multimodal input.
- Speculative decoding (done; see remaining-work item 6(g)).
