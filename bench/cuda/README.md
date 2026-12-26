# CUDA harness for wintermute

The RTX 4070 (12 GiB, sm_89) sits behind a USB4 eGPU on wintermute, which other users share.
Paths on wintermute mirror this machine's: `~/Documents/claude/AnviLLM.jl` and
`~/Documents/claude/GGUFForge.jl` are plain copies (never edited there); the test environment is
`~/Documents/claude/anvillm-cuda-env`.

| Script | Purpose |
|---|---|
| `push.sh` | rsync this checkout and GGUFForge.jl to wintermute |
| `wm_env.sh` | create the test environment (once; an xcjob job without the GPU lock) |
| `wm_test.sh FILE_REGEX NAME_REGEX` | run the matching test items with `ANVILLM_TEST_BACKEND=cuda` |
| `wm_bench.sh server-env|server-smoke` | create the server environment (once, without the GPU lock); serve a synthetic qwen35 model with `ANVILLM_DEVICE=cuda` and answer one chat completion with the exact letters the model's bigram gives (`server_smoke_model.jl` writes the model); measured 73 s and 100 s |
| `gpu_job.sh TIMEOUT_S CMD...` | run CMD under `timeout` inside the GPU lock; refuses (5) when the card is in use, (3) while `GPU_STOP` exists |

```bash
bench/cuda/push.sh
ssh -o BatchMode=yes wintermute 'cd ~/Documents/claude/AnviLLM.jl && ~/bin/xcjob submit -m 8 -t 4 -n NAME -- flock ~/.xcjob/gpu0.lock bench/cuda/gpu_job.sh TIMEOUT_S bench/cuda/wm_test.sh FILE_REGEX NAME_REGEX'
ssh -o BatchMode=yes wintermute '~/bin/xcjob wait JOBID 900'
```

A job's timeout is its written estimate plus 25 %.

## Measured (Julia 1.13.5, CUDA.jl 6.6.0, 2026-12-23)

`peak_mib` is xcjob's peak resident memory of the job.

| Job | Run time | peak_mib |
|---|---|---|
| `wm_env.sh` (environment, precompile) | 2 min 38 s | 5069 |
| `model_tests` "fits_with_reserve\|check_fits", before the extension (6 failures) | 230 s | 4814 |
| the same, with the extension (6 pass) | 20 s | 1094 |

The `matvec launches trap` item reads a 35B model file, which wintermute does not have. A
synthetic Q4_K expert tensor with out-of-range ids shows what such a kernel throws on this card
under `--check-bounds=yes`: `CUDACore.KernelException`, repeatedly, without poisoning the
context. `DEV_TRAP` is that type.

The tests that compare against ggml need a `libggml-base.so` at
`~/Documents/claude/llama.cpp/build/bin` (and `llama.cpp-v1/build/bin` for FP8). `wm_ggml.sh`
compiles a CPU-only one from the ggml sources there (`GGML_SOVERSION=0` or `1`; run it through
xcjob, 8 s).

## Full suite on CUDA (Julia 1.13.5, CUDA.jl 6.6.0, 2026-12-23)

One job, 1269 s (the written estimate was 28 min, timeout 35 min), peak 4217 MiB, rc 0:
144795 passed, 27 broken, no failures or errors. Per-file jobs ran 89 to 426 s with peaks of at most 3507 MiB.

The 27 broken results are skips. `skip` expressions that read `ANVILLM_TEST_BACKEND` skip every
backend but the one named:

| Items | Count | Reason |
|---|---|---|
| model_tests: `tune_attention!` persistence, cache arrays 256 bytes past 512, `warm_mailbox!` | 3 | the item's `skip` admits AMDGPU only |
| dflash_tests: replayed chunk graph, allocation-free DFlash cycle | 2 | the item's `skip` admits AMDGPU only |
| kvcache_tests: Metal's attention kernels read block caches as Float16 | 1 | Metal only |
| qwen4exp_tests: expert offload, bit for bit | 1 | the item's `skip` admits AMDGPU only |
| nemochonk_tests: decode steps allocate nothing (2 items), tiered store, predicted uploads, host tier allocation failure, short disk read, cache smaller than a class's share, cache-size error, `record_expert_counts` offloaded, hidden state on another device, tiered speculation, head without its layer | 12 | the item's `skip` admits AMDGPU only |
| nemochonk_tests: prompt chunks run every block kind (chunks 16 and 70, two parts each), greedy decoding across chunk sizes (chunk 64) | 5 | with offloaded experts a chunk above `COLS_MAX` needs `has_chunk_matmul`, which CUDA does not provide; chunks of 8 run |
| nemochonk_tests: indexer selection and attention, a layer crossing 2048 cells inside a chunk, the lower cell among equal scores | 3 | `qsa_attn_part_kernel!` for 16 heads of 256 and 2048 selected cells needs 50304 bytes of workgroup memory, over CUDA's 49152; the launch throws `ArgumentError` |
| Total | 27 | |

Against the CPU (POCL) backend on galen the pass/skip set differs in six items: CUDA runs
model_tests "fits_with_reserve" and "check_fits" (they skip on cpu) and the quant_tests "matvec launches
trap" item, and it skips the three QSA items above, which run on POCL. Both backends cap a state's chunk
at `SHORT_MAX` (`COLS_MAX` with offloaded experts; `st.pre.chunk`), and the qwen4exp and nemochonk chunk items run chunks of 8 on both.

## llama.cpp and greedy agreement (2026-12-23)

`build_llamacpp.sh` builds llama.cpp ca6e2e460 (`llama-cli`, `llama-completion`, `llama-bench`,
`llama-server`) for sm_89 into `~/Documents/claude/ext-build/llama.cpp/build`: 14.5 min with `-j 4`,
peak 2.6 GiB. `llama-cli` of this version only runs chat sessions; the raw-text greedy runs use
`llama-completion`. nvcc 12.9 needs the build script's mirror of the toolkit and of libstdc++'s
headers to accept gcc 15 and glibc 2.42 (see the script).

`agree.jl` (on wintermute through `wm_bench.sh agree MODEL` and `gpu_job.sh`; on galen with
`AGREE_DEVICE=amdgpu`) runs the six prompts of `bench/nano/prompts`, raw text with BOS as the vocabulary
asks, 256 greedy tokens, `llama-completion --temp 0` against AnviLLM with chunk 8, after checking that both
fed the same prompt token ids.

llama.cpp's generated token ids come from the session file of `--prompt-cache FILE --prompt-cache-all`
(magic, version 11, count, then the prompt and generated ids); llama-completion prints no ids otherwise.
The session file makes it decode the prompt in two parts (all but the last token, then the last) to save
the state between them. The ids are compared; the texts are compared too, as a cross-check, after removing
what llama-completion writes to stdout after the text (`" [end of text]\n"` after an end-of-generation
token, the session-file line, a blank line), and the ids must detokenize to that text. llama-server's
`/completion` can also return ids (`"return_tokens": true`), but it is a different program with its own
batching, so it would not report the ids of the run whose text is compared.

The comparison of a prompt ends at the first differing id, which is judged against a Float64 forward pass
(`bench/remeasure/qwen35_f64_math.jl`, `gemma4_f64_math.jl`; other architectures are refused): it passes
when AnviLLM's token is the Float64 argmax, or when the Float64 lead of the argmax over AnviLLM's token is at
most B, twice the largest error AnviLLM makes at that position on the 64 competing tokens of largest Float64
logit. B is measured, not derived, so it grows with AnviLLM's own error; a divergence with B above 1 logit
fails whatever the tokens. The rule is stated in the script's header.

A gap-only criterion (a divergence is a near-tie when AnviLLM's top-2 gap is at most 2e-4 of its largest
logit) does not work against llama.cpp: at these divergences llama.cpp's token is 0.01 to more than 1 logit
below the Float64 top, its CUDA, ROCm and CPU backends choose differently from each other, and on
gemma-12B its choice changes with run settings (`-fa off`). AnviLLM's tokens are the same on CUDA, AMDGPU
and the CPU backend.

### galen, AMDGPU, llama.cpp ca6e2e460 for ROCm (2026-12-23)

llama.cpp ca6e2e460 built for gfx1201 in `~/Documents/claude/ext-build/llama.cpp-ca6e2e460` (galen's
`~/Documents/claude/llama.cpp` build is the older f280b26). One gpu_safe step per model, 8 threads; about
40-80 s of each per Float64 pass.

Ornith-1.5-9B-Q4_K_M with the id comparison (359 s, estimate 420 s). The session file's two-part prefill moves
llama.cpp's divergences against the text-only run (210, 32, 16, 24, 117, 138), as any change of its batching
can; AnviLLM's tokens are unchanged.

| prompt | first divergence (= tokens matched) | AnviLLM | llama.cpp | verdict | measured bound (logits) |
|---|---|---|---|---|---|
| dispatch_types_03 | 175 | `" →"` | `" ("` | PASS, Float64 argmax | 0.006 |
| performance_05 | 32 | `")"` | `" normalization"` | PASS, Float64 argmax | 0.007 |
| metaprogramming_02 | 131 | `" evaluates"` | `":"` | PASS, Float64 argmax | 0.004 |
| strings_io_dates_04 | 24 | `" +"` | `" ?"` | PASS, Float64 argmax | 0.010 |
| lessons_07 | none: all 256 tokens match | | | | |
| linalg_sparse_02 | 50 | `"Return"` | `"Reply"` | PASS, Float64 argmax | 0.005 |

gemma-4-12b-it-qat-q4_0 with the earlier byte comparison and no ceiling on the bound (510 s); not rerun:

| prompt | first divergence (= tokens matched) | AnviLLM | verdict | measured bound (logits) |
|---|---|---|---|---|
| dispatch_types_03 | 103 | `" a"` | PASS, Float64 argmax | 0.556 |
| performance_05 | 40 | `" single"` | PASS, Float64 argmax | 0.026 |
| metaprogramming_02 | 4 | `" single"` | PASS, Float64 argmax | 0.191 |
| strings_io_dates_04 | 10 | `"1"` | PASS, Float64 argmax | 0.051 |
| lessons_07 | 3 | `` " `" `` | PASS, Float64 argmax | 0.165 |
| linalg_sparse_02 | 87 | `"."` | PASS, Float64 argmax | 0.216 |

All gemma bounds are under the 1-logit ceiling.

### wintermute, CUDA (2026-12-23, before the Float64 verdicts)

Ornith-1.5-9B-Q4_K_M (job 440 s; load 24 s; llama.cpp 6 s per prompt) diverged at generated tokens 175, 32,
73, 24, 74 and 152, gemma-4-12b-it-qat-q4_0 (job cut at its 840 s timeout during linalg_sparse_02; load 21 s,
llama.cpp 8 s per prompt) at 107, 40, 0, 50 and 1 (prompt order as above). At each of these positions
AnviLLM's token is the Float64 argmax, checked on galen's CPU with the same references along AnviLLM's
tokens (AnviLLM's CPU backend gives the same tokens as CUDA there). The CUDA rerun of the current `agree.jl`
waits for a later wintermute window; it needs `ANVILLM_LIBGGML_BASE`, which `wm_bench.sh agree` sets to the
ext-build llama.cpp's libggml-base.
