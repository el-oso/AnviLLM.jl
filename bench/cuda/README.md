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
| nemochonk_tests: prompt chunks run every block kind (chunks 16 and 70, two parts each), greedy decoding across chunk sizes (chunk 64) | 5 | chunks above `COLS_MAX` need `has_chunk_matmul`, which CUDA does not provide; chunks of 8 run |
| nemochonk_tests: indexer selection and attention, a layer crossing 2048 cells inside a chunk, the lower cell among equal scores | 3 | `qsa_attn_part_kernel!` for 16 heads of 256 and 2048 selected cells needs 50304 bytes of workgroup memory, over CUDA's 49152; the launch throws `ArgumentError` |
| Total | 27 | |

Against the CPU (POCL) backend on galen the pass/skip set differs in six items: CUDA runs
model_tests "fits_with_reserve" and "check_fits" (they skip on cpu) and the quant_tests "matvec launches
trap" item, and it skips the three QSA items above, which run on POCL. Both backends cap a state's chunk
at `COLS_MAX` (`st.pre.chunk`), and the qwen4exp and nemochonk chunk items run chunks of 8 on both.

## llama.cpp and greedy agreement (2026-12-23)

`build_llamacpp.sh` builds llama.cpp ca6e2e460 (`llama-cli`, `llama-completion`, `llama-bench`,
`llama-server`) for sm_89 into `~/Documents/claude/ext-build/llama.cpp/build`: 14.5 min with `-j 4`,
peak 2.6 GiB. `llama-cli` of this version only runs chat sessions; the raw-text greedy runs use
`llama-completion`. nvcc 12.9 needs the build script's mirror of the toolkit and of libstdc++'s
headers to accept gcc 15 and glibc 2.42 (see the script).

`wm_bench.sh agree MODEL` (through `gpu_job.sh`) runs `agree.jl`: the six prompts of `bench/nano/prompts`,
raw text with BOS as the vocabulary asks, 256 greedy tokens, `llama-completion --temp 0` against AnviLLM on
CUDA with chunk 8, after checking that both fed the same prompt token ids. A first divergence is a near-tie
when AnviLLM's top-2 logit gap over its largest logit is at most 2 TOL (TOL 1e-4).

Ornith-1.5-9B-Q4_K_M (job 440 s, estimate 20 min; load 24 s; llama.cpp 6 s per prompt): the prompt tokens
are equal for all six prompts, and all six diverge, at generated token 175, 32, 73, 24, 74 and 152 (in the
order dispatch_types_03, performance_05, metaprogramming_02, strings_io_dates_04, lessons_07,
linalg_sparse_02) with top-2 gaps of 3.1e-3, 4.5e-4, 5.4e-3, 4.8e-2, 6.4e-3 and 3.6e-3 of the largest
logit. All exceed 2 TOL = 2e-4, so by the criterion none is a near-tie; whether they are a defect or the
difference between llama.cpp's quantized activations and AnviLLM's is not settled.

gemma-4-12b-it-qat-q4_0 (same harness; the job hit its 840 s timeout during the sixth prompt, so linalg_sparse_02 has no
result; load 21 s, llama.cpp 8 s per prompt): the prompt tokens are equal for the five prompts compared, and all five diverge:

| prompt | first divergence (generated token) | top-2 gap / largest logit |
|---|---|---|
| dispatch_types_03 | 107 | 9.1e-3 |
| performance_05 | 40 | 3.8e-2 |
| metaprogramming_02 | 0 | 4.4e-3 |
| strings_io_dates_04 | 50 | 7.7e-3 |
| lessons_07 | 1 | 2.9e-2 |

All exceed 2 TOL = 2e-4. The generated texts of this base-style model repeat the prompt, so the divergences near token 0 and 1 are
at the start of the repeated text.
