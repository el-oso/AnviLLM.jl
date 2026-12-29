# Dory2.0-4B reference builds, model files and quantization

Master when the `dory2` branch was made: `1761faf`. Reference: llama.cpp PR #32766 (`shan18/llama.cpp`, branch
`nemotron-academia`) at `957aeb2e512bf105175ef5992d61d4e1842c9755`.

| Script | Purpose |
|---|---|
| `build_llamacpp_galen.sh cpu\|hip` | clone and build the PR into `~/Documents/claude/llama.cpp-dory2/build-cpu` or `build-hip` (gfx1201); targets `llama-completion llama-server llama-tokenize llama-quantize`; an xcjob job without the GPU lock |
| `../cuda/build_llamacpp_dory2.sh` | the same commit with CUDA on wintermute, into `~/Documents/claude/ext-build/llama.cpp-dory2/build` (378 steps at `-j 4`: 16 min 26 s, peak 3597 MiB) |
| `speed.jl MODEL MODE OUTDIR` | AnviLLM decode tok/s after 64 and 1000 prompt tokens and prompt tok/s for 512, k = 1..4, one KV mode; writes the prompts for `speed_llamacpp.sh` |
| `speed_llamacpp.sh MODEL PROMPT_DIR` | llama.cpp PR 32766 on the same prompts, k = 1..4 and both modes, from `llama_perf_context_print` |
| `fetch.sh [DIR]` | curl download of the BF16 GGUF (resumable), size and sha256 check |
| `quantize.jl BF16 OUT_DIR [LLAMA_QUANTIZE]` | Q8_0 and Q4_K_M through `GGUFForge.quantize`, `AnviLLM.check_formats`, per-type and per-tensor listing |
| `galen_test.sh FILE_REGEX NAME_REGEX TIMEOUT_S LOG` | filtered `Pkg.test` through `gpu_safe.sh` |
| `fit.jl URL DIR CACHE SERVER_PID IDLE_USED_MIB` | the client of `../cuda/wm_bench.sh fit-dory2`: loads the served model, sends one 4096-token request and checks the device memory against the router's layout (see "Fit at 12 GB") |
| `f64_vs_llamacpp.jl MODEL OUTDIR` | the Float64 pass against llama.cpp's graph (`dump_llamacpp.cpp`, built into OUTDIR) on the CPU, 64 tokens of each prompt, k = 1..4 and both KV modes |

Files in `~/Documents/claude/models/dory2/` (`SHA256SUMS` in the parent holds the BF16 line):

| File | Bytes | Tensor bytes on the device |
|---|---|---|
| `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` | 8 243 634 912 | |
| `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf` | 4 386 262 048 | 4 378 330 368 |
| `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf` | 2 693 942 304 | 2 686 010 624 |

Tensor types (774 tensors each; 306 are Float32 norms, biases, `ssm_a`, `ssm_conv1d`, 6 624 512 bytes):

| File | Type | Tensors | Bytes |
|---|---|---|---|
| Q8_0 | Q8_0 | 468 | 4 371 705 856 |
| Q4_K_M | Q4_K | 436 | 1 518 170 112 |
| Q4_K_M | Q6_K | 32 | 1 161 216 000 |

In Q4_K_M, `output.weight` is Q6_K and `token_embd.weight` is Q4_K; `attn_v` and `ffn_down` of some layers are Q6_K; every
other weight is Q4_K. In Q8_0 every weight, including `token_embd` and `output`, is Q8_0. Both files pass
`AnviLLM.check_formats`.

## Measured (galen, 2026-12-26)

Each job's written estimate and timeout (estimate + 25 %) next to the measured time. A dash means the job ran without a
written estimate.

| Job | Estimate / timeout | Run time | peak_mib |
|---|---|---|---|
| sha256 of the 8.2 GB BF16 file (matches the Hugging Face LFS oid) | - / - | 17 s | 2048 |
| `Pkg.resolve` + precompile of `bench` | 4 min / 5 min | 142 s | 3400 |
| `build_llamacpp_galen.sh cpu` (208 steps, -j 6) | 15 min / 19 min | 140 s | 4090 |
| `build_llamacpp_galen.sh hip` (380 steps, -j 6) | 3 x 140 s = 420 s / 525 s | 367 s | 2016 |
| `quantize.jl`: Q8_0 55 s, Q4_K_M 88 s (pinned to six cores) | 240 s / 300 s | 146 s | 6144 |
| CPU reference, k = 1 and k = 4, `-c 2048` | 25 s for both runs / 31 s per run | 12 s | 336 |
| HIP reference, k = 1 and k = 4, `-ngl 99`, under `gpu_safe.sh` | 70 s for both runs (35 s each) / 40 s per run; estimate + 25 % would be 44 s per run | 8 s | 20 |
| `fetch.sh --probe`: 100 MiB range | - / - | 3 s | 12 |
| `galen_test.sh nemochonk_tests Householder` (3 items), `ANVILLM_TEST_VERBOSE=1` | 142 s precompile (the `bench` figure above) + 142 s items (their POCL time) + 10 s = 294 s / 368 s | 256 s: precompile 160 s, items 60.4 s | 19 |
| `galen_test.sh "dory2_tests\|nemochonk_tests" "GDP\|conv_order\|l2norm\|Householder"` (7 items) | 60.4 s × 7 / 3 + 160 s = 301 s / 376 s | 107 s: no precompile (cached), items 71.7 s | 19 |
| the same, after the per-step GDP bounds and the `rmsnorm!` check (`src/ops.jl` recompiles) | 160 s precompile + 80 s items (71.7 s + the GDP item's 8 s growth on POCL) + 36 s = 276 s / 345 s | 298 s: precompile 47 s + 138 s, items 77.9 s | 18 |

The quantize estimate (240 s) comes from no disk measurement; the quantizer's compute rate was unknown. Disk throughput
on the ext4 disk of `anvillm-scratch`: a 2 GiB write with `conv=fdatasync` runs at 153 MB/s (14.1 s), and a 2 GiB
sequential read of a file that has not been read recently runs at 525 MB/s (4.1 s). `iflag=direct` fails with "Invalid
input" on this disk. Hashing the BF16 file takes 17 s (about 485 MB/s) with a warm page cache and 27 s in the last check.

`fetch.sh` probes the first 100 MiB of the download URL before downloading. On galen the probe ran at 40.4 MB/s, which
gives an estimate of 204 s and a timeout of 255 s for the full file. The full
download has no measured time. `fetch.sh` on the complete file runs only the size and sha256 check (rc 0); with a wrong
`EXPECT_SHA` it fails (nonzero rc).

## Reference runs

`llama-completion -p "The capital of France is" -n 16 -c 2048 --temp 0 -t 6 -no-cnv --override-kv dory2.num_loops=int:k`.
`-c 2048` is needed: with the default context of 262 144 positions the k = 4 run exceeds the 10 GiB memory cap of the
job. `-v` prints the metadata; the override and the resulting layer count (28 + 24 k virtual layers) read:

```
cpu_k1: validate_override: Using metadata override (  int) 'dory2.num_loops' = 1
cpu_k1: print_info: n_layer               = 52
cpu_k4: validate_override: Using metadata override (  int) 'dory2.num_loops' = 4
cpu_k4: print_info: n_layer               = 124
```

(The file's own value is `dory2.num_loops u32 = 4`; the dump notes that overrides do not apply to the dump itself.)

| Build | k | Prompt tok/s | Decode tok/s |
|---|---|---|---|
| build-cpu | 1 | 23.3 | 4.78 |
| build-cpu | 4 | 10.2 | 2.13 |
| build-hip, `-ngl 99` | 1 | 80.4 | 33.8 |
| build-hip, `-ngl 99` | 4 | 39.3 | 14.6 |

k = 1 and k = 4 give different continuations on both builds. The HIP log does not report a CPU fallback of the rectangular
gated delta net (the log level shows no per-op placement), so whether any op runs on the CPU is not determined here.

## Tokenizer check

`julia --project=bench bench/dory2/tokenize_check.jl [GGUF [LLAMA_TOKENIZE]]` compares the ids of AnviLLM's tokenizer with
`build-cpu/bin/llama-tokenize --ids` for the six `bench/nano/prompts` files and `tokenize_stress.txt` (digits, accents,
combining marks). The BF16 file has `tokenizer.ggml.pre = pixtral` and no BOS (`add_bos = false`); all seven texts give equal ids.
Estimate 100 s (60 s cold precompile of `AnviLLM` as in the Task 2 job, 40 s for loading and seven `llama-tokenize` runs;
`bench/nano/tokenize_check.jl` has no recorded time), timeout 125 s; measured 53 s (xcjob 20261226-215434-1751396).

## Float64 pass against llama.cpp

`julia --threads=12 --project=bench bench/dory2/f64_vs_llamacpp.jl MODEL OUTDIR`, as an xcjob `--timing` job inside a
`MemoryMax=20G` scope, with `ANVILLM_LIBGGML_BASE` set to `build-cpu/bin/libggml-base.so` and 12 llama.cpp threads.
Q8_0, one ubatch of 64 (xcjob 20261227-050736-1983502): all 48 configurations pass; the largest B at a disagreeing
position is 0.43, the largest Float64 gap 0.12; 20 positions disagree in all. B over all positions reaches 1.32 (6 positions
above 1, all where the argmax agrees). The relative error of the final norm is 9.7e-3 to 1.7e-2, of `h_in`
(layer 13) 2.0e-3 to 2.5e-3. With one ubatch, last_loop gives the same numbers as per_loop on both sides.

| Run | Estimate / timeout | Timed part |
|---|---|---|
| Q8_0, k = 1, per_loop, one prompt | 94 s / 118 s | 51 s (44.6 s for the configuration) |
| Q8_0, all 48 configurations | 2172 s / 2715 s | 2176 s |
| Q8_0, `F64CPP_UBATCH=16`, k = 2 and 4, both modes, two prompts (all pass) | 1552 s / 1940 s | 1433 s |
| Q4_K_M, k = 4, last_loop, six prompts | 379 s / 474 s | 400 s |

Q4_K_M fails 3 of 6 prompts on B alone: B = 1.01, 1.13, 1.19 at single positions whose Float64 gap is at most 0.09;
its error at `h_in` is 4.8e-3 to 5.2e-3, about 2.4 times Q8_0's.

## Agreement with llama.cpp on galen's GPU (2026-12-27)

`accept_galen.sh gpu OUTDIR TIMEOUT_S [MODEL:K:MODE ...]` runs `bench/cuda/agree.jl` (AGREE_DEVICE=amdgpu) against
`build-hip/bin/llama-completion` (`-ngl 99`): six prompts, 256 greedy tokens, ubatch = AnviLLM's chunk = 16 (shorter than
every prompt, 68 to 192 tokens, so that last_loop chunks read the shared cache). Each first divergence is saved
(`AGREE_SAVE`); `accept_galen.sh judge OUTDIR TIMEOUT_S` then runs the Float64 verdicts (`agree.jl --judge`) as a CPU job
that holds no GPU lock. Under last_loop the Float64 pass runs the engines' chunk schedule (the prompt but its last token in
chunks of 16, then one position at a time), so a verdict costs one pass over every weight per generated token.

At every first divergence below, AnviLLM's token is the Float64 argmax (Float64 lead 0) and B is at most 0.0097: it is
llama.cpp that leaves the Float64 path. "div j" is the first divergence after j matching tokens; "all n" means both engines
gave the same n tokens (fewer than 256: both stopped at an end-of-generation token).

| file | k | mode | dispatch_types_03 | performance_05 | metaprogramming_02 | strings_io_dates_04 | lessons_07 | linalg_sparse_02 |
|---|---|---|---|---|---|---|---|---|
| Q8_0 | 1 | per_loop | div 3, B 0.0090 | all 256 | div 20, B 0.0092 | all 49 | div 59, B 0.0075 | all 95 |
| Q8_0 | 2 | per_loop | div 6, B 0.0081 | div 11, B 0.0059 | div 62, B 0.0053 | div 15, B 0.0032 | div 21, B 0.0073 | all 95 |
| Q8_0 | 3 | per_loop | all 57 | div 42, B 0.0085 | div 62, B 0.0077 | div 8, B 0.0044 | div 49, B 0.0034 | all 95 |
| Q8_0 | 4 | per_loop | all 57 | div 21, B 0.0059 | div 108, B 0.0029 | div 16, B 0.0052 | div 152, B 0.0039 | all 95 |
| Q8_0 | 1 | last_loop | div 3, B 0.0090 | all 256 | div 20, B 0.0092 | all 49 | div 59, B 0.0075 | all 95 |
| Q8_0 | 2 | last_loop | all 63 | all 256 | div 84, B 0.0036 | all 256 | div 5, B 0.0097 | all 95 |
| Q8_0 | 3 | last_loop | all 57 | div 35, B 0.0035 | div 28, B 0.0083 | div 20, B 0.0043 | all 256 | all 95 |
| Q8_0 | 4 | last_loop | all 57 | div 18, B 0.0040 | div 5, B 0.0076 | all 256 | div 5, B 0.0053 | all 95 |
| BF16 | 2 | per_loop | all 57 | all 256 | all 256 | all 256 | all 256 | all 95 |
| BF16 | 2 | last_loop | all 69 | all 256 | all 256 | all 256 | all 176 | all 95 |

Every verdict passes. k = 1 last_loop gives the tokens of k = 1 per_loop (one loop: the shared cache holds the same keys).
The per_loop Q8_0 rows ran their verdicts inside the GPU job, before the save/judge split; the last_loop rows were judged
from the saved files.

Jobs (estimate / timeout from the measured figures of the earlier jobs; "per chunk" is one Float64 pass over every weight):

| Job | Estimate / timeout | Run time |
|---|---|---|
| `agree_selftest.jl` (CPU) | 80 s / 100 s | 65 s |
| Q8_0 k = 2 per_loop, 64 tokens, verdicts in the job | 387 s / 484 s | 381 s: overhead 15.5 s, llama.cpp 35.2 s, AnviLLM load 17.1 s + 58.6 s, Float64 254.6 s |
| Q8_0 per_loop k = 1..4, verdicts in the job | 1856 s / 2320 s | 1244 s (204, 287, 335, 418 s) |
| Q8_0 last_loop k = 1, verdicts in the job | 1011 s / 1264 s | timed out (see below) |
| Q8_0 last_loop k = 1..4, generation | 641 s / 801 s | 604 s (114, 144, 164, 182 s) |
| Q8_0 last_loop k = 1..4, Float64 verdicts (CPU, 364 chunks) | 6671 s / 8340 s | 4290 s (792, 1087, 1509, 901 s) |
| BF16 k = 2 both modes, generation | 472 s / 590 s | 354 s (180, 174 s); no divergence to judge |

The last_loop k = 1 job with in-job verdicts overran: its estimate took 8.3 s per Float64 chunk, measured with 6 threads
outside the job's CPU set; inside the GPU job (12 threads on gpu_safe.sh's 12 logical CPUs) a chunk took 11.3 s. In the
CPU judge job a verdict took 7.3 to 9.0 s per chunk at k = 1, 10.5 to 11.3 s at k = 2, 13.7 to 14.1 s at k = 3 and 17.5 to 18.5 s
at k = 4. Dropping the second Float64 copy of each weight in `dory2_f64_math.jl` (`wt`) cut a chunk at k = 2 from about
35 s to 11.6 s with bit-identical output.

## CUDA on wintermute (RTX 4070, 2026-12-27)

llama.cpp PR 32766 built for sm_89 by `bench/cuda/build_llamacpp_dory2.sh`; Q8_0 and Q4_K_M copied from galen by rsync
(7.08 GB in 196 s). Jobs ran through `bench/cuda/gpu_job.sh` inside `flock ~/.xcjob/gpu0.lock`, one at a time.

### Test file

`wm_test.sh dory2_tests ""` (`--check-bounds=yes`), run in two parts (2026-12-28, at 5bf0a00): 2741 passed; no skips. The `persistent = true` item runs only its refusal on CUDA (1 check against 13 on galen): CUDA has no device-scope atomics.
The Float64 accuracy checks closest to their bounds, CUDA against galen's GPU (AMDGPU) at the same commit:

| item | check | CUDA | galen |
|---|---|---|---|
| dory2 decode steps equal the Float64 pass | (‖h − h64‖/‖h64‖) / b ≤ 2, file 1, k = 4 | 1.06 (per_loop), 1.06 (last_loop) | 1.07, 1.07 |
| per_loop prompt chunks of 1, 3 and 8 | forward!'s state ratio ≤ 1, last_loop k = 4 c = 1 | 0.41 | 0.32 |
| last_loop prompt chunks equal the Float64 pass | hidden / bound ≤ 1, k = 4 c = 1, both modes | 0.40, 0.53 | 0.36, 0.51 |

These bounds scale with the error of the Float32 pass (`reference_hidden(...; T = Float32)`), which adds its terms in
one order on every host. With BLAS's products instead, that error depended on the host CPU: on wintermute's Zen 4
OpenBLAS's AVX-512 kernel made it about half of galen's (Zen 3, AVX2), and the same CUDA results came to 2.67 and 3.01
in the first row (1.02 and 1.23 with `OPENBLAS_CORETYPE=Haswell`, which reproduces galen's Float32 pass bit for bit).

| run | estimate / timeout | actual |
|---|---|---|
| whole file | 93 s / 116 s (galen's 256 s × 0.362, the CUDA/galen ratio of nemochonk_tests: 413 s / 1142 s) | timed out at 116 s |
| two parts: the first 16 items, then 19 | 157 s / 196 s and 394 s / 492 s (galen item time × 2.47, the ratio the cut run reached) | 104 s and 275 s |

galen (AMDGPU, `galen_test.sh`, ANVILLM_TEST_VERBOSE=1): dory2_tests 2753/2753 in 256 s (items 222.9 s), nemochonk_tests
4093/4093 in 1142 s (estimate 1248 s).

### Agreement with llama.cpp

`wm_bench.sh agree-dory2 MODEL K MODE` (ubatch = chunk = 16, 256 greedy tokens; the six prompts in the order of the galen
table), one GPU job per configuration; the saved divergences were judged on galen's CPU with `accept_galen.sh judge`.
"div j" is the first divergence after j matching tokens; "all n" means the same n tokens up to an end-of-generation token.

| file | k | mode | dispatch_types_03 | performance_05 | metaprogramming_02 | strings_io_dates_04 | lessons_07 | linalg_sparse_02 |
|---|---|---|---|---|---|---|---|---|
| Q8_0 | 1 | per_loop | div 36 | div 215 | div 20 | all 49 | div 25 | all 95 |
| Q8_0 | 2 | per_loop | all 57 | div 14 | div 62 | div 15 | div 57 | div 5 |
| Q8_0 | 3 | per_loop | all 57 | div 61 | div 62 | div 8 | div 58 | all 95 |
| Q8_0 | 4 | per_loop | all 57 | div 20 | div 181 | div 16 | div 155 | all 95 |
| Q8_0 | 1 | last_loop | div 36 | div 215 | div 20 | all 49 | div 25 | all 95 |
| Q8_0 | 2 | last_loop | all 63 | all 256 | all 256 | all 256 | div 5 | all 95 |
| Q8_0 | 3 | last_loop | all 57 | div 14 | div 28 | div 45 | div 164 | all 95 |
| Q8_0 | 4 | last_loop | all 57 | div 18 | div 5 | all 256 | div 5 | all 95 |
| Q4_K_M | 1 | per_loop | div 6 | div 103 | all 256 | div 36 | all 256 | all 95 |
| Q4_K_M | 2 | per_loop | all 62 | div 12 | div 11 | all 44 | all 256 | div 5 |
| Q4_K_M | 3 | per_loop | all 57 | div 5 | div 4 | all 78 | all 256 | all 102 |
| Q4_K_M | 4 | per_loop | all 57 | all 97 | div 234 | all 75 | div 56 | all 102 |
| Q4_K_M | 1 | last_loop | div 6 | div 103 | all 256 | div 36 | all 256 | all 95 |
| Q4_K_M | 2 | last_loop | all 59 | all 256 | all 256 | div 29 | div 36 | all 98 |
| Q4_K_M | 3 | last_loop | all 60 | div 11 | div 4 | all 167 | div 236 | all 102 |
| Q4_K_M | 4 | last_loop | div 9 | all 185 | div 9 | all 81 | all 256 | all 102 |

Q8_0: all 29 verdicts pass with AnviLLM's token the Float64 argmax (Float64 lead 0); B is 0.0022 to 0.0114. The Q8_0 k = 4
last_loop row has the same first divergences as galen's. Q4_K_M: all 20 verdicts pass, AnviLLM's token the Float64 argmax every time (lead 0); B is 0.0034 to 0.243.

Generation jobs (estimate / timeout per configuration; GPU time in s, Q8_0 then Q4_K_M, per_loop then last_loop):

| k | estimate / timeout | Q8_0 per_loop | Q8_0 last_loop | Q4_K_M per_loop | Q4_K_M last_loop |
|---|---|---|---|---|---|
| 1 | 293 / 366 | 275 | 273 | 215 | 213 |
| 2 | 320 / 400 | 324 | 351 | 252 | 261 |
| 3 | 364 / 455 | 423 | 421 | 305 | 296 |
| 4 | 404 / 505 | 498 | 485 | 337 | 362 |

The estimates are the measured CUDA Q8_0 k = 1 per_loop run (293 s with its last prompt, which the first attempt did not
reach) scaled by galen's generation times per k. They held for k = 1 and for Q4_K_M; Q8_0 at k = 2 last_loop, 3 and 4 ran 10 to
23 % over the estimate, inside the timeout. The first attempt, all sixteen in one job with estimates of galen's time ×
1.56 (the dory2_tests CUDA/galen ratio), timed out at 258 s in its first configuration. Each prompt costs AnviLLM
15 to 78 s on CUDA, not in proportion to its tokens (load 31 to 37 s apart); llama.cpp takes 3 to 9 s per prompt.

### Speed against llama.cpp (Q4_K_M)

At 784e4fe (2026-12-29): `speed.jl` with `SPEED_CHUNK=512`, per_loop, F16 caches, prompts of 512 and
2048 tokens; prompt products as int8 on CUDA (the default with one prefill part). llama.cpp is PR 32766 at its
default ubatch of 512 (`speed_llamacpp.sh`). Tokens per second:

| case | AnviLLM | llama.cpp | ratio |
|---|---|---|---|
| k = 1, 512-token prompt | 5348 | 4731 | 1.13 |
| k = 1, 2048-token prompt | 5749 | 5245 | 1.10 |
| k = 4, 512-token prompt | 2392 | 2133 | 1.12 |
| k = 4, 2048-token prompt | 2395 | 2230 | 1.07 |
| k = 1 decode, 64–127 / 1000–1031 | 130.0 / 128.7 and 130.8 / 129.4 (two runs) | 129.9 / 128.8 | 1.00–1.01 |
| k = 4 decode, 64–127 / 1000–1031 | 57.2 / 56.5 and 57.6 / 56.9 | 55.9 / 55.4 | 1.02–1.03 |

Float16 prompt products (8abbc75) give 4542 for the k = 1 prompt (512 tokens) and 1878 for k = 4 (2048 tokens); decode
does not use the int8 products. The 8-bit activations move the logits after a 512-token prompt by up to 0.31
(k = 1) and 0.18 (k = 4) against two Float16 parts, against 0.01 for one Float16 part; on that prompt the k = 1 greedy
continuation differs from the two-part one from its 11th token, and the k = 4 one does not differ in 64 tokens.

The tables below measure c946027 (2026-12-27): prompt chunks capped at 16 on CUDA and Float16 products. They are not the current speed; the table above is.

`wm_bench.sh speed-dory2 q4_k_m per_loop|last_loop|llama.cpp OUTDIR`: `speed.jl` (F16 caches, prompt chunk 64, capped
at 16 on CUDA, which has no `has_chunk_matmul`; no recorded step graphs on CUDA, which has no `has_graphs`) and
`speed_llamacpp.sh` (`-ngl 99 -c 2048`, its default ubatch of 512). AnviLLM's decode is timed at positions 64–127 and
1000–1031; llama.cpp's eval rate covers up to 255 tokens after the 64- or 1000-token prompt. Prompt rates are for the
512-token prompt.

| k | mode | AnviLLM prompt 512 | llama.cpp prompt 512 | ratio | AnviLLM decode @64 | llama.cpp eval after 64 | ratio | AnviLLM decode @1000 | llama.cpp eval after 1000 | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | per_loop | 13.61 | 4731 | 0.0029 | 22.28 | 129.89 | 0.17 | 21.97 | 128.82 | 0.17 |
| 2 | per_loop | 9.34 | 3361 | 0.0028 | 16.12 | 89.98 | 0.18 | 15.72 | 89.36 | 0.18 |
| 3 | per_loop | 7.10 | 2613 | 0.0027 | 12.61 | 69.01 | 0.18 | 12.59 | 68.41 | 0.18 |
| 4 | per_loop | 5.72 | 2133 | 0.0027 | 10.37 | 55.94 | 0.19 | 10.35 | 55.43 | 0.19 |
| 1 | last_loop | 13.62 | 4746 | 0.0029 | 22.28 | 129.93 | 0.17 | 22.14 | 128.92 | 0.17 |
| 2 | last_loop | 9.34 | 3373 | 0.0028 | 15.96 | 90.14 | 0.18 | 16.10 | 89.53 | 0.18 |
| 3 | last_loop | 7.08 | 2615 | 0.0027 | 12.52 | 69.01 | 0.18 | 12.23 | 68.41 | 0.18 |
| 4 | last_loop | 5.75 | 2134 | 0.0027 | 10.26 | 55.90 | 0.18 | 10.33 | 55.41 | 0.19 |

All rates are tokens per second; ratio is AnviLLM / llama.cpp. AnviLLM is 5.4 to 5.9 times slower in decode and 350 to 370
times slower on the prompt. In every AnviLLM run the prompt rate is below the decode rate.

CUPTI profile (`CUDA.@profile`, k = 1 and 4, per_loop): both paths keep the GPU busy 95 to 99.8 % of the time, so the
gap is kernel time, not launches (an empty kernel costs 2.6 µs to launch; a decode step launches 729 kernels at k = 1
and 1848 at k = 4, against llama.cpp's 1614 and 4396 in CUDA graphs). A k = 1 decode step spends 44.5 ms in kernels
against llama.cpp's 7.5 ms. The prompt runs every product through `matvec_cols!` (src/quant/cols.jl) 8 columns at a
time, and on the 4070 that kernel at 8 columns is 15 to 60 times as slow as at 4 (3072 × 3072 Q4_K: 103, 195, 376 and
1909 µs at 1, 2, 4 and 8 columns; 3072 × 12288: 112, 195, 363 and 6117 µs), so a 16-token chunk costs 1175 ms against
16 decode steps' 719 ms. Its 1 to 4 column launches take time in proportion to the columns. The cause of the step at 8
columns is not measured: CUPTI reports no local memory, and the hardware counters (ncu) need admin rights on
wintermute.

| job | estimate / timeout | actual |
|---|---|---|
| speed.jl per_loop | 1455 s / 1819 s | 1157 s (k = 1..4: 172.7, 240.5, 309.2, 384.0 s; load 36.1 s) |
| speed.jl last_loop | 1378 s / 1723 s | 1157 s (172.6, 240.6, 310.2, 382.1 s; load 36.5 s) |
| speed_llamacpp.sh | 560 s / 700 s | 129 s |

The speed.jl estimates take 2 × (64 + 32 + 512) tokens plus the 64- and 1000-token prompts per k at the rates of the
Q4_K_M agreement runs (prompt and generated tokens over their wall time: 10.7, 6.5, 5.5 and 5.4 tokens/s per_loop; 10.7, 8.1, 6.2 and 5.0 last_loop),
plus the load and start measured there.


### Tensor-core chunk attention (2026-12-28)

Prompt chunks of more than SHORT_MAX positions over F16 caches attend with `tensor_chunk_attention!` (mma.sync
m16n8k16). All figures are from wintermute's RTX 4070 with the Q4_K_M file. src/ and ext/ are the same from fc6f393
through ee26134; the speed and attention runs are at 8548374, the agreement runs at 37d1690 (`AGREE_CTX`), and the
033f34c runs use 033f34c's src/ and ext/. `speed.jl` with `SPEED_CHUNK=512`,
per_loop, prompts of 512 and 2048 tokens (`SPEED_PROMPT`), at 8548374 and at 033f34c, where the same chunks attend
with `attention!`:

| case | 033f34c | 8548374 | llama.cpp ub 512 |
|---|---|---|---|
| k=1, 512 prompt | 3413.88 | 3901.36 | 4731 |
| k=1, 2048 prompt | 3205.14 | 4261.05 | 5245 |
| k=4, 512 prompt | 1561.77 | 1781.14 | 2133 |
| k=4, 2048 prompt | 1325.72 | 1780.50 | 2230 |
| decode k=1, 64–127 / 1000–1031 (512 run; 2048 run) | 130.00 / 129.21; 130.43 / 129.07 | 129.79 / 128.63; 130.93 / 129.69 | |
| decode k=4 (512 run; 2048 run) | 57.41 / 56.72; 57.63 / 54.46 | 57.39 / 56.78; 57.65 / 57.01 | |

Tokens per second. Decode does not take the new kernel. 8548374's two runs differ by up to 0.9 % (k = 1 at 64–127,
129.79 against 130.93), and every decode figure at 8548374 is within 0.9 % of 130.2 / 128.9 (k = 1) and 57.5 / 56.9
(k = 4). 033f34c's k = 4 figure at 1000–1031 in its 2048 run, 54.46, is an outlier: 4 % below its other run.

Attention in ms per 64 tokens of the 2048-token prompt at k = 1 (CUPTI). 8548374: `CUDA.@profile` around each
512-position window of one prefill, 6 `tca_kernel!` launches per window. 033f34c: `attention_tokens_kernel!` and
`attention_combine_kernel!`, each chunk profiled alone. llama.cpp: its flash-attention kernels at ub 512.

| chunk positions | 033f34c | 8548374 | llama.cpp |
|---|---|---|---|
| 0–511 | 2.081 | 0.0743 | 0.067 |
| 512–1023 | 4.298 | 0.1709 | 0.112 |
| 1024–1535 | 6.580 | 0.2682 | 0.158 |
| 1536–2047 | 8.877 | 0.3652 | 0.202 |

Over the whole prompt at 8548374, attention is 0.2198 ms per 64 tokens at chunk 512 and 0.2950 at chunk 256 (1.34×);
all kernels take 15.03 and 15.42 ms per 64 tokens.

Agreement (`bench/cuda/agree.jl`, Q4_K_M, per_loop, `AGREE_UBATCH=512`, `AGREE_CTX=4096`, 256 greedy tokens, on
speed.jl's 512- and 2048-token prompts through `AGREE_NAMES`), the same at 033f34c and at 37d1690:

| k | prompt512 | prompt2048 |
|---|---|---|
| 1 | div 10 | all 256 |
| 4 | all 256 | all 222 |

The two builds generate the same ids in all four runs. At the one divergence (k = 1, prompt512, AnviLLM 1096 against
llama.cpp 12997) their logits differ by at most 0.0036 (largest logit 17.03); AnviLLM's top two are 0.0037 apart at
37d1690 and 0.0055 at 033f34c, with the same token first. Its Float64 verdict was not run.

### Fit at 12 GB (2026-12-29, 784e4fe)

`wm_bench.sh fit-dory2 MODEL per_loop|last_loop CACHE` serves the file with `anvillm serve --models-dir DIR`
(`ANVILLM_DEVICE=cuda`, `--cache-type-k/v CACHE`, the default prompt chunk of 512) from a directory holding it and a
`NAME.anvillm.toml` of `loops = 4`, `loops_max = 4` and that `loop_kv`, so that the router's `fit_context` chooses the
context; `anvillm serve MODEL.gguf` without `--ctx` serves 32768 positions and calls no `fit_context`. `fit.jl` then
loads the model with a `/tokenize` request, sends one chat request whose prompt is 4096 tokens by the server's count
(16 generated tokens), and reads nvidia-smi's used memory of the card and of the server process. The check is
server_gpu_tests' "contexts computed for the service models stay within the measured peaks": the process's device
memory beyond its weights (nvidia-smi's process figure less the layout's `weights`) less `state_bytes(layout, ctx)` is at
most `STATE_SLACK` (1 GiB). The process figure includes the CUDA context, so the check is the stricter for it.

The card has 12282 MiB; 13 MiB were in use before each server started and 175 MiB once it was up, before the model
loaded. The context is a multiple of 4096 computed from the free memory once the weights are on the device, with
`MARGIN` = `STATE_SLACK` + `DEVICE_RESERVE` = 3 GiB kept free; "pre-load" is the estimate `/v1/models` reports before
loading (from the free memory then, counting the weights as the file's tensor bytes plus `WEIGHTS_SLACK`).

| weights | KV cache | loop_kv | bytes per position | fixed GiB | pre-load | chosen ctx | used after the request, card / process (MiB) | states at ctx (GiB) | used − state_bytes (GiB) | free after (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| Q4_K_M | f16 | per_loop | 63000 | 0.456 | 73728 | 90112 | 8597 / 8576 | 5.743 | 0.171 | 3.60 |
| Q4_K_M | f16 | last_loop | 26136 | 0.264 | 192512 | 229376 | 8821 / 8800 | 5.847 | 0.286 | 3.38 |
| Q8_0 | f16 | per_loop | 63000 | 0.456 | 49152 | 65536 | 8693 / 8672 | 4.301 | 0.175 | 3.50 |
| Q8_0 | f16 | last_loop | 26136 | 0.264 | 126976 | 167936 | 8853 / 8832 | 4.352 | 0.281 | 3.35 |
| Q4_K_M | q8_0 | per_loop | 34200 | 0.478 | 139264 | 167936 | 8661 / 8640 | 5.827 | 0.150 | 3.54 |
| Q4_K_M | q8_0 | last_loop | 14616 | 0.286 | 262144 | 262144 (`context_length`) | 6741 / 6720 | 3.854 | 0.248 | 5.41 |

The layout's weights are 2.460 GiB (Q4_K_M) and 3.992 GiB (Q8_0). Every configuration passes: the process took 0.15 to
0.29 GiB beyond its weights and states, and at least 3.35 GiB of the card stayed free by nvidia-smi, above
`DEVICE_RESERVE` (2 GiB). nvidia-smi's free figure is about 0.40 GiB above the one CUDA reports to the server (after
loading Q4_K_M per_loop the server logged 3.23 GiB free where nvidia-smi showed 3.63). By the server's count 2.98 to
3.23 GiB were free after loading (5.04 for Q4_K_M with Q8_0 caches under last_loop), and the request added 28 to 60 MiB.
The peak sampled every 0.2 s during the request equals the figure after it in every run. A Q8_0 KV cache gives 1.86
times the per_loop context of an F16 one; under last_loop it reaches the trained context.

The first 4096-token request took 23.1 to 23.7 s of prompt time with Q4_K_M and 17.4 to 17.6 s with Q8_0, against about
1.7 s at the measured 2392 tokens per second of the 512-token prompt at k = 4; the warm-up runs 17-token prompts only.
The cause of the extra time is not measured.

| job | estimate / timeout | run time |
|---|---|---|
| server environment resolve + precompile, under the GPU lock | 150 s / 190 s (`server-env`'s 2 min 14 s) | 71 s |
| Q4_K_M f16 per_loop | 180 s / 225 s | 179 s (/health 41 s after the script started; load 101 s, its warm-up 36 s of that; request 24.5 s) |
| Q4_K_M f16 last_loop | 179 s / 224 s | 179 s |
| Q8_0 f16 per_loop | 195 s / 244 s | 156 s (load 83 s) |
| Q8_0 f16 last_loop | 160 s / 200 s | 155 s |
| Q4_K_M q8_0 per_loop | 179 s / 224 s | 182 s |
| Q4_K_M q8_0 last_loop | 182 s / 228 s | 177 s |

The first job's estimate is the sum of 37 s to load the model (the agreement runs), 37 s to compile a first long
prompt (`speed.jl` at k = 1), and 40 s to start the server, 30 s to start the client and 35 s for the token requests,
the prompt and the stop, these three taken from no measurement. In the job the load with its warm-up took 101 s and the
prompt 23.4 s. Each later estimate is the run time of the last job with the same weights; the first Q8_0 job's adds 16 s, not
measured, to the Q4_K_M time for the larger file. The jobs' peak host memory was 3304 to 3489 MiB.
