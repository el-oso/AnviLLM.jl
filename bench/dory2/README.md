# Dory2.0-4B reference builds, model files and quantization

Master when the `dory2` branch was made: `1761faf`. Reference: llama.cpp PR #32766 (`shan18/llama.cpp`, branch
`nemotron-academia`) at `957aeb2e512bf105175ef5992d61d4e1842c9755`.

| Script | Purpose |
|---|---|
| `build_llamacpp_galen.sh cpu\|hip` | clone and build the PR into `~/Documents/claude/llama.cpp-dory2/build-cpu` or `build-hip` (gfx1201); targets `llama-completion llama-server llama-tokenize llama-quantize`; an xcjob job without the GPU lock |
| `../cuda/build_llamacpp_dory2.sh` | the same commit with CUDA on wintermute, into `~/Documents/claude/ext-build/llama.cpp-dory2/build` (not run yet) |
| `fetch.sh [DIR]` | curl download of the BF16 GGUF (resumable), size and sha256 check |
| `quantize.jl BF16 OUT_DIR [LLAMA_QUANTIZE]` | Q8_0 and Q4_K_M through `GGUFForge.quantize`, `AnviLLM.check_formats`, per-type and per-tensor listing |
| `galen_test.sh FILE_REGEX NAME_REGEX TIMEOUT_S LOG` | filtered `Pkg.test` through `gpu_safe.sh` |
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
