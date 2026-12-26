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
