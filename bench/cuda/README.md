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
