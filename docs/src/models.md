# Models

[`load_model`](@ref) selects a recipe from the file's `general.architecture`. Any other
architecture throws an `ArgumentError`.

| Architecture | Models checked | Notes |
|:--|:--|:--|
| `gemma4` | gemma-4-31B (dense), gemma-4-26B-A4B (mixture of experts) | |
| `qwen35` | the Qwen3.8-27B family, including two fine-tunes with a bfloat16 output matrix and the next-token-prediction block in the same file | Also loads Hugging Face `qwen35` checkpoints through [`load_hf`](@ref) (checked on Qwen3.5-4B). The next-token-prediction block drafts for [speculative decoding](speculative.md). |
| `qwen35moe` | Ornith-1.5-35B-A3B | The file holds its own next-token-prediction block, which serves as the draft. |
| `muse-glimmer` | Meta Muse Glimmer 30B | No drafting (its DFlash draft model is not supported) and no vision. |

Tokenizers are read from the GGUF file: `gemma4`, `gpt2` with the `qwen35` pre-tokenizer,
and `gpt2` with the `llama4` pre-tokenizer (Muse Glimmer).

## Loading

[`load_model`](@ref) throws when the file's tensors take more than the free device memory,
after collecting garbage and reclaiming what it can, instead of failing in the middle of
the upload. [`release!`](@ref)`(::Model)` and [`release!`](@ref)`(::DraftHead)` free the
device memory of the weights at once rather than when the garbage collector finalizes them;
the model, and a draft head loaded with it, must not be used afterwards.

[`load_hf`](@ref) converts a Hugging Face checkpoint directory to a GGUF file's tensors and
metadata, quantizing with ggml's library. The library is `build/bin/libggml-base.so` of a
llama.cpp checkout, or the file named by the environment variable `ANVILLM_LIBGGML_BASE`.

## Speed

R9700 (gfx1201). Decode is greedy in fresh processes interleaved with `llama-bench` on the
Vulkan build; prompts are random tokens with `prefill_parts = 1`.

| Model | AnviLLM decode, tokens/s | llama.cpp Vulkan decode | AnviLLM prompt | llama.cpp Vulkan prompt |
|:--|:--|:--|:--|:--|
| gemma-4 31B | 31.30–31.37 (short) | 30.9 (tg64) | 983 (512 tokens) | |
| gemma-4 26B-A4B | 154.14–154.40 (short) | 135.7 | 3544 (512 tokens) | |
| Ornith-1.5-35B-A3B | 143.2–143.8 (short), 143.6–144.2 (~1000 positions) | 131 (tg128), 124.3 (tg32 at depth 1000) | 3013–3016 (pp512), 3019–3022 (pp2048) | 3217–3222, 3128–3139 |
| Muse Glimmer 30B | 33.1–33.4 (short), 32.6–33.1 (~1000 positions) | 32.7 and 33.9 (tg128), 33.5 (tg32 at depth 1000) | 1191 (pp512), 1169 (pp2048) | 1120, 1099 |

The Qwen3.8-27B numbers, with and without drafting, are on the
[speculative decoding](speculative.md) page. The KernelAbstractions 0.10 port left decode
unchanged and made the gemma-4 31B prompt 7% faster.

With its own next-token-prediction block drafting (`bench/remeasure/speculate.jl`, 128
tokens, outputs equal to plain decoding), Ornith-1.5-35B-A3B runs at 144.8 tokens/s plain,
171.7 with one draft per cycle (84% kept), 143.2 with two (52% kept) and 115.6 with three;
llama-server's draft-mtp reaches 124.2, 150.4 (81% kept) and 129.1 (48% kept). One draft per
cycle is the best setting for this model.

## Perplexity

Three chunks of 1024 tokens without a BOS, by the protocol in `DESIGN.md`; running values
per chunk.

| | Ornith-1.5-35B-A3B | Muse Glimmer 30B |
|:--|:--|:--|
| AnviLLM | 13.2345 / 14.9116 / 15.0757 (F32 cache) | 13.9992 / 13.9682 / 13.6528 |
| Float64 reference | 13.2345 / 14.9116 / 15.0927 | equal to AnviLLM to four decimals |
| llama.cpp Vulkan | 13.0415 / 14.8685 / 15.0577 | 14.0571 / 14.0083 / 13.6925 |
| llama.cpp CPU | | 13.9527 / 13.9808 / 13.6947 |

The Muse Glimmer values are at commit 1a17bd0.

## For developers

`ANVILLM_TEST_ONLY` is a regular expression on test item names; when set, `test/runtests.jl`
runs only the items whose names match. The package requires KernelAbstractions 0.10.1.
