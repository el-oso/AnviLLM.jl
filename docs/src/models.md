# Models

[`load_model`](@ref) selects a recipe from the file's `general.architecture`. Any other
architecture throws an `ArgumentError`.

| Architecture | Models checked | Notes |
|:--|:--|:--|
| `gemma4` | gemma-4-31B (dense), gemma-4-26B-A4B (mixture of experts) | |
| `qwen35` | the Qwen3.8-27B family, including two fine-tunes with a bfloat16 output matrix and the next-token-prediction block in the same file | Also loads Hugging Face `qwen35` checkpoints through [`load_hf`](@ref) (checked on Qwen3.5-4B). The next-token-prediction block drafts for [speculative decoding](speculative.md). |
| `qwen35moe` | Ornith-1.5-35B-A3B | The file holds its own next-token-prediction block, which serves as the draft. |
| `muse-glimmer` | Meta Muse Glimmer 30B | Drafts with a DFlash2 drafter (`--draft FILE`, architecture `dflash`; see [speculative decoding](speculative.md)) or from a lookup, not with a draft head. No vision. |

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
| Muse Glimmer 30B | 33.99–34.05 (short), 33.65–33.77 (~1000 positions) | 32.7 and 33.9 (tg128), 33.5 (tg32 at depth 1000) | 1191 (pp512), 1169 (pp2048) | 1120, 1099 |

The Qwen3.8-27B numbers, with and without drafting, are on the
[speculative decoding](speculative.md) page. The KernelAbstractions 0.10 port left decode
unchanged and made the gemma-4 31B prompt 7% faster.

With its own next-token-prediction block drafting (`bench/remeasure/speculate.jl`, 128
tokens, outputs equal to plain decoding), Ornith-1.5-35B-A3B runs at 144.8 tokens/s plain,
171.7 with one draft per cycle (84% kept), 143.2 with two (52% kept) and 115.6 with three;
llama-server's draft-mtp reaches 124.2, 150.4 (81% kept) and 129.1 (48% kept). One draft per
cycle is the best setting for this model.

Two Qwen3.8-27B fine-tunes with the block in their own file and a bfloat16 output matrix
(DavidAU's Turbo-Fable-Cold-Fusion and Turbo-Brilliance, Q4_K_M) decode at 30.7 tokens/s
plain; FCFusion at 46.6, 55.8 and 55.8 with one, two and three drafts per cycle (90%, 82%
and 70% kept), Brilliance at 47.3, 59.6 and 63.7 (94%, 93% and 84% kept). Against llama.cpp
Vulkan on `bench/remeasure/layer_prompt.txt`, their top token is the same at every
position (top-5 logits within 0.17); Brilliance's 32 greedy tokens equal llama.cpp's,
FCFusion's leave them at the 20th, where its top two logits are 0.038 apart.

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

The two Qwen3.8-27B fine-tunes, same protocol: FCFusion 9.8076 / 11.0538 / 11.0837 against
llama.cpp Vulkan's 9.8352 / 11.0665 / 11.0788, Brilliance 8.1241 / 9.1347 / 8.9932 against
8.1359 / 9.1422 / 8.9993.

### Long context

`bench/remeasure/ppl.jl` on the first 620 KB of Julia 1.13.2's `base/*.jl` (198K tokens for
the Qwen tokenizer), F16 cache: 4 chunks of 8192, 2 of 32768, 1 of 65536 and 1 of 131072.
llama-perplexity Vulkan (`--no-escape`, the same tokens) at 8K and 32K; it needs `ctx`
times the vocabulary in host floats for a chunk, more than this host's memory at 64K.

| Model | 8K | 32K | 64K | 128K |
|:--|:--|:--|:--|:--|
| Qwen3.8-27B-pi | 2.1639 (llama.cpp 2.1661) | 1.9772 (1.9796) | 1.9231 | 2.2188 |
| Qwen3.8-27B FCFusion | 2.1520 (2.1528) | 1.9654 (1.9661) | 1.9145 | 2.2106 |
| Qwen3.8-27B Brilliance | 2.1575 (2.1582) | 1.9720 (1.9733) | 1.9190 | 2.2159 |
| Ornith-1.5-35B-A3B | 2.3381 (2.3377) | 2.1028 (2.1031) | 2.0242 | 2.3845 |
| Muse Glimmer 30B | 2.1232 (2.1250) | 1.9729 (1.9734) | 1.9695 | 2.2401 |

`ppl.jl` runs prompt chunks only; `bench/remeasure/decode_ppl.jl` scores 512 tokens through
single-token steps after `depth` prompt tokens, which the decode kernels compute. At depths
8192, 32768, 65536 and 120000: Muse Glimmer 30B 1.8429, 2.5393, 2.6360 and 3.9156;
Qwen3.8-27B-pi 2.2801, 2.1131, 2.0092 and 2.5041.

`bench/remeasure/needle.sh` (a passphrase at 10, 50 and 90% depth, greedy, thinking off)
through the server: Qwen3.8-27B-pi with 3 drafts, 15 of 15 at 7.7K–139K tokens;
Ornith-1.5-35B-A3B, 17 of 18 at 7.7K–198K tokens (at 32K and 90% it left out one word) and
6 of 6 at 32K and 189K through `fit_probe.jl`; the two fine-tunes with 3 drafts, 12 of 12 at
7.7K–110K, and FCFusion 6 of 6 at 32K and 122K through `fit_probe.jl`. Muse Glimmer 30B
with `reasoning_effort` `"none"` and 256 tokens: 10 of 12 at 7.2K–112K; the other two replies
are empty (all reasoning).

## For developers

`ANVILLM_TEST_ONLY` is a regular expression on test item names; when set, `test/runtests.jl`
runs only the items whose names match. The package requires KernelAbstractions 0.10.1.
By default `Pkg.test` skips the items tagged `:real_model`, which load model files from
`ANVILLM_TEST_MODELS`; `ANVILLM_TEST_REAL=1` runs them too.
