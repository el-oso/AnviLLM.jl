# Feature gaps: llama.cpp and AnviLLM

This inventory compares the serving features of the llama.cpp checkout in `llama.cpp/` (options in `common/arg.cpp`, endpoints and request fields in `tools/server/README.md`) with AnviLLM as of this checkout (`anvillm serve` in `AnviLLMServer/src/server.jl`, override keys in `AnviLLMServer/src/router.jl`, engine in `AnviLLMServer/src/engine.jl` and `src/`); build-only, benchmark-only, training, TTS, diffusion and cosmetic options are left out. Status is Has, Partial or Missing, decided by reading the code. Paths in Evidence are relative to `AnviLLM.jl/`; "not read" means the request parser (`gen_spec`, `sampling_params`, `template_context`) never looks at the field, so the server ignores it without an error.

## What AnviLLM accepts

- Command line (`AnviLLMServer/src/server.jl:449`): `--host --port --ctx --chunk --alias --api-key --api-key-file --ssl-cert --ssl-key --draft --draft-max --ui --models-dir --watchdog --cache-type-k --cache-type-v --context-shift --no-context-shift --keep --grammar --grammar-file -j/--json-schema -jf/--json-schema-file --chat-template-kwargs --prefill-assistant --no-prefill-assistant`.
- Override file `NAME.anvillm.toml` (`AnviLLMServer/src/router.jl:342`): `alias`, `ctx`, `draft`, `draft_max`, `context_shift`, `keep`, `sampling` (`temperature top_k top_p min_p repeat_penalty frequency_penalty presence_penalty repeat_last_n typical_p top_n_sigma xtc_probability xtc_threshold dynatemp_range dynatemp_exponent dry_multiplier dry_base dry_allowed_length dry_penalty_last_n dry_sequence_breakers mirostat mirostat_tau mirostat_eta min_keep samplers`).
- Routes (`AnviLLMServer/src/server.jl:249-282`, `router.jl:721-740`): `GET /health`, `GET /v1/models`, `GET /models`, `GET /props`, `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/streams/lookup` (always empty), `POST /models/load`, `POST /models/unload`, `GET /models/sse`, static web UI with `--ui`. `/tools` and `/cors-proxy` answer 403.
- Request fields read (`AnviLLMServer/src/api.jl:64-250`): `temperature top_k top_p min_p repeat_penalty frequency_penalty presence_penalty repeat_last_n logit_bias ignore_eos typical_p top_n_sigma xtc_probability xtc_threshold dynatemp_range dynatemp_exponent dry_multiplier dry_base dry_allowed_length dry_penalty_last_n dry_sequence_breakers mirostat mirostat_tau mirostat_eta min_keep samplers seed n_predict max_tokens max_completion_tokens stop stream stream_options.include_usage tools tool_choice parallel_tool_calls model grammar json_schema response_format n_keep n_discard`; the chat template also reads `messages`, `chat_template_kwargs`, `reasoning_effort` (`chat_template.jl:1885-1913`).

## Context and KV cache

| Feature | llama.cpp flag/field | AnviLLM status | Evidence | Notes |
|:--|:--|:--|:--|:--|
| Context size | `-c/--ctx-size` | Has | `server.jl:449`, `router.jl:291` | `--ctx` or `ctx` key; default 32768; refused at load if it does not fit (`engine.jl:40`). Router mode picks the largest fitting multiple of 4096 (`docs/src/server.md:134`). |
| KV type f16 | `-ctk/-ctv f16` | Has | `src/model.jl:192` | Default (`F16Format()`). |
| KV type f32 | `-ctk/-ctv f32` | Has | `src/blocks.jl:110`, `AnviLLMServer/src/engine.jl:45` | `cache_k`/`cache_v = F32Format()`; `--cache-type-k/-v f32` and the override keys reach `ModelState`. |
| KV type bf16 | `-ctk/-ctv bf16` | Missing | `AnviLLMServer/src/engine.jl:45` | Refused before loading (`check_cache_format`). |
| KV type q8_0 | `-ctk/-ctv q8_0` | Has | `src/kvcache.jl`, `src/ops.jl` | `BlockRows` caches, quantized in `attn_heads!` as ggml does, read by every attention kernel (`KV_QUANT_PLAN.md`). Perplexity and greedy tokens checked against llama.cpp on Qwen3.8-27B-pi; prompt processing slower than f16 (gate 3 open). |
| KV types q4_0, q4_1, iq4_nl, q5_0, q5_1 | `-ctk/-ctv` | Has | same | As q8_0; each checked against llama.cpp on Qwen3.8-27B-pi (perplexity at 8K, greedy tokens). |
| KV type f8_e4m3 | `-ctk/-ctv f8_e4m3` | Has | `src/kvcache.jl`, `ext/AnviLLMAMDGPUExt.jl` | `F8E4M3Format`: one byte per value, no scale, ggml's rounding (nearest even, saturating at ±448), equal to ggml's conversion bit for bit; gfx12 FP8 instructions decode it in the attention kernels. llama.cpp v1.0 has no other FP8 cache type and only HIP/CUDA run it (Vulkan aborts). Perplexity equal to llama.cpp's within noise on Qwen3.8-27B-pi and Ornith-1.5-35B; decode at 4000 positions 0.8% (Qwen) and 5.7% (Ornith) below f16 (`KV_QUANT_PLAN.md`). |
| Separate K and V types | `-ctk` vs `-ctv` | Has | `src/blocks.jl:98` | `KVCache{K, V}`; `cache_k` and `cache_v` independent. |
| Flash attention | `-fa on/off/auto` | Has (always on, no switch) | `src/ops.jl:1244`, `src/ops.jl:1543` | Attention is a fused online-softmax kernel over the cache; there is no unfused path and no flag. |
| Context shift | `--context-shift`, `--no-context-shift` | Partial | `AnviLLMServer/src/engine.jl` (`shift!`, `shift_unsupported`), `src/shift.jl` | Off by default, as in llama.cpp. When the state holds `ctx - 1` tokens the engine discards `n_discard` tokens after the first `n_keep` (default half of the rest) and moves the rest down: values as stored, keys re-rotated by `-n_discard` (quantized keys dequantized, rotated, quantized again, as ggml does); the reply ends with `length` after `ctx - n` tokens without it, as llama.cpp's does (checked against llama-server on gemma4-v2 and Ornith-1.5-9B). Refused at startup, as llama.cpp disables it with a warning, for qwen35 and qwen35moe (multi-section RoPE; their recurrent state also summarizes the discarded tokens), for gemma4 and muse-glimmer unless the sliding window's ring holds the whole context (`window + chunk - 1 >= ctx`), and with a draft head. So it works only for those two at a context of a window or less (1024 tokens for gemma-4-26B-A4B). A prompt of `ctx` tokens or more is HTTP 400 `exceed_context_size_error`, as llama.cpp. Router mode: `context_shift` and `keep` override keys. |
| Keep N tokens | `--keep`, `n_keep`, `n_discard` | Has | same, `api.jl` (`gen_spec`) | `--keep N` (default 0, -1: whole prompt), per-request `n_keep` and `n_discard` in `/v1/chat/completions` and `/v1/messages`; the BOS token is kept in addition, `n_keep` is capped at `ctx - 4`, as llama.cpp. They have no effect without context shift, as in llama.cpp. `/v1/messages` forwards them. |
| SWA full cache | `--swa-full` | Missing | `src/blocks.jl:113` | Sliding-window layers always use a ring of `window + chunk - 1`; ring state is restored only from snapshots. |
| Batch / ubatch size | `-b/-ub` | Partial | `server.jl:449` | `--chunk` sets prompt tokens per pass (default 512); no separate logical and physical sizes. |
| KV offload to host | `-nkvo` | Missing | n/a | Everything is on the device. |
| Unified KV / defrag | `-kvu`, `-dt` | Missing | n/a | One sequence, one contiguous cache. |
| Memory fit check | `--fit` style autosizing | Has | `engine.jl:111-113`, `docs/src/server.md:134-162` | Refuses a context that over-subscribes the device; llama.cpp-like auto-fit in router mode. |

## Parallel slots and prompt caching

| Feature | llama.cpp flag/field | AnviLLM status | Evidence | Notes |
|:--|:--|:--|:--|:--|
| Parallel slots | `-np/--parallel` | Missing | `engine.jl:1`, `worker.jl:1`, `INFERENCE_PLAN.md:206` | One engine, one worker task, one request at a time; `/props` reports `total_slots: 1` (`server.jl:137`). Listed in the backlog as "Several sequences". |
| Continuous batching | `-cb` | Missing | same | Requests queue on the worker. |
| Prefix reuse (prompt cache) | `--cache-prompt`, `cache_prompt` | Has (always on) | `engine.jl:286-316` | `resume!` continues from the longest shared prefix of the held tokens, or from a snapshot. No request field to turn it off. |
| Snapshots for recurrent and SWA state | `-ctxcp`, `--checkpoint-min-step` | Has | `engine.jl:320`, `src/blocks.jl:485-502` | Up to 4 snapshots (`snapshots` keyword, not exposed on the command line). |
| Cache reuse by KV shifting | `--cache-reuse N` | Missing | `engine.jl:286` | Only exact prefix matches; a changed token in the middle recomputes everything after it. |
| Host-RAM prompt cache | `-cram/--cache-ram` | Missing | n/a | Snapshots live on the device. |
| Slot similarity / slot choice | `-sps`, `id_slot` | Missing | n/a | Single slot. |
| Slot save, restore, erase | `--slot-save-path`, `/slots/{id}?action=` | Missing | `server.jl:249-282` | No route. |
| Idle slot caching | `--cache-idle-slots` | Missing | n/a | Single slot. |
| Prompt cache file | `--prompt-cache` | Missing | n/a | CLI-tool feature; no persistence across restarts. |
| Cache-only prefill | `n_predict: 0` | Missing | `INFERENCE_PLAN.md:196`, `engine.jl:430` | Listed as unsupported web UI control. A limit of 0 generates one token, as llama-server's code does (`server-context.cpp:1796` checks the budget only after the first token, despite the field's description). |
| Sleep on idle | `--sleep-idle-seconds` | Partial | `docs/src/server.md:112`, `router.jl:729` | `POST /models/unload` frees a model on request; no idle timer. |

## Sampling

| Feature | llama.cpp flag/field | AnviLLM status | Evidence | Notes |
|:--|:--|:--|:--|:--|
| temperature | `--temp`, `temperature` | Has | `api.jl:53`, `src/sampling.jl:41` | `<= 0` is greedy. |
| top_k | `--top-k`, `top_k` | Has | `src/sampling.jl:61`, `src/sampling_params.jl:99`, `src/sampling.jl:494` | Above `SAMPLE_CAP = 2048` the sampler runs on the host (`SamplerChain`), as it does for any configuration the device path does not take. A cut among more than 2048 tied logits on the device is drawn on the host from the logits as they are, ties by ascending token id (llama.cpp's `partial_sort` leaves ties unspecified). |
| top_p | `--top-p`, `top_p` | Has | `src/sampling.jl:42` | Radix-search cut on the device. |
| min_p | `--min-p`, `min_p` | Has | `src/sampling.jl:44` | |
| typical_p | `--typical-p`, `typical_p` | Has | `src/sampler_chain.jl:typical!`, `api.jl:156` | `llama_sampler_typical` ported (`test-sampling.cpp` vectors); runs on the host, see the note below the table. |
| top-n-sigma | `--top-nsigma`, `top_n_sigma` | Has | `src/sampler_chain.jl:top_n_sigma!` | As above. |
| XTC | `--xtc-probability/-threshold`, `xtc_probability`, `xtc_threshold` | Has | `src/sampler_chain.jl:xtc!` | `std::mt19937` stream and float draw as libstdc++ makes them. |
| DRY | `--dry-*`, `dry_*`, `dry_sequence_breakers` | Has | `src/sampler_chain.jl:apply_chain_dry!`, `src/dry_breakers.jl:19`, `api.jl:147` | Breakers become token sequences as `llama_sampler_init_dry` finds them (the engine keeps the latest set; a scan of the 248320-token Qwen3.8 vocabulary takes about 18 ms for the four default breakers, 14 ms for one); repeated breakers are dropped and more than 64 distinct are a 400, as in llama.cpp-v1; `dry_base` below 1 is the default. |
| Mirostat v1/v2 | `--mirostat*`, `mirostat`, `mirostat_tau`, `mirostat_eta` | Has | `src/sampler_chain.jl:mirostat!` | |
| Dynamic temperature | `--dynatemp-*`, `dynatemp_range`, `dynatemp_exponent` | Has | `src/sampler_chain.jl:temp_ext!` | |
| Adaptive-p | `--adaptive-target/-decay` | Missing | n/a | |
| repeat_penalty | `--repeat-penalty`, `repeat_penalty` | Has | `api.jl:223-228`, `src/sampling.jl:538` | A value llama.cpp refuses (not finite, `<= 0`, or with a non-finite inverse) is a 400 `Failed to initialize samplers: ...` (`common_sampler_init`); in an override file or the GGUF defaults it fails the model load. Temperature-0 requests apply the penalties and the logit bias before the argmax, as llama.cpp's chain does, so a greedy reply with `repeat_penalty != 1` differs from the reply before this change (which ignored them). |
| presence and frequency penalties | `--presence-penalty`, `--frequency-penalty` | Has | `api.jl:223-228`, `src/sampling.jl:538` | Same refusal for non-finite values. |
| repeat window | `--repeat-last-n`, `repeat_last_n` | Has | `api.jl:149`, `src/sampling.jl:538`, `router.jl:398`, `engine.jl:23` | Request field and `sampling` override key, an integer from 0 (disabled) to 2^31-1; a negative value is an error, as in llama.cpp (`server-schema.cpp` hard limits, `--repeat-last-n` rejects it), and a negative GGUF `penalty_last_n` is 0 (llama.cpp's penalty sampler clamps it). There is no `-1` = context size. |
| logit_bias | `-l`, `logit_bias` | Has | `api.jl:64-148`, `src/sampling.jl:518-538` | Array and object forms as `server-schema.cpp` reads them: integer tokens, string tokens (text, all its tokens get the bias; an object key that parses as a whole integer is an id, an empty key is 0), `false` is `-Inf`, other entries and ids outside the vocabulary are skipped. Added on the device before the penalties; the model's `tokenizer.ggml.suppress_tokens` get `-Inf` (`engine.jl:49`). Applies at temperature 0 too, also with a draft head (it adds the bias before taking the largest logit, in `src/speculate.jl`); only penalties on a greedy request turn the head off. Of the local GGUFs only `gemma-4-12b-it-qat-q4_0` and `gemma4-v2-Q6_K` have `suppress_tokens` (2 each). |
| ignore_eos | `--ignore-eos`, `ignore_eos` | Has | `api.jl:149`, `engine.jl:430` | Every end-of-generation token gets `-Inf`; a non-boolean value is a 400. |
| seed | `-s`, `seed` | Has | `api.jl:73-74` | Absent or negative gives a random seed. Gumbel-max draw reproducible per seed (`src/sampling.jl:22`). |
| Sampler order / selection | `--samplers`, `--sampler-seq`, `samplers` | Has | `api.jl:158`, `engine.jl:43`, `router.jl:347`, `src/sampler_chain.jl:12-60` | The server has no sampling command-line flags, so the order is the `samplers` request field (an array of names with llama.cpp's aliases, or a string of one-letter names; names that match nothing are skipped with a warning, as `common_sampler_types_from_names` does), the `sampling.samplers` override key, and the GGUF's `general.sampling.sequence`. Default order as llama.cpp's. `infill` and `adaptive_p` are a 400: those samplers are not implemented. |
| Sampling defaults from GGUF | `general.sampling.*` | Has | `engine.jl:23-52` | Reads temp, top_k, top_p, min_p, penalty_repeat, penalty_last_n (a negative one is 0), xtc_probability, xtc_threshold, mirostat, mirostat_tau, mirostat_eta, sequence, and `tokenizer.ggml.suppress_tokens`. |
| Per-model sampling defaults | `--temp` etc. at server start | Has | `router.jl:292`, `router.jl:327` | `sampling` table in the override file; no command-line equivalent (`--temp`, `--top-k`, ... are unknown options). |
| n (multiple choices) | `n` | Missing | `api.jl:88` | Not read; one choice returned. |
| Stop strings | `stop` | Has | `api.jl:75-77`, `text.jl:97` | Streaming-safe filter. |
| max tokens | `-n`, `max_tokens`, `n_predict` | Has | `api.jl:175-189` | The first present of `n_predict`, `max_completion_tokens`, `max_tokens` (llama-server's alias order), an integer from -1 (no limit, until the context is full); other values are a 400. Default is until the context is full. |
| Token-level logprobs | `logprobs`, `top_logprobs`, `n_probs` | Has | `logprobs.jl:29`, `logprobs.jl:85`, `engine.jl:442`, `engine.jl:499` | Chat completions, whole and streamed, as llama-server (b1b770d) writes them: `choices[0].logprobs.content[]` with `id`, `token`, `bytes`, `logprob` and `top_logprobs[]` (each with `id`, `token`, `bytes`, `logprob`). Fields are read as `server-common.cpp:1603` and `server-schema.cpp:181` read them: `logprobs: true` asks for `top_logprobs` candidates (20 when absent or not a number; a boolean counts 1/0; a number wraps to 32 bits), `top_logprobs` without `logprobs: true` is a 400, otherwise `n_probs` or a numeric `logprobs` is the count; zero or less gives no `logprobs` at all; a wrongly typed `n_probs`/`logprobs` is a 400 with nlohmann's message; there is no upper limit (the count is capped by the vocabulary); `logprobs: true` with tools on a stream is a 400. The probabilities are the softmax of the raw logits (before bias, penalties, grammar and every sampler), `get_token_probabilities`; the top n are ordered by logit, equal ones by ascending id (llama.cpp's partial sort leaves ties unspecified). Control tokens have the text `""`; the reply's end token is reported too (non-stream). `token` is the text the reply gained with the token (stop-string and UTF-8 holdback included; a token that ends inside a character has no entry), the candidates carry their own text. A reply that ends at a stop string drops as many entries as the string has tokens (non-stream only), as `server-context.cpp:2450`; text the stop filter holds back when a token limit ends the reply is in the content and in no entry, and goes with the end token's entry only when that token ends the reply. A streamed token's entry is on the last chunk its text causes and on none when it causes none, except that the first token's entry goes on the role chunk (sent with the first token) when it causes no other (`server-task.cpp:1133-1150`). A logprobs value of `-Inf` is the lowest float. The raw logits are copied to the host and reduced there for each token, only for a request that asks: a default request runs the code it ran before (95.94 tok/s before, 95.85 after on Ornith-1.5-9B-Q4_K_M; 78.9 with `top_logprobs` 5, 90.8 with `post_sampling_probs`). Measured per token over the 248320-token vocabulary: copying the logits 0.18 ms, the maximum and the sum of exponentials 1.48 ms, collecting the indices and partially sorting for the top 5 0.43 ms (the whole reduction 1.93 ms); the sum of exponentials dominates. A request for probabilities is decoded without the draft head (llama.cpp computes them for accepted draft tokens under `n_probs` without `post_sampling_probs`; here the head is off for such requests, and the replies are the same). Not on `/v1/messages`: llama.cpp's Anthropic conversion forwards no `logprobs` field and its Anthropic replies have none (a request's `extra_params` is not read here). Values differ from llama.cpp's by the forward pass's numerics (about 0.05-0.3 in log-probability on Ornith-1.5-9B-Q4_K_M against the CPU backend), so the ranks of improbable candidates can differ. |
| Post-sampling probabilities | `post_sampling_probs` | Has | `logprobs.jl:103`, `src/sampler_chain.jl:735`, `src/sampling.jl:455` | `prob` and `top_probs` in place of `logprob` and `top_logprobs`: the candidates after the whole sampler chain (grammar redraws included), by descending probability, zero ones left out (`populate_token_probs`); at temperature 0 one candidate of probability 1. Such a request draws through the host chain (`SamplerChain`, the chain ends in `dist` as llama.cpp's does when `n_probs > 0`), so its draws are not those of the device path for the same seed. A non-boolean value is a 400. |
| Backend sampling | `-bs` | Has (always) | `src/sampling.jl:1-30` | Sampling is on the device. |

The default sampler order (penalties, top-k, top-p, min-p, temperature) runs on the device. Typical-p, top-n-sigma, XTC, DRY, Mirostat, dynamic temperature, `min_keep`, another sampler order and a `top_k` above 2048 run through `SamplerChain` (`src/sampler_chain.jl`) on the host: the logits are copied to the host and llama.cpp's chain is run over them, in the same order and arithmetic, with `std::mt19937` streams. That costs 1-3% of decode speed on Qwen3.8-27B (about 31 ms per token). A request that needs it is decoded without a draft head (as constrained requests are), and the host draw is not reproducible against the device draw for the same seed.

## Constrained output and tool calls

| Feature | llama.cpp flag/field | AnviLLM status | Evidence | Notes |
|:--|:--|:--|:--|:--|
| GBNF grammar | `--grammar`, `--grammar-file`, `grammar` | Has | `AnviLLMServer/src/gbnf.jl`, `grammar.jl`, `constrained.jl`, `constraint.jl:32`, `api.jl:74` | Parser and automaton follow `llama-grammar.cpp`: the same syntax, repetition rewriting, limits (2000 repetitions, 256 nesting), left-recursion check, `<[id]>`/`<text>`/`!<...>` tokens, partial UTF-8 across tokens, end token only when the grammar accepts. The 8 files of `grammars/` parse (`test/grammars/`). A token is drawn on the device, checked on the host, and redrawn from the device-masked logits only when rejected (llama.cpp's rejection sampling); a request without a constraint runs the code it ran before (97.30 vs 97.36 tok/s, interleaved medians). A request with a draft head is decoded without the head. `grammar` with `tools` (unless `tool_choice: none`) or with `json_schema` is a 400; a `response_format` wins over a `grammar`, as in llama.cpp. A token whose text begins with NUL is never allowed. After a constrained request the draft-head engine returns to its latest snapshot, so the prefix cache survives. The server's constraint (`--grammar`) does not apply to requests with tools. Not on `/v1/messages`. |
| JSON schema | `-j/--json-schema`, `-jf/--json-schema-file`, `json_schema` | Has | `AnviLLMServer/src/json_schema.jl`, `constraint.jl:139` | Port of `common/json-schema.cpp` and `json-schema-to-grammar.cpp`: the 85 cases of `tests/test-json-schema-to-grammar.cpp` give the same grammar text (`test/data/json_schema_cases.json`). Unsupported keywords are ignored and unsupported schemas are 400s, as there. As in llama.cpp's chat template path, the reply may start with the model's reasoning (free text to the closing tag) and the JSON may be fenced; the fence is removed from `content`. Not supported for the Muse reply format (400). The grammar text is llama.cpp's even where it is loose: an integer `minimum` of three digits or more admits shorter numbers, and the first character of an additional property's name may be a control character. `-j` applies like a request's `json_schema`, not as the prefilled output-format grammar llama-server builds. |
| response_format | `response_format` (`json_object`, `json_schema`) | Has | `AnviLLMServer/src/constraint.jl:32` | `json_object` (with or without `schema`), `json_schema` with `json_schema.schema` or `schema`, `text`; other types are 400s, with llama.cpp's message. |
| Tool definitions in prompt | `tools` with `--jinja` | Has | `api.jl:79-85`, `chat_template.jl:1885` | Tools go to the chat template; names and parameter schemas are kept for parsing. |
| Tool-call parsing | server-side parsers | Partial | `reply.jl:40-41`, `reply.jl:75`, `reply.jl:174`, `muse_reply.jl:422` | Formats: Qwen, Gemma, Muse Glimmer, plain (no calls). Chosen from the template source (`reply.jl:49`); other templates give plain text. Qwen, Gemma 4 and Muse Glimmer replies are also constrained by the grammar llama.cpp makes for them (see tool_choice); other templates have no grammar and no call is parsed. |
| Streaming tool-call deltas | `stream` + `tools` | Has | `api.jl:179-225`, `api.jl:259` | |
| tool_choice | `tool_choice` | Has (three formats) | `tool_request.jl`, `tool_grammar.jl`, `gp.jl`, `constrained.jl` (`ToolConstraint`) | `auto` (lazy grammar from triggers: text, a token, or a regex, not watched inside a reasoning block), `required` (grammar from the first token, generation prompt prefilled), `none`; a string of another value is a 400 `Invalid tool_choice: ...`; the object naming a function is read as `auto`, as llama-server b1b770d reads it. Grammar text, triggers, preserved tokens and thinking tags are llama.cpp's for Qwen3.5/Qwen3-Coder, Gemma 4 and Muse Glimmer (240 cases made by llama.cpp's own code, `test/tool_grammars`); `tools` that fail llama.cpp's checks are its 500s with its text. Templates of other families have no grammar, so `required` forces nothing there. A request with tools is decoded without the draft head. The Anthropic `none` is no longer mapped, as llama.cpp does not. |
| parallel_tool_calls | `parallel_tool_calls` | Has | `tool_grammar.jl`, `chat_template.jl` (`probe_tool_calls`) | One call at most when false (the grammar ends after it); absent, the template's capability, probed as llama.cpp's `caps_get` does (equal to llama.cpp's on 43 of the 74 bundled templates; on 20 the Jinja evaluator cannot run the probe render and reads false where llama.cpp finds true (Qwen3-Coder among them), and the rest do not parse). |
| Custom chat template | `--chat-template`, `--chat-template-file`, `--jinja` | Partial | `engine.jl:98`, `chat_template.jl` (1922 lines) | Template always comes from the GGUF (required; load fails without it); a Julia Jinja implementation, always on. No override option. |
| chat_template_kwargs | `--chat-template-kwargs`, request field | Has | `server.jl` (`cli_template_kwargs`), `engine.jl` (`with_template_kwargs`) | `--chat-template-kwargs JSON` (also `chat_template_kwargs` of `serve` and `serve_models`) gives every request's template those variables; the request's own entries replace those of the same name, and a request field that is not an object is ignored, as in llama-server. A JSON array or scalar is read as llama.cpp's `items()` reads it. Differs: the error text for invalid JSON is this parser's, not nlohmann's; no `LLAMA_ARG_CHAT_TEMPLATE_KWARGS` environment variable. |
| Prefill assistant | `--prefill-assistant`, `--no-prefill-assistant`, `continue_final_message` | Partial | `continuation.jl`, `engine.jl` (`continued_prompt`), `server.jl` | A trailing assistant message is continued (default; `--no-prefill-assistant` keeps it whole): the prompt is the messages before it plus the turn so far, as llama.cpp builds it for Qwen, Gemma 4 and Muse Glimmer; the reply holds the prefill and the stream only what follows; `continue_final_message` (true, `content`, `reasoning_content`) and llama-server's four 400 errors are read. Other template families (llama.cpp uses its template analysis there) keep the message as a whole one. `echo` is not read. |
| Skip chat parsing | `--skip-chat-parsing` | Missing | n/a | |
| Apply template endpoint | `POST /apply-template` | Has | `tokens.jl` | Prompt equals llama.cpp's on the recorded requests. |
| Typed message content | per-template content format | Has | `chat_template.jl:1819` | Each template is probed once, when it is parsed, as llama.cpp b1b770d's `caps_get` does (`common/jinja/caps.cpp`): one user message whose content is a marker string; typed content is supported when the template subscripts, loops over or `selectattr`s the content, string content is not when rendering fails or the marker is missing from the output of a template that used the content as an array; a template that tests the content with `is string` is rendered again with the content as an array of one text part, and supports typed content too when that render succeeds and uses it as an array. Every prompt (chat, Anthropic, Responses, `/apply-template`, token counts) renders with that format, as `messages_inp_normalizer` applies it: string-only templates get text parts joined with a newline (none before the first non-empty text), typed-only templates get every content as `{type, text}` parts, templates that take both or neither get the content as sent. The probe equals llama.cpp's on the local GGUF templates (all take both), on 56 of the 74 templates in llama.cpp's `models/templates` and on synthetic string-only, typed-only and both templates (`test/content_templates`); prompts equal llama.cpp's on the local and synthetic ones. Not reproduced: `media_marker` and `tool_reference` parts (rejected here); templates the Jinja subset cannot run (`selectattr` on arrays, `break`, `{% generation %}`, `{% filter %}`) fail the probe render, where llama.cpp's engine completes it. |

## Reasoning

| Feature | llama.cpp flag/field | AnviLLM status | Evidence | Notes |
|:--|:--|:--|:--|:--|
| Reasoning split into `reasoning_content` | `--reasoning-format deepseek` | Has (fixed behavior) | `api.jl:245`, `api.jl:261`, `reply.jl:78-90` | Always separated for Qwen, Gemma, Muse formats; `none` and `deepseek-legacy` modes are not available. |
| Anthropic thinking blocks | `/v1/messages` | Has | `api.jl:125`, `api.jl:314`, `api.jl:382` | `signature` is empty. |
| Reasoning on/off | `-rea`, `enable_thinking` via kwargs | Partial | `chat_template.jl:1865-1900` | `chat_template_kwargs.enable_thinking` and `reasoning_effort: none` set the template variable; no server flag. |
| Reasoning effort | `--reasoning-effort`, `reasoning_effort` | Partial | `chat_template.jl:1894-1913` | Passed to the template as `reasoning_effort`/`reasoning_strength`. |
| Reasoning budget | `--reasoning-budget`, `--reasoning-budget-message` | Missing | n/a | No token budget on thinking. |
| Preserve reasoning across turns | `--reasoning-preserve` | Partial | `chat_template.jl:1813` | `reasoning_content` of earlier messages is passed to the template. |

## Speculative decoding

| Feature | llama.cpp flag/field | AnviLLM status | Evidence | Notes |
|:--|:--|:--|:--|:--|
| MTP (next-token-prediction head) | `--spec-type draft-mtp`, `--mtp` | Has | `src/draft.jl:32`, `src/speculate.jl:23`, `engine.jl:368`, `router.jl:222` | `--draft FILE` (own file or sidecar `mtp-*.gguf`); `--draft-max` default 2 (3 for qwen35, 1 for qwen35moe in router mode). Greedy output identical; sampled output follows the same distribution (`src/rejection.jl`). |
| Separate draft model | `-md`, `--spec-type draft-simple` | Missing | `src/draft.jl:32` | The draft must be a next-token-prediction block of the same model; a small independent model is not supported. |
| EAGLE3 | `--eagle3`, `draft-eagle3` | Missing | n/a | |
| DFlash / DSpark | `--dflash`, `draft-dflash`, `draft-dspark` | Missing | `INFERENCE_PLAN.md:228` | Muse's DFlash noted as unsupported. |
| n-gram variants | `--spec-type ngram-simple/map-k/map-k4v/mod/cache` | Missing | n/a | No draft-free lookup decoding. |
| Lookup cache files | `-lcs`, `-lcd` | Missing | n/a | |
| Draft min / p-min / p-split | `--draft-min`, `--spec-draft-p-min`, `--spec-draft-p-split` | Missing | `engine.jl:368` | Fixed proposal count per cycle; no confidence threshold or tree. |
| Draft max | `--draft-max` | Has | `server.jl:449`, `router.jl:291` | |
| Disable drafting per model | n/a | Has | `router.jl:323` | `draft = false` in the override file. |
| Draft KV types / offload | `-ctkd`, `-ngld`, `-cmoed` | Missing | n/a | |

## Positional encoding

| Feature | llama.cpp flag/field | AnviLLM status | Evidence | Notes |
|:--|:--|:--|:--|:--|
| RoPE base from GGUF | `--rope-freq-base` | Partial | `src/recipes/qwen35.jl:49`, `src/recipes/gemma4.jl:27` | Read from GGUF metadata per recipe; no override. |
| RoPE scaling linear / YaRN | `--rope-scaling`, `--rope-scale`, `--rope-freq-scale`, `--yarn-*` | Missing | `src/ops.jl:540-572` | `rope_neox!` takes a base and per-dimension `factors` (gemma4 `rope_freqs`); no YaRN ramp, attention factor or linear scale; no flag. Contexts beyond the trained length are not extended. |
| Group attention (self-extend) | `-gan`, `-gaw` | Missing | n/a | |
| Context beyond trained length | `--ctx` > `n_ctx_train` | Partial | `docs/src/server.md:134` | Router caps context at the trained length; single-model `--ctx` is limited only by memory, with no scaling applied. |

## Models, LoRA, embeddings, multimodal

| Feature | llama.cpp flag/field | AnviLLM status | Evidence | Notes |
|:--|:--|:--|:--|:--|
| LoRA adapters | `--lora`, `--lora-scaled`, `/lora-adapters` | Missing | `INFERENCE_PLAN.md:206-222` | No loader or route; the backlog covers training and loading adapters. |
| Control vectors | `--control-vector*` | Missing | n/a | |
| Embeddings | `--embedding`, `/embedding`, `/v1/embeddings` | Missing | `server.jl:249-282` | No route; embedding models are not loaded. |
| Rerank | `--rerank`, `/reranking` | Missing | same | |
| Pooling | `--pooling` | Missing | n/a | |
| Multimodal projector | `-mm/--mmproj`, `image_url` content | Missing | `router.jl:240-248`, `server.jl:141`, `INFERENCE_PLAN.md:442` | Projector files are skipped; `/props` reports `vision: false`; out of scope in the plan. |
| Audio / video input | `--audio`, `--video` | Missing | `server.jl:141` | |
| Infill (FIM) | `/infill` | Missing | `server.jl:249-282` | |
| Raw completions | `/completion`, `/v1/completions` | Missing | same | Chat endpoints only. |
| Responses API | `/v1/responses` | Missing | same | |
| Model alias | `-a/--alias` | Has | `server.jl:449`, `router.jl:291` | |
| Multiple models, autoload | `--models-dir`, `--models-max`, `--models-autoload` | Partial | `server.jl:480`, `docs/src/server.md:176-190` | `--models-dir` with load on first request and unload; one model loaded at a time (`max_instances` 1). No `--models-preset`, `--models-max`, `POST/DELETE /models`. |
| Model from URL / HF | `-hf`, `-mu` | Missing | `server.jl:449` | Local GGUF path only. |
| Weight formats | GGUF quant types | Has | `INFERENCE_PLAN.md:229-238` | All 25 ggml weight types; `src/quant/`. |
| Architectures | n/a | Partial | `src/recipes/` | gemma4, qwen35, qwen35moe, muse-glimmer only. |
| GPU layers / split / devices | `-ngl`, `-sm`, `-ts`, `-dev` | Missing | `INFERENCE_PLAN.md:196` | All weights on one device; refuses a file that does not fit. |
| CPU MoE offload | `--cpu-moe`, `--n-cpu-moe` | Missing | `INFERENCE_PLAN.md:198-206` | Listed in the backlog. |
| mmap / mlock / direct IO | `--mmap`, `--mlock`, `-dio` | Missing | n/a | Weights are read and uploaded. |
| Override KV metadata | `--override-kv` | Missing | n/a | |
| Override tensor placement | `-ot` | Missing | n/a | |

## Server endpoints and operations

| Feature | llama.cpp flag/field | AnviLLM status | Evidence | Notes |
|:--|:--|:--|:--|:--|
| Health | `GET /health` | Has | `server.jl:249` | Returns `{"status":"ok"}` without auth; no loading state (503). |
| Models list | `GET /v1/models` | Has | `server.jl:262`, `server.jl:156` | |
| Props | `GET /props` | Partial | `server.jl:135-160` | Read-only; `POST /props` missing. The generation settings are the model's real sampling defaults under llama.cpp's names (`typical_p`, `repeat_last_n`, `dry_*`, `mirostat*`, `min_keep`, ...); `adaptive_target`/`adaptive_decay` are reported at their disabled values because the sampler is missing, and `dry_sequence_breakers` is an addition. |
| Chat completions | `POST /v1/chat/completions` | Partial | `server.jl:38`, `api.jl:53-88` | See the sampling and constrained-output tables for unread fields. |
| Anthropic messages | `POST /v1/messages` | Has | `server.jl:59`, `api.jl:100-170` | |
| Token counting | `/v1/messages/count_tokens`, `/v1/*/input_tokens` | Has | `tokens.jl`, `server.jl:287`, `engine.jl:225-236` | Counts the tokens `prompt_ids` gives, which generation also uses. Chat, Anthropic and Responses forms; `previous_response_id` and `input_file` are 400. Router mode picks the model by `model` and honors `autoload`. Messages render with the content format the template's probe decides (see the typed message content row). |
| Tokenize / detokenize | `/tokenize`, `/detokenize` | Has | `tokens.jl` | `content` (string or array), `add_special`, `parse_special`, `with_pieces`; ids and pieces equal llama.cpp's on qwen35 and gemma4 (`test/tokens/expected`). A wrongly typed field is a 400, where llama.cpp ignores it. Answered in the handler, not queued behind a generation, in single-model mode and in router mode for the loaded model (a model that must be loaded first queues on the worker). |
| Slots | `GET /slots` | Missing | `server.jl:142` | `/props` reports `endpoint_slots: false`. |
| Metrics | `--metrics`, `GET /metrics` | Missing | `server.jl:144` | `endpoint_metrics: false`. |
| Streaming | `stream: true` | Has | `server.jl:38-58`, `api.jl:259-290` | SSE for both APIs; `stream_options.include_usage` honored (`api.jl:86`). |
| Timings in responses | `timings` object | Missing | `api.jl:236` | Only `usage` token counts; no `prompt_per_second`, `cache_n`. |
| Real-time control | `/v1/chat/completions/control` | Missing | n/a | Client disconnect cancels the job (`server.jl:290`). |
| API key | `--api-key`, `--api-key-file` | Has | `server.jl:91-95` | `x-api-key` or bearer; one key only. |
| TLS | `--ssl-cert-file`, `--ssl-key-file` | Has | `server.jl:449` | |
| Host / port | `--host`, `--port` | Has | `server.jl:449` | Default 127.0.0.1:8080. |
| Web UI | `--ui`, `--path` | Partial | `server.jl:194-222`, `INFERENCE_PLAN.md:192-196` | Serves a llama.cpp UI build from a directory; stop-reasoning, `/slots` and timing displays unsupported. |
| CORS options | `--cors-*` | Missing | `server.jl:268` | No CORS headers found in the server code. |
| API prefix | `--api-prefix` | Missing | n/a | |
| Request timeout | `-to` | Partial | `worker.jl:59`, `server.jl:449` | `--watchdog S` exits the process on a stall (default 300 s); it is not a per-request timeout. |
| Threads for HTTP | `--threads-http` | Missing | n/a | Julia tasks. |
| MCP / server tools | `--tools`, `--mcp-servers-*`, `-ag` | Missing | `server.jl:268` | `/tools` answers 403 `feature_disabled`. |
| Verbose logging, log file | `-v`, `--log-file` | Missing | n/a | Uses Julia logging to stderr. |

## Gaps ranked by impact for a single-GPU interactive/agent server

1. Quantized KV cache (q8_0, q4_0, ...; `-ctk/-ctv`): context capacity. The cache is Float16 only and not even selectable from the server, so long agent contexts cost twice the memory q8_0 would; on a 32 GB card this directly limits usable context or the model size.
2. Context shift / overflow handling: agents hit the limit. Implemented as llama.cpp has it, which means it works for no production configuration: llama.cpp disables it for qwen35 and qwen35moe and for gemma4 and muse-glimmer at contexts above their window, and so does this server (an error at startup). Shifting those would go beyond llama.cpp (a sliding-window ring cannot shift; a recurrent state summarizes the discarded tokens).
3. Grammar, `json_schema` and `response_format`: accuracy and API compatibility. Clients that request JSON mode or schema-constrained tool arguments get unconstrained text with no error, which makes malformed tool-call arguments possible.
2. Context shift / overflow handling: agents hit the limit. At a full context the reply stops with `length` and a prompt of `ctx` tokens or more is a 400, so a long coding session ends instead of discarding old turns.
3. Grammar-constrained tool calls: done for Qwen, Gemma 4 and Muse Glimmer (see the tool_choice row); other template families have no tool grammar.
4. Parallel slots (`-np`) and continuous batching: speed under concurrency. One request at a time means an agent plus a title generator, or two clients, serialize; prefix reuse covers only one conversation at a time.
5. `--cache-reuse` (KV shifting) and multiple cached prompts: speed. Only an exact prefix is reused (four snapshots), so an agent that edits an earlier message or alternates between two conversations re-prefills.
6. (Done) `logprobs`/`top_logprobs`/`n_probs`, `post_sampling_probs`: API compatibility for evaluation harnesses and clients that read token probabilities.
7. (Done) `/tokenize`, `/detokenize`, token counting: clients such as pi and opencode use token counts to budget context.
8. Tool-call parser coverage: API compatibility. Only Qwen, Gemma and Muse formats are parsed and constrained.
9. Sampler gaps: closed except `n` (several completions), adaptive-p, `infill`.
10. RoPE scaling (YaRN, linear): context capacity. Contexts past the trained length cannot be used at all with quality, and there is no flag.
11. `/metrics`, `/slots`, `timings` in responses, `POST /props`: operations. Needed for monitoring and for UI features (timing display, slot status).
12. Separate draft model, n-gram and lookup speculative decoding, draft thresholds: speed. Only the model's own MTP head is used; models without one (gemma4, muse) cannot be accelerated, and repetitive agent output gets no draft-free speedup.
13. `--reasoning-budget`, `--reasoning-format none/deepseek-legacy`, server-level `--chat-template`, `--chat-template-kwargs`: accuracy and API compatibility. Runaway thinking cannot be capped, and a bad GGUF template cannot be replaced.
14. Command-line sampling defaults (`--temp`, `--top-k`, ...) and `--cors-*`, `--api-prefix`: API compatibility. Defaults can only be set per model in a TOML file, and browser clients on another origin need CORS headers.
15. Embeddings, rerank, `/completion`, `/v1/completions`, `/infill`, `/v1/responses`: API compatibility. Editors that use FIM or OpenAI completions, and RAG pipelines, cannot use the server.
16. LoRA adapters (`--lora`, `/lora-adapters`): flexibility. Needed to serve fine-tuned variants without a merged GGUF per adapter.
17. Multimodal (`--mmproj`): capability. Image input is unavailable for any model.
18. Prompt prefill without generation (`n_predict: 0`), slot save/restore, `--sleep-idle-seconds`, `--n-cpu-moe`, `-ngl`/split: operations and capacity for larger MoE models.
