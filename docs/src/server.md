# Server

`AnviLLMServer`, in the `AnviLLMServer/` directory of the repository, serves one GGUF model,
or every model in a directory one at a time ([router mode](#router-mode)), over an
OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`) and an
Anthropic-compatible one (`/v1/messages`), both with and without streaming. It installs as
the Pkg app `anvillm`:

```julia
pkg> app develop /path/to/AnviLLM.jl/AnviLLMServer
```

```sh
anvillm serve model.gguf --port 8080 --ctx 32768
```

The environment variable `ANVILLM_DEVICE` chooses the device: `amdgpu` (the default), `cuda` or `metal`. The device
package (AMDGPU.jl, CUDA.jl or Metal.jl) is a weak dependency of `AnviLLMServer`: the server loads it at startup, and
it is loadable only in an environment where it is a real dependency. The `anvillm` app shim restricts the load path to
the server's own project, where it is not, so a deployment runs the server from its own environment. `[sources]` entries
of a developed package do not apply, so the environment develops `AnviLLMServer`, `AnviLLM` and `GGUFForge` from their
checkouts and adds the device package from the registry:

```julia
using Pkg
Pkg.activate("/path/to/env")
Pkg.develop([PackageSpec(path = "/path/to/GGUFForge.jl"), PackageSpec(path = "/path/to/AnviLLM.jl"), PackageSpec(path = "/path/to/AnviLLM.jl/AnviLLMServer")])
Pkg.add("CUDA")  # or "AMDGPU", or "Metal"
```

```sh
ANVILLM_DEVICE=cuda julia --project=/path/to/env -m AnviLLMServer serve model.gguf --port 8080
```

The server stops at startup, naming the variable and its value, when the value is none of the three, when its package
cannot be loaded, or when the package's extension does not set the device.

`anvillm --help` lists the options: `--host`, `--port`, `--ctx`, `--chunk`, `--draft`, `--draft-max` (see below), `--alias` (the
model name in the API, by default the file name without `.gguf`), `--api-key` (then
required as a bearer token or `x-api-key` header) or `--api-key-file` (the key read from a
file, without its trailing newline; not together with `--api-key`), and `--ssl-cert` and
`--ssl-key` (PEM certificate chain and private key; give both or neither) to serve HTTPS,
`--watchdog` (see [below](#requests-clients-that-leave-and-the-watchdog)), `--grammar`, `--grammar-file`,
`-j`/`--json-schema` and `-jf`/`--json-schema-file` (see [Constrained output](#constrained-output)), and `--cache-type-k`
and `--cache-type-v` (the key and value cache types, by llama.cpp's names; `f16`, the default,
or `f32`, the same for both), and `--context-shift` and `--keep` (see [Context shift](#context-shift)), and `--expert-cache-mib` (see
[Expert offload](#expert-offload)), `--expert-static-mib`, `--expert-host-mib`, `--expert-calibration` and `--host-budget-mib` (see [Expert tiers](#expert-tiers)), and the RoPE options (see [RoPE scaling](#rope-scaling)), and `--loops`, `--loops-max` and `--loop-kv` (see [Looped models](#looped-models-dory2)),
and `--override-kv KEY=TYPE:VALUE,...` (see [Metadata overrides](#metadata-overrides)).
`~/.julia/bin` must be on `PATH`. A `--ctx` whose states, with the margin of the
[router's contexts](#router-mode), do not fit in the device memory left after the weights
stops the load with an error.

## Metadata overrides

`--override-kv KEY=TYPE:VALUE,...` replaces or adds entries of the model file's metadata before anything reads them,
as llama.cpp's option of that name does: `TYPE` is `int`, `float`, `bool` (`true` or `false`) or `str`, items are
separated by commas (an item in `"..."` may hold commas, and `""` in it is one `"`), and the option may be given more
than once; of several overrides of one key the first applies. Each override applied is logged when the model loads.
A draft head in the model file sees the overrides; a draft in another file does not. For example, a file whose
`tokenizer.ggml.pre` names a pre-tokenizer AnviLLM does not have can name an equivalent one it has:
`--override-kv tokenizer.ggml.pre=str:inkling2`.

An override must keep the kind of the value the file holds (an `int` for an integer of any width, a `float` for a
floating-point value, a `bool`, a `str`), and an array cannot be overridden. llama.cpp warns about such an override
and keeps the file's value; AnviLLM refuses it with an error that names the key and both types. With
`--models-dir`, the override file's `override_kv` key holds the list instead.

## Context shift

When a reply fills the context, the server ends it with `finish_reason` `length` and, with
`--context-shift`, discards old tokens and continues. Both follow llama.cpp v1.0.0's server
(`tools/server/server-context.cpp`). A prompt of `ctx` tokens or more is refused with HTTP 400,
`exceed_context_size_error`, `n_prompt_tokens` and `n_ctx`, with or without the shift:
llama.cpp truncates no prompt.

Without the shift a reply ends after `ctx - n` tokens for an `n`-token prompt: the state then
holds `ctx - 1` tokens, as llama.cpp's does. With it, at that point the server keeps the first
`n_keep` tokens, discards the `n_discard` tokens after them and moves the rest down. `n_keep` is
`--keep` (default 0) or the request's `n_keep` field in `/v1/chat/completions` and
`/v1/messages`; `-1` keeps the whole prompt, and the BOS token the tokenizer adds is kept in
addition. `n_discard` is the request's field, or half of the tokens after the kept ones when it is
absent or 0; it never discards the last of them. `n_keep` is capped at `ctx - 4`. A reply can
shift again and again. `n_keep` and `n_discard` do nothing without `--context-shift`, as in
llama.cpp. The tokens the state holds afterwards are the shifted sequence, so the next request
reuses a prefix of it, as in llama.cpp.

A shift moves the cached values and rotates each moved key back by the number of discarded
positions. The moved tokens' keys and values were computed with the discarded ones in context,
so the reply continues from the shifted state, not from a fresh run over the shortened
conversation; the two are equal only for a one-layer model (up to rounding: 1e-6 relative in
logits with an `f32` cache, `AnviLLM.shift_context!`). A key in a quantized cache is dequantized,
rotated and quantized again, as ggml does.

llama.cpp turns the shift off, with a warning, for a model whose cache cannot shift. This server
refuses `--context-shift` for it, with an error at startup:

- `qwen35` and `qwen35moe`: multi-section RoPE, which is why llama.cpp refuses them; their recurrent
  layers' state also summarizes the discarded tokens, which no shift can remove.
- `gemma4` and `muse-glimmer` unless every sliding-window layer keeps all positions of the
  context, which is the case only for a `--ctx` of at most the window plus `--chunk` minus one
  (llama.cpp requires its window cache to be as large as the full one; it pads both to multiples of
  256 and sizes the window cache by `n_swa` plus its micro-batch, so it accepts a somewhat larger
  context than this ring does).
- a draft head (`--draft`), which exists only for the models above.

The saved snapshots of prefixes longer than the kept tokens are dropped at a shift.

## RoPE scaling

`--rope-scaling {none,linear,yarn}`, `--rope-scale N` (frequency scale `1/N`), `--rope-freq-base`,
`--rope-freq-scale`, `--yarn-orig-ctx`, `--yarn-ext-factor`, `--yarn-attn-factor`, `--yarn-beta-slow` and
`--yarn-beta-fast` scale the rotary embedding as llama.cpp's options of the same names do, over the file's own
`{arch}.rope.scaling.type`, `.factor` (or `rope.scale_linear`), `.original_context_length` and `.attn_factor`
keys; an option replaces the file's value, the last of `--rope-scale` and `--rope-freq-scale` wins, and
llama.cpp's "unset" values (0 for the frequency base, scale and original context, a negative number for the
others) leave the file's value. A number must be the whole text and finite (llama.cpp reads the front of the text and accepts infinities).
With `--models-dir` the options apply to every model; an override file's `rope_scaling`, `rope_scale`,
`rope_freq_base`, `rope_freq_scale`, `yarn_orig_ctx`, `yarn_ext_factor`, `yarn_attn_factor`, `yarn_beta_slow` and
`yarn_beta_fast` replace them for one model.

Each layer's frequencies are divided by the scale (`linear`), or, with `yarn`, mixed between the scaled and the
unscaled ones by llama.cpp's ramp over the correction dimensions set by `--yarn-orig-ctx` and the two betas, and
the rotated values of the queries and keys are multiplied by `1 + 0.1 ln N` (ggml's attention factor, which
llama.cpp lets the YaRN scale set: `--yarn-attn-factor` has no effect then, as there). Sliding-window
layers (gemma-4, muse-glimmer) keep their own base and are not scaled, as in llama.cpp; its `--rope-freq-base`
changes only the others. Multi-section RoPE (qwen35) takes the same scaling. A context shift rotates keys with
the scaled frequencies and multiplies them by the attention factor again, as ggml's K-shift does.

A `--ctx` above the model's training context is capped to it with a warning, as llama-server caps its slots;
with YaRN and a scale other than the file's the training context is `--yarn-orig-ctx` divided by the scale, so
`--rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144` allows 1048576 positions.

## Looped models (dory2)

A `dory2` model (NVIDIA Nemotron-Labs Dory2.0) runs a block of its layers several times, its loop count `k`, between an
input block and an output block. Three options set the loop, with the same keys (`loops`, `loops_max`, `loop_kv`) in a
model's override file under `--models-dir`; they are refused for other architectures:

- `--loops N`: the count of a request that names none. The default is the file's `dory2.num_loops`.
- `--loops-max N`: the largest count a request may name. The state and the loop constants are sized for it, and every
  smaller count runs on views of the same state. The default is `--loops`; the most is the file's
  `dory2.loop_conditioning.max_loops`.
- `--loop-kv per_loop|last_loop`: the attention layers of the loop keep a cache for each pass (`per_loop`) or one cache that
  every pass overwrites (`last_loop`). The default is the file's `dory2.recurrent_kv_cache_mode`.

A request sets its count with `num_loops`, or with `vllm_xargs.num_loops` as the model card's clients send it. A count
outside `1:loops-max`, one that is not an integer (`true` and `2.0` included), or two fields that differ is refused with
HTTP 400 naming the range. Either field for a model of another architecture is refused with HTTP 400 saying that it
applies to dory2 models, and a `vllm_xargs` that is not an object with HTTP 400. Replies report the count as
`usage.num_loops`, in both APIs and in a stream's usage.

The state holds the tokens of one count. A request with another count runs its whole prompt; snapshots, checkpoints and
cached prompts serve only requests of the count they were made with.

Under `last_loop` a request's result depends only on its own tokens and `--chunk`. Each prompt chunk writes its keys in
one pass and overwrites them in the next, so a query of an earlier pass sees later-pass keys of earlier chunks: the
result depends on where chunks start, as llama.cpp's depends on its micro-batch. The server therefore runs every prompt
from its start, in chunks of the state's chunk size (`--chunk`, capped on a backend without chunk matrix products),
and reuses no earlier prefix (held tokens, snapshots, checkpoints or cached prompts). It keeps no snapshots, context
checkpoints or prompt cache, whatever `--ctx-checkpoints` and `--cache-ram` say. For the same reason it
refuses speculative decoding: `--spec-type` or `--draft` with `--loop-kv last_loop` stops `serve` at startup with
"speculative decoding needs --loop-kv per_loop for dory2". Under `--models-dir`, a model whose override file combines
them is logged at startup as not usable, with that message, and every request for it fails with it. `per_loop` does not
depend on the chunks beyond rounding and keeps snapshots, checkpoints and cached prompts. A dory2 file has no draft head, so `--draft` is refused in either mode; n-gram lookup
(`--spec-type ngram-*`) works with `per_loop`, with one speculator for each count up to `--loops-max`.
`--spec-type draft-loop` (with `per_loop` and `--loops-max` of at least 2) drafts `--draft-max` tokens per step
(default 2) with the model itself at one loop, for every request of more than one loop; a request of one loop
drafts from the lookup only. In an override file, `spec_type = "draft-loop"` with `draft_max`. A dory2 model
cannot use `--context-shift`: its delta product layers' state summarizes the discarded tokens.

The state for `--loops-max` = `K` holds, with `I`, `R` and `O` the attention layers of the input block, the loop and the
output block, and `i`, `r` and `o` their delta product layers:

| | `per_loop` | `last_loop` |
|---|---|---|
| attention caches | `I + K·R + O` | `I + R + O` |
| delta product states | `i + K·r + o` | `i + K·r + o` |

An attention cache takes `2 · head_count_kv · key_length` values per position in the `--cache-type-k`/`-v` formats. A
delta product state is `(conv_kernel − 1) · channels + state_size · inner_size` `Float32`
values (the `ssm.*` keys), with `channels = (householder_count + 1) · group_count · state_size + householder_count ·
inner_size`, kept in the state, in each snapshot and checkpoint (`per_loop` only) and, when drafting, in each of the `--draft-max` + 1 slots of its
trail. For Dory2.0-4B (`I, R, O` = 2, 3, 1; `i, r, o` = 6, 11, 6) an `f16` cache takes 4096 bytes per position and a delta product state 921600 bytes, so `per_loop` at `K` = 4 has 15 caches
(60 KiB per position) and `last_loop` 6 (24 KiB per position), with 56 delta product states either way. The device also
holds the loop constants of every count up to `K`, computed at load from the conditioning weights, which stay in host
memory.

## Expert offload

With `--expert-cache-mib N`, the experts of a mixture-of-experts model (architectures `qwen35moe`, `gemma4` and `nemochonk`: Ornith-1.5-35B-A3B,
gemma-4-26B-A4B, Mistral 5 Nano) stay in host memory, in the mapped model file, and the device holds `N` MiB of expert slots that fill as
tokens choose experts (`AnviLLM.load_model`'s `expert_cache_mib`). The weights that are not experts, the states and
the context stay on the device, and replies are those of the same model with every expert on the device. Julia needs at
least 2 threads (`JULIA_NUM_THREADS=2`): the experts upload on a second one. Without the option all experts are on the device.

```sh
JULIA_NUM_THREADS=2 anvillm serve Ornith-1.5-35B-Q4_K_M.gguf --expert-cache-mib 6000
```

`N` has no automatic value: the cache trades device memory against context and speed, and the server does not
know which the caller wants. The cache is shared among the layers in proportion to their number, per group of layers whose experts have the same size, and each
group needs at least `E + 8` slots (`E` the number of experts); a smaller cache stops the load with an error that names the sizes. The weights then count
`N` MiB instead of the experts' bytes, in the load check and in the [router's contexts](#router-mode); a `--ctx` that does
not fit beside the cache stops the load as without it. A draft head's own experts stay on the device.

The expert tensors are read into memory when the model loads and registered with the driver for device copies, so they take
host memory for as long as the model is loaded (18.2 GiB for Ornith-1.5-35B-A3B), and a load from a cold file takes as long as reading it from disk.

llama.cpp's `--cpu-moe` and `--n-cpu-moe N` keep the experts of all or of the first `N` layers on the CPU and run them
there; this server runs every expert on the device, so it does not accept those flags (it stops with an error that
names `--expert-cache-mib`). llama.cpp has no option for a cache of experts on the device.

A model that was loaded with offload is unmapped when it is closed (a router switching models, or the server
stopping): the file's mapping is registered for device copies, and a second mapping of the same file cannot be
registered while an earlier one exists.

### Expert tiers

With `--expert-cache-mib`, three more options split the experts of a model between memory tiers (`AnviLLM.load_model`'s `expert_static_mib`, `expert_host_mib` and `expert_calibration`):

- `--expert-calibration PATH`: a file `AnviLLM.write_calibration` wrote for this model, with how often each expert was chosen. The experts that rank highest per byte fill the tiers in order.
- `--expert-static-mib N`: `N` MiB of device slots hold the highest ranked experts for good (default 0; it needs `--expert-host-mib` or `--expert-calibration`). They count in the model's device weights, in the load check and in the [router's contexts](#router-mode), beside the `--expert-cache-mib` slots.
- `--expert-host-mib N`: the next `N` MiB of experts live in pinned host memory, read from the file once at load (default 0). The experts that fit neither tier are read from the file when a token chooses them.

The tiers need `--expert-cache-mib`, at least 2 Julia threads (`JULIA_NUM_THREADS=2`: the disk tier reads on a second one, as the upload does) and Linux; the store is not available elsewhere. With `--models-dir`, set `expert_static_mib`, `expert_host_mib` and `expert_calibration` in the model's `.anvillm.toml` file (the calibration path is relative to that file).

For a nemochonk model (Mistral 5 Nano) drafting with the head in its own file, the head's experts are one more layer of the store, ranked by the calibration's head counts (recorded with the same `--draft-max`), and the head's tensors, state, speculator buffers and trail come out of `--expert-static-mib` (with 0, they are on top of the tiers). With `--expert-cache-mib`, a draft head in another file is refused before the model loads.

The host tier and the prompt cache (`--cache-ram`, up to 7.7 GiB of host memory when full) share the process's host memory. `--host-budget-mib N` (default 16384) bounds `--expert-host-mib` plus `--cache-ram` plus the disk tier's page cache, all in MiB: the experts beyond the static and host tiers are read from the file when a miss needs them, and the pages of the most recently read `--expert-disk-cache-mib` MiB of them (default 2048; `expert_disk_cache_mib` in the toml file) stay in the page cache, so the check counts that or the disk tier's size, whichever is smaller. The server stops at start, naming the sizes and the budget, when a single model's total exceeds it, and a router lists a model whose total exceeds it with that message as its error and does not load it. The check applies to every model, with or without a host tier. A `--cache-ram` of -1 (no limit) is refused the same way, with a message that asks for a finite `--cache-ram` (`cache_ram_mib` in the toml file).

## Host memory

On Linux with glibc the `anvillm` command fixes malloc's mmap threshold at 128 KiB, glibc's
starting value, for the whole process: a freed host buffer of that size or more, such as the
arrays of a prompt that left the prompt cache, then goes back to the system instead of
staying in the heap. `MALLOC_MMAP_THRESHOLD_` in the environment takes precedence: the
command then sets nothing. A program that calls `serve` or builds an `Engine` itself keeps
glibc's adaptive threshold, and more resident memory with it (0.8 GiB more with a 1 GiB
prompt cache in one measurement); it can set that variable, or call
`AnviLLMServer.fix_mmap_threshold!()` before loading a model. When a prompt leaves the prompt
cache, evicted or restored, the engine runs a full garbage collection before the request's
prompt, which frees the prompt's host copy at once and takes 0.1 to 0.2 s.

## Constrained output

A request can constrain its reply to a grammar, as in llama-server's chat endpoint:

- `grammar`: a GBNF grammar (llama.cpp's `grammars/` directory has examples), applied from
  the first generated token;
- `json_schema`: a JSON schema, converted to GBNF as llama.cpp converts it (the same keywords
  and rule names; keywords it ignores are ignored, a schema it rejects is a 400);
- `response_format`: `{"type": "json_object"}` (any JSON object, or `schema` when it carries
  one), `{"type": "json_schema", "json_schema": {"schema": ...}}` and `{"type": "json_schema",
  "schema": ...}`; `{"type": "text"}` constrains nothing.

`grammar` with `json_schema` or `response_format` is a 400, as is `grammar` with `tools`
(unless `tool_choice` is `none`). A reply constrained by a schema is not parsed for tool
calls. For a model that reasons, a schema's grammar lets the reply start with the reasoning
(free text up to the closing tag, or the rest of the reasoning the template opened), then the
JSON, optionally in a `` ```json `` fence, so that the reasoning stays in `reasoning_content`
and the JSON is the `content`. A `grammar` is applied as written, from the first token after
the template's generation prompt: with thinking on, that is inside the reasoning, so a model
that reasons needs `chat_template_kwargs: {"enable_thinking": false}` or a grammar that writes
the closing tag. A grammar that does not parse, a schema that cannot be converted and an
unsupported `response_format` give a 400 with the reason, before any token is generated.

`--chat-template-kwargs '{"enable_thinking":false}'` sets variables of the chat template for every request (also in router mode); a request's own `chat_template_kwargs` replace those of the same name.

`--grammar G`, `--grammar-file F`, `-j`/`--json-schema S` and `-jf`/`--json-schema-file F` set
the constraint of requests that name none (the last of them wins). Requests with tools do
not get it.

A grammar allows a token when the token's text, as the model's tokenizer writes it, continues
some derivation, including a token that ends inside a UTF-8 character that could still be
completed to one the grammar accepts. The end-of-generation tokens are allowed exactly when
the grammar has accepted the text so far. The grammar syntax, the token syntax (`<[id]>`,
`<text>`, `!<[id]>`) and the limits (repetition counts, nesting, left recursion) are
llama.cpp's.

The device sampler is untouched for a request without a constraint. With one, a token is
drawn on the device as usual and its id read back; the host checks it against the grammar
(a few byte transitions of a lazily built automaton), and only when the grammar rejects it
are the tokens the grammar allows in that state looked up (computed once per state, cached by
state and by content), uploaded to the device as a bitset, and the token drawn again from
the logits without the others. This is llama.cpp's rejection sampling, so the draws have its
distribution. With a draft head, the head proposes freely and the target takes the tokens the grammar allows, as in
llama.cpp (`common_sampler_sample_and_accept_n` and its rejection variant, `common/sampling.cpp`): greedy
requests take the target's argmax when the grammar allows it and the argmax of the allowed tokens otherwise,
sampled ones draw from the sampler first, as it does without the head, and keep a proposal with probability `min(1, p/q)`
where `p` is the sampler's distribution with the disallowed tokens zeroed and the rest rescaled when that draw is allowed,
and the distribution of the redraw (grammar applied first) when it is not: the tokens follow the same mixture as without the head. The state kept afterwards is the whole reply's, as without a grammar.

Measured on Ornith-1.5-9B (Q4_K_M, 97 tokens/s without a constraint): a request without a
constraint decodes as fast as before (97.30 against 97.36 tokens/s, medians of interleaved runs).
With one, checking a token costs 0.2 to 0.4 µs; a rejected token costs about 90 µs once its
mask is cached (one upload of 30 KiB, a masking kernel, a second draw and its read-back), 0.9%
of a decode step, and a mask of the grammar's states takes 3 µs (a few allowed tokens) to 8 ms
(245,000 allowed tokens, as inside a JSON string) the first time the state is seen; the
vocabulary trie of the 248,320-token vocabulary takes 0.5 s the first time a constraint is used.
Decoding 160 tokens of JSON under the JSON grammar took 10.26 ms per token against 10.27 ms
without it; the schema-constrained requests, which the model had to be steered into, took 10.5
ms per token over 40 tokens, of which up to a quarter were redrawn.

## Tool choice and tool-call grammars

For a chat request with `tools`, the reply of a model whose template is read as Qwen (Qwen3.5,
Qwen3-Coder, Ornith), Gemma 4 or Muse Glimmer is constrained to the tool-call syntax of that
template, as llama-server constrains it: the grammar writes each call in the model's format
with the arguments following the tool's parameter schema (its types, enums, required and
optional properties), and the calls are parsed as before. The grammar text, its triggers and
the tokens the format keeps are llama.cpp's (`common_chat_params_init_qwen3_coder`, `_gemma4`
and `_muse_glimmer`); `test/tool_grammars` compares them with what llama.cpp's own program
makes, for tool sets of every schema keyword the format handles.

- `tool_choice: "auto"` (the default) makes the grammar lazy: the model reasons and writes
  content freely until it starts a call (a trigger: `<tool_call>` in the Qwen format,
  `<|tool_call>` in Gemma's, ` to=NAME<|message|>` for a tool in Muse's), and from there the
  grammar holds. Triggers inside the reasoning block are not seen.
- `"required"` makes the grammar hold from the first token of the reply (the template's
  generation prompt is taken into it), with at least one call.
- `"none"` gives no grammar and no call is parsed from the reply.
- The object that names a function is read as `"auto"`, as llama-server reads it; any string
  other than these three is a 400 (`Invalid tool_choice: ...`).
- `parallel_tool_calls: false` lets the grammar accept one call, and `true` several; absent,
  it is whether the chat template renders more than one call of a turn, found by probing the
  template as llama.cpp does.
- `tools` that are not an array of `{"type": "function", "function": {"name": ...}}` are a 500
  with llama-server's text (`Failed to parse tools: ...; tools = ...`), a parameter schema
  that cannot be converted a 500 or 400 with the reason, and `grammar` with tools a 400.

A lazy grammar costs the host a few byte comparisons per token while it waits and the cost of
a grammar afterwards; the free part of a request with tools and the grammar part are both decoded with the draft head.
Templates of other families have no grammar: their tool calls are not parsed either, and
`tool_choice: "required"` does not force one.

A request whose last message is the assistant's is continued, as in llama-server (`--no-prefill-assistant` turns that off): the model's turn starts with that message's reasoning and content, so the reply holds them and a stream sends only what follows. This is built for the Qwen, Gemma 4 and Muse Glimmer formats; `continue_final_message` (`true`, `"content"`, `"reasoning_content"`) names what is continued and needs `add_generation_prompt: false`.

## Requests, clients that leave, and the watchdog

One task, the worker, runs every request that uses the model or the device, one at a time
in the order they arrive: generation, model loads and unloads, and `/props?model=` in router
mode. The task that serves a request's connection writes the reply to the client as the
worker produces it, so a slow client holds up only its own connection.

A request ends early when its client goes away: when the connection closes (seen while the
prompt runs, while a reply that does not stream is generated, and between tokens) or a write
to it fails. The worker stops after the prompt chunk (`--chunk` tokens) or token it is
running, and forgets the cached prompt state. A request still waiting for the worker when its
client leaves never runs, so it does not load its model. A client that keeps its connection
open but stops reading is dropped once a write to it has waited `--watchdog` seconds.

The watchdog ends the process when the request the worker runs makes no progress, no token,
no prompt chunk and no step of a model load, for `--watchdog` seconds (default 300). It
prints the request and the worker task's stack to stderr and exits with status 1, so that
systemd restarts the service (`Restart=on-failure`). The default allows for the longest
single step seen: loading a 27B model took 36–66 s in the service's logs, including
tuning attention for its context.

The service stops on SIGTERM without waiting for clients: the connections are shut down as
the process exits, which ends writes to clients that stopped reading.

## llama.cpp web UI

`--ui DIR` serves a llama.cpp web UI build, the `dist` directory that llama.cpp's UI build
produces (`tools/ui`, built into `build-*/tools/ui/dist`), at `/`, as `llama-server` does. The
files are public; the API still needs the key, which the UI takes in its settings. Files are
read from `DIR/_gzip/` with `Content-Encoding: gzip` when the browser accepts it, else from
`DIR`; nothing outside `DIR` is served.

With one model the UI runs in its single-model mode. The server answers `GET /props` (model
alias and path, `--ctx`, the sampling defaults, the chat template, token strings,
`anvillm <version>` as the build, no image or audio input) and lists the model in
`/v1/models`. In router mode (`--models-dir`) the UI runs in its router mode: its model
selector lists every model with its status and loads the one chosen, following the load on
`/models/sse`. Chat, streaming, reasoning and tool calls from the UI's own tools work.
`/tools` and `/cors-proxy` answer 403 `this feature is disabled`, as `llama-server` does
without them, so the UI offers no server tools or MCP proxy. Not supported: image and audio
attachments, the `n_predict = 0` cache pre-fill setting, the stop-reasoning control and
timing statistics.

The prompt comes from the file's chat template. Sampling settings default to
llama-server's and can be set per request (`temperature`, `top_k`, `top_p`, `min_p`,
`seed`, the penalties and their window `repeat_last_n`, `logit_bias`, `ignore_eos`, `stop`,
`n_predict`, `max_completion_tokens`, `max_tokens`). `logit_bias` takes an object of
`token: bias` or an array of `[token, bias]` pairs, as llama-server does: a token is an id or
text, and a bias of `false` removes the token. `ignore_eos` removes every end-of-generation
token, and the model's `tokenizer.ggml.suppress_tokens` are never sampled. The token limit is the first present of
`n_predict`, `max_completion_tokens` and `max_tokens`; 0 generates one token, as in
llama-server. Requests run one at a time. Reasoning is
returned as `reasoning_content` (OpenAI) or `thinking` blocks (Anthropic), and tool calls
in the Qwen 3.5, Gemma 4 and Muse Glimmer formats as structured calls, streamed as they are
generated.

A temperature of 0 takes the largest logit after the penalties and the logit bias, as llama.cpp's
chain does, so a greedy reply with `repeat_penalty` other than 1 differs from one without. A
repeat penalty that is not finite or not above 0, and non-finite frequency or presence penalties,
are a 400 (or refuse to load a model whose defaults set them).

The samplers of llama-server's chain are read per request: `typical_p`, `top_n_sigma`,
`xtc_probability`, `xtc_threshold`, `dynatemp_range`, `dynatemp_exponent`, `dry_multiplier`,
`dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers`, `mirostat`,
`mirostat_tau`, `mirostat_eta` and `min_keep`, with llama.cpp's defaults and clamping. The default
order runs on the device; a request that uses any of these (or a `top_k` above 2048) runs the
sampler chain on the host, which costs a few percent of decode speed, and is decoded without a
draft head. `GET /props` reports the model's defaults.

`samplers` sets the order the samplers run in, an array of names (`top_k`, `top-p`, `temp`,
`typ_p`, `xtc`, ... as `llama-server` reads them) or a string of one-letter names (`k` top-k,
`y` typical, `p` top-p, `s` top-n-sigma, `m` min-p, `x` XTC, `t` temperature, `d` DRY, `e`
penalties); samplers left out do not run, and a different order runs on the host. The default
is llama.cpp's: penalties, DRY, top-n-sigma, top-k, typical, top-p, min-p, XTC, temperature. The
GGUF's `general.sampling.sequence` and an override file's `sampling.samplers` set a model's
default. `infill` and `adaptive_p` are refused.

The reply format is chosen from the chat template, and each follows `llama-server`'s parser
for the same template:

| Model | Reasoning | Tool calls |
|:--|:--|:--|
| Qwen 3.5, Qwen3-Coder, Ornith | `<think>` ... `</think>` | `<tool_call><function=NAME><parameter=KEY>VALUE` |
| Gemma 4 | `<\|channel>thought` ... `<channel\|>` | `<\|tool_call>call:NAME{key:value}` |
| Muse Glimmer | ` to=self` messages ending in `<\|eom\|>` | `<atem:function_calls><atem:invoke name="NAME">` with one `<atem:parameter name="KEY">` per argument |
| other | none: the text is the content | none |

Muse Glimmer writes a turn as `<|start|>assistant to=RECIPIENT<|message|>TEXT` messages: its
reasoning goes to `self`, its answer to `user` (up to `<|eot|>` or `<|eom|>`), and a call to the
tool's name. A reply after a call or an answer may continue with further calls after `<|eom|>`.
Generation ends at `<|eot|>` or `<|end_of_text|>`, not at `<|eom|>`, as in `llama-server`. A
reply that fits neither an answer nor a call to one of the request's tools is rejected with a
500 error, as `llama-server` does; without `tools`, or with `tool_choice: "none"`, a call is
such a reply.

`reasoning_effort` in a request (and `chat_template_kwargs.reasoning_effort`) reaches the
template as both `reasoning_effort` and `reasoning_strength`, the name the Muse Glimmer
template reads for its `Reasoning strength:` line; `"none"` turns thinking off and leaves both
unset. An explicit `chat_template_kwargs.reasoning_strength` wins. Anthropic `thinking` budgets
are not mapped to an effort, as in `llama-server`. Templates may call `strftime_now(format)`,
which formats the current local time.

## Router mode

```sh
anvillm serve --models-dir ~/models --port 8080
```

serves every model under the directory (searched recursively) through one server, with
one model on the GPU at a time. `/v1/models` lists them all; a request loads the model its
`model` field names, after the running request has finished and the loaded model has been
freed (its state, draft head, weights and tokenizer). Requests run one at a time, as with
one model. The log reports each load and unload with its time, context and the free device
memory. `--ctx`, `--alias`, `--draft`, `--draft-max`, `--spec-draft-n-min`, `--spec-draft-p-min`, `--spec-draft-p-cum`, `--spec-draft-sampling`, `--context-shift`, `--keep`, `--expert-cache-mib`, `--expert-static-mib`, `--expert-host-mib` and `--expert-calibration` apply to one model and are
rejected with `--models-dir`; the other options (`--host-budget-mib` among them) are the same, and `--cache-type-k` and
`--cache-type-v` apply to every model whose override file does not set its own.

**Which files are models.** A GGUF file is a model when it has a chat template, an
architecture AnviLLM has a recipe for, and block 0's tensors. Files named `mmproj*`, or
with `general.type` `mmproj` or architecture `clip`, are projectors and are skipped. A file
whose blocks are all next-token-prediction blocks (`nextn_predict_layers` at least
`block_count`, as gemma4-assistant files), or that lacks block 0 (only the prediction
block, as `mtp-Qwen3.8-27B-pi-Q8_0.gguf`), is a draft file, never listed. Skipped files are
logged with the reason. A model's id is its file name without `.gguf`; two models with the
same name stop the server at startup.

**Drafting.** Architectures with a draft head recipe (qwen35, qwen35moe) decode with the
model's own next-token-prediction block when its file has one (Ornith, the DavidAU and
Swift MTP files), else with a draft file in the directory that matches it: same
architecture, number of main layers, embedding width and vocabulary, and either the same
`general.name` or the model's name with `mtp-` in front, quantization tags aside
(`mtp/mtp-Qwen3.8-27B-pi-Q8_0.gguf` for `Qwen3.8-27B-pi-Q4_K_M.gguf`). When two draft files
match, neither is used. Proposals per step: 3 for qwen35, 1 for qwen35moe (the fastest
measured, see [speculative decoding](#speculative-decoding)). For nemochonk models (Mistral 5 Nano)
the default in router mode is no drafting; `draft_max = 1` in the override file turns their own head on, as `serve` does by default.

**Context.** Each model gets the largest context, a multiple of 4096 up to its trained
`context_length`, that fits in the free device memory once its weights and draft head are
loaded. The state's size is computed from the file's metadata: per position, the keys and
values of every full-attention layer (`Float16`, the model's and the draft head's) and the
attention scores scratch, and for nemochonk the indexer keys and the indexer's scores of every position; fixed, the sliding-window rings (`window + chunk - 1` positions),
the recurrent states times the copies the engine keeps (the state, 4 snapshots, a trail of
proposals + 1 with a draft head), the prompt-chunk buffers and the logits, and for nemochonk 64 MiB per state (the model's and the draft head's) for the indexer's prompt-chunk scores. 3 GiB are kept
free beyond that: 1 GiB for what a served model takes beyond its computed states (workspace
and pool overhead, measured at 0.12–0.81 GiB) and 2 GiB left unused, so that a model's peak
stays 2 GiB below the device's memory. The weights are loaded for a context estimated before
loading, from the files' tensor bytes plus 1 GiB (they took 0.1–0.6 GiB more on the device
than in the files). A draft head in the model's own file shares the model's embedding and
output matrices. Measured on the R9700 (31.86 GiB; 31.51 GiB free before loading, needle
requests of 32K and 105K–189K tokens, `bench/remeasure/fit_probe.jl`):

| Model | Drafting | Context chosen | Free after the weights | Measured at | States, computed | States and workspace, measured | Peak in use |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Qwen3.8-27B fine-tunes (FCFusion, Brilliance) | 3, own block | 131072 | 14.18 GiB | 131072 | 11.00 GiB | 11.81 GiB | 29.49 GiB |
| Qwen3.8-27B-pi | 3, `mtp-` file | 114688 | 13.05 GiB | 131072 | 11.00 GiB | 11.38 GiB | 30.19 GiB |
| Ornith-1.5-35B-A3B | 1, own block | 262144 (trained) | 10.72 GiB | 262144 | 7.07 GiB | 7.19 GiB | 28.33 GiB |
| Muse Glimmer 30B | none | 131072 (trained) | 15.61 GiB | 131072 | 2.62 GiB | 2.93 GiB | 19.18 GiB |

"Peak in use" is the device's at the measured context, the 0.35 GiB other processes held
included. Device memory that is over-subscribed does not fail an allocation: buffers are
evicted to host memory and every step slows to a crawl, which is why the margin is kept.
After a model is freed, 0.3–0.8 GiB stays in use by the
process (0.35 GiB after Qwen3.5-4B and Ornith-1.5-9B; 0.65–0.8 GiB after Qwen3.8-27B-pi,
Ornith-1.5-35B-A3B and Muse Glimmer 30B in turn). It did not grow over further switches, but
the next model does not get it: its context is computed from the memory left (Qwen3.8-27B-pi
loaded after the other two got one 8192 positions smaller than in a fresh process).

Switching through `/v1/chat/completions` over `ornith15/models` (R9700, files read from disk):
the first request to Qwen3.8-27B-pi took 105 s (66 s loading), then Ornith-1.5-35B-A3B 108 s
(79 s), Muse Glimmer 30B 68 s (53 s) and Qwen3.8-27B-pi again 58 s (53 s); the rest of each
first request is compilation for a model kind the process had not run yet. Unloading took
0.2–1.1 s, and a second request to the loaded model 0.6–1.9 s.

**Override files.** A file `NAME.anvillm.toml` beside `NAME.gguf` sets, all optional:
`alias` (the model's id in the API; the file name still selects it), `ctx`, `draft` (a GGUF
file, relative to the override file, or `false` for no drafting), `draft_max`, `draft_vocab`
(a file of 0-based token ids, one per line, relative to the override file: the draft head then
scores and proposes only those tokens; see [Speculative decoding](speculative.md)),
`cache_type_k` and `cache_type_v` (as `--cache-type-k` and `--cache-type-v`), `context_shift` and `keep`
(as `--context-shift` and `--keep`), `expert_cache_mib` (a positive integer, as `--expert-cache-mib`), `expert_static_mib` and `expert_host_mib` (integers of at least 0) and `expert_calibration` (a file, relative to the override file; it must exist), as `--expert-static-mib`, `--expert-host-mib` and `--expert-calibration`, the RoPE keys (see [RoPE scaling](#rope-scaling)), `override_kv` (a string or an array of strings, as `--override-kv`; see [Metadata overrides](#metadata-overrides)), and a
`[sampling]` table of request defaults (`temperature`, `top_k`, `top_p`, `min_p`,
`repeat_penalty`, `frequency_penalty`, `presence_penalty`, `repeat_last_n`, and the sampler fields above) that apply when a request leaves
them out. For example, `Qwen3.8-27B-pi-Q4_K_M.anvillm.toml` holding `alias = "qwenpi-27b"`
serves that model as `qwenpi-27b`. The file is read with Julia's TOML standard library. Unknown keys, values of the wrong type, and a `draft` or `draft_vocab` file that does not exist make the model
fail to load with that message. A `ctx` that does not fit is refused when the model loads.

**Endpoints.** The routes follow `llama-server`'s router (`tools/server/server-models.cpp`):

| Route | Answer |
|:--|:--|
| `GET /v1/models`, `GET /models` | every model: `id`, `aliases`, `status` (`value` `loaded`, `loading` or `unloaded`; `args` with its context and draft settings; `failed`, `exit_code` 1 and `error` after a failed load), `meta` (`n_ctx`: the loaded context, else the one it would get; `n_ctx_train`), `path`, `architecture`, `source` `preset` |
| `POST /models/load` `{"model": ID}` | `{"success": true}` at once; the model loads after the running request. 404 `model is not found`, 400 `model is already running` |
| `POST /models/unload` `{"model": ID}` | `{"success": true}`; the model is freed after the running request. 400 `model is not found`, `model is not running` |
| `GET /models/sse` | server-sent events `{"model": ID, "event": "status_change", "data": {"status": ...}}` for each load and unload (`exit_code` 0 on unload, 1 on a failed load) |
| `GET /props` | the router's: `role` `router`, `models_autoload` true, `max_instances` 1 |
| `GET /props?model=ID` | the model's own `/props`; it loads first unless `autoload=false` (then 400 `model is not loaded` if it is not) |
| `POST /v1/chat/completions`, `/v1/messages` | run on the model `model` names, loading it first unless `?autoload=false`. 400 `model name is missing from the request`, `model 'X' not found` |

`source` is `preset` because llama-server's clients (pi's llama.cpp provider among them) offer
unloaded models of that source for direct use, loading them on the first request. A load that
fails (a model that does not fit, a broken override file) answers the request that caused it
with the error and leaves no model loaded.

## Running as a service

`AnviLLMServer/deploy/anvillm.service` runs `anvillm serve --models-dir` over
`ornith15/models` on port 443 with TLS, an API key file and the llama.cpp web UI, as an
unprivileged user that holds only `CAP_NET_BIND_SERVICE`. Clients choose the model per
request ([router mode](#router-mode)). Adjust the paths and the memory limit to the machine,
then install it:

```sh
sudo cp AnviLLMServer/deploy/anvillm.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now anvillm
journalctl -u anvillm -f
```

To replace the per-model units (`anvillm-ornith`, `anvillm-muse`, and the single-model
`anvillm.service` that served Qwen3.8-27B-pi), stop and remove them first:

```sh
sudo systemctl disable --now anvillm anvillm-ornith anvillm-muse
sudo rm /etc/systemd/system/anvillm-ornith.service /etc/systemd/system/anvillm-muse.service
```

Their models now answer to their file names (`Qwen3.8-27B-pi-Q4_K_M`,
`Ornith-1.5-35B-Q4_K_M`, `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M`); clients configured with the
old aliases (`qwenpi-27b`, `ornith-35b`, `muse-30b`) need either the new names or an
override file with `alias` for each model.

The certificate must name the host clients connect to (`openssl x509 -noout -ext
subjectAltName -in server.crt`), and the key and API key files must be readable by the
service's user. Clients may send the API key with or without the `Bearer ` prefix in the
`Authorization` header, as with `llama-server`.

The unit sets `DEBUG_HIP_MEM_POOL_VMHEAP=0`. With ROCm's virtual-memory heap for
stream-ordered pools, an allocation that fails at full VRAM releases a handle that was
never created and can crash the process later, memory can read as zeros right after it is
mapped, after earlier frees (ROCm/rocm-systems#11693), and freed memory is not given back
for the next model. HIP reads the variable once, before the first HIP call. Decode speed is
the same with it.

`load_model` throws instead of uploading when the file's tensors take more than the free
device memory. `close(engine)` frees the model, the caches and the draft head.

Muse Glimmer 30B at `--ctx 131072` takes 19.0 GiB of device memory. A 94838-token prompt
through the server decoded at 30.0 tokens/s (whole reply).

## Speculative decoding

```sh
anvillm serve Qwen3.8-27B-pi-Q4_K_M.gguf --draft mtp-Qwen3.8-27B-pi-Q8_0.gguf --draft-max 2
```

`--draft` names the GGUF file that holds the model's next-token-prediction block (see
[speculative decoding](speculative.md); for Qwen3.8-27B it is a separate file) and
`--draft-max` the proposals per step (default 2, or 1 for a nemochonk model's own head, since Mistral 5 Nano decodes slower than without speculation at 2; also `--spec-draft-n-max`, and `-md`, `--spec-draft-model` and `--model-draft` for `--draft`; 3 measured faster for Qwen3.8-27B, 1 for Ornith-1.5-35B-A3B, 2 for Qwen4-35B-A3B). Every
completion then decodes with it: both APIs, streaming or not, tool calls, stop strings,
`max_tokens` and end-of-generation tokens behave as without it. The head and its cache take
device memory, part of it a trail of `--draft-max` + 1 copies of the recurrent state.

On a device without chunk matmul (`has_chunk_matmul` false: every CPU and CUDA device, and AMD GPUs other than gfx12) the state's
chunk is `min(--chunk, 16)`, or `min(--chunk, 8)` when the experts are offloaded (`--expert-cache-mib`), whatever `--chunk` asks for.
A speculator's longest draft must be below that chunk, so the default `ngram-simple` lookup (up to 48 drafts) is refused there with
an error naming the chunk; a smaller lookup (`--spec-ngram-simple-size-n`, `--spec-ngram-simple-size-m`) fits.

A `--draft` file of architecture `dflash` is a DFlash drafter (Muse Glimmer; see [speculative decoding](speculative.md)); it
needs no `--spec-type`. `--spec-type draft-dflash` or `draft-dflash2` names it as llama.cpp does, both refusing a
file that is not the DFLASH2 variant, naming the variant. `--draft-max 0` (`--spec-draft-n-max 0`, `draft_max = 0` in an override file) turns speculation off, lookups included. `--draft-max` above the drafter's `block_size - 1` is clamped with a
warning. Four options shape a drafter's block, and a draft head refuses them: `--spec-draft-n-min N` (default 0) drops a
block's drafts when fewer than N come out, `--spec-draft-p-min P` (default 0; also `--draft-p-min`) stops the block before a
token the drafter gives a probability below P, `--spec-draft-p-cum P` stops it before the token that takes
the product of the drafts' probabilities below P, and `--spec-draft-sampling greedy|probabilistic` (default `greedy`) sets
whether a block under sampling proposes its most likely tokens or draws them. `--spec-draft-p-cum` defaults to 0.2 when
`--spec-draft-p-min` is not given and to 0 when it is, so a block configured by `p_min` alone stops by `p_min` alone; both 0
keep the whole block. The 0.2 default was measured only on Muse Glimmer 1.5 with its drafter, greedy, six prompts, at 3 / 7
/ 15 drafts (71.38 / 84.44 / 91.59 tok/s); other drafters, other block sizes (the CLI's `--draft-max` default is 2) and
sampled requests were not measured. With `probabilistic` drafts, both tests use each row's largest probability, not the
probability of the token drawn, so the product is an upper bound on the drawn chain's probability. An override file sets
the same as `draft_min`, `draft_p_min`, `draft_p_cum` and `draft_sampling`.

At temperature 0 the reply is the same tokens as without `--draft`. With sampling, the tokens
are draws from the same distribution (the rejection rule of `Speculator`), but not the same
draws as without `--draft` for a given `seed`: the proposals and the checks consume the
random stream differently. A given seed does repeat its reply with `--draft`.

Prefix reuse works as without drafts. Each saved snapshot also holds the model's output at
its last position, which the head needs to continue from there; the head's own cache is
rolled back by position. A reply that ends inside a cycle (a stop string, an
end-of-generation token) leaves the state as if decoding had stopped at that token: the
recurrent state is rolled back to that position from the cycle's trail. A cycle never
proposes past `max_tokens` or the context.

Speed through the server (`bench/remeasure/server_speed.sh`; Qwen3.8-27B-pi Q4_K_M, greedy,
128 tokens, the prompt already cached, median of three, CPU pinned to six cores with the
other core complex idle; llama.cpp f280b26 Vulkan with `--spec-type draft-mtp
--spec-draft-n-max` 2 or 3 and the same two files; `DRAFTS` sets both). Whole replies are
rated by tokens over the request's time, streamed ones by the tokens after the first over
the time between the first and last chunk. The replies are the same text in every run at a
given prompt, for both servers.

| Prompt | Server | Whole, tokens/s | Streamed, tokens/s |
|---|---|---|---|
| 32 tokens | `anvillm serve` | 31.6 | 31.5 |
| 32 tokens | `anvillm serve --draft`, 2 proposals | 65.9 | 66.6 |
| 32 tokens | `anvillm serve --draft`, 3 proposals | 75.2 | 76.3 |
| 32 tokens | llama-server | 30.5 | 31.6 |
| 32 tokens | llama-server, draft-mtp, 2 proposals | 60.5 | 65.8 |
| 32 tokens | llama-server, draft-mtp, 3 proposals | 69.3 | 76.0 |
| 32159 tokens | `anvillm serve` | 28.3 | 28.4 |
| 32159 tokens | `anvillm serve --draft`, 2 proposals | 60.8 | 61.6 |
| 32159 tokens | `anvillm serve --draft`, 3 proposals | 67.1 | 68.0 |
| 32159 tokens | llama-server | 27.3 | 28.4 |
| 32159 tokens | llama-server, draft-mtp, 2 proposals | 52.2 | 59.9 |
| 32159 tokens | llama-server, draft-mtp, 3 proposals | 57.4 | 67.2 |

Three proposals are the fastest setting measured for Qwen3.8-27B-pi.

The same script with `MODEL=ornith` (the model's own block as the draft head, one proposal)
and `MODEL=muse` (no draft head). Muse's 128 tokens are all reasoning, so its streamed rate
counts every delta (reasoning and content); llama-server's draft-mtp on Ornith takes 32.4 GB
of device memory against 20.3 GB without it.

| Model | Prompt | Server | Whole, tokens/s | Streamed, tokens/s |
|---|---|---|---|---|
| Ornith-1.5-35B-A3B | 32 tokens | `anvillm serve --draft`, 1 proposal | 170.3 | 171.5 |
| Ornith-1.5-35B-A3B | 32 tokens | `anvillm serve` | 144.7 | 143.9 |
| Ornith-1.5-35B-A3B | 32 tokens | llama-server, draft-mtp, 1 proposal | 94.4 | 100.3 |
| Ornith-1.5-35B-A3B | 32 tokens | llama-server | 116.2 | 126.3 |
| Ornith-1.5-35B-A3B | 32953 tokens | `anvillm serve --draft`, 1 proposal | 145.7 | 144.7 |
| Ornith-1.5-35B-A3B | 32953 tokens | llama-server, draft-mtp, 1 proposal | 79.3 | 90.1 |
| Muse Glimmer 30B | 75 tokens | `anvillm serve` | 32.8 | 33.6 |
| Muse Glimmer 30B | 75 tokens | llama-server | 33.1 | 34.3 |
| Muse Glimmer 30B | 31472 tokens | `anvillm serve` | 31.6 | 32.3 |
| Muse Glimmer 30B | 31472 tokens | llama-server | 31.1 | 33.1 |

## opencode

A provider entry in `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "anvillm": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "AnviLLM",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "Qwen3.8-27B-pi-Q4_K_M": { "name": "Qwen 27B", "tool_call": true }
      }
    }
  },
  "model": "anvillm/Qwen3.8-27B-pi-Q4_K_M"
}
```

The model key must match the name `/v1/models` reports (`--alias`). With `--api-key`, add
`"apiKey"` to `options`. opencode sends around 18,000 tokens of instructions and tool
definitions with each request, so `--ctx` must leave room for them and the conversation.

`opencode run` reads standard input when it is not a terminal; from a script, redirect it
(`opencode run "..." </dev/null`) or it waits for input.

## pi

pi (`@earendil-works/pi-coding-agent`) reads custom providers from
`~/.pi/agent/models.json`:

```json
{
  "providers": {
    "anvillm": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "models": [
        { "id": "Qwen3.8-27B-pi-Q4_K_M", "name": "Qwen 27B (AnviLLM)", "reasoning": true,
          "contextWindow": 32768, "maxTokens": 8192 }
      ]
    }
  }
}
```

Select it with `pi --model anvillm/Qwen3.8-27B-pi-Q4_K_M`, or `/model` inside pi. `id` must
match the name `/v1/models` reports, `contextWindow` the server's `--ctx`, and `apiKey` the
server's `--api-key` when it has one.

With `--models-dir`, pi's built-in llama.cpp provider needs no `models.json` entry:
`/login llama.cpp` with the server's URL (without `/v1`) and API key lists every model,
takes each one's context from `/v1/models` (`meta.n_ctx`) and, once it is loaded, whether it
reasons from its chat template; a model chosen with `/model` loads on its first request.
