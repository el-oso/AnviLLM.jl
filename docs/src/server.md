# Server

`AnviLLMServer`, in the `AnviLLMServer/` directory of the repository, serves one GGUF model
over an OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`) and an
Anthropic-compatible one (`/v1/messages`), both with and without streaming. It installs as
the Pkg app `anvillm`:

```julia
pkg> app develop /path/to/AnviLLM.jl/AnviLLMServer
```

```sh
anvillm serve model.gguf --port 8080 --ctx 32768
```

`anvillm --help` lists the options: `--host`, `--port`, `--ctx`, `--chunk`, `--draft`, `--draft-max` (see below), `--alias` (the
model name in the API, by default the file name without `.gguf`), `--api-key` (then
required as a bearer token or `x-api-key` header) or `--api-key-file` (the key read from a
file, without its trailing newline; not together with `--api-key`), and `--ssl-cert` and
`--ssl-key` (PEM certificate chain and private key; give both or neither) to serve HTTPS.
`~/.julia/bin` must be on `PATH`.

## llama.cpp web UI

`--ui DIR` serves a llama.cpp web UI build, the `dist` directory that llama.cpp's UI build
produces (`tools/ui`, built into `build-*/tools/ui/dist`), at `/`, as `llama-server` does. The
files are public; the API still needs the key, which the UI takes in its settings. Files are
read from `DIR/_gzip/` with `Content-Encoding: gzip` when the browser accepts it, else from
`DIR`; nothing outside `DIR` is served.

The UI runs in its single-model mode. The server answers `GET /props` (model alias and path,
`--ctx`, the sampling defaults, the chat template, token strings, `anvillm <version>` as the
build, no image or audio input) and lists the model in `/v1/models`. Chat, streaming,
reasoning and tool calls from the UI's own tools work. `/tools` and `/cors-proxy` answer 403
`this feature is disabled`, as `llama-server` does without them, so the UI offers no server
tools or MCP proxy. Not supported: image and audio attachments, router-mode model loading,
the `n_predict = 0` cache pre-fill setting, the stop-reasoning control and timing statistics.

The prompt comes from the file's chat template. Sampling settings default to
llama-server's and can be set per request (`temperature`, `top_k`, `top_p`, `min_p`,
`seed`, the penalties, `stop`, `max_tokens`). Requests run one at a time. Reasoning is
returned as `reasoning_content` (OpenAI) or `thinking` blocks (Anthropic), and tool calls
in the Qwen 3.5, Gemma 4 and Muse Glimmer formats as structured calls, streamed as they are
generated.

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

## Running as a service

`AnviLLMServer/deploy/` holds three systemd units that run `anvillm serve` on port 443 with
TLS, an API key file and the llama.cpp web UI, as an unprivileged user that holds only
`CAP_NET_BIND_SERVICE`:

| Unit | Model | Context | Drafting |
|:--|:--|:--|:--|
| `anvillm.service` | Qwen3.8-27B-pi | 147456 | `--draft-max 3` |
| `anvillm-ornith.service` | Ornith-1.5-35B-A3B | 262144 | `--draft-max 1`, from the model's own file |
| `anvillm-muse.service` | Muse Glimmer 30B | 131072 | none |

The units conflict with each other, so starting one stops the others. Adjust the paths,
`--ctx` and the memory limit to the machine, then install them in place of a llama-server
unit:

```sh
sudo cp AnviLLMServer/deploy/anvillm*.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl disable --now llama-qwen
sudo systemctl enable --now anvillm        # or anvillm-ornith, anvillm-muse
journalctl -u anvillm -f
```

The certificate must name the host clients connect to (`openssl x509 -noout -ext
subjectAltName -in server.crt`), and the key and API key files must be readable by the
service's user. Clients may send the API key with or without the `Bearer ` prefix in the
`Authorization` header, as with `llama-server`.

Each unit sets `DEBUG_HIP_MEM_POOL_VMHEAP=0`. With ROCm's virtual-memory heap for
stream-ordered pools, an allocation that fails at full VRAM releases a handle that was
never created and can crash the process later, and memory can read as zeros right after it
is mapped, after earlier frees (ROCm/rocm-systems#11693). HIP reads the variable once,
before the first HIP call. Decode speed is the same with it.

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
`--draft-max` the proposals per step (default 2; 3 measured faster for Qwen3.8-27B, 1 for Ornith-1.5-35B-A3B). Every
completion then decodes with it: both APIs, streaming or not, tool calls, stop strings,
`max_tokens` and end-of-generation tokens behave as without it. The head and its cache take
device memory, part of it a trail of `--draft-max` + 1 copies of the recurrent state.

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
server's `--api-key` when it has one. pi's built-in llama.cpp provider (`/login llama.cpp`)
needs llama-server's router endpoints, which `anvillm serve` does not have.
