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

`anvillm --help` lists the options: `--host`, `--port`, `--ctx`, `--chunk`, `--alias` (the
model name in the API, by default the file name without `.gguf`) and `--api-key` (then
required as a bearer token or `x-api-key` header). `~/.julia/bin` must be on `PATH`.

The prompt comes from the file's chat template. Sampling settings default to
llama-server's and can be set per request (`temperature`, `top_k`, `top_p`, `min_p`,
`seed`, the penalties, `stop`, `max_tokens`). Requests run one at a time. Reasoning is
returned as `reasoning_content` (OpenAI) or `thinking` blocks (Anthropic), and tool calls
in the Qwen 3.5 and Gemma 4 formats as structured calls, streamed as they are generated.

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
