# Speculative decoding

A model's own next-token-prediction block drafts tokens, and the model checks them in one
chunk pass, keeping the longest prefix it agrees with. Greedy decoding gives the tokens
that [`forward!`](@ref) alone would give; sampling gives draws from the distribution
[`sample!`](@ref) draws from.

## The draft head

qwen35 models are trained with one extra block (`nextn_predict_layers = 1`) that predicts
the token after the next. The recipe leaves it out of the forward pass. llama.cpp's
GGUF files for it keep it in a separate file (`mtp-Qwen3.8-27B-pi-Q8_0.gguf` for
`Qwen3.8-27B-pi-Q4_K_M.gguf`) holding tensors `blk.64.*`: the block's attention and
feed-forward weights, `nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm` and
`nextn.shared_head_norm`, and its own `token_embd.weight`, `output.weight` and
`output_norm.weight`.

For a token `t` at position `p` and the model's normalized output `h` at `p - 1` (the
input of its output head), the block computes

```
x = eh_proj * [rmsnorm(embed(t)) .* enorm; rmsnorm(h) .* hnorm]
x = x + attention(rmsnorm(x) .* attn_norm)     # full attention, own key/value cache
x = x + feed_forward(rmsnorm(x) .* post_attention_norm)
logits = output * (rmsnorm(x) .* shared_head_norm)
```

and `rmsnorm(x) .* shared_head_norm` is the `h` of the next draft. This is llama.cpp's
`graph_mtp`; [`DraftHead`](@ref) holds it, [`load_draft_head`](@ref) reads it.

## Use

```julia
m = load_model(read_gguf(path), ROCArray; nctx)
head = load_draft_head(read_gguf(mtp_path), ROCArray, m)
st = ModelState(m, ROCArray; nctx, chunk = 512)
ds = DraftState(head, ROCArray; nctx, chunk = 512)
sp = Speculator(m, head, st, ds; nmax = 2)             # greedy
tokens = generate!(sp, prompt_ids, 256)
sp.accepted / sp.drafted                               # share of proposals kept
```

With `sampling = SamplingParams(...)` (and a `seed`) the tokens are sampled instead.

## Checking and rolling back

Each cycle runs the last token and the proposals through the model as one `prefill!` chunk
with every position's logits. Attention caches need no rollback, but the recurrent state of
a gated delta net layer does: the cycle takes a [`snapshot`](@ref) first, and when fewer
proposals are kept than were made it restores the snapshot and runs the kept tokens again.
A chunk of up to four tokens takes its matrix products from `matvec_cols!` (each column the
product `matvec!` gives it alone, up to float rounding) and its attention one position at a time,
so the logits of a position are within 6e-5 of `forward!`'s (relative to the largest).

## Sampling

A proposal `d` drawn from the draft head's distribution `q` is kept with probability
`min(1, p(d) / q(d))`, `p` being the model's distribution at its position; at the first
proposal not kept the token is drawn from `max(p - q, 0)` normalized, and when all are
kept the token after them is drawn from `p`. Both `p` and `q` are the distribution of
`sample!` with the same parameters (penalties, top-k, top-p, min-p, temperature),
computed over the whole vocabulary on the device by [`sample_probs!`](@ref).

## In the server

`anvillm serve --draft FILE` decodes every reply this way; see [Server](server.md).

## Speed

R9700, Qwen3.8-27B-pi Q4_K_M with its Q8_0 draft head, Float16 caches, greedy, 128 tokens,
median of three; the proposals come from the head's own output. See
`bench/remeasure/speculate.jl` and `speculate_llamacpp.sh`.

| Context | Drafts per cycle | AnviLLM tokens/s | Proposals kept | llama.cpp Vulkan tokens/s (draft-mtp) |
|---|---|---|---|---|
| short | none | 31.7 | | 31.4 |
| short | 1 | 35.1 | 92% | 50.3 |
| short | 2 | 46.1 | 88% | 65.0 |
| short | 3 | 46.2 | 89% | |
| 32K | none | 27.4 | | 28.2 |
| 32K | 1 | 31.2 | 98% | 46.4 |
| 32K | 2 | 36.2 | 94% | 60.3 |
| 32K | 3 | not measured with the four-token path (13.2 before it) | | |

The outputs of all AnviLLM runs equal plain greedy decoding's. llama.cpp's 32K prompt is the
same source text cut at 105000 characters, so its token count differs slightly.

Three drafts per cycle (a chunk of four tokens) take the `matvec_cols!` path since `COLS_MAX`
is 4, and gain nothing over two (46.2 against 46.5 tokens/s at short context): the fourth
position adds 15 ms to the chunk (57 against 42 ms) and a third proposal adds less than
that in kept tokens. The default is therefore two. A chunk of five or more leaves the path
and takes 103 ms. Three drafts were measured at short context only.
