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
a gated delta net layer does: the chunk writes the state after each of its first positions
to a trail ([`enable_trail!`](@ref)), and when fewer proposals are kept than were made
[`rollback!`](@ref) copies back the state after the kept ones.
A chunk of up to `COLS_MAX` (8) tokens takes its matrix products from `matvec_cols!` (each
column the product `matvec!` gives it alone, up to float rounding) and its attention from one
`attention!` launch for all its positions; with up to four tokens the logits of a position are
within 6e-5 of `forward!`'s (relative to the largest). A state with `graphs` records such a
chunk's launches once per size and replays them, as `forward!` does its step.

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
| short | none | 31.6 | | 31.4 |
| short | 2 | 66.6 | 88% | 65.0 |
| short | 3 | 75.9 | 89% | |
| short | 4 | 71.3 | 75% | |
| 32K | none | 28.3 | | 28.2 |
| 32K | 2 | 60.8 | 92% | 60.3 |
| 32K | 3 | 67.1 | 90% | |
| 32K | 4 | 66.5 | 83% | |
| 105K | none | 23.3 | | |
| 105K | 2 | 51.6 | 96% | |
| 105K | 3 | 55.1 | 91% | |

The outputs of all AnviLLM runs equal plain greedy decoding's. The long contexts are the
repository's source text, so they change with it; llama.cpp's 32K prompt is that text cut
at 105000 characters at an earlier revision, so its token count differs slightly.

Three drafts per cycle are the fastest of these at every context: a cycle drafts up to three
tokens, runs the draft head on up to five rows (the tokens kept and the new one) and the
model on a chunk of four, all through `matvec_cols!`, which takes up to `COLS_MAX` (8)
columns. Four drafts keep fewer of their proposals and are slower than three. At 100
positions a recorded chunk of one, three and four tokens takes 1.02, 1.12 and 1.23 plain
decode steps (32.4, 35.6 and 39.1 ms against 31.7); the fourth token's cost is mostly the
Q4_K weight products, whose few-column kernel takes 1.1 to 1.2 times `matvec!`'s time at
four columns.

A draft count chosen per cycle did not beat three fixed drafts consistently: stopping a
cycle's proposals at the first whose probability under the head is below a threshold (0.3 to
0.9, with up to 3, 4 or 6 drafts), or proposing one or two more than the last cycle kept,
measured from 4.6% slower to 1.8% faster than three drafts, depending on the context and the
reply's length (128 or 512 tokens at 0 and 32768 positions). Every cycle proposes
`nmax` tokens.
