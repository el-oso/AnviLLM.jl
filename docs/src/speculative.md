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

Ornith-1.5-35B-A3B (`qwen35moe`) keeps the block in its main file, so the same file serves as
the draft (`load_draft_head` on that file). One draft per cycle is the best setting for it; see
[Models](models.md) for its numbers.

Muse Glimmer has no draft head, but it can speculate from a lookup alone. Its sliding-window
layers, and gemma4's, keep a ring of `min(nctx, window + chunk - 1)` positions. A verified chunk
of at most `chunk` positions, the most `prefill!` runs at once, never overwrites a key that a
later query reads, so a rejected draft needs no rollback of the ring.
[`enable_trail!`](@ref AnviLLM.enable_trail!) accepts such a state, and refuses a trail longer
than the state's `chunk`.

## Checking and rolling back

Each cycle runs the last token and the proposals through the model as one `prefill!` chunk
with every position's logits. Attention caches need no rollback, but the recurrent state of
a gated delta net layer does: the chunk writes the state after each of its first positions
to a trail ([`enable_trail!`](@ref AnviLLM.enable_trail!)), and when fewer proposals are kept than were made
[`rollback!`](@ref AnviLLM.rollback!) copies back the state after the kept ones.
A chunk of up to `COLS_MAX` (8) tokens takes its matrix products from `matvec_cols!` (each
column the product `matvec!` gives it alone, up to float rounding) and its attention from one
`attention!` launch for all its positions. A state with `graphs` records such a
chunk's launches once per size and replays them, as `forward!` does its step.

## Sampling

A proposal `d` drawn from the draft head's distribution `q` is kept with probability
`min(1, p(d) / q(d))`, `p` being the model's distribution at its position; at the first
proposal not kept the token is drawn from `max(p - q, 0)` normalized, and when all are
kept the token after them is drawn from `p`. Both `p` and `q` are the distribution of
`sample!` with the same parameters (penalties, top-k, top-p, min-p, temperature),
computed over the whole vocabulary on the device by [`sample_probs!`](@ref).

## Draft vocabulary

The head's output projection scores the whole vocabulary (248320 rows for Qwen3.8-27B-pi),
and at one row per token it is the largest product a draft runs. `load_draft_head(...; vocab)`
keeps only the rows of the tokens in `vocab`, gathered at load into a weight of their own in
the output weight's format, and [`DraftState`](@ref)'s `logits` holds the head's logits
over the whole vocabulary with `-Inf` for every other token. Greedy drafts are the argmax over
the vocabulary given; sampled drafts are drawn from `sample!`'s distribution over those
logits, which is zero outside it, and the same distribution is the `q` the target checks
them with. The target still checks every draft, so the output is unchanged. In the server it
is an override file's `draft_vocab` ([Server](server.md)); `bench/remeasure/draft_vocab.jl`
writes the `K` tokens most frequent in a text corpus.

The same setup as the table below, 256 tokens (median of three, a fresh process per
setting), with the 16384, 32768 and 65536 tokens most frequent in 8.9 million tokens of
coding transcripts (26891 distinct tokens; the larger sets add the rest by id):

| Drafts per cycle | Vocabulary | tokens/s | tokens per cycle |
|---|---|---|---|
| 1 | whole | 52.9 | 1.94 |
| 1 | 32768 | 55.6 | 1.94 |
| 2 | whole | 67.7 | 2.82 |
| 2 | 16384 | 73.1 | 2.76 |
| 2 | 32768 | 74.3 | 2.82 |
| 2 | 65536 | 73.0 | 2.82 |
| 3 | whole | 75.4 | 3.63 |
| 3 | 16384 | 82.3 | 3.49 |
| 3 | 32768 | 85.1 | 3.63 |
| 3 | 65536 | 83.4 | 3.63 |

The head's Q8_0 output product takes 2.13 ms per draft over the whole vocabulary and 0.29 ms
over 32768 tokens (`bench/remeasure/kernel_times.jl`), and its weight shrinks from 1.35 GB
to 0.18 GB.

## The DFlash drafter

Muse Glimmer drafts with a DFlash2 block drafter instead of a head: a small transformer that reads the model's hidden
states at a few layers and proposes a block of tokens in one pass. Its file has `general.architecture = "dflash"`;
Meta's `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` and Betelgeuse's `Muse-Glimmer-DFlash-mix.gguf` are such files. Only
the DFLASH2 variant on the base backbone loads; a file of another variant is refused naming the variant. The drafter takes the model's embedding and
output matrix, and computes what llama.cpp's DFLASH2 graph computes: no logit scale or soft-cap on its logits and
no norm on the anchor embedding.

A block holds `block_size` positions, the first being the last accepted token, so a step proposes at most
`block_size - 1` tokens. As with a draft head, greedy replies are the model's own tokens wherever the verification
chunk's logits equal the model's own steps; a chunk of more than 8 positions uses Float16 tile parts, so a divergence
from plain decoding is possible at a near-tie.

## The loop draft

A dory2 model drafts for itself: `LoopDraft` runs the model with one loop, and its tokens are the drafts the model
then checks at its own count. The one-loop model shares the embedding with the model at any count, and reads and
writes that model's states of the input blocks, the first loop and the output blocks.

```julia
head = LoopDraft(m, st; nmax = 2)                    # m and st: the model and state of the most loops
sp = Speculator(with_loops(m, 3), head, loop_state(st, m, with_loops(m, 3)); nmax = 2)
```

A cycle saves the shared states, runs up to `draft_max` steps of the one-loop model from the last accepted token,
restores the states and verifies the last token and the drafts in one chunk, as with a draft head. It needs
`loop_kv = :per_loop` and a target of more than one loop. The drafter has no weights and no state of its own:
the one-loop view shares the target's buffers, and the saved copy is slot 0 of the trail the speculator keeps.

Whether it pays depends on what a small verification chunk costs on the device. Dory2.0-4B Q4_K_M at 4 loops,
greedy, 256 tokens after a chat prompt of 140, median of three (`bench/dory2/speed.jl` with `SPEED_DRAFTS`); the
replies are plain decoding's tokens in every run:

| Drafts per cycle | R9700 tokens/s | RTX 4070 tokens/s | Drafts kept |
|---|---|---|---|
| none | 62.8 | 57.0 | |
| 2 | 81.0 (1.29×) | 55.8 (0.98×) | 82% |
| 3 | 77.6 (1.24×) | 53.8 (0.94×) | 73% |
| 4 | 79.7 (1.27×) | | 73% |

A chunk of 2 positions costs 1.07 decode steps on the R9700 and 1.53 on the RTX 4070 (`bench/dory2/agree_k.jl`),
so the loop draft is slower than plain decoding on the 4070: leave it off there.

## In the server

`anvillm serve --draft FILE` decodes every reply this way; see [Server](server.md). A DFlash drafter file is
selected by its architecture, or by `--spec-type draft-dflash` / `draft-dflash2`. `--spec-type draft-loop` takes no
file: a dory2 model's requests of more than one loop draft `--draft-max` tokens per step with the loop draft.

## Speed

R9700, Qwen3.8-27B-pi Q4_K_M with its Q8_0 draft head, Float16 caches, greedy, 128 tokens,
median of three; the proposals come from the head's own output. See
`bench/remeasure/speculate.jl`.

| Context | Drafts per cycle | AnviLLM tokens/s | Proposals kept |
|---|---|---|---|
| short | none | 31.6 | |
| short | 2 | 66.6 | 88% |
| short | 3 | 75.9 | 89% |
| short | 4 | 71.3 | 75% |
| 32K | none | 28.3 | |
| 32K | 2 | 60.8 | 92% |
| 32K | 3 | 67.1 | 90% |
| 32K | 4 | 66.5 | 83% |
| 105K | none | 23.3 | |
| 105K | 2 | 51.6 | 96% |
| 105K | 3 | 55.1 | 91% |

The outputs of all AnviLLM runs equal plain greedy decoding's. The long contexts are the
repository's source text, so they change with it. The server page compares with
llama-server's draft-mtp on the same files.

Three drafts per cycle are the fastest of these at every context: a cycle drafts up to three
tokens, runs the draft head on up to five rows (the tokens kept and the new one) and the
model on a chunk of four, all through `matvec_cols!`, which takes up to `COLS_MAX` (8)
columns. Four drafts keep fewer of their proposals and are slower than three.

A draft count chosen per cycle did not beat three fixed drafts consistently: stopping a
cycle's proposals at the first whose probability under the head is below a threshold (0.3 to
0.9, with up to 3, 4 or 6 drafts), or proposing one or two more than the last cycle kept,
measured from 4.6% slower to 1.8% faster than three drafts, depending on the context and the
reply's length (128 or 512 tokens at 0 and 32768 positions). Every cycle proposes
`nmax` tokens.
