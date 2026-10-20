# Prompt chunks

[`forward!`](@ref) runs one token at a time with matrix-vector products. [`prefill!`](@ref)
runs a prompt `chunk` positions at a time, with matrix products and a chunked attention
kernel, and leaves the sequence state as `forward!` over the same tokens would: every
position's keys and values are in the caches, the last position's logits are in
`st.logits`, and `forward!` continues at position `pos + length(tokens)`.

## Enabling chunks

A state runs chunks only if it is made with `chunk > 0`:

```julia
st = ModelState(m, ROCArray; nctx = 4096, chunk = 512, prefill_parts = 1)
logits = prefill!(st, m, tokens)        # positions 0:length(tokens)-1
logits = prefill!(st, m, more, pos)     # continue at position pos
```

`prefill!` throws `ArgumentError` for a state made without `chunk`, positions past
`nctx`, or tokens outside the vocabulary. `ModelState` throws `ArgumentError` for a model
with a block that has no chunk path.

`chunk` also sizes each sliding window's cache: a chunk writes all its keys before its
first position attends, so a ring holds `window + chunk - 1` positions. A state made
without `chunk` keeps rings of `window` slots and no chunk buffers.

## One part or two

The products take `prefill_parts` `Float16` parts of each weight and activation value:

| `prefill_parts` | Precision | Speed |
|---|---|---|
| 1 (default) | each value rounded to 11 significant bits | faster |
| 2 | about 22 significant bits | the prompt takes 1.7 to 2.4 times as long |

Measurements on the R9700 (`chunk = 512`, `Float16` cache, random token ids, warm):

| Model | 1 part | 2 parts |
|---|---|---|
| gemma-4 31B, 512-token prompt | 983 tokens/s | 401 tokens/s |
| gemma-4 26B-A4B, 512-token prompt | 3544 tokens/s | 2000 tokens/s |
| Qwen3.8-27B, 512-token prompt | 971 tokens/s | 442 tokens/s |

With a `Float32` cache on the test prompts, the last logits differ from `forward!` over the
same tokens by up to 1.4e-2 with one part and 2.4e-4 with two. The greedy continuation
equaled the Float64 reference's on every test prompt with either setting.

Use 1 part for ordinary generation. Use 2 parts to compare a prompt's logits or states with
`forward!` or a reference, or for a mixture of experts that must choose the experts
`forward!` would choose: with one part the rounding of the dense products changes some
tokens' expert selection (on a 300-token random prompt, 16 of 64 tokens chose a different
set of 8 experts in the last layer). The router's own products always use two parts.

## Chunks of up to eight tokens

A chunk of up to `COLS_MAX` (8) tokens does not use `matmul!`, whose tiles take about as
long for one token as for a hundred. Its weight products come from `matvec_cols!`, which
reads and unpacks each weight once for all the tokens' activations and takes them at full
precision (`prefill_parts` has no effect on them), and its attention takes all its positions
in one `attention!` launch. A state with `graphs` records its launches once per chunk size
and replays them. On Qwen3.8-27B at 100 positions a chunk of one to seven tokens takes 1.02
to 1.70 times as long as one `forward!` step, and with up to four tokens each position's
logits are within 6e-5 (relative to the largest) of `forward!`'s. `prefill!` can also return every position's logits (`logits`), as
[speculative decoding](speculative.md) needs.

## Block support

Chunk paths exist for [`Attention`](@ref), [`GLU`](@ref), [`MoE`](@ref),
[`GatedDeltaNet`](@ref) and [`Parallel`](@ref). The details and measurements are in
`DESIGN.md`, sections 3.15 to 3.18.
