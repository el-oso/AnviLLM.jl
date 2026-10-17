# Architecture

## Models are data

A GGUF file holds tensors and metadata. [`load_model`](@ref) reads
`general.architecture` and calls the recipe registered for it
(`recipe(Val(Symbol(arch)), f, loader)`, in `src/recipes/`). The recipe reads the file's
metadata and tensors and returns a [`Model`](@ref); the forward pass is written once
for any sequence of blocks. Supporting a new architecture means writing a recipe, not a
new forward pass.

## Layers, sublayers and blocks

A [`Model`](@ref) is a list of layers. Each layer is a tuple of [`Sublayer`](@ref)s, and
each sublayer is one residual step:

```
x = (x + rmsnorm(block(rmsnorm(x) .* pre)) .* post) * scale
```

The `block` is what the sublayer computes from its normalized input. The blocks are:

| Block | Computes |
|---|---|
| [`Attention`](@ref) | grouped-query attention over a key/value cache, shaped by an [`AttentionSpec`](@ref) (head size, head counts, sliding window, rotation, gating) |
| [`GLU`](@ref) | a gated feed-forward block, `down (act.(gate h, up h))` |
| [`MoE`](@ref) | a mixture of experts: router, top-`k` selection, expert gate/up/down products |
| [`GatedDeltaNet`](@ref) | a gated delta-net mixer with a causal convolution, shaped by a [`DeltaNetSpec`](@ref) |
| [`Parallel`](@ref) | two blocks on the same input, their normalized outputs summed |

The step after the last layer is an [`OutputHead`](@ref): the output projection, with an
optional soft cap on the logits.

Every block has the same three parts: a first operation on the normalized input (a
matrix-vector product, or none), a middle (attention, the delta rule, the expert products),
and a last matrix-vector product whose output is the sublayer's output. A block also
declares its per-sequence state (a key/value cache, or nothing) and the scratch buffers
it needs; [`ModelState`](@ref) allocates them.

## The junction

The last product of one block, the residual step, and the first operation of the next
block form a junction. The forward pass handles every pair of blocks the same way:

- by default as separate launches;
- with `ModelState(...; persistent = true)`, on a backend with device-scope atomics, as one
  persistent kernel in four stages (the last product's rows, the partial sums for both
  norms, the residual update with the normalized copies, the next first operation's
  rows). On the R9700 this measured 0.2% to 3% slower than separate launches, so it is
  not the default.

## Kinds

Layers of the same concrete type form a kind, and a model's type records its distinct
kinds. Each kind compiles to its own direct calls while the layers stay in vectors. For
example, gemma-4 31B alternates five sliding-window layers with one global layer, which
gives two kinds across 60 layers.

## Specialization

Shape parameters such as `K`, `M` and the lane tiling travel as `Val` type parameters, so
the compiler emits one kernel per shape. With `warm` (the default), [`load_model`](@ref)
runs one token step while the weights are copied to the device, so the first
[`forward!`](@ref) does not pay for compilation.

With `graphs` (the default on AMDGPU unless `persistent`), `forward!` records a step's
launches and replays them while the blocks' grid keys stay the same (for attention,
every 64 positions).

## Tuned attention grids

Decode attention over more than one 64-position chunk divides the span among a number of
workgroups that is best chosen by measurement. When [`ModelState`](@ref) allocates an
attention layer's cache, it times the kernels at a few totals (one to four workgroups per
multiprocessor, and as many as can be resident) for that layer's shape, over up to 131072
positions or the layer's sliding window, and keeps the fastest. The choice is kept per
process, and in `anvillm/tuning.toml` under the first Julia depot (override with the
environment variable `ANVILLM_TUNING_FILE`; see `AnviLLM.tuning_file`), keyed by the GPU,
its driver, AnviLLM's version and the shape, so later processes read it instead of measuring.
Because the count changes the order of summation, a machine keeps its recorded choice.
[`clear_tuning!`](@ref) forgets the choices and deletes the file; call it after editing the
attention kernels in a development checkout, whose version does not change.
