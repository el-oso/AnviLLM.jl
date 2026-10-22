# Quantization

## Formats are data

Each GGUF tensor type with a kernel in AnviLLM is a singleton subtype of
[`AbstractQuantFormat`](@ref). [`quant_format`](@ref) maps a tensor's ggml type to its
format (and returns `nothing` for a type without a kernel). The kernels dispatch on the
format; they do not branch on its name.

| Format | GGUF type | Block | Bytes per block |
|---|---|---|---|
| [`Q4KFormat`](@ref) | `Q4_K` | 256 values | 144 |
| [`Q5KFormat`](@ref) | `Q5_K` | 256 values | 176 |
| [`Q6KFormat`](@ref) | `Q6_K` | 256 values | 210 |
| [`Q4_0Format`](@ref) | `Q4_0` | 32 values | 18 |
| [`Q8_0Format`](@ref) | `Q8_0` | 32 values | 34 |
| [`F32Format`](@ref) | `Float32` | 32 values | 128 |
| [`BF16Format`](@ref) | `BF16` | 32 values | 64 |

`block_bytes` and `block_elems` give a format's block layout.

## One generic kernel body

A format is described by a handful of traits (`src/quant/generic.jl`): how many logical
chunks a block splits into, how a chunk splits into scale/min sub-groups, how many elements
each loaded word carries, and a value rule for combining the decoded scale, dot product and
minimum into the row's accumulator (`AffineMin` for Q4_K and Q5_K, `Offset` for Q6_K and
Q4_0, `Signed8` for Q8_0, `Plain` for F32 and BF16). One generic row-dot function consumes these
traits; the matrix-vector kernels in `src/quant/common.jl` (plain, routing-weight-fused,
and gate+up fused) are shared by all formats.

Weights live on the device as raw GGUF blocks, in the element type the format names
(`UInt32` for Q4_K, Q5_K and BF16, `UInt8` for Q6_K, Q4_0 and Q8_0, `Float32` for F32). A
[`QWeight`](@ref) holds the buffer, its format, and its shape `K` (inputs) by `M` (rows).
Expert-gathered tensors (`ffn_*_exps`) hold several `M × K` matrices one after another;
a dense weight is the case of one matrix with the single expert id 0.

## Adding a format

A new format adds a singleton subtype of `AbstractQuantFormat`, a `quant_format` method for
its ggml type, and the layout traits above. `src/contracts.jl` states the required methods
as a contract. `QUANT_FORMAT_DESIGN.md` in the repository surveys the block layouts of
ggml's other formats.

## Launch checks

Before a launch, the host checks that `K` is a whole number of blocks, that the activation
rows are 16-byte aligned, and that every array is long enough for the span the kernel
reads, because the kernels read weights and activations through unchecked vector loads.
Violations throw `ArgumentError`.
