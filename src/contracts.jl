using TypeContracts
using StrictMode

"""
    AbstractQuantFormat

Supertype of every GGUF quantization format AnviLLM can specialize a kernel for. A new
format (a new model bringing a quant type not yet supported) adds one concrete singleton
subtype and implements the TypeContracts `@strict_contract` below — the dispatch surface the
rest of the package (load-time specialization, the GGUF bridge) drives generically rather
than branching on the format by name.
"""
abstract type AbstractQuantFormat end

"""
    Q4KFormat <: AbstractQuantFormat

GGUF's Q4_K: affine, per-sub-block 4-bit quantization, 144 bytes per 256-value superblock.
"""
struct Q4KFormat <: AbstractQuantFormat end

"""
    Q6KFormat <: AbstractQuantFormat

GGUF's Q6_K: symmetric, per-sub-block 6-bit quantization, 210 bytes per 256-value
superblock.
"""
struct Q6KFormat <: AbstractQuantFormat end

"""
    Q5KFormat <: AbstractQuantFormat

GGUF's Q5_K: affine, per-sub-block 5-bit quantization (Q4_K's layout plus one high bit
per value), 176 bytes per 256-value superblock.
"""
struct Q5KFormat <: AbstractQuantFormat end

"""
    Q4_0Format <: AbstractQuantFormat

GGUF's Q4_0: one f16 scale per 32 values, 4-bit quants offset by 8; 18 bytes per block.
"""
struct Q4_0Format <: AbstractQuantFormat end

"""
    Q8_0Format <: AbstractQuantFormat

GGUF's Q8_0: one f16 scale per 32 values, signed 8-bit quants; 34 bytes per block.
"""
struct Q8_0Format <: AbstractQuantFormat end

"""
    F32Format <: AbstractQuantFormat

Unquantized 32-bit floats, as GGUF stores small matrices such as MoE router gates; handled
in 32-value blocks of 128 bytes.
"""
struct F32Format <: AbstractQuantFormat end

"""
    BF16Format <: AbstractQuantFormat

Unquantized bfloat16 values (the top half of a `Float32`), as some GGUF files store the
output matrix; handled in 32-value blocks of 64 bytes.
"""
struct BF16Format <: AbstractQuantFormat end

"""
    F16Format <: AbstractQuantFormat

Unquantized `Float16` values; handled in 32-value blocks of 64 bytes.
"""
struct F16Format <: AbstractQuantFormat end

"""
    Q4_1Format <: AbstractQuantFormat

GGUF's Q4_1: Q4_0's nibbles with an f16 scale and an f16 minimum per 32 values
(`d * q + m`); 20 bytes per block.
"""
struct Q4_1Format <: AbstractQuantFormat end

"""
    Q5_0Format <: AbstractQuantFormat

GGUF's Q5_0: one f16 scale per 32 values, 5-bit quants (a nibble plus one bit from a
32-bit word) offset by 16; 22 bytes per block.
"""
struct Q5_0Format <: AbstractQuantFormat end

"""
    Q5_1Format <: AbstractQuantFormat

GGUF's Q5_1: Q5_0's quants with an f16 scale and an f16 minimum (`d * q + m`); 24 bytes
per block.
"""
struct Q5_1Format <: AbstractQuantFormat end

"""
    Q2KFormat <: AbstractQuantFormat

GGUF's Q2_K: affine 2-bit quantization with a 4-bit scale and 4-bit minimum per 16-value
sub-block, 84 bytes per 256-value superblock.
"""
struct Q2KFormat <: AbstractQuantFormat end

"""
    Q3KFormat <: AbstractQuantFormat

GGUF's Q3_K: symmetric 3-bit quantization (2 bits plus a high-bit mask) with a 6-bit scale
per 16-value sub-block, 110 bytes per 256-value superblock.
"""
struct Q3KFormat <: AbstractQuantFormat end

"""
    IQ4_NLFormat <: AbstractQuantFormat

GGUF's IQ4_NL: Q4_0's layout with each nibble indexing a 16-entry table of values instead
of being the value; 18 bytes per 32-value block.
"""
struct IQ4_NLFormat <: AbstractQuantFormat end

"""
    IQ4_XSFormat <: AbstractQuantFormat

GGUF's IQ4_XS: IQ4_NL's table values with a 6-bit scale per 32-value sub-block, 136 bytes
per 256-value superblock.
"""
struct IQ4_XSFormat <: AbstractQuantFormat end

"""
    MXFP4Format <: AbstractQuantFormat

GGUF's MXFP4: an 8-bit power-of-two scale and 16 bytes of 4-bit floats (E2M1) per 32
values; 17 bytes per block.
"""
struct MXFP4Format <: AbstractQuantFormat end

"""
    TQ1_0Format <: AbstractQuantFormat

GGUF's TQ1_0: ternary values, five to a byte in base 3, one f16 scale per 256 values; 54
bytes per block.
"""
struct TQ1_0Format <: AbstractQuantFormat end

"""
    TQ2_0Format <: AbstractQuantFormat

GGUF's TQ2_0: ternary values as 2-bit fields, one f16 scale per 256 values; 66 bytes per
block.
"""
struct TQ2_0Format <: AbstractQuantFormat end

"""
    IQ2_XXSFormat <: AbstractQuantFormat

GGUF's IQ2_XXS: groups of 8 values from a 256-entry codebook (`IQ2XXS_GRID`) with per-value
signs and a 4-bit scale per 32 values; 66 bytes per 256-value superblock.
"""
struct IQ2_XXSFormat <: AbstractQuantFormat end

"""
    IQ2_XSFormat <: AbstractQuantFormat

GGUF's IQ2_XS: groups of 8 values from a 512-entry codebook (`IQ2XS_GRID`) with per-value
signs and a 4-bit scale per 16 values; 74 bytes per 256-value superblock.
"""
struct IQ2_XSFormat <: AbstractQuantFormat end

"""
    IQ2_SFormat <: AbstractQuantFormat

GGUF's IQ2_S: groups of 8 values from a 1024-entry codebook (`IQ2S_GRID`) with per-value
signs and a 4-bit scale per 16 values; 82 bytes per 256-value superblock.
"""
struct IQ2_SFormat <: AbstractQuantFormat end

"""
    IQ3_XXSFormat <: AbstractQuantFormat

GGUF's IQ3_XXS: groups of 4 values from a 256-entry codebook (`IQ3XXS_GRID`) with per-value
signs and a 4-bit scale per 32 values; 98 bytes per 256-value superblock.
"""
struct IQ3_XXSFormat <: AbstractQuantFormat end

"""
    IQ3_SFormat <: AbstractQuantFormat

GGUF's IQ3_S: groups of 4 values from a 512-entry codebook (`IQ3S_GRID`) with per-value
signs and a 4-bit scale per 32 values; 110 bytes per 256-value superblock.
"""
struct IQ3_SFormat <: AbstractQuantFormat end

"""
    IQ1_SFormat <: AbstractQuantFormat

GGUF's IQ1_S: groups of 8 values in -1, 0, 1 from a 2048-entry codebook (`IQ1S_GRID`),
shifted by ±1/8, with a 3-bit scale per 32 values; 50 bytes per 256-value superblock.
"""
struct IQ1_SFormat <: AbstractQuantFormat end

"""
    IQ1_MFormat <: AbstractQuantFormat

GGUF's IQ1_M: IQ1_S's codebook groups with a 3-bit scale per 16 values and the superblock
scale packed into the scale bytes; 56 bytes per 256-value superblock.
"""
struct IQ1_MFormat <: AbstractQuantFormat end

"""
    FQ4_G256Format <: AbstractQuantFormat

Betelgeuse-AI's FQ4_G256 (ggml type 44): an f16 scale `d` and an f16 offset `o` per 256 values,
then 128 bytes of 4-bit codes `q`, the low nibble of byte `j` value `2j` and the high nibble
value `2j + 1`; a value is `(q + o) * d`. 132 bytes per block.
"""
struct FQ4_G256Format <: AbstractQuantFormat end

# The formats of 256-value superblocks, and of 32-value blocks.
const SuperblockFormat = Union{
    Q2KFormat, Q3KFormat, Q4KFormat, Q5KFormat, Q6KFormat, IQ4_XSFormat, TQ1_0Format, TQ2_0Format,
    IQ2_XXSFormat, IQ2_XSFormat, IQ2_SFormat, IQ3_XXSFormat, IQ3_SFormat, IQ1_SFormat, IQ1_MFormat,
    FQ4_G256Format,
}
const Block32Format = Union{Q4_0Format, Q4_1Format, Q5_0Format, Q5_1Format, Q8_0Format, IQ4_NLFormat, MXFP4Format, F32Format, BF16Format, F16Format}

function block_bytes end
function block_elems end
function chunks_per_block end
function workgroup end
function matvec_gather! end
function matvec_gather_routed! end
function matvec_gather2! end

"""
    quant_format(ggml_type::Symbol) -> Union{AbstractQuantFormat, Nothing}

The format singleton for a GGUF tensor's ggml type (as `GGUFForge.tensor_meta` reports
it, e.g. `:Q4_K`), or `nothing` when AnviLLM has no kernel for that type. A format
registers itself with a `quant_format(::Val{:TYPE})` method.
"""
quant_format(ggml_type::Symbol) = quant_format(Val(ggml_type))
@strict_exempt quant_format types = (Symbol,) reason = "the format comes from a type name read from the file"
quant_format(::Val) = nothing
quant_format(::Val{:Q4_K}) = Q4KFormat()
quant_format(::Val{:Q6_K}) = Q6KFormat()
quant_format(::Val{:Q5_K}) = Q5KFormat()
quant_format(::Val{:Q4_0}) = Q4_0Format()
quant_format(::Val{:Q8_0}) = Q8_0Format()
quant_format(::Val{:Float32}) = F32Format()
# GGUFForge names the float types by their Julia types.
quant_format(::Val{Symbol("Core.BFloat16")}) = BF16Format()
quant_format(::Val{:Float16}) = F16Format()
quant_format(::Val{:Q4_1}) = Q4_1Format()
quant_format(::Val{:Q5_0}) = Q5_0Format()
quant_format(::Val{:Q5_1}) = Q5_1Format()
quant_format(::Val{:Q2_K}) = Q2KFormat()
quant_format(::Val{:Q3_K}) = Q3KFormat()
quant_format(::Val{:IQ4_NL}) = IQ4_NLFormat()
quant_format(::Val{:IQ4_XS}) = IQ4_XSFormat()
quant_format(::Val{:MXFP4}) = MXFP4Format()
quant_format(::Val{:TQ1_0}) = TQ1_0Format()
quant_format(::Val{:TQ2_0}) = TQ2_0Format()
quant_format(::Val{:IQ2_XXS}) = IQ2_XXSFormat()
quant_format(::Val{:IQ2_XS}) = IQ2_XSFormat()
quant_format(::Val{:IQ2_S}) = IQ2_SFormat()
quant_format(::Val{:IQ3_XXS}) = IQ3_XXSFormat()
quant_format(::Val{:IQ3_S}) = IQ3_SFormat()
quant_format(::Val{:IQ1_S}) = IQ1_SFormat()
quant_format(::Val{:IQ1_M}) = IQ1_MFormat()
quant_format(::Val{:FQ4_G256}) = FQ4_G256Format()

# A GGMLType's dtype symbol — the one quant_format is keyed on and GGUFForge's tensor_meta
# reports: the float types carry their Julia element type's name, every other type its GGML
# name with the `GGML_TYPE_` prefix removed.
const GGML_FLOAT_DTYPES = Dict{GGUFForge.GGMLType, Symbol}(
    GGUFForge.GGML_TYPE_F32 => :Float32,
    GGUFForge.GGML_TYPE_F16 => :Float16,
    GGUFForge.GGML_TYPE_BF16 => Symbol("Core.BFloat16"),
)

ggml_dtype(ggml_type::GGUFForge.GGMLType) = get(GGML_FLOAT_DTYPES, ggml_type) do
    Symbol(replace(String(Symbol(ggml_type)), "GGML_TYPE_" => ""))
end

# Values per quantization block, and the block's size in bytes (ggml's `block_*` structs).
block_elems(::SuperblockFormat) = 256
block_elems(::Block32Format) = 32
block_bytes(::Q2KFormat) = 84
block_bytes(::Q3KFormat) = 110
block_bytes(::Q4KFormat) = 144
block_bytes(::Q5KFormat) = 176
block_bytes(::Q6KFormat) = 210
block_bytes(::IQ4_XSFormat) = 136
block_bytes(::TQ1_0Format) = 54
block_bytes(::TQ2_0Format) = 66
block_bytes(::IQ2_XXSFormat) = 66
block_bytes(::IQ2_XSFormat) = 74
block_bytes(::IQ2_SFormat) = 82
block_bytes(::IQ3_XXSFormat) = 98
block_bytes(::IQ3_SFormat) = 110
block_bytes(::IQ1_SFormat) = 50
block_bytes(::IQ1_MFormat) = 56
block_bytes(::FQ4_G256Format) = 132
block_bytes(::Q4_0Format) = 18
block_bytes(::Q4_1Format) = 20
block_bytes(::Q5_0Format) = 22
block_bytes(::Q5_1Format) = 24
block_bytes(::Q8_0Format) = 34
block_bytes(::IQ4_NLFormat) = 18
block_bytes(::MXFP4Format) = 17
block_bytes(::F32Format) = 128
block_bytes(::Union{BF16Format, F16Format}) = 64

# Element type of the device weight buffer the kernels index: blocks of a multiple of 16
# bytes (Q4_K's and Q5_K's superblocks, the 16-bit floats' 64-byte blocks) are read as
# little-endian words in 16-byte vector loads; the other block sizes keep no such alignment,
# so their buffers are bytes. `load_expert_weights` returns buffers of exactly this type.
weight_eltype(fmt::AbstractQuantFormat) = iszero(block_bytes(fmt) % 16) ? UInt32 : UInt8
# A constant type, which StrictMode reports as not concrete (el-oso/StrictMode.jl#36).
@strict_exempt :typestable weight_eltype(::F32Format) = Float32

# The kernels index `w` in `weight_eltype(fmt)` units, so a buffer of any other element
# type passes the byte-size check yet reads the wrong addresses.
function check_weight_eltype(fmt, ws...)
    T = weight_eltype(fmt)
    for w in ws
        eltype(w) === T ||
            throw(ArgumentError(lazy"$(nameof(typeof(fmt))) weights must be a buffer of $T, got $(eltype(w))"))
    end
    return nothing
end

# Logical chunks per block (`L = chunks_per_block(F) * NSB`): the unit one reduction lane
# advances by. Q4_K's and Q5_K's chunk is a 64-element sub-block pair, two per 128-value
# half; Q6_K's, Q2_K's, Q3_K's and TQ2_0's is 16 elements, 4 positions across 4 groups of
# the same quant bytes; FQ4_G256's is 64 values, as Q4_K's; TQ1_0's is the 4 values of one
# byte position; a 32-value block format's is the whole block, and IQ4_XS's and the codebook
# formats' one 32-value sub-block.
chunks_per_block(::Union{Q4KFormat, Q5KFormat, FQ4_G256Format}) = 4
chunks_per_block(::Union{Q6KFormat, Q2KFormat, Q3KFormat, TQ2_0Format}) = 16
chunks_per_block(::TQ1_0Format) = 64
chunks_per_block(::Union{IQ4_XSFormat, IQ2_XXSFormat, IQ2_XSFormat, IQ2_SFormat, IQ3_XXSFormat, IQ3_SFormat, IQ1_SFormat, IQ1_MFormat}) = 8
chunks_per_block(::Block32Format) = 1

# Threads per workgroup for this format's matvec launches; each workgroup covers
# `workgroup(fmt) ÷ Lphys` rows of one expert slot, so it must be a multiple of the
# reduction width. Q4_K's 64 was measured at Ornith's shapes by
# `bench/remeasure/q4k_groupsize.jl`; 256 is measured for Q6_K, Q4_0, Q8_0 and F32
# (`bench/remeasure/format_cmp.jl`) and untested for the other formats.
# FQ4_G256 takes Q4_K's 64, and Q4_K's lanes and rows below, unmeasured for it: its chunks
# are 64 values, as Q4_K's, and a row of K values is 0.52K bytes against Q4_K's 0.56K.
workgroup(::Union{Q4KFormat, Q5KFormat, FQ4_G256Format}) = 64
workgroup(::AbstractQuantFormat) = 256

# A Q4_K or Q5_K row rereads the whole activation vector from cache, 4K bytes against
# 0.56K (0.69K) of weights, and with 32 lanes per row each lane of a wavefront reads its 64
# activations from cache lines of its own, so those reads, not the weights, bound the
# product. Eight lanes per row, two rows per lane, each lane sharing its activation reads
# between its rows and its wavefront's lanes on other rows reading the same lines: on the
# R9700 with Qwen3.8-27B's matrices, cycled so the weights come from memory, Q4_K 5120→6144
# 37.1 → 34.3 µs, 5120→10240 58.3 → 56.2, 5120→17408 95.3 → 87.2, 17408→5120 90.6 → 86.6,
# Q5_K 17408→5120 110.3 → 106.5. Q6_K, Q8_0 and Q4_0 gained nothing or lost; expert
# launches (several slots) lost and keep 32 lanes and one row.
mv_lanes(::Union{Q4KFormat, Q5KFormat, FQ4_G256Format}, K::Integer, nu::Integer) = nu == 1 ? 8 : typemax(Int)
rows_per_segment(::Union{Q4KFormat, Q5KFormat, FQ4_G256Format}, K, M, nu) = nu == 1 ? 2 : 1

# A 768-wide IQ3_S row has 24 chunks. With 32 lanes per row, 8 lanes fetch the last chunk
# again and discard it; with 8 lanes and one segment per row each lane multiplies 3 chunks
# of its own.
mv_lanes(::IQ3_SFormat, K::Integer, nu::Integer) = K == 768 ? 8 : typemax(Int)
# Two IQ3_S rows per lane: on the R9700, the matrices cycled so the weights come from memory
# and 32 lanes per row, 768→4096 with 10 slots took 39.0 µs against 42.7 with one row,
# 768→3072 6.0 against 9.6, 3072→768 6.6 against 7.2 and 12288→3072 36.7 against 41.2,
# but 3072→12288 46.6 against 41.7, so matrices of more than 4096 rows keep one.
rows_per_segment(::IQ3_SFormat, K, M, nu) = M <= 4096 ? 2 : 1
# `mv_id_rw!` with 64 threads per IQ3_S workgroup, 2 segments of 32 lanes: Nano's 4096→768
# down projection of 10 slots took 41.1 µs on the R9700 against 64.9 with 256.
rw_workgroup(::IQ3_SFormat) = 64

# Lanes per row of a single-slot gate+up product (`launch_mv_id2!`), two rows of each matrix
# per lane: on the R9700, every layer's matrices cycled so the weights come from memory, Muse
# Glimmer 30B's 6656→19968 pair takes 244 µs with 16 lanes against 263 with 32 and 247 with 8,
# Qwen3.8-27B's 5120→17408 pair 166 against 167 and 169. FQ4_G256 takes Q4_K's, unmeasured.
mv2_lanes(::Union{Q4KFormat, FQ4_G256Format}, nu) = nu == 1 ? 16 : typemax(Int)

function matvec_gather!(fmt::AbstractQuantFormat, y::DenseVec, w::DenseVec, x::DenseVec, ids::DenseVec, K, M, xstride)
    check_weight_eltype(fmt, w)
    launch_mv_id!(fmt, y, w, x, ids, K, M, xstride)
    return nothing
end

function matvec_gather_routed!(fmt::AbstractQuantFormat, ystage::DenseVec, yout::DenseVec, w::DenseVec, x::DenseVec, ids::DenseVec, rw::DenseVec, K, M, xstride)
    check_weight_eltype(fmt, w)
    launch_mv_id_rw!(fmt, ystage, yout, w, x, ids, rw, K, M, xstride)
    return nothing
end

# Gate+up fusion: two weight matrices of the same format sharing one activation load.
function matvec_gather2!(fmt::AbstractQuantFormat, y1::DenseVec, y2::DenseVec, w1::DenseVec, w2::DenseVec, x::DenseVec, ids::DenseVec, K, M, xstride)
    check_weight_eltype(fmt, w1, w2)
    launch_mv_id2!(fmt, y1, y2, w1, w2, x, ids, K, M, xstride)
    return nothing
end

"""
    n_experts(format::AbstractQuantFormat, w, K, M) -> Int

Number of `M`-row × `K`-column expert matrices the weight buffer `w` holds in `format`
(1 for an ordinary dense tensor). Throws `ArgumentError` when `w` is not a whole number of
such matrices, which is the same check every kernel launch makes.
"""
function n_experts(format::AbstractQuantFormat, w::AbstractVector, K::Integer, M::Integer)
    return expert_count(K, M, length(w) * sizeof(eltype(w)), block_bytes(format), block_elems(format))
end

"""
    check_expert_ids(ids, n_expert)

Throw an `ArgumentError` naming the first entry of `ids` outside `0:(n_expert - 1)`, the
range of expert indices a weight buffer with `n_expert` experts can be gathered from (see
[`n_experts`](@ref)). `ids` is read back to the host, so for a device array this is one
device-to-host copy and a stream synchronization; it is not part of the kernel launches,
which cost a few tens of microseconds each. The kernels themselves trap on the device for an
out-of-range id (the weight accesses are bounds-checked), but the resulting
`KernelException` does not say which id was wrong.
"""
function check_expert_ids(ids::AbstractVector{<:Integer}, n_expert::Integer)
    for (i, e) in pairs(Array(ids))
        0 <= e < n_expert ||
            throw(ArgumentError(lazy"ids[$i] = $e is not an expert index in 0:$(n_expert - 1)"))
    end
    return nothing
end

# Host-side launch wrappers only: each sets up grid/group sizes and dispatches a
# `KernelAbstractions` kernel object, itself a CPU-executed function and a real target for
# StrictMode's type-stability and allocation guarantees. The `@kernel`-compiled kernel
# *bodies* (`mv_id!`, `mv_id_rw!`, `mv_id2!`, src/quant/common.jl) run under GPUCompiler,
# not ordinary Base inference/codegen, and are not meaningfully covered by this contract —
# see the "AbstractQuantFormat contract" testitem in test/quant_tests.jl for what was
# actually checked.
#
# Array arguments are `DenseVec`, not `AbstractVector`: every kernel reads its weights
# and activations through raw `pointer` arithmetic that assumes contiguous storage starting
# at index 1. `DenseArray` is the Base type that makes that promise (`Array`, `ROCArray`,
# `CuArray`); a view, an `OffsetArray` or a `ReinterpretArray` is rejected at dispatch rather
# than read through the wrong addresses.
@strict_contract AbstractQuantFormat "A GGUF quantization format AnviLLM can dispatch a kernel for." begin
    block_elems(::Self)::Int => "values per quantization block"
    block_bytes(::Self)::Int => "bytes per quantization block"
    matvec_gather!(::Self, ::DenseVec, ::DenseVec, ::DenseVec, ::DenseVec, ::Integer, ::Integer, ::Integer)::Nothing => "y[:, slot] := W[ids[slot]]' * x, for every slot"
    matvec_gather_routed!(::Self, ::DenseVec, ::DenseVec, ::DenseVec, ::DenseVec, ::DenseVec, ::DenseVec, ::Integer, ::Integer, ::Integer)::Nothing => "as matvec_gather!, each slot prescaled by a routing weight and summed across slots into yout"
    :optional
    matvec_gather2!(::Self, ::DenseVec, ::DenseVec, ::DenseVec, ::DenseVec, ::DenseVec, ::DenseVec, ::Integer, ::Integer, ::Integer)::Nothing => "matvec_gather! for two same-format weight matrices sharing one activation load"
end

@verify Q4KFormat
@verify Q5KFormat
@verify Q6KFormat
@verify Q4_0Format
@verify Q8_0Format
@verify F32Format
@verify BF16Format
@verify F16Format
@verify Q4_1Format
@verify Q5_0Format
@verify Q5_1Format
@verify Q2KFormat
@verify Q3KFormat
@verify IQ4_NLFormat
@verify IQ4_XSFormat
@verify MXFP4Format
@verify TQ1_0Format
@verify TQ2_0Format
@verify IQ2_XXSFormat
@verify IQ2_XSFormat
@verify IQ2_SFormat
@verify IQ3_XXSFormat
@verify IQ3_SFormat
@verify IQ1_SFormat
@verify IQ1_MFormat
@verify FQ4_G256Format

"""
    AbstractTokenizer

Supertype of text tokenizers: text to token ids and back, as the model's reference
implementation produces them. A new tokenizer kind implements the
TypeContracts `@strict_contract` below.
"""
abstract type AbstractTokenizer end

function tokenize! end
function detokenize! end
function is_eog end

# `tokenize!` and `detokenize!` write into caller-owned buffers so that tokenizing a prompt
# or streaming generated text costs no allocation once the buffers and the tokenizer's
# caches are warm; `@verify_strict` checks that, and type stability, on representative
# calls (test/tokenizer_tests.jl).
@strict_contract AbstractTokenizer "A text tokenizer: text to token ids and back." begin
    tokenize!(::Vector{Int32}, ::Self, ::String)::Vector{Int32} => "append BOS and the token ids of the text"
    detokenize!(::Vector{UInt8}, ::Self, ::Vector{Int32})::Vector{UInt8} => "append the text of the token ids, as bytes"
    is_eog(::Self, ::Int32)::Bool => "whether the token ends generation"
end

# `@strict_contract` defines `TypeContracts._contract_specs` methods here, which build the
# contract's method list when it is verified.
@strict_exempt TypeContracts._contract_specs reason = "builds a contract's method list when it is verified"
