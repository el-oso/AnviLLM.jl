# Which experts a model's mixture-of-experts layers choose, counted over a calibration run and kept in a
# `NAME.experts.toml` file beside the GGUF file the counts belong to.

# The `LatentMoE` blocks of `m` in layer order; a layer is a tuple of sublayers.
function moe_blocks(m::Model)
    blocks = LatentMoE[]
    for (k, j) in m.order, s in m.kinds[k][j]
        s isa Sublayer && s.block isa NCBlock && s.block.ffn isa LatentMoE && push!(blocks, s.block.ffn)
    end
    return blocks
end

# The tensors of `f` that hold experts, by name.
expert_tensor_infos(f::GGUFForge.GGUFFile) = sort!(filter(t -> occursin("_exps.", t.name), f.tensor_infos); by = t -> t.name)

# The `(layers, experts)` of the routed layers the model runs: the blocks with `ffn_up_exps.weight`, but not the
# next-token-prediction blocks at the end.
function calibration_shape(f::GGUFForge.GGUFFile)
    md = f.metadata
    nl = Int(qwen35_key(md, "block_count")) - Int(qwen35_key(md, "nextn_predict_layers", 0))
    ups = [t for t in f.tensor_infos if (mt = match(r"^blk\.(\d+)\.ffn_up_exps\.weight$", t.name); !isnothing(mt) && parse(Int, mt[1]) < nl)]
    isempty(ups) && throw(ArgumentError("the file has no ffn_up_exps.weight tensor in its first $nl blocks"))
    experts = unique(last(t.dims) for t in ups)
    length(experts) == 1 || throw(ArgumentError(lazy"the layers' expert counts differ: $experts"))
    return (length(ups), only(experts))
end

# FNV-1a (64 bits) of the names, shapes and types of the expert tensors, in hexadecimal: a file of another model
# or quantization has a different one.
function tensor_data_hash(f::GGUFForge.GGUFFile)
    h = 0xcbf29ce484222325
    for t in expert_tensor_infos(f), b in codeunits("$(t.name) $(t.dims) $(t.ggml_type);")
        h = (h ⊻ b) * 0x00000100000001b3
    end
    return string(h; base = 16, pad = 16)
end

"""
    calibration_path(gguf_path) -> String

The calibration file of a GGUF file: `NAME.experts.toml` beside it.
"""
calibration_path(gguf_path::AbstractString) = string(first(splitext(gguf_path)), ".experts.toml")

"""
    record_expert_counts(m::Model, prompts; tokens = 4096, tokenizer) -> Matrix{Int}

How often each expert of each routed layer (rows in layer order, columns the experts) is chosen over `tokens` greedily
generated positions per prompt. `prompts` are token-id vectors, or strings that `tokenizer` (a [`GGUFTokenizer`](@ref))
encodes. The prompt's own positions are not counted, only the steps that run a generated token. Every expert of `m` must
be on the device.
"""
function record_expert_counts(m::Model, prompts::AbstractVector{<:AbstractVector{<:Integer}}; tokens::Integer = 4096, to_device = x -> copyto!(similar(m.ids0, eltype(x), size(x)), x))
    isnothing(m.offload) || throw(ArgumentError("record_expert_counts needs every expert on the device"))
    blocks = moe_blocks(m)
    isempty(blocks) && throw(ArgumentError("the model has no mixture-of-experts layer"))
    tokens >= 1 || throw(ArgumentError(lazy"tokens = $tokens must be positive"))
    counts = zeros(Int, length(blocks), blocks[1].router.M)
    for p in prompts
        isempty(p) && throw(ArgumentError("a prompt has no tokens"))
        st = ModelState(m, to_device; nctx = length(p) + tokens + 1, graphs = false)
        try
            for (pos, t) in enumerate(p)
                forward!(st, m, Int32(t), pos - 1)
            end
            greedy!(st)
            foreach(b -> count_experts!(b, true), blocks)
            for i in 0:(tokens - 1)
                forward!(st, m, Int32(only(Array(st.row))), length(p) + i)
                greedy!(st)
            end
            for (l, b) in enumerate(blocks)
                counts[l, :] .+= expert_counts(b)
            end
        finally
            foreach(b -> count_experts!(b, false), blocks)
            release!(st)
        end
    end
    return counts
end

function record_expert_counts(m::Model, prompts::AbstractVector{<:AbstractString}; tokenizer, kwargs...)
    return record_expert_counts(m, [tokenize(tokenizer, p) for p in prompts]; kwargs...)
end

function check_counts(f, counts)
    shape = calibration_shape(f)
    size(counts) == shape || throw(DimensionMismatch(lazy"the counts are $(size(counts, 1)) layers × $(size(counts, 2)) experts; the file's routed layers are $(shape[1]) × $(shape[2])"))
    return nothing
end

"""
    write_calibration(path, f::GGUFFile, counts) -> path

Writes `counts` (layers × experts, from [`record_expert_counts`](@ref)) as TOML with the keys `file_size` (bytes of the
file's tensor data), `tensor_data_hash`, `layers`, `experts` and `counts` (one array per layer).
"""
function write_calibration(path::AbstractString, f::GGUFForge.GGUFFile, counts::AbstractMatrix{<:Integer})
    check_counts(f, counts)
    d = Dict{String, Any}(
        "file_size" => length(f.data), "tensor_data_hash" => tensor_data_hash(f),
        "layers" => size(counts, 1), "experts" => size(counts, 2), "counts" => [Int.(counts[l, :]) for l in axes(counts, 1)],
    )
    open(io -> TOML.print(io, d), path, "w")
    return path
end

"""
    read_calibration(path, f::GGUFFile; model_path) -> Matrix{Int}

The counts of a calibration file, which must be the one of `f` (read from `model_path`, which error messages name): another model, quantization or shape is an error.
"""
@strict_exempt reason = "reads the calibration file, whose TOML values are untyped" function read_calibration(path::AbstractString, f::GGUFForge.GGUFFile; model_path::AbstractString)
    d = TOML.parsefile(path)
    key(k) = haskey(d, k) ? d[k] : throw(ArgumentError(lazy"$path has no key $k"))
    want = (length(f.data), tensor_data_hash(f))
    got = (key("file_size"), key("tensor_data_hash"))
    got == want || throw(ArgumentError(lazy"$path belongs to another file than $model_path: it has file_size $(got[1]) and tensor_data_hash $(got[2]); the model file has $(want[1]) and $(want[2]). Record the counts again for this file."))
    rows = key("counts")
    counts = reduce(vcat, (permutedims(Int.(r)) for r in rows))
    layers, experts = key("layers"), key("experts")
    size(counts) == (layers, experts) || throw(DimensionMismatch(lazy"$path: counts are $(size(counts, 1)) × $(size(counts, 2)); the file says $layers × $experts"))
    check_counts(f, counts)
    return counts
end
