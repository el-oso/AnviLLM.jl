# Split GGUF files: a model written as `<name>-00001-of-0000N.gguf` ... `-0000N-of-0000N.gguf`.
# Shard 1 holds the metadata; every shard holds some tensors and the keys `split.no` (0-based
# shard number), `split.count` and (shard 1) `split.tensors.count`, as llama.cpp's loader reads
# them (`src/llama-model-loader.cpp`).

"""
    ShardedBytes(shards)

The tensor-data sections of several GGUF shards laid end to end as one byte vector. A view
of a range inside one shard is a view of that shard's bytes (the same type as a
single file's), so tensors read from a split file exactly as from a single one.
"""
struct ShardedBytes{S <: AbstractVector{UInt8}} <: AbstractVector{UInt8}
    shards::Vector{S}
    starts::Vector{Int}     # 0-based offset of each shard's first byte in the whole
    total::Int
end

function ShardedBytes(shards::Vector{S}) where {S}
    starts = cumsum([0; length.(shards)[1:(end - 1)]])
    return ShardedBytes{S}(shards, starts, sum(length, shards))
end

Base.size(b::ShardedBytes) = (b.total,)
Base.IndexStyle(::Type{<:ShardedBytes}) = IndexLinear()

# The shard holding the 0-based byte `i`.
function shard_of(b::ShardedBytes, i::Integer)
    0 <= i < b.total || throw(BoundsError(b, i + 1))
    return searchsortedlast(b.starts, i)
end

function Base.getindex(b::ShardedBytes, i::Int)
    k = shard_of(b, i - 1)
    return b.shards[k][i - b.starts[k]]
end

function Base.view(b::ShardedBytes, r::AbstractUnitRange{<:Integer})
    isempty(r) && return view(first(b.shards), 1:0)
    k = shard_of(b, first(r) - 1)
    last(r) <= b.starts[k] + length(b.shards[k]) ||
        throw(ArgumentError(lazy"bytes $(first(r)):$(last(r)) of a split GGUF cross the end of shard $k"))
    return view(b.shards[k], (first(r) - b.starts[k]):(last(r) - b.starts[k]))
end

const SPLIT_NAME = r"^(.*)-(\d{5})-of-(\d{5})\.gguf$"

"""
    read_split_gguf(path) -> GGUFForge.GGUFFile

`GGUFForge.read_gguf(path)`, and when the file is shard 1 of a split model (`split.count > 1`)
the whole model: the other shards are the files `<prefix>-0000K-of-0000N.gguf` beside it, and
the result holds every shard's tensors as one namespace (metadata from shard 1). Throws
`ArgumentError` for a shard that is not the first, a name that is not
`<prefix>-0000K-of-0000N.gguf`, a missing shard, a shard whose `split.no` or `split.count`
disagrees with its position, a tensor in two shards, or a tensor total different from
shard 1's `split.tensors.count`.
"""
function read_split_gguf(path::AbstractString)
    first_shard = GGUFForge.read_gguf(path)
    md = first_shard.metadata
    count = Int(get(md, "split.count", 1))
    count > 1 || return first_shard
    no = Int(get(md, "split.no", -1))
    iszero(no) || throw(ArgumentError(lazy"$path is shard $(no + 1) of $count; open the first shard"))
    m = match(SPLIT_NAME, basename(path))
    isnothing(m) && throw(ArgumentError(lazy"$path is a split GGUF (split.count = $count) but its name is not <prefix>-00001-of-$(lpad(count, 5, '0')).gguf"))
    (parse(Int, m[2]) == 1 && parse(Int, m[3]) == count) ||
        throw(ArgumentError(lazy"$path is named shard $(m[2]) of $(m[3]), but its metadata says shard 1 of $count"))
    dir = dirname(path)
    shards = Any[first_shard]
    for k in 2:count
        p = joinpath(dir, string(m[1], '-', lpad(k, 5, '0'), "-of-", lpad(count, 5, '0'), ".gguf"))
        isfile(p) || throw(ArgumentError(lazy"shard $k of $count is missing: $p"))
        s = GGUFForge.read_gguf(p)
        sno, scount = get(s.metadata, "split.no", nothing), get(s.metadata, "split.count", nothing)
        scount == count && sno == k - 1 ||
            throw(ArgumentError(lazy"$p has split.no = $sno and split.count = $scount; expected $(k - 1) and $count"))
        s.alignment == first_shard.alignment ||
            throw(ArgumentError(lazy"$p has alignment $(s.alignment), shard 1 has $(first_shard.alignment)"))
        push!(shards, s)
    end
    data = ShardedBytes([s.data for s in shards])
    infos = GGUFForge.GGUFTensorInfo[]
    for (s, start) in zip(shards, data.starts), t in s.tensor_infos
        push!(infos, GGUFForge.GGUFTensorInfo(t.name, t.dims, t.ggml_type, t.offset + UInt64(start)))
    end
    index = Dict{String, Int}()
    for (i, t) in pairs(infos)
        haskey(index, t.name) && throw(ArgumentError(lazy"tensor $(t.name) is in more than one shard of $path"))
        index[t.name] = i
    end
    n = get(md, "split.tensors.count", nothing)
    isnothing(n) || n == length(infos) ||
        throw(ArgumentError(lazy"the shards of $path hold $(length(infos)) tensors; split.tensors.count says $n"))
    return GGUFForge.GGUFFile(md, infos, index, data, first_shard.alignment)
end
