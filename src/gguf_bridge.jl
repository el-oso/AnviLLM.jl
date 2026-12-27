# A weight's bytes as `pieces`: views of the file's mapped bytes, to be laid end to end.
# They are copied once into a host vector (`host_weights`), or through small reused host
# buffers to the device (`upload`).

# The tensor `name`'s bytes, ggml type, format, `K` and `M`. Throws `ArgumentError` naming
# the tensor when AnviLLM has no kernel for its type.
function tensor_layout(f::GGUFForge.GGUFFile, name::AbstractString)
    meta = GGUFForge.tensor_meta(f, name)
    fmt = quant_format(meta.dtype)
    isnothing(fmt) &&
        throw(ArgumentError(lazy"AnviLLM has no kernel for ggml type $(meta.dtype) (tensor $name)"))
    return GGUFForge.raw_tensor_bytes(f, name), meta.dtype, fmt, meta.dims[end], meta.dims[end - 1]
end

"""
    check_formats(f::GGUFForge.GGUFFile)

Throws `ArgumentError` naming the first tensor of `f` whose ggml type AnviLLM has no kernel
for, and that type; nothing when every tensor can be loaded.
"""
function check_formats(f::GGUFForge.GGUFFile)
    for name in GGUFForge.tensor_names(f)
        dtype = GGUFForge.tensor_meta(f, name).dtype
        isnothing(quant_format(dtype)) &&
            throw(ArgumentError(lazy"AnviLLM has no kernel for ggml type $dtype (tensor $name)"))
    end
    return nothing
end

# The tensors `names` as the pieces of one weight of `sum(Ms)` rows per expert: expert
# `e`'s bytes of `names[1]`, then of `names[2]`, and so on.
function fused_pieces(f::GGUFForge.GGUFFile, names)
    isempty(names) && throw(ArgumentError("no tensors to fuse"))
    parts = [tensor_layout(f, n) for n in names]
    raw1, dt, fmt, K, M1 = first(parts)
    ne = n_experts(fmt, raw1, K, M1)
    for (n, (raw, d, _, k, m)) in zip(names, parts)
        d === dt && k == K && n_experts(fmt, raw, k, m) == ne ||
            throw(ArgumentError(lazy"cannot fuse $n ($d, K = $k) with $(first(names)) ($dt, K = $K, $ne experts)"))
    end
    pieces = typeof(raw1)[]
    for e in 0:(ne - 1), (raw, _, _, _, _) in parts
        len = length(raw) ÷ ne
        push!(pieces, view(raw, (e * len + 1):((e + 1) * len)))
    end
    return pieces, dt, fmt, K, [p[5] for p in parts]
end

# The rows `rows` (0-based, in the order wanted) of the `M`-row tensor `raw`, as pieces:
# one per run of consecutive rows.
function row_pieces(raw, M, rows)
    len = length(raw) ÷ M
    pieces = typeof(view(raw, 1:0))[]
    j = firstindex(rows)
    while j <= lastindex(rows)
        k = j
        while k < lastindex(rows) && rows[k + 1] == rows[k] + 1
            k += 1
        end
        push!(pieces, view(raw, (rows[j] * len + 1):((rows[k] + 1) * len)))
        j = k + 1
    end
    return pieces
end

# Drops the whole pages of `bytes` (a view of the mapped file) that a weight copy has finished
# reading from the page cache, which a job-wide memory limit charges to it; a page is read again
# from the file if touched later. Pages the range shares with a neighboring tensor stay, and so do
# pages another mapping holds. A kernel without `MADV_PAGEOUT` (before Linux 5.4) keeps them.
function release_pages!(bytes::AbstractVector{UInt8})
    page = 4096
    p = UInt(pointer(bytes))
    lo = cld(p, page) * page
    hi = (p + length(bytes)) ÷ page * page
    hi > lo || return nothing
    r = ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), Ptr{Cvoid}(lo), hi - lo, 21)
    if r != 0
        # EINVAL: the kernel has no MADV_PAGEOUT, a hint only; any other error is a real failure.
        Libc.errno() == Libc.EINVAL || throw(SystemError("madvise(MADV_PAGEOUT) of a weight tensor", Libc.errno()))
        @warn "madvise(MADV_PAGEOUT) is not supported; weight file pages stay in the page cache" maxlog = 1
    end
    return nothing
end

# `pieces` end to end in a host vector of `T`.
function host_weights(::Type{T}, pieces) where {T}
    nbytes = sum(length, pieces)
    iszero(nbytes % sizeof(T)) || throw(ArgumentError(lazy"$nbytes bytes are not a whole number of $T"))
    w = Vector{T}(undef, nbytes ÷ sizeof(T))
    off = 0
    for p in pieces
        GC.@preserve w p unsafe_copyto!(Ptr{UInt8}(pointer(w)) + off, pointer(p), length(p))
        off += length(p)
        release_pages!(p)
    end
    return w
end

"""
    WeightLoader(to_device; deferred = false, staging = STAGING_BYTES, offload = nothing, rope = NO_ROPE_SCALING, rope_md = nothing,
                 loops = nothing, loops_max = nothing, loop_kv = nothing)

What a recipe moves weights to the device with: called as `to_device` for small arrays,
and given to `upload` for the weights. `upload` allocates each weight on the device and
copies it from the file through two reused host buffers of `staging` bytes, a multiple of
the weights' element sizes. The file's mapped pages are never the source of a device copy:
such copies stalled processes that loaded models one after another (DESIGN.md, "Startup").
With `deferred`, it only allocates and records the copy, for `copy_weights!`. It keeps every array it
allocates (`allocated`), so that a failed load can free them. With `offload` (an
[`ExpertOffload`](@ref) and its plan), a recipe that supports it keeps the experts in host memory.
With `rope`, a [`RopeScaling`](@ref), recipes scale the rotary embedding as it says.
With `rope_md`, the GGUF metadata a draft head takes its `rope.*` keys from (the main model's, as llama.cpp's next-token-prediction block uses the model's hparams) in place of its own file's.
`loops`, `loops_max` and `loop_kv` are a looped model's options (`load_model`), read by its recipe with `loop_options`.
"""
struct WeightLoader{D}
    to_device::D
    staging::NTuple{2, Vector{UInt8}}
    copies::Vector{Any}
    allocated::Vector{Any}
    deferred::Bool
    offload::Any
    rope::RopeScaling
    rope_md::Any
    loops::Union{Nothing, Int}
    loops_max::Union{Nothing, Int}
    loop_kv::Union{Nothing, Symbol}
end
# A device array type is a value of `UnionAll`; the loader's parameter is `Type{T}` so that
# `to_device(...)` infers to the array type.
WeightLoader(to_device; kwargs...) = WeightLoader{typeof(to_device)}(to_device; kwargs...)
WeightLoader(to_device::Type{T}; kwargs...) where {T} = WeightLoader{Type{T}}(to_device; kwargs...)
WeightLoader{D}(
    to_device; deferred::Bool = false, staging::Integer = STAGING_BYTES, offload = nothing, rope::RopeScaling = NO_ROPE_SCALING, rope_md = nothing,
    loops::Union{Nothing, Integer} = nothing, loops_max::Union{Nothing, Integer} = nothing, loop_kv::Union{Nothing, Symbol} = nothing,
) where {D} =
    WeightLoader{D}(to_device, (Vector{UInt8}(undef, staging), Vector{UInt8}(undef, staging)), Any[], Any[], deferred, offload, rope, rope_md, loops, loops_max, loop_kv)

# The offload a loader (or other `to_device`) carries, as `(offload, plan)`, or `nothing`.
offload_of(l::WeightLoader) = l.offload
offload_of(::Any) = nothing
rope_of(l::WeightLoader) = l.rope
rope_md_of(l::WeightLoader) = l.rope_md
rope_md_of(::Any) = nothing
# The loop options a loader carries for a looped model (`loops`, `loops_max`, `loop_kv`), each `nothing` when not given.
loop_options(l::WeightLoader) = (; l.loops, l.loops_max, l.loop_kv)
loop_options(::Any) = (loops = nothing, loops_max = nothing, loop_kv = nothing)

function (l::WeightLoader)(x)
    a = l.to_device(x)
    push!(l.allocated, a)
    return a
end

# A multiple of every weight element size (as is 8, the smallest staging size).
const STAGING_BYTES = 64 << 20

# `pieces` end to end in a device array of `T`, made by `similar` on `to_device(T[])`.
upload(to_device, ::Type{T}, pieces) where {T} =
    upload(WeightLoader(to_device; staging = clamp(sum(length, pieces), 8, STAGING_BYTES)), T, pieces)

function upload(l::WeightLoader, ::Type{T}, pieces) where {T}
    nbytes = sum(length, pieces)
    iszero(nbytes % sizeof(T)) || throw(ArgumentError(lazy"$nbytes bytes are not a whole number of $T"))
    for p in pieces
        iszero(length(p) % sizeof(T)) || throw(ArgumentError(lazy"a piece of $(length(p)) bytes is not a whole number of $T"))
    end
    dst = similar(l.to_device(T[]), nbytes ÷ sizeof(T))
    push!(l.allocated, dst)
    l.deferred ? push!(l.copies, (dst, pieces)) : copy_pieces!(l, dst, pieces)
    return dst
end

# Copies `pieces` into `dst` in chunks the size of the staging buffers, through each
# buffer in turn: a chunk is copied into a buffer while the previous one is
# on its way to the device, and the device copy that last read a buffer has finished
# before the buffer is refilled (the synchronization before each device copy).
function copy_pieces!(l::WeightLoader, dst::AbstractVector{T}, pieces) where {T}
    backend = get_backend(dst)
    pos = firstindex(dst)
    k = 0
    chunk = length(first(l.staging))
    for p in pieces, off in 0:chunk:(length(p) - 1)
        nb = min(chunk, length(p) - off)
        buf = l.staging[k % 2 + 1]
        GC.@preserve buf p unsafe_copyto!(pointer(buf), pointer(p) + off, nb)
        release_pages!(view(p, (off + 1):(off + nb)))
        KernelAbstractions.synchronize(backend)
        n = nb ÷ sizeof(T)
        copyto!(dst, pos, unsafe_wrap(Array, Ptr{T}(pointer(buf)), n), 1, n)
        pos += n
        k += 1
    end
    KernelAbstractions.synchronize(backend)
    return dst
end

# Runs the copies a deferred loader recorded.
function copy_weights!(l::WeightLoader)
    for (dst, pieces) in l.copies
        copy_pieces!(l, dst, pieces)
    end
    empty!(l.copies)
    return nothing
end

"""
    load_expert_weights(f::GGUFForge.GGUFFile, name::AbstractString) -> (weights, dtype, K, M)

Host-resident weight data for one GGUF tensor (an `ffn_*_exps` expert-gathered tensor, or
an ordinary dense tensor used as the NE=1 case with a single-entry `ids`), read through
`GGUFForge.raw_tensor_bytes` rather than any model-specific extraction step. `weights` is
a plain CPU `Vector` of the tensor's format's `weight_eltype` (see
[`quant_format`](@ref)), copied once out of the file's mmap; the caller moves it onto
whichever `KernelAbstractions` backend it is dispatching to (e.g. `ROCArray(weights)`).
`K` and `M` come from the tensor's own GGUF dims, not a caller-supplied constant; the
expert count is `n_experts(format, weights, K, M)`. Throws `ArgumentError` naming the
tensor when AnviLLM has no kernel for its ggml type.
"""
function load_expert_weights(f::GGUFForge.GGUFFile, name::AbstractString)
    raw, dt, fmt, K, M = tensor_layout(f, name)
    return host_weights(weight_eltype(fmt), (raw,)), dt, K, M
end

"""
    load_fused_weights(f::GGUFForge.GGUFFile, names) -> (weights, dtype, K, Ms)

The tensors `names`, which must share a ggml type, `K` and expert count, as one weight
matrix of `sum(Ms)` rows per expert: expert `e`'s rows of `names[1]`, then its rows of
`names[2]`, and so on. One matvec with `M = sum(Ms)` computes all of them, launching once
instead of once per tensor; this is for tensors that read the same input (attention q/k/v,
FFN gate/up). Slot `s`'s output of `names[j]` is
`y[s * sum(Ms) + sum(Ms[1:j-1]) .+ (1:Ms[j])]`, equal to that tensor's own matvec. Throws
`ArgumentError` naming the tensors when they differ in type, `K` or expert count.
"""
function load_fused_weights(f::GGUFForge.GGUFFile, names)
    pieces, dt, fmt, K, Ms = fused_pieces(f, names)
    return host_weights(weight_eltype(fmt), pieces), dt, K, Ms
end
