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
    experts = unique(t.dims[3] for t in ups)  # [rows, columns, experts] with any trailing 1s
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
    record_expert_counts(m::Model, prompts; tokens = 4096, tokenizer, head = nothing, nmax = 1) -> Matrix{Int}

How often each expert of each routed layer (rows in layer order, columns the experts) is chosen over `tokens` greedily
generated positions per prompt. `prompts` are token-id vectors, or strings that `tokenizer` (a [`GGUFTokenizer`](@ref))
encodes. The prompt's own positions are not counted, only the steps that run a generated token. The experts of `m` may be offloaded: the tally reads the routed ids, wherever the weights live.

With `head`, a [`DraftHead`](@ref) of `m`, each prompt is decoded once more by a [`Speculator`](@ref) with `nmax` drafts per
cycle until it has at least `tokens` tokens, and the experts the head's layers choose there (every row and draft step the
head runs) are rows after the model's. Those rows are scaled by the model's generated tokens over the speculator's, so
that, like the model's rows, they count choices per generated token: the expert store then ranks both per byte.
"""
function record_expert_counts(
        m::Model, prompts::AbstractVector{<:AbstractVector{<:Integer}}; tokens::Integer = 4096, head::Union{Nothing, DraftHead} = nothing,
        nmax::Integer = 1, to_device = x -> copyto!(similar(m.ids0, eltype(x), size(x)), x),
    )
    blocks = moe_blocks(m)
    isempty(blocks) && throw(ArgumentError("the model has no mixture-of-experts layer"))
    tokens >= 1 || throw(ArgumentError(lazy"tokens = $tokens must be positive"))
    nmax >= 1 || throw(ArgumentError(lazy"nmax = $nmax must be positive"))
    heads = isnothing(head) ? LatentMoE[] : moe_blocks(head.model)
    isnothing(head) || !isempty(heads) || throw(ArgumentError("the draft head has no mixture-of-experts layer"))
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
    isnothing(head) && return counts
    hc, generated = head_counts(m, head, heads, prompts, tokens, nmax, to_device)
    return vcat(counts, per_model_tokens(hc, generated, tokens * length(prompts)))::Matrix{Int}
end

# Head counts `hc` over `generated` speculated tokens, scaled to the model's `n` generated tokens and rounded to the nearest
# count.
per_model_tokens(hc, generated, n) = div.(2 .* hc .* n .+ generated, 2 * generated)

# The experts the layers `heads` of `head` choose while a speculator with `nmax` drafts per cycle decodes at least `tokens`
# tokens after each prompt, and the number of tokens its cycles decoded in all.
function head_counts(m, head, heads, prompts, tokens, nmax, to_device)
    hc = zeros(Int, length(heads), heads[1].router.M)
    generated = 0
    # A cycle's head rows: the tokens kept, the target's own and the last token of the cycle before.
    chunk = max(nmax + 2, COLS_MAX)
    for p in prompts
        nctx = length(p) + tokens + nmax + 2
        st = ModelState(m, to_device; nctx, chunk, graphs = false)
        ds = sp = nothing
        try
            ds = DraftState(head, to_device; nctx, chunk)
            sp = Speculator(m, head, st, ds; nmax)
            start!(sp, p)
            foreach(b -> count_experts!(b, true), heads)
            g = 0
            while g < tokens
                g += length(cycle!(sp))
            end
            generated += g
            for (l, b) in enumerate(heads)
                hc[l, :] .+= expert_counts(b)
            end
        finally
            foreach(b -> count_experts!(b, false), heads)
            isnothing(sp) || release!(sp)
            isnothing(ds) || release!(ds)
            release!(st)
        end
    end
    return hc, generated::Int
end

function record_expert_counts(m::Model, prompts::AbstractVector{<:AbstractString}; tokenizer, kwargs...)
    return record_expert_counts(m, [tokenize(tokenizer, p) for p in prompts]; kwargs...)
end

# The routed layers of the next-token-prediction blocks of `f`, which a calibration may count after the model's own.
function head_rows(f::GGUFForge.GGUFFile)
    md = f.metadata
    nall = Int(qwen35_key(md, "block_count"))
    nextn = Int(qwen35_key(md, "nextn_predict_layers", 0))
    return count(L -> !isnothing(expert_tensors(f, L)), (nall - nextn):(nall - 1))::Int
end

function check_counts(f, counts)
    shape = calibration_shape(f)
    nh = head_rows(f)
    size(counts, 2) == shape[2] && size(counts, 1) in (shape[1], shape[1] + nh) || throw(
        DimensionMismatch(
            lazy"the counts are $(size(counts, 1)) layers × $(size(counts, 2)) experts; the file's routed layers are $(shape[1]) × $(shape[2])" *
                (iszero(nh) ? "" : lazy", or $(shape[1] + nh) × $(shape[2]) with its draft head's"),
        ),
    )
    return nothing
end

"""
    write_calibration(path, f::GGUFFile, counts; nmax = nothing) -> path

Writes `counts` (layers × experts, from [`record_expert_counts`](@ref)) as TOML with the keys `file_size` (bytes of the
file's tensor data), `tensor_data_hash`, `layers`, `experts` and `counts` (one array per layer of the model's own). Rows of
the draft head's layers after those (`record_expert_counts` with a `head`) go to `head_counts`, and `nmax`, the drafts per
cycle they were counted with, to `head_nmax`; it is required with them and refused without them.
"""
function write_calibration(path::AbstractString, f::GGUFForge.GGUFFile, counts::AbstractMatrix{<:Integer}; nmax::Union{Nothing, Integer} = nothing)
    check_counts(f, counts)
    L = first(calibration_shape(f))
    rows(r) = [Int.(counts[l, :]) for l in r]
    d = Dict{String, Any}(
        "file_size" => length(f.data), "tensor_data_hash" => tensor_data_hash(f),
        "layers" => L, "experts" => size(counts, 2), "counts" => rows(1:L),
    )
    head = size(counts, 1) > L
    head == !isnothing(nmax) || throw(ArgumentError(head ? "the draft head's counts need the nmax they were counted with" : "nmax is that of the draft head's counts, and there are none"))
    head && (nmax >= 1 || throw(ArgumentError(lazy"nmax = $nmax must be positive")))
    head && (d["head_counts"] = rows((L + 1):size(counts, 1)); d["head_nmax"] = Int(nmax))
    open(io -> TOML.print(io, d), path, "w")
    return path
end

"""
    read_calibration(path, f::GGUFFile; model_path, mtp = false, nmax = nothing) -> Matrix{Int}

The counts of a calibration file, which must be the one of `f` (read from `model_path`, which error messages name): another
model, quantization or shape is an error. With `mtp`, the rows of the draft head's layers follow, the file's `head_counts`;
a file without them is an `ArgumentError`, and so is one whose `head_nmax` is not `nmax` (unless `nothing`): the head's
counts per generated token depend on the drafts per cycle.
"""
@strict_exempt reason = "reads the calibration file, whose TOML values are untyped" function read_calibration(path::AbstractString, f::GGUFForge.GGUFFile; model_path::AbstractString, mtp::Bool = false, nmax::Union{Nothing, Integer} = nothing)
    d = TOML.parsefile(path)
    key(k) = haskey(d, k) ? d[k] : throw(ArgumentError(lazy"$path has no key $k"))
    want = (length(f.data), tensor_data_hash(f))
    got = (key("file_size"), key("tensor_data_hash"))
    got == want || throw(ArgumentError(lazy"$path belongs to another file than $model_path: it has file_size $(got[1]) and tensor_data_hash $(got[2]); the model file has $(want[1]) and $(want[2]). Record the counts again for this file."))
    matrix(rows) = reduce(vcat, (permutedims(Int.(r)) for r in rows))
    counts = matrix(key("counts"))
    layers, experts = key("layers"), key("experts")
    size(counts) == (layers, experts) || throw(DimensionMismatch(lazy"$path: counts are $(size(counts, 1)) × $(size(counts, 2)); the file says $layers × $experts"))
    check_counts(f, counts)
    mtp || return counts
    nh = head_rows(f)
    nh > 0 || throw(ArgumentError(lazy"mtp: $model_path has no next-token-prediction block with experts"))
    haskey(d, "head_counts") || throw(
        ArgumentError(
            lazy"$path has no counts of the draft head's experts (head_counts), which expert_mtp ranks them by: record them with the head " *
                "(record_expert_counts with head; bench/nano/accept.jl calibrate with MTP=1)",
        ),
    )
    fn = key("head_nmax")
    isnothing(nmax) || fn == nmax || throw(
        ArgumentError(
            lazy"$path counted the draft head's experts with $fn drafts per cycle, and the head drafts $nmax: record them again with " *
                lazy"nmax = $nmax (bench/nano/accept.jl: NMAX=$nmax), or draft $fn",
        ),
    )
    counts = vcat(counts, matrix(d["head_counts"]))
    check_counts(f, counts)
    size(counts, 1) == layers + nh || throw(DimensionMismatch(lazy"$path: head_counts has $(size(counts, 1) - layers) rows; the draft head has $nh routed layers"))
    return counts
end

# --- The tiers of an offloaded model's experts --------------------------------------------------------------------
#
# Every expert of every routed layer is in one of three places: a slot of the device that stays filled (static), a record
# in a pinned host buffer (host), or only in the file (disk), where a miss reads it into one of a few staging buffers
# (`DiskReader`, src/offload.jl). Experts are ranked across all layers by the calls they received per byte; the static set
# takes the top, the host tier the next, the disk tier the rest.

const TIER_STATIC, TIER_HOST, TIER_DISK = Int8(1), Int8(2), Int8(3)

"""
    HostSrc

An expert in the host tier: `ptr` is its record, the bytes of its gate, up and down matrices one after another.
"""
struct HostSrc
    ptr::Ptr{UInt8}
end

"""
    DiskSrc

An expert in the disk tier: the file offsets of its gate, up and down bytes.
"""
struct DiskSrc
    gate::Int
    up::Int
    down::Int
end

"""
    HOST_TIER_ALLOC

The function `(backend, T, n) -> vector` that allocates the host tier's buffer (`host_alloc`). Tests replace it to make
the allocation fail.
"""
const HOST_TIER_ALLOC = Ref{Any}(host_alloc)

# MiB of disk-tier experts whose pages stay in the page cache unless a load says otherwise: above the 1.7 GiB of distinct
# disk-tier experts that Mistral 5 Nano's decode read in a run of bench/nano/miss_attrib.jl over code and chat prompts.
const DEFAULT_DISK_CACHE_MIB = 2048

# The file and the offset in it of the first byte of `f`'s tensor data, from the process's memory maps: the GGUF reader
# keeps neither.
function data_file_offset(f::GGUFForge.GGUFFile)
    isfile("/proc/self/maps") || throw(ArgumentError("the tiered expert store needs Linux: it finds the model file through /proc/self/maps"))
    p = UInt(pointer(f.data))
    for line in eachline("/proc/self/maps")
        m = match(r"^([0-9a-f]+)-([0-9a-f]+) \S+ ([0-9a-f]+) \S+ (\d+) +(.*)$", line)
        isnothing(m) && continue
        lo, hi = parse(UInt, m[1]; base = 16), parse(UInt, m[2]; base = 16)
        lo <= p < hi || continue
        path = String(m[5])
        (m[4] == "0" || isempty(path) || endswith(path, " (deleted)")) &&
            throw(ArgumentError(lazy"the tensor data is mapped from \"$path\", which is not a file the experts can be read from"))
        return path, Int(parse(UInt, m[3]; base = 16) + (p - lo))
    end
    throw(ArgumentError("the tensor data is not in a memory map of this process"))
end

"""
    ExpertStore(f, counts; backend, vram_static_bytes, host_bytes, staging = 8, mtp = false, disk_cache_bytes = DEFAULT_DISK_CACHE_MIB << 20)

Where the experts of the routed layers of `f` live: `counts` (layers × experts, see [`record_expert_counts`](@ref)) rank
them by calls per byte (ties to the lower layer, then expert); the highest-ranked fill `vram_static_bytes` of the
device (tier `TIER_STATIC`), the next `host_bytes` of a pinned host buffer (`TIER_HOST`, filled by `fill_tiers!`), and
the rest stay in the file (`TIER_DISK`), which a miss reads into one of `staging` pinned buffers. The pages of the disk-tier experts read
most recently, up to `disk_cache_bytes` of them, stay in the page cache so that reading them again is served from memory; an
expert pushed out of those bytes has its pages dropped. The tiers are
prefixes of the ranking: an expert that does not fit ends its tier. `source` says where an expert not in the static set is.
With `mtp`, the layers include the next-token-prediction block's experts, after the model's own; `counts` has a row for it too.
On a backend whose tile products split weights into `Float16` parts (`has_mma_tile`), each BF16 expert is checked with
`check_bf16_range` when its bytes are read from the file: at `fill_tiers!` for the static and host tiers, at each miss
for the disk tier (`bf16` names the checked tensors of each layer).
"""
mutable struct ExpertStore
    backend::Any
    path::String
    io::IOStream
    gate_at::Vector{Int}
    up_at::Vector{Int}
    down_at::Vector{Int}
    gate_len::Vector{Int}
    up_len::Vector{Int}
    down_len::Vector{Int}
    tier::Matrix{Int8}
    host_at::Matrix{Int}
    host::Vector{UInt8}
    staging::Vector{Vector{UInt8}}
    closed::Bool
    bf16::Vector{NTuple{3, Union{Nothing, String}}}
    disk_cache_bytes::Int
    # Disk-tier experts whose pages are kept: (last use, gate, up and down bytes), and their bytes in all.
    cached::Dict{DiskSrc, NTuple{4, Int}}
    cached_bytes::Int
    uses::Int
end

# The tier of each expert of layers whose experts take `bytes[l]` bytes, given `counts[l, e]` calls.
function assign_tiers(counts::AbstractMatrix{<:Integer}, bytes::AbstractVector{<:Integer}, static_bytes::Integer, host_bytes::Integer)
    L, E = size(counts)
    order = [(l, e) for l in 1:L for e in 1:E]
    sort!(order; alg = MergeSort, lt = (a, b) -> widemul(counts[a...], bytes[b[1]]) > widemul(counts[b...], bytes[a[1]]))
    tier = fill(TIER_DISK, L, E)
    phase, used = TIER_STATIC, 0
    for (l, e) in order
        phase == TIER_DISK && break
        b = bytes[l]
        if phase == TIER_STATIC && used + b > static_bytes
            phase, used = TIER_HOST, 0
        end
        if phase == TIER_HOST && used + b > host_bytes
            phase = TIER_DISK
            break
        end
        tier[l, e] = phase
        used += b
    end
    return tier
end

# The lookups `trace[l, e]` (calls of a run) that each tier would serve if the tiers were ranked by `counts`, as
# `(; static, host, disk)`: how a calibration would place a run's experts, for comparing calibrations on the same run.
function simulate_tiers(trace::AbstractMatrix{<:Integer}, counts::AbstractMatrix{<:Integer}, bytes::AbstractVector{<:Integer}, static_bytes::Integer, host_bytes::Integer)
    axes(trace) == axes(counts) || throw(DimensionMismatch(lazy"the trace is $(size(trace)), the counts $(size(counts))"))
    tier = assign_tiers(counts, bytes, static_bytes, host_bytes)
    served(t) = sum(trace[i] for i in eachindex(trace, tier) if tier[i] == t; init = 0)
    return (; static = served(TIER_STATIC), host = served(TIER_HOST), disk = served(TIER_DISK))
end

function ExpertStore(f::GGUFForge.GGUFFile, counts::AbstractMatrix{<:Integer}; backend, vram_static_bytes::Integer, host_bytes::Integer, staging::Integer = 8, mtp::Bool = false, disk_cache_bytes::Integer = DEFAULT_DISK_CACHE_MIB << 20)
    vram_static_bytes >= 0 && host_bytes >= 0 || throw(ArgumentError("the static and host tiers cannot have negative sizes"))
    disk_cache_bytes >= 0 || throw(ArgumentError(lazy"disk_cache_bytes = $disk_cache_bytes must not be negative"))
    staging >= 1 || throw(ArgumentError(lazy"staging = $staging buffers; at least one is needed"))
    blocks, tensors = expert_layers(f; mtp)
    size(counts, 1) == length(tensors) ||
        throw(DimensionMismatch(lazy"the counts have $(size(counts, 1)) layers; the file has $(length(tensors)) routed layers"))
    E = size(counts, 2)
    path, data_off = data_file_offset(f)
    at(t) = isempty(t[1]) ? 0 : data_off + (Int(pointer(t[1])) - Int(pointer(f.data)))
    gate_len, up_len, down_len = (Int[length(t[i][1]) ÷ E for t in tensors] for i in 1:3)
    bytes = gate_len .+ up_len .+ down_len
    tier = assign_tiers(counts, bytes, vram_static_bytes, host_bytes)
    host_at = fill(-1, size(tier))
    nhost = 0
    for l in axes(tier, 1), e in axes(tier, 2)
        tier[l, e] == TIER_HOST || continue
        host_at[l, e] = nhost
        nhost += bytes[l]
    end
    host = UInt8[]
    bufs = Vector{UInt8}[]
    io = open(path)
    try
        # POSIX_FADV_RANDOM: no readahead on this descriptor, so an expert's reads bring in only its own pages, the ones the
        # disk tier's page-cache cap counts and drops.
        rc = ccall(:posix_fadvise, Cint, (Cint, Int64, Int64, Cint), Base.fd(io), 0, 0, 1)
        iszero(rc) || throw(SystemError(lazy"posix_fadvise(RANDOM) of $path", rc))
        if nhost > 0
            host = try
                HOST_TIER_ALLOC[](backend, UInt8, nhost)
            catch err
                throw(ErrorException(lazy"could not allocate the host tier of $nhost bytes ($(Base.format_bytes(nhost))) of pinned memory: $(sprint(showerror, err))"))
            end
        end
        for _ in 1:staging
            push!(bufs, host_alloc(backend, UInt8, maximum(bytes)))
        end
    catch
        foreach(b -> host_free(backend, b), bufs)
        isempty(host) || host_free(backend, host)
        close(io)
        rethrow()
    end
    return ExpertStore(
        backend, path, io, [at(t[1]) for t in tensors], [at(t[2]) for t in tensors], [at(t[3]) for t in tensors],
        gate_len, up_len, down_len, tier, host_at, host, bufs, false, expert_checks(f, blocks, tensors, backend),
        Int(disk_cache_bytes), Dict{DiskSrc, NTuple{4, Int}}(), 0, 0,
    )
end

"""
    source(store, layer, e) -> HostSrc or DiskSrc

Where expert `e` (0-based) of routed layer `layer` (1-based) is read from; a static expert has no source, since it is never evicted.
"""
function source(store::ExpertStore, layer::Integer, e::Integer)
    t = store.tier[layer, e + 1]
    t == TIER_HOST && return HostSrc(pointer(store.host) + store.host_at[layer, e + 1])
    t == TIER_DISK && return DiskSrc(store.gate_at[layer] + e * store.gate_len[layer], store.up_at[layer] + e * store.up_len[layer], store.down_at[layer] + e * store.down_len[layer])
    throw(ArgumentError(lazy"expert $e of layer $layer is in the static set, which is never read again"))
end

# Frees the store's host memory, drops the disk tier's cached pages and closes its file; nothing happens the second time.
function close_store!(store::ExpertStore)
    store.closed && return nothing
    store.closed = true
    foreach(b -> host_free(store.backend, b), store.staging)
    isempty(store.host) || host_free(store.backend, store.host)
    try
        for (src, (_, g, u, d)) in store.cached
            g > 0 && drop_pages!(store, src.gate, g)
            u > 0 && drop_pages!(store, src.up, u)
            drop_pages!(store, src.down, d)
        end
        empty!(store.cached)
        store.cached_bytes = 0
    finally
        close(store.io)
    end
    return nothing
end

# Reads `n` bytes at file offset `off` into `ptr`; a file that ends before them is an error. With `drop`, the pages read are
# dropped from the page cache (`drop_pages!`).
function pread_exact!(store::ExpertStore, ptr::Ptr{UInt8}, n::Integer, off::Integer; drop::Bool)
    fd = Base.fd(store.io)
    done = 0
    while done < n
        r = ccall(:pread, Cssize_t, (Cint, Ptr{UInt8}, Csize_t, Int64), fd, ptr + done, n - done, off + done)
        r < 0 && throw(SystemError(lazy"pread of $(n - done) bytes at offset $(off + done) of $(store.path)", Libc.errno()))
        r == 0 && throw(ErrorException(lazy"short read of $(store.path): $(n - done) of $n bytes at offset $off are missing; the file ends at $(off + done)"))
        done += r
    end
    drop && drop_pages!(store, off, n)
    return nothing
end

# Drops the pages of `n` bytes at file offset `off` from the page cache with posix_fadvise(DONTNEED), the range rounded out
# to whole pages since the kernel keeps a partly covered page. With `keep_first` / `keep_last`, a partly covered first / last
# page stays: a cached neighbor shares it.
function drop_pages!(store::ExpertStore, off::Integer, n::Integer; keep_first::Bool = false, keep_last::Bool = false)
    first_page = off - off % 4096
    keep_first && !iszero(off % 4096) && (first_page += 4096)
    stop = cld(off + n, 4096) * 4096
    keep_last && !iszero((off + n) % 4096) && (stop -= 4096)
    # A length of 0 would advise the whole rest of the file.
    stop > first_page || return nothing
    rc = ccall(:posix_fadvise, Cint, (Cint, Int64, Int64, Cint), Base.fd(store.io), first_page, stop - first_page, 4)
    iszero(rc) || throw(SystemError(lazy"posix_fadvise(DONTNEED) of $(store.path)", rc))
    return nothing
end

# Drops the pages of cached expert `src` (gate, up and down bytes `g`, `u`, `d`), keeping the boundary pages it shares with
# the next or previous expert of the same tensors while that one is cached.
function drop_expert_pages!(store::ExpertStore, src::DiskSrc, g::Integer, u::Integer, d::Integer)
    keep_first = haskey(store.cached, DiskSrc(src.gate - g, src.up - u, src.down - d))
    keep_last = haskey(store.cached, DiskSrc(src.gate + g, src.up + u, src.down + d))
    g > 0 && drop_pages!(store, src.gate, g; keep_first, keep_last)
    u > 0 && drop_pages!(store, src.up, u; keep_first, keep_last)
    drop_pages!(store, src.down, d; keep_first, keep_last)
    return nothing
end

# Reads a disk-tier expert's gate, up and down bytes into `buf`, one after another. Its pages stay in the page cache as one
# of the most recently read `store.disk_cache_bytes`; the least recently read experts beyond those have theirs dropped.
function read_expert!(store::ExpertStore, src::DiskSrc, gate_len::Integer, up_len::Integer, down_len::Integer, buf::AbstractVector{UInt8})
    length(buf) >= gate_len + up_len + down_len || throw(ArgumentError("a staging buffer is smaller than an expert"))
    GC.@preserve buf begin
        p = pointer(buf)
        gate_len > 0 && pread_exact!(store, p, gate_len, src.gate; drop = false)
        up_len > 0 && pread_exact!(store, p + gate_len, up_len, src.up; drop = false)
        pread_exact!(store, p + gate_len + up_len, down_len, src.down; drop = false)
    end
    store.uses += 1
    haskey(store.cached, src) || (store.cached_bytes += gate_len + up_len + down_len)
    store.cached[src] = (store.uses, gate_len, up_len, down_len)
    # A linear search: the cache holds a few thousand experts at most, and each search follows a read from the disk.
    while store.cached_bytes > store.disk_cache_bytes
        old = argmin(k -> first(store.cached[k]), keys(store.cached))
        _, g, u, d = pop!(store.cached, old)
        drop_expert_pages!(store, old, g, u, d)
        store.cached_bytes -= g + u + d
    end
    return nothing
end

# Bytes read from the file at once while the tiers are filled.
const TIER_CHUNK_BYTES = 64 << 20

# Fills the host tier and the device's static slots from the file, layer by layer and tensor by tensor in reads of
# `TIER_CHUNK_BYTES` over runs of experts that are not in the disk tier, dropping each read's pages from the page cache
# afterwards. The static experts' slots (the first static slot of a pool after its list's slots, in layer order) are
# published in the slot table once their copies have finished. `plan` is the offload's plan: `(blocks, layers)`, each layer
# `(gate, up, down, pool)`.
function fill_tiers!(off, store::ExpertStore, plan)
    E = off.E
    backend = off.backend
    layers = plan.layers
    slot_of = zeros(Int, size(store.tier))
    taken = IdDict{Any, Int}()
    for (l, t) in enumerate(layers), e in 1:E
        store.tier[l, e] == TIER_STATIC || continue
        pool = t[4]
        slot_of[l, e] = pool.nslots + (taken[pool] = get(taken, pool, 0) + 1)
    end
    chunk = host_alloc(backend, UInt8, max(TIER_CHUNK_BYTES, 2 * maximum(max.(store.gate_len, store.up_len, store.down_len))))
    try
        for (l, t) in enumerate(layers)
            pool = t[4]
            parts = ((store.gate_at[l], store.gate_len[l], 0), (store.up_at[l], store.up_len[l], store.gate_len[l]), (store.down_at[l], store.down_len[l], store.gate_len[l] + store.up_len[l]))
            for (pi, (at, len, within)) in enumerate(parts)
                len > 0 || continue
                per = max(1, length(chunk) ÷ len)
                e = 0
                while e < E
                    store.tier[l, e + 1] == TIER_DISK && (e += 1; continue)
                    e1 = e
                    while e1 < E && e1 - e < per && store.tier[l, e1 + 1] != TIER_DISK
                        e1 += 1
                    end
                    GC.@preserve chunk begin
                        pread_exact!(store, pointer(chunk), (e1 - e) * len, at + e * len; drop = true)
                        for x in e:(e1 - 1)
                            src = pointer(chunk) + (x - e) * len
                            check_expert_bf16(store.bf16, l, pi, x, src, len)
                            if store.tier[l, x + 1] == TIER_HOST
                                unsafe_copyto!(pointer(store.host) + store.host_at[l, x + 1] + within, src, len)
                            else
                                s = slot_of[l, x + 1]
                                if pi == 3
                                    copy_to_device_async!(pool.down, (s - 1) * pool.down_bytes, src, len)
                                else
                                    copy_to_device_async!(pool.gu, (s - 1) * pool.gu_bytes + within, src, len)
                                end
                            end
                        end
                        stream_sync!(backend)
                    end
                    e = e1
                end
            end
        end
    finally
        # Copies queued before a failure may still be reading the buffer.
        stream_sync!(backend)
        host_free(backend, chunk)
    end
    for l in eachindex(layers), e in 0:(E - 1)
        s = slot_of[l, e + 1]
        iszero(s) && continue
        key = (l - 1) * E + e
        off.slot_of[key + 1] = s
        table_set!(off.mail.tab, key, Int32(s - 1))
    end
    return nothing
end

@strict_exempt :typestable close_store! reason = "frees host vectors through the backend, whose type depends on it"
