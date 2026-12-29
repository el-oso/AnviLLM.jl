# A model is data: a recipe (src/recipes/) reads a GGUF file into blocks (src/blocks.jl),
# and the forward pass below is written once for any sequence of them. A loaded model's
# type records its distinct layer types, so each kind of layer compiles to its own direct
# calls while the layers themselves stay in vectors.

"""
    QWeight(data, fmt, K, M)

A weight matrix on the device: `M` rows of `K` values in quantization format `fmt`. On a backend whose tile products
split each weight into `Float16` parts (`has_mma_tile`), loading a BF16 weight the products take from a GGUF file
(`QWeight(f, name, to_device)`, the fused `QWeight(f, names, to_device)`, `projections`, `output_rows`, and the experts of
`ExpertOffload`, as they are read from the file) refuses a magnitude of 65504 or more, or NaN; tables read by rows only
pass `products = false`. On other backends, and in this constructor, from data already on the device, nothing is
checked.
"""
struct QWeight{W, F <: AbstractQuantFormat}
    data::W
    fmt::F
    K::Int
    M::Int
end

# Loads tensor `name` of `f` onto the device with `to_device` (see `upload`). A BF16 weight that the
# products may take (`products`) is checked by `check_bf16_product`.
function QWeight(f::GGUFForge.GGUFFile, name::AbstractString, to_device; products::Bool = true)
    raw, _, fmt, K, M = tensor_layout(f, name)
    products && check_bf16_product(raw, fmt, name, to_device)
    return QWeight(upload(to_device, weight_eltype(fmt), (raw,)), fmt, K, M)
end

# The backend `to_device` places arrays on.
weight_backend(l::WeightLoader) = weight_backend(l.to_device)
weight_backend(to_device) = get_backend(to_device(UInt8[]))

# Checks a BF16 product weight with `check_bf16_range` where the tile products split weights into `Float16` parts
# (`has_mma_tile`); other formats and backends pass.
function check_bf16_product(raw, fmt, name, to_device)
    fmt isa BF16Format && has_mma_tile(weight_backend(to_device)) && check_bf16_range(raw, name)
    return nothing
end

# Throws `ArgumentError`, naming the value and its place, for a BF16 weight of magnitude 65504 or more, or NaN:
# the `Float16` parts of the tile products overflow there. 0x4780 is 65536, the first BF16 magnitude above 65280;
# Inf and NaN lie above it.
function check_bf16_range(raw, name)
    v = reinterpret(UInt16, raw)
    i = findfirst(b -> b & 0x7fff >= 0x4780, v)
    isnothing(i) ||
        throw(ArgumentError(lazy"$name holds the BF16 value $(reinterpret(Float32, UInt32(v[i]) << 16)) at value $(i - firstindex(v)) (0-based); weights the tile products take must lie below 65504 in magnitude"))
    return nothing
end

"""
    HostRows(bytes)

The rows of an embedding table that stay in host memory, as the file's mapped bytes. A
[`QWeight`](@ref) whose `data` is one is read by the host: each token's row is decoded there
and copied into the step's or chunk's input (`host_embed!`), so the table takes no device memory.
`scratch` holds the decoded rows of the latest call, grown to the largest call and reused, so
the steps of one model must not run concurrently.
"""
struct HostRows{B}
    bytes::B
    scratch::Vector{Float32}
end
HostRows(bytes) = HostRows(bytes, Float32[])

# Whether `host_row!` decodes format `fmt`.
host_decodable(::AbstractQuantFormat) = false
host_decodable(::Q8_0Format) = true

# Row `row` (0-based) of `K` values of a table of `fmt` into `out[o + 1:o + K]`, as `dequantize_row_*` of ggml does.
function host_row!(out, o, ::Q8_0Format, bytes, row, K)
    nb = K ÷ 32
    base = row * nb * 34
    for b in 0:(nb - 1)
        p = base + b * 34
        d = Float32(reinterpret(Float16, UInt16(bytes[p + 1]) | (UInt16(bytes[p + 2]) << 8)))
        for j in 1:32
            out[o + b * 32 + j] = d * Float32(reinterpret(Int8, bytes[p + 2 + j]))
        end
    end
    return out
end

# The launches that embed the tokens `rows` (device ids) into `out`: none for a table on the host,
# whose rows `host_embed!` has already put there.
embed_launch!(w::QWeight, out, rows, n) = launch_dequant_rows!(w.fmt, out, w.data, rows, n)
embed_launch!(::QWeight{<:HostRows}, out, rows, n) = nothing

# The embeddings of `tokens` (0-based ids) of a table on the host into the first values of the
# device array `dest`; nothing for a table on the device.
host_embed!(::QWeight, dest, tokens) = nothing
function host_embed!(w::QWeight{<:HostRows}, dest, tokens)
    h = w.data
    n = w.K * length(tokens)
    length(h.scratch) < n && resize!(h.scratch, n)
    for (t, tok) in enumerate(tokens)
        host_row!(h.scratch, (t - 1) * w.K, w.fmt, h.bytes, Int(tok), w.K)
    end
    copyto!(dest, 1, h.scratch, 1, n)
    return nothing
end

# `w` with its table in device memory: itself, or an upload of a table on the host.
on_device(w::QWeight, to_device) = w
on_device(w::QWeight{<:HostRows}, to_device) = QWeight(upload(to_device, weight_eltype(w.fmt), (w.data.bytes,)), w.fmt, w.K, w.M)

# Tensor `name` of `f` as a table that stays in the file's mapped pages (`HostRows`). Rows are read
# one at a time and scattered, so the kernel is told not to read ahead.
function host_qweight(f::GGUFForge.GGUFFile, name::AbstractString)
    raw, _, fmt, K, M = tensor_layout(f, name)
    host_decodable(fmt) || throw(ArgumentError(lazy"no host decoder for $(typeof(fmt)) (tensor $name)"))
    advise_random!(raw)
    return QWeight(HostRows(raw), fmt, K, M)
end

# Tensors `names` stacked into one weight (`load_fused_weights`): one matvec computes their
# outputs one after another.
function QWeight(f::GGUFForge.GGUFFile, names::AbstractVector{<:AbstractString}, to_device)
    pieces, _, fmt, K, Ms = fused_pieces(f, names)
    fmt isa BF16Format && foreach(n -> check_bf16_product(first(tensor_layout(f, n)), fmt, n, to_device), names)
    return QWeight(upload(to_device, weight_eltype(fmt), pieces), fmt, K, sum(Ms))
end

"""
    projections(f::GGUFForge.GGUFFile, specs, to_device) -> Tuple of QWeight

The 2-D tensors `specs`, in order, as weights whose outputs follow one another; each spec
is a tensor name, or `name => rows` with `rows` the tensor's 0-based rows in the order
wanted. Consecutive tensors of the same type and width are stacked into one weight (one
launch).
"""
function projections(f::GGUFForge.GGUFFile, specs, to_device)
    parts = map(specs) do s
        name, rows = s isa Pair ? (s.first, s.second) : (s, nothing)
        raw, dt, fmt, K, M = tensor_layout(f, name)
        check_bf16_product(raw, fmt, name, to_device)
        isnothing(rows) && return (fmt, K, M, [raw])
        sort(rows) == 0:(M - 1) || throw(ArgumentError(lazy"rows for $name must reorder 0:$(M - 1)"))  # noidiom
        return (fmt, K, M, row_pieces(raw, M, rows))
    end
    groups = Vector{Vector{eltype(parts)}}()
    for p in parts
        if !isempty(groups) && last(groups)[1][1] === p[1] && last(groups)[1][2] == p[2]
            push!(last(groups), p)
        else
            push!(groups, [p])
        end
    end
    return Tuple(
        QWeight(upload(to_device, weight_eltype(g[1][1]), reduce(vcat, last.(g))), g[1][1], g[1][2], sum(p -> p[3], g))
            for g in groups
    )
end

# The dense matvec y[1:M] = W x[1:K]; `ids` holds the single expert id 0.
function matvec!(y, w::QWeight, x, ids)
    matvec_gather!(w.fmt, y, w.data, x, ids, w.K, w.M, 0)
    return y
end

# y[1:M] = act.(G x) .* (U x), in one launch; `g` and `u` have the same format and shape.
function glu_matvec!(y, g::QWeight, u::QWeight, x, ids, act)
    check_weight_eltype(g.fmt, g.data, u.data)
    launch_mv_id2!(g.fmt, y, y, g.data, u.data, x, ids, g.K, g.M, 0, act)
    return y
end

# y[s * F .+ (1:F)] = act.(G x, U x) for each slot `s`, in one launch, where `gu` holds each
# expert's `F` gate rows followed by its `F` up rows and `ids[s + 1]` is slot `s`'s expert.
function glu_gather!(y, gu::QWeight, x, ids, act)
    check_weight_eltype(gu.fmt, gu.data)
    launch_mv_id2!(gu.fmt, y, y, gu.data, gu.data, x, ids, gu.K, gu.M ÷ 2, 0, act, Val(true))
    return y
end

"""
    Matvec(w)
    GatedMatvec(gate, up, act)

The first operation of a block on its input `h`: `y = W h`, or `y = act.(G h, U h)` with
both products in one launch.
"""
struct Matvec{W <: QWeight}
    w::W
end

struct GatedMatvec{W <: QWeight, A}
    gate::W
    up::W
    act::A
end

rows(op::Matvec) = op.w.M
rows(op::GatedMatvec) = op.gate.M
apply!(y, op::Matvec, x, ids) = matvec!(y, op.w, x, ids)
apply!(y, op::GatedMatvec, x, ids) = glu_matvec!(y, op.gate, op.up, x, ids, op.act)
rows(::Nothing) = 0
apply!(y, ::Nothing, x, ids) = nothing

"""
    Sublayer(block, pre, post, scale; post_eps = nothing)

One residual step: `x = (x + rmsnorm(block(rmsnorm(x) .* pre)) .* post) * scale`. `pre`
may be a tuple of weights: the block then reads one normalized copy per weight (in
`ModelState.h`, one after another; its first operation reads the first). The norm with
`post` adds `post_eps` to the mean square, or the model's `eps` when it is `nothing`.
"""
struct Sublayer{B, P <: Tuple, V, E <: Union{Nothing, Float32}}
    block::B
    pre::P
    post::V
    scale::Float32
    post_eps::E
    Sublayer(block::B, pre::P, post::V, scale; post_eps = nothing) where {B, P <: Tuple, V} =
        new{B, P, V, typeof(post_eps_f32(post_eps))}(block, pre, post, scale, post_eps_f32(post_eps))
end
Sublayer(block, pre, post, scale; post_eps = nothing) = Sublayer(block, (pre,), post, scale; post_eps)

post_eps_f32(::Nothing) = nothing
post_eps_f32(e::Real) = Float32(e)

# The eps of the norm with `s.post`.
post_norm_eps(s::Sublayer, m) = something(s.post_eps, m.eps)

"""
    OutputHead(w, pre, softcap)

The step after the last layer: `logits = w (rmsnorm(x) .* pre)`, then
`softcap * tanh(logits / softcap)` unless `softcap` is zero.
"""
struct OutputHead{W <: QWeight, V}
    w::W
    pre::V
    softcap::Float32
end

head(s::Sublayer) = head(s.block)
head(o::OutputHead) = Matvec(o.w)

"""
    Model(layers; embed, embed_scale, output, eps, ids0, embed_norm = false, offload = nothing, streams = 1, host = nothing)

A loaded model. Each layer is a tuple of [`Sublayer`](@ref)s; layers of the same concrete
type form a kind, stored together in `kinds` (a tuple of vectors), and `order` lists each
layer's `(kind, index)`. A token's embedding row is RMS-normalized without a weight
when `embed_norm`, then multiplied by `embed_scale`. With `offload` (an `ExpertOffload`), the
model's experts live in host memory and are uploaded to device slots as the tokens choose them.
With `streams > 1` the residual is `streams` copies of the hidden vector, mixed by the sublayers
(src/hyperconn.jl); `host` holds the host-side inputs and limits it needs.
Built by [`load_model`](@ref) from a recipe.
"""
struct Model{K <: Tuple, E <: QWeight, O <: OutputHead, I, X, P}
    kinds::K
    order::Vector{Tuple{Int, Int}}
    embed::E
    embed_scale::Float32
    embed_norm::Bool
    output::O
    nembd::Int
    eps::Float32
    ids0::I                 # [0]: the expert id of a dense weight
    offload::X              # the experts' `ExpertOffload`, or `nothing` when they are all on the device
    streams::Int            # residual streams of `nembd` values each: 1, or the hyper-connection count (src/hyperconn.jl)
    host::P                 # host-side inputs and limits of a step (`HCHost`), or `nothing`
end

function Model(layers::AbstractVector; embed::QWeight, embed_scale::Real, output::OutputHead, eps::Real, ids0, embed_norm::Bool = false, offload = nothing, streams::Integer = 1, host = nothing)
    isempty(layers) && throw(ArgumentError("a model needs at least one layer"))
    types = unique(map(typeof, layers))
    kinds = Tuple(collect(T, filter(l -> typeof(l) === T, layers)) for T in types)
    counts = zeros(Int, length(types))
    order = map(layers) do l
        k = findfirst(T -> T === typeof(l), types)
        counts[k] += 1
        (k, counts[k])
    end
    return Model(kinds, collect(Tuple{Int, Int}, order), embed, Float32(embed_scale), embed_norm, output, embed.K, Float32(eps), ids0, offload, Int(streams), host)
end

nlayers(m::Model) = length(m.order)

# `f(kinds[k][j], states[k][j])`, as a chain of comparisons over the model's few kinds, so
# each kind's call is compiled once and made directly.
@inline function with_layer(f, m::Model, states::Tuple, i::Integer)
    k, j = m.order[i]
    return with_kind(f, m.kinds, states, k, j)
end
@inline with_kind(f, kinds::Tuple, states::Tuple, k, j) =
    isone(k) ? f(first(kinds)[j], first(states)[j]) : with_kind(f, Base.tail(kinds), Base.tail(states), k - 1, j)
with_kind(f, ::Tuple{}, ::Tuple{}, k, j) = throw(ArgumentError(lazy"layer kind out of range"))

"""
    ModelState(m::Model, to_device; nctx = 4096, cache_k = F16Format(), cache_v = F16Format(),
               persistent = false, graphs, chunk = 0, prefill_parts = 1, prefill_int8, capture = Int[])

One sequence's state for `forward!` with model `m`, for positions `0:nctx-1`: each
block's per-sequence state (key caches stored in format `cache_k`, value caches in
`cache_v`: `F16Format()` rounds each value to 11 significant bits, `F32Format()` keeps the
forward pass within ~1e-5 of a Float64 computation, and a 32-value block format
(`Q8_0Format()`, `Q4_0Format()`, `Q4_1Format()`, `Q5_0Format()`, `Q5_1Format()`,
`IQ4_NLFormat()`, `F8E4M3Format()`) stores each head's row as ggml's blocks, quantized when written), and
scratch buffers sized for the largest layer. `row` holds the current token id on the
device; `greedy!(st)` sets it to the next one.

With `persistent = true` (on a backend with device-scope atomics), each junction between
blocks that ends in a matvec runs as one persistent kernel (src/junction.jl), not
bit-identical to the separate launches (its sums are split into items); on the R9700 it
measured 0.2–3% slower than separate launches (DESIGN.md). If one of its waits gives up,
the step's logits contain NaN and the next `forward!` throws.

With `graphs` (the default on a backend with `has_graphs`, such as AMDGPU, unless
`persistent`), `forward!` records each step's launches once and replays them while the
blocks' `grid_key`s stay the same (for attention, every 64 positions), with the same
results as launching them; `prefill!` does the same for each chunk of up to `SHORT_MAX`
positions (`COLS_MAX` with offloaded experts), by its size, whose first and last positions
have the same `grid_key`s; other chunks launch directly.

With `chunk > 0`, the state can also run prompts `chunk` positions at a time ([`prefill!`](@ref)):
it holds buffers for a chunk, and each sliding window's cache holds `window + chunk - 1`
positions. The chunk's matrix products take `prefill_parts` `Float16` parts of each value
(1 or 2, see `matmul!`). With `prefill_int8`, the products of more than `SHORT_MAX` positions whose format and
shape have an int8 product ([`prompt_route`](@ref)) take their activations rounded to 8 bits instead (`matmul!`
with `int8 = true`); it is the default at `prefill_parts = 1` on a backend with [`has_int8_route`](@ref), and
needs both. Models with blocks that have no chunk path throw `ArgumentError`.
On a backend without `has_chunk_matmul` (products of a whole chunk) the chunk is capped: the
state's chunk, `st.pre.chunk`, is `min(chunk, SHORT_MAX)`, or `min(chunk, COLS_MAX)` with
offloaded experts, and `prefill!` runs a longer prompt as several chunks of that size. On a
backend with `has_chunk_matmul` but without `mma_tile`, a `chunk` above `COLS_MAX` with
offloaded experts throws `ArgumentError`. A chunk of up to `SHORT_MAX` positions, and without
`mma_tile` any chunk, attends up to `COLS_MAX` positions per launch of `attention!`.

With `capture`, 0-based layer indices in ascending order (each layer once), every chunk also
copies the residual stream entering those layers into a buffer of the state, read with
[`captured`](@ref) (recorded chunks include the copy). It needs `chunk > 0` and a model with
one residual stream; `forward!` does not capture.

One part rounds each weight and activation to 11 significant bits; two keep about 22, and a
prompt takes 1.7–2.4 times as long (gemma-4-31B, gemma-4-26B-A4B, Qwen3.8-27B; DESIGN.md,
"Prompt chunks"). On those models' test prompts with a Float32 cache, the last logits
differ from `forward!`'s over the same tokens by up to 1.4e-2 with one part and 2.4e-4 with
two, and with one part a mixture of experts routes some tokens to other experts than
`forward!` does. Two parts suit work that compares a prompt's logits or states with
the one-token path or a reference, or that needs the experts `forward!` would choose.
"""
struct ModelState{C <: Tuple, B <: NamedTuple, V, I, S, G, P, A}
    states::C
    buf::B
    x::V
    h::V
    o::V
    logits::V
    pos::I
    row::I
    bestv::V
    besti::I
    nctx::Int
    sync::S
    graphs::G
    pre::P
    aux::A              # per-sequence state outside the blocks (`HCAux`), or `nothing`
end

"""
    has_graphs(backend) -> Bool

Whether `backend` can record a sequence of launches once and replay it (HIP graphs on
AMDGPU, CUDA graphs on CUDA), for `ModelState`'s `graphs`.
"""
has_graphs(::KernelAbstractions.Backend) = false

# A model with offloaded experts serves the breaks of a recorded step as it runs (src/offload.jl).
record_step(f, backend, ::Nothing, old) = record_launches(f, backend, old)
record_step(f, backend, off, old) = record_offloaded(f, backend, old, off)
replay_step!(exec, backend, ::Nothing, T) = replay!(exec, backend)
replay_step!(exec, backend, off, T) = replay_offloaded!(exec, backend, off, T)

# record_launches(f, backend, old) -> handle: the launches `f()` makes, recorded without
# running them (reusing `old`, a handle or `nothing`, where the backend can);
# replay!(handle, backend) runs them; graph_handle(backend) is the handles' type.
function record_launches end
function replay! end
function graph_handle end

# Launches recorded for the inputs that gave `key`, or none yet.
mutable struct Recorded{H, N}
    key::NTuple{N, Int}
    exec::Union{Nothing, H}
end
Recorded{H, N}() where {H, N} = Recorded{H, N}(ntuple(_ -> -1, Val(N)), nothing)

# A state's recorded launches: the step at a position whose grid keys (`keys`, the model's
# distinct `grid_keys`) gave `key`, and in `chunks[T]` a chunk of `T <= SHORT_MAX` positions,
# keyed by `chunk_key`: whether it forms the last position's logits and its last position's grid keys.
mutable struct StepGraphs{H, K <: Tuple, N, C}
    keys::K
    key::NTuple{N, Int}
    exec::Union{Nothing, H}
    chunks::Vector{C}
end
StepGraphs{H}(keys::Tuple) where {H} =
    StepGraphs{H, typeof(keys), length(keys), Recorded{H, length(keys) + 1}}(
    keys, ntuple(_ -> -1, length(keys)), nothing, [Recorded{H, length(keys) + 1}() for _ in 1:SHORT_MAX],
)

function StepGraphs(m::Model, backend)
    keys = unique(k for kind in m.kinds for layer in kind for s in layer for k in grid_keys(s.block))
    H = graph_handle(backend)
    return StepGraphs{H}(Tuple(keys))
end

# `to_device` that keeps what it returns, so a construction that throws part way frees the
# arrays it had placed. `kv_array` notes a cache array itself (`note!`) and places it with the
# untracked `to_device`, because the backend's `cache_array` may return a view of an allocation
# it has already released.
#
# It also counts the bytes placed (`placed`, of which `cache` for the key/value caches) against `free`, the device
# memory a state may take (`nothing`: not counted), and throws before the array that would leave less than
# `DEVICE_RESERVE` of it free is placed.
mutable struct Tracked{D}
    to_device::D
    held::Vector{Any}
    backend::Any
    free::Union{Nothing, Int}
    placed::Int
    cache::Int
end
Tracked(to_device, held) = Tracked(to_device, held, nothing, nothing, 0, 0)
function (t::Tracked)(x)
    charge!(t, x isa AbstractArray ? sizeof(x) : 0)
    return note!(t, t.to_device(x))
end
untracked(t::Tracked) = t.to_device
# A loader keeps what it places (`allocated`) and, deferred, copies weights only later.
untracked(l::WeightLoader) = untracked(l.to_device)
weight_backend(t::Tracked) = weight_backend(t.to_device)
untracked(to_device) = to_device
note!(t::Tracked, a) = (push!(t.held, a); a)
note!(_, a) = a

# Counts `bytes` of cache arrays the state is about to place.
charge_cache!(t::Tracked, bytes) = (charge!(t, bytes); t.cache += bytes; nothing)
charge_cache!(_, bytes) = nothing

# Starts counting against the device memory that is free now.
function count_device_memory!(t::Tracked)
    t.backend = get_backend(t.to_device(UInt8[]))
    t.free = free_device_memory(t.backend)
    return t
end
count_device_memory!(_) = nothing

function charge!(t::Tracked, bytes::Integer)
    isnothing(t.free) && return nothing
    t.placed += bytes
    t.placed + DEVICE_RESERVE <= t.free && return nothing
    # What the backend keeps for reuse may cover it.
    GC.gc(true)
    reclaim_device_memory!(t.backend)
    free = free_device_memory(t.backend)
    isnothing(free) && error("the backend reported its free device memory when the state's count began and no longer does")
    t.free = free + t.placed - bytes
    t.placed + DEVICE_RESERVE <= t.free && return nothing
    gib(x) = round(x / 2^30; digits = 2)
    error(
        lazy"the state's arrays need at least $(gib(t.placed)) GiB (key/value caches $(gib(t.cache)) GiB, states, scratch and logits $(gib(t.placed - t.cache)) GiB); ",
        lazy"$(gib(t.free)) GiB of device memory are free and $(gib(DEVICE_RESERVE)) GiB must stay free",
    )
end

# `f(to_device)`, where an exception frees every array `f` placed with `to_device` first.
function freeing_on_error(f, to_device)
    t = Tracked(to_device, Any[])
    try
        return f(t)
    catch
        foreach(free_arrays!, t.held)
        isempty(t.held) || settle_frees!(get_backend(first(t.held)))
        rethrow()
    end
end

# The chunk a state built for `chunk` holds on `backend`: capped at `SHORT_MAX` positions, or `COLS_MAX` with offloaded
# experts, where the backend has no `has_chunk_matmul`.
state_chunk(backend, chunk::Integer, offloaded::Bool) = has_chunk_matmul(backend) ? chunk : min(chunk, offloaded ? COLS_MAX : SHORT_MAX)

ModelState(m::Model, to_device; kwargs...) = freeing_on_error(td -> build_state(m, td; kwargs...), to_device)

function build_state(
        m::Model, to_device; nctx::Integer = 4096, cache_k::KVFormat = F16Format(), cache_v::KVFormat = F16Format(),
        persistent::Bool = false, graphs::Bool = has_graphs(get_backend(m.ids0)) && !persistent,
        chunk::Integer = 0, prefill_parts::Integer = 1,
        prefill_int8::Bool = prefill_parts == 1 && has_int8_route(get_backend(m.ids0)), capture::AbstractVector{<:Integer} = Int[],
    )
    nctx > 0 || throw(ArgumentError(lazy"nctx = $nctx must be positive"))
    chunk >= 0 || throw(ArgumentError(lazy"chunk = $chunk must not be negative"))
    if !isempty(capture)
        chunk > 0 || throw(ArgumentError("capture needs chunk > 0: layer inputs are captured on the chunk path only"))
        isone(m.streams) || throw(ArgumentError(lazy"capture needs a model with one residual stream, not $(m.streams)"))
        all(i -> capture[i] < capture[i + 1], firstindex(capture):(lastindex(capture) - 1)) ||
            throw(ArgumentError(lazy"capture = $(repr(capture)) must be ascending, each layer once"))
        all(L -> 0 <= L < nlayers(m), capture) ||
            throw(ArgumentError(lazy"capture = $(repr(capture)) names layers outside 0:$(nlayers(m) - 1)"))
    end
    prefill_parts in (1, 2) || throw(ArgumentError(lazy"prefill_parts must be 1 or 2, got $prefill_parts"))
    if prefill_int8
        prefill_parts == 1 || throw(ArgumentError(lazy"prefill_int8 takes the activations as one part of 8 bits, not prefill_parts = $prefill_parts"))
        has_int8_route(get_backend(m.ids0)) || throw(ArgumentError(lazy"prefill_int8 needs a backend with an int8 product, which $(get_backend(m.ids0)) is not"))
    end
    chunk = state_chunk(get_backend(m.ids0), chunk, !isnothing(m.offload))
    chunk <= COLS_MAX || isnothing(m.offload) || mma_products(get_backend(m.ids0)) ||
        throw(ArgumentError(lazy"chunk = $chunk with offloaded experts needs the tile multiplies (mma_tile), which $(get_backend(m.ids0)) does not provide; without them a chunk holds at most $COLS_MAX positions"))
    persistent && !has_grid_sync(get_backend(m.ids0)) &&
        throw(ArgumentError(lazy"persistent = true needs device-scope atomics, which $(get_backend(m.ids0)) does not provide"))
    graphs && persistent &&
        throw(ArgumentError("graphs = true needs persistent = false: the persistent junction chooses its counters on the host at every launch"))
    graphs && !has_graphs(get_backend(m.ids0)) &&
        throw(ArgumentError(lazy"graphs = true needs recorded launches, which $(get_backend(m.ids0)) does not provide"))
    check_state!(m.host, nctx)
    count_device_memory!(to_device)
    shared = Dict{Any, Any}()
    function block_state(b)
        make() = state_for(b, Int(nctx), (k = cache_k, v = cache_v), to_device, max(Int(chunk), 1))
        key = state_key(b)
        return isnothing(key) ? make() : get!(make, shared, key)
    end
    states = map(m.kinds) do layers
        [map(s -> block_state(s.block), layer) for layer in layers]
    end
    # Each block names the buffers it needs, as a length (Float32) or `(eltype, length)`.
    lens = Dict{Symbol, Tuple{DataType, Int}}()
    ncopies = 1
    for (layers, ss) in zip(m.kinds, states), (layer, ls) in zip(layers, ss), (s, st) in zip(layer, ls)
        ncopies = max(ncopies, length(s.pre))
        for (name, spec) in pairs(buffers(s.block, st))
            T, n = spec isa Integer ? (Float32, Int(spec)) : (spec[1], Int(spec[2]))
            T0, n0 = get(lens, name, (T, 0))
            T0 === T || throw(ArgumentError(lazy"buffer $name is asked for as $T0 and as $T"))
            lens[name] = (T, max(n0, n))
        end
    end
    names = Tuple(sort!(collect(keys(lens))))
    z(n) = to_device(zeros(Float32, n))
    buf = NamedTuple{names}(map(n -> to_device(zeros(lens[n]...)), names))
    return ModelState(
        states, buf, z(m.streams * m.nembd), z(ncopies * m.nembd), z(m.streams * m.nembd), z(m.output.w.M), to_device(Int32[0]), to_device(Int32[0]),
        z(GREEDY_GROUPS), to_device(zeros(Int32, GREEDY_GROUPS)), Int(nctx), persistent ? GridSync(to_device) : nothing,
        graphs ? StepGraphs(m, get_backend(m.ids0)) : nothing,
        iszero(chunk) ? nothing : prefill_buffers(m, to_device, Int(chunk), Int(prefill_parts); int8 = prefill_int8, cache_k, cache_v, nctx = Int(nctx), capture = collect(Int, capture)),
        make_aux(m.host, m, to_device, Int(nctx)),
    )
end

make_aux(::Nothing, m, to_device, nctx) = nothing

"""
    state_key(block) -> key or nothing

The key under which `build_state` gives blocks one shared state: blocks with equal keys read the same state.
`nothing`, the default, shares nothing.
"""
state_key(::Any) = nothing

# Throws when a model's host part does not own the weights `release!` would free.
check_release(::Any) = nothing

# Where the next step's first operation writes: `buf.y` for a block, the logits for the
# output head.
head_output(st::ModelState, s::Sublayer) = view(st.buf.y, 1:rows(head(s)))
head_output(st::ModelState, ::OutputHead) = st.logits

# The tail matvec of `s` on its input `a`, the residual step, and the first operation of
# the next step `nxt` (a `Sublayer` or the `OutputHead`) on the normalized result: as one
# persistent kernel (src/junction.jl) when the state has a `GridSync`, otherwise as
# separate launches.
junction!(st::ModelState, m::Model, s::Sublayer, a, nxt) = junction!(st.sync, st, m, s, a, nxt)

function junction!(::Nothing, st::ModelState, m::Model, s::Sublayer, a, nxt)
    tail!(st, m, tail_weight(s.block), a)
    residual!(st, m, s, nxt, a)
    apply!(head_output(st, nxt), head(nxt), st.h, m.ids0)
    return nothing
end

# The residual step after sublayer `s`, whose middle returned `a`.
residual!(st::ModelState, m::Model, s::Sublayer, nxt, a) = residual_norm!(st.x, st.h, st.o, s.post, nxt.pre, s.scale, m.eps; post_eps = post_norm_eps(s, m))
# Observes a block's output (`st.o`) or the input of its last matvec.
observe_middle(observe, name, i, a, st, m) = observe(name, i, something(a, st.o))

# A block without a last matvec (`tail_weight` is `nothing`) has written `st.o` itself or
# returned a `BranchSum`.
tail!(st::ModelState, m::Model, w::QWeight, a) = matvec!(st.o, w, a, m.ids0)
tail!(::ModelState, ::Model, ::Nothing, a) = nothing

# The input of the first sublayer: the normalized copies of the embedding.
first_input!(st::ModelState, m::Model, s::Sublayer) = norm_copies!(st.h, st.x, s.pre, m.eps, m.nembd, 0)

# The embedding (the first `n` values of `x`) in every residual stream.
function spread_streams!(x, n, streams)
    streams > 1 || return nothing
    x2 = reshape(x, n, streams)
    view(x2, :, 2:streams) .= view(x2, :, 1:1)
    return nothing
end

# Host-side input of a step that its launches read from the device (the per-layer token embedding
# of a model that has one); `token` is the token in `st.row` when the caller knows it.
before_step!(::Nothing, st, m, pos, token) = nothing
# Throws when the model cannot run `nctx` positions.
check_state!(::Nothing, nctx) = nothing

# The normalized copies of `x`, one per weight of `ws`, into `h` one after another.
@inline norm_copies!(h, x, ::Tuple{}, eps, n, j) = nothing
@inline function norm_copies!(h, x, ws::Tuple, eps, n, j)
    rmsnorm!(view(h, (j * n + 1):((j + 1) * n)), x, first(ws), eps, n)
    return norm_copies!(h, x, Base.tail(ws), eps, n, j + 1)
end

# The sublayers of layer `i` in turn; on entry `buf.y` holds the first one's head output.
@inline function run_sublayers!(st, m, subs::Tuple{Any, Any, Vararg}, ss::Tuple, i, pos, observe)
    s = first(subs)
    a = middle!(s.block, first(ss), st, m, pos)
    observe_middle(observe, middle_name(s.block), i - 1, a, st, m)
    junction!(st, m, s, a, subs[2])
    observe(residual_name(s.block), i - 1, st.x)
    return run_sublayers!(st, m, Base.tail(subs), Base.tail(ss), i, pos, observe)
end

@inline function run_sublayers!(st, m, subs::Tuple{Any}, ss::Tuple{Any}, i, pos, observe)
    s = only(subs)
    a = middle!(s.block, only(ss), st, m, pos)
    observe_middle(observe, middle_name(s.block), i - 1, a, st, m)
    if i < nlayers(m)
        with_layer((layer, _) -> junction!(st, m, s, a, first(layer)), m, st.states, i + 1)
    else
        junction!(st, m, s, a, m.output)
    end
    observe(residual_name(s.block), i - 1, st.x)
    return nothing
end

"""
    forward!(st, m, token, pos; observe = no_observe) -> logits
    forward!(st, m, pos; observe) -> logits

Runs token `token` (or, without it, the token in `st.row`) at position `pos` (0-based)
through model `m`, adding to the sequence state `st`, and returns the logits
(`st.logits`). `observe` is called with intermediate results, named as in llama.cpp's
graph ("inp_scaled", "kqv_out", "attn_out", "l_out", "result_output"), for checking against
a reference. A step with `observe` runs its launches directly, not as the state's recorded
step.
"""
function forward!(st::ModelState, m::Model, token::Integer, pos::Integer; observe = no_observe)
    0 <= token < m.embed.M || throw(ArgumentError(lazy"token $token outside the vocabulary 0:$(m.embed.M - 1)"))
    fill!(st.row, token)
    return forward_step!(st, m, pos, observe, token)
end

no_observe(name, layer, x) = nothing

# The step's embedding for a table on the host: the token's row into `st.x`, which the recorded step reads.
host_embed_step!(::QWeight, st, token) = nothing
host_embed_step!(w::QWeight{<:HostRows}, st, token) = host_embed!(w, st.x, (isnothing(token) ? only(Array(st.row)) : token,))

forward!(st::ModelState, m::Model, pos::Integer; observe = no_observe) = forward_step!(st, m, pos, observe, nothing)

# `token` is the token in `st.row` when the caller knows it, else `nothing`.
function forward_step!(st::ModelState, m::Model, pos::Integer, observe, token)
    0 <= pos < st.nctx || throw(ArgumentError(lazy"position $pos outside the state's 0:$(st.nctx - 1)"))
    check_sync!(st.sync)
    fill!(st.pos, pos)
    before_step!(m.host, st, m, pos, token)
    host_embed_step!(m.embed, st, token)
    stepping(() -> launch_step!(st.graphs, observe, st, m, pos), m.offload)
    return st.logits
end

# Runs `f`, a step of a model with offloaded experts only if no other step of it is running: the
# offload's state is not shared between tasks. The offload takes the stream of the task that runs a step
# to be idle after it syncs it, so when a step runs on another task than the one before, the device
# is synchronized first.
stepping(f, ::Nothing) = f()
function stepping(f, off)
    Threads.atomic_cas!(off.busy, 0, 1) == 0 || throw(ConcurrencyViolationError("steps of a model with offloaded experts do not run concurrently"))
    try
        off.owner === current_task() || (device_sync!(off.backend); off.owner = current_task())
        return f()
    finally
        off.busy[] = 0
    end
end

# Whether a block of `m` tallies the experts its steps choose (`count_experts!`): a replayed step graph does not. The
# generic answer is `false` by dispatch on the kinds' types, so models without such blocks pay nothing.
const COUNTING_NEEDS_NO_GRAPHS = "counting experts needs a state with graphs = false: a replayed step graph does not tally"
counting(m::Model) = counting_kinds(m.kinds)
counting_kinds(::Tuple{}) = false
counting_kinds(kinds::Tuple) = counting_kind(first(kinds)) || counting_kinds(Base.tail(kinds))
counting_kind(::AbstractVector) = false

# The step's launches: recorded and replayed (see `StepGraphs`), or made directly. A new
# recording follows a direct step, which compiles whatever the new grids need first.
launch_step!(::Nothing, observe, st, m, pos) = launch_step!(st, m, pos, observe)
launch_step!(::StepGraphs, observe, st, m, pos) = launch_step!(st, m, pos, observe)
function launch_step!(g::StepGraphs, ::typeof(no_observe), st, m, pos)
    backend = get_backend(m.ids0)
    key = map(k -> grid_key(k, pos), g.keys)
    if isnothing(g.exec) || key != g.key
        first_recording = isnothing(g.exec)
        launch_step!(st, m, pos, no_observe)
        # A recording that fails leaves the executable graph half updated: no key names it.
        g.key = map(_ -> -1, key)
        g.exec = record_step(() -> launch_step!(st, m, pos, no_observe), backend, m.offload, g.exec)
        g.key = key
        first_recording && check_recording(g, backend, "the state's first recorded step")
    else
        counting(m) && throw(ArgumentError(COUNTING_NEEDS_NO_GRAPHS))
        replay_step!(g.exec, backend, m.offload, 1)
    end
    return nothing
end

function launch_step!(st::ModelState, m::Model, pos::Integer, observe)
    n = m.nembd
    # st.row is in range: checked by the token method, or chosen by greedy! among the rows.
    embed_launch!(m.embed, st.x, st.row, n)
    m.embed_norm && rmsnorm!(st.x, st.x, nothing, m.eps, n)
    st.x .*= m.embed_scale
    spread_streams!(st.x, n, m.streams)
    observe("inp_scaled", -1, st.x)
    return launch_layers!(st, m, pos, observe)
end

# The step after the embedding: `st.x` holds the residual stream entering the first layer.
function launch_layers!(st::ModelState, m::Model, pos::Integer, observe)
    n = m.nembd
    with_layer(m, st.states, 1) do layer, _
        s = first(layer)
        first_input!(st, m, s)
        apply!(head_output(st, s), head(s), st.h, m.ids0)
    end
    for i in eachindex(m.order)
        with_layer((layer, ss) -> run_sublayers!(st, m, layer, ss, i, pos, observe), m, st.states, i)
    end
    c = m.output.softcap
    iszero(c) || (st.logits .= c .* tanh.(st.logits ./ c))
    observe("result_output", -1, st.logits)
    return nothing
end

"""
    greedy!(st::ModelState) -> st.row

Sets the current token (`st.row`) to the argmax of `st.logits`, on the device.
"""
greedy!(st::ModelState) = greedy!(st.row, st.logits, st.bestv, st.besti)

# Whether an architecture's offloaded layers predict the next layer's experts unless `load_model` is told
# (`expert_predict`); a recipe whose breaks cost more than the prediction saves defines its own method.
predicts_experts(::Val) = true

"""
    load_model(f::GGUFForge.GGUFFile, to_device; warm = true, nctx = 4096, cache_k = F16Format(),
               cache_v = F16Format(),
               expert_cache_mib = nothing, expert_static_mib = 0, expert_host_mib = 0, expert_calibration = nothing,
               expert_disk_cache_mib = DEFAULT_DISK_CACHE_MIB, trace_experts = false, expert_prefetch = 0, expert_predict = nothing, expert_mtp = false, draft_max = 1,
               mtp_max = draft_max, chunk = 64, draft_vocab = nothing, rope = RopeScaling(), loops = nothing,
               loops_max = nothing, loop_kv = nothing) -> Model

The model in GGUF file `f`, its weights moved to the device by `to_device` (e.g.
`ROCArray`), built by the recipe registered for its `general.architecture`. Throws
`ArgumentError` for an architecture without a recipe, or for a tensor type AnviLLM has no
kernel for. It calls [`settle_frees!`](@ref) before uploading, for device memory freed
before the call.

With `warm`, the launches of one token step of a throwaway `ModelState` with `nctx` and
cache formats `cache_k` and `cache_v` run while the weights are copied to the device, on
another thread when Julia has more than one, so that the compilation a first step needs
overlaps the copying; the step is then run once more as `forward!` runs it (recorded, where
the state records steps). A state made with the same `nctx` and cache formats then starts
compiled (attention kernels are specialized on the cache size). The weights are zeroed
first, so that the step beside the copies reads zeros and copied values only. Attention for the throwaway
state's caches is tuned (`tune_attention!`) once the copies are done.

With `expert_cache_mib`, the experts of a mixture-of-experts model (recipes `qwen35moe` and `gemma4`) stay in host
memory, in the mapped file, and the device holds that many MiB of expert slots filled as tokens
choose experts (src/offload.jl); the results are those of a model with every expert on the device.
It needs Julia to run with at least two threads. With `trace_experts`, the offload records every
expert a break demanded (`m.offload.trace`) and the times of each read from the disk tier (`offload_stats`). With `expert_predict = true`, each layer starts uploading the
`expert_prefetch` experts its router ranks best for the next layer (at least the number the model
routes to; 0: that number); with `expert_predict = false`, no layer predicts the next layer's experts or fetches them ahead.
The default, `nothing`, is the recipe's choice: `nemochonk` does not predict, the other recipes do.

With `expert_host_mib` or an `expert_calibration` (the path of a file [`write_calibration`](@ref) wrote for this model), the
experts are kept in three tiers (src/expert_store.jl) instead of the mapped file, which is then not read at all: the experts
that the calibration's counts rank highest per byte fill `expert_static_mib` of device slots for good, the next
`expert_host_mib` live in pinned host memory (read from the file once, at load), and the rest are read from the file when
a miss needs them, the pages of the most recently read `expert_disk_cache_mib` MiB of them left in the page cache so that a
second read is served from memory (charged to the process's memory) and the pages of the rest dropped. `expert_cache_mib` still sizes the slots filled by use. Without a calibration, experts are ranked in
layer and expert order. `expert_static_mib` needs one of the other two.

With `expert_mtp`, the experts of the file's next-token-prediction block are one more layer of the offload, for the draft head
[`load_draft_head`](@ref) loads on this model; without it, a head of a model with offloaded experts is refused where its experts
would be read from the store. They are one more layer of the tiers too, ranked per byte with the model's by the calibration's
`head_counts` ([`record_expert_counts`](@ref) with a `head`); a calibration without them, or counted with other than
`mtp_max` drafts per cycle (the head's chain, `Speculator`'s `mtp_max`), is an `ArgumentError`. What the
head takes on the device ([`mtp_device_bytes`](@ref)) comes out of `expert_static_mib`, so that the device holds what it
would without the head: its own tensors (with its rows of the output weight for a `draft_vocab`, the token ids
[`load_draft_head`](@ref) takes as `vocab`), the buffers of a [`Speculator`](@ref) of up to `draft_max` drafts per cycle,
its trail of the model's recurrent states, and the head's [`DraftState`](@ref) of `nctx` positions with prompt chunks of
`chunk` and caches in `cache_k` and `cache_v`; the static tier gets the rest. An `expert_static_mib` above 0 that does not
cover them is an `ArgumentError`; with 0, they are counted on top. What a first run allocates (compiled kernels, the
runtime's own) is not known before it: the speculator checks the reserve after its warm-up.

With `rope`, a [`RopeScaling`](@ref), the rotary embedding of every attention layer is scaled as llama.cpp's
`--rope-scaling` and `--yarn-*` options do, over the file's own `rope.scaling` keys; a draft head must be loaded with the same.

A dory2 model (recipe `dory2`) runs its recurrent blocks `loops` times (default: the file's `num_loops`) and holds the
loop constants of every count up to `loops_max` (default: the file's `loop_conditioning.max_loops`), for
[`with_loops`](@ref); `loop_kv` (`:per_loop` or `:last_loop`, default the file's `recurrent_kv_cache_mode`) chooses
whether the recurrent attention layers keep a cache per loop or one for all loops. These three are an `ArgumentError`
for any other architecture.
"""
function load_model(
        f::GGUFForge.GGUFFile, to_device; warm::Bool = true, nctx::Integer = 4096,
        cache_k::KVFormat = F16Format(), cache_v::KVFormat = F16Format(),
        expert_cache_mib::Union{Nothing, Integer} = nothing, expert_static_mib::Integer = 0, expert_host_mib::Integer = 0,
        expert_calibration::Union{Nothing, AbstractString} = nothing, expert_disk_cache_mib::Integer = DEFAULT_DISK_CACHE_MIB, trace_experts::Bool = false, expert_prefetch::Integer = 0, expert_predict::Union{Nothing, Bool} = nothing,
        expert_mtp::Bool = false, draft_max::Integer = 1, mtp_max::Integer = draft_max, chunk::Integer = 64, draft_vocab = nothing,
        rope::RopeScaling = NO_ROPE_SCALING, loops::Union{Nothing, Integer} = nothing, loops_max::Union{Nothing, Integer} = nothing,
        loop_kv::Union{Nothing, Symbol} = nothing,
    )
    arch = get(f.metadata, "general.architecture", nothing)
    arch isa AbstractString || throw(ArgumentError(lazy"the GGUF has no general.architecture: $(repr(arch))"))
    if arch != "dory2"
        for (name, v) in pairs((; loops, loops_max, loop_kv))
            isnothing(v) || throw(ArgumentError(lazy"$name applies to dory2 models; the file's architecture is $arch"))
        end
    end
    check_formats(f)
    settle_frees!(get_backend(to_device(UInt8[])))
    tiered = expert_host_mib > 0 || !isnothing(expert_calibration)
    expert_static_mib > 0 && !tiered && throw(ArgumentError("expert_static_mib needs expert_host_mib or an expert_calibration"))
    tiered && isnothing(expert_cache_mib) && throw(ArgumentError("expert_host_mib and expert_calibration need expert_cache_mib: the experts are offloaded"))
    expert_disk_cache_mib >= 0 || throw(ArgumentError(lazy"expert_disk_cache_mib = $expert_disk_cache_mib must not be negative"))
    cache_bytes = isnothing(expert_cache_mib) ? nothing : Int(expert_cache_mib) << 20
    backend = get_backend(to_device(UInt8[]))
    counts = nothing
    expert_mtp && !mtp_in_store(f) && throw(ArgumentError("expert_mtp: the draft head of this architecture is not served by the expert store"))
    expert_mtp && isnothing(cache_bytes) && throw(ArgumentError("expert_mtp needs expert_cache_mib: it reserves a layer of the expert offload"))
    if tiered
        counts = if isnothing(expert_calibration)
            zeros(Int, expert_shape(f; mtp = expert_mtp))
        else
            read_calibration(expert_calibration, f; model_path = first(data_file_offset(f)), mtp = expert_mtp, nmax = expert_mtp ? mtp_max : nothing)
        end
    end
    static_bytes, head = if expert_mtp
        npred = max(Int(expert_prefetch), Int(qwen35_key(f.metadata, "expert_used_count")))
        static_beside_head(f, Int(expert_static_mib) << 20, backend; nmax = draft_max, nctx, chunk, cache_k, cache_v, npred, vocab = draft_vocab)
    else
        Int(expert_static_mib) << 20, nothing
    end
    # The slots the offload will allocate are known from the counts alone, before the host tier is read from the file.
    expert_bytes = isnothing(cache_bytes) ? nothing :
        offload_device_bytes(f, cache_bytes, counts, static_bytes, Int(expert_host_mib) << 20; mtp = expert_mtp)
    # The file's size already counts the head's tensors.
    check_fits(f, backend; expert_bytes, speculator = isnothing(head) ? 0 : head.vocab + head.buffers + head.trail + head.state)
    store = nothing
    if tiered
        store = ExpertStore(f, counts; backend, vram_static_bytes = static_bytes, host_bytes = Int(expert_host_mib) << 20, mtp = expert_mtp, disk_cache_bytes = Int(expert_disk_cache_mib) << 20)
    end
    offload = isnothing(cache_bytes) ? nothing : ExpertOffload(f, to_device, cache_bytes; trace = trace_experts, prefetch = expert_prefetch, predict = something(expert_predict, predicts_experts(Val(Symbol(arch)))), store, mtp = expert_mtp)
    loader = WeightLoader(to_device; deferred = warm, offload, rope, loops, loops_max, loop_kv)
    m = nothing
    try
        m = recipe(Val(Symbol(arch)), f, loader)
        isnothing(offload) || !isempty(offload[1].layers) ||
            throw(ArgumentError(lazy"the recipe for $arch does not offload experts"))
        isnothing(offload) || warm_mailbox!(offload[1], to_device)
        warm && warm_up!(m, loader, to_device; nctx, cache_k, cache_v)
        return m
    catch
        # The caller gets nothing to free: the arrays the loader handed out and the offload are freed here.
        foreach(free_arrays!, loader.allocated)
        if isnothing(m)
            isnothing(offload) || release_offload!(offload[1])
        else
            release!(m)
        end
        rethrow()
    end
end

# The bytes left to the static tier when the draft head of `f` (`mtp_device_bytes` with `kwargs`) takes its bytes out of
# `static_bytes`, and the head's bytes. With no static tier (`static_bytes` 0) the head's bytes are on top.
function static_beside_head(f, static_bytes, backend; nmax, kwargs...)
    nmax >= 1 || throw(ArgumentError(lazy"draft_max = $nmax must be positive"))
    head = mtp_device_bytes(f, backend; nmax, kwargs...)
    hb = sum(head)
    mib(b) = cld(b, 1 << 20)
    0 < static_bytes < hb && throw(
        ArgumentError(
            lazy"expert_static_mib = $(static_bytes >> 20) does not cover the draft head's $(mib(hb)) MiB (its tensors $(mib(head.weights)) MiB, " *
                lazy"a speculator's buffers and its trail of $(nmax + 1) recurrent states $(mib(head.buffers + head.trail)) MiB, " *
                lazy"its draft state $(mib(head.state)) MiB), which come out of it with expert_mtp",
        ),
    )
    return max(static_bytes - hb, 0), head
end

# The warm step of `load_model`: runs one token step of a throwaway state beside the weight
# copies, then once more as `forward!` runs it. A failure frees the state, after the step's
# launches (which use its buffers) have finished.
function warm_up!(m, loader, to_device; nctx, cache_k, cache_v)
    backend = get_backend(m.ids0)
    for (dst, _) in loader.copies
        fill!(dst, zero(eltype(dst)))
    end
    KernelAbstractions.synchronize(backend)
    # The step's launches run directly beside the copies, and are recorded (`forward!`) only
    # after them: a HIP stream capture forbids other threads' copies and synchronizations.
    # Attention is tuned after the copies too (`deferring_tuning`), with the step's caches.
    step = nothing
    st = nothing
    try
        st = (
            deferring_tuning() do
                step = spawn_on_device(backend) do
                    ws = ModelState(m, to_device; nctx, cache_k, cache_v)
                    fill!(ws.row, 0)
                    fill!(ws.pos, 0)
                    launch_step!(ws, m, 0, no_observe)
                    greedy!(ws)
                    KernelAbstractions.synchronize(backend)
                    ws
                end
                copy_weights!(loader)
                fetch(step)::ModelState
            end
        )::ModelState
        forward!(st, m, Int32(0), 0)
        greedy!(st)
        KernelAbstractions.synchronize(backend)
    catch
        isnothing(st) && !isnothing(step) && (
            st = try
                fetch(step)
            catch end
        )
        isnothing(st) || release!(st)
        rethrow()
    end
    release!(st)
    return nothing
end

"""
    reset!(st::ModelState) -> st

Clears `st`'s recurrent memory (convolution inputs and delta-rule states), so that a new
sequence can start at position 0 in it. Attention caches need no clearing: a position
attends only to positions at or before it, which the new sequence writes first.
"""
reset!(st::ModelState) = (clear_recurrent!(st.states); clear_recurrent!(st.aux); st)

clear_recurrent!(a::AbstractArray) = isbitstype(eltype(a)) ? nothing : foreach(clear_recurrent!, a)
clear_recurrent!(t::Union{Tuple, NamedTuple}) = foreach(clear_recurrent!, t)
clear_recurrent!(::Any) = nothing

"""
    release!(st::ModelState) -> nothing

Frees the device memory of `st`'s caches and buffers now, instead of when the garbage
collector finalizes them, and destroys its recorded steps; `st` must not be used afterwards. A state that layers share
(`state_key`) is freed once. Release the [`loop_state`](@ref) views of `st` first: on CUDA a view's recorded steps keep
the memory of `st`'s arrays they read allocated until `release!` on the view destroys them.
"""
function release!(st::ModelState)
    drop_recordings!(st.graphs)
    distinct = IdSet{Any}()
    for layers in st.states, layer in layers, s in layer
        push!(distinct, s)
    end
    foreach(free_arrays!, distinct)
    free_arrays!(st.aux)
    free_arrays!(st.buf)
    foreach(free_arrays!, (st.x, st.h, st.o, st.logits, st.pos, st.row, st.bestv, st.besti))
    isnothing(st.sync) || foreach(free_arrays!, (st.sync.ctr, st.sync.err, st.sync.part))
    isnothing(st.pre) || free_arrays!(st.pre)
    settle_frees!(get_backend(st.x))
    return nothing
end

"""
    release!(m::Model) -> nothing

Frees the device memory of `m`'s weights now, instead of when the garbage collector
finalizes them; `m`, and anything sharing its weights (a draft head loaded with `m` as its
target), must not be used afterwards. Release the states that ran `m` first: on CUDA a state's recorded steps keep
the memory of the weights they read allocated until `release!(st)` destroys them. A model that shares another's
weights and does not own them (`with_loops`) refuses with an `ArgumentError`.
"""
function release!(m::Model)
    check_release(m.host)
    backend = get_backend(m.ids0)
    free_reachable!(m, IdSet{Any}())
    settle_frees!(backend)
    return nothing
end

# Every device array reachable from `x` through fields and array elements, each freed once
# (a model's embedding and output projection may be the same array).
function free_reachable!(a::AbstractArray, seen)
    a in seen && return nothing
    push!(seen, a)
    # `unsafe_free!` does nothing to host arrays
    isbitstype(eltype(a)) ? KernelAbstractions.unsafe_free!(a) : foreach(x -> free_reachable!(x, seen), a)
    return nothing
end
function free_reachable!(x, seen)
    (isbits(x) || x isa Union{Module, Type, Function, AbstractString, Symbol}) && return nothing
    foreach(i -> isdefined(x, i) && free_reachable!(getfield(x, i), seen), 1:nfields(x))
    return nothing
end

# Device memory the backend can still allocate, in bytes, or `nothing` if it cannot tell;
# and a way to give back what it keeps for reuse.
free_device_memory(::KernelAbstractions.Backend) = nothing
reclaim_device_memory!(::KernelAbstractions.Backend) = nothing

# Counts the device memory of the weights, the slots and the spare slots; the staging buffers and the upload mailbox are
# host-pinned (`host_alloc`), not device memory, and are not counted.
# Throws before anything is uploaded when what the model puts on the device would leave less than `DEVICE_RESERVE` of the
# device memory free,
# after collecting garbage and reclaiming what the backend keeps. An allocation that fails at full device memory is
# not safe to recover from on every driver. The file's size is an upper bound for the weights: a recipe may leave some
# of its tensors out. With `expert_bytes` (`pool_bytes` of the offload: slots filled by use, slots held for good, spare
# slots), the expert tensors are not counted: the device holds those slots in their place. `speculator` bytes (what a draft
# head adds beyond the file's tensors: `mtp_device_bytes`) are counted too. `select(name)` selects the tensors
# counted; `what` names them in the error.
function check_fits(f::GGUFForge.GGUFFile, backend; expert_bytes = nothing, speculator = 0, select = Returns(true), what = "the model's tensors")
    # The per-layer token embedding table stays in host memory (`HCHost`).
    held(t) = t.name != "per_layer_token_embd.weight" && select(t.name) && (isnothing(expert_bytes) || !contains(t.name, "_exps.weight"))
    weights = sum(t -> held(t) ? length(GGUFForge.raw_tensor_bytes(f, t.name)) : 0, f.tensor_infos; init = 0)
    experts = something(expert_bytes, (lru = 0, static = 0, spare = 0))
    need = weights + experts.lru + experts.static + experts.spare + speculator
    fits, free = fits_with_reserve(backend, need)
    fits && return nothing
    gib(x) = round(x / 2^30; digits = 2)
    spec = iszero(speculator) ? "" : lazy", the draft head's state, vocabulary rows, a speculator's buffers and trail $(gib(speculator)) GiB"
    parts = isnothing(expert_bytes) ? "" :
        lazy" (weights $(gib(weights)) GiB, expert slots filled by use $(gib(experts.lru)) GiB, static tier $(gib(experts.static)) GiB, spare slots $(gib(experts.spare)) GiB$spec)"
    error(lazy"$what take $(gib(need)) GiB$parts, before any state; $(gib(free)) GiB of device memory are free and $(gib(DEVICE_RESERVE)) GiB must stay free")
end

# Free device memory that every allocation leaves untouched. Past it the driver evicts device buffers into host
# memory instead of failing, and recorded launches and the runtime need room of their own.
const DEVICE_RESERVE = 3 << 29   # 1.5 GiB

# Whether `need` bytes leave `DEVICE_RESERVE` free (always, on a backend that does not report its memory), and the free
# memory read last. Collects garbage and reclaims what the backend keeps before it answers no.
function fits_with_reserve(backend, need)
    free = free_device_memory(backend)
    (isnothing(free) || free - need >= DEVICE_RESERVE) && return true, free
    GC.gc(true)
    reclaim_device_memory!(backend)
    free = free_device_memory(backend)
    return (isnothing(free) || free - need >= DEVICE_RESERVE), free
end

# Destroys every recorded step and chunk of `g`. A CUDA recording keeps the memory of the arrays it launches with
# allocated until it is destroyed, so freeing those arrays returns nothing while it exists.
function drop_recordings!(g::StepGraphs)
    for r in (g, g.chunks...)
        exec, r.exec, r.key = r.exec, nothing, map(_ -> -1, r.key)
        isnothing(exec) || finalize(exec)
    end
    return nothing
end
drop_recordings!(::Nothing) = nothing

# After the first recording into `g` (`StepGraphs` or `Recorded`), throws as `check_reserve` does, having dropped and
# finalized the graph.
function check_recording(g, backend, what)
    try
        check_reserve(backend, what)
    catch
        exec, g.exec, g.key = g.exec, nothing, map(_ -> -1, g.key)
        # The reserve error is the one to report, whatever destroying the graph does.
        try
            finalize(exec)
        catch
        end
        # A destroyed graph may give device memory back to the backend, where a later upload can land.
        settle_frees!(backend)
        rethrow()
    end
    return nothing
end

# Throws when less than `DEVICE_RESERVE` of the device memory is free now, `what` naming what has run: allocations
# made by a run (compiled kernels, recorded launches, the runtime's own) are not known before it.
function check_reserve(backend, what)
    fits, free = fits_with_reserve(backend, 0)
    fits && return nothing
    gib(x) = round(x / 2^30; digits = 2)
    error(lazy"after $what, $(gib(free)) GiB of device memory are free and $(gib(DEVICE_RESERVE)) GiB must stay free")
end

"""
    settle_frees!(backend)

Called after device memory is freed and before anything is uploaded to the device again;
nothing on most backends. On AMD GPUs, small uploads made after a large free can be zeroed
later (DESIGN.md, "Freed memory and zeroed uploads"), which this prevents.
"""
settle_frees!(::KernelAbstractions.Backend) = nothing

free_arrays!(a::AbstractArray) = isbitstype(eltype(a)) ? KernelAbstractions.unsafe_free!(a) : foreach(free_arrays!, a)
free_arrays!(t::Union{Tuple, NamedTuple}) = foreach(free_arrays!, t)
free_arrays!(::Nothing) = nothing
free_arrays!(c::BlockRows) = free_arrays!(c.data)

"""
    spawn_on_device(f, backend) -> Task

`Threads.@spawn f()`, with `f`'s launches going to the calling task's device.
"""
spawn_on_device(f, ::KernelAbstractions.Backend) = Threads.@spawn f()

recipe(::Val{A}, f, to_device) where {A} = throw(ArgumentError(lazy"no recipe for architecture $A"))
