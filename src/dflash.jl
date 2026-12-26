# DFlash2 drafter (llama.cpp's `src/models/dflash.cpp`, `dflash2.cpp`): a small transformer that
# reads the target's hidden states at a few layers and drafts a whole block of tokens in one
# forward pass. The file is `general.architecture = "dflash"`; its token embedding and output
# matrix are the target's. Only the DFLASH2 variant on the BASE backbone is loaded.

# The variant of a file, by llama.cpp's detection order: its tensors and keys decide, not a metadata value.
function dflash_variant(f::GGUFForge.GGUFFile)
    haskey(f.index, "markov_w1.weight") && return :DSPARK
    haskey(f.index, "selector_hidden.weight") && return :DFLASH2
    haskey(f.metadata, "lilicorr.hidden_size") && return :LILICORR
    return :DFLASH
end

# Tensors and keys the DFLASH2 graph here has no code for; a file holding one would be run
# without it. llama.cpp scales any matmul by a `NAME.scale` tensor next to `NAME.weight` and its
# input by `NAME.input_scale`; `check_dflash` refuses every such tensor.
const DFLASH_UNSUPPORTED_TENSORS = ("rope_freqs.weight", "fc_norm.weight", "token_embd_norm.weight", "token_embd.weight", "output.weight", "d2t")
const DFLASH_UNSUPPORTED_LAYER_TENSORS = (
    "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias", "attn_gate.weight", "post_attention_norm.weight",
    "post_ffw_norm.weight", "layer_output_scale.weight", "attn_sinks.weight", "ctx_mix.weight",
)
const DFLASH_UNSUPPORTED_KEYS = (
    "final_logit_softcapping", "embedding_scale", "attention.scale", "attention.value_scale",
    "selector_softcap_after_correction", "rope.dimension_sections", "attention.rope_pattern",
)

"""
    DFlashLayer(mats, vecs, window)

One drafter layer. `mats` holds its weights (`q`, `k`, `v`, `o`, `gate`, `up`, `down`,
`attn_conv_proj`, `ffn_conv_proj`) as [`QWeight`](@ref)s and `vecs` its vectors (`attn_norm`,
`q_norm`, `k_norm`, `ffn_norm`, `attn_conv_base`, `ffn_conv_base`) on the device. `window` is
the sliding window, 0 for a layer that attends to every cached position. When `q`, `k` and `v`
share a format and width, `mats.qkv` holds the three stacked in one buffer and `mats.kv` the key
and value rows of it, and `q`, `k`, `v` are views of it; otherwise `qkv` and `kv` are `nothing`.
"""
struct DFlashLayer{M <: NamedTuple, V <: NamedTuple}
    mats::M
    vecs::V
    window::Int
end

"""
    DFlashHead

A DFLASH2 drafter built by [`load_dflash`](@ref). `embed` and `output` are the target's
token embedding and raw output matrix (no output norm, logit scale or soft cap), shared with
it. `fc` maps the concatenated target features (the residual stream entering each of
`target_layers`, 0-based) to the drafter's width; `enc_norm` and `out_norm` are its norms
after `fc` and after the last layer. `selector` holds the `hidden`, `predecessor` and
`successor` tables of the token selector (`rank` values per token for the last two).
"""
struct DFlashHead{Ls <: Tuple, E <: QWeight, O <: QWeight, F <: QWeight, S <: NamedTuple, V}
    layers::Ls
    embed::E
    output::O
    fc::F
    selector::S
    enc_norm::V
    out_norm::V
    target_layers::Vector{Int}
    nembd::Int
    nheads::Int
    nkv::Int
    headdim::Int
    block_size::Int
    conv_kernel::Int
    conv_group::Int
    rank::Int
    topk::Int
    mask_token::Int
    eps::Float32
    rope_base::Float32
    causal::Bool
end

# Names of the tensors every DFLASH2 file must hold, for `nl` layers.
function dflash_required_tensors(nl)
    names = ["fc.weight", "enc.output_norm.weight", "output_norm.weight", "selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight"]
    for L in 0:(nl - 1), s in (
                "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                "attn_conv_base", "attn_conv_proj.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ffn_conv_base", "ffn_conv_proj.weight",
            )
        push!(names, "blk.$L.$s")
    end
    return names
end

# The (`K`, `M`) of tensor `name`: values per row and rows, as `QWeight` stores them.
function dflash_dims(f::GGUFForge.GGUFFile, name)
    dims = GGUFForge.tensor_meta(f, name).dims
    return dims[end], dims[end - 1]
end

# Throws `ArgumentError`, naming the file's problem with the numbers, unless `f` is a DFLASH2
# drafter on the BASE backbone that `target` can serve.
function check_dflash(f::GGUFForge.GGUFFile, target::Model)
    md = f.metadata
    arch = get(md, "general.architecture", nothing)
    arch == "dflash" || throw(ArgumentError(lazy"the GGUF's general.architecture is $(repr(arch)), not \"dflash\""))
    variant = dflash_variant(f)
    variant === :DFLASH2 ||
        throw(ArgumentError(lazy"the drafter is the $variant variant; only DFLASH2 is supported"))
    if get(md, "dflash.hyper_connection.count", 0) > 0 || haskey(md, "dflash.attention.kv_lora_rank")
        throw(ArgumentError("the drafter has a DSV4 or Mistral-Large-4 backbone; only the BASE backbone is supported"))
    end
    key(k) = get(() -> throw(ArgumentError(lazy"the drafter has no dflash.$k")), md, "dflash." * k)
    nl = Int(key("block_count"))
    for name in DFLASH_UNSUPPORTED_TENSORS
        haskey(f.index, name) && throw(ArgumentError(lazy"the drafter has tensor $name, which is not supported"))
    end
    for name in keys(f.index)
        (endswith(name, ".scale") || endswith(name, ".input_scale")) &&
            throw(ArgumentError(lazy"the drafter has tensor $name, which is not supported"))
    end
    for L in 0:(nl - 1), s in DFLASH_UNSUPPORTED_LAYER_TENSORS
        haskey(f.index, "blk.$L.$s") && throw(ArgumentError(lazy"the drafter has tensor blk.$L.$s, which is not supported"))
    end
    for k in DFLASH_UNSUPPORTED_KEYS
        haskey(md, "dflash." * k) && throw(ArgumentError(lazy"the drafter has the key dflash.$k, which is not supported"))
    end
    # llama.cpp scales the logits the selector reads by `logit_scale` unless it is 0; 1 leaves them unchanged.
    scale = get(md, "dflash.logit_scale", 1)
    scale in (0, 1) || throw(ArgumentError(lazy"the drafter's dflash.logit_scale is $scale; only 1 (or 0, no scale) is supported"))
    for k in keys(md)
        startswith(k, "dflash.rope.scaling.") && throw(ArgumentError(lazy"the drafter has the key $k, which is not supported"))
    end
    act = get(md, "dflash.hidden_activation", "silu")
    act == "silu" || throw(ArgumentError(lazy"the drafter's dflash.hidden_activation is $(repr(act)); only \"silu\" is supported"))
    tap = get(md, "dflash.target_feature_tap", "layer_input")
    tap == "layer_input" || throw(ArgumentError(lazy"the drafter's dflash.target_feature_tap is $(repr(tap)); only \"layer_input\" is supported"))
    for name in dflash_required_tensors(nl)
        haskey(f.index, name) || throw(ArgumentError(lazy"the drafter has no tensor $name"))
    end
    haskey(md, "tokenizer.ggml.mask_token_id") || throw(ArgumentError("the drafter has no tokenizer.ggml.mask_token_id"))
    target.embed.data isa HostRows &&
        throw(ArgumentError(lazy"the target's embedding table ($(target.embed.M) rows of $(target.embed.K)) is kept on the host; the drafter reads it on the device"))

    E = Int(key("embedding_length"))
    E == target.nembd || throw(ArgumentError(lazy"the drafter's embedding_length is $E, the target's $(target.nembd)"))
    layers = Int.(collect(key("target_layers")))
    isempty(layers) && throw(ArgumentError("the drafter's target_layers is empty"))
    all(l -> 0 <= l < nlayers(target), layers) ||
        throw(ArgumentError(lazy"the drafter's target_layers $layers are not all in 0:$(nlayers(target) - 1), the target's layers"))
    all(>(0), diff(layers)) || throw(ArgumentError(lazy"the drafter's target_layers $layers are not strictly ascending"))
    fcK, fcM = dflash_dims(f, "fc.weight")
    fcK == length(layers) * target.nembd && fcM == E ||
        throw(ArgumentError(lazy"fc.weight is $fcK by $fcM, but $(length(layers)) target layers of width $(target.nembd) need an input of $(length(layers) * target.nembd) and the output is $E wide"))
    V = target.output.w.M
    for name in ("selector_predecessor.weight", "selector_successor.weight")
        _, M = dflash_dims(f, name)
        M == V || throw(ArgumentError(lazy"$name has $M rows, the target's vocabulary has $V tokens"))
    end
    tokens = get(md, "tokenizer.ggml.tokens", nothing)
    isnothing(tokens) || length(tokens) == V ||
        throw(ArgumentError(lazy"the drafter's vocabulary has $(length(tokens)) tokens, the target's $V"))
    mask = Int(md["tokenizer.ggml.mask_token_id"])
    0 <= mask < V || throw(ArgumentError(lazy"the drafter's mask token id $mask is outside the vocabulary 0:$(V - 1)"))
    rank, topk = Int(key("selector_rank")), Int(key("selector_top_k"))
    topk > 0 && E >= topk * (topk + 1) ||
        throw(ArgumentError(lazy"selector_top_k = $topk needs a row of $(topk + topk^2) values within the embedding width $E"))
    sK, sM = dflash_dims(f, "selector_hidden.weight")
    sK == E && sM == rank || throw(ArgumentError(lazy"selector_hidden.weight is $sK by $sM, not $E by selector_rank = $rank"))
    for name in ("selector_predecessor.weight", "selector_successor.weight")
        fmt = quant_format(GGUFForge.tensor_meta(f, name).dtype)
        fmt isa BF16Format || iszero(rank % block_elems(fmt)) ||
            throw(ArgumentError(lazy"$name is $(nameof(typeof(fmt))), whose blocks of $(block_elems(fmt)) values do not divide selector_rank = $rank; such a table must be BF16"))
    end
    kernel, group = Int(key("conv_kernel_size")), Int(key("conv_group_size"))
    (group > 0 && iszero(E % group)) || throw(ArgumentError(lazy"conv_group_size = $group does not divide the embedding width $E"))
    for L in 0:(nl - 1), s in ("attn", "ffn")
        K, M = dflash_dims(f, "blk.$L.$(s)_conv_proj.weight")
        K == E && M == 2 * kernel * (E ÷ group) ||
            throw(ArgumentError(lazy"blk.$L.$(s)_conv_proj.weight is $K by $M, not $E by $(2 * kernel * (E ÷ group)) (2 sides of $kernel taps of $(E ÷ group) groups)"))
    end
    return nothing
end

"""
    load_dflash(f::GGUFForge.GGUFFile, to_device, target::Model) -> DFlashHead

The DFLASH2 drafter in `f`, its weights on the device with `to_device`, sharing `target`'s
token embedding and raw output matrix (not its output norm, logit scale or soft cap). Throws
`ArgumentError`, naming the numbers, for a file that is not a DFLASH2 drafter on the BASE
backbone (a DSPARK or LILICORR file is refused naming the variant), whose `fc` input is not
the target layers' width, whose vocabulary is not `target`'s, that has no
`tokenizer.ggml.mask_token_id`, or when `target`'s embedding is kept on the host, or when the file's tensors would leave less than
`DEVICE_RESERVE` of the free device memory.
"""
function load_dflash(f::GGUFForge.GGUFFile, to_device, target::Model)
    check_dflash(f, target)
    check_fits(f, get_backend(to_device(UInt8[])); what = "the DFlash drafter's tensors")
    md = f.metadata
    key(k) = md["dflash." * k]
    loader = WeightLoader(to_device)
    try
        host32(name) = vec(ggml_order(GGUFForge.tensor_data(f, name)))
        v32(name) = loader(host32(name))
        q(name) = QWeight(f, name, loader)
        # The selector tables are read by rows (`bf16_rows!`, as `Float32`), never multiplied.
        table(name) = QWeight(f, name, loader; products = false)
        nl = Int(key("block_count"))
        window = Int(get(md, "dflash.attention.sliding_window", 0))
        pattern = get(md, "dflash.attention.sliding_window_pattern", nothing)
        if window > 0
            pattern isa AbstractVector && length(pattern) == nl ||
                throw(ArgumentError(lazy"the drafter needs a sliding_window_pattern entry per layer, got $(repr(pattern))"))
        end
        layers = ntuple(nl) do i
            p = "blk.$(i - 1)."
            mats = (;
                dflash_attention(f, p, loader)..., o = q(p * "attn_output.weight"),
                gate = q(p * "ffn_gate.weight"), up = q(p * "ffn_up.weight"), down = q(p * "ffn_down.weight"),
                attn_conv_proj = q(p * "attn_conv_proj.weight"), ffn_conv_proj = q(p * "ffn_conv_proj.weight"),
            )
            vecs = (;
                attn_norm = v32(p * "attn_norm.weight"), q_norm = v32(p * "attn_q_norm.weight"), k_norm = v32(p * "attn_k_norm.weight"),
                ffn_norm = v32(p * "ffn_norm.weight"), attn_conv_base = v32(p * "attn_conv_base"), ffn_conv_base = v32(p * "ffn_conv_base"),
            )
            DFlashLayer(mats, vecs, window > 0 && Bool(pattern[i]) ? window : 0)
        end
        selector = (; hidden = q("selector_hidden.weight"), predecessor = table("selector_predecessor.weight"), successor = table("selector_successor.weight"))
        return DFlashHead(
            layers, target.embed, target.output.w, q("fc.weight"), selector, v32("enc.output_norm.weight"), v32("output_norm.weight"),
            Int.(collect(key("target_layers"))), Int(key("embedding_length")), Int(key("attention.head_count")), Int(key("attention.head_count_kv")),
            Int(key("attention.key_length")), Int(get(md, "dflash.block_size", 16)), Int(key("conv_kernel_size")), Int(key("conv_group_size")),
            Int(key("selector_rank")), Int(key("selector_top_k")), Int(md["tokenizer.ggml.mask_token_id"]),
            Float32(key("attention.layer_norm_rms_epsilon")), Float32(key("rope.freq_base")), dflash_causal(get(md, "dflash.attention.causal", false)),
        )
    catch
        foreach(free_arrays!, loader.allocated)
        rethrow()
    end
end

# Layer `p`'s query, key and value weights. When the three share a format and width they are one buffer `qkv` (the
# query rows, then the key rows, then the value rows): `q`, `k` and `v` are views of it, and `kv` the key and value rows
# together. Otherwise they are loaded apart, and `qkv` and `kv` are `nothing`.
function dflash_attention(f::GGUFForge.GGUFFile, p::AbstractString, loader)
    names = [p * "attn_q.weight", p * "attn_k.weight", p * "attn_v.weight"]
    layouts = map(n -> tensor_layout(f, n), names)
    _, _, fmt, K, _ = first(layouts)
    if !all(l -> l[3] === fmt && l[4] == K, layouts)
        q, k, v = map(n -> QWeight(f, n, loader), names)
        return (; q, k, v, qkv = nothing, kv = nothing)
    end
    qkv = only(projections(f, names, loader))
    nq, nk, nv = map(l -> l[5], layouts)
    return (; q = weight_rows(qkv, 0, nq), k = weight_rows(qkv, nq, nk), v = weight_rows(qkv, nq + nk, nv), qkv, kv = weight_rows(qkv, nq, nk + nv))
end

# Rows `r0:(r0 + m - 1)` (0-based) of `w`, as a weight over a view of its data. Throws unless they start at a multiple of 16
# bytes: the products read weights in 16-byte vector loads.
function weight_rows(w::QWeight, r0::Integer, m::Integer)
    0 <= r0 && 0 < m && r0 + m <= w.M || throw(ArgumentError(lazy"rows $r0:$(r0 + m - 1) are not within the weight's $(w.M) rows"))
    rowbytes = w.K ÷ block_elems(w.fmt) * block_bytes(w.fmt)
    off, s = r0 * rowbytes, sizeof(eltype(w.data))
    iszero(off % 16) ||
        throw(ArgumentError(lazy"row $r0 of a $(nameof(typeof(w.fmt))) weight of $(w.K) columns starts at byte $off, not a multiple of 16"))
    lo = firstindex(w.data) + off ÷ s
    return QWeight(view(w.data, lo:(lo + m * rowbytes ÷ s - 1)), w.fmt, w.K, m)
end

dflash_causal(x::Bool) = x
dflash_causal(x::AbstractString) = x == "true"

# Rows of a BF16 table whose rows hold `r` values, any `r` (the quantized-row kernels need whole
# blocks of 32): `out[(i - 1) * r + j]` is value `j` of row `rows[i]` (0-based), as a `Float32`.
@kernel function bf16_rows_kernel!(out, w, rows, r)
    i = @index(Global, Linear)
    t, j = fldmod(i - 1, r)
    e = Int(rows[t + 1]) * r + j
    half = (w[(e >> 1) + 1] >> (16 * (e & 1))) & 0x0000ffff
    out[i] = reinterpret(Float32, UInt32(half) << 16)
end

"""
    bf16_rows!(out, w, rows, r) -> out

Rows `rows` (0-based) of the BF16 table `w` (`UInt32` words of two values, rows of `r` values)
as `Float32`s, to `out[(i - 1) * r + 1 : i * r]`. Throws `ArgumentError` for a row outside the
table or an `out` that is too short.
"""
function bf16_rows!(out::DenseVec{Float32}, w::DenseVec{UInt32}, rows::DenseVec{<:Integer}, r::Integer)
    r > 0 || throw(ArgumentError(lazy"rows of $r values"))
    nrows = 2 * length(w) ÷ r
    length(out) >= length(rows) * r || throw(ArgumentError(lazy"out has $(length(out)) values but $(length(rows)) rows of $r need $(length(rows) * r)"))
    rh = Array(rows)
    all(x -> 0 <= x < nrows, rh) || throw(ArgumentError(lazy"row indices must be in 0:$(nrows - 1), got extrema $(extrema(rh))"))
    bf16_rows_kernel!(get_backend(out), 64)(out, w, rows, Int(r); ndrange = length(rows) * r)
    return out
end

# Rows `rows` (0-based, on the device and in range) of the selector table `w`, `w.K` values each, as `Float32`s.
table_rows!(out, w::QWeight{<:Any, BF16Format}, rows) = bf16_rows!(out, w.data, rows, w.K)
table_rows!(out, w::QWeight, rows) = launch_dequant_rows!(w.fmt, out, w.data, rows, w.K)

"""
    release!(head::DFlashHead) -> nothing

Frees the device memory of the head's own weights now. The token embedding and output matrix
it shares with its target model are left to the target.
"""
function release!(head::DFlashHead)
    seen = IdSet{Any}()
    push!(seen, head.embed.data)
    push!(seen, head.output.data)
    foreach(x -> free_reachable!(x, seen), (head.layers, head.fc, head.selector, head.enc_norm, head.out_norm))
    settle_frees!(get_backend(head.fc.data))
    return nothing
end

# --- State and the inject pass ------------------------------------------------------------

"""
    DFlashState(head::DFlashHead, target::Model; ctx, chunk, cache_k = F16Format(), cache_v = F16Format())

The drafter's keys and values for `ctx` positions, and the buffers of [`inject!`](@ref) for up
to `chunk` positions at once (`chunk` at least the head's `block_size`). `caches` holds one
[`KVCache`](@ref) per drafter layer, laid out as the target's: a layer with a sliding window
`w` keeps a ring of `w + chunk - 1` positions (position `p` in slot `p % nslots`), any other layer
`ctx` positions. The buffers of [`draft_block!`](@ref) for a block of `head.block_size` positions
are part of the state. Throws when the arrays would not fit in the free device memory. The arrays
are placed on the device of `head`.

The sequence's injected positions are `0:ds.valid[] - 1`: [`inject!`](@ref) extends them when it
writes at `ds.valid[]` or before it, and [`truncate_injected!`](@ref) shortens them. Saving or
restoring the drafter's state takes `valid` with the caches and `slot_pos`.
"""
struct DFlashState{C <: Tuple, A, P, I, B <: NamedTuple}
    caches::C
    g::A
    k::A
    v::A
    packed::P
    pos::I
    blk::B
    slot_pos::Vector{Vector{Int}}
    last_n::Base.RefValue{Int}
    valid::Base.RefValue{Int}
    ctx::Int
    chunk::Int
    topk::Int
end

function DFlashState(head::DFlashHead, target::Model; ctx::Integer, chunk::Integer, cache_k::KVFormat = F16Format(), cache_v::KVFormat = F16Format())
    ctx > 0 || throw(ArgumentError(lazy"ctx = $ctx must be positive"))
    chunk >= head.block_size ||
        throw(ArgumentError(lazy"chunk = $chunk is smaller than the drafter's block size of $(head.block_size)"))
    E, nk = head.nembd, head.nkv * head.headdim
    E == target.nembd || throw(DimensionMismatch(lazy"the drafter's width is $E, the target's $(target.nembd)"))
    head.fc.M == E || throw(DimensionMismatch(lazy"fc gives $(head.fc.M) values, the drafter's width is $E"))
    iseven(head.headdim) || throw(ArgumentError(lazy"head size $(head.headdim) is odd"))
    for (i, L) in enumerate(head.layers)
        (L.mats.k.K, L.mats.k.M, L.mats.v.K, L.mats.v.M) == (E, nk, E, nk) ||
            throw(DimensionMismatch(lazy"layer $i's attn_k is $(L.mats.k.K) by $(L.mats.k.M) and attn_v $(L.mats.v.K) by $(L.mats.v.M), not $E by $nk"))
        # `inject!` launches the key kernel without its argument checks.
        check_head_norms(nothing, L.vecs.k_norm, head.headdim)
    end
    check_block_dims(head)
    proto = head.enc_norm
    # Arrays are made like the head's own, on whatever device it is on.
    place(x) = copyto!(similar(proto, eltype(x), size(x)), x)
    return freeing_on_error(place) do td
        count_device_memory!(td)
        # A sliding layer's ring holds `window + chunk - 1` positions: a chunk of `chunk` positions
        # writes all its keys before the next chunk's queries read the window before them, so the
        # ring must hold the window plus the whole chunk less the position being read.
        caches = map(head.layers) do L
            ns = iszero(L.window) ? Int(ctx) : min(Int(ctx), L.window + Int(chunk) - 1)
            KVCache(kv_array(td, cache_k, head.headdim, head.nkv * ns), kv_array(td, cache_v, head.headdim, head.nkv * ns), ns)
        end
        scratch = maximum(w -> matmul_scratch_length(w.fmt, w.K, chunk), (head.fc, (L.mats.k for L in head.layers)..., (L.mats.v for L in head.layers)...))
        DFlashState(
            caches, td(zeros(Float32, chunk * E)), td(zeros(Float32, chunk * nk)), td(zeros(Float32, chunk * nk)),
            td(zeros(Float16, scratch)), td(zeros(Int32, chunk)), block_buffers(td, head, chunk), [fill(-1, c.nslots) for c in caches], Ref(0), Ref(0), Int(ctx), Int(chunk), head.topk,
        )
    end
end

"""
    release!(ds::DFlashState) -> nothing

Frees the state's device memory now.
"""
function release!(ds::DFlashState)
    backend = get_backend(ds.g)
    foreach(free_arrays!, (ds.caches, ds.g, ds.k, ds.v, ds.packed, ds.pos, values(ds.blk)...))
    settle_frees!(backend)
    return nothing
end

# The first `n` values of `a`: `a` itself when that is all of it, so that a full-length call
# hands the ops a plain array.
prefix(a, n) = n == length(a) ? a : view(a, 1:n)

"""
    inject!(ds::DFlashState, head::DFlashHead, feats, pos, T; prefer = nothing) -> ds

Writes the keys and values of every drafter layer for the `T` positions `pos, pos + 1, ...,
pos + T - 1` to `ds.caches`. `feats` holds `T` columns of `head.fc.K` values: the target's layer
inputs at `head.target_layers`, concatenated in that order, of each position. Each column goes
through `fc` and the encoder norm; every layer's `attn_k` and `attn_v` then read the result with
no layer norm or convolution, the keys are normed per head and rotated at their own position, and
the values are stored as they are. All `T` columns are multiplied at once. `T` must be at most
`ds.chunk` and `pos + T` at most `ds.ctx`.

When `pos` is at most `ds.valid[]`, the written positions continue the sequence and
`ds.valid[]` becomes `pos + T` (cells of later positions belong to a sequence this one
replaces); after a gap it is left as it is.

The products take the paths `product_route` gives them; `prefer` is as for [`draft_block!`](@ref).
"""
function inject!(ds::DFlashState, head::DFlashHead, feats::DenseVec{Float32}, pos::Integer, T::Integer; prefer = nothing)
    0 < T <= ds.chunk || throw(ArgumentError(lazy"T = $T must be in 1:$(ds.chunk)"))
    0 <= pos && pos + T <= ds.ctx || throw(ArgumentError(lazy"positions $pos:$(pos + T - 1) are not within the state's $(ds.ctx) positions"))
    length(feats) == T * head.fc.K || throw(DimensionMismatch(lazy"feats has $(length(feats)) values, not $T columns of $(head.fc.K)"))
    E, nk, hd = head.nembd, head.nkv * head.headdim, head.headdim
    g = prefix(ds.g, E * T)
    scratch = (; packed = ds.packed, act = nothing, few = ds.blk.few)
    dflash_product!(g, head.fc, feats, T, scratch; prefer)
    rmsnorm!(g, g, head.enc_norm, head.eps, E)
    positions = prefix(ds.pos, T)
    copyto!(positions, Int32.(pos:(pos + T - 1)))
    kb, vb = prefix(ds.k, nk * T), prefix(ds.v, nk * T)
    for (L, c) in zip(head.layers, ds.caches)
        dflash_product!(kb, L.mats.k, g, T, scratch; prefer)
        dflash_product!(vb, L.mats.v, g, T, scratch; prefer)
        # No query heads: the keys are normed and rotated into the cache, the values stored as they are.
        launch_attn_heads!(kb, kb, vb, 0, 0, 0, nk, c.k, c.v, nothing, L.vecs.k_norm, nothing, positions, head.rope_base, 1.0f0, head.eps, hd, 0, head.nkv, hd, false, 1.0f0)
    end
    for (record, c) in zip(ds.slot_pos, ds.caches), p in pos:(pos + T - 1)
        record[p % c.nslots + 1] = p
    end
    # Positions after a gap do not extend the sequence's injected ones.
    pos <= ds.valid[] && (ds.valid[] = pos + T)
    return ds
end

"""
    truncate_injected!(ds::DFlashState, len) -> ds

Forgets the injected cells of positions `len` and later: `ds.valid[]` becomes at most `len`, and
[`draft_block!`](@ref) refuses a block that would attend one of those cells until `inject!`
writes it again.
"""
function truncate_injected!(ds::DFlashState, len::Integer)
    len >= 0 || throw(ArgumentError(lazy"cannot keep $len positions"))
    for record in ds.slot_pos
        replace!(p -> p >= len ? -1 : p, record)
    end
    ds.valid[] = min(ds.valid[], Int(len))
    return ds
end

# --- Saving and restoring the drafter's state ---------------------------------------------

"""
    DFlashSaved

A copy of the sequence state of a [`DFlashState`](@ref): its caches as a [`Snapshot`](@ref) or a
[`SequenceSave`](@ref) copies a target's (a snapshot holds the sliding layers' rings, a sequence save
also the other layers' first `len` positions), the ring records `slot_pos` of the same cells (a
record of a layer whose cells a snapshot leaves out is empty), and the injected length `valid`.
"""
mutable struct DFlashSaved{R}
    caches::R
    slot_pos::Vector{Vector{Int}}
    valid::Int
end

# The cells of the first `len` positions and their records; a ring's whole. A full layer's cells before
# a snapshot's position stay in place until it is restored (only later positions are written), so a
# snapshot (`len = 0`) needs no record of them.
saved_records(ds::DFlashState, len) = [r[1:(c.nslots < ds.ctx ? c.nslots : len)] for (r, c) in zip(ds.slot_pos, ds.caches)]

saved_state(ds::DFlashState, nctx, dup) = DFlashSaved(saved_state(ds.caches, ds.ctx, dup), saved_records(ds, 0), ds.valid[])
saved_state(s::DFlashSaved, nctx, dup) = DFlashSaved(saved_state(s.caches, nctx, dup), deepcopy(s.slot_pos), s.valid)
sequence_state(ds::DFlashState, nctx, len, take) = DFlashSaved(sequence_state(ds.caches, ds.ctx, len, take), saved_records(ds, len), ds.valid[])

function transfer_state!(dst::DFlashSaved, src::DFlashState)
    transfer_state!(dst.caches, src.caches)
    foreach((d, s) -> copyto!(d, 1, s, 1, length(d)), dst.slot_pos, src.slot_pos)
    dst.valid = src.valid[]
    return nothing
end
function transfer_state!(dst::DFlashState, src::DFlashSaved)
    transfer_state!(dst.caches, src.caches)
    foreach((d, s) -> copyto!(d, 1, s, 1, length(s)), dst.slot_pos, src.slot_pos)
    dst.valid[] = src.valid
    return nothing
end
function restore_sequence!(dst::DFlashState, src::DFlashSaved)
    restore_sequence!(dst.caches, src.caches)
    foreach((d, s) -> copyto!(d, 1, s, 1, length(s)), dst.slot_pos, src.slot_pos)
    dst.valid[] = src.valid
    return nothing
end

free_arrays!(s::DFlashSaved) = free_arrays!(s.caches)
tree_nbytes(s::DFlashSaved) = tree_nbytes(s.caches) + sum(sizeof, s.slot_pos; init = 0)

"""
    snapshot(st::ModelState, ds::DFlashState; host = false) -> Snapshot

A [`Snapshot`](@ref) of the target's state `st` and of its DFlash drafter's `ds` together: the
drafter's rings, ring records and injected length go with the target's non-rollbackable parts.
[`snapshot!`](@ref), [`restore!`](@ref) and
[`snapshot_nbytes`](@ref) take both states as well; with `nothing` for `ds` they are the target's
alone. After `restore!`, [`truncate_injected!`](@ref) at the snapshot's position forgets the
drafter's cells of later positions.
"""
snapshot(st::ModelState, ds::DFlashState; host::Bool = false) = Snapshot(saved_state(((st.states, st.aux), ds), st.nctx, host ? Array : copy))
snapshot(st::ModelState, ::Nothing; host::Bool = false) = snapshot(st; host)
snapshot!(snap::Snapshot, st::ModelState, ds::DFlashState) = (transfer_state!(snap.saved, ((st.states, st.aux), ds)); snap)
snapshot!(snap::Snapshot, st::ModelState, ::Nothing) = snapshot!(snap, st)
restore!(st::ModelState, ds::DFlashState, snap::Snapshot) = (transfer_state!(((st.states, st.aux), ds), snap.saved); st)
restore!(st::ModelState, ::Nothing, snap::Snapshot) = restore!(st, snap)
function snapshot_nbytes(st::ModelState, ds::DFlashState)
    n = Ref(0)
    saved = saved_state(ds, ds.ctx, a -> (n[] += sizeof(a); a))
    return snapshot_nbytes(st) + n[] + sum(sizeof, saved.slot_pos; init = 0)
end
snapshot_nbytes(st::ModelState, ::Nothing) = snapshot_nbytes(st)

"""
    save_sequence(ds::DFlashState, len) -> SequenceSave

The DFlash drafter's sequence state after its first `len` positions in host memory, as
[`save_sequence`](@ref) copies a target's: every layer's cells of those positions (a ring's
whole), their ring records and the injected length. [`load_sequence!`](@ref) puts it back and
[`sequence_nbytes`](@ref) counts it.
"""
save_sequence(ds::DFlashState, len::Integer) = SequenceSave(sequence_state(ds, ds.ctx, len, host_prefix), Int(len))
load_sequence!(ds::DFlashState, save::SequenceSave) = (restore_sequence!(ds, save.saved); ds)
function sequence_nbytes(ds::DFlashState, len::Integer)
    c = ByteCount(Ref(0))
    sequence_state(ds.caches, ds.ctx, len, (a, n) -> host_prefix(c, a, n))
    return c.n[] + sum(c -> sizeof(Int) * (c.nslots < ds.ctx ? c.nslots : len), ds.caches; init = 0)
end

# --- The draft pass -------------------------------------------------------------------------

# The block buffers of a state, for a block of `head.block_size` positions (`n` = one fewer drafted rows):
# token ids and positions of the block; the residual stream `x`, a normed or convolved copy `h`, a second
# copy `o`, the convolution coefficients `dyn`, queries, keys, values and attention output of one layer, the
# feed-forward gate and up activations; the final hidden rows `res` of rows 1..n, their `logits`, the
# top-k candidates `cand` with their logits `unary`, the selector's `sgate`, the predecessor ids `pids`
# (the anchor, then the candidates of rows 1..n-1) with their table rows `prows`, the successors' `srows`,
# and the lattice `lat` of `k + k^2` values per row; `probs`, the probabilities of a sampled draft's candidates;
# `tids` and `tvals`, the best `k` of each span of the vocabulary that `topk_rows!` merges; `few`, the scratch of
# any `matmul_few!` of the block's `T` columns or of up to `chunk` injected ones. `logits` also holds `block_attention!`'s
# partials, at least one split of them.
function block_buffers(td, head::DFlashHead, chunk::Integer)
    T, E, k, r = head.block_size, head.nembd, head.topk, head.rank
    n = T - 1
    nq, nk = head.nheads * head.headdim, head.nkv * head.headdim
    ff = maximum(L -> L.mats.gate.M, head.layers)
    cd = maximum(L -> max(L.mats.attn_conv_proj.M, L.mats.ffn_conv_proj.M), head.layers)
    npred = 1 + (n - 1) * k
    weights = (head.output, head.selector.hidden, (w for L in head.layers for w in values(L.mats) if !isnothing(w))...)
    scratch = maximum(w -> matmul_scratch_length(w.fmt, w.K, T), weights)
    ff_in = maximum(L -> L.mats.down.K, head.layers)
    injected = (head.fc, (L.mats.k for L in head.layers)..., (L.mats.v for L in head.layers)...)
    few = max(few_scratch(weights, T), few_scratch(injected, min(chunk, last(FEW_COLS))))
    nspan = cld(head.output.M, TOPK_SPAN)
    f32(len) = td(zeros(Float32, len))
    i32(len) = td(zeros(Int32, len))
    return (;
        tok = i32(T), bpos = i32(T), x = f32(E * T), h = f32(E * T), o = f32(E * T), dyn = f32(cd * T), q = f32(nq * T), kb = f32(nk * T),
        vb = f32(nk * T), att = f32(nq * T), gate = f32(ff * T), up = f32(ff * T), res = f32(E * n), logits = f32(max(head.output.M * n, block_split_length(head.nheads, head.headdim, T))),
        cand = i32(k * n), unary = f32(k * n), sgate = f32(r * n), pids = i32(npred), prows = f32(r * npred), srows = f32(r * k * n),
        lat = f32(n * (k + k * k)), probs = f32(k * n), tids = i32(k * n * nspan), tvals = f32(k * n * nspan), packed = td(zeros(Float16, scratch)),
        act = f32(ff_in * T), few = td(zeros(Int8, few)),
    )
end

# Throws `DimensionMismatch` unless the head's tensors have the shapes the draft pass reads them with.
function check_block_dims(head::DFlashHead)
    E, hd = head.nembd, head.headdim
    nq, nk = head.nheads * hd, head.nkv * hd
    head.block_size >= 2 || throw(ArgumentError(lazy"the drafter's block size is $(head.block_size); a block needs the anchor and one more position"))
    iszero(head.nheads % head.nkv) || throw(DimensionMismatch(lazy"$(head.nheads) query heads do not divide into $(head.nkv) key/value heads"))
    cd = 2 * head.conv_kernel * (E ÷ head.conv_group)
    for (i, L) in enumerate(head.layers)
        ff = L.mats.gate.M
        want = (; q = (E, nq), k = (E, nk), v = (E, nk), o = (nq, E), gate = (E, ff), up = (E, ff), down = (ff, E), attn_conv_proj = (E, cd), ffn_conv_proj = (E, cd))
        for (name, (K, M)) in pairs(want)
            w = L.mats[name]
            (w.K, w.M) == (K, M) || throw(DimensionMismatch(lazy"layer $i's $name is $(w.K) by $(w.M), not $K by $M"))
        end
        for (name, M) in ((:qkv, nq + 2nk), (:kv, 2nk))
            w = L.mats[name]
            isnothing(w) || (w.K, w.M) == (E, M) || throw(DimensionMismatch(lazy"layer $i's $name is $(w.K) by $(w.M), not $E by $M"))
        end
        check_head_norms(L.vecs.q_norm, L.vecs.k_norm, hd)
        (length(L.vecs.attn_norm), length(L.vecs.ffn_norm), length(L.vecs.attn_conv_base), length(L.vecs.ffn_conv_base)) == (E, E, E * head.conv_kernel * 2, E * head.conv_kernel * 2) ||
            throw(DimensionMismatch(lazy"layer $i's norms or convolution bases do not have $E values (and $(E * head.conv_kernel * 2))"))
    end
    V = head.output.M
    (head.embed.K, head.output.K, head.embed.M) == (E, E, V) ||
        throw(DimensionMismatch(lazy"the shared embedding is $(head.embed.K) by $(head.embed.M) and the output matrix $(head.output.K) by $V, the drafter's width is $E"))
    s = head.selector
    ((s.hidden.K, s.hidden.M), (s.predecessor.K, s.predecessor.M), (s.successor.K, s.successor.M)) == ((E, head.rank), (head.rank, V), (head.rank, V)) ||
        throw(DimensionMismatch(lazy"the selector tables are not $E by $(head.rank) and $(head.rank) by $V"))
    length(head.out_norm) == E || throw(DimensionMismatch(lazy"out_norm has $(length(head.out_norm)) values, not $E"))
    return nothing
end

# Output `t`'s channel `c` of the block convolution: the taps `0:min(K, T) - 1` of the weights `dyn + base` of token `t`
# (coefficient of group `c ÷ g`, tap, `side` in the column of `ld` values of `dyn`; `base` is channel fastest, then tap,
# then side) times the inputs of `t - tap`, none before the block's first token. With `Val(true)` the output is added to
# `out`'s value, a single `Float32` sum.
@kernel function block_conv_kernel!(out, x, dyn, base, side, ld, ::Val{G}, ::Val{E}, ::Val{K}, ::Val{A}) where {G, E, K, A}
    i = @index(Global, Linear) - 1
    t, c = divrem(i, E)
    ng = E ÷ G
    gi = c ÷ G
    acc = 0.0f0
    for tap in 0:(K - 1)
        if tap <= t
            w = dyn[t * ld + gi + ng * (tap + K * side) + 1] + base[c + E * (tap + K * side) + 1]
            acc = muladd(w, x[(t - tap) * E + c + 1], acc)
        end
    end
    out[i + 1] = A ? out[i + 1] + acc : acc
end

# `out` = the block convolution of `x`, or with `accumulate` `out` plus it.
function block_conv!(out, x, dyn, base, side, head; accumulate::Bool = false)
    E = head.nembd
    ld = 2 * head.conv_kernel * (E ÷ head.conv_group)
    block_conv_kernel!(get_backend(out), 256)(out, x, dyn, base, side, ld, Val(head.conv_group), Val(E), Val(head.conv_kernel), Val(accumulate); ndrange = length(x))
    return out
end

# One workgroup of `HD` threads per (token, query head). Token `t` is at position `pos0 + t` and attends the
# positions `first_position(pos0 + t, window)` to `last` (itself when `causal`) of the caches (position `p` in slot
# `p % NS`, `HD × NKV` values per slot). Only those slots are read, so cells of other positions that share
# a ring with them, or that a longer block left above `last`, never enter. Keys go through in steps of `HD`:
# each thread scores one key, then each thread folds the step's keys into the online softmax and the
# weighted sum of its own value dimension.
@kernel function block_attention_kernel!(out, q, kc, vc, pos0, window, last, causal, scale, ::Val{NS}, ::Val{HD}, ::Val{NH}, ::Val{NKV}) where {NS, HD, NH, NKV}
    li = @index(Local, Linear)
    t, h = divrem(@index(Group, Linear) - 1, NH)
    kvh = h ÷ (NH ÷ NKV)
    qs = @localmem Float32 (HD,)
    sc = @localmem Float32 (HD,)
    p1 = pos0 + t
    lo = first_position(p1, window)
    hi = causal ? p1 : last
    qs[li] = q[(t * NH + h) * HD + li]
    @synchronize
    m = -Inf32
    z = 0.0f0
    acc = 0.0f0
    c0 = lo
    while c0 <= hi
        j = c0 + li - 1
        s = -Inf32
        if j <= hi
            kbase = ((j % NS) * NKV + kvh) * HD
            d = 0.0f0
            for e in 1:HD
                d = muladd(qs[e], Float32(kc[kbase + e]), d)
            end
            s = d * scale
        end
        sc[li] = s
        @synchronize
        nk = min(HD, hi - c0 + 1)
        mn = m
        for i in 1:nk
            mn = max(mn, sc[i])
        end
        a = exp(m - mn)
        acc *= a
        z *= a
        for i in 1:nk
            w = exp(sc[i] - mn)
            z += w
            acc = muladd(w, Float32(vc[(((c0 + i - 1) % NS) * NKV + kvh) * HD + li]), acc)
        end
        m = mn
        @synchronize
        c0 += HD
    end
    out[(t * NH + h) * HD + li] = acc / z
end

"""
    block_attention!(out, q, kcache, vcache, scratch, positions, pos0, n, hd, nh, nkv, ns; window, causal, qstride = hd * nh, groups = nothing, info = nothing) -> out

The drafter's attention of the block at positions `pos0 .. pos0 + n` (`positions`, a device array of them) on
`attention!`'s mma path: row `t` (from 0) attends `first_position(pos0 + t, window)` to `pos0 + t` when `causal`, else
to `pos0 + n`, of the caches (`hd × nkv × ns`, position `p` in slot `p % ns`). The queries (token `t` from
`t * qstride`) are already scaled. `groups` workgroups in all, else as many as can be resident, and at most as many
splits as `scratch` holds, `block_split_length(nh, hd, n + 1)` values each; it needs one. With `info`, a `Ref`, stores
the number of splits launched in it.
"""
function block_attention!(
        out, q, kcache, vcache, scratch, positions, pos0::Integer, n::Integer, hd, nh, nkv, ns;
        window::Integer, causal::Bool, qstride::Integer = hd * nh, groups = nothing, info = nothing,
    )
    T = n + 1
    check_cache_rows(kcache, hd)
    check_cache_rows(vcache, hd)
    iszero(nh % nkv) || throw(ArgumentError(lazy"$nh query heads are not a multiple of $nkv key/value heads"))
    0 <= pos0 && 0 <= n || throw(ArgumentError(lazy"the block at pos0 = $pos0 with n = $n has negative positions"))
    backend = get_backend(q)
    W = default_reduction_width(backend)
    iszero(hd % W) || throw(ArgumentError(lazy"head size $hd is not a multiple of the reduction width $W"))
    wg = 256
    G = nh ÷ nkv
    mma_attention(backend, W, G, (q, kcache, vcache)) && iszero(qstride % 8) ||
        throw(ArgumentError(lazy"block_attention! needs the mma path: $G query heads per key/value head, reduction width $W, 16-byte aligned arrays, qstride $qstride a multiple of 8"))
    cache_length(kcache) == cache_length(vcache) == hd * nkv * ns ||
        throw(DimensionMismatch(lazy"the caches have $(cache_length(kcache)) and $(cache_length(vcache)) values, hd * nkv * ns = $(hd * nkv * ns)"))
    length(q) >= n * qstride + hd * nh || throw(DimensionMismatch(lazy"q has $(length(q)) values, the block needs n * qstride + hd * nh = $(n * qstride + hd * nh)"))
    length(positions) >= T || throw(DimensionMismatch(lazy"positions has $(length(positions)) entries, the block $T"))
    blast = Int(pos0 + n)
    span = blast - first_position(pos0, window) + 1
    span <= ns || throw(ArgumentError(lazy"a span of $span positions does not fit a cache of $ns slots"))
    split = block_split_length(nh, hd, T)
    length(scratch) >= split || throw(DimensionMismatch(lazy"scratch has $(length(scratch)) values, one split of the block needs $split"))
    length(out) >= hd * nh * T || throw(DimensionMismatch(lazy"out has $(length(out)) values, the block needs $(hd * nh * T)"))
    tg = mma_tokens(T, G)
    kern, args = attention_mma_setup(backend, scratch, q, kcache, vcache, positions, Int(window), hd, nh, nkv, ns, wg, tg, blast, Val(!causal))
    total = isnothing(groups) ? prod(resident_groups(kern, args, wg)) : Int(groups)
    # `attention_splits` launches at most `max(1, total ÷ nkv)` splits.
    nsplits = attention_splits(cld(span, ATTN_CHUNK), nkv, min(total, length(scratch) ÷ split * nkv))
    isnothing(info) || (info[] = nsplits)
    ngx = cld(T, tg) * Int(nkv)
    gxs = padded_groups(ngx * nsplits, wg) == ngx * nsplits ? ngx : ngx + 1
    kern(Base.setindex(Base.setindex(Base.setindex(args, nsplits, 9), T, 10), Int(qstride), 11)...; ndrange = (wg * gxs, nsplits))
    combine_attention!(out, scratch, nsplits, hd, nh, T, wg, W, backend)
    return out
end

# The values of one split of `block_attention!`'s partials for `T` tokens: `hd` sums, a maximum and a total weight per
# query head and token.
block_split_length(nh, hd, T) = T * nh * (hd + 2)

# The queries of the block's tokens, normed, rotated and scaled by `qscale` in place at `positions`: `attn_heads_kernel!`
# with no key or value heads.
function launch_q_heads!(q, qw, kcache, vcache, positions, head, qscale)
    backend = get_backend(q)
    W = default_reduction_width(backend)
    wg = 256
    nh, hd = head.nheads, head.headdim
    check_workgroup_memory("attn_heads_kernel!", 4 * (Int(hd) + wg + 32), backend)
    attn_heads_kernel!(backend, wg)(
        q, q, q, cache_data(kcache), cache_data(vcache), nothing, nothing, qw, nothing, nothing, positions, head.rope_base, 1.0f0, head.eps, Float32(qscale),
        0, 0, 0, nh * hd, Val(false), Val(hd), Val(hd), Val(nh), Val(0), Val(1), Val(wg), Val(W), backend; ndrange = wg * nh * length(positions)
    )
    return q
end

# Values per workgroup of `topk_rows!`'s first launch.
const TOPK_SPAN = 4096

# The `k` best of each span of `S` values of each column of `L` values of `src`, `P = cld(L, S)` spans per column:
# workgroup `g` (0-based) takes span `g % P` of column `g ÷ P` and writes its ids to `ids[g * k + 1 : (g + 1) * k]`
# and their values to `vals`, best first, the lower id first among equal values. The ids are `srcids`' entries
# beside the values, or with `srcids === nothing` the 0-based positions in the column. A span of fewer than `k`
# values fills the rest with `-Inf32` at id `typemax(Int32)`, which any value of the column beats. The workgroup
# finds the best value after the previous one in that order, `k` times. Each work-item holds its `R` values of the
# span (`S <= R * WG`) in registers across the passes; slots past the span hold NaN, which no comparison selects.
@kernel function topk_rows_kernel!(ids, vals, src, srcids, L, S, P, k, ::Val{WG}, ::Val{R}) where {WG, R}
    li = @index(Local, Linear)
    g = @index(Group, Linear) - 1
    row, part = divrem(g, P)
    hi = min(L, (part + 1) * S)
    bv = @localmem Float32 (WG,)
    bi = @localmem Int32 (WG,)
    xs = @private Float32 (R,)
    js = @private Int32 (R,)
    for q in 1:R
        i = part * S + li + (q - 1) * WG
        xs[q] = i <= hi ? src[row * L + i] : NaN32
        js[q] = i > hi ? typemax(Int32) : isnothing(srcids) ? (i - 1) % Int32 : srcids[row * L + i]
    end
    pv = Inf32
    pj = Int32(-1)
    for r in 0:(k - 1)
        v = -Inf32
        idx = Int32(typemax(Int32))
        for q in 1:R
            a = xs[q]
            j = js[q]
            if (a < pv || (a == pv && j > pj)) && better(v, idx, a, j)
                v = a
                idx = j
            end
        end
        bv[li] = v
        bi[li] = idx
        @synchronize
        for st in 1:trailing_zeros(WG)
            s = WG >> st
            if li <= s && better(bv[li], bi[li], bv[li + s], bi[li + s])
                bv[li] = bv[li + s]
                bi[li] = bi[li + s]
            end
            @synchronize
        end
        pv = bv[1]
        pj = bi[1]
        if li == 1
            ids[g * k + r + 1] = pj
            vals[g * k + r + 1] = pv
        end
        @synchronize
    end
end

"""
    topk_rows!(ids, vals, logits, V, k; part_ids, part_vals) -> ids

The `k` largest values of each of the `length(logits) ÷ V` columns of `V` logits: their 0-based ids to `ids` and
the values to `vals` (`k` per column, largest first, the lower id first among equal values). Any `V`, unlike
[`route_topk!`](@ref), which takes at most 1024.

Columns longer than `TOPK_SPAN` values take two launches: the `k` best of each span of `TOPK_SPAN`, to `part_ids`
and `part_vals` (at least `k * cld(V, TOPK_SPAN)` values per column; allocated when not given), then the `k` best
of those.
"""
function topk_rows!(
        ids::DenseVec{Int32}, vals::DenseVec{Float32}, logits::DenseVec{Float32}, V::Integer, k::Integer;
        part_ids = nothing, part_vals = nothing,
    )
    V > 0 && iszero(length(logits) % V) || throw(ArgumentError(lazy"length(logits) = $(length(logits)) is not a multiple of V = $V"))
    n = length(logits) ÷ V
    1 <= k <= V || throw(ArgumentError(lazy"cannot select $k of $V values"))
    length(ids) == k * n && length(vals) == k * n || throw(DimensionMismatch(lazy"ids and vals need $k values for each of $n columns, got $(length(ids)) and $(length(vals))"))
    backend, wg = get_backend(logits), 256
    P = cld(Int(V), TOPK_SPAN)
    if P == 1
        topk_rows_kernel!(backend, wg)(ids, vals, logits, nothing, Int(V), Int(V), 1, Int(k), Val(wg), Val(TOPK_SPAN ÷ wg); ndrange = wg * n)
        return ids
    end
    L = P * Int(k)
    tids = isnothing(part_ids) ? similar(ids, L * n) : part_ids
    tvals = isnothing(part_vals) ? similar(vals, L * n) : part_vals
    length(tids) >= L * n && length(tvals) >= L * n ||
        throw(DimensionMismatch(lazy"part_ids and part_vals need $L values for each of $n columns, got $(length(tids)) and $(length(tvals))"))
    topk_rows_kernel!(backend, wg)(tids, tvals, logits, nothing, Int(V), TOPK_SPAN, P, Int(k), Val(wg), Val(TOPK_SPAN ÷ wg); ndrange = wg * n * P)
    topk_rows_kernel!(backend, wg)(ids, vals, tvals, tids, L, L, 1, Int(k), Val(wg), Val(cld(L, wg)); ndrange = wg * n)
    return ids
end

# Value `w` of row `i` (0-based) of the lattice: for `w < k`, candidate `w`'s token id as a `Float32`; after that, entry
# `j * k + c` is `successor(cand[i][c]) · (predecessor(p_j) .* gate[i]) + unary[i][c]`, with `p_j` the anchor in row 0 and
# candidate `j` of row `i - 1` after it.
@kernel function lattice_kernel!(lat, cand, unary, prows, srows, sgate, ::Val{K}, rank) where {K}
    o = @index(Global, Linear) - 1
    i, w = divrem(o, K + K * K)
    if w < K
        lat[o + 1] = Float32(cand[i * K + w + 1])
    else
        j, c = divrem(w - K, K)
        pr = i == 0 ? 0 : 1 + (i - 1) * K + j
        s = 0.0f0
        for r in 1:rank
            s = muladd(srows[(i * K + c) * rank + r], prows[pr * rank + r] * sgate[i * rank + r], s)
        end
        lat[o + 1] = s + unary[i * K + c + 1]
    end
end

"""
    draft_block!(ds::DFlashState, head::DFlashHead, anchor, pos0, n; prefer = nothing) -> ds

Runs the block `[anchor; mask × n]` at the positions `pos0 .. pos0 + n` through the drafter and leaves its
selector lattice in `ds.blk.lat`, for [`select_drafts!`](@ref). The rows are the embeddings of the block's
tokens (the target's, with no norm; the mask token's for the `n` masks). Each layer norms its rows, convolves them
with the weights `attn_conv_proj` gives each token, attends, convolves the output with the same weights' other side,
adds the residual, and does the same around the feed-forward block. A query attends the cells injected at the
positions of its window before `pos0` and the whole block, the block's own keys and values being written to the
caches at their positions first. Only the cells of positions from `first_position(position, window)` to `pos0 + n`
are read, so cells above `pos0 + n` that an earlier block left do not matter. The layers' sliding window is the standard one
(a key at `p0` is hidden from a query at `p1` when `p1 - p0 >= window`), inside the block too.

Rows `1..n` of the final hidden states go through the target's raw output matrix (no logit scale or soft cap); the anchor's
row has no logits. The `head.topk` best tokens of each row over the whole vocabulary, in `ds.blk.cand`, and the
selector's scores (`lat`, `head.topk + head.topk^2` values per row: the candidates' ids, then the score of successor `c` after
predecessor `j` at `head.topk + j * head.topk + c`, 0-based) are computed on the device.

Each product takes the path `product_route` gives it (`dflash_product!`); `prefer = :few`, `:cols` or `:tile` takes that path wherever the weight and the number of columns allow it.

`n + 1` is at most `head.block_size`, and the positions must be inside the state's `ctx`. Every position from
`first_position(pos0, window)` to `pos0 - 1` of each layer must be held by its ring as an injected cell: the host
record `ds.slot_pos[layer][p % nslots + 1]` is `p` after `inject!` wrote `p` there, the number of the later position that took the
slot, or `-1` for a slot never injected or taken by a block's own cell. Otherwise the call throws before launching anything (a zero or
overwritten cell would be attended as a key, not skipped). A layer without a window needs `0` to `pos0 - 1`.
"""
function draft_block!(ds::DFlashState, head::DFlashHead, anchor::Integer, pos0::Integer, n::Integer; prefer = nothing)
    T = n + 1
    n > 0 && T <= head.block_size ||
        throw(ArgumentError(lazy"a block of $T positions (the anchor and $n masks) does not fit the drafter's block size of $(head.block_size)"))
    0 <= pos0 && pos0 + T <= ds.ctx || throw(ArgumentError(lazy"positions $pos0:$(pos0 + n) are not within the state's $(ds.ctx) positions"))
    0 <= anchor < head.embed.M || throw(ArgumentError(lazy"the anchor token $anchor is outside the vocabulary 0:$(head.embed.M - 1)"))
    for (L, c) in zip(head.layers, ds.caches)
        c.k isa DenseVec{<:AbstractFloat} && c.v isa DenseVec{<:AbstractFloat} ||
            throw(ArgumentError("the drafter's key and value caches must hold plain floats to be read by the block attention"))
        reach = iszero(L.window) ? pos0 + T : min(L.window + n, pos0 + T)
        reach <= c.nslots || throw(ArgumentError(lazy"a ring of $(c.nslots) slots cannot hold the $reach positions a block of $T at $pos0 attends"))
    end
    # A cell the ring does not hold as an injected one (never written, overwritten, or a block's own) would be
    # attended as a key, not skipped.
    for (l, (L, c)) in enumerate(zip(head.layers, ds.caches)), p in first_position(pos0, L.window):(pos0 - 1)
        ds.slot_pos[l][p % c.nslots + 1] == p ||
            throw(ArgumentError(lazy"layer $l's ring does not hold position $p, which the block at $pos0 attends: it was never injected, or a later write took its slot"))
    end
    ds.last_n[] = 0
    # The block's own cells take their slots.
    for (record, c) in zip(ds.slot_pos, ds.caches), p in pos0:(pos0 + n)
        record[p % c.nslots + 1] = -1
    end
    b = ds.blk
    E, hd, nh, nkv = head.nembd, head.headdim, head.nheads, head.nkv
    nq, nk, k = nh * hd, nkv * hd, head.topk
    V = head.output.M
    mm!(y, w, x, t = T; kw...) = dflash_product!(y, w, x, t, b; prefer, kw...)
    x, h, o, dyn = prefix(b.x, E * T), prefix(b.h, E * T), prefix(b.o, E * T), prefix(b.dyn, length(b.dyn) ÷ head.block_size * T)
    q, kb, vb, att = prefix(b.q, nq * T), prefix(b.kb, nk * T), prefix(b.vb, nk * T), prefix(b.att, nq * T)
    gate, up = prefix(b.gate, length(b.gate) ÷ head.block_size * T), prefix(b.up, length(b.up) ÷ head.block_size * T)
    tok, positions = prefix(b.tok, T), prefix(b.bpos, T)
    copyto!(tok, Int32[anchor; fill(head.mask_token, n)])
    copyto!(positions, Int32.(pos0:(pos0 + n)))
    launch_dequant_rows!(head.embed.fmt, x, head.embed.data, tok, E)
    backend = get_backend(x)
    W = default_reduction_width(backend)
    for (L, c) in zip(head.layers, ds.caches)
        rmsnorm!(h, x, L.vecs.attn_norm, head.eps, E)
        mm!(dyn, L.mats.attn_conv_proj, h)
        block_conv!(o, h, dyn, L.vecs.attn_conv_base, 0, head)
        mm!(q, L.mats.q, o)
        mm!(kb, L.mats.k, o)
        mm!(vb, L.mats.v, o)
        launch_q_heads!(q, L.vecs.q_norm, c.k, c.v, positions, head, 1 / sqrt(hd))
        launch_attn_heads!(kb, kb, vb, 0, 0, 0, nk, c.k, c.v, nothing, L.vecs.k_norm, nothing, positions, head.rope_base, 1.0f0, head.eps, hd, 0, nkv, hd, false, 1.0f0)
        if mma_attention(backend, W, nh ÷ nkv, (q, c.k, c.v))
            # The partials share `logits`: the combine reads them before the logits product writes `logits`.
            block_attention!(att, q, c.k, c.v, b.logits, positions, pos0, n, hd, nh, nkv, c.nslots; window = L.window, causal = head.causal)
        else
            check_workgroup_memory("block_attention_kernel!", 8 * hd, backend)
            block_attention_kernel!(backend, hd)(
                att, q, c.k, c.v, Int(pos0), L.window, Int(pos0 + n), head.causal, 1.0f0, Val(c.nslots), Val(hd), Val(nh), Val(nkv);
                ndrange = hd * nh * T,
            )
        end
        mm!(o, L.mats.o, att)
        block_conv!(x, o, dyn, L.vecs.attn_conv_base, 1, head; accumulate = true)
        rmsnorm!(h, x, L.vecs.ffn_norm, head.eps, E)
        mm!(dyn, L.mats.ffn_conv_proj, h)
        block_conv!(o, h, dyn, L.vecs.ffn_conv_base, 0, head)
        mm!(gate, L.mats.gate, o)
        # Gate and up multiply the same activations: up reads those gate's product stored.
        mm!(up, L.mats.up, o; stored = few_stored(L.mats.gate, L.mats.up, T, get_backend(o), prefer))
        mm!(h, L.mats.down, gate; pair = (up, silu_glu))
        block_conv!(x, h, dyn, L.vecs.ffn_conv_base, 1, head; accumulate = true)
    end
    rmsnorm!(h, x, head.out_norm, head.eps, E)
    # Rows 1..n only: the anchor's row has no logits.
    res = prefix(b.res, E * n)
    copyto!(res, 1, h, E + 1, E * n)
    logits = prefix(b.logits, V * n)
    mm!(logits, head.output, res, n)
    cand, unary = prefix(b.cand, k * n), prefix(b.unary, k * n)
    topk_rows!(cand, unary, logits, V, k; part_ids = b.tids, part_vals = b.tvals)
    sgate = prefix(b.sgate, head.rank * n)
    mm!(sgate, head.selector.hidden, res, n)
    # Predecessors: the anchor for row 1, then the candidates of the row before.
    pids = prefix(b.pids, 1 + (n - 1) * k)
    copyto!(pids, 1, Int32[anchor], 1, 1)
    n > 1 && copyto!(pids, 2, cand, 1, (n - 1) * k)
    prows, srows = prefix(b.prows, head.rank * length(pids)), prefix(b.srows, head.rank * k * n)
    table_rows!(prows, head.selector.predecessor, pids)
    table_rows!(srows, head.selector.successor, cand)
    lat = prefix(b.lat, n * (k + k * k))
    lattice_kernel!(get_backend(lat), 256)(lat, cand, unary, prows, srows, sgate, Val(k), head.rank; ndrange = length(lat))
    ds.last_n[] = n
    return ds
end

# Whether a DFlash walk stops before a row of probability `p`, `cum` being the product of the probabilities of the rows
# kept and this one.
walk_stops(p, cum, p_min, p_cum) = p < p_min || cum < p_cum

"""
    walk_length(probs; p_min = 0, p_cum = 0) -> Int

The number of rows a DFlash walk keeps when its rows' probabilities are `probs`, as [`select_drafts!`](@ref) applies
the stopping rule: the rows before the first whose probability is below `p_min` or that takes the product of the
probabilities so far below `p_cum`.
"""
function walk_length(probs; p_min::Real = 0, p_cum::Real = 0)
    count, cum = 0, 1.0
    for p in probs
        cum *= p
        walk_stops(p, cum, p_min, p_cum) && break
        count += 1
    end
    return count
end

"""
    select_drafts!(drafts, ds::DFlashState, n; p_min = 0, p_cum = 0) -> Int

Walks the lattice of the last [`draft_block!`](@ref) of `n` masks on the host, copying its `n × (k + k^2)` values from
the device, and writes the chosen tokens to `drafts[1:count]`, returning `count`. Row `i`'s token is the
candidate of the successor with the best score in the row of the predecessor just chosen (the anchor's
row for `i = 1`: all its rows are equal), so the walk is greedy, not a search. The walk stops before a row
whose chosen successor has probability `1 / Σ exp(score - best)` below `p_min`, or that takes the product of these
probabilities over the walk below `p_cum` ([`walk_length`](@ref)).
"""
function select_drafts!(drafts::AbstractVector{<:Integer}, ds::DFlashState, n::Integer; p_min::Real = 0, p_cum::Real = 0)
    Base.require_one_based_indexing(drafts)
    n == ds.last_n[] || throw(ArgumentError(lazy"n = $n rows, but the last draft_block! drafted $(ds.last_n[])"))
    k = ds.topk
    row = k + k * k
    0 < n && n * row <= length(ds.blk.lat) || throw(ArgumentError(lazy"n = $n rows of $row values do not fit the lattice of $(length(ds.blk.lat)) values"))
    length(drafts) >= n || throw(ArgumentError(lazy"drafts holds $(length(drafts)) values, the walk may write $n"))
    lat = Array(prefix(ds.blk.lat, n * row))
    pred = 0
    count = 0
    cum = 1.0
    for i in 0:(n - 1)
        s = view(lat, (i * row + k + pred * k + 1):(i * row + k + pred * k + k))
        best = argmax(s)
        p = 1 / sum(x -> exp(x - s[best]), s)
        cum *= p
        walk_stops(p, cum, p_min, p_cum) && break
        count += 1
        drafts[count] = Int(lat[i * row + best])
        pred = best - 1
    end
    return count
end

"""
    sample_drafts!(drafts, probs, ds::DFlashState, n, temperature, uniform; p_min = 0, p_cum = 0) -> Int

The walk of [`select_drafts!`](@ref) with each row's token drawn instead of taken as the best: from
`softmax(scores / temperature)` over the successors in the row of the predecessor just drawn, the
candidates taken in the order of their token ids and `uniform()` a number in `[0, 1)` for each draw.
Writes the tokens to `drafts[1:count]` and each drawn row's probabilities, in the order of its
candidates in `ds.blk.cand`, to `probs[:, i]` (`probs` is `k × n` or larger, on the host), returning
`count`. The stopping rule is [`select_drafts!`](@ref)'s with each row's largest probability at `temperature`, not the
probability of the token drawn, so the product `p_cum` tests is an upper bound on the drawn chain's probability.
"""
function sample_drafts!(drafts::AbstractVector{<:Integer}, probs::AbstractMatrix{<:Real}, ds::DFlashState, n::Integer, temperature::Real, uniform; p_min::Real = 0, p_cum::Real = 0)
    Base.require_one_based_indexing(drafts, probs)
    temperature > 0 || throw(ArgumentError(lazy"temperature = $temperature must be above zero"))
    n == ds.last_n[] || throw(ArgumentError(lazy"n = $n rows, but the last draft_block! drafted $(ds.last_n[])"))
    k = ds.topk
    row = k + k * k
    length(drafts) >= n || throw(ArgumentError(lazy"drafts holds $(length(drafts)) values, the walk may write $n"))
    size(probs, 1) == k && size(probs, 2) >= n || throw(DimensionMismatch(lazy"probs is $(size(probs)), the walk needs $k by $n"))
    lat = Array(prefix(ds.blk.lat, n * row))
    pred = 0
    count = 0
    cum = 1.0
    for i in 0:(n - 1)
        s = view(lat, (i * row + k + pred * k + 1):(i * row + k + pred * k + k))
        w = exp.((Float64.(s) .- maximum(s)) ./ temperature)
        total = sum(w)
        cum /= total
        walk_stops(1 / total, cum, p_min, p_cum) && break
        ids = view(lat, (i * row + 1):(i * row + k))
        target = uniform() * total
        # The best candidate, whose probability is not zero, when rounding leaves the target past the running sum.
        order = sortperm(ids)
        acc = 0.0
        pick = argmax(s)
        for c in order
            acc += w[c]
            if acc > target
                pick = c
                break
            end
        end
        count += 1
        drafts[count] = Int(ids[pick])
        probs[:, count] .= w ./ total
        pred = pick - 1
    end
    return count
end

# --- In the speculator ----------------------------------------------------------------------

"""
    Speculator(m, head::DFlashHead, st, ds::DFlashState; nmax = 2, block_max = min(nmax, head.block_size - 1), n_min = 0, p_min = 0, p_cum = 0, lookup = nothing, sampling = nothing, seed = 0, draft_sampling = :greedy)

Speculative decoding for target `m` with the DFlash drafter `head` and its state `ds`. `st` must
capture `head.target_layers` (`ModelState(m, to_device; chunk, capture = head.target_layers)`),
have a chunk of more than `nmax` positions and of at most `ds.chunk`, and a context no longer than `ds.ctx`. Every target chunk the speculator
runs is injected into `ds`: each prompt chunk whole, and of a cycle's check only the positions it keeps.

A cycle drafts with one block of `block_max` masks (by default the smaller of `nmax` and
`head.block_size - 1`) after the last token (fewer only where the block would pass the end of the target's context) and takes at most the cycle's `nmax` of the
walk's tokens; `nmax` alone bounds the drafts of `lookup`. The walk stops before a token less
likely than `p_min` or that takes the product of the walk's probabilities below `p_cum` ([`walk_length`](@ref)); a walk shorter than
`n_min` (or `head.block_size - 1`, if smaller) is dropped before the draft is cut to the cycle's `nmax`. Under sampling (see
[`configure!`](@ref)), a draft walked greedily (`draft_sampling = :greedy`) is checked as a
lookup draft is, each token proposed with certainty; with `draft_sampling = :probabilistic` the
walk draws each token from the selector's scores at the sampling temperature, and that sparse
distribution is the proposal [`verify!`](@ref) checks.

A cycle refuses to start when `ds` holds fewer injected positions than the sequence has
(`ds.valid[] < sp.n`): the positions a target ran outside the speculator (`forward!` steps, or a
state restored without the drafter's) were never injected. `settle!` keeps `ds`'s injected
positions to those the target keeps.

As the draft head's constructor does, it frees its own buffers and throws when less than
`DEVICE_RESERVE` of the device memory is free after its warm-up.
"""
function Speculator(
        m::Model, head::DFlashHead, st::ModelState, ds::DFlashState; nmax::Integer = 2, block_max::Integer = min(nmax, head.block_size - 1), n_min::Integer = 0, p_min::Real = 0, p_cum::Real = 0,
        lookup::Union{Nothing, Lookup} = nothing, sampling::Union{Nothing, SamplingParams} = nothing, seed::Integer = 0, draft_sampling::Symbol = :greedy,
    )
    nmax >= 0 || throw(ArgumentError(lazy"nmax = $nmax must not be negative"))
    block_max + 1 <= head.block_size || throw(ArgumentError(lazy"block_max = $block_max drafts and the last token do not fit the drafter's block of $(head.block_size)"))
    0 <= block_max <= nmax || throw(ArgumentError(lazy"block_max = $block_max must be between 0 and nmax = $nmax"))
    isnothing(st.pre) && throw(ArgumentError("the target's state has no chunk buffers: make it with ModelState(m, to_device; chunk, capture)"))
    nmax < st.pre.chunk || throw(ArgumentError(lazy"nmax = $nmax drafts and the last token do not fit the state's chunk of $(st.pre.chunk)"))
    st.nctx <= ds.ctx || throw(ArgumentError(lazy"the target's context of $(st.nctx) positions is longer than the drafter state's $(ds.ctx)"))
    st.pre.chunk <= ds.chunk || throw(ArgumentError(lazy"the target's chunk of $(st.pre.chunk) is larger than the drafter state's $(ds.chunk)"))
    isnothing(st.pre.cap) && throw(ArgumentError(lazy"the target's state captures no layer inputs; the drafter reads layers $(head.target_layers)"))
    st.pre.capture == head.target_layers || throw(ArgumentError(lazy"the target's state captures layers $(st.pre.capture), the drafter reads $(head.target_layers)"))
    head.embed === m.embed && head.output === m.output.w || throw(ArgumentError("the drafter was loaded for another target model"))
    n_min >= 0 || throw(ArgumentError(lazy"n_min = $n_min must not be negative"))
    0 <= p_min <= 1 || throw(ArgumentError(lazy"p_min = $p_min must be between 0 and 1"))
    0 <= p_cum <= 1 || throw(ArgumentError(lazy"p_cum = $p_cum must be between 0 and 1"))
    draft_sampling in (:greedy, :probabilistic) || throw(ArgumentError(lazy"draft_sampling = $(repr(draft_sampling)), not :greedy or :probabilistic"))
    z(T, len) = fill!(similar(st.x, T, len), zero(T))
    check_speculator_fits(st, m.output.w.M, 0, nmax)
    enable_trail!(st, nmax + 1)
    sp = Speculator(
        m, head, st, ds, Int(nmax), z(Float32, m.output.w.M * (nmax + 1)), z(Float32, 0), z(Float32, 0), z(Int32, nmax + 1), z(Int32, max(nmax, 1)),
        Int[], 0, 0, 0, 0, nothing, Int[], nothing, lookup, Int(block_max), 0, 0, 0, Int(n_min), Float64(p_min), Float64(p_cum), draft_sampling === :probabilistic, false,
    )
    try
        warm_chunks!(sp)
        check_reserve(get_backend(st.x), "the speculator's warm-up")
    catch
        release!(sp)
        settle_frees!(get_backend(st.x))
        rethrow()
    end
    return configure!(sp, sampling, seed)
end

drafter_nctx(sp::Speculator, ::DFlashHead) = sp.ds.ctx
drafter_sparse_start(::Speculator, ::DFlashHead) = 0

# The target's captured layer inputs of the first `T` positions of its last chunk, as `inject!` reads them.
captured_columns(st::ModelState, head::DFlashHead, T) = view(st.pre.cap, 1:(head.fc.K * T))

# Every inject size (the kept rows of a cycle and a whole prompt chunk) at `p`, the positions before `p`,
# and a block of `sp.mtp_max` masks at `p` with both walks; the drafter then holds no injected position.
function warm_drafter!(sp::Speculator, head::DFlashHead, p)
    (; st, ds, nmax) = sp
    chunk = st.pre.chunk
    for T in unique([1:(nmax + 1); chunk])
        p + T <= ds.ctx && inject!(ds, head, captured_columns(st, head, T), p, T)
    end
    for c in Iterators.partition(0:(p - 1), chunk)
        inject!(ds, head, captured_columns(st, head, length(c)), first(c), length(c))
    end
    b = sp.mtp_max
    if b > 0
        draft_block!(ds, head, 0, p, b)
        drafts = zeros(Int, b)
        select_drafts!(drafts, ds, b)
        sample_drafts!(drafts, zeros(ds.topk, b), ds, b, 1, Returns(0.5))
        k = ds.topk
        scatter_values!(ds.blk.logits, view(ds.blk.cand, 1:k), view(ds.blk.probs, 1:k))
    end
    truncate_injected!(ds, 0)
    return nothing
end

warm_drafter_prefix!(::Speculator, ::DFlashHead, tokens) = nothing

function drafter_on_chunk(sp::Speculator, head::DFlashHead, tokens, pos)
    ds = sp.ds
    return function (st, c)
        T = length(c)
        return inject!(ds, head, captured_columns(st, head, T), pos + first(c) - firstindex(tokens), T)
    end
end

drafter_begin!(::Speculator, ::DFlashHead) = nothing

function drafter_catch_up!(sp::Speculator, ::DFlashHead)
    v = sp.ds.valid[]
    v >= sp.n || throw(
        ArgumentError(
            lazy"the DFlash drafter holds the target's layer inputs of positions 0:$(v - 1), but the sequence has $(sp.n): positions run without capture (forward! steps after settle!, or a target state restored without the drafter's) cannot be drafted from",
        ),
    )
    return nothing
end

# One block of `sp.mtp_max` masks after the last token (fewer at the end of the context), walked to at most `nmax` tokens.
function drafter_propose!(sp::Speculator, head::DFlashHead, nmax)
    (; st, ds) = sp
    n = min(sp.mtp_max, st.nctx - 1 - sp.n)
    nmax > 0 && n > 0 || return Int[]
    draft_block!(ds, head, sp.rows[end], sp.n, n)
    drafts = zeros(Int, n)
    r = sp.rejection
    sampled = !isnothing(r) && sp.probabilistic
    if sampled
        probs = zeros(ds.topk, n)
        count = sample_drafts!(drafts, probs, ds, n, r.target.params.temperature, () -> uniform!(r.draft); sp.p_min, sp.p_cum)
    else
        count = select_drafts!(drafts, ds, n; sp.p_min, sp.p_cum)
    end
    # As llama.cpp: the whole walk against `n_min` (at most the block's drafts), then the cycle's limit.
    count < min(sp.n_min, head.block_size - 1) && (count = 0)
    count = min(count, nmax)
    resize!(drafts, count)
    isnothing(r) && return drafts
    if sampled
        k = ds.topk
        copyto!(view(ds.blk.probs, 1:(k * count)), Float32.(vec(view(probs, :, 1:count))))
        for i in 1:count
            rows = ((i - 1) * k + 1):(i * k)
            propose_sparse!(r, i, view(ds.blk.cand, rows), view(ds.blk.probs, rows))
        end
    else
        for (i, t) in enumerate(drafts)
            propose_point!(r, i, t)
        end
    end
    return drafts
end

drafter_checked!(::Speculator, ::DFlashHead, T) = nothing

# The kept positions are the first `a + 1` of the check's chunk, whose captured inputs `rollback!` leaves in place.
drafter_kept!(sp::Speculator, head::DFlashHead, a) = (inject!(sp.ds, head, captured_columns(sp.st, head, a + 1), sp.n, a + 1); nothing)

# The kept rows are injected already; the positions after them are no longer the sequence's.
drafter_settle!(sp::Speculator, ::DFlashHead, first_row, k) = (truncate_injected!(sp.ds, first_row + k); nothing)
