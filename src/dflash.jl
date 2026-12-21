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
# without it.
const DFLASH_UNSUPPORTED_TENSORS = ("fc_norm.weight", "token_embd_norm.weight", "token_embd.weight", "output.weight", "d2t")
const DFLASH_UNSUPPORTED_LAYER_TENSORS = (
    "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias", "attn_gate.weight", "post_attention_norm.weight",
    "post_ffw_norm.weight", "layer_output_scale.weight", "attn_sinks.weight", "ctx_mix.weight",
)
const DFLASH_UNSUPPORTED_KEYS = (
    "logit_scale", "final_logit_softcapping", "embedding_scale", "attention.scale", "attention.value_scale",
    "selector_softcap_after_correction", "rope.dimension_sections", "attention.rope_pattern",
)

"""
    DFlashLayer(mats, vecs, window)

One drafter layer. `mats` holds its weights (`q`, `k`, `v`, `o`, `gate`, `up`, `down`,
`attn_conv_proj`, `ffn_conv_proj`) as [`QWeight`](@ref)s and `vecs` its vectors (`attn_norm`,
`q_norm`, `k_norm`, `ffn_norm`, `attn_conv_base`, `ffn_conv_base`) on the device. `window` is
the sliding window, 0 for a layer that attends to every cached position.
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
    for L in 0:(nl - 1), s in DFLASH_UNSUPPORTED_LAYER_TENSORS
        haskey(f.index, "blk.$L.$s") && throw(ArgumentError(lazy"the drafter has tensor blk.$L.$s, which is not supported"))
    end
    for k in DFLASH_UNSUPPORTED_KEYS
        haskey(md, "dflash." * k) && throw(ArgumentError(lazy"the drafter has the key dflash.$k, which is not supported"))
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
`tokenizer.ggml.mask_token_id`, or when `target`'s embedding is kept on the host.
"""
function load_dflash(f::GGUFForge.GGUFFile, to_device, target::Model)
    check_dflash(f, target)
    md = f.metadata
    key(k) = md["dflash." * k]
    loader = WeightLoader(to_device)
    try
        host32(name) = Float32.(vec(collect(GGUFForge.tensor_data(f, name))))
        v32(name) = loader(host32(name))
        q(name) = QWeight(f, name, loader)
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
                q = q(p * "attn_q.weight"), k = q(p * "attn_k.weight"), v = q(p * "attn_v.weight"), o = q(p * "attn_output.weight"),
                gate = q(p * "ffn_gate.weight"), up = q(p * "ffn_up.weight"), down = q(p * "ffn_down.weight"),
                attn_conv_proj = q(p * "attn_conv_proj.weight"), ffn_conv_proj = q(p * "ffn_conv_proj.weight"),
            )
            vecs = (;
                attn_norm = v32(p * "attn_norm.weight"), q_norm = v32(p * "attn_q_norm.weight"), k_norm = v32(p * "attn_k_norm.weight"),
                ffn_norm = v32(p * "ffn_norm.weight"), attn_conv_base = v32(p * "attn_conv_base"), ffn_conv_base = v32(p * "ffn_conv_base"),
            )
            DFlashLayer(mats, vecs, window > 0 && Bool(pattern[i]) ? window : 0)
        end
        selector = (; hidden = q("selector_hidden.weight"), predecessor = q("selector_predecessor.weight"), successor = q("selector_successor.weight"))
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
function bf16_rows!(out::DenseVector{Float32}, w::DenseVector{UInt32}, rows::DenseVector{<:Integer}, r::Integer)
    r > 0 || throw(ArgumentError(lazy"rows of $r values"))
    nrows = 2 * length(w) ÷ r
    length(out) >= length(rows) * r || throw(ArgumentError(lazy"out has $(length(out)) values but $(length(rows)) rows of $r need $(length(rows) * r)"))
    rh = Array(rows)
    all(x -> 0 <= x < nrows, rh) || throw(ArgumentError(lazy"row indices must be in 0:$(nrows - 1), got extrema $(extrema(rh))"))
    bf16_rows_kernel!(get_backend(out), 64)(out, w, rows, Int(r); ndrange = length(rows) * r)
    return out
end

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
