# qwen35 and qwen35moe (`general.architecture`): llama.cpp's `src/models/qwen35.cpp` and
# `src/models/qwen35moe.cpp`. Per layer a mixer then a feed-forward block, each after a norm
# (`attn_norm`, `post_attention_norm`) and added to the residual without a norm after it.
# The mixer is a gated delta net on the layers `qwen35_recurrent` marks, full attention on the
# others: q/k norms, no value norm, scores scaled by 1/sqrt(head size), rotation of each
# head's first `rope.dimension_count` values (multi-section rope reduces to this when every
# section's position is the token's, as for text), and an output gate the query
# projection gives interleaved with the queries, head by head. The feed-forward block is
# SiLU-gated; in a layer with experts (`ffn_gate_inp`, qwen35moe) it is a mixture of experts
# (softmax over the top `expert_used_count`, renormalized) beside a shared SiLU-gated block
# whose output is scaled by `sigmoid(ffn_gate_inp_shexp · h)`, the two summed without norms.
# The last `nextn_predict_layers` blocks (next-token prediction) are not part of the forward
# pass; `draft_recipe` builds them as a draft head.

# Metadata key `k` of a qwen35-family file (`<architecture>.<k>`), or `default`.
qwen35_key(md, k) = md[md["general.architecture"] * "." * k]
qwen35_key(md, k, default) = get(md, md["general.architecture"] * "." * k, default)

"""
    qwen35_recurrent(metadata) -> Vector{Bool}

Whether each block of a qwen35 or qwen35moe file is a delta-net layer:
`attention.recurrent_layers` when the file has it, else (as llama.cpp's loader does) every
block before the `nextn_predict_layers` ones except each `full_attention_interval`-th
(default 4).
"""
function qwen35_recurrent(md)
    r = qwen35_key(md, "attention.recurrent_layers", nothing)
    isnothing(r) || return r
    n = Int(qwen35_key(md, "block_count"))
    nmain = n - Int(qwen35_key(md, "nextn_predict_layers", 0))
    k = Int(qwen35_key(md, "full_attention_interval", 4))
    return [L < nmain && !iszero((L + 1) % k) for L in 0:(n - 1)]
end

# The attention and delta-net specs of a qwen35-family file, the rope factors and the row order
# that moves the gate of `attn_q`'s interleaved queries and gates after all queries. The
# delta-net output gate is `sigmoid` with `sigmoid_gate` (`qwen4exp`), else `silu`.
function qwen35_shapes(f::GGUFForge.GGUFFile, to_device; sigmoid_gate::Bool = false)
    md = f.metadata
    key(k) = qwen35_key(md, k)
    nh = Int(key("attention.head_count"))
    nkv = Int(key("attention.head_count_kv"))
    hd = Int(key("attention.key_length"))
    Int(key("attention.value_length")) == hd || throw(ArgumentError("qwen35 with key and value heads of different sizes has no recipe"))
    rot = Int(key("rope.dimension_count"))
    base, rope_factors, mscale = rope_layer(something(rope_md_of(to_device), md), rope_of(to_device), key("rope.freq_base"), rot, nothing)
    A = AttentionSpec(
        hd, nh, nkv, 0, false, base; rot, vnorm = false, scale = 1 / sqrt(Float32(hd)), gated = true, mscale,
    )
    factors = isnothing(rope_factors) ? nothing : to_device(rope_factors)
    nv = Int(key("ssm.time_step_rank"))
    D = DeltaNetSpec(Int(key("ssm.group_count")), nv, Int(key("ssm.state_size")), Int(key("ssm.inner_size")) ÷ nv, Int(key("ssm.conv_kernel")); sigmoid_gate)
    # attn_q gives, per head, the queries then the gate; the rows are regrouped so all
    # queries come first, then all gates.
    qrows = [h * 2hd + g * hd + r for g in 0:1 for h in 0:(nh - 1) for r in 0:(hd - 1)]
    return (; A, D, factors, qrows)
end

# The feed-forward block of layer `L` (tensors `p`): SiLU-gated, or experts beside a shared block
# when the file has `ffn_gate_inp`. `prenorm` is the norm weight of the block's input, which an
# expert offload predicts the next layer's experts from.
function qwen35_ffn(f::GGUFForge.GGUFFile, to_device, p, L, prenorm)
    q(name) = QWeight(f, name, to_device)
    v32(name) = to_device(Float32.(vec(collect(GGUFForge.tensor_data(f, name)))))
    haskey(f.index, p * "ffn_gate_inp.weight") || return GLU(q(p * "ffn_gate.weight"), q(p * "ffn_up.weight"), q(p * "ffn_down.weight"), silu_glu)
    router = q(p * "ffn_gate_inp.weight")
    k = Int(qwen35_key(f.metadata, "expert_used_count"))
    offload = offload_of(to_device)
    experts = if isnothing(offload)
        MoE(router, q([p * "ffn_gate_exps.weight", p * "ffn_up_exps.weight"]), q(p * "ffn_down_exps.weight"), nothing, silu_glu, k, 1, 1)
    else
        layer, gate_up, down = expert_layer!(first(offload), last(offload), L, router, prenorm, nothing, k)
        MoE(router, gate_up, down, nothing, silu_glu, k, 1, 1; offload = layer)
    end
    shared = GLU(q(p * "ffn_gate_shexp.weight"), q(p * "ffn_up_shexp.weight"), q(p * "ffn_down_shexp.weight"), silu_glu)
    gate = v32(p * "ffn_gate_inp_shexp.weight")
    return Parallel(shared, experts, NoNorm(), NoNorm(); gate = QWeight(gate, F32Format(), length(gate), 1))
end

# The tensor readers, specs and layer builder shared by the model and its draft head.
function qwen35_parts(f::GGUFForge.GGUFFile, to_device)
    md = f.metadata
    key(k) = qwen35_key(md, k)
    v32(name) = to_device(Float32.(vec(collect(GGUFForge.tensor_data(f, name)))))
    q(name) = QWeight(f, name, to_device)
    # In the file's own order (ggml's: the first dimension fastest).
    raw32(name) = to_device(Vector{Float32}(reinterpret(Float32, GGUFForge.raw_tensor_bytes(f, name))))
    (; A, D, factors, qrows) = qwen35_shapes(f, to_device)
    recurrent = qwen35_recurrent(md)
    ffn(p, L, prenorm) = qwen35_ffn(f, to_device, p, L, prenorm)
    function layer(L)
        p = "blk.$L."
        mixer = if recurrent[L + 1]
            GatedDeltaNet{D}(
                projections(f, [p * "attn_qkv.weight", p * "attn_gate.weight", p * "ssm_beta.weight", p * "ssm_alpha.weight"], to_device),
                raw32(p * "ssm_conv1d.weight"), v32(p * "ssm_dt.bias"), v32(p * "ssm_a"), v32(p * "ssm_norm.weight"), q(p * "ssm_out.weight"),
            )
        else
            Attention{A}(
                projections(f, [p * "attn_q.weight" => qrows, p * "attn_k.weight", p * "attn_v.weight"], to_device),
                q(p * "attn_output.weight"), v32(p * "attn_q_norm.weight"), v32(p * "attn_k_norm.weight"), factors,
            )
        end
        prenorm = v32(p * "post_attention_norm.weight")
        return (Sublayer(mixer, v32(p * "attn_norm.weight"), NoNorm(), 1.0f0), Sublayer(ffn(p, L, prenorm), prenorm, NoNorm(), 1.0f0))
    end
    return (; key, v32, q, layer, eps = Float32(key("attention.layer_norm_rms_epsilon")))
end

function recipe(::Val{:qwen35}, f::GGUFForge.GGUFFile, to_device)
    (; key, v32, q, layer, eps) = qwen35_parts(f, to_device)
    nlayers = Int(key("block_count")) - Int(qwen35_key(f.metadata, "nextn_predict_layers", 0))
    layers = map(layer, 0:(nlayers - 1))
    offload = offload_of(to_device)
    isnothing(offload) || link_layers!(first(offload))
    embd = QWeight(f, "token_embd.weight", to_device; products = !haskey(f.index, "output.weight"))
    out = haskey(f.index, "output.weight") ? q("output.weight") : embd
    return Model(
        layers; embed = embd, embed_scale = 1, output = OutputHead(out, v32("output_norm.weight"), 0.0f0), eps, ids0 = to_device(Int32[0]),
        offload = isnothing(offload) ? nothing : first(offload),
    )
end
recipe(::Val{:qwen35moe}, f::GGUFForge.GGUFFile, to_device) = recipe(Val(:qwen35), f, to_device)

# The next-token-prediction block of file `f` (its tensors `blk.<block_count - 1>.*`;
# `token_embd.weight` and `output.weight` when the file has them and they are not `shared` with
# `target`, else `target`'s; of the output weight, only the rows `vocab` unless it is
# `nothing`): llama.cpp's `graph_mtp` in `src/models/qwen35.cpp` and `src/models/qwen35moe.cpp`.
function draft_recipe(::Val{:qwen35}, f::GGUFForge.GGUFFile, to_device, target, shared, vocab)
    (; key, v32, q, layer, eps) = qwen35_parts(f, to_device)
    nextn = Int(qwen35_key(f.metadata, "nextn_predict_layers", 0))
    nextn == 1 || throw(ArgumentError(lazy"the file has nextn_predict_layers = $nextn; the draft head needs exactly 1"))
    L = Int(key("block_count")) - 1
    p = "blk.$L.nextn."
    # The output rows first: a vocabulary outside them throws before any other upload.
    out = if !shared && haskey(f.index, "output.weight")
        isnothing(vocab) ? q("output.weight") : output_rows(f, "output.weight", vocab, to_device)
    else
        w = from_target(target, :output).w
        isnothing(vocab) ? w : output_rows(w, vocab, to_device)
    end
    embd = !shared && haskey(f.index, "token_embd.weight") ? QWeight(f, "token_embd.weight", to_device; products = false) : from_target(target, :embed)
    norm = haskey(f.index, p * "shared_head_norm.weight") ? v32(p * "shared_head_norm.weight") : from_target(target, :output).pre
    head = Model([layer(L)]; embed = embd, embed_scale = 1, output = OutputHead(out, norm, 0.0f0), eps, ids0 = to_device(Int32[0]))
    ids = isnothing(vocab) ? nothing : to_device(vocab)
    return DraftHead(head, v32(p * "enorm.weight"), v32(p * "hnorm.weight"), q(p * "eh_proj.weight"), ids)
end
draft_recipe(::Val{:qwen35moe}, f::GGUFForge.GGUFFile, to_device, target, shared, vocab) = draft_recipe(Val(:qwen35), f, to_device, target, shared, vocab)

# Three delta-net layers then one attention layer, twice, each layer's weights in the next
# quantization format; for qwen35moe the feed-forward blocks are experts and a shared block,
# the experts' down weights in the format after the others.
synthetic_ggufs(::Val{:qwen35}) = [qwen35_synthetic("qwen35")]
synthetic_ggufs(::Val{:qwen35moe}) = [qwen35_synthetic("qwen35moe")]

function qwen35_synthetic(arch)
    experts = arch == "qwen35moe"
    ne, eff = 8, 256
    n, nh, nkv, hd, ff, nvocab = 256, 2, 1, 128, 512, 512
    ng, nv, ds, kc = 2, 4, 128, 4
    nl = 8
    recurrent = [L % 4 != 3 for L in 0:(nl - 1)]
    md = Dict{String, Any}(
        "general.architecture" => arch,
        "$arch.embedding_length" => UInt32(n), "$arch.block_count" => UInt32(nl),
        "$arch.attention.head_count" => UInt32(nh), "$arch.attention.head_count_kv" => UInt32(nkv),
        "$arch.attention.key_length" => UInt32(hd), "$arch.attention.value_length" => UInt32(hd),
        "$arch.attention.layer_norm_rms_epsilon" => 1.0f-6, "$arch.attention.recurrent_layers" => recurrent,
        "$arch.rope.dimension_count" => UInt32(64), "$arch.rope.freq_base" => 1.0f7,
        "$arch.ssm.conv_kernel" => UInt32(kc), "$arch.ssm.group_count" => UInt32(ng),
        "$arch.ssm.inner_size" => UInt32(nv * ds), "$arch.ssm.state_size" => UInt32(ds),
        "$arch.ssm.time_step_rank" => UInt32(nv),
    )
    if experts
        md[arch * ".expert_count"] = UInt32(ne)
        md[arch * ".expert_used_count"] = UInt32(2)
    end
    ts = Tuple{String, Symbol, Vector{Int}}[]
    t(name, dtype, dims...) = push!(ts, (name, dtype, collect(dims)))
    for L in 0:(nl - 1)
        p = "blk.$L."
        w = SYNTHETIC_FORMATS[mod1(L + 1, length(SYNTHETIC_FORMATS))]
        if recurrent[L + 1]
            nconv = 2ng * ds + nv * ds
            t(p * "attn_qkv.weight", w, n, nconv)
            t(p * "attn_gate.weight", w, n, nv * ds)
            t(p * "ssm_beta.weight", :Float32, n, nv)
            t(p * "ssm_alpha.weight", :Float32, n, nv)
            t(p * "ssm_conv1d.weight", :Float32, kc, nconv)
            t(p * "ssm_dt.bias", :Float32, nv)
            t(p * "ssm_a", :Float32, nv)
            t(p * "ssm_norm.weight", :Float32, ds)
            t(p * "ssm_out.weight", w, nv * ds, n)
        else
            t(p * "attn_q.weight", w, n, 2nh * hd)
            t(p * "attn_k.weight", w, n, nkv * hd)
            t(p * "attn_v.weight", w, n, nkv * hd)
            t(p * "attn_output.weight", w, nh * hd, n)
            t(p * "attn_q_norm.weight", :Float32, hd)
            t(p * "attn_k_norm.weight", :Float32, hd)
        end
        t(p * "attn_norm.weight", :Float32, n)
        t(p * "post_attention_norm.weight", :Float32, n)
        if experts
            t(p * "ffn_gate_inp.weight", :Float32, n, ne)
            t(p * "ffn_gate_exps.weight", w, n, eff, ne)
            t(p * "ffn_up_exps.weight", w, n, eff, ne)
            t(p * "ffn_down_exps.weight", SYNTHETIC_FORMATS[mod1(L + 2, length(SYNTHETIC_FORMATS))], eff, n, ne)
            t(p * "ffn_gate_inp_shexp.weight", :Float32, n)
            t(p * "ffn_gate_shexp.weight", w, n, ff)
            t(p * "ffn_up_shexp.weight", w, n, ff)
            t(p * "ffn_down_shexp.weight", w, ff, n)
        else
            t(p * "ffn_gate.weight", w, n, ff)
            t(p * "ffn_up.weight", w, n, ff)
            t(p * "ffn_down.weight", w, ff, n)
        end
    end
    t("output_norm.weight", :Float32, n)
    t("token_embd.weight", :Q4_K, n, nvocab)
    t("output.weight", :Q6_K, n, nvocab)
    return synthetic_gguf(md, ts)
end

# --- Hugging Face checkpoints ------------------------------------------------------------
# llama.cpp's converter for Qwen3_5ForConditionalGeneration / Qwen3_5ForCausalLM
# (`conversion/qwen.py`: `Qwen3_5TextModel`, `_LinearAttentionVReorderBase`,
# `Qwen3NextModel`, `_QwenMtpMixin`; names from gguf-py's `tensor_mapping.py`).

# The value heads along dimension `d` of `x` (after its first `offset` entries, `hd` values
# per head) reordered from the checkpoint's grouping by key head, [k0: v0..v(r-1), k1: ...],
# to llama.cpp's tiled order, [v0: k0..k(nk-1), v1: ...] (`_reorder_v_heads`).
function qwen35_tile_vheads(x, d, offset, hd, hp)
    nk, nv = hp["linear_num_key_heads"], hp["linear_num_value_heads"]
    r = nv ÷ nk
    heads = [offset + (g * r + v) * hd + i for i in 0:(hd - 1), g in 0:(nk - 1), v in 0:(r - 1)]
    idx = vcat(0:(offset - 1), vec(heads)) .+ 1
    size(x, d) == length(idx) || throw(DimensionMismatch(lazy"dimension $d has $(size(x, d)) entries, the value heads $(length(idx))"))
    return x[ntuple(k -> k == d ? idx : Colon(), ndims(x))...]
end
qwen35_qk(hp) = 2 * hp["linear_num_key_heads"] * hp["linear_key_head_dim"]

# The checkpoint stores RMS norm weights as offsets from 1.
qwen35_plus1(x, hp) = x .+ 1.0f0

function hf_qwen35_rename(name, hp; mtp)
    (occursin("visual.", name) || startswith(name, "mtp.") && !mtp) && return nothing
    name = replace(name, "language_model." => "")
    n = hp["num_hidden_layers"]
    m = match(r"^(?:model\.)?mtp\.layers\.(\d+)\.(.*)$", name)
    isnothing(m) || return "model.layers.$(n + parse(Int, m[1])).$(m[2])"
    m = match(r"^(?:model\.)?mtp\.(fc|pre_fc_norm_embedding|pre_fc_norm_hidden|norm)\.(.*)$", name)
    isnothing(m) && return name
    part = Dict("fc" => "eh_proj", "pre_fc_norm_embedding" => "enorm", "pre_fc_norm_hidden" => "hnorm", "norm" => "shared_head.norm")[m[1]]
    return "model.layers.$n.$part.$(m[2])"
end

const HF_QWEN35_RULES = [
    HFRule(r"^model\.embed_tokens\.weight$", s"token_embd.weight"),
    HFRule(r"^model\.norm\.weight$", s"output_norm.weight", qwen35_plus1),
    HFRule(r"^lm_head\.weight$", s"output.weight"),
    HFRule(r"^model\.layers\.(\d+)\.input_layernorm\.weight$", s"blk.\1.attn_norm.weight", qwen35_plus1),
    HFRule(r"^model\.layers\.(\d+)\.post_attention_layernorm\.weight$", s"blk.\1.post_attention_norm.weight", qwen35_plus1),
    HFRule(r"^model\.layers\.(\d+)\.self_attn\.q_proj\.weight$", s"blk.\1.attn_q.weight"),
    HFRule(r"^model\.layers\.(\d+)\.self_attn\.k_proj\.weight$", s"blk.\1.attn_k.weight"),
    HFRule(r"^model\.layers\.(\d+)\.self_attn\.v_proj\.weight$", s"blk.\1.attn_v.weight"),
    HFRule(r"^model\.layers\.(\d+)\.self_attn\.o_proj\.weight$", s"blk.\1.attn_output.weight"),
    HFRule(r"^model\.layers\.(\d+)\.self_attn\.q_norm\.weight$", s"blk.\1.attn_q_norm.weight", qwen35_plus1),
    HFRule(r"^model\.layers\.(\d+)\.self_attn\.k_norm\.weight$", s"blk.\1.attn_k_norm.weight", qwen35_plus1),
    HFRule(r"^model\.layers\.(\d+)\.mlp\.gate_proj\.weight$", s"blk.\1.ffn_gate.weight"),
    HFRule(r"^model\.layers\.(\d+)\.mlp\.up_proj\.weight$", s"blk.\1.ffn_up.weight"),
    HFRule(r"^model\.layers\.(\d+)\.mlp\.down_proj\.weight$", s"blk.\1.ffn_down.weight"),
    HFRule(
        r"^model\.layers\.(\d+)\.linear_attn\.in_proj_qkv\.weight$", s"blk.\1.attn_qkv.weight",
        (x, hp) -> qwen35_tile_vheads(x, 2, qwen35_qk(hp), hp["linear_value_head_dim"], hp),
    ),
    HFRule(
        r"^model\.layers\.(\d+)\.linear_attn\.in_proj_z\.weight$", s"blk.\1.attn_gate.weight",
        (x, hp) -> qwen35_tile_vheads(x, 2, 0, hp["linear_value_head_dim"], hp),
    ),
    HFRule(r"^model\.layers\.(\d+)\.linear_attn\.in_proj_b\.weight$", s"blk.\1.ssm_beta.weight", (x, hp) -> qwen35_tile_vheads(x, 2, 0, 1, hp)),
    HFRule(r"^model\.layers\.(\d+)\.linear_attn\.in_proj_a\.weight$", s"blk.\1.ssm_alpha.weight", (x, hp) -> qwen35_tile_vheads(x, 2, 0, 1, hp)),
    # -exp(A_log), correctly rounded to Float32; llama.cpp's converter uses torch's Float32
    # exp, which differs from this by 1 ulp in 2% of Qwen3.5-4B's values.
    HFRule(
        r"^model\.layers\.(\d+)\.linear_attn\.A_log$", s"blk.\1.ssm_a",
        (x, hp) -> qwen35_tile_vheads(Float32.(-exp.(Float64.(x))), 1, 0, 1, hp),
    ),
    HFRule(r"^model\.layers\.(\d+)\.linear_attn\.dt_bias$", s"blk.\1.ssm_dt.bias", (x, hp) -> qwen35_tile_vheads(x, 1, 0, 1, hp)),
    HFRule(
        r"^model\.layers\.(\d+)\.linear_attn\.conv1d\.weight$", s"blk.\1.ssm_conv1d.weight",
        (x, hp) -> qwen35_tile_vheads(dropdims(x; dims = 2), 2, qwen35_qk(hp), hp["linear_value_head_dim"], hp),
    ),
    HFRule(r"^model\.layers\.(\d+)\.linear_attn\.norm\.weight$", s"blk.\1.ssm_norm.weight"),
    HFRule(
        r"^model\.layers\.(\d+)\.linear_attn\.out_proj\.weight$", s"blk.\1.ssm_out.weight",
        (x, hp) -> qwen35_tile_vheads(x, 1, 0, hp["linear_value_head_dim"], hp),
    ),
    HFRule(r"^model\.layers\.(\d+)\.eh_proj\.weight$", s"blk.\1.nextn.eh_proj.weight"),
    HFRule(r"^model\.layers\.(\d+)\.enorm\.weight$", s"blk.\1.nextn.enorm.weight", qwen35_plus1),
    HFRule(r"^model\.layers\.(\d+)\.hnorm\.weight$", s"blk.\1.nextn.hnorm.weight", qwen35_plus1),
    HFRule(r"^model\.layers\.(\d+)\.shared_head\.norm\.weight$", s"blk.\1.nextn.shared_head_norm.weight", qwen35_plus1),
]

function hf_qwen35_metadata(hp; mtp)
    u(x) = UInt32(x)
    rope = hp["rope_parameters"]
    nmtp = mtp ? Int(get(hp, "mtp_num_hidden_layers", 0)) : 0
    sections = Int32.(get(rope, "mrope_section", [11, 11, 10]))
    md = Dict{String, Any}(
        "general.architecture" => "qwen35",
        "qwen35.block_count" => u(hp["num_hidden_layers"] + nmtp),
        "qwen35.context_length" => u(hp["max_position_embeddings"]),
        "qwen35.embedding_length" => u(hp["hidden_size"]),
        "qwen35.feed_forward_length" => u(hp["intermediate_size"]),
        "qwen35.attention.head_count" => u(hp["num_attention_heads"]),
        "qwen35.attention.head_count_kv" => u(hp["num_key_value_heads"]),
        "qwen35.attention.key_length" => u(hp["head_dim"]),
        "qwen35.attention.value_length" => u(hp["head_dim"]),
        "qwen35.attention.layer_norm_rms_epsilon" => Float32(hp["rms_norm_eps"]),
        "qwen35.rope.freq_base" => Float32(rope["rope_theta"]),
        "qwen35.rope.dimension_count" => u(floor(Int, hp["head_dim"] * get(rope, "partial_rotary_factor", 0.25))),
        "qwen35.rope.dimension_sections" => vcat(sections, zeros(Int32, 4 - length(sections))),
        "qwen35.ssm.conv_kernel" => u(hp["linear_conv_kernel_dim"]),
        "qwen35.ssm.state_size" => u(hp["linear_key_head_dim"]),
        "qwen35.ssm.group_count" => u(hp["linear_num_key_heads"]),
        "qwen35.ssm.time_step_rank" => u(hp["linear_num_value_heads"]),
        "qwen35.ssm.inner_size" => u(hp["linear_value_head_dim"] * hp["linear_num_value_heads"]),
        "qwen35.full_attention_interval" => u(get(hp, "full_attention_interval", 4)),
    )
    nmtp > 0 && (md["qwen35.nextn_predict_layers"] = u(nmtp))
    return md
end

const HF_QWEN35 = (rename = hf_qwen35_rename, rules = HF_QWEN35_RULES, metadata = hf_qwen35_metadata)
hf_conversion(::Val{:Qwen3_5ForConditionalGeneration}) = HF_QWEN35
hf_conversion(::Val{:Qwen3_5ForCausalLM}) = HF_QWEN35
