# qwen35 (`general.architecture == "qwen35"`): llama.cpp's `src/models/qwen35.cpp`. Per
# layer a mixer then a SiLU-gated feed-forward block, each after a norm (`attn_norm`,
# `post_attention_norm`) and added to the residual without a norm after it. The mixer is a
# gated delta net on the layers `attention.recurrent_layers` marks, full attention on the
# others: q/k norms, no value norm, scores scaled by 1/sqrt(head size), rotation of each
# head's first `rope.dimension_count` values (multi-section rope reduces to this when every
# section's position is the token's, as for text), and an output gate the query
# projection gives interleaved with the queries, head by head. The last
# `nextn_predict_layers` blocks (next-token prediction) are not part of the forward pass;
# `draft_recipe` builds them as a draft head.

# The tensor readers, specs and layer builder shared by the model and its draft head.
function qwen35_parts(f::GGUFForge.GGUFFile, to_device)
    md = f.metadata
    key(k) = md["qwen35." * k]
    v32(name) = to_device(Float32.(vec(collect(GGUFForge.tensor_data(f, name)))))
    q(name) = QWeight(f, name, to_device)
    # In the file's own order (ggml's: the first dimension fastest).
    raw32(name) = to_device(Vector{Float32}(reinterpret(Float32, GGUFForge.raw_tensor_bytes(f, name))))
    nh = Int(key("attention.head_count"))
    nkv = Int(key("attention.head_count_kv"))
    hd = Int(key("attention.key_length"))
    Int(key("attention.value_length")) == hd || throw(ArgumentError("qwen35 with key and value heads of different sizes has no recipe"))
    A = AttentionSpec(
        hd, nh, nkv, 0, false, Float32(key("rope.freq_base"));
        rot = Int(key("rope.dimension_count")), vnorm = false, scale = 1 / sqrt(Float32(hd)), gated = true,
    )
    nv = Int(key("ssm.time_step_rank"))
    D = DeltaNetSpec(Int(key("ssm.group_count")), nv, Int(key("ssm.state_size")), Int(key("ssm.inner_size")) ÷ nv, Int(key("ssm.conv_kernel")))
    # attn_q gives, per head, the queries then the gate; the rows are regrouped so all
    # queries come first, then all gates.
    qrows = [h * 2hd + g * hd + r for g in 0:1 for h in 0:(nh - 1) for r in 0:(hd - 1)]
    recurrent = key("attention.recurrent_layers")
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
                q(p * "attn_output.weight"), v32(p * "attn_q_norm.weight"), v32(p * "attn_k_norm.weight"), nothing,
            )
        end
        ffn = GLU(q(p * "ffn_gate.weight"), q(p * "ffn_up.weight"), q(p * "ffn_down.weight"), silu_glu)
        return (Sublayer(mixer, v32(p * "attn_norm.weight"), NoNorm(), 1.0f0), Sublayer(ffn, v32(p * "post_attention_norm.weight"), NoNorm(), 1.0f0))
    end
    return (; key, v32, q, layer, eps = Float32(key("attention.layer_norm_rms_epsilon")))
end

function recipe(::Val{:qwen35}, f::GGUFForge.GGUFFile, to_device)
    (; key, v32, q, layer, eps) = qwen35_parts(f, to_device)
    nlayers = Int(key("block_count")) - Int(get(f.metadata, "qwen35.nextn_predict_layers", 0))
    layers = map(layer, 0:(nlayers - 1))
    embd = q("token_embd.weight")
    out = haskey(f.index, "output.weight") ? q("output.weight") : embd
    return Model(layers; embed = embd, embed_scale = 1, output = OutputHead(out, v32("output_norm.weight"), 0.0f0), eps, ids0 = to_device(Int32[0]))
end

# The next-token-prediction block of file `f` (its tensors `blk.<block_count - 1>.*`;
# `token_embd.weight` and `output.weight` when the file has them, else `target`'s): llama.cpp's
# `graph_mtp` in `src/models/qwen35.cpp`.
function draft_recipe(::Val{:qwen35}, f::GGUFForge.GGUFFile, to_device, target)
    (; key, v32, q, layer, eps) = qwen35_parts(f, to_device)
    nextn = Int(get(f.metadata, "qwen35.nextn_predict_layers", 0))
    nextn == 1 || throw(ArgumentError(lazy"the file has nextn_predict_layers = $nextn; the draft head needs exactly 1"))
    L = Int(key("block_count")) - 1
    p = "blk.$L.nextn."
    embd = haskey(f.index, "token_embd.weight") ? q("token_embd.weight") : from_target(target, :embed)
    out = haskey(f.index, "output.weight") ? q("output.weight") : from_target(target, :output).w
    norm = haskey(f.index, p * "shared_head_norm.weight") ? v32(p * "shared_head_norm.weight") : from_target(target, :output).pre
    head = Model([layer(L)]; embed = embd, embed_scale = 1, output = OutputHead(out, norm, 0.0f0), eps, ids0 = to_device(Int32[0]))
    return DraftHead(head, v32(p * "enorm.weight"), v32(p * "hnorm.weight"), q(p * "eh_proj.weight"))
end

# Three delta-net layers then one attention layer, twice, each layer's weights in the next
# quantization format.
function synthetic_ggufs(::Val{:qwen35})
    n, nh, nkv, hd, ff, nvocab = 256, 2, 1, 128, 512, 512
    ng, nv, ds, kc = 2, 4, 128, 4
    nl = 8
    recurrent = [L % 4 != 3 for L in 0:(nl - 1)]
    md = Dict{String, Any}(
        "general.architecture" => "qwen35",
        "qwen35.embedding_length" => UInt32(n), "qwen35.block_count" => UInt32(nl),
        "qwen35.attention.head_count" => UInt32(nh), "qwen35.attention.head_count_kv" => UInt32(nkv),
        "qwen35.attention.key_length" => UInt32(hd), "qwen35.attention.value_length" => UInt32(hd),
        "qwen35.attention.layer_norm_rms_epsilon" => 1.0f-6, "qwen35.attention.recurrent_layers" => recurrent,
        "qwen35.rope.dimension_count" => UInt32(64), "qwen35.rope.freq_base" => 1.0f7,
        "qwen35.ssm.conv_kernel" => UInt32(kc), "qwen35.ssm.group_count" => UInt32(ng),
        "qwen35.ssm.inner_size" => UInt32(nv * ds), "qwen35.ssm.state_size" => UInt32(ds),
        "qwen35.ssm.time_step_rank" => UInt32(nv),
    )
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
        t(p * "ffn_gate.weight", w, n, ff)
        t(p * "ffn_up.weight", w, n, ff)
        t(p * "ffn_down.weight", w, ff, n)
    end
    t("output_norm.weight", :Float32, n)
    t("token_embd.weight", :Q4_K, n, nvocab)
    t("output.weight", :Q6_K, n, nvocab)
    return [synthetic_gguf(md, ts)]
end
