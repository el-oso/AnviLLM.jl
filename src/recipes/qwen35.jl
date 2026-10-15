# qwen35 (`general.architecture == "qwen35"`): llama.cpp's `src/models/qwen35.cpp`. Per
# layer a mixer then a SiLU-gated feed-forward block, each after a norm (`attn_norm`,
# `post_attention_norm`) and added to the residual without a norm after it. The mixer is a
# gated delta net on the layers `attention.recurrent_layers` marks, full attention on the
# others: q/k norms, no value norm, scores scaled by 1/sqrt(head size), rotation of each
# head's first `rope.dimension_count` values (multi-section rope reduces to this when every
# section's position is the token's, as for text), and an output gate the query
# projection gives interleaved with the queries, head by head. The last
# `nextn_predict_layers` blocks (next-token prediction) are not part of the forward pass.
function recipe(::Val{:qwen35}, f::GGUFForge.GGUFFile, to_device)
    md = f.metadata
    key(k) = md["qwen35." * k]
    v32(name) = to_device(Float32.(vec(collect(GGUFForge.tensor_data(f, name)))))
    q(name) = QWeight(f, name, to_device)
    # In the file's own order (ggml's: the first dimension fastest).
    raw32(name) = to_device(Vector{Float32}(reinterpret(Float32, GGUFForge.raw_tensor_bytes(f, name))))
    nembd = Int(key("embedding_length"))
    nh = Int(key("attention.head_count"))
    nkv = Int(key("attention.head_count_kv"))
    hd = Int(key("attention.key_length"))
    Int(key("attention.value_length")) == hd || throw(ArgumentError("qwen35 with key and value heads of different sizes has no recipe"))
    eps = Float32(key("attention.layer_norm_rms_epsilon"))
    recurrent = key("attention.recurrent_layers")
    nlayers = Int(key("block_count")) - Int(get(md, "qwen35.nextn_predict_layers", 0))
    A = AttentionSpec(
        hd, nh, nkv, 0, false, Float32(key("rope.freq_base"));
        rot = Int(key("rope.dimension_count")), vnorm = false, scale = 1 / sqrt(Float32(hd)), gated = true,
    )
    nv = Int(key("ssm.time_step_rank"))
    D = DeltaNetSpec(Int(key("ssm.group_count")), nv, Int(key("ssm.state_size")), Int(key("ssm.inner_size")) ÷ nv, Int(key("ssm.conv_kernel")))
    # attn_q gives, per head, the queries then the gate; the rows are regrouped so all
    # queries come first, then all gates.
    qrows = [h * 2hd + g * hd + r for g in 0:1 for h in 0:(nh - 1) for r in 0:(hd - 1)]
    layers = map(0:(nlayers - 1)) do L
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
        (Sublayer(mixer, v32(p * "attn_norm.weight"), NoNorm(), 1.0f0), Sublayer(ffn, v32(p * "post_attention_norm.weight"), NoNorm(), 1.0f0))
    end
    embd = q("token_embd.weight")
    out = haskey(f.index, "output.weight") ? q("output.weight") : embd
    return Model(layers; embed = embd, embed_scale = 1, output = OutputHead(out, v32("output_norm.weight"), 0.0f0), eps, ids0 = to_device(Int32[0]))
end
