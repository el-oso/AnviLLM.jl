# gemma-4 (`general.architecture == "gemma4"`): llama.cpp's `src/models/gemma4.cpp`.
# Per layer, attention then a GELU-gated feed-forward block, each with a norm before and
# after; sliding-window layers (`sliding_window_pattern`) use the `_swa` head size and
# rotation base, global layers rotate by `rope_freqs` and may have no value projection
# (the values are then the keys). With experts (`gemma4.expert_count`), the feed-forward
# sublayer is the dense GELU block and a mixture of experts side by side, each with its
# own norm after it, the experts and the router reading their own norms of the input. The
# embedding is scaled by sqrt(n_embd) and is also the output projection; the logits are
# soft-capped.
function recipe(::Val{:gemma4}, f::GGUFForge.GGUFFile, to_device)
    md = f.metadata
    experts = haskey(md, "gemma4.expert_count")
    nembd = Int(md["gemma4.embedding_length"])
    q(name) = QWeight(f, name, to_device)
    v32(name) = to_device(Float32.(vec(collect(GGUFForge.tensor_data(f, name)))))
    swa = md["gemma4.attention.sliding_window_pattern"]
    nh = Int(md["gemma4.attention.head_count"])
    window = Int(md["gemma4.attention.sliding_window"])
    rope_freqs = v32("rope_freqs.weight")
    layers = map(0:(Int(md["gemma4.block_count"]) - 1)) do L
        p = "blk.$L."
        sliding = swa[L + 1]
        hd = Int(sliding ? md["gemma4.attention.key_length_swa"] : md["gemma4.attention.key_length"])
        has_v = haskey(f.index, p * "attn_v.weight")
        S = AttentionSpec(
            hd, nh, Int(md["gemma4.attention.head_count_kv"][L + 1]), sliding ? window : 0, !has_v,
            Float32(sliding ? md["gemma4.rope.freq_base_swa"] : md["gemma4.rope.freq_base"]),
        )
        qkv = [p * "attn_q.weight", p * "attn_k.weight"]
        has_v && push!(qkv, p * "attn_v.weight")
        attn = Attention{S}(
            q(qkv), q(p * "attn_output.weight"), v32(p * "attn_q_norm.weight"), v32(p * "attn_k_norm.weight"),
            sliding ? nothing : rope_freqs,
        )
        dense = GLU(q(p * "ffn_gate.weight"), q(p * "ffn_up.weight"), q(p * "ffn_down.weight"), gelu_glu)
        out_scale = Float32(only(collect(GGUFForge.tensor_data(f, p * "layer_output_scale.weight"))))
        ffn = if experts
            # The router reads rmsnorm(x) / sqrt(n_embd) .* ffn_gate_inp.scale.
            moe = MoE(
                q(p * "ffn_gate_inp.weight"), q(p * "ffn_gate_up_exps.weight"), q(p * "ffn_down_exps.weight"),
                v32(p * "ffn_down_exps.scale"), gelu_glu, Int(md["gemma4.expert_used_count"]), 2, 3,
            )
            router_in = to_device(Array(v32(p * "ffn_gate_inp.scale")) ./ sqrt(Float32(nembd)))
            Sublayer(
                Parallel(dense, moe, v32(p * "post_ffw_norm_1.weight"), v32(p * "post_ffw_norm_2.weight")),
                (v32(p * "ffn_norm.weight"), v32(p * "pre_ffw_norm_2.weight"), router_in), v32(p * "post_ffw_norm.weight"), out_scale,
            )
        else
            Sublayer(dense, v32(p * "ffn_norm.weight"), v32(p * "post_ffw_norm.weight"), out_scale)
        end
        (Sublayer(attn, v32(p * "attn_norm.weight"), v32(p * "post_attention_norm.weight"), 1.0f0), ffn)
    end
    embd = q("token_embd.weight")
    output = OutputHead(embd, v32("output_norm.weight"), Float32(get(md, "gemma4.final_logit_softcapping", 0.0f0)))
    return Model(
        layers; embed = embd, embed_scale = sqrt(Float32(embd.K)), output,
        eps = Float32(md["gemma4.attention.layer_norm_rms_epsilon"]), ids0 = to_device(Int32[0]),
    )
end
