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
    rope = rope_of(to_device)
    rope_freqs = Float32.(vec(collect(GGUFForge.tensor_data(f, "rope_freqs.weight"))))
    shared_freqs = to_device(rope_freqs)
    layers = map(0:(Int(md["gemma4.block_count"]) - 1)) do L
        p = "blk.$L."
        sliding = swa[L + 1]
        hd = Int(sliding ? md["gemma4.attention.key_length_swa"] : md["gemma4.attention.key_length"])
        has_v = haskey(f.index, p * "attn_v.weight")
        base, factors, mscale = rope_layer(
            md, rope, md[sliding ? "gemma4.rope.freq_base_swa" : "gemma4.rope.freq_base"], hd, sliding ? nothing : rope_freqs; swa = sliding,
        )
        S = AttentionSpec(hd, nh, Int(md["gemma4.attention.head_count_kv"][L + 1]), sliding ? window : 0, !has_v, base; mscale)
        qkv = [p * "attn_q.weight", p * "attn_k.weight"]
        has_v && push!(qkv, p * "attn_v.weight")
        attn = Attention{S}(
            q(qkv), q(p * "attn_output.weight"), v32(p * "attn_q_norm.weight"), v32(p * "attn_k_norm.weight"),
            sliding ? nothing : factors === rope_freqs ? shared_freqs : to_device(factors),
        )
        dense = GLU(q(p * "ffn_gate.weight"), q(p * "ffn_up.weight"), q(p * "ffn_down.weight"), gelu_glu)
        out_scale = Float32(only(collect(GGUFForge.tensor_data(f, p * "layer_output_scale.weight"))))
        ffn = if experts
            router = q(p * "ffn_gate_inp.weight")
            # The router reads rmsnorm(x) / sqrt(n_embd) .* ffn_gate_inp.scale.
            router_in = to_device(Array(v32(p * "ffn_gate_inp.scale")) ./ sqrt(Float32(nembd)))
            escale = v32(p * "ffn_down_exps.scale")
            k = Int(md["gemma4.expert_used_count"])
            offload = offload_of(to_device)
            moe = if isnothing(offload)
                MoE(router, q(p * "ffn_gate_up_exps.weight"), q(p * "ffn_down_exps.weight"), escale, gelu_glu, k, 2, 3)
            else
                layer, gate_up, down = expert_layer!(first(offload), last(offload), L, router, router_in, escale, k)
                MoE(router, gate_up, down, escale, gelu_glu, k, 2, 3; offload = layer)
            end
            Sublayer(
                Parallel(dense, moe, v32(p * "post_ffw_norm_1.weight"), v32(p * "post_ffw_norm_2.weight")),
                (v32(p * "ffn_norm.weight"), v32(p * "pre_ffw_norm_2.weight"), router_in), v32(p * "post_ffw_norm.weight"), out_scale,
            )
        else
            Sublayer(dense, v32(p * "ffn_norm.weight"), v32(p * "post_ffw_norm.weight"), out_scale)
        end
        (Sublayer(attn, v32(p * "attn_norm.weight"), v32(p * "post_attention_norm.weight"), 1.0f0), ffn)
    end
    offload = offload_of(to_device)
    isnothing(offload) || link_layers!(first(offload))
    embd = q("token_embd.weight")
    output = OutputHead(embd, v32("output_norm.weight"), Float32(get(md, "gemma4.final_logit_softcapping", 0.0f0)))
    return Model(
        layers; embed = embd, embed_scale = sqrt(Float32(embd.K)), output,
        eps = Float32(md["gemma4.attention.layer_norm_rms_epsilon"]), ids0 = to_device(Int32[0]),
        offload = isnothing(offload) ? nothing : first(offload),
    )
end

# Two files, without and with experts: one layer per quantization format, sliding-window
# layers (with a value projection) alternating with global ones (without).
function synthetic_ggufs(::Val{:gemma4})
    n, nh, hs, hg, ff, nvocab, ne, eff = 256, 2, 128, 256, 512, 512, 8, 256
    nl = length(SYNTHETIC_FORMATS)
    swa = [isodd(L) for L in 0:(nl - 1)]
    return map((false, true)) do experts
        md = Dict{String, Any}(
            "general.architecture" => "gemma4",
            "gemma4.embedding_length" => UInt32(n), "gemma4.block_count" => UInt32(nl),
            "gemma4.attention.head_count" => UInt32(nh), "gemma4.attention.head_count_kv" => ones(Int32, nl),
            "gemma4.attention.key_length" => UInt32(hg), "gemma4.attention.key_length_swa" => UInt32(hs),
            "gemma4.attention.sliding_window" => UInt32(64), "gemma4.attention.sliding_window_pattern" => swa,
            "gemma4.attention.layer_norm_rms_epsilon" => 1.0f-6, "gemma4.final_logit_softcapping" => 30.0f0,
            "gemma4.rope.freq_base" => 1.0f6, "gemma4.rope.freq_base_swa" => 1.0f4,
        )
        if experts
            md["gemma4.expert_count"] = UInt32(ne)
            md["gemma4.expert_used_count"] = UInt32(2)
        end
        ts = Tuple{String, Symbol, Vector{Int}}[]
        t(name, dtype, dims...) = push!(ts, (name, dtype, collect(dims)))
        for (L, w) in zip(0:(nl - 1), SYNTHETIC_FORMATS)
            p = "blk.$L."
            hd = swa[L + 1] ? hs : hg
            t(p * "attn_q.weight", w, n, nh * hd)
            t(p * "attn_k.weight", w, n, hd)
            swa[L + 1] && t(p * "attn_v.weight", w, n, hd)
            t(p * "attn_output.weight", w, nh * hd, n)
            t(p * "attn_q_norm.weight", :Float32, hd)
            t(p * "attn_k_norm.weight", :Float32, hd)
            for s in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")
                t(p * s * ".weight", :Float32, n)
            end
            t(p * "ffn_gate.weight", w, n, ff)
            t(p * "ffn_up.weight", w, n, ff)
            t(p * "ffn_down.weight", w, ff, n)
            t(p * "layer_output_scale.weight", :Float32, 1)
            if experts
                t(p * "ffn_gate_inp.weight", :Float32, n, ne)
                t(p * "ffn_gate_inp.scale", :Float32, n)
                t(p * "ffn_gate_up_exps.weight", w, n, 2eff, ne)
                t(p * "ffn_down_exps.weight", w, eff, n, ne)
                t(p * "ffn_down_exps.scale", :Float32, ne)
                for s in ("post_ffw_norm_1", "post_ffw_norm_2", "pre_ffw_norm_2")
                    t(p * s * ".weight", :Float32, n)
                end
            end
        end
        t("output_norm.weight", :Float32, n)
        t("rope_freqs.weight", :Float32, hg ÷ 2)
        t("token_embd.weight", :Q4_0, n, nvocab)
        synthetic_gguf(md, ts)
    end
end
