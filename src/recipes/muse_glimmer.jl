# muse-glimmer (`general.architecture`): llama.cpp's `src/models/muse-glimmer.cpp`. A
# token's embedding row is RMS-normalized without a weight. Per layer, attention then a
# SiLU-gated feed-forward block, each with a norm before and after it; the norms after use
# eps 1e-8 (a constant of llama.cpp's graph, `post_norm_eps` in the checkpoint's config).
# Attention has q/k norms (the q norm's weight carries the checkpoint's `qk_scale_factor`),
# no value norm, scores scaled by 1/sqrt(head size), and its output multiplied by `sigmoid`
# of the layer input's projection by `attn_gate`. Sliding-window layers
# (`sliding_window_pattern`) rotate each head in llama.cpp's NORM layout (pairs `2i`,
# `2i + 1`); the full-attention layers do not rotate. The logits are scaled by
# `logit_scale` and soft-capped.

# Post-norm eps of every layer's two sublayers.
const MUSE_GLIMMER_POST_EPS = 1.0f-8

# The rows (0-based) of a `hd`-value head in the order that turns rotation of pairs
# `2i, 2i + 1` among its first `rot` values into rotation of pairs `i, i + rot/2`.
interleaved_to_neox(hd, rot) = vcat(0:2:(rot - 1), 1:2:(rot - 1), rot:(hd - 1))

function recipe(::Val{Symbol("muse-glimmer")}, f::GGUFForge.GGUFFile, to_device)
    md = f.metadata
    key(k) = md["muse-glimmer." * k]
    host32(name) = Float32.(vec(collect(GGUFForge.tensor_data(f, name))))
    v32(name) = to_device(host32(name))
    q(name) = QWeight(f, name, to_device)
    nh = Int(key("attention.head_count"))
    nkv = Int(key("attention.head_count_kv"))
    hd = Int(key("attention.key_length"))
    Int(key("attention.value_length")) == hd || throw(ArgumentError("muse-glimmer with key and value heads of different sizes has no recipe"))
    nl = Int(key("block_count"))
    swa = key("attention.sliding_window_pattern")
    swa isa AbstractVector && length(swa) == nl ||
        throw(ArgumentError(lazy"muse-glimmer needs a sliding_window_pattern entry per layer, got $(repr(swa))"))
    rot = Int(get(md, "muse-glimmer.rope.dimension_count", hd))
    # Only sliding-window layers rotate, and llama.cpp scales no sliding-window layer's frequencies.
    base, _, mscale = rope_layer(md, rope_of(to_device), get(md, "muse-glimmer.rope.freq_base_swa", key("rope.freq_base")), rot, nothing; swa = true)
    window = Int(key("attention.sliding_window"))
    # q and k (and their norms) in the order whose NEOX rotation is the file's NORM rotation;
    # the scores, and so the output, do not depend on the order.
    perm = interleaved_to_neox(hd, rot)
    qrows = [h * hd + r for h in 0:(nh - 1) for r in perm]
    krows = [h * hd + r for h in 0:(nkv - 1) for r in perm]
    layers = map(0:(nl - 1)) do L
        p = "blk.$L."
        sliding = Bool(swa[L + 1])
        S = AttentionSpec(
            hd, nh, nkv, sliding ? window : 0, false, base;
            rot = sliding ? rot : 0, vnorm = false, scale = 1 / sqrt(Float32(hd)), gated = true, mscale,
        )
        attn = Attention{S}(
            projections(f, [p * "attn_q.weight" => qrows, p * "attn_gate.weight", p * "attn_k.weight" => krows, p * "attn_v.weight"], to_device),
            q(p * "attn_output.weight"), to_device(host32(p * "attn_q_norm.weight")[perm .+ 1]),
            to_device(host32(p * "attn_k_norm.weight")[perm .+ 1]), nothing,
        )
        ffn = GLU(q(p * "ffn_gate.weight"), q(p * "ffn_up.weight"), q(p * "ffn_down.weight"), silu_glu)
        return (
            Sublayer(attn, v32(p * "attn_norm.weight"), v32(p * "post_attention_norm.weight"), 1.0f0; post_eps = MUSE_GLIMMER_POST_EPS),
            Sublayer(ffn, v32(p * "ffn_norm.weight"), v32(p * "post_ffw_norm.weight"), 1.0f0; post_eps = MUSE_GLIMMER_POST_EPS),
        )
    end
    embd = QWeight(f, "token_embd.weight", to_device; products = false)
    # The logit scale is folded into the output norm's weight: the product is linear in it.
    out_norm = to_device(host32("output_norm.weight") .* Float32(key("logit_scale")))
    output = OutputHead(q("output.weight"), out_norm, Float32(get(md, "muse-glimmer.final_logit_softcapping", 0.0f0)))
    return Model(
        layers; embed = embd, embed_scale = 1, embed_norm = true, output,
        eps = Float32(key("attention.layer_norm_rms_epsilon")), ids0 = to_device(Int32[0]),
    )
end

# Sliding-window layers (three of every four) and full-attention ones, one layer per entry of `formats` with its
# weights in that format; `embd` and `output` are the formats of the token embedding and the output matrix.
function muse_glimmer_synthetic(; formats = SYNTHETIC_FORMATS, embd::Symbol = :Q4_K, output::Symbol = :Q6_K)
    n, nh, nkv, hd, ff, nvocab = 256, 2, 1, 128, 512, 512
    nl = length(formats)
    md = Dict{String, Any}(
        "general.architecture" => "muse-glimmer",
        "muse-glimmer.embedding_length" => UInt32(n), "muse-glimmer.block_count" => UInt32(nl),
        "muse-glimmer.attention.head_count" => UInt32(nh), "muse-glimmer.attention.head_count_kv" => UInt32(nkv),
        "muse-glimmer.attention.key_length" => UInt32(hd), "muse-glimmer.attention.value_length" => UInt32(hd),
        "muse-glimmer.attention.layer_norm_rms_epsilon" => 1.0f-5, "muse-glimmer.attention.sliding_window" => UInt32(64),
        "muse-glimmer.attention.sliding_window_pattern" => [L % 4 != 3 for L in 0:(nl - 1)],
        "muse-glimmer.rope.freq_base" => 5.0f5, "muse-glimmer.logit_scale" => 0.2f0,
        "muse-glimmer.final_logit_softcapping" => 20.0f0,
    )
    ts = Tuple{String, Symbol, Vector{Int}}[]
    t(name, dtype, dims...) = push!(ts, (name, dtype, collect(dims)))
    for (L, w) in zip(0:(nl - 1), formats)
        p = "blk.$L."
        t(p * "attn_q.weight", w, n, nh * hd)
        t(p * "attn_gate.weight", w, n, nh * hd)
        t(p * "attn_k.weight", w, n, nkv * hd)
        t(p * "attn_v.weight", w, n, nkv * hd)
        t(p * "attn_output.weight", w, nh * hd, n)
        t(p * "attn_q_norm.weight", :Float32, hd)
        t(p * "attn_k_norm.weight", :Float32, hd)
        for s in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")
            t(p * s * ".weight", :Float32, n)
        end
        t(p * "ffn_gate.weight", w, n, ff)
        t(p * "ffn_up.weight", w, n, ff)
        t(p * "ffn_down.weight", w, ff, n)
    end
    t("output_norm.weight", :Float32, n)
    t("token_embd.weight", embd, n, nvocab)
    t("output.weight", output, n, nvocab)
    return synthetic_gguf(md, ts)
end
@strict_exempt muse_glimmer_synthetic reason = "writes test model files"
synthetic_ggufs(::Val{Symbol("muse-glimmer")}) = [muse_glimmer_synthetic()]
