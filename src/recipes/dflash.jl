# A DFLASH2 drafter in memory, for a synthetic muse-glimmer target of the same width and vocabulary
# (`synthetic_ggufs(Val(Symbol("muse-glimmer")))`): two layers with window 6 (`sliding` says which have it); block 8, convolution kernel 2 over
# groups of 4 channels, selector rank `rank` (16) and top-k 4, reading the layer inputs 0, 2 and 3 of the target. Its token embedding and output
# matrix are the target's, as in a real drafter file.
#
# `vocab` is the vocabulary of the selector tables, `target_layers` the layers the drafter reads,
# `fc_layers` the number of them `fc` is sized for, `nheads` and `nkv` the numbers of query and key/value heads, and `mask_token` the mask token id
# (`nothing` for a file without one), `selector = false` leaves out the selector tensors (a DFLASH
# file), and `extra` adds tensors `(name, dtype, dims)`. `types`, a `NamedTuple` with a dtype for each of `attn`, `ffn`, `fc`,
# `conv` (the convolution projections), `hidden` (the selector's) and `tables` (its predecessor and successor tables), replaces the
# default formats: Q4_K and Q6_K weights by layer, BF16 selector and convolution projections. An `attn_v` entry, if present,
# gives `attn_v` its own dtype in place of `attn`'s.
function dflash_synthetic(;
        vocab = 512, target_layers = Int32[0, 2, 3], fc_layers = length(target_layers), mask_token = 511, selector = true, sliding = (true, true), extra = (), nheads = 2, nkv = 1,
        rank = 16, types = nothing,
    )
    n, nh, hd, ff, nl, group, kernel = 256, nheads, 128, 512, 2, 4, 2
    ty(role, default) = isnothing(types) ? default : types[role]
    md = Dict{String, Any}(
        "general.architecture" => "dflash",
        "dflash.block_count" => UInt32(nl), "dflash.embedding_length" => UInt32(n), "dflash.feed_forward_length" => UInt32(ff),
        "dflash.context_length" => UInt32(4096), "dflash.attention.head_count" => UInt32(nh),
        "dflash.attention.head_count_kv" => UInt32(nkv), "dflash.attention.key_length" => UInt32(hd),
        "dflash.attention.value_length" => UInt32(hd), "dflash.attention.layer_norm_rms_epsilon" => 1.0f-5,
        "dflash.attention.causal" => false, "dflash.attention.sliding_window" => UInt32(6),
        "dflash.attention.sliding_window_pattern" => collect(Bool, sliding), "dflash.rope.freq_base" => 5.0f5,
        "dflash.block_size" => UInt32(8), "dflash.conv_kernel_size" => UInt32(kernel), "dflash.conv_group_size" => UInt32(group),
        "dflash.selector_rank" => UInt32(rank), "dflash.selector_top_k" => UInt32(4),
        "dflash.target_layers" => Int32.(target_layers),
    )
    isnothing(mask_token) || (md["tokenizer.ggml.mask_token_id"] = UInt32(mask_token))
    ts = Tuple{String, Symbol, Vector{Int}}[]
    t(name, dtype, dims...) = push!(ts, (name, dtype, collect(dims)))
    t("fc.weight", ty(:fc, :Q4_K), fc_layers * n, n)
    t("enc.output_norm.weight", :Float32, n)
    t("output_norm.weight", :Float32, n)
    if selector
        t("selector_hidden.weight", ty(:hidden, BF16_DTYPE), n, rank)
        t("selector_predecessor.weight", ty(:tables, BF16_DTYPE), rank, vocab)
        t("selector_successor.weight", ty(:tables, BF16_DTYPE), rank, vocab)
    end
    for (L, w) in zip(0:(nl - 1), (:Q4_K, :Q6_K))
        p = "blk.$L."
        t(p * "attn_norm.weight", :Float32, n)
        t(p * "attn_q.weight", ty(:attn, w), n, nh * hd)
        t(p * "attn_k.weight", ty(:attn, w), n, nkv * hd)
        t(p * "attn_v.weight", isnothing(types) ? w : get(types, :attn_v, types.attn), n, nkv * hd)
        t(p * "attn_output.weight", ty(:attn, w), nh * hd, n)
        t(p * "attn_q_norm.weight", :Float32, hd)
        t(p * "attn_k_norm.weight", :Float32, hd)
        t(p * "ffn_norm.weight", :Float32, n)
        t(p * "ffn_gate.weight", ty(:ffn, w), n, ff)
        t(p * "ffn_up.weight", ty(:ffn, w), n, ff)
        t(p * "ffn_down.weight", ty(:ffn, w), ff, n)
        for s in ("attn", "ffn")
            t(p * s * "_conv_base", :Float32, n, kernel, 2)
            t(p * s * "_conv_proj.weight", ty(:conv, BF16_DTYPE), n, 2 * kernel * (n ÷ group))
        end
    end
    append!(ts, extra)
    return synthetic_gguf(md, ts)
end

synthetic_ggufs(::Val{:dflash}) = [dflash_synthetic()]
@strict_exempt dflash_synthetic reason = "writes test model files"
