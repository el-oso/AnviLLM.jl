# qwen4exp (`general.architecture`; Qwen4-35B-A3B, "Qwen3.8-Flash-Next"): llama.cpp's
# `src/models/qwen4exp.cpp`. The layers are those of qwen35moe (gated delta net or gated
# attention, then a mixture of experts beside a shared block), except that
#
# - the residual is `hyper_connection.count` streams (src/hyperconn.jl): a sublayer's input is
#   a gated mean of the streams, `hc_attn_*` for the mixer and `hc_ffn_*` for the experts, and
#   there are no `attn_norm` or `post_attention_norm` tensors; `output_hc_*` mix the streams into
#   the output head's input, and `output_norm` does not exist;
# - the delta net's output gate is `sigmoid`, not `silu`, and its projections are the files'
#   `attn_qkv_gate` (queries, keys, values, then z) and `ssm_beta_alpha`;
# - the layers listed in `ple.layers` first add the per-layer token embedding (`PLEBlock`),
#   whose table `per_layer_token_embd` stays in host memory (`HCHost`); so does `token_embd`
#   (`HostRows`) when the file has its own `output.weight` and the format has a host decoder;
# - full-attention layers pick the cells they attend with a quantized sparse attention (QSA,
#   src/qsa.jl): an indexer scores blocks of `compress_ratio` cells, and a position attends to the
#   `indexer.top_k / compress_ratio` best blocks and to the cells of its own incomplete block.
#   `HCHost.max_context` is the file's `context_length`.
#
# The multi-section rope reduces to plain NEOX rotation of the first `rope.dimension_count`
# values of each head, as in qwen35, since a text token's positions are all its position.
# The vision tower is not loaded.

# The BF16, F16 or F32 tensor `name` as Float32, in the file's own order.
function float_tensor(f::GGUFForge.GGUFFile, name)
    meta = GGUFForge.tensor_meta(f, name)
    raw = GGUFForge.raw_tensor_bytes(f, name)
    meta.dtype === BF16_DTYPE && return reinterpret(Float32, UInt32.(collect(reinterpret(UInt16, raw))) .<< 16)
    meta.dtype === :Float16 && return Float32.(collect(reinterpret(Float16, raw)))
    meta.dtype === :Float32 && return collect(reinterpret(Float32, raw))
    throw(ArgumentError(lazy"tensor $name is $(meta.dtype), not BF16, F16 or F32"))
end

function qwen4exp_ple(f::GGUFForge.GGUFFile, to_device, nlayers)
    md = f.metadata
    key(k) = qwen35_key(md, k)
    layers = Int.(qwen35_key(md, "ple.layers", Int32[]))
    isempty(layers) && return (layers, nothing)
    length(layers) == 1 || throw(ArgumentError(lazy"$(length(layers)) layers with per-layer embeddings: the hash constants are one set"))
    haskey(f.index, "per_layer_token_embd.weight") || throw(ArgumentError("the file lists ple.layers but has no per_layer_token_embd.weight"))
    tkey = GGUFForge.tensor_meta(f, "per_layer_token_embd.weight")
    fmt = quant_format(tkey.dtype)
    isnothing(fmt) && throw(ArgumentError(lazy"AnviLLM has no kernel for ggml type $(tkey.dtype) (tensor per_layer_token_embd.weight)"))
    dim = Int(key("embedding_length_per_layer_input"))
    tkey.dims[end] == dim || throw(ArgumentError(lazy"per_layer_token_embd.weight has rows of $(tkey.dims[end]) values, the file says $dim"))
    max_context = Int(key("context_length"))
    host = HCHost(
        GGUFForge.raw_tensor_bytes(f, "per_layer_token_embd.weight"), fmt, key("ple.layer_multipliers"), key("ple.head_offsets"), key("ple.head_vocab_sizes");
        dim, heads_per_ngram = Int(key("ple.heads_per_ngram")), ngram = Int(key("ple.ngram_size")), eos = Int(key("ple.eos_token_id")),
        max_context, hist_len = (Int(key("ple.conv_kernel")) - 1) * Int(key("ple.ngram_size")),
        channels = Int(key("hyper_connection.count")) * Int(key("embedding_length")),
    )
    return (layers, host)
end

# What the layers of a file share: the tensor loaders and `layer(L)`, block `L`'s two sublayers.
function qwen4exp_parts(f::GGUFForge.GGUFFile, to_device)
    md = f.metadata
    key(k) = qwen35_key(md, k)
    v32(name) = to_device(Float32.(vec(collect(GGUFForge.tensor_data(f, name)))))
    q(name) = QWeight(f, name, to_device)
    raw32(name) = to_device(Vector{Float32}(reinterpret(Float32, GGUFForge.raw_tensor_bytes(f, name))))
    S = Int(key("hyper_connection.count"))
    n = Int(key("embedding_length"))
    nl = Int(key("block_count")) - Int(qwen35_key(md, "nextn_predict_layers", 0))
    (; A, D, factors, qrows) = qwen35_shapes(f, to_device; sigmoid_gate = true)
    recurrent = qwen35_recurrent(md)
    ple_layers, host = qwen4exp_ple(f, to_device, nl)
    ratios = Int.(qwen35_key(md, "attention.compress_ratios", zeros(Int32, nl)))

    function hc(p, which)
        merged = p * "hc_$(which)_down_inject.weight"
        haskey(f.index, merged) || throw(ArgumentError(lazy"$merged is missing: AnviLLM reads the merged hc_down_inject tensor"))
        return HCMix(v32(p * "hc_$(which)_norm.weight"), q(merged), q(p * "hc_$(which)_up.weight"), S, n, S)
    end
    function ple(p)
        kernel = Int(key("ple.conv_kernel"))
        return PLEBlock(
            q(p * "ple_key.weight"), q(p * "ple_value.weight"), v32(p * "ple_norm_key.weight"), v32(p * "ple_norm_query.weight"),
            v32(p * "ple_norm_conv.weight"), to_device(float_tensor(f, p * "ple_conv1d.weight")), S, n, kernel, Int(key("ple.ngram_size")),
        )
    end
    function indexer(p, ratio)
        top_k = Int(key("attention.indexer.top_k"))
        iszero(top_k % ratio) || throw(ArgumentError(lazy"indexer.top_k = $top_k is not a multiple of the compress ratio $ratio"))
        return QSAIndexer(
            q(p * "indexer.q_proj.weight"), q(p * "indexer.k_proj.weight"), v32(p * "indexer.q_norm.weight"), v32(p * "indexer.k_norm.weight"),
            Int(key("attention.indexer.head_count")), Int(key("attention.indexer.key_length")), ratio, top_k ÷ ratio, Int(key("rope.dimension_count")), A.rope_base,
        )
    end
    function layer(L)
        p = "blk.$L."
        mixer = if recurrent[L + 1]
            GatedDeltaNet{D}(
                projections(f, [p * "attn_qkv_gate.weight", p * "ssm_beta_alpha.weight"], to_device),
                raw32(p * "ssm_conv1d.weight"), v32(p * "ssm_dt.bias"), v32(p * "ssm_a"), v32(p * "ssm_norm.weight"), q(p * "ssm_out.weight"),
            )
        else
            attn = Attention{A}(
                projections(f, [p * "attn_q.weight" => qrows, p * "attn_k.weight", p * "attn_v.weight"], to_device),
                q(p * "attn_output.weight"), v32(p * "attn_q_norm.weight"), v32(p * "attn_k_norm.weight"), factors,
            )
            ratios[L + 1] > 0 && haskey(f.index, p * "indexer.q_proj.weight") ? QSAttention(attn, indexer(p, ratios[L + 1])) : attn
        end
        return (
            Sublayer(HCBlock(mixer, hc(p, "attn"), L in ple_layers ? ple(p) : nothing), NoNorm(), NoNorm(), 1.0f0),
            Sublayer(HCBlock(qwen35_ffn(f, to_device, p, L, nothing), hc(p, "ffn"), nothing), NoNorm(), NoNorm(), 1.0f0),
        )
    end
    return (; key, v32, q, S, n, nl, host, layer, eps = Float32(key("attention.layer_norm_rms_epsilon")))
end

# Whether `recipe` keeps `token_embd.weight` in host memory: a lookup of one row per token, for which
# the file needs an `output.weight` of its own (a tied one is read by the output head on the device).
qwen4exp_host_embedding(f::GGUFForge.GGUFFile) =
    haskey(f.index, "output.weight") && host_decodable(quant_format(GGUFForge.tensor_meta(f, "token_embd.weight").dtype))

# Whether loading `f` as a main model leaves its `token_embd.weight` out of device memory.
keeps_embedding_on_host(f) = String(f.metadata["general.architecture"]) == "qwen4exp" && qwen4exp_host_embedding(f)

function recipe(::Val{:qwen4exp}, f::GGUFForge.GGUFFile, to_device)
    (; v32, q, S, n, nl, host, layer, eps) = qwen4exp_parts(f, to_device)
    layers = map(layer, 0:(nl - 1))
    offload = offload_of(to_device)
    # No layer predicts the next layer's experts (`link_layers!`): the streams' mix is a poor stand-in for the next
    # router's input, and uploading on demand alone decodes faster.
    embd = qwen4exp_host_embedding(f) ? host_qweight(f, "token_embd.weight") : QWeight(f, "token_embd.weight", to_device; products = !haskey(f.index, "output.weight"))
    out = haskey(f.index, "output.weight") ? q("output.weight") : embd
    head = HCMix(v32("output_hc_norm.weight"), q("output_hc_down.weight"), q("output_hc_up.weight"), S, n, 0)
    return Model(
        layers; embed = embd, embed_scale = 1, output = OutputHead(out, head, 0.0f0), eps,
        ids0 = to_device(Int32[0]), streams = S, host,
        offload = isnothing(offload) ? nothing : first(offload),
    )
end

# The next-token-prediction block of file `f` (its tensors `blk.<block_count - 1>.*`, the layer's
# attention with its indexer and the experts, and `nextn.*`): llama.cpp's `graph_mtp` in
# `src/models/qwen4exp.cpp`. The head's output mixer is `nextn.hc_head_*`; `token_embd.weight` and
# `output.weight` are the file's own unless it is `shared` with `target` (see `draft_recipe` for
# qwen35).
function draft_recipe(::Val{:qwen4exp}, f::GGUFForge.GGUFFile, to_device, target, shared, vocab)
    (; key, v32, q, S, n, layer, eps) = qwen4exp_parts(f, to_device)
    nextn = Int(qwen35_key(f.metadata, "nextn_predict_layers", 0))
    nextn == 1 || throw(ArgumentError(lazy"the file has nextn_predict_layers = $nextn; the draft head needs exactly 1"))
    L = Int(key("block_count")) - 1
    p = "blk.$L.nextn."
    out = if !shared && haskey(f.index, "output.weight")
        isnothing(vocab) ? q("output.weight") : output_rows(f, "output.weight", vocab, to_device)
    else
        w = from_target(target, :output).w
        isnothing(vocab) ? w : output_rows(w, vocab, to_device)
    end
    embd = !shared && haskey(f.index, "token_embd.weight") ? QWeight(f, "token_embd.weight", to_device; products = false) : on_device(from_target(target, :embed), to_device)
    mix = HCMix(v32(p * "hc_head_norm.weight"), q(p * "hc_head_down.weight"), q(p * "hc_head_up.weight"), S, n, 0)
    head = Model([layer(L)]; embed = embd, embed_scale = 1, output = OutputHead(out, mix, 0.0f0), eps, ids0 = to_device(Int32[0]), streams = S)
    ids = isnothing(vocab) ? nothing : to_device(vocab)
    return DraftHead(head, v32(p * "enorm.weight"), v32(p * "hnorm.weight"), q(p * "eh_proj.weight"), ids)
end

# A small model with two hyper-connection streams: three delta-net layers then one attention
# layer, twice, the second layer with a per-layer embedding; mixtures of experts beside a
# shared block.
synthetic_ggufs(::Val{:qwen4exp}) = [qwen4exp_synthetic()]

# With `mtp`, the file also holds a next-token-prediction block after the layers. `ple_conv` is the type of the per-layer
# embedding convolution weight and `embedding` the type of `token_embd.weight`.
function qwen4exp_synthetic(top_k = 4096; mtp::Bool = false, ple_conv::Symbol = BF16_DTYPE, embedding::Symbol = :Q4_K)
    arch = "qwen4exp"
    ne, eff = 8, 256
    n, nh, nkv, hd, ff, nvocab = 256, 2, 1, 128, 512, 512
    ng, nv, ds, kc = 2, 4, 128, 4
    nl, S, rank = 8 + mtp, 2, 32
    pdim, pheads_per = 32, 4
    recurrent = [L % 4 != 3 && L < 8 for L in 0:(nl - 1)]
    md = Dict{String, Any}(
        "general.architecture" => arch,
        "$arch.embedding_length" => UInt32(n), "$arch.block_count" => UInt32(nl),
        "$arch.attention.head_count" => UInt32(nh), "$arch.attention.head_count_kv" => UInt32(nkv),
        "$arch.attention.key_length" => UInt32(hd), "$arch.attention.value_length" => UInt32(hd),
        "$arch.attention.layer_norm_rms_epsilon" => 1.0f-6, "$arch.attention.recurrent_layers" => recurrent,
        "$arch.attention.compress_ratios" => Int32[r ? 0 : 4 for r in recurrent], "$arch.attention.indexer.top_k" => UInt32(top_k), "$arch.attention.indexer.head_count" => UInt32(2), "$arch.attention.indexer.key_length" => UInt32(128), "$arch.context_length" => UInt32(1 << 20),
        "$arch.rope.dimension_count" => UInt32(64), "$arch.rope.freq_base" => 1.0f7,
        "$arch.ssm.conv_kernel" => UInt32(kc), "$arch.ssm.group_count" => UInt32(ng),
        "$arch.ssm.inner_size" => UInt32(nv * ds), "$arch.ssm.state_size" => UInt32(ds),
        "$arch.ssm.time_step_rank" => UInt32(nv),
        "$arch.nextn_predict_layers" => UInt32(mtp), "$arch.expert_count" => UInt32(ne), "$arch.expert_used_count" => UInt32(2),
        "$arch.hyper_connection.count" => UInt32(S), "$arch.hyper_connection.low_rank" => UInt32(rank),
        "$arch.ple.layers" => Int32[1], "$arch.ple.ngram_size" => UInt32(3), "$arch.ple.heads_per_ngram" => UInt32(pheads_per),
        "$arch.ple.conv_kernel" => UInt32(4), "$arch.ple.eos_token_id" => UInt32(3), "$arch.embedding_length_per_layer_input" => UInt32(pdim),
        "$arch.ple.layer_multipliers" => UInt64[1_000_003, 998_244_353, 7_777_777],
        "$arch.ple.head_offsets" => UInt64[0, 50, 100, 150, 200, 250, 300, 350],
        "$arch.ple.head_vocab_sizes" => UInt64[47, 49, 53, 59, 61, 67, 71, 73],
    )
    ts = Tuple{String, Symbol, Vector{Int}}[]
    t(name, dtype, dims...) = push!(ts, (name, dtype, collect(dims)))
    for L in 0:(nl - 1)
        p = "blk.$L."
        w = SYNTHETIC_FORMATS[mod1(L + 1, length(SYNTHETIC_FORMATS))]
        if recurrent[L + 1]
            nconv = 2ng * ds + nv * ds
            t(p * "attn_qkv_gate.weight", w, n, nconv + nv * ds)
            t(p * "ssm_beta_alpha.weight", BF16_DTYPE, n, 2nv)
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
            t(p * "indexer.q_proj.weight", BF16_DTYPE, n, 2 * 128)
            t(p * "indexer.k_proj.weight", BF16_DTYPE, n, 128)
            t(p * "indexer.q_norm.weight", :Float32, 128)
            t(p * "indexer.k_norm.weight", :Float32, 128)
        end
        for which in ("attn", "ffn")
            t(p * "hc_$(which)_norm.weight", :Float32, S * n)
            t(p * "hc_$(which)_down_inject.weight", BF16_DTYPE, S * n, rank + S)
            t(p * "hc_$(which)_up.weight", BF16_DTYPE, rank, S * n)
        end
        if L == 1
            t(p * "ple_key.weight", :Q4_K, n, S * n)
            t(p * "ple_value.weight", :Q4_K, n, n)
            for nm in ("ple_norm_key", "ple_norm_query", "ple_norm_conv")
                t(p * "$nm.weight", :Float32, S * n)
            end
            t(p * "ple_conv1d.weight", ple_conv, 4, S * n)
        end
        t(p * "ffn_gate_inp.weight", :Float32, n, ne)
        t(p * "ffn_gate_exps.weight", w, n, eff, ne)
        t(p * "ffn_up_exps.weight", w, n, eff, ne)
        t(p * "ffn_down_exps.weight", SYNTHETIC_FORMATS[mod1(L + 2, length(SYNTHETIC_FORMATS))], eff, n, ne)
        t(p * "ffn_gate_inp_shexp.weight", :Float32, n)
        t(p * "ffn_gate_shexp.weight", w, n, ff)
        t(p * "ffn_up_shexp.weight", w, n, ff)
        t(p * "ffn_down_shexp.weight", w, ff, n)
    end
    if mtp
        p = "blk.$(nl - 1).nextn."
        t(p * "eh_proj.weight", :Q8_0, 2n, n)
        t(p * "enorm.weight", :Float32, n)
        t(p * "hnorm.weight", :Float32, S * n)
        t(p * "hc_head_norm.weight", :Float32, S * n)
        t(p * "hc_head_down.weight", BF16_DTYPE, S * n, rank)
        t(p * "hc_head_up.weight", BF16_DTYPE, rank, S * n)
    end
    t("output_hc_norm.weight", :Float32, S * n)
    t("output_hc_down.weight", BF16_DTYPE, S * n, rank)
    t("output_hc_up.weight", BF16_DTYPE, rank, S * n)
    t("per_layer_token_embd.weight", :IQ4_NL, pdim, 440)
    t("token_embd.weight", embedding, n, nvocab)
    t("output.weight", :Q6_K, n, nvocab)
    return synthetic_gguf(md, ts)
end
@strict_exempt qwen4exp_synthetic reason = "writes test model files"
