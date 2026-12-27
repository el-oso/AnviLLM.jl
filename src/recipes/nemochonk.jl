# nemochonk (`general.architecture`; Mistral 5 Nano): llama.cpp's `src/models/nemochonk.cpp`. The residual
# is `hyper_connection.count` streams with a fixed weight per layer for every read and write (src/hcstatic.jl),
# and a layer is an `NCBlock` (src/nano_blocks.jl):
#
# - the mixer is a Householder gated delta net (`HouseholderDeltaNet`) where a layer's `head_count_kv` is 0, else
#   multi-query attention without rotation, norms or gate whose positions past `indexer.top_k` cells attend to the
#   cells a per-token indexer chooses (`IndexedAttention`);
# - the FFN is a squared ReLU (`ReluSqFFN`) where `feed_forward_length` is above 0, a mixture of experts on a latent
#   projection beside a shared block (`LatentMoE`) where the layer has `ffn_up_exps`, and absent otherwise.
#
# The tensors of the last `nextn_predict_layers` blocks (next-token prediction) are not part of the forward
# pass. Every other tensor of the file is read; one the recipe does not know, or one it needs and the file lacks, is an
# error that names it. The experts' gating (sigmoid, bias on the scores, normalized weights, one shared block) is the one
# of the model: a file that says otherwise is rejected.

# Householder updates per token of a delta net layer (llama.cpp's `ssm_householder_count`).
const NANO_HOUSEHOLDER_COUNT = 3

# `key`'s value per block: an array of `n` values, or one value for all of them.
function nemochonk_per_layer(md, key, n)
    v = qwen35_key(md, key)
    v isa AbstractVector || return fill(Int(v), n)
    length(v) == n || throw(ArgumentError(lazy"$key has $(length(v)) values; the file has $n blocks"))
    return Int.(v)
end

# The spec of the delta net layers, from the file's metadata `md`.
function nemochonk_hdn_spec(md)
    key(k) = qwen35_key(md, k)
    heads = Int(key("ssm.group_count"))
    inner = Int(key("ssm.inner_size"))
    iszero(inner % heads) || throw(ArgumentError(lazy"ssm.inner_size = $inner is not a multiple of ssm.group_count = $heads"))
    Int(key("ssm.time_step_rank")) == heads || throw(ArgumentError("ssm.time_step_rank must equal ssm.group_count: the decay and the gates have one value per head"))
    return HDNSpec(;
        heads, dk = Int(key("ssm.state_size")), dv = inner ÷ heads, r = NANO_HOUSEHOLDER_COUNT, conv = Int(key("ssm.conv_kernel")),
        eps_norm = Float32(key("attention.layer_norm_rms_epsilon")), decay_min = Float32(qwen35_key(md, "ssm.decay_min", 0.0f0)),
    )
end

function nemochonk_parts(f::GGUFForge.GGUFFile, to_device; offload = offload_of(to_device))
    md = f.metadata
    key(k) = qwen35_key(md, k)
    used = Set{String}()
    tensor(name) = (haskey(f.index, name) || throw(ArgumentError(lazy"the file has no tensor $name")); push!(used, name); name)
    q(name; products = true) = QWeight(f, tensor(name), to_device; products)
    v32(name) = to_device(float_tensor(f, tensor(name)))
    function mix(name, S)
        meta = GGUFForge.tensor_meta(f, tensor(name))
        prod(meta.dims) == S * S || throw(ArgumentError(lazy"$name has dims $(meta.dims); $S streams need $S × $S values"))
        data = meta.dtype === :Float16 ? collect(reinterpret(Float16, GGUFForge.raw_tensor_bytes(f, name))) : float_tensor(f, name)
        return to_device(reshape(data, S, S))
    end
    S = Int(key("hyper_connection.count"))
    n = Int(key("embedding_length"))
    nall = Int(key("block_count"))
    nextn = Int(qwen35_key(md, "nextn_predict_layers", 0))
    nextn <= 1 || throw(ArgumentError(lazy"the file has nextn_predict_layers = $nextn; nemochonk has at most 1"))
    nl = nall - nextn
    kv = nemochonk_per_layer(md, "attention.head_count_kv", nall)
    nheads = nemochonk_per_layer(md, "attention.head_count", nall)
    ff = nemochonk_per_layer(md, "feed_forward_length", nall)
    eff = nemochonk_per_layer(md, "expert_feed_forward_length", nall)
    eps = Float32(key("attention.layer_norm_rms_epsilon"))
    ln_eps = Float32(key("attention.layer_norm_epsilon"))

    hdn = nemochonk_hdn_spec(md)
    hd = Int(key("attention.key_length"))
    hd == Int(key("attention.value_length")) || throw(ArgumentError("attention.key_length and attention.value_length must be equal"))
    rope_base = Float32(key("rope.freq_base"))
    idx_heads, idx_dim, top = Int(key("attention.indexer.head_count")), Int(key("attention.indexer.key_length")), Int(key("attention.indexer.top_k"))

    function check_moe_keys()
        Int(key("expert_gating_func")) == 2 || throw(ArgumentError("expert_gating_func is $(key("expert_gating_func")); nemochonk gates experts with a sigmoid (2)"))
        key("expert_weights_norm") === true || throw(ArgumentError("nemochonk normalizes the experts' weights: expert_weights_norm must be true"))
        key("router_bias_space") == "score" || throw(ArgumentError("router_bias_space is $(repr(key("router_bias_space"))); only \"score\" is supported"))
        Int(key("expert_shared_count")) == 1 || throw(ArgumentError("nemochonk has one shared expert: expert_shared_count must be 1"))
        return nothing
    end

    function mixer(L, p)
        iszero(kv[L + 1]) && return HouseholderDeltaNet(
            hdn, q(p * "attn_q.weight"), q(p * "attn_k.weight"), q(p * "attn_v.weight"), q(p * "attn_gate.weight"),
            q(p * "ssm_alpha.weight"), q(p * "ssm_beta.weight"), v32(p * "ssm_conv1d.weight"), v32(p * "ssm_dt.bias"),
            v32(p * "ssm_a.weight"), v32(p * "ssm_norm.weight"), q(p * "attn_output.weight"),
        )
        isone(kv[L + 1]) || throw(ArgumentError(lazy"block $L has head_count_kv = $(kv[L + 1]); the attention layers of nemochonk have one key/value head"))
        sp = AttentionSpec(hd, nheads[L + 1], 1, 0, false, rope_base; rot = 0, vnorm = false, scale = 1.0f0 / sqrt(Float32(hd)))
        attn = Attention{sp}(
            projections(f, tensor.(p .* ["attn_q.weight", "attn_k.weight", "attn_v.weight"]), to_device), q(p * "attn_output.weight"), nothing, nothing, nothing,
        )
        idx = TokenIndexer(
            q(p * "indexer.attn_k.weight"), v32(p * "indexer.k_norm.weight"), v32(p * "indexer.k_norm.bias"),
            v32(p * "indexer.q_norm.weight"), v32(p * "indexer.q_norm.bias"), q(p * "indexer.attn_q_b.weight"), q(p * "indexer.proj.weight");
            heads = idx_heads, dim = idx_dim, top, eps = ln_eps,
        )
        return IndexedAttention(attn, idx)
    end

    # The reads and writes of the next-token-prediction head's block: one stream of weight 1 and a plain residual,
    # `x + u`; the block has no `hc_*` tensors.
    plain_read(norm) = HCRead(to_device(ones(Float32, 1)), v32(norm), eps)
    plain_write() = HCWrite(to_device(ones(Float32, 1, 1)), to_device(ones(Float32, 1)))

    # The FFN of block `L` and the `NCBlock` keywords of its reads and write; with `draft`, those of the head's block.
    function ffn(L, p, draft)
        has_moe = haskey(f.index, p * "ffn_up_exps.weight")
        (eff[L + 1] > 0) == has_moe || throw(ArgumentError("block $L has expert_feed_forward_length $(eff[L + 1]) and $(has_moe ? "has" : "lacks") ffn_up_exps.weight"))
        has_moe && ff[L + 1] > 0 && throw(ArgumentError(lazy"block $L has both feed_forward_length $(ff[L + 1]) and experts"))
        ff[L + 1] > 0 || has_moe || return (nothing, (;))
        reads = if draft
            (; ffn_read = plain_read(p * "ffn_norm.weight"), ffn_write = plain_write())
        else
            (; ffn_read = HCRead(v32(p * "hc_ffn_read.weight"), v32(p * "ffn_norm.weight"), eps), ffn_write = HCWrite(mix(p * "hc_ffn_mix.weight", S), v32(p * "hc_ffn_write.weight")))
        end
        if !has_moe
            block = ReluSqFFN(q(p * "ffn_up.weight"), q(p * "ffn_down.weight"))
            block.up.M == ff[L + 1] || throw(ArgumentError(lazy"block $L: ffn_up.weight has $(block.up.M) rows; feed_forward_length is $(ff[L + 1])"))
            return (block, reads)
        end
        check_moe_keys()
        router = q(p * "ffn_gate_inp.weight")
        bias = v32(p * "exp_probs_b.bias")
        k = Int(key("expert_used_count"))
        scale = Float32(key("expert_weights_scale"))
        moe_read = draft ? plain_read(p * "ffn_pre_exp_norm.weight") : HCRead(v32(p * "hc_moe_read.weight"), v32(p * "ffn_pre_exp_norm.weight"), eps)
        layer, up_exps, down_exps = if isnothing(offload)
            nothing, q(p * "ffn_up_exps.weight"), q(p * "ffn_down_exps.weight")
        else
            tensor(p * "ffn_up_exps.weight")
            tensor(p * "ffn_down_exps.weight")
            expert_layer!(first(offload), last(offload), L, router, moe_read, scale, k; bias)
        end
        block = LatentMoE(
            router, bias, q(p * "ffn_latent_down.weight"), up_exps, down_exps,
            v32(p * "ffn_routed_norm.weight"), q(p * "ffn_latent_up.weight"), ReluSqFFN(q(p * "ffn_up_shexp.weight"), q(p * "ffn_down_shexp.weight"));
            k, scale, offload = layer,
        )
        block.router.M == Int(key("expert_count")) || throw(ArgumentError("block $L has $(block.router.M) experts; expert_count is $(key("expert_count"))"))
        latent_size(block) == Int(key("moe_latent_size")) || throw(ArgumentError("block $L has latents of $(latent_size(block)) values; moe_latent_size is $(key("moe_latent_size"))"))
        block.up_exps.M == eff[L + 1] || throw(ArgumentError(lazy"block $L: ffn_up_exps.weight has $(block.up_exps.M) rows per expert; expert_feed_forward_length is $(eff[L + 1])"))
        return (block, merge(reads, (; moe_read)))
    end

    function layer(L; draft = false)
        p = "blk.$L."
        attn_read = draft ? plain_read(p * "attn_norm.weight") : HCRead(v32(p * "hc_attn_read.weight"), v32(p * "attn_norm.weight"), eps)
        attn_write = draft ? plain_write() : HCWrite(mix(p * "hc_attn_mix.weight", S), v32(p * "hc_attn_write.weight"))
        m = mixer(L, p)
        block, rest = ffn(L, p, draft)
        return (Sublayer(NCBlock(m, block; attn_read, attn_write, rest...), (), nothing, 1.0f0),)
    end
    return (; key, q, v32, S, nall, nl, nextn, eps, layer, used, kv, eff)
end

# The trunk's layers, `layer(L)` for blocks `0:(nl - 1)`, with each routed layer of `offload` (an `(offload, plan)` pair, or
# `nothing`) linked to the next as `link_layers!` does once all of them are added.
function nemochonk_trunk(layer, nl, offload)
    layers = map(layer, 0:(nl - 1))
    isnothing(offload) || link_layers!(first(offload))
    return layers
end

# Prediction makes Nano's decode slower on the R9700, 41–42 tokens/s against 47–51 without: with it, the breaks
# take about 3.5 ms more host time per token.
predicts_experts(::Val{:nemochonk}) = false

function recipe(::Val{:nemochonk}, f::GGUFForge.GGUFFile, to_device)
    (; q, v32, S, nall, nl, eps, layer, used) = nemochonk_parts(f, to_device)
    offload = offload_of(to_device)
    layers = nemochonk_trunk(layer, nl, offload)
    embd = q("token_embd.weight"; products = false)
    out = q("output.weight")
    embd.K == out.K && embd.M == out.M || throw(ArgumentError(lazy"token_embd.weight is $(embd.M) × $(embd.K), output.weight $(out.M) × $(out.K)"))
    head = HCHead(HCRead(v32("hc_head_read.weight"), v32("output_norm.weight"), eps))
    # The next-token-prediction blocks' tensors are left unread.
    unread(name) = name ∉ used && !any(L -> startswith(name, "blk.$L."), nl:(nall - 1))
    unknown = sort!(filter(unread, GGUFForge.tensor_names(f)))
    isempty(unknown) || throw(ArgumentError("the file has tensors that the nemochonk recipe does not read: $(join(first(unknown, 8), ", "))$(length(unknown) > 8 ? ", ..." : "")"))
    return Model(
        layers; embed = embd, embed_scale = 1, output = OutputHead(out, head, 0.0f0), eps, ids0 = to_device(Int32[0]), streams = S,
        offload = isnothing(offload) ? nothing : first(offload),
    )
end

# The next-token-prediction head of file `f` (the tensors `blk.<block_count - 1>.*`), after llama.cpp's `build_mtp` in
# `src/models/nemochonk.cpp`. Its block is a layer of one stream with plain reads and writes (`rmsnorm(x) .* norm` and
# `x + u`) run on `eh_proj * [rmsnorm(embed(t)) .* enorm; rmsnorm(h) .* hnorm]`, where `h` is the trunk's output after
# its stream read and `output_norm`; the router of the experts reads `rmsnorm(x) .* ffn_pre_exp_norm` of `x` as it enters
# the block, so the block must have `ffn_pre_exp_norm.weight` (llama.cpp routes on the post-attention norm without it; a file
# without it is an error here). The output head's norm is `nextn.shared_head_norm`. The block is an attention layer with its
# indexer and a latent mixture of experts, else an `ArgumentError`. `token_embd.weight` and `output.weight` are those of
# `target` when the file is `shared` with it, else the file's own.
#
# The head's experts are a layer of `target`'s expert offload (the last one, reserved by `load_model(...; expert_mtp = true)`)
# when `target` has one, else they are on the device.
function draft_recipe(::Val{:nemochonk}, f::GGUFForge.GGUFFile, to_device, target, shared, vocab)
    offload = target isa Model ? target.offload : nothing
    L = Int(qwen35_key(f.metadata, "block_count")) - 1
    plan = isnothing(offload) ? nothing : offload.plan
    isnothing(plan) || L in plan.blocks ||
        throw(ArgumentError("the target's experts are offloaded without a layer for the next-token-prediction block: load it with expert_mtp = true"))
    (; q, v32, nextn, eps, layer, kv, eff) = nemochonk_parts(f, to_device; offload = isnothing(offload) ? nothing : (offload, plan))
    isone(nextn) || throw(ArgumentError(lazy"the file has nextn_predict_layers = $nextn; the draft head needs exactly 1"))
    isone(kv[L + 1]) && eff[L + 1] > 0 && haskey(f.index, "blk.$L.indexer.attn_k.weight") ||
        throw(ArgumentError(lazy"expected a nemochonk MTP attention and MoE layer: block $L has head_count_kv = $(kv[L + 1]), expert_feed_forward_length = $(eff[L + 1])"))
    p = "blk.$L."
    out = if !shared && haskey(f.index, "output.weight")
        isnothing(vocab) ? q("output.weight") : output_rows(f, "output.weight", vocab, to_device)
    else
        w = from_target(target, :output).w
        isnothing(vocab) ? w : output_rows(w, vocab, to_device)
    end
    embd = !shared && haskey(f.index, "token_embd.weight") ? q("token_embd.weight"; products = false) : on_device(from_target(target, :embed), to_device)
    norm = HCHead(HCRead(to_device(ones(Float32, 1)), v32(p * "nextn.shared_head_norm.weight"), eps))
    head = Model([layer(L; draft = true)]; embed = embd, embed_scale = 1, output = OutputHead(out, norm, 0.0f0), eps, ids0 = to_device(Int32[0]), streams = 1)
    ids = isnothing(vocab) ? nothing : to_device(vocab)
    return DraftHead(head, v32(p * "nextn.enorm.weight"), v32(p * "nextn.hnorm.weight"), q(p * "nextn.eh_proj.weight"), ids)
end

store_serves_head(::Val{:nemochonk}) = true

function mtp_device_bytes(::Val{:nemochonk}, f::GGUFForge.GGUFFile, backend; nmax, nctx, chunk, cache_k, cache_v, npred, vocab)
    md = f.metadata
    nall = Int(qwen35_key(md, "block_count"))
    nl = nall - Int(qwen35_key(md, "nextn_predict_layers", 0))
    kv = nemochonk_per_layer(md, "attention.head_count_kv", nall)
    n = Int(qwen35_key(md, "embedding_length"))
    out_M = tensor_layout(f, "output.weight")[5]
    # The head's block, without the experts the store holds; its embedding and output are the trunk's. Its reads and
    # writes add the stream weight (one value) of four reads, the mix and weight (one value each) of two writes and the
    # model its `ids0`.
    own = "blk.$(nall - 1)."
    weights = sum(t -> startswith(t.name, own) && !contains(t.name, "_exps.weight") ? length(GGUFForge.raw_tensor_bytes(f, t.name)) : 0, f.tensor_infos; init = 0)
    weights += 4 * sizeof(Float32) + 2 * 2 * sizeof(Float32) + sizeof(Int32)
    # With a draft vocabulary the head's output is a copy of its rows of the trunk's, and the ids go to the device.
    vocab_bytes = isnothing(vocab) ? 0 : length(GGUFForge.raw_tensor_bytes(f, "output.weight")) ÷ out_M * length(vocab) + sizeof(Int32) * length(vocab)
    # The trunk's output head reads one stream (`HCHead`), so a hidden state is `embedding_length` values.
    buffers = speculator_buffer_bytes(out_M, n, nmax)
    # A delta net layer is one where `head_count_kv` is 0.
    trail = (nmax + 1) * sizeof(Float32) * sum(hdn_state_lengths(nemochonk_hdn_spec(md))) * count(iszero, view(kv, 1:nl))
    state = nemochonk_draft_state_bytes(f, backend; nctx, chunk, cache_k, cache_v, npred, vocab)
    return (; weights, vocab = vocab_bytes, buffers, trail, state)
end

# The device bytes of the `DraftState` of `f`'s head (`nctx` positions, prompt chunks of `chunk`, caches in `cache_k` and
# `cache_v`) on `backend`, its experts in a store whose layers predict `npred` experts: the arrays `ModelState`,
# `prefill_buffers` and `DraftState` allocate for the head's one attention and latent-MoE block of one stream.
function nemochonk_draft_state_bytes(f::GGUFForge.GGUFFile, backend; nctx, chunk, cache_k, cache_v, npred, vocab)
    md = f.metadata
    key(k) = Int(qwen35_key(md, k))
    L = key("block_count") - 1
    p = "blk.$L."
    w(name) = (l = tensor_layout(f, p * name); (fmt = l[3], K = l[4], M = l[5]))
    n, hd, E, k, d = key("embedding_length"), key("attention.key_length"), key("expert_count"), key("expert_used_count"), key("moe_latent_size")
    sp = AttentionSpec(hd, nemochonk_per_layer(md, "attention.head_count", L + 1)[L + 1], 1, 0, false, 0.0f0; rot = 0, vnorm = false)
    idx = (heads = key("attention.indexer.head_count"), dim = key("attention.indexer.key_length"), top = key("attention.indexer.top_k"))
    F = nemochonk_per_layer(md, "expert_feed_forward_length", L + 1)[L + 1]
    router, ldown, lup, up, down, sup, sdown = w.(["ffn_gate_inp.weight", "ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"])
    vocab_M = isnothing(vocab) ? tensor_layout(f, "output.weight")[5] : length(vocab)
    lengths(tokens) = (indexed_buffers(sp, n, idx, nctx; tokens), latent_moe_buffers(E, n, d, F, k, sup.M, npred; tokens))
    step = foldl(merge_buffers, lengths(1); init = (y = 1, nc_h = n, nc_u = n, nc_shortcut = n))
    pre = foldl(merge_buffers, lengths(chunk); init = (nc_h = n * chunk, nc_u = n * chunk, nc_shortcut = n * chunk))
    named(b) = sum(s -> s isa Integer ? sizeof(Float32) * s : sizeof(s[1]) * s[2], values(b); init = 0)
    caches = kv_array_bytes(backend, cache_k, hd, nctx) + kv_array_bytes(backend, cache_v, hd, nctx) +
        kv_array_bytes(backend, cache_k, idx.dim, nctx)
    model_state = named(step) + sizeof(Float32) * (3n + vocab_M + GREEDY_GROUPS) + sizeof(Int32) * (2 + GREEDY_GROUPS)
    products = ((router, chunk, 2), (ldown, chunk, 1), (lup, chunk, 1), (up, k * chunk, 1), (down, k * chunk, 1), (sup, chunk, 1), (sdown, chunk, 1))
    packed = maximum(((w, cols, parts),) -> matmul_scratch_length(w.fmt, w.K, cols; parts), products)
    prefill = named(pre) + sizeof(Float32) * (3n * chunk + 2chunk) + sizeof(Float16) * packed + sizeof(Int32) * (2chunk + sum(expert_slots_lengths(E, k, chunk)))
    eh = w("nextn.eh_proj.weight")
    own = sizeof(Float32) * 6n * chunk + sizeof(Float16) * matmul_scratch_length(eh.fmt, eh.K, chunk; parts = 1) +
        (isnothing(vocab) ? 0 : sizeof(Float32) * tensor_layout(f, "output.weight")[5])
    return (caches + model_state + prefill + own)::Int
end
draft_experts_in_store(::Val{:nemochonk}, target) = target isa Model && !isnothing(target.offload)

# --- A synthetic model -----------------------------------------------------------------------

# A small model with the real file's layer pattern: the first `min(layers, 2)` layers have a dense FFN, the third none, the
# rest a latent mixture of experts, and every fourth layer from the fourth is attention, the others delta nets. With `mtp`,
# a block after the layers holds the next-token-prediction head's tensors (attention, indexer, experts and `nextn.*`),
# which the recipe does not read. `top` is the indexer's `top_k`. With a `seed`, the weights are random (see
# `randomize_nemochonk!`); else the quantized ones are zeros and the `Float32` ones ones.
function nemochonk_synthetic_gguf(; layers::Integer = 6, experts::Integer = 16, mtp::Bool = false, top::Integer = 16, seed = nothing)
    arch = "nemochonk"
    n, nvocab, S = 256, 512, 3
    nh, hd, ih, idim = 2, 128, 4, 128
    heads, dk, dv, r, kw = 2, 128, 64, NANO_HOUSEHOLDER_COUNT, 4
    dense_ff, latent, eff, k = 512, 256, 256, min(4, experts)
    nl = layers + mtp
    ch = heads * (dk + r * (dk + dv))
    recurrent = [L < layers && L % 4 != 3 for L in 0:(nl - 1)]
    ff = Int32[L < min(layers, 2) ? dense_ff : 0 for L in 0:(nl - 1)]
    exp_ff = Int32[L >= 3 ? eff : 0 for L in 0:(nl - 1)]
    md = Dict{String, Any}(
        "general.architecture" => arch,
        "$arch.embedding_length" => UInt32(n), "$arch.block_count" => UInt32(nl), "$arch.context_length" => UInt32(1 << 20), "$arch.vocab_size" => UInt32(nvocab),
        "$arch.attention.head_count" => UInt32(nh), "$arch.attention.head_count_kv" => Int32[recurrent[L + 1] ? 0 : 1 for L in 0:(nl - 1)],
        "$arch.attention.key_length" => UInt32(hd), "$arch.attention.value_length" => UInt32(hd),
        "$arch.attention.layer_norm_epsilon" => 1.0f-6, "$arch.attention.layer_norm_rms_epsilon" => 1.0f-5,
        "$arch.attention.indexer.head_count" => UInt32(ih), "$arch.attention.indexer.key_length" => UInt32(idim), "$arch.attention.indexer.top_k" => UInt32(top),
        "$arch.rope.freq_base" => 10000.0f0,
        "$arch.ssm.conv_kernel" => UInt32(kw), "$arch.ssm.group_count" => UInt32(heads), "$arch.ssm.inner_size" => UInt32(heads * dv),
        "$arch.ssm.state_size" => UInt32(dk), "$arch.ssm.time_step_rank" => UInt32(heads),
        "$arch.hyper_connection.count" => UInt32(S), "$arch.moe_latent_size" => UInt32(latent),
        "$arch.expert_count" => UInt32(experts), "$arch.expert_used_count" => UInt32(k), "$arch.expert_shared_count" => UInt32(1),
        "$arch.expert_weights_norm" => true, "$arch.expert_weights_scale" => 3.16f0, "$arch.expert_gating_func" => UInt32(2), "$arch.router_bias_space" => "score",
        "$arch.feed_forward_length" => ff, "$arch.expert_feed_forward_length" => exp_ff, "$arch.nextn_predict_layers" => UInt32(mtp),
    )
    ts = Tuple{String, Symbol, Vector{Int}}[]
    t(name, dtype, dims...) = push!(ts, (name, dtype, collect(dims)))
    for L in 0:(nl - 1)
        p = "blk.$L."
        draft = L >= layers
        t(p * "attn_norm.weight", :Float32, n)
        if recurrent[L + 1]
            t(p * "attn_q.weight", :Q4_K, n, heads * dk)
            t(p * "attn_k.weight", :Q5_K, n, r * heads * dk)
            t(p * "attn_v.weight", :Q8_0, n, r * heads * dv)
            t(p * "attn_gate.weight", :Q8_0, n, heads * dv)
            t(p * "attn_output.weight", :Q8_0, heads * dv, n)
            t(p * "ssm_alpha.weight", :Q8_0, n, heads)
            t(p * "ssm_beta.weight", :Q8_0, n, r * heads)
            t(p * "ssm_conv1d.weight", :Float32, kw, ch)
            t(p * "ssm_dt.bias", :Float32, heads)
            t(p * "ssm_a.weight", :Float32, heads)
            t(p * "ssm_norm.weight", :Float32, heads * dv)
        else
            t(p * "attn_q.weight", :Q4_K, n, nh * hd)
            t(p * "attn_k.weight", :Q8_0, n, hd)
            t(p * "attn_v.weight", :Q8_0, n, hd)
            t(p * "attn_output.weight", :Q5_K, nh * hd, n)
            t(p * "indexer.attn_k.weight", :Q8_0, n, idim)
            t(p * "indexer.attn_q_b.weight", :Q8_0, n, ih * idim)
            t(p * "indexer.proj.weight", :Q8_0, n, ih)
            t(p * "indexer.k_norm.weight", :Float32, idim)
            t(p * "indexer.k_norm.bias", :Float32, idim)
            t(p * "indexer.q_norm.weight", :Float32, n)
            t(p * "indexer.q_norm.bias", :Float32, n)
        end
        if !draft
            t(p * "hc_attn_read.weight", :Float32, S)
            t(p * "hc_attn_write.weight", :Float32, S)
            t(p * "hc_attn_mix.weight", :Float16, S, S)
        end
        if ff[L + 1] > 0
            t(p * "ffn_norm.weight", :Float32, n)
            t(p * "ffn_up.weight", :Q4_K, n, dense_ff)
            t(p * "ffn_down.weight", :Q5_K, dense_ff, n)
        elseif exp_ff[L + 1] > 0
            t(p * "ffn_norm.weight", :Float32, n)
            t(p * "ffn_pre_exp_norm.weight", :Float32, n)
            t(p * "ffn_gate_inp.weight", :Float32, n, experts)
            t(p * "exp_probs_b.bias", :Float32, experts)
            t(p * "ffn_latent_down.weight", :Q8_0, n, latent)
            t(p * "ffn_latent_up.weight", :Q8_0, latent, n)
            t(p * "ffn_routed_norm.weight", :Float32, latent)
            t(p * "ffn_up_exps.weight", iseven(L) ? :Q4_K : :Q5_K, latent, eff, experts)
            t(p * "ffn_down_exps.weight", iseven(L) ? :Q6_K : :Q4_K, eff, latent, experts)
            t(p * "ffn_up_shexp.weight", :Q8_0, n, eff)
            t(p * "ffn_down_shexp.weight", :Q8_0, eff, n)
        end
        if !draft && (ff[L + 1] > 0 || exp_ff[L + 1] > 0)
            t(p * "hc_ffn_read.weight", :Float32, S)
            t(p * "hc_ffn_write.weight", :Float32, S)
            t(p * "hc_ffn_mix.weight", :Float16, S, S)
            exp_ff[L + 1] > 0 && t(p * "hc_moe_read.weight", :Float32, S)
        end
        if draft
            t(p * "nextn.eh_proj.weight", :Q8_0, 2n, n)
            t(p * "nextn.enorm.weight", :Float32, n)
            t(p * "nextn.hnorm.weight", :Float32, n)
            t(p * "nextn.shared_head_norm.weight", :Float32, n)
        end
    end
    t("hc_head_read.weight", :Float32, S)
    t("output_norm.weight", :Float32, n)
    t("token_embd.weight", :Q8_0, n, nvocab)
    t("output.weight", :Q6_K, n, nvocab)
    f = synthetic_gguf(md, ts)
    isnothing(seed) || randomize_nemochonk!(f, seed)
    return f
end
@strict_exempt nemochonk_synthetic_gguf reason = "writes test model files"

synthetic_ggufs(::Val{:nemochonk}) = [nemochonk_synthetic_gguf()]

# SplitMix64: a deterministic stream of random numbers for the synthetic weights, without a dependency on `Random`.
mutable struct SynthRNG
    state::UInt64
end

function next_bits!(r::SynthRNG)
    r.state += 0x9e3779b97f4a7c15
    z = r.state
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end
uniform!(r::SynthRNG) = (next_bits!(r) >> 11) * 2.0^-53
normal!(r::SynthRNG) = sqrt(-2 * log(1 - uniform!(r))) * cos(2π * uniform!(r))
function random_bytes!(r::SynthRNG, bytes)
    for i in eachindex(bytes)
        bytes[i] = next_bits!(r) % UInt8
    end
    return bytes
end

# Fills the weights of the synthetic file `f` with random values of a size that keeps a forward pass finite and
# its activations away from zero: a block's scale is set so that a row's product with a unit vector is about one (a
# `K`-quant's levels are centered by their minimum), the norms' weights are near one, the streams' reads sum to about one,
# the delta nets' decay is negative, and the router's logits are of order one.
function randomize_nemochonk!(f::GGUFForge.GGUFFile, seed::Integer)
    rng = SynthRNG(UInt64(seed))
    put16!(bytes, o, v) = (bits = reinterpret(UInt16, Float16(v)); bytes[o + 1] = bits % UInt8; bytes[o + 2] = (bits >> 8) % UInt8)
    function fill_block!(::Q4_0Format, bytes, o)
        random_bytes!(rng, view(bytes, (o + 1):(o + 18)))
        return put16!(bytes, o, 0.01)
    end
    function fill_block!(::Q8_0Format, bytes, o)
        random_bytes!(rng, view(bytes, (o + 1):(o + 34)))
        return put16!(bytes, o, 0.0006)
    end
    function fill_block!(fmt::Union{Q4KFormat, Q5KFormat}, bytes, o)
        levels, m = fmt isa Q4KFormat ? (16, 60) : (32, 62)
        random_bytes!(rng, view(bytes, (o + 1):(o + block_bytes(fmt))))
        put16!(bytes, o, 0.0013)
        put16!(bytes, o + 2, 8 * 0.0013 * (levels - 1) / 2 / m)
        bytes[(o + 5):(o + 8)] .= 8
        bytes[(o + 9):(o + 12)] .= (m & 0x3f) | ((m >> 4) << 6)
        bytes[(o + 13):(o + 16)] .= (8 & 0x0f) | ((m & 0x0f) << 4)
        return nothing
    end
    function fill_block!(::Q6KFormat, bytes, o)
        random_bytes!(rng, view(bytes, (o + 1):(o + 210)))
        bytes[(o + 193):(o + 208)] .= 8
        return put16!(bytes, o + 208, 0.0003)
    end
    function floats(name, len)
        gauss(mean, sd) = [Float32(mean + sd * normal!(rng)) for _ in 1:len]
        endswith(name, "norm.weight") && return gauss(1, 0.2)
        endswith(name, "_read.weight") && return gauss(0.4, 0.1)
        endswith(name, "_write.weight") && return gauss(1, 0.2)
        (endswith(name, "ssm_a.weight") || endswith(name, ".ssm_a")) && return -0.1f0 .- abs.(gauss(0, 1))
        endswith(name, "ssm_conv1d.weight") && return gauss(0, 0.5)
        endswith(name, "ffn_gate_inp.weight") && return gauss(0, 0.06)
        endswith(name, "exp_probs_b.bias") && return gauss(0, 0.05)
        endswith(name, "norm.bias") && return gauss(0, 0.2)
        return gauss(0, 1)
    end
    for info in f.tensor_infos
        meta = GGUFForge.tensor_meta(f, info.name)
        fmt = quant_format(meta.dtype)
        bytes = GGUFForge.raw_tensor_bytes(f, info.name)
        if fmt isa F32Format
            copyto!(reinterpret(Float32, bytes), floats(info.name, prod(info.dims)))
        elseif fmt isa BF16Format
            # The `Float32` values rounded to the nearest BF16, ties to even.
            bits = map(reinterpret(UInt32, floats(info.name, prod(info.dims)))) do b
                return UInt16((b + 0x00007fff + ((b >> 16) & 0x00000001)) >> 16)
            end
            copyto!(reinterpret(UInt16, bytes), bits)
        elseif fmt isa F16Format
            S = isqrt(prod(info.dims))
            mix = [Float16((i == j ? 0.9 : 0.0) + 0.1 * normal!(rng)) for i in 1:S, j in 1:S]
            copyto!(reinterpret(Float16, bytes), vec(mix))
        else
            bb = block_bytes(fmt)
            foreach(b -> fill_block!(fmt, bytes, b * bb), 0:(length(bytes) ÷ bb - 1))
        end
    end
    return f
end
@strict_exempt randomize_nemochonk! reason = "fills test model files"

# Writes `f` (as `synthetic_gguf` builds it) to `path` as a GGUF file.
function write_synthetic_gguf(path::AbstractString, f::GGUFForge.GGUFFile)
    open(path, "w") do io
        write(io, UInt8('G'), UInt8('G'), UInt8('U'), UInt8('F'))
        write(io, htol(UInt32(3)), htol(UInt64(length(f.tensor_infos))), htol(UInt64(length(f.metadata))))
        for (k, v) in f.metadata
            GGUFForge._write_kv(io, k, v)
        end
        for info in f.tensor_infos
            GGUFForge._write_string(io, info.name)
            write(io, htol(UInt32(length(info.dims))))
            foreach(d -> write(io, htol(UInt64(d))), info.dims)
            write(io, htol(UInt32(info.ggml_type)), htol(UInt64(info.offset)))
        end
        pad = mod(-position(io), Int(f.alignment))
        write(io, zeros(UInt8, pad))
        write(io, f.data)
    end
    return path
end
@strict_exempt write_synthetic_gguf reason = "writes test model files"

"""
    nemochonk_synthetic(; layers = 6, experts = 16, mtp = false, top = 16, seed = nothing) -> String

The path of a synthetic nemochonk GGUF file in a new temporary directory (see `nemochonk_synthetic_gguf`).
"""
function nemochonk_synthetic(; kwargs...)
    path = joinpath(mktempdir(), "nemochonk-synthetic.gguf")
    return write_synthetic_gguf(path, nemochonk_synthetic_gguf(; kwargs...))
end
@strict_exempt nemochonk_synthetic reason = "writes test model files"
