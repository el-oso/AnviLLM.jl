# A Float64 host computation of the qwen35 next-token-prediction block (llama.cpp's
# `graph_mtp`) from the weights of file `f`, to check the draft head against.

# The `M × K` weight `w` (rows `rows`, 0-based) dequantized on the device, one row per column.
function host_weight(w::QWeight, rows = 0:(w.M - 1))
    backend = KernelAbstractions.get_backend(w.data)
    out = KernelAbstractions.zeros(backend, Float32, w.K * length(rows))
    ids = copyto!(KernelAbstractions.allocate(backend, Int32, length(rows)), Int32.(rows))
    dequant_rows!(w.fmt, out, w.data, ids, w.K)
    return Float64.(reshape(Array(out), w.K, length(rows)))
end

# The block's normalized output (the input of its output head) for the last of `tokens` at
# positions `0:length(tokens)-1`, given the target's normalized output before each token
# (`hin`, one column per token); `head` is the loaded `DraftHead` of `f`.
function host_draft_hidden(f, head, tokens, hin)
    hm = head.model
    n = hm.nembd
    T = length(tokens)
    rms(x, w) = x ./ sqrt(sum(abs2, x) / length(x) + 1.0e-6) .* w
    g(name) = Float64.(vec(collect(GGUFForge.tensor_data(f, name))))
    p = "blk.$(Int(f.metadata["qwen35.block_count"]) - 1)."
    Weh = host_weight(head.eh)
    E = host_weight(hm.embed, tokens)
    xs = [Weh' * [rms(E[:, t], g(p * "nextn.enorm.weight")); rms(hin[:, t], g(p * "nextn.hnorm.weight"))] for t in 1:T]
    attn, ffn = hm.kinds[1][1][1].block, hm.kinds[1][1][2].block
    hd, nh, nkv, rot = 256, 24, 4, 64
    # attn_q holds, per head, the query then the gate.
    to_device(x) = copyto!(KernelAbstractions.allocate(KernelAbstractions.get_backend(head.eh.data), eltype(x), size(x)), x)
    Wq, Wk, Wv = (host_weight(QWeight(f, p * s * ".weight", to_device)) for s in ("attn_q", "attn_k", "attn_v"))
    Wo = host_weight(attn.wo)
    function rope!(v, pos)
        for h in 0:(length(v) ÷ hd - 1), i in 0:(rot ÷ 2 - 1)
            θ = pos * 1.0e7^(-2i / rot)
            a, b = v[h * hd + i + 1], v[h * hd + i + rot ÷ 2 + 1]
            v[h * hd + i + 1] = a * cos(θ) - b * sin(θ)
            v[h * hd + i + rot ÷ 2 + 1] = a * sin(θ) + b * cos(θ)
        end
        return v
    end
    qs, gates, ks, vs = [], [], [], []
    for t in 1:T
        a = rms(xs[t], g(p * "attn_norm.weight"))
        qf, kf, vf = Wq' * a, Wk' * a, Wv' * a
        qn, kn = g(p * "attn_q_norm.weight"), g(p * "attn_k_norm.weight")
        push!(qs, rope!(vcat((rms(qf[(h * 2hd + 1):(h * 2hd + hd)], qn) for h in 0:(nh - 1))...), t - 1))
        push!(gates, vcat((qf[(h * 2hd + hd + 1):((h + 1) * 2hd)] for h in 0:(nh - 1))...))
        push!(ks, rope!(vcat((rms(kf[(h * hd + 1):((h + 1) * hd)], kn) for h in 0:(nkv - 1))...), t - 1))
        push!(vs, vf)
    end
    o = zeros(nh * hd)
    for h in 0:(nh - 1)
        kv = h ÷ (nh ÷ nkv)
        scores = [sum(qs[T][(h * hd + 1):((h + 1) * hd)] .* ks[s][(kv * hd + 1):((kv + 1) * hd)]) / sqrt(hd) for s in 1:T]
        pr = exp.(scores .- maximum(scores))
        pr ./= sum(pr)
        o[(h * hd + 1):((h + 1) * hd)] = sum(pr[s] .* vs[s][(kv * hd + 1):((kv + 1) * hd)] for s in 1:T)
    end
    o .*= 1 ./ (1 .+ exp.(-gates[T]))
    x = xs[T] + Wo' * o
    b = rms(x, g(p * "post_attention_norm.weight"))
    gt, up = host_weight(ffn.gate)' * b, host_weight(ffn.up)' * b
    x += host_weight(ffn.down)' * ((gt ./ (1 .+ exp.(-gt))) .* up)
    return rms(x, g(p * "nextn.shared_head_norm.weight"))
end
