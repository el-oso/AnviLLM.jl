# The Float64 gemma4 forward pass on the CPU: the layer of llama.cpp's `src/models/gemma4.cpp`
# (dense or with experts) in Float64 throughout, rotation angles included, every weight
# dequantized by ggml's own C code (libggml-base, f64_weights.jl) rather than by AnviLLM. A
# sequence goes through one layer at a time, all positions together, so each weight is
# dequantized once per sequence. Included by gemma4_f64_reference.jl and bench/cuda/agree.jl.
using AnviLLM, GGUFForge, LinearAlgebra, Libdl, Printf, Statistics

include("f64_weights.jl")

vec64(f, name) = Float64.(vec(collect(GGUFForge.tensor_data(f, name))))

# --- Layer math --------------------------------------------------------------------------

rmsnorm(x, w, eps) = x ./ sqrt.(mean(abs2, x; dims = 1) .+ eps) .* w
gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2 / π) * x * (1 + 0.044715 * x^2)))

# Per-head RMS norm (times `w`, if given) of the `hd`-row heads of `x` (columns are
# positions 0, 1, ...), then NEOX rotation when `base` is given.
function heads!(x, hd, w, eps; base = nothing, factors = nothing)
    half = hd ÷ 2
    for t in axes(x, 2), h0 in 0:hd:(size(x, 1) - 1)
        v = view(x, (h0 + 1):(h0 + hd), t)
        v ./= sqrt(mean(abs2, v) + eps)
        isnothing(w) || (v .*= w)
        isnothing(base) && continue
        for i in 0:(half - 1)
            θ = (t - 1) * base^(-2i / hd) / (isnothing(factors) ? 1.0 : factors[i + 1])
            s, c = sincos(θ)
            a, b = v[i + 1], v[i + half + 1]
            v[i + 1] = a * c - b * s
            v[i + half + 1] = a * s + b * c
        end
    end
    return x
end

# Causal attention, query head h reading key/value head h ÷ (nh ÷ nkv); with `window`,
# position t sees positions max(0, t - window + 1):t.
function attend(Q, K, V, hd, nh, nkv, window)
    N = size(Q, 2)
    O = zeros(hd * nh, N)
    for h in 0:(nh - 1)
        kv = h ÷ (nh ÷ nkv)
        Qh = view(Q, (h * hd + 1):((h + 1) * hd), :)
        Kh = view(K, (kv * hd + 1):((kv + 1) * hd), :)
        Vh = view(V, (kv * hd + 1):((kv + 1) * hd), :)
        S = Kh' * Qh                               # S[s, t]: key s against query t
        for t in 1:N, s in 1:N
            lo = isnothing(window) ? 1 : max(1, t - window + 1)
            (s > t || s < lo) && (S[s, t] = -Inf)
        end
        S .= exp.(S .- maximum(S; dims = 1))
        S ./= sum(S; dims = 1)
        O[(h * hd + 1):((h + 1) * hd), :] = Vh * S
    end
    return O
end

# The mixture-of-experts branch of layer prefix `p` on the residual `X` (columns are
# positions), as llama.cpp's `build_moe_ffn` for gemma4: the router reads
# rmsnorm(X) / sqrt(n) .* ffn_gate_inp.scale; the top `expert_used_count` experts by
# logit, weighted by their softmax renormalized over those; expert e gives
# ffn_down_exps.scale[e] * down_e(gelu(g) .* u) with [g; u] = gate_up_e (rmsnorm(X) .* pre_ffw_norm_2).
# Each selected expert is dequantized once and applied to all positions that chose it.
function experts(f, p, X, n, eps)
    md = f.metadata
    k = Int(md["gemma4.expert_used_count"])
    F = Int(md["gemma4.expert_feed_forward_length"])
    R = rmsnorm(X, 1.0, eps)
    Hx = R .* vec64(f, p * "pre_ffw_norm_2.weight")
    logits = weight(f, p * "ffn_gate_inp.weight")' * (R ./ sqrt(n) .* vec64(f, p * "ffn_gate_inp.scale"))
    escale = vec64(f, p * "ffn_down_exps.scale")
    chosen = Dict{Int, Vector{Tuple{Int, Float64}}}()     # expert => (position, weight)
    for t in axes(logits, 2)
        col = view(logits, :, t)
        sel = partialsortperm(col, 1:k; rev = true)
        w = exp.(col[sel] .- maximum(col))
        w ./= sum(w)
        for (e, we) in zip(sel .- 1, w)
            push!(get!(chosen, e, Tuple{Int, Float64}[]), (t, we))
        end
    end
    out = zeros(n, size(X, 2))
    for (e, uses) in chosen
        Wgu = weight_rows(f, p * "ffn_gate_up_exps.weight", (e * 2F):(e * 2F + 2F - 1))
        Wd = weight_rows(f, p * "ffn_down_exps.weight", (e * n):(e * n + n - 1))
        ts = first.(uses)
        GU = Wgu' * Hx[:, ts]
        Y = Wd' * (gelu_tanh.(GU[1:F, :]) .* GU[(F + 1):2F, :])
        for (j, (t, we)) in pairs(uses)
            out[:, t] .+= (escale[e + 1] * we) .* view(Y, :, j)
        end
    end
    return out
end

"""
    reference_hidden(f, ids; verbose = true) -> Matrix{Float64}

The Float64 output of the final norm, one column per token of `ids` (positions 0, 1, ...):
the input of the output head.
"""
function reference_hidden(f, ids; verbose = true)
    md = f.metadata
    n = Int(md["gemma4.embedding_length"])
    nh = Int(md["gemma4.attention.head_count"])
    eps = Float64(md["gemma4.attention.layer_norm_rms_epsilon"])
    window = Int(md["gemma4.attention.sliding_window"])
    swa = md["gemma4.attention.sliding_window_pattern"]
    rope_freqs = vec64(f, "rope_freqs.weight")
    X = weight_rows(f, "token_embd.weight", Int.(ids)) .* sqrt(n)
    for L in 0:(Int(md["gemma4.block_count"]) - 1)
        p = "blk.$L."
        sliding = swa[L + 1]
        hd = Int(sliding ? md["gemma4.attention.key_length_swa"] : md["gemma4.attention.key_length"])
        nkv = Int(md["gemma4.attention.head_count_kv"][L + 1])
        base = Float64(sliding ? md["gemma4.rope.freq_base_swa"] : md["gemma4.rope.freq_base"])
        factors = sliding ? nothing : rope_freqs
        H = rmsnorm(X, vec64(f, p * "attn_norm.weight"), eps)
        Q = weight(f, p * "attn_q.weight")' * H
        Kraw = weight(f, p * "attn_k.weight")' * H
        V = haskey(f.index, p * "attn_v.weight") ? weight(f, p * "attn_v.weight")' * H : copy(Kraw)
        heads!(Q, hd, vec64(f, p * "attn_q_norm.weight"), eps; base, factors)
        heads!(Kraw, hd, vec64(f, p * "attn_k_norm.weight"), eps; base, factors)
        heads!(V, hd, nothing, eps)
        O = attend(Q, Kraw, V, hd, nh, nkv, sliding ? window : nothing)
        A = weight(f, p * "attn_output.weight")' * O
        X .+= rmsnorm(A, vec64(f, p * "post_attention_norm.weight"), eps)
        H = rmsnorm(X, vec64(f, p * "ffn_norm.weight"), eps)
        G = gelu_tanh.(weight(f, p * "ffn_gate.weight")' * H) .* (weight(f, p * "ffn_up.weight")' * H)
        D = weight(f, p * "ffn_down.weight")' * G
        if haskey(f.index, p * "ffn_gate_inp.weight")
            D = rmsnorm(D, vec64(f, p * "post_ffw_norm_1.weight"), eps) .+
                rmsnorm(experts(f, p, X, n, eps), vec64(f, p * "post_ffw_norm_2.weight"), eps)
        end
        X .+= rmsnorm(D, vec64(f, p * "post_ffw_norm.weight"), eps)
        X .*= only(vec64(f, p * "layer_output_scale.weight"))
        verbose && (@printf("  layer %2d done\n", L); flush(stdout))
    end
    return rmsnorm(X, vec64(f, "output_norm.weight"), eps)
end

"""
    reference_forward(f, ids; targets = nothing) -> (top2, target_logprob)

The Float64 forward pass of tokens `ids` (positions 0, 1, ...). Returns, per position, the
two best next tokens `((id1, logit1), (id2, logit2))` (ids 0-based, soft-capped logits) and,
when `targets` (the next token at each position) is given, its log-probability.
"""
function reference_forward(f, ids; targets = nothing)
    H = reference_hidden(f, ids)
    softcap = Float64(f.metadata["gemma4.final_logit_softcapping"])
    N = size(H, 2)
    vocab = f.tensor_infos[f.index["token_embd.weight"]].dims[2]
    best = [((-1, -Inf), (-1, -Inf)) for _ in 1:N]
    lse_m = fill(-Inf, N)
    lse_s = zeros(N)
    tl = fill(NaN, N)
    for r0 in 0:8192:(vocab - 1)
        rows = r0:min(r0 + 8191, vocab - 1)
        Lb = softcap .* tanh.((weight_rows(f, "token_embd.weight", rows)' * H) ./ softcap)
        for t in 1:N
            col = view(Lb, :, t)
            m = maximum(col)
            if m > lse_m[t]
                lse_s[t] = lse_s[t] * exp(lse_m[t] - m)
                lse_m[t] = m
            end
            lse_s[t] += sum(v -> exp(v - lse_m[t]), col)
            for (j, v) in pairs(col)
                id = rows[j]
                (b1, b2) = best[t]
                if v > b1[2]
                    best[t] = ((id, v), b1)
                elseif v > b2[2]
                    best[t] = (b1, (id, v))
                end
            end
            if !isnothing(targets) && targets[t] in rows
                tl[t] = col[targets[t] - r0 + 1]
            end
        end
    end
    return best, tl .- (lse_m .+ log.(lse_s))
end
