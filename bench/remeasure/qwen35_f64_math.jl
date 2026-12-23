# The Float64 qwen35 and qwen35moe forward pass on the CPU (llama.cpp's `src/models/qwen35.cpp`
# and `qwen35moe.cpp`: gated delta-net and gated attention mixers, SiLU feed-forward or
# experts beside a gated shared expert, pre-norms only) for any
# `GGUFForge.GGUFFile`, read from a file or produced by `load_hf`. Every weight is
# dequantized by ggml's own C code (libggml-base); a sequence goes through one layer at a
# time, all positions together, the delta-net recurrence and the causal convolution position
# by position. Included by qwen35_f64_reference.jl and hf_forward_cmp.jl.
using AnviLLM, GGUFForge, LinearAlgebra, Libdl

const LIBGGML_BASE = AnviLLM.libggml_base()

# --- Weights -----------------------------------------------------------------------------

const DEQUANT = Dict(
    GGUFForge.GGML_TYPE_Q4_0 => :dequantize_row_q4_0, GGUFForge.GGML_TYPE_Q8_0 => :dequantize_row_q8_0,
    GGUFForge.GGML_TYPE_Q4_K => :dequantize_row_q4_K, GGUFForge.GGML_TYPE_Q5_K => :dequantize_row_q5_K,
    GGUFForge.GGML_TYPE_Q6_K => :dequantize_row_q6_K,
    GGUFForge.GGML_TYPE_BF16 => :ggml_bf16_to_fp32_row, GGUFForge.GGML_TYPE_F16 => :ggml_fp16_to_fp32_row,
)

# Rows `rows` (0-based) of tensor `name` as the columns of a Float64 matrix (`K ×
# length(rows)`), dequantized by ggml; F32 tensors are read as they are.
function weight_rows(f, name, rows)
    info = f.tensor_infos[f.index[name]]
    K = info.dims[1]
    raw = GGUFForge.raw_tensor_bytes(f, name)
    out = Matrix{Float64}(undef, K, length(rows))
    t = info.ggml_type
    if t == GGUFForge.GGML_TYPE_F32
        w = reinterpret(Float32, raw)
        for (j, r) in pairs(rows)
            out[:, j] .= w[(r * K + 1):((r + 1) * K)]
        end
        return out
    end
    haskey(DEQUANT, t) || error("no dequantizer for $t ($name)")
    rowbytes = K ÷ GGUFForge._GGML_BLCK_SIZE[t] * GGUFForge._GGML_TYPE_SIZE[t]
    dq = Libdl.dlsym(Libdl.dlopen(LIBGGML_BASE), DEQUANT[t])
    Threads.@threads for j in eachindex(rows)
        r = rows[j]
        bytes = Vector{UInt8}(raw[(r * rowbytes + 1):((r + 1) * rowbytes)])
        tmp = Vector{Float32}(undef, K)
        GC.@preserve bytes tmp ccall(dq, Cvoid, (Ptr{UInt8}, Ptr{Float32}, Int64), bytes, tmp, K)
        out[:, j] .= tmp
    end
    return out
end
weight(f, name) = weight_rows(f, name, 0:(f.tensor_infos[f.index[name]].dims[2] - 1))
# A vector in the file's own order.
vec64(f, name) = Float64.(reinterpret(Float32, GGUFForge.raw_tensor_bytes(f, name)))

# --- Layer math --------------------------------------------------------------------------

# Metadata key `k` of the file's architecture (qwen35 or qwen35moe).
key(md, k, default...) = AnviLLM.qwen35_key(md, k, default...)

rmsnorm(x, w, eps) = x ./ sqrt.((sum(abs2, x; dims = 1) / size(x, 1)) .+ eps) .* w
sigmoid(x) = 1 / (1 + exp(-x))
silu(x) = x * sigmoid(x)
softplus(x) = x > 20 ? x : log1p(exp(x))

# NEOX rotation of the first `rot` values of a head at position `pos`.
function rope!(v, rot, base, pos)
    half = rot ÷ 2
    for i in 0:(half - 1)
        s, c = sincos(pos * base^(-2i / rot))
        a, b = v[i + 1], v[i + half + 1]
        v[i + 1] = a * c - b * s
        v[i + half + 1] = a * s + b * c
    end
    return v
end

# Gated attention over all positions (columns of H): llama.cpp's `build_layer_attn`.
function gated_attention(f, p, H, md, eps)
    nh = Int(key(md, "attention.head_count"))
    nkv = Int(key(md, "attention.head_count_kv"))
    hd = Int(key(md, "attention.key_length"))
    rot = Int(key(md, "rope.dimension_count"))
    base = Float64(key(md, "rope.freq_base"))
    QF = weight(f, p * "attn_q.weight")' * H              # per head: queries, then gate
    K = weight(f, p * "attn_k.weight")' * H
    V = weight(f, p * "attn_v.weight")' * H
    qn, kn = vec64(f, p * "attn_q_norm.weight"), vec64(f, p * "attn_k_norm.weight")
    N = size(H, 2)
    O = zeros(hd * nh, N)
    for t in 1:N
        for h in 0:(nkv - 1)
            k = view(K, (h * hd + 1):((h + 1) * hd), t)
            k .= rope!(k ./ sqrt((sum(abs2, k) / length(k)) + eps) .* kn, rot, base, t - 1)
        end
    end
    for h in 0:(nh - 1)
        kv = h ÷ (nh ÷ nkv)
        Kh = view(K, (kv * hd + 1):((kv + 1) * hd), :)
        Vh = view(V, (kv * hd + 1):((kv + 1) * hd), :)
        for t in 1:N
            q = QF[(h * 2hd + 1):(h * 2hd + hd), t]
            q = rope!(q ./ sqrt((sum(abs2, q) / length(q)) + eps) .* qn, rot, base, t - 1)
            s = (Kh[:, 1:t]' * q) ./ sqrt(hd)
            w = exp.(s .- maximum(s))
            w ./= sum(w)
            g = QF[(h * 2hd + hd + 1):(h * 2hd + 2hd), t]
            O[(h * hd + 1):((h + 1) * hd), t] = (Vh[:, 1:t] * w) .* sigmoid.(g)
        end
    end
    return weight(f, p * "attn_output.weight")' * O
end

# The gated delta-net mixer over all positions: llama.cpp's `build_layer_attn_linear`.
function delta_net(f, p, H, md, eps)
    nk = Int(key(md, "ssm.group_count"))
    nv = Int(key(md, "ssm.time_step_rank"))
    dk = Int(key(md, "ssm.state_size"))
    dv = Int(key(md, "ssm.inner_size")) ÷ nv
    kw = Int(key(md, "ssm.conv_kernel"))
    C = 2nk * dk + nv * dv
    X = weight(f, p * "attn_qkv.weight")' * H
    Z = weight(f, p * "attn_gate.weight")' * H
    B = weight(f, p * "ssm_beta.weight")' * H
    A = weight(f, p * "ssm_alpha.weight")' * H
    w = reshape(vec64(f, p * "ssm_conv1d.weight"), kw, C)
    dt, a, nw = vec64(f, p * "ssm_dt.bias"), vec64(f, p * "ssm_a"), vec64(f, p * "ssm_norm.weight")
    N = size(H, 2)
    S = [zeros(dk, dv) for _ in 1:nv]
    O = zeros(nv * dv, N)
    for t in 1:N
        c = [sum(w[j, ch] * (t - kw + j >= 1 ? X[ch, t - kw + j] : 0.0) for j in 1:kw) for ch in 1:C]
        c = silu.(c)
        q, k, v = c[1:(nk * dk)], c[(nk * dk + 1):(2nk * dk)], c[(2nk * dk + 1):C]
        for g in 0:(nk - 1)
            r = (g * dk + 1):((g + 1) * dk)
            q[r] ./= max(norm(q[r]), eps)
            k[r] ./= max(norm(k[r]), eps)
        end
        for h in 0:(nv - 1)
            kh = h % nk
            kk, qq = k[(kh * dk + 1):((kh + 1) * dk)], q[(kh * dk + 1):((kh + 1) * dk)]
            S[h + 1] .*= exp(softplus(A[h + 1, t] + dt[h + 1]) * a[h + 1])
            d = (v[(h * dv + 1):((h + 1) * dv)] .- S[h + 1]' * kk) .* sigmoid(B[h + 1, t])
            S[h + 1] .+= kk * d'
            o = (S[h + 1]' * qq) ./ sqrt(dk)
            z = Z[(h * dv + 1):((h + 1) * dv), t]
            O[(h * dv + 1):((h + 1) * dv), t] = o ./ sqrt((sum(abs2, o) / length(o)) + eps) .* nw .* silu.(z)
        end
    end
    return weight(f, p * "ssm_out.weight")' * O
end

# The feed-forward block over all positions: SiLU-gated, or (with `ffn_gate_inp`, llama.cpp's
# qwen35moe `build_layer_ffn`) the `expert_used_count` experts with the largest router
# logits, weighted by their softmax renormalized over those, plus the shared expert times
# `sigmoid(ffn_gate_inp_shexp · h)`. Each expert's rows are dequantized once per layer.
function feed_forward(f, p, H, md)
    glu(g, u, d, X) = weight(f, d)' * (silu.(weight(f, g)' * X) .* (weight(f, u)' * X))
    haskey(f.index, p * "ffn_gate_inp.weight") || return glu(p * "ffn_gate.weight", p * "ffn_up.weight", p * "ffn_down.weight", H)
    k = Int(key(md, "expert_used_count"))
    logits = weight(f, p * "ffn_gate_inp.weight")' * H
    N = size(H, 2)
    sel = [partialsortperm(view(logits, :, t), 1:k; rev = true) for t in 1:N]
    rw = map(1:N) do t
        w = exp.(logits[sel[t], t] .- maximum(logits[sel[t], t]))
        w ./ sum(w)
    end
    F = f.tensor_infos[f.index[p * "ffn_gate_exps.weight"]].dims[2]
    n = size(H, 1)
    Y = zeros(n, N)
    for e in sort(unique(reduce(vcat, sel)))
        users = [(t, findfirst(==(e), sel[t])) for t in 1:N if e in sel[t]]
        X = H[:, first.(users)]
        rows = ((e - 1) * F):(e * F - 1)
        A = silu.(weight_rows(f, p * "ffn_gate_exps.weight", rows)' * X) .* (weight_rows(f, p * "ffn_up_exps.weight", rows)' * X)
        D = weight_rows(f, p * "ffn_down_exps.weight", ((e - 1) * n):(e * n - 1))' * A
        for (j, (t, s)) in pairs(users)
            Y[:, t] .+= rw[t][s] .* D[:, j]
        end
    end
    gate = sigmoid.(vec64(f, p * "ffn_gate_inp_shexp.weight")' * H)
    return Y .+ glu(p * "ffn_gate_shexp.weight", p * "ffn_up_shexp.weight", p * "ffn_down_shexp.weight", H) .* gate
end

"""
    reference_hidden(f, ids; verbose = true) -> Matrix{Float64}

The Float64 output of the final norm, one column per token of `ids` (positions 0, 1, ...):
the input of the output head.
"""
function reference_hidden(f, ids; verbose = true)
    md = f.metadata
    eps = Float64(key(md, "attention.layer_norm_rms_epsilon"))
    recurrent = AnviLLM.qwen35_recurrent(md)
    nlayers = Int(key(md, "block_count")) - Int(key(md, "nextn_predict_layers", 0))
    X = weight_rows(f, "token_embd.weight", Int.(ids))
    for L in 0:(nlayers - 1)
        p = "blk.$L."
        H = rmsnorm(X, vec64(f, p * "attn_norm.weight"), eps)
        X .+= recurrent[L + 1] ? delta_net(f, p, H, md, eps) : gated_attention(f, p, H, md, eps)
        H = rmsnorm(X, vec64(f, p * "post_attention_norm.weight"), eps)
        X .+= feed_forward(f, p, H, md)
        verbose && (println("  layer ", lpad(L, 2), " done"); flush(stdout))
    end
    return rmsnorm(X, vec64(f, "output_norm.weight"), eps)
end

"""
    reference_forward(f, ids; targets = nothing) -> (top2, target_logprob)

The Float64 forward pass of tokens `ids` (positions 0, 1, ...). Returns, per position, the
two best next tokens `((id1, logit1), (id2, logit2))` (ids 0-based) and, when `targets` is
given, the log-probability of each target.
"""
function reference_forward(f, ids; targets = nothing)
    H = reference_hidden(f, ids)
    N = size(H, 2)
    head = haskey(f.index, "output.weight") ? "output.weight" : "token_embd.weight"
    vocab = f.tensor_infos[f.index[head]].dims[2]
    best = [((-1, -Inf), (-1, -Inf)) for _ in 1:N]
    lse_m = fill(-Inf, N)
    lse_s = zeros(N)
    tl = fill(NaN, N)
    for r0 in 0:8192:(vocab - 1)
        rows = r0:min(r0 + 8191, vocab - 1)
        Lb = weight_rows(f, head, rows)' * H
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
