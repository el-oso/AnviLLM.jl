# A Float64 reference for the qwen35 forward pass (Qwen3.8-27B), on the CPU: llama.cpp's
# `src/models/qwen35.cpp` (gated delta-net and gated attention mixers, SiLU feed-forward,
# pre-norms only) in Float64 throughout, every weight dequantized by ggml's own C code
# (libggml-base). A sequence goes through one layer at a time, all positions together; the
# delta-net recurrence and the causal convolution run position by position.
#
#   julia -t 10 --project=bench bench/remeasure/qwen35_f64_reference.jl
#
# It computes:
#  - greedy decoding of the test prompt (test/data/qwen35_27b_ref.txt): the reference's top
#    two tokens at each step along AnviLLM's 32 greedy tokens and along llama.cpp's;
#  - the perplexity of DESIGN.md by llama-perplexity's protocol (chunks of 1024 tokens; this
#    model adds no BOS, so the chunks are used as they are; the second half of each chunk
#    scored), next to AnviLLM's. The text is DESIGN.md as it stands, so editing it changes
#    the chunks and the numbers.
# and writes test/data/qwen35_27b_f64_ref.txt.
using AnviLLM, GGUFForge, AMDGPU, LinearAlgebra, Libdl, Printf, Statistics

const MODEL_FILE = "ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf"
const MODEL = joinpath("/home/el_oso/Documents/claude/ornith15/models", MODEL_FILE)
const LIBGGML_BASE = "/home/el_oso/Documents/claude/llama.cpp/build/bin/libggml-base.so"
const ROOT = joinpath(@__DIR__, "..", "..")

BLAS.set_num_threads(Threads.nthreads())

# --- Weights -----------------------------------------------------------------------------

const DEQUANT = Dict(
    GGUFForge.GGML_TYPE_Q4_0 => :dequantize_row_q4_0, GGUFForge.GGML_TYPE_Q8_0 => :dequantize_row_q8_0,
    GGUFForge.GGML_TYPE_Q4_K => :dequantize_row_q4_K, GGUFForge.GGML_TYPE_Q5_K => :dequantize_row_q5_K,
    GGUFForge.GGML_TYPE_Q6_K => :dequantize_row_q6_K,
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

rmsnorm(x, w, eps) = x ./ sqrt.(mean(abs2, x; dims = 1) .+ eps) .* w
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
    nh = Int(md["qwen35.attention.head_count"])
    nkv = Int(md["qwen35.attention.head_count_kv"])
    hd = Int(md["qwen35.attention.key_length"])
    rot = Int(md["qwen35.rope.dimension_count"])
    base = Float64(md["qwen35.rope.freq_base"])
    QF = weight(f, p * "attn_q.weight")' * H              # per head: queries, then gate
    K = weight(f, p * "attn_k.weight")' * H
    V = weight(f, p * "attn_v.weight")' * H
    qn, kn = vec64(f, p * "attn_q_norm.weight"), vec64(f, p * "attn_k_norm.weight")
    N = size(H, 2)
    O = zeros(hd * nh, N)
    for t in 1:N
        for h in 0:(nkv - 1)
            k = view(K, (h * hd + 1):((h + 1) * hd), t)
            k .= rope!(k ./ sqrt(mean(abs2, k) + eps) .* kn, rot, base, t - 1)
        end
    end
    for h in 0:(nh - 1)
        kv = h ÷ (nh ÷ nkv)
        Kh = view(K, (kv * hd + 1):((kv + 1) * hd), :)
        Vh = view(V, (kv * hd + 1):((kv + 1) * hd), :)
        for t in 1:N
            q = QF[(h * 2hd + 1):(h * 2hd + hd), t]
            q = rope!(q ./ sqrt(mean(abs2, q) + eps) .* qn, rot, base, t - 1)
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
    nk = Int(md["qwen35.ssm.group_count"])
    nv = Int(md["qwen35.ssm.time_step_rank"])
    dk = Int(md["qwen35.ssm.state_size"])
    dv = Int(md["qwen35.ssm.inner_size"]) ÷ nv
    kw = Int(md["qwen35.ssm.conv_kernel"])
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
            O[(h * dv + 1):((h + 1) * dv), t] = o ./ sqrt(mean(abs2, o) + eps) .* nw .* silu.(z)
        end
    end
    return weight(f, p * "ssm_out.weight")' * O
end

"""
    reference_forward(f, ids; targets = nothing) -> (top2, target_logprob)

The Float64 forward pass of tokens `ids` (positions 0, 1, ...). Returns, per position, the
two best next tokens `((id1, logit1), (id2, logit2))` (ids 0-based) and, when `targets` is
given, the log-probability of each target.
"""
function reference_forward(f, ids; targets = nothing)
    md = f.metadata
    eps = Float64(md["qwen35.attention.layer_norm_rms_epsilon"])
    recurrent = md["qwen35.attention.recurrent_layers"]
    nlayers = Int(md["qwen35.block_count"]) - Int(get(md, "qwen35.nextn_predict_layers", 0))
    X = weight_rows(f, "token_embd.weight", Int.(ids))
    for L in 0:(nlayers - 1)
        p = "blk.$L."
        H = rmsnorm(X, vec64(f, p * "attn_norm.weight"), eps)
        X .+= recurrent[L + 1] ? delta_net(f, p, H, md, eps) : gated_attention(f, p, H, md, eps)
        H = rmsnorm(X, vec64(f, p * "post_attention_norm.weight"), eps)
        G = silu.(weight(f, p * "ffn_gate.weight")' * H) .* (weight(f, p * "ffn_up.weight")' * H)
        X .+= weight(f, p * "ffn_down.weight")' * G
        @printf("  layer %2d done\n", L); flush(stdout)
    end
    H = rmsnorm(X, vec64(f, "output_norm.weight"), eps)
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

# --- AnviLLM on the GPU, for comparison ------------------------------------------------------

function anvillm_greedy(m, st, prompt, n)
    for (t, id) in enumerate(prompt)
        forward!(st, m, id, t - 1)
    end
    gen = Int[]
    for i in 1:n
        push!(gen, argmax(Array(st.logits)) - 1)
        i < n && forward!(st, m, gen[end], length(prompt) + i - 1)
    end
    return gen
end

logsumexp(x) = (m = maximum(x); m + log(sum(v -> exp(Float64(v) - m), x)))

function anvillm_logprobs(m, st, toks)
    lp = zeros(length(toks) - 1)
    for p in 0:(length(toks) - 2)
        l = Array(forward!(st, m, toks[p + 1], p))
        lp[p + 1] = l[toks[p + 2] + 1] - logsumexp(l)
    end
    return lp
end

# --- Run ----------------------------------------------------------------------------------

f = read_gguf(MODEL)
tok = GGUFTokenizer(f)
reflines = filter(l -> !startswith(l, "#"), readlines(joinpath(ROOT, "test", "data", "qwen35_27b_ref.txt")))
prompt = parse.(Int, split(reflines[1], ','))
llama_greedy = parse.(Int, split(reflines[2], ','))
NGEN = 32
CHUNK = 1024
design_ids = Int.(tokenize(tok, read(joinpath(ROOT, "DESIGN.md"), String)))
chunks = [design_ids[(k * CHUNK + 1):((k + 1) * CHUNK)] for k in 0:2]

m = load_model(f, ROCArray)
# Separate launches, Float32 cache: the path compared with this reference in DESIGN.md.
st = ModelState(m, ROCArray; nctx = CHUNK, kv_eltype = Float32, persistent = false)
ours_greedy = anvillm_greedy(m, st, prompt, NGEN)
ours_lp = map(chunks) do c
    s = ModelState(m, ROCArray; nctx = CHUNK, kv_eltype = Float32, persistent = false)
    anvillm_logprobs(m, s, c)
end
m = nothing; st = nothing; GC.gc(true)

out = IOBuffer()
println(out, "# Float64 reference (bench/remeasure/qwen35_f64_reference.jl) for $MODEL_FILE.")
println(out, "# Greedy lines: sequence name, then per step `token:ref_top1:ref_logit1:ref_top2:ref_logit2` along that sequence.")
println(out, "# Perplexity lines: chunk count, then the reference's and AnviLLM's running perplexity (llama-perplexity's protocol).")
for (name, seq) in (("anvillm", ours_greedy), ("llamacpp", llama_greedy[1:NGEN]))
    println("greedy pass along $name"); flush(stdout)
    best, _ = reference_forward(f, vcat(prompt, seq[1:(end - 1)]))
    steps = best[length(prompt):end]
    print(out, "greedy ", name)
    for (s, ((i1, v1), (i2, v2))) in zip(seq, steps)
        @printf(out, " %d:%d:%.6f:%d:%.6f", s, i1, v1, i2, v2)
    end
    println(out)
end
nll_ref = Float64[]
nll_ours = Float64[]
for (k, c) in enumerate(chunks)
    println("perplexity chunk $k"); flush(stdout)
    _, lp = reference_forward(f, c[1:(end - 1)]; targets = c[2:end])
    append!(nll_ref, -lp[(CHUNK ÷ 2 + 1):end])
    append!(nll_ours, -ours_lp[k][(CHUNK ÷ 2 + 1):end])
    @printf(out, "perplexity %d %.4f %.4f\n", k, exp(mean(nll_ref)), exp(mean(nll_ours)))
end
@printf(
    out, "# |Δ log p(next)| AnviLLM vs reference over the scored positions: median %.3e, max %.3e\n",
    median(abs.(nll_ref .- nll_ours)), maximum(abs.(nll_ref .- nll_ours))
)
scored = [(k, p) for k in eachindex(chunks) for p in (CHUNK ÷ 2):(CHUNK - 2)]
far = findall(>(0.01), abs.(nll_ref .- nll_ours))
println(out, "# |Δ log p| > 0.01 at: ", join(("$(scored[i][1]):$(scored[i][2]):$(round(nll_ours[i] - nll_ref[i], sigdigits = 3))" for i in far), " "))
s = String(take!(out))
print(s)
write(joinpath(ROOT, "test", "data", "qwen35_27b_f64_ref.txt"), s)
