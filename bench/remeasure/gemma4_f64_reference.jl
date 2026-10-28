# A Float64 reference for the gemma-4 forward pass, on the CPU: the layer of
# llama.cpp's `src/models/gemma4.cpp` (dense or with experts) in Float64 throughout, rotation
# angles included, with every weight dequantized by ggml's own C code (libggml-base) rather
# than by AnviLLM. A sequence goes through one layer at a time, all positions together, so
# each weight is dequantized once per sequence.
#
#   julia -t 10 --project=bench bench/remeasure/gemma4_f64_reference.jl [31b|26b]
#
# It computes, for gemma-4-31B-it-qat-UD-Q4_K_XL.gguf (`31b`, the default) or
# gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf (`26b`):
#  - greedy decoding of bench/remeasure/layer_prompt.txt: the reference's top two tokens at
#    each step along AnviLLM's 32 greedy tokens and along llama.cpp's
#    (test/data/gemma4_<tag>_ref.txt), so the first step where either leaves the exact greedy
#    path is known, with the margin there;
#  - the perplexity of DESIGN.md by llama-perplexity's protocol (chunks of 1024 tokens, the
#    first replaced by BOS, the second half of each chunk scored), next to AnviLLM's. The
#    text is DESIGN.md as it stands, so editing it changes the chunks and the numbers.
# and writes test/data/gemma4_<tag>_f64_ref.txt.
using AnviLLM, GGUFForge, AMDGPU, LinearAlgebra, Libdl, Printf, Statistics

const TAG = get(ARGS, 1, "31b")
const MODEL_FILE = Dict("31b" => "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf", "26b" => "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")[TAG]
const MODEL = joinpath("/home/el_oso/Documents/claude/ornith15/models", MODEL_FILE)
const LIBGGML_BASE = "/home/el_oso/Documents/claude/llama.cpp/build/bin/libggml-base.so"
const ROOT = joinpath(@__DIR__, "..", "..")

BLAS.set_num_threads(Threads.nthreads())

# --- Weights -----------------------------------------------------------------------------

# Rows `rows` (0-based) of the 2-D tensor `name` as the columns of a Float64 matrix
# (`K × length(rows)`), dequantized by ggml.
function weight_rows(f, name, rows)
    info = f.tensor_infos[f.index[name]]
    K = info.dims[1]
    raw = GGUFForge.raw_tensor_bytes(f, name)
    out = Matrix{Float64}(undef, K, length(rows))
    if info.ggml_type == GGUFForge.GGML_TYPE_F32
        w = reinterpret(Float32, raw)
        for (j, r) in pairs(rows)
            out[:, j] .= w[(r * K + 1):((r + 1) * K)]
        end
        return out
    end
    info.ggml_type == GGUFForge.GGML_TYPE_Q4_0 || error("no dequantizer for $(info.ggml_type)")
    rowbytes = K ÷ 32 * 18
    dq = Libdl.dlsym(Libdl.dlopen(LIBGGML_BASE), :dequantize_row_q4_0)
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
    reference_forward(f, ids; targets = nothing) -> (top2, target_logprob)

The Float64 forward pass of tokens `ids` (positions 0, 1, ...). Returns, per position, the
two best next tokens `((id1, logit1), (id2, logit2))` (ids 0-based, soft-capped logits) and,
when `targets` (the next token at each position) is given, its log-probability.
"""
function reference_forward(f, ids; targets = nothing)
    md = f.metadata
    n = Int(md["gemma4.embedding_length"])
    nh = Int(md["gemma4.attention.head_count"])
    eps = Float64(md["gemma4.attention.layer_norm_rms_epsilon"])
    window = Int(md["gemma4.attention.sliding_window"])
    softcap = Float64(md["gemma4.final_logit_softcapping"])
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
        @printf("  layer %2d done\n", L); flush(stdout)
    end
    H = rmsnorm(X, vec64(f, "output_norm.weight"), eps)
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
bos = Int(f.metadata["tokenizer.ggml.bos_token_id"])
reflines = filter(l -> !startswith(l, "#"), readlines(joinpath(ROOT, "test", "data", "gemma4_$(TAG)_ref.txt")))
prompt = parse.(Int, split(reflines[1], ','))
llama_greedy = parse.(Int, split(reflines[2], ','))
NGEN = 32
CHUNK = 1024
design_ids = Int.(tokenize(tok, read(joinpath(ROOT, "DESIGN.md"), String)))
chunks = [
    let c = design_ids[(k * CHUNK + 1):((k + 1) * CHUNK)]
        c[1] = bos; c
    end for k in 0:2
]

m = load_model(f, ROCArray)
# Separate launches: DESIGN.md's comparison with this reference is of that path.
st = ModelState(m, ROCArray; nctx = CHUNK, cache_k = F32Format(), cache_v = F32Format(), persistent = false)
ours_greedy = anvillm_greedy(m, st, prompt, NGEN)
ours_lp = [anvillm_logprobs(m, st, c) for c in chunks]
m = nothing; st = nothing; GC.gc(true)

out = IOBuffer()
println(out, "# Float64 reference (bench/remeasure/gemma4_f64_reference.jl) for $MODEL_FILE.")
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
# Scored positions differing by more than 0.01, as chunk:position (0-based in the chunk):Δ.
scored = [(k, p) for k in eachindex(chunks) for p in (CHUNK ÷ 2):(CHUNK - 2)]
far = findall(>(0.01), abs.(nll_ref .- nll_ours))
println(out, "# |Δ log p| > 0.01 at: ", join(("$(scored[i][1]):$(scored[i][2]):$(round(nll_ours[i] - nll_ref[i], sigdigits = 3))" for i in far), " "))
s = String(take!(out))
print(s)
write(joinpath(ROOT, "test", "data", "gemma4_$(TAG)_f64_ref.txt"), s)
