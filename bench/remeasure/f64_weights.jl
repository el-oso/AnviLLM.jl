# Weights of a `GGUFForge.GGUFFile` as Float64, dequantized by ggml's own C code
# (libggml-base), for the Float64 reference forward passes (qwen35_f64_math.jl, dory2_f64_math.jl,
# gemma4_f64_math.jl), and the output head applied to a final hidden state.
using AnviLLM, GGUFForge, LinearAlgebra, Libdl

const LIBGGML_BASE = AnviLLM.libggml_base()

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

# All logits (index i is token i - 1) of the final hidden state `h`: `output.weight`, or the
# tied `token_embd.weight`, applied 8192 rows at a time; with `softcap`,
# softcap * tanh(logit / softcap).
function head_logits(f, h; softcap = nothing)
    head = haskey(f.index, "output.weight") ? "output.weight" : "token_embd.weight"
    vocab = f.tensor_infos[f.index[head]].dims[2]
    out = Vector{Float64}(undef, vocab)
    for r0 in 0:8192:(vocab - 1)
        rows = r0:min(r0 + 8191, vocab - 1)
        out[rows .+ 1] = weight_rows(f, head, rows)' * h
    end
    isnothing(softcap) || (out .= softcap .* tanh.(out ./ softcap))
    return out
end

"""
    head_top2(f, H; targets = nothing) -> (top2, target_logprob)

For each column of the final hidden states `H`, the two best next tokens `((id1, logit1), (id2, logit2))` (ids
0-based) of the output head (as `head_logits`, 8192 rows at a time) and, when `targets` is given, the log-probability
of each target.
"""
function head_top2(f, H; targets = nothing)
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
