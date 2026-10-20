# The Float64 forward pass of a loaded AnviLLM `Model` on the CPU, read from the model's own
# structure as the recipe built it: the blocks' specs, norm weights, eps values, embedding
# norm, output head and soft cap. It covers the blocks muse-glimmer uses (`Attention` and
# `GLU` with SiLU). Each weight is dequantized from the file bytes the recipe chose for it
# (its rows reordered and tensors stacked as the recipe asked) by ggml's own C code
# (libggml-base); a sequence goes through one layer at a time, all positions together.
# Included by muse_glimmer_f64_reference.jl.
using AnviLLM, GGUFForge, LinearAlgebra, Libdl, Printf

const LIBGGML_BASE = AnviLLM.libggml_base()

const DEQUANT = Dict(
    AnviLLM.Q4_0Format => (:dequantize_row_q4_0, 32, 18), AnviLLM.Q8_0Format => (:dequantize_row_q8_0, 32, 34),
    AnviLLM.Q4KFormat => (:dequantize_row_q4_K, 256, 144), AnviLLM.Q5KFormat => (:dequantize_row_q5_K, 256, 176),
    AnviLLM.Q6KFormat => (:dequantize_row_q6_K, 256, 210),
)

"""
    cpu_model(f) -> (m, pieces)

The model of file `f` as its recipe builds it, with weights that are not filled in: `pieces`
maps each weight's data array to the file bytes the recipe laid end to end for it. Only the
small vectors (norm weights) are read; the weights' arrays are never written, so they take
no memory.
"""
function cpu_model(f)
    l = AnviLLM.WeightLoader(Array; deferred = true)
    m = AnviLLM.recipe(Val(Symbol(f.metadata["general.architecture"])), f, l)
    return m, IdDict{Any, Any}(dst => pieces for (dst, pieces) in l.copies)
end

# Rows `rows` (0-based) of weight `w` as the columns of a Float64 matrix (`w.K × length(rows)`).
function weight_rows(w::QWeight, pieces, rows)
    sym, be, bb = DEQUANT[typeof(w.fmt)]
    rowbytes = w.K ÷ be * bb
    ps = pieces[w.data]
    sum(length, ps) == rowbytes * w.M || error("the pieces of a $(w.M)-row weight hold $(sum(length, ps)) bytes")
    starts = cumsum([0; [length(p) for p in ps]])
    dq = Libdl.dlsym(Libdl.dlopen(LIBGGML_BASE), sym)
    out = Matrix{Float64}(undef, w.K, length(rows))
    Threads.@threads for j in eachindex(rows)
        off = rows[j] * rowbytes
        k = searchsortedlast(starts, off)
        p = ps[k]
        o = off - starts[k]
        bytes = Vector{UInt8}(p[(o + 1):(o + rowbytes)])
        tmp = Vector{Float32}(undef, w.K)
        GC.@preserve bytes tmp ccall(dq, Cvoid, (Ptr{UInt8}, Ptr{Float32}, Int64), bytes, tmp, w.K)
        out[:, j] .= tmp
    end
    return out
end
weight(w::QWeight, pieces) = weight_rows(w, pieces, 0:(w.M - 1))
# The weights of a tuple, their rows one after another.
weight(ws::Tuple, pieces) = reduce(hcat, (weight(w, pieces) for w in ws))

rmsnorm(x, w, eps) = x ./ sqrt.(sum(abs2, x; dims = 1) ./ size(x, 1) .+ eps) .* w
sigmoid(x) = 1 / (1 + exp(-x))
silu(x) = x * sigmoid(x)

# NEOX rotation of the first `rot` values of a head at position `pos`.
function rope!(v, rot, base, pos)
    half = rot ÷ 2
    for i in 0:(half - 1)
        s, c = sincos(pos * Float64(base)^(-2i / rot))
        a, b = v[i + 1], v[i + half + 1]
        v[i + 1] = a * c - b * s
        v[i + half + 1] = a * s + b * c
    end
    return v
end

# Attention over all positions (columns of H), as `Attention`'s docstring and `AttentionSpec`
# describe it.
function block(a::Attention, H, pieces, eps)
    s = AnviLLM.spec(a)
    isnothing(a.factors) || error("rotation factors are not covered")
    hd, nh, nkv = s.hd, s.nh, s.nkv
    Y = weight(a.proj, pieces)' * H
    nq, nk = hd * nh, hd * nkv
    ko = s.gated ? 2nq : nq
    Q = Y[1:nq, :]
    K = Y[(ko + 1):(ko + nk), :]
    V = s.values_are_keys ? copy(K) : Y[(ko + nk + 1):(ko + 2nk), :]
    qn, kn = Float64.(a.q_norm), Float64.(a.k_norm)
    N = size(H, 2)
    for t in 1:N
        for h in 0:(nh - 1)
            q = view(Q, (h * hd + 1):((h + 1) * hd), t)
            q .= rope!(q ./ sqrt(sum(abs2, q) / hd + eps) .* qn, s.rot, s.rope_base, t - 1) .* s.scale
        end
        for h in 0:(nkv - 1)
            k = view(K, (h * hd + 1):((h + 1) * hd), t)
            k .= rope!(k ./ sqrt(sum(abs2, k) / hd + eps) .* kn, s.rot, s.rope_base, t - 1)
            v = view(V, (h * hd + 1):((h + 1) * hd), t)
            s.vnorm && (v ./= sqrt(sum(abs2, v) / hd + eps))
        end
    end
    O = zeros(nq, N)
    for h in 0:(nh - 1)
        kv = h ÷ (nh ÷ nkv)
        Kh = view(K, (kv * hd + 1):((kv + 1) * hd), :)
        Vh = view(V, (kv * hd + 1):((kv + 1) * hd), :)
        for t in 1:N
            lo = iszero(s.window) ? 1 : max(1, t - s.window + 1)
            sc = Kh[:, lo:t]' * Q[(h * hd + 1):((h + 1) * hd), t]
            w = exp.(sc .- maximum(sc))
            O[(h * hd + 1):((h + 1) * hd), t] = Vh[:, lo:t] * (w ./ sum(w))
        end
    end
    s.gated && (O .*= sigmoid.(Y[(nq + 1):(2nq), :]))
    return weight(a.wo, pieces)' * O
end

function block(g::GLU, H, pieces, eps)
    g.act === AnviLLM.silu_glu || error("only SiLU-gated blocks are covered")
    G = weight(g.gate, pieces)' * H
    G .= silu.(G) .* (weight(g.up, pieces)' * H)
    return weight(g.down, pieces)' * G
end

"""
    exact_greedy(m, pieces, prompt, guess) -> (ids, tops)

The `length(guess)` greedy tokens after `prompt` by the Float64 forward pass, and the top
tokens at each step. Each pass runs `prompt` and the current guess together; the guess
becomes that pass's top tokens, which are right up to at least one token further than the
guess was, until a pass returns the guess unchanged.
"""
function exact_greedy(m, pieces, prompt, guess)
    guess = copy(guess)
    while true
        tops, _ = reference_forward(m, pieces, vcat(prompt, guess[1:(end - 1)]))
        steps = tops[length(prompt):end]
        new = [first(first(s)) for s in steps]
        new == guess && return guess, steps
        println("  greedy pass: first change at step ", findfirst(new .!= guess)); flush(stdout)
        guess = new
    end
    return
end

"""
    reference_forward(m, pieces, ids; targets = nothing, top = 5) -> (tops, target_logprob)

The Float64 forward pass of tokens `ids` (positions 0, 1, ...) through model `m` (from
`cpu_model`). Returns, per position, the `top` best next tokens as `(id, logit)` pairs (ids
0-based, logits soft-capped) and, when `targets` (the next token at each position) is
given, its log-probability.
"""
function reference_forward(m, pieces, ids; targets = nothing, top = 5)
    eps = Float64(m.eps)
    X = weight_rows(m.embed, pieces, Int.(ids))
    m.embed_norm && (X = rmsnorm(X, 1.0, eps))
    X .*= m.embed_scale
    for (i, (k, j)) in enumerate(m.order)
        for s in m.kinds[k][j]
            length(s.pre) == 1 || error("one normalized copy per sublayer is covered")
            Y = block(s.block, rmsnorm(X, Float64.(only(s.pre)), eps), pieces, eps)
            post = s.post isa NoNorm ? Y : rmsnorm(Y, Float64.(s.post), Float64(AnviLLM.post_norm_eps(s, m)))
            X .= (X .+ post) .* s.scale
        end
        @printf("  layer %2d done\n", i - 1); flush(stdout)
    end
    H = rmsnorm(X, Float64.(m.output.pre), eps)
    N = size(H, 2)
    w = m.output.w
    c = Float64(m.output.softcap)
    tops = [Tuple{Int, Float64}[] for _ in 1:N]
    lse_m = fill(-Inf, N)
    lse_s = zeros(N)
    tl = fill(NaN, N)
    for r0 in 0:8192:(w.M - 1)
        rows = r0:min(r0 + 8191, w.M - 1)
        Lb = weight_rows(w, pieces, rows)' * H
        iszero(c) || (Lb .= c .* tanh.(Lb ./ c))
        for t in 1:N
            col = view(Lb, :, t)
            mx = maximum(col)
            if mx > lse_m[t]
                lse_s[t] *= exp(lse_m[t] - mx)
                lse_m[t] = mx
            end
            lse_s[t] += sum(v -> exp(v - lse_m[t]), col)
            best = partialsortperm(col, 1:min(top, length(col)); rev = true)
            append!(tops[t], ((rows[b], col[b]) for b in best))
            sort!(tops[t]; by = last, rev = true)
            resize!(tops[t], min(top, length(tops[t])))
            if !isnothing(targets) && targets[t] in rows
                tl[t] = col[targets[t] - r0 + 1]
            end
        end
    end
    return tops, tl .- (lse_m .+ log.(lse_s))
end
