# The Float64 dory2 forward pass on the CPU: llama.cpp's `src/models/dory2.cpp` at revision 957aeb2e (loop
# conditioning; input, recurrent and output blocks of gated delta product (GDP), attention and ReLU² MLP layers; the
# loop's state update) for any `GGUFForge.GGUFFile`. Every weight is dequantized by ggml's own C code (libggml-base) at
# each use, never kept across layers or loops; positions go through the whole graph `chunk` at a time, as llama.cpp's
# ubatches do, the GDP recurrence and causal convolution position by position. Included by the tests and the benchmark
# scripts.
using AnviLLM, GGUFForge, LinearAlgebra, Libdl

include("f64_weights.jl")

"""
    condition_embedding(ncond, k, i, max_loops, num = Float64) -> Vector

The input of `loop_cond_up` for loop `i` of `k`, llama.cpp's `build_condition(i / k, min(k, max_loops) / max_loops)`,
in ggml's order of operations with every constant made by `num`: `freq` the exponentials of `0:(ncond ÷ 2 - 1)` times
`-log(100) / (ncond ÷ 2)`, and each value's embedding `[cos.(a); sin.(a)]` of `a = freq * (100 value)`.
"""
function condition_embedding(ncond, k, i, max_loops, num = Float64)
    half = ncond ÷ 2
    c0 = -log(num(100)) / num(half)
    freq = [exp(num(j) * c0) for j in 0:(half - 1)]
    embed(v) = (a = [fr * (num(100) * v) for fr in freq]; vcat(cos.(a), sin.(a)))
    return vcat(embed(num(i) / num(k)), embed(num(min(k, max_loops)) / num(max_loops)))
end

sigmoid(x) = 1 / (1 + exp(-x))
silu(x) = x * sigmoid(x)
softplus(x) = x > 20 ? x : log1p(exp(x))
# Sums: of all of `x`, of each column (a vector's whole, shaped as `sum(x; dims = 1)`) and of each row. In Float32 the
# terms are added in order, as in `mul`: Base's `sum` may reassociate in `@simd` lanes, whose width LLVM picks for
# the host.
seqsum(f, x) = sum(f, x)
seqsum(f, x::AbstractArray{Float32}) = foldl((a, v) -> a + f(v), x; init = 0.0f0)
colsums(f, x) = sum(f, x; dims = 1)
function colsums(f, x::AbstractVecOrMat{Float32})
    s = similar(x, Float32, (Base.reduced_index(axes(x, 1)), axes(x)[2:end]...))
    for j in axes(x, 2)
        s[begin, j] = seqsum(f, view(x, :, j))
    end
    return s
end
rowsums(x) = vec(sum(x; dims = 2))
function rowsums(x::AbstractMatrix{Float32})
    s = similar(x, Float32, (axes(x, 1), Base.reduced_index(axes(x, 2))))
    for i in axes(x, 1)
        s[i, begin] = seqsum(identity, view(x, i, :))
    end
    return vec(s)
end
rmsnorm(x, eps) = x ./ sqrt.((colsums(abs2, x) ./ size(x, 1)) .+ eps)

# The file's dory2 shape; head_count_kv and key_length take llama.cpp's defaults. The head counts divide one another
# as llama.cpp's loader requires; the head mappings rely on it.
function dory2_shape(md)
    key(k) = md["dory2." * k]
    nh = Int(key("attention.head_count"))
    n = Int(key("embedding_length"))
    nkv, hv, hk, vd = Int(get(md, "dory2.attention.head_count_kv", nh)), Int(key("ssm.time_step_rank")), Int(key("ssm.group_count")), Int(key("ssm.inner_size"))
    nkv > 0 && iszero(nh % nkv) || throw(ArgumentError("attention.head_count_kv = $nkv does not divide attention.head_count = $nh"))
    hk > 0 && iszero(hv % hk) || throw(ArgumentError("ssm.group_count = $hk does not divide ssm.time_step_rank = $hv"))
    hv > 0 && iszero(vd % hv) || throw(ArgumentError("ssm.time_step_rank = $hv does not divide ssm.inner_size = $vd"))
    return (;
        n, nh, nkv, hd = Int(get(md, "dory2.attention.key_length", n ÷ nh)),
        hv, hk, sk = Int(key("ssm.state_size")),
        vd, m = Int(key("ssm.householder_count")), kw = Int(key("ssm.conv_kernel")),
        ninput = Int(key("input_layer_count")), nrec = Int(key("recurrent_layer_count")), nout = Int(key("output_layer_count")),
        pattern = String(key("layer_pattern")), ncond = Int(key("loop_conditioning.hidden_size")),
        max_loops = Int(key("loop_conditioning.max_loops")), rank = Int(key("loop_adapter_rank")),
        mixing = Bool(key("loop_input_mixing")), eps = key("attention.layer_norm_rms_epsilon"),
    )
end

# Weights in the pass's number type `T`: `name` (inputs × outputs), a vector, and `W' x + b` of `name.weight` and `name.bias`.
# `weight` gives Float64 already; skipping the copy then matters because every chunk dequantizes every weight again.
wt(c, name) = (w = weight(c.f, name); eltype(w) === c.T ? w : c.T.(w))
vt(c, name) = c.T.(reinterpret(Float32, GGUFForge.raw_tensor_bytes(c.f, name)))
# The product `A B`. In Float32 each entry adds its terms in order of the inner index, each term rounded once and
# then added (no `fma`). BLAS's Float32 kernels sum in an order chosen for the CPU, and OpenBLAS's AVX-512 kernel
# makes this pass about twice as accurate as its AVX2 one: the tests take this pass's Float32 error as the scale of a
# device's, so that scale must not depend on the host. With these sums the Float32 pass is the same bit for bit on a
# Zen 3 and a Zen 4 host under Julia 1.13.5; Base's Float32 `exp` and `log1p` use `muladd`, which fuses only on hosts
# with FMA, and they can change between Julia versions. Its error is of the size the AVX2 kernel's was, larger at some
# positions and smaller at others; the tests' factor over it is measured headroom.
mul(A, B) = A * B
function mul(A::AbstractMatrix{Float32}, B::AbstractVecOrMat{Float32})
    axes(A, 2) == axes(B, 1) || throw(DimensionMismatch("mul: A has columns $(axes(A, 2)), B has rows $(axes(B, 1))"))
    C = similar(B, Float32, (axes(A, 1), axes(B)[2:end]...))
    for j in axes(B, 2), i in axes(A, 1)
        acc = 0.0f0
        for k in axes(A, 2)
            acc += A[i, k] * B[k, j]
        end
        C[i, j] = acc
    end
    return C
end
lin(c, name, x) = mul(wt(c, name * ".weight")', x) .+ vt(c, name * ".bias")
normed(c, x, name) = rmsnorm(x, c.T(c.d.eps)) .* vt(c, name)
# A key or value as the cache holds it: rounded to `c.kv` (a Float16 cache), then back to `c.T`.
kv_cell(c, x) = c.kv === c.T ? x : c.T.(c.kv.(x))

# Causal attention without rotation (`build_qkv`, `build_attn` with scale 1/sqrt(hd)) of the positions `pos0 .+ (1:nt)`:
# their keys and values go into the cache columns of those positions first, then each query attends to every cached
# position up to its own. Query head h reads key/value head h ÷ (nh ÷ nkv).
function attention!(cache, c, p, H, pos0, slot)
    (; nh, nkv, hd) = c.d
    Q = mul(wt(c, p * "attn_q.weight")', H)
    cols = pos0 .+ axes(H, 2)
    K, V = mul(wt(c, p * "attn_k.weight")', H), mul(wt(c, p * "attn_v.weight")', H)
    if isnothing(c.cells)
        cache.K[:, cols], cache.V[:, cols] = kv_cell(c, K), kv_cell(c, V)
    else
        e = c.cells[slot]
        e.K64[:, cols], e.V64[:, cols] = K, V
        cache.K[:, cols], cache.V[:, cols] = e.K[:, cols], e.V[:, cols]
    end
    O = zeros(c.T, nh * hd, size(H, 2))
    for t in axes(H, 2), h in 0:(nh - 1)
        r = (h ÷ (nh ÷ nkv)) * hd .+ (1:hd)
        s = mul(view(cache.K, r, 1:(pos0 + t))', Q[h * hd .+ (1:hd), t]) .* (1 / sqrt(c.T(hd)))
        w = exp.(s .- maximum(s))
        O[h * hd .+ (1:hd), t] = mul(view(cache.V, r, 1:(pos0 + t)), w ./ seqsum(identity, w))
    end
    return mul(wt(c, p * "attn_output.weight")', O)
end

# The gated delta product layer (`build_gdp`) of the columns of `H`, one position at a time from the layer's state
# `st` (the last kw - 1 convolution inputs and each value head's sk × sv state). The convolution's channels are
# [v of the m updates | k of the m updates | q]; each position runs the m updates in turn, the decay gate on the first
# only (ggml pads it with zeros), each key and the query L2-normalized per key head and shared by hv ÷ hk value heads
# in a row; the output is the last update's. Then the output times silu(z), the RMS norm of each group of vd ÷ hk
# values, the norm weight and ssm_out.
function gdp!(st, c, p, H)
    (; hv, hk, sk, vd, m, kw) = c.d
    T = c.T
    sv, kd = vd ÷ hv, hk * sk
    X = vcat(mul(wt(c, p * "attn_v.weight")', H), mul(wt(c, p * "attn_k.weight")', H), mul(wt(c, p * "attn_q.weight")', H))
    Z = mul(wt(c, p * "attn_gate.weight")', H)
    A = mul(wt(c, p * "ssm_alpha.weight")', H)
    B = sigmoid.(mul(wt(c, p * "ssm_beta.weight")', H))
    w = reshape(vt(c, p * "ssm_conv1d.weight"), kw, :)
    size(w, 2) == size(X, 1) || error("$(p)ssm_conv1d.weight has $(size(w, 2)) channels; the projections give $(size(X, 1))")
    dt, a = vt(c, p * "ssm_dt.bias"), vt(c, p * "ssm_a")
    l2(x) = x ./ sqrt(seqsum(abs2, x) + T(1.0f-6))
    O = zeros(T, vd, size(H, 2))
    for t in axes(H, 2)
        window = hcat(st.conv, X[:, t])
        x = silu.(rowsums(w' .* window))
        st.conv .= window[:, 2:end]
        q = [l2(x[m * (vd + kd) + g * sk .+ (1:sk)]) for g in 0:(hk - 1)]
        k = [l2(x[m * vd + j * kd + g * sk .+ (1:sk)]) for g in 0:(hk - 1), j in 0:(m - 1)]
        for h in 0:(hv - 1)
            g = h ÷ (hv ÷ hk)
            S = st.S[h + 1]
            for j in 0:(m - 1)
                iszero(j) && (S .*= exp(softplus(A[h + 1, t] + dt[h + 1]) * a[h + 1]))
                kj = k[g + 1, j + 1]
                d = (x[j * vd + h * sv .+ (1:sv)] .- mul(S', kj)) .* B[j * hv + h + 1, t]
                S .+= kj .* d'
            end
            O[h * sv .+ (1:sv), t] = mul(S', q[g + 1]) .* (1 / sqrt(T(sk)))
        end
    end
    O = reshape(rmsnorm(reshape(O .* silu.(Z), vd ÷ hk, :), T(c.d.eps)), vd, :) .* vt(c, p * "ssm_norm.weight")
    return mul(wt(c, p * "ssm_out.weight")', O)
end

# `build_layer`: the pre-norm; with a condition `cond`, its scale (1 + gamma), shift (beta), output gate (1 + gate)
# and low-rank adapter; the mixer of the physical layer `q` ('-' MLP, '*' attention, 'M' GDP); the residual.
function dory2_layer!(c, X, q, il, cond, pos0)
    p = "blk.$q."
    H = normed(c, X, p * "attn_norm.weight")
    gate = nothing
    if !isnothing(cond)
        H = H .* (lin(c, p * "loop_gamma", cond) .+ 1) .+ lin(c, p * "loop_beta", cond)
        gate = lin(c, p * "loop_gate", cond) .+ 1
        if c.d.rank > 0
            ad = mul(wt(c, p * "loop_adapter_down.weight")', H) .* lin(c, p * "loop_adapter_gate", cond)
            H = H .+ mul(wt(c, p * "loop_adapter_up.weight")', ad)
        end
    end
    kind = c.d.pattern[q + 1]
    Y = if kind == '-'
        mul(wt(c, p * "ffn_down.weight")', max.(mul(wt(c, p * "ffn_up.weight")', H), 0) .^ 2)
    elseif kind == '*'
        attention!(c.caches[c.slot[il + 1]], c, p, H, pos0, c.slot[il + 1])
    elseif kind == 'M'
        gdp!(c.gdp[il + 1], c, p, H)
    else
        error("layer pattern character '$kind' of layer $q is not M, * or -")
    end
    isnothing(gate) || (Y = Y .* gate)
    out = X .+ Y
    isnothing(c.taps) || !haskey(c.taps, il) || (c.taps[il][:, pos0 .+ axes(out, 2)] = out)
    return out
end

# The position ranges of `n` positions run `chunk` at a time (an integer), or in chunks of the lengths `chunk` lists in
# order (a vector summing to `n`, as llama.cpp's ubatches when one decode call is followed by others).
function chunk_ranges(chunk::Integer, n)
    chunk >= 1 || throw(ArgumentError("chunk = $chunk must be at least 1"))
    return collect(Iterators.partition(1:n, chunk))
end
function chunk_ranges(chunk::AbstractVector{<:Integer}, n)
    all(>=(1), chunk) && sum(chunk) == n || throw(ArgumentError("chunk lengths $chunk must be positive and sum to the $n positions"))
    return [(e - l + 1):e for (e, l) in zip(cumsum(chunk), chunk)]
end

"""
    reference_hidden(f, ids; loops, kv_mode::Symbol, chunk = length(ids), T = Float64, kv = T, cells = nothing, verbose = true, taps = nothing, states = nothing) -> Matrix{T}

The output of the final norm, one column per token of `ids` (positions 0, 1, ...), of llama.cpp's dory2 graph with
`loops` passes of the recurrent block, every operation in `T` on the CPU. Positions run `chunk` at a time through the
whole graph, as llama.cpp's ubatches: under `kv_mode = :last_loop` the recurrent block's attention layers share one
cache per physical layer, so a chunk's loop-i keys and values replace that chunk's earlier ones before its loop-(i + 1)
attention, and the result depends on `chunk` (`chunk = 1` is token-by-token decoding); under `:per_loop` each virtual
layer has its own cache. The GDP layers keep their state per virtual layer under both. A vector `chunk` gives the chunk
lengths in order (see `chunk_ranges`).

With `taps`, a dictionary whose keys are virtual layer indices (0-based, as llama.cpp's `l_out-<il>`), each key's
value is replaced by that layer's output after its residual, `n × length(ids)`.

With `states`, a dictionary, each GDP virtual layer `il` (0-based) gets the entry `il => (conv, S)`: its state after
the last position, the last kw - 1 convolution inputs (`cd × (kw - 1)`, channels [v | k | q]) and each value head's
`sk × sv` matrix.

With `kv = Float16`, each key and value is rounded to `Float16` where it enters the cache, as a `Float16` cache holds
it.

With `cells`, a dictionary from each attention cache slot (the virtual layer under `:per_loop`) to `(K, V, K64, V64)`,
four `nkv * hd × length(ids)` matrices: the cache holds the columns of `K` and `V` (a device run's stored keys and
values, say) in place of the keys and values the pass computes, which it writes to `K64` and `V64`.

`loops` and `kv_mode` override the file's `dory2.num_loops` and `dory2.recurrent_kv_cache_mode`; with `verbose`, a
line names any that differ.
"""
function reference_hidden(f, ids; loops, kv_mode::Symbol, chunk = length(ids), T = Float64, kv = T, cells = nothing, verbose = true, taps = nothing, states = nothing)
    Base.require_one_based_indexing(ids)
    kv_mode in (:per_loop, :last_loop) || throw(ArgumentError("kv_mode = :$kv_mode: expected :per_loop or :last_loop"))
    loops >= 1 || throw(ArgumentError("loops = $loops must be at least 1"))
    chunks = chunk_ranges(chunk, length(ids))
    d = dory2_shape(f.metadata)
    N = length(ids)
    length(d.pattern) == d.ninput + d.nrec + d.nout || error("the layer pattern has $(length(d.pattern)) characters for $(d.ninput + d.nrec + d.nout) layers")
    rec = d.ninput:(d.ninput + d.nrec - 1)
    physical = vcat(0:(d.ninput - 1), repeat(rec, loops), (d.ninput + d.nrec):(d.ninput + d.nrec + d.nout - 1))
    nvirtual = length(physical)
    isnothing(taps) || all(in(0:(nvirtual - 1)), keys(taps)) || throw(ArgumentError("taps: $(sort!(collect(keys(taps)))) are not all virtual layers 0:$(nvirtual - 1)"))
    isnothing(taps) || foreach(il -> taps[il] = Matrix{T}(undef, d.n, N), collect(keys(taps)))
    file_loops, file_mode = Int(f.metadata["dory2.num_loops"]), Symbol(f.metadata["dory2.recurrent_kv_cache_mode"])
    verbose && (loops, kv_mode) != (file_loops, file_mode) && println("  loops = $loops, kv_mode = :$kv_mode override the file's num_loops = $file_loops, recurrent_kv_cache_mode = $file_mode")
    slot = [kv_mode === :last_loop && d.pattern[q + 1] == '*' && q in rec ? q : il for (il, q) in zip(0:(nvirtual - 1), physical)]
    caches = Dict(s => (K = zeros(T, d.nkv * d.hd, N), V = zeros(T, d.nkv * d.hd, N)) for s in unique(slot))
    cd = d.m * d.vd + (d.m + 1) * d.hk * d.sk
    gdp = [(conv = zeros(T, cd, d.kw - 1), S = [zeros(T, d.sk, d.vd ÷ d.hv) for _ in 1:d.hv]) for _ in physical]
    c = (; f, T, kv, cells, d, slot, caches, gdp, taps)

    conds = map(1:loops) do i
        e = condition_embedding(d.ncond, loops, i, d.max_loops, T)
        lin(c, "loop_cond_down", silu.(lin(c, "loop_cond_up", e)))
    end
    out = Matrix{T}(undef, d.n, N)
    for r in chunks
        pos0 = first(r) - 1
        X = T.(weight_rows(f, "token_embd.weight", Int.(ids[r])))
        il = 0
        for q in 0:(d.ninput - 1)
            X = dory2_layer!(c, X, q, il, nothing, pos0)
            il += 1
        end
        input_h = state = X
        alpha = softplus.(vt(c, "state_alpha.weight"))
        for k in 1:loops
            cond = conds[k]
            loop_input = state .+ input_h
            X = loop_input
            if k > 1
                X = normed(c, X, "loop_entry_norm.weight") .* (lin(c, "loop_entry_gamma", cond) .+ 1) .+ lin(c, "loop_entry_beta", cond)
                d.mixing && (X = X .+ input_h .* lin(c, "loop_input_mix", cond))
            end
            for q in rec
                X = dory2_layer!(c, X, q, il, cond, pos0)
                il += 1
            end
            beta = sigmoid.(lin(c, "state_update", loop_input)) .* alpha
            new_state = state .+ beta .* (X .- state)
            gate = lin(c, "loop_exit_gate", cond) .+ (k == 1 ? 1 : 0)
            state = state .+ (new_state .- state) .* gate
        end
        X = state
        for q in (d.ninput + d.nrec):(d.ninput + d.nrec + d.nout - 1)
            X = dory2_layer!(c, X, q, il, conds[end], pos0)
            il += 1
        end
        out[:, r] = normed(c, X, "output_norm.weight")
        verbose && (println("  positions ", first(r) - 1, ":", last(r) - 1, " done"); flush(stdout))
    end
    if !isnothing(states)
        for (il, q) in zip(0:(nvirtual - 1), physical)
            d.pattern[q + 1] == 'M' && (states[il] = (conv = copy(gdp[il + 1].conv), S = copy.(gdp[il + 1].S)))
        end
    end
    return out
end

"""
    reference_forward(f, ids; loops, kv_mode, chunk = length(ids), targets = nothing) -> (top2, target_logprob)

The Float64 forward pass of tokens `ids` (positions 0, 1, ...; see `reference_hidden`). Returns, per position, the two
best next tokens `((id1, logit1), (id2, logit2))` (ids 0-based) and, when `targets` is given, the log-probability of
each target.
"""
function reference_forward(f, ids; loops, kv_mode, chunk = length(ids), targets = nothing)
    return head_top2(f, reference_hidden(f, ids; loops, kv_mode, chunk); targets)
end
