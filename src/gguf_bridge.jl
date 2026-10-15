"""
    load_expert_weights(f::GGUFForge.GGUFFile, name::AbstractString) -> (weights, dtype, K, M)

Host-resident weight data for one GGUF tensor (an `ffn_*_exps` expert-gathered tensor, or
an ordinary dense tensor used as the NE=1 case with a single-entry `ids`), read through
`GGUFForge.raw_tensor_bytes` rather than any model-specific extraction step. `weights` is
a plain CPU `Vector` of the tensor's format's `weight_eltype` (see
[`quant_format`](@ref)), copied once out of the file's mmap; the caller moves it onto
whichever `KernelAbstractions` backend it is dispatching to (e.g. `ROCArray(weights)`).
`K` and `M` come from the tensor's own GGUF dims, not a caller-supplied constant; the
expert count is `n_experts(format, weights, K, M)`. Throws `ArgumentError` naming the
tensor when AnviLLM has no kernel for its ggml type.
"""
function load_expert_weights(f::GGUFForge.GGUFFile, name::AbstractString)
    meta = GGUFForge.tensor_meta(f, name)
    K, M = meta.dims[end], meta.dims[end - 1]
    fmt = quant_format(meta.dtype)
    isnothing(fmt) &&
        throw(ArgumentError(lazy"AnviLLM has no kernel for ggml type $(meta.dtype) (tensor $name)"))
    T = weight_eltype(fmt)
    raw = GGUFForge.raw_tensor_bytes(f, name)
    return Vector{T}(reinterpret(T, raw)), meta.dtype, K, M
end

"""
    load_fused_weights(f::GGUFForge.GGUFFile, names) -> (weights, dtype, K, Ms)

The tensors `names`, which must share a ggml type, `K` and expert count, as one weight
matrix of `sum(Ms)` rows per expert: expert `e`'s rows of `names[1]`, then its rows of
`names[2]`, and so on. One matvec with `M = sum(Ms)` computes all of them, launching once
instead of once per tensor; this is for tensors that read the same input (attention q/k/v,
FFN gate/up). Slot `s`'s output of `names[j]` is
`y[s * sum(Ms) + sum(Ms[1:j-1]) .+ (1:Ms[j])]`, equal to that tensor's own matvec. Throws
`ArgumentError` naming the tensors when they differ in type, `K` or expert count.
"""
function load_fused_weights(f::GGUFForge.GGUFFile, names)
    isempty(names) && throw(ArgumentError("no tensors to fuse"))
    parts = [load_expert_weights(f, n) for n in names]
    w1, dt, K, M1 = first(parts)
    fmt = quant_format(dt)
    ne = n_experts(fmt, w1, K, M1)
    for (n, (w, d, k, m)) in zip(names, parts)
        d === dt && k == K && n_experts(fmt, w, k, m) == ne ||
            throw(ArgumentError(lazy"cannot fuse $n ($d, K = $k) with $(first(names)) ($dt, K = $K, $ne experts)"))
    end
    lens = [length(p[1]) ÷ ne for p in parts]
    w = similar(w1, sum(lens) * ne)
    pos = 0
    for e in 0:(ne - 1), (p, len) in zip(parts, lens)
        copyto!(w, pos + 1, p[1], e * len + 1, len)
        pos += len
    end
    return w, dt, K, [p[4] for p in parts]
end
