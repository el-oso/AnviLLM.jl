# Weight-level equivalence of `load_hf` with llama.cpp's converter: a Hugging Face qwen35
# checkpoint (Qwen/Qwen3.5-4B) read by `load_hf`, each tensor in the type the GGUF file
# gives it, against GGUF files of the same checkpoint (unsloth/Qwen3.5-4B-GGUF). Reports
# tensor coverage, metadata differences, and per type the tensors whose bytes match; for
# tensors whose bytes differ, the dequantized difference to the GGUF's, and both errors
# relative to the checkpoint's own values (its bf16 read unquantized).
#
#   julia -t 12 --project=. bench/remeasure/hf_equivalence.jl
#
# The converted tensor data goes to `converted/` beside the checkpoint.
using Printf, Statistics
include("qwen35_f64_math.jl")

const HFDIR = "/home/el_oso/Documents/claude/ornith15/models/hf/Qwen3.5-4B"
const GGUFS = ["Qwen3.5-4B-BF16.gguf", "Qwen3.5-4B-Q8_0.gguf", "Qwen3.5-4B-Q4_K_M.gguf"]

# Tensor `name` of `f` as Float32 in the file's order, dequantized by ggml.
function dequant32(f, name)
    info = f.tensor_infos[f.index[name]]
    raw = GGUFForge.raw_tensor_bytes(f, name)
    n = prod(info.dims)
    info.ggml_type == GGUFForge.GGML_TYPE_F32 && return Vector{Float32}(reinterpret(Float32, raw))
    out = Vector{Float32}(undef, n)
    dq = Libdl.dlsym(Libdl.dlopen(LIBGGML_BASE), DEQUANT[info.ggml_type])
    bytes = Vector{UInt8}(raw)
    GC.@preserve bytes out ccall(dq, Cvoid, (Ptr{UInt8}, Ptr{Float32}, Int64), bytes, out, n)
    return out
end

# Each tensor in the GGUF file `g`'s type; `hf_default_type`'s choice for any tensor `g`
# does not have.
file_types(g) = (name, dims) -> haskey(g.index, name) ? g.tensor_infos[g.index[name]].ggml_type :
    AnviLLM.hf_default_type(GGUFForge.GGML_TYPE_Q8_0)(name, dims)

rel(a, b) = sqrt(sum(abs2, a .- b) / sum(abs2, b))

function compare(h, g, source)
    println("tensors only from load_hf: ", sort(collect(setdiff(keys(h.index), keys(g.index)))))
    println("tensors only in the GGUF:  ", sort(collect(setdiff(keys(g.index), keys(h.index)))))
    for k in sort(collect(union(keys(h.metadata), filter(k -> startswith(k, "qwen35."), keys(g.metadata)))))
        a, b = get(h.metadata, k, missing), get(g.metadata, k, missing)
        isequal(a, b) && typeof(a) == typeof(b) || println("metadata ", k, ": load_hf ", repr(a), ", GGUF ", repr(b))
    end
    counts = Dict{GGUFForge.GGMLType, Vector{Int}}()
    diffs = Dict{GGUFForge.GGMLType, Vector{NTuple{5, Float64}}}()
    for info in g.tensor_infos
        hi = h.tensor_infos[h.index[info.name]]
        (hi.ggml_type, hi.dims) == (info.ggml_type, info.dims) || error("$(info.name): load_hf gives $(hi.ggml_type) $(hi.dims), the GGUF $(info.ggml_type) $(info.dims)")
        same = GGUFForge.raw_tensor_bytes(h, info.name) == GGUFForge.raw_tensor_bytes(g, info.name)
        c = get!(counts, info.ggml_type, [0, 0])
        c[1] += same
        c[2] += 1
        same && continue
        a, b, s = dequant32(h, info.name), dequant32(g, info.name), dequant32(source, info.name)
        d = abs.(a .- b)
        push!(get!(diffs, info.ggml_type, NTuple{5, Float64}[]), (maximum(d), median(d), count(>(0), d) / length(d), rel(a, s), rel(b, s)))
    end
    for (t, (same, n)) in sort(collect(counts); by = first)
        @printf("  %-16s %4d of %4d byte-identical\n", t, same, n)
        haskey(diffs, t) || continue
        v = diffs[t]
        @printf(
            "      differing: max |Δ| %.3e, median of per-tensor median |Δ| %.3e, values differing %.1f%%; rel. RMS error vs bf16: load_hf %.4e, GGUF %.4e (medians over tensors)\n",
            maximum(first.(v)), median(getindex.(v, 2)), 100 * median(getindex.(v, 3)), median(getindex.(v, 4)), median(getindex.(v, 5)),
        )
    end
    return nothing
end

mkpath(joinpath(HFDIR, "converted"))
source = nothing
for file in GGUFS
    g = read_gguf(joinpath(HFDIR, "gguf", file))
    out = joinpath(HFDIR, "converted", replace(file, ".gguf" => ".data"))
    t = @elapsed h = load_hf(HFDIR, out; type = file_types(g), mtp = false)
    @printf("\n%s: load_hf %.1f s\n", file, t)
    global source = something(source, h)
    compare(h, g, source)
    flush(stdout)
end
