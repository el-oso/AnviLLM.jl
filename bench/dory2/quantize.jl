# julia +1.13 --project=bench bench/dory2/quantize.jl BF16_GGUF OUT_DIR [LLAMA_QUANTIZE]
# Quantizes the BF16 GGUF to Q8_0 and Q4_K_M with the PR build's llama-quantize (through GGUFForge.quantize),
# checks that AnviLLM has a kernel for every tensor type, and prints each file's tensor types and device bytes.
import GGUFForge, AnviLLM

function summarize(path)
    f = GGUFForge.read_gguf(path)
    AnviLLM.check_formats(f)
    names = GGUFForge.tensor_names(f)
    types = Dict{Symbol, Tuple{Int, Int}}()
    for n in names
        d = GGUFForge.tensor_meta(f, n).dtype
        c, b = get(types, d, (0, 0))
        types[d] = (c + 1, b + length(GGUFForge.raw_tensor_bytes(f, n)))
    end
    println(
        basename(path), ": ", filesize(path), " bytes, ", length(names), " tensors, device bytes ",
        sum(last, values(types))
    )
    for (d, (c, b)) in sort!(collect(types); by = last ∘ last, rev = true)
        println("  ", rpad(d, 8), lpad(c, 5), " tensors ", lpad(b, 12), " bytes")
    end
    for n in names
        m = GGUFForge.tensor_meta(f, n)
        println("    ", rpad(n, 44), rpad(m.dtype, 8), m.dims)
    end
    return
end

function main(bf16, outdir, binary = joinpath(homedir(), "Documents/claude/llama.cpp-dory2/build-cpu/bin/llama-quantize"))
    mkpath(outdir)
    base = replace(basename(bf16), "BF16.gguf" => "")
    for type in ("q8_0", "q4_k_m")
        out = joinpath(outdir, base * uppercase(type) * ".gguf")
        t = @elapsed GGUFForge.quantize(bf16, out; type, binary)
        println("quantize ", type, ": ", round(t; digits = 1), " s")
        summarize(out)
        flush(stdout)
    end
    return
end

main(ARGS...)
