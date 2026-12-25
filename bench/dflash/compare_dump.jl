# Per-tensor comparison of one DFlash drafter block between llama.cpp, AnviLLM and the Float64 reference of
# ref_block.jl, in graph order.
#
#   julia --project=AnviLLMServer bench/dflash/compare_dump.jl
#
# REF is ref_block.jl's output directory; DUMP holds llama.cpp's tensors of the same block as llama_NAME.bin and
# optionally AnviLLM's as anvillm_NAME.bin, all in ref_block.jl's format (four Int32 dimensions, then Float32 values).
# A tensor with fewer columns than the reference (the logits of the masks only) is compared with the reference's last
# columns. Prints, per tensor and engine, max|X - REF| / max|REF| over the whole tensor and the largest over its columns
# of the same ratio per column, so a difference confined to some block rows shows.
using Printf

const REF = ENV["REF"]
const DUMP = ENV["DUMP"]

function load(path)
    isfile(path) || return nothing
    raw = read(path)
    d = Int.(reinterpret(Int32, raw[1:16]))
    return reshape(collect(reinterpret(Float32, raw[17:end])), d[1], :)
end

function names(nl)
    per = ["noise_norm", "attn_conv_in", "Qcur", "Kcur", "Vcur", "kqv_out", "attn_conv_out", "ffn_inp", "ffn_norm", "ffn_conv_in", "ffn_out", "ffn_conv_out", "l_out"]
    return ["inp_noise_embd"; ["$s-$il" for il in 0:(nl - 1) for s in per]; "result_norm"; "result_output"]
end

function compare(X, R)
    X = reshape(X, size(R, 1), :)
    c = size(X, 2)
    c <= size(R, 2) || return "($(size(X, 2)) columns, reference $(size(R, 2)))"
    R = R[:, (end - c + 1):end]
    whole = maximum(abs.(X .- R)) / maximum(abs, R)
    cols = maximum(maximum(abs.(X[:, j] .- R[:, j])) / maximum(abs, R[:, j]) for j in 1:c)
    return @sprintf("%.3g (worst column %.3g)", whole, cols)
end

function main()
    nl = count(f -> startswith(f, "l_out-"), readdir(REF))
    for name in names(nl)
        R = load(joinpath(REF, name * ".bin"))
        isnothing(R) && continue
        parts = String[]
        for (engine, prefix) in (("llama.cpp", "llama_"), ("AnviLLM", "anvillm_"))
            X = load(joinpath(DUMP, prefix * name * ".bin"))
            isnothing(X) || push!(parts, "$engine $(compare(X, Float32.(R)))")
        end
        isempty(parts) || println(rpad(name, 18), join(parts, "; "))
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
