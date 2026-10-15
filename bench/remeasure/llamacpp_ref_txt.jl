# Writes a model test's reference file from a `dump_layer_outputs` directory: the prompt's
# token ids, llama.cpp's greedy continuation, and the top-5 (id:logit) of `result_output`
# at each prompt position, in the format of test/data/gemma4_31b_ref.txt.
#
#   julia --project=bench bench/remeasure/llamacpp_ref_txt.jl dumpdir out.txt "header line"...

function read_dump(path)
    return open(path) do io
        dims = [read(io, Int64) for _ in 1:4]
        data = Vector{Float32}(undef, prod(dims))
        read!(io, data)
        return reshape(data, dims[1], dims[2] * dims[3] * dims[4])
    end
end

function write_ref(dir, out, header)
    toks = parse.(Int, readlines(joinpath(dir, "tokens.txt")))
    gen = parse.(Int, readlines(joinpath(dir, "generated.txt")))
    logits = read_dump(joinpath(dir, "result_output.bin"))
    size(logits, 2) == length(toks) ||
        throw(DimensionMismatch("result_output has $(size(logits, 2)) positions, the prompt $(length(toks))"))
    open(out, "w") do io
        foreach(h -> println(io, "# ", h), header)
        println(io, join(toks, ','))
        println(io, join(gen, ','))
        for col in eachcol(logits)
            top = partialsortperm(col, 1:5; rev = true)
            println(io, join(("$(i - 1):$(col[i])" for i in top), ','))
        end
    end
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    write_ref(ARGS[1], ARGS[2], ARGS[3:end])
end
