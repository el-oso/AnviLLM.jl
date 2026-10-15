# How many distinct kernel specializations a set of real GGUF models would need: for every
# Q4_K/Q6_K weight tensor of rank >= 2, the key (type, K = ne0, M = ne1, expert axis?) that
# selects one `Val`-specialized AnviLLM kernel. Reads only the tensor tables (mmap), not
# the weights.
#
#   julia --startup-file=no --project=<env with GGUFForge> bench/remeasure/shape_keys.jl /path/to/models
using GGUFForge

function keys_of(path)
    f = read_gguf(path)
    ks = Set{Tuple{Symbol, Int, Int, Bool}}()
    for info in f.tensor_infos
        t = Symbol(replace(String(Symbol(info.ggml_type)), "GGML_TYPE_" => ""))
        t in (:Q4_K, :Q6_K) || continue
        d = info.dims
        length(d) >= 2 || continue
        push!(ks, (t, Int(d[1]), Int(d[2]), length(d) >= 3 && d[3] > 1))
    end
    return ks
end

dir = only(ARGS)
all = Set{Tuple{Symbol, Int, Int, Bool}}()
for name in sort!(filter(n -> endswith(n, ".gguf"), readdir(dir)))
    ks = keys_of(joinpath(dir, name))
    union!(all, ks)
    println(rpad(name, 60), " distinct (type, K, M, expert?) keys: ", length(ks))
    for k in sort!(collect(ks))
        println("    ", k)
    end
end
println("\nunion over all models: ", length(all), " distinct keys")
