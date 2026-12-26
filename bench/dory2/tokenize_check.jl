# Compares AnviLLM's tokenizer with llama.cpp's `llama-tokenize` on a Dory2.0-4B GGUF: the ids of each
# prompt file of `bench/nano/prompts` and of `tokenize_stress.txt` (digits, accents, combining marks) must be
# equal. The texts are tokenized as they stand, with special tokens parsed and BOS added.
#
#   julia --project=bench bench/dory2/tokenize_check.jl [GGUF [LLAMA_TOKENIZE]]
#
# Only the GGUF's metadata is read.
using AnviLLM, GGUFForge

const GGUF = length(ARGS) >= 1 ? ARGS[1] : "/home/el_oso/Documents/claude/models/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"
const LLAMA_TOKENIZE = length(ARGS) >= 2 ? ARGS[2] : "/home/el_oso/Documents/claude/llama.cpp-dory2/build-cpu/bin/llama-tokenize"

# Ids printed by `llama-tokenize --ids`.
function llama_ids(path)
    cmd = `$LLAMA_TOKENIZE -m $GGUF -f $path --ids --no-escape --log-disable`
    out = read(addenv(cmd, "LD_LIBRARY_PATH" => dirname(LLAMA_TOKENIZE)), String)
    m = match(r"\[([^\]]*)\]", out)
    isnothing(m) && error("no ids in the output of llama-tokenize for $path:\n$out")
    return isempty(strip(m[1])) ? Int32[] : parse.(Int32, split(m[1], ", "))
end

# The first index where `a` and `b` differ, or nothing.
firstdiff(a, b) = findfirst(i -> i > length(a) || i > length(b) || a[i] != b[i], 1:max(length(a), length(b)))

function main()
    f = read_gguf(GGUF)
    tok = GGUFTokenizer(f)
    println("pre = ", f.metadata["tokenizer.ggml.pre"], ", add_bos = ", tok.add_bos)
    files = vcat(sort(readdir(joinpath(dirname(@__DIR__), "nano", "prompts"); join = true)), [joinpath(@__DIR__, "tokenize_stress.txt")])
    bad = 0
    for file in files
        text = read(file, String)
        ours = tokenize(tok, text; parse_special = true)
        ref = llama_ids(file)
        i = firstdiff(ours, ref)
        name = rpad(splitext(basename(file))[1], 32)
        if isnothing(i)
            println(name, length(ours), " ids equal")
        else
            bad += 1
            lo, hi = max(1, i - 4), i + 4
            println(name, "MISMATCH at ", i, " (ours ", length(ours), ", llama.cpp ", length(ref), ")")
            println("    ours:      ", ours[lo:min(hi, end)])
            println("    llama.cpp: ", ref[lo:min(hi, end)])
        end
    end
    println(iszero(bad) ? "all ids equal" : "$bad texts differ")
    return bad
end

exit(main() == 0 ? 0 : 1)
