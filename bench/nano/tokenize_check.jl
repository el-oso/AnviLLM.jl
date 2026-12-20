# Compares AnviLLM's tokenizer with llama.cpp's `llama-tokenize` on Mistral 5 Nano: the ids of
# each prompt rendered through the model's chat template (thinking on, generation prompt
# added) and of each llama.cpp transcript must be equal.
#
#   julia -t 4 --project=AnviLLMServer bench/nano/tokenize_check.jl [GGUF [LLAMA_TOKENIZE]]
#
# Only the GGUF's metadata is read. Prompts are tokenized as the server does: the template's
# leading BOS text is dropped and the tokenizer adds BOS. Transcripts hold special tokens as
# text; they are tokenized with special tokens parsed and no BOS added.
using AnviLLM, AnviLLMServer, GGUFForge

const ROOT = dirname(dirname(@__DIR__))
const GGUF = length(ARGS) >= 1 ? ARGS[1] : "/home/el_oso/Documents/claude/models/nano/Mistral-5-Nano-95B-A7B-IQ3_M.gguf"
const LLAMA_TOKENIZE = length(ARGS) >= 2 ? ARGS[2] : "/home/el_oso/Documents/claude/llama.cpp-nano/build/bin/llama-tokenize"

# Ids printed by `llama-tokenize --ids`.
function llama_ids(path; bos::Bool)
    flags = bos ? String[] : ["--no-bos"]
    cmd = `$LLAMA_TOKENIZE -m $GGUF -f $path --ids --no-escape --log-disable $flags`
    out = read(addenv(cmd, "LD_LIBRARY_PATH" => dirname(LLAMA_TOKENIZE)), String)
    m = match(r"\[([^\]]*)\]", out)
    isnothing(m) && error("no ids in the output of llama-tokenize for $path:\n$out")
    return isempty(strip(m[1])) ? Int32[] : parse.(Int32, split(m[1], ", "))
end

# The first index where `a` and `b` differ, or nothing.
firstdiff(a, b) = findfirst(i -> i > length(a) || i > length(b) || a[i] != b[i], 1:max(length(a), length(b)))

function main()
    f = read_gguf(GGUF)
    md = f.metadata
    tok = GGUFTokenizer(f)
    tokens = md["tokenizer.ggml.tokens"]
    bos = String(tokens[Int(md["tokenizer.ggml.bos_token_id"]) + 1])
    eos = String(tokens[Int(md["tokenizer.ggml.eos_token_id"]) + 1])
    template = AnviLLMServer.ChatTemplate(String(md["tokenizer.chat_template"]))

    bad = Ref(0)
    check(name, text, ids_ours; bos_flag) = mktemp() do path, io
        write(io, text)
        close(io)
        ref = llama_ids(path; bos = bos_flag)
        i = firstdiff(ids_ours, ref)
        if isnothing(i)
            println(rpad(name, 32), length(ids_ours), " ids equal")
        else
            bad[] += 1
            lo, hi = max(1, i - 4), i + 4
            println(rpad(name, 32), "MISMATCH at ", i, " (ours ", length(ids_ours), ", llama.cpp ", length(ref), ")")
            println("    ours:      ", ids_ours[lo:min(hi, end)])
            println("    llama.cpp: ", ref[lo:min(hi, end)])
        end
    end

    for (k, file) in enumerate(sort(readdir(joinpath(@__DIR__, "prompts"); join = true)))
        name = splitext(basename(file))[1]
        request = Dict{String, Any}("messages" => Any[Dict{String, Any}("role" => "user", "content" => read(file, String))])
        ctx = AnviLLMServer.template_context(request; bos_token = bos, eos_token = eos, content_format = AnviLLMServer.content_format(template))
        rendered = AnviLLMServer.render(template, ctx)
        isone(k) && println("rendered head: ", repr(first(rendered, 160)), "\n")
        text = startswith(rendered, bos) ? chop(rendered; head = ncodeunits(bos), tail = 0) : rendered
        check("prompt " * name, text, tokenize(tok, text; parse_special = true); bos_flag = true)
    end
    for file in sort(filter(endswith(".txt"), readdir(joinpath(@__DIR__, "llamacpp"); join = true)))
        text = read(file, String)
        check("transcript " * splitext(basename(file))[1], text, tokenize(tok, text; parse_special = true, add_special = false); bos_flag = false)
    end
    println(iszero(bad[]) ? "all ids equal" : "$(bad[]) texts differ")
    return bad[]
end

exit(main() == 0 ? 0 : 1)
