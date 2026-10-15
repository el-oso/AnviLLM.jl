# Writes a HuggingFace `tokenizer.json` for a GGUF's byte-level BPE vocabulary
# (`tokenizer.ggml.model == "gpt2"`, `tokenizer.ggml.pre == "qwen35"`), for running other
# tokenizers (Gigatoken) on the same vocabulary: the tokens and merges from the metadata,
# Qwen3.5's split regex and GPT-2 byte mapping, no normalizer (llama.cpp applies none),
# and the control and user-defined tokens as added tokens.
#
#   julia --project=bench bench/remeasure/gguf_tokenizer_json.jl <model.gguf> <tokenizer.json>
using GGUFForge

const QWEN35_REGEX = raw"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

function json_string(io, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"' || c == '\\'
            print(io, '\\', c)
        elseif c < ' '
            print(io, "\\u", string(UInt32(c); base = 16, pad = 4))
        else
            print(io, c)
        end
    end
    return print(io, '"')
end

function main(gguf, out)
    md = read_gguf(gguf).metadata
    md["tokenizer.ggml.model"] == "gpt2" && md["tokenizer.ggml.pre"] == "qwen35" ||
        error("not a gpt2/qwen35 vocabulary")
    tokens = md["tokenizer.ggml.tokens"]
    types = md["tokenizer.ggml.token_type"]
    merges = md["tokenizer.ggml.merges"]
    open(out, "w") do io
        print(io, "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[")
        first = true
        for (i, t) in pairs(tokens)
            types[i] in (3, 4) || continue
            first || print(io, ',')
            first = false
            print(io, "{\"id\":", i - 1, ",\"content\":")
            json_string(io, t)
            print(io, ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":", types[i] == 3, "}")
        end
        print(io, "],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":")
        json_string(io, QWEN35_REGEX)
        print(io, "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}]},")
        print(io, "\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false},")
        print(io, "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\",\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":{")
        first = true
        for (i, t) in pairs(tokens)
            types[i] == 1 || continue
            first || print(io, ',')
            first = false
            json_string(io, t)
            print(io, ':', i - 1)
        end
        print(io, "},\"merges\":[")
        for (k, m) in pairs(merges)
            sp = findnext(==(UInt8(' ')), codeunits(m), 2)
            k > 1 && print(io, ',')
            print(io, '[')
            json_string(io, String(codeunits(m)[1:(sp - 1)]))
            print(io, ',')
            json_string(io, String(codeunits(m)[(sp + 1):end]))
            print(io, ']')
        end
        print(io, "]}}")
    end
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
