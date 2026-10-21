# Compiles the tokenizer's paths at precompile time, so that the first `GGUFTokenizer`,
# `tokenize` and `detokenize` in a session do not pay for compilation. The vocabularies
# are small synthetic ones, one per scheme (gemma4, and byte-level gpt2/qwen35): the
# compiled methods depend on the tokenizer's type and scheme, not on its vocabulary.
@setup_workload begin
    words = ["hello", "world", "the"]
    merges = String[]
    tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|turn>", "<turn|>", "<|tool_response>", "<|tool_call>"]
    types = Int32[3, 3, 3, 3, 3, 3, 3, 4, 4]
    for b in 0x00:0xff
        push!(tokens, "<0x" * uppercase(string(b; base = 16, pad = 2)) * ">")
        push!(types, 6)
    end
    for c in [collect('a':'z'); collect('A':'Z'); collect('0':'9'); [' ', '.', ',', '\n', '▁', 'é', '日', '本', '😀']]
        c == ' ' && continue
        push!(tokens, string(c))
        push!(types, 1)
    end
    for s in ["\n\n", "▁▁"]
        push!(tokens, s)
        push!(types, 1)
    end
    for w in ("▁" .* words)
        cs = collect(w)
        left = string(cs[1])
        for c in cs[2:end]
            push!(merges, left * " " * string(c))
            left *= string(c)
            left in tokens || (push!(tokens, left); push!(types, 1))
        end
    end
    md = Dict{String, Any}(
        "tokenizer.ggml.model" => "gemma4",
        "tokenizer.ggml.tokens" => tokens,
        "tokenizer.ggml.token_type" => types,
        "tokenizer.ggml.merges" => merges,
        "tokenizer.ggml.bos_token_id" => UInt32(2),
        "tokenizer.ggml.eos_token_id" => UInt32(1),
    )
    text = "Hello world, the héllo 日本 😀\n\n<|turn>user\n" * String(UInt8[0x61, 0xff, 0x62]) *
        " a long run of spaces:                    end.\n"
    @compile_workload begin
        tok = GGUFTokenizer(md)
        # A call without keywords compiles a different method from one with them.
        detokenize!(UInt8[], tok, tokenize!(tokenize(tok, text), tok, text))
        for parse_special in (false, true)
            ids = tokenize(tok, text; parse_special)
            tokenize!(empty!(ids), tok, text; parse_special)
            detokenize(tok, ids)
            detokenize(tok, ids; special = true)
            detokenize!(UInt8[], tok, ids)
            is_eog(tok, ids[end])
        end
        big = text^(cld(PARALLEL_MIN_BYTES, ncodeunits(text)) + 1)
        tokenize_parallel!(Int32[], tok, codeunits(big), false)
    end

    # A synthetic byte-level (gpt2, qwen35) vocabulary: the 256 byte characters, merges
    # that build " hello", " world" and " the", and the special tokens.
    bl_tokens = [string(c) for c in BYTE_CHARS]
    bl_merges = String[]
    for w in (" " .* words)
        cs = [string(BYTE_CHARS[b + 1]) for b in codeunits(w)]
        left = cs[1]
        for c in cs[2:end]
            push!(bl_merges, left * " " * c)
            left *= c
            left in bl_tokens || push!(bl_tokens, left)
        end
    end
    bl_types = fill(Int32(1), length(bl_tokens))
    append!(bl_tokens, ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>"])
    append!(bl_types, Int32[3, 3, 3, 4])
    bl_md = Dict{String, Any}(
        "tokenizer.ggml.model" => "gpt2",
        "tokenizer.ggml.pre" => "qwen35",
        "tokenizer.ggml.tokens" => bl_tokens,
        "tokenizer.ggml.token_type" => bl_types,
        "tokenizer.ggml.merges" => bl_merges,
        "tokenizer.ggml.bos_token_id" => UInt32(length(bl_tokens) - 4),
        "tokenizer.ggml.eos_token_id" => UInt32(length(bl_tokens) - 2),
        "tokenizer.ggml.add_bos_token" => false,
    )
    bl_text = "Hello world, the héllo 日本 😀 it's\n\n<|im_start|>user\n" * String(UInt8[0x61, 0xff, 0x62]) *
        " a long run of spaces:                    end.\n"^4
    @compile_workload begin
        tok = GGUFTokenizer(bl_md)
        detokenize!(UInt8[], tok, tokenize!(tokenize(tok, bl_text), tok, bl_text))
        for parse_special in (false, true)
            ids = tokenize(tok, bl_text; parse_special)
            tokenize!(empty!(ids), tok, bl_text; parse_special)
            detokenize(tok, ids)
            detokenize(tok, ids; special = true)
            detokenize!(UInt8[], tok, ids)
            is_eog(tok, ids[end])
        end
        big = bl_text^(cld(PARALLEL_MIN_BYTES, ncodeunits(bl_text)) + 1)
        tokenize_parallel!(Int32[], tok, codeunits(big), false)
        tok4 = GGUFTokenizer(merge(bl_md, Dict("tokenizer.ggml.pre" => "llama4")))
        tokenize!(tokenize(tok4, bl_text), tok4, bl_text; parse_special = true)
    end
end
