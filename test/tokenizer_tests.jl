@testitem "gemma4 tokenizer matches llama.cpp (gemma-4-31B, real GGUF)" tags = [:real_model] begin
    using AnviLLM, GGUFForge

    const GEMMA = "/home/el_oso/Documents/claude/ornith15/models/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"

    tok = GGUFTokenizer(read_gguf(GEMMA))

    # Reference ids from llama.cpp's llama_tokenize, written by
    # bench/remeasure/tokenizer_reference.jl.
    cases = Tuple{Bool, String, Vector{Int32}}[]
    for line in eachline(joinpath(@__DIR__, "data", "gemma4_tokenizer_ref.txt"))
        ps, txt, ids = split(line, '\t'; limit = 3)
        push!(cases, (ps == "1", unescape_string(txt), isempty(ids) ? Int32[] : parse.(Int32, split(ids, ','))))
    end
    @test length(cases) == 70
    for (parse_special, text, ref) in cases
        @test tokenize(tok, text; parse_special) == ref
    end
    # Twice more, with the piece caches now holding every case.
    for (parse_special, text, ref) in cases
        @test tokenize(tok, text; parse_special) == ref
        @test tokenize!(Int32[7], tok, text; parse_special) == [Int32(7); ref]
    end

    # Text survives a round trip; BOS (a control token) is not printed. Invalid UTF-8 is
    # tokenized as U+FFFD and '▁' decodes as a space, so those texts do not round-trip.
    for (parse_special, text, _) in cases
        (parse_special || !isvalid(text) || occursin('▁', text)) && continue
        @test detokenize(tok, tokenize(tok, text)) == text
    end
    @test detokenize(tok, tokenize(tok, "<|turn>user\nHi<turn|>"; parse_special = true)) == "user\nHi"
    @test detokenize(tok, tokenize(tok, "<|turn>user\nHi<turn|>"; parse_special = true); special = true) == "<bos><|turn>user\nHi<turn|>"
    @test_throws "token id 262144 is outside the vocabulary (0:262143)" detokenize(tok, Int32[262144])

    @test is_eog(tok, Int32(1))       # <eos>
    @test is_eog(tok, Int32(106))     # <turn|>
    @test is_eog(tok, Int32(50))      # <|tool_response>
    @test !is_eog(tok, Int32(212))    # </s>
    @test !is_eog(tok, Int32(2))      # <bos>

    # Chunked tokenizing (texts of 1 MiB or more, one chunk per task) gives the
    # single-task ids, whatever the thread count.
    big = join((c[2] for c in cases if isvalid(c[2])), "\n")^400
    @test ncodeunits(big) >= AnviLLM.PARALLEL_MIN_BYTES
    serial = AnviLLM.tokenize_range!(Int32[tok.bos], tok, AnviLLM.BPEWorkspace(tok), codeunits(big), 1, ncodeunits(big), false)
    @test AnviLLM.tokenize_parallel!(Int32[tok.bos], tok, codeunits(big), false) == serial
    @test tokenize(tok, big) == serial
end

@testitem "AbstractTokenizer contract: interface + StrictMode (gemma-4-31B, real GGUF)" tags = [:real_model] begin
    using AnviLLM, GGUFForge, StrictMode

    const GEMMA = "/home/el_oso/Documents/claude/ornith15/models/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"

    tok = GGUFTokenizer(read_gguf(GEMMA))
    text = "It is a truth universally acknowledged, that a single man in possession of a good fortune, " *
        "must be in want of a wife.\n<|turn>user\nfunction fib(n::Int)\n    n < 2 && return n\nend\n" *
        "日本語のテキスト, 👍🏽, naïve — and a run of spaces:          end."
    ids = tokenize(tok, text; parse_special = true)
    out = sizehint!(Int32[], 2 * length(ids))
    buf = sizehint!(UInt8[], 2 * ncodeunits(text))
    # Warm: the caches hold the text's pieces and the buffers have room.
    tokenize!(empty!(out), tok, text; parse_special = true)
    detokenize!(empty!(buf), tok, ids)

    @test StrictMode.assert_enabled()
    # Type stability gates (throws). `:noalloc` is exempted for both calls in src: they
    # allocate when `out` or `buf` must grow, a cache doubles, a new workspace is made, the
    # text is long enough to run in parallel, or an id is invalid. None of those happens on
    # warm calls, which the steady-state measurements below gate, on a fresh task as well
    # because each server request runs on its own task.
    @verify_strict GGUFTokenizer begin
        tokenize!(empty!(out), tok, text; parse_special = true)
        detokenize!(empty!(buf), tok, ids)
        is_eog(tok, Int32(106))
    end

    tk(out, tok, text) = tokenize!(empty!(out), tok, text; parse_special = true)
    dt(buf, tok, ids) = detokenize!(empty!(buf), tok, ids)
    for fresh_task in (false, true)
        @test iszero(steady_state_report(tk, out, tok, text; fresh_task, repeats = 3).bytes)
        @test iszero(steady_state_report(dt, buf, tok, ids; fresh_task, repeats = 3).bytes)
    end
    @test out == ids
    @test String(copy(buf)) == detokenize(tok, ids)
end

@testitem "gemma4 tokenizer memory bound and release! (gemma-4-31B, real GGUF)" tags = [:real_model] begin
    using AnviLLM, GGUFForge

    const GEMMA = "/home/el_oso/Documents/claude/ornith15/models/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"

    tok = GGUFTokenizer(read_gguf(GEMMA))
    cases = Tuple{Bool, String, Vector{Int32}}[]
    for line in eachline(joinpath(@__DIR__, "data", "gemma4_tokenizer_ref.txt"))
        ps, txt, ids = split(line, '\t'; limit = 3)
        push!(cases, (ps == "1", unescape_string(txt), isempty(ids) ? Int32[] : parse.(Int32, split(ids, ','))))
    end
    text = join((c[2] for c in cases if isvalid(c[2]) && !c[1]), "\n")^20

    # A 64 KiB budget makes the workspace forget what it learned many times over this text;
    # the ids must not change.
    ws = AnviLLM.BPEWorkspace(tok; front_bits = 10, mid_bits = 8, budget = 64 << 10)
    small = AnviLLM.tokenize_range!(Int32[tok.bos], tok, ws, codeunits(text), 1, ncodeunits(text), false)
    @test small == tokenize(tok, text)
    # The budget is checked before each unit is added, and an emptied table keeps its
    # starting size.
    @test AnviLLM.learned_bytes(ws) <= (64 << 10) + sizeof(AnviLLM.CachedPiece) * AnviLLM.TABLE_START_SLOTS + (64 << 10)

    for (parse_special, t, ref) in cases
        @test tokenize(tok, t; parse_special) == ref
    end
    release!(tok)
    @test isempty(tok.pool) && isempty(tok.workers) && isempty(tok.parts)
    for (parse_special, t, ref) in cases
        @test tokenize(tok, t; parse_special) == ref
    end
end

@testitem "llama4 tokenizer matches llama.cpp (Muse-Glimmer-30B, real GGUF)" tags = [:real_model] begin
    using AnviLLM, GGUFForge

    const MUSE = "/home/el_oso/Documents/claude/ornith15/models/muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"

    tok = GGUFTokenizer(read_gguf(MUSE))
    @test tok.add_bos

    # Reference ids from llama.cpp's llama-tokenize, written by
    # bench/remeasure/llama4_tokenizer_reference.jl.
    cases = Tuple{Bool, String, Vector{Int32}}[]
    for line in eachline(joinpath(@__DIR__, "data", "llama4_tokenizer_ref.txt"))
        ps, txt, ids = split(line, '\t'; limit = 3)
        push!(cases, (ps == "1", unescape_string(txt), isempty(ids) ? Int32[] : parse.(Int32, split(ids, ','))))
    end
    @test length(cases) == 976
    for (parse_special, text, ref) in cases
        @test tokenize(tok, text; parse_special) == ref
    end
    # Again, with the piece caches now holding every case.
    for (parse_special, text, ref) in cases
        @test tokenize!(Int32[7], tok, text; parse_special) == [Int32(7); ref]
    end

    # Text survives a round trip, BOS aside (invalid UTF-8 is tokenized as U+FFFD).
    for (parse_special, text, _) in cases
        (parse_special || !isvalid(text)) && continue
        @test detokenize(tok, tokenize(tok, text)) == text
    end
    chat = "<|image_start|><|image|><|image_end|>Hi<|eot|>"
    ids = tokenize(tok, chat; parse_special = true)
    @test ids == Int32[200000, 200080, 200090, 200081, 25181, 200008]
    @test detokenize(tok, ids) == "Hi"
    @test detokenize(tok, ids; special = true) == "<|begin_of_text|>" * chat
    # <|start|> and <|message|> are user-defined, as llama.cpp makes them: matched and
    # decoded without the special flags.
    @test tokenize(tok, "<|start|>x<|message|>") == Int32[200000, 200022, 100, 200023]
    @test detokenize(tok, Int32[200022, 200023]) == "<|start|><|message|>"

    @test is_eog(tok, Int32(200001))    # <|end_of_text|>
    @test is_eog(tok, Int32(200008))    # <|eot|>
    @test !is_eog(tok, Int32(200000))

    # Chunked tokenizing gives the single-task ids, also where every newline is followed
    # by '/', which the punctuation word before it takes ("!\n/").
    for big in (join((c[2] for c in cases if isvalid(c[2])), "\n")^20, "x!\n/y "^200000 * "end\nz")
        @test ncodeunits(big) >= AnviLLM.PARALLEL_MIN_BYTES
        serial = AnviLLM.tokenize_range!(Int32[], tok, AnviLLM.BPEWorkspace(tok), codeunits(big), 1, ncodeunits(big), false)
        @test AnviLLM.tokenize_parallel!(Int32[], tok, codeunits(big), false) == serial
        @test tokenize(tok, big)[2:end] == serial
    end
end

@testitem "tokenizer parallel workers: the busy flag is cleared when taking them throws" tags = [:real_model] begin
    using AnviLLM, GGUFForge

    tok = GGUFTokenizer(read_gguf("/home/el_oso/Documents/claude/ornith15/models/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"))
    # A count `<` cannot compare throws after the flag is set.
    @test_throws MethodError AnviLLM.take_workers!(tok, nothing)
    @test !tok.workers_busy[]
    @test AnviLLM.take_workers!(tok, 2) === tok.workers
    @test tok.workers_busy[]
    # Held: a second caller gets none.
    @test isnothing(AnviLLM.take_workers!(tok, 2))
    @lock tok.lock (tok.workers_busy[] = false)
    @test AnviLLM.tokenize_parallel!(Int32[tok.bos], tok, codeunits(repeat("hello world, ", 20000)), false) == AnviLLM.tokenize(tok, repeat("hello world, ", 20000))
    @test !tok.workers_busy[]
end

@testitem "add_special = false leaves out BOS (gemma-4-31B, real GGUF)" tags = [:real_model] begin
    using AnviLLM, GGUFForge

    tok = GGUFTokenizer(read_gguf("/home/el_oso/Documents/claude/ornith15/models/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"))
    @test tok.add_bos
    for text in ("", "Hello, world!", "  spaced\n\ttext 😀")
        with = tokenize(tok, text)
        @test first(with) == tok.bos
        @test tokenize(tok, text; add_special = false) == with[2:end]
        @test tokenize!(Int32[7], tok, text; add_special = false) == [Int32(7); with[2:end]]
    end
    # A BOS the text spells out is a token whatever `add_special` says.
    @test tokenize(tok, "<bos>hi"; parse_special = true, add_special = false)[1] == tok.bos
end

@testitem "qwen4 tokenizer matches llama.cpp (Qwen4-35B-A3B shard 1)" tags = [:real_model] begin
    using AnviLLM, GGUFForge

    const SHARD1 = "/home/el_oso/Documents/claude/ornith15/models/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
    f = read_gguf(SHARD1)
    @test f.metadata["tokenizer.ggml.pre"] == "qwen4"
    tok = GGUFTokenizer(f)
    @test !tok.add_bos
    @test !isempty(tok.word_ids)

    # Reference ids from llama.cpp's llama_tokenize (c3e91d61a, vocab only), written by
    # bench/remeasure/tokenizer_reference.jl with the `qwen4` mode.
    cases = Tuple{Bool, String, Vector{Int32}}[]
    for line in eachline(joinpath(@__DIR__, "data", "qwen4_tokenizer_ref.txt"))
        ps, txt, ids = split(line, '\t'; limit = 3)
        push!(cases, (ps == "1", unescape_string(txt), isempty(ids) ? Int32[] : parse.(Int32, split(ids, ','))))
    end
    @test length(cases) == 138
    for pass in 1:2, (parse_special, text, ref) in cases
        @test tokenize(tok, text; parse_special) == ref
    end

    # Every 40th vocabulary token's text, one per line: whole-word tokens that ignore_merges
    # must emit as themselves, where the merge rules alone give other ids.
    words = read(joinpath(@__DIR__, "data", "qwen4_vocab_words.txt"), String)
    ref = parse.(Int32, readlines(joinpath(@__DIR__, "data", "qwen4_vocab_words_ids.txt")))
    @test tokenize(tok, words) == ref

    ids = tokenize(tok, "<|im_start|>user\nHi<|im_end|>"; parse_special = true)
    @test ids == Int32[248045, 846, 198, 12675, 248046]
    @test is_eog(tok, Int32(248046))
end

@testitem "AbstractTokenizer contract: StrictMode, synthetic vocabulary" begin
    using AnviLLM, StrictMode

    # A small gemma4-scheme vocabulary: the specials, the 256 byte tokens, some characters and
    # the merges that build "▁hello", "▁world" and "▁the".
    tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|turn>", "<turn|>"]
    types = Int32[3, 3, 3, 3, 3, 3, 3]
    for b in 0x00:0xff
        push!(tokens, "<0x" * uppercase(string(b; base = 16, pad = 2)) * ">")
        push!(types, 6)
    end
    for c in [collect('a':'z'); collect('0':'9'); ['.', ',', '\n', '▁', 'é', '日', '本']]
        push!(tokens, string(c))
        push!(types, 1)
    end
    merges = String[]
    for w in ("▁" .* ["hello", "world", "the"])
        cs = collect(w)
        left = string(cs[1])
        for c in cs[2:end]
            push!(merges, left * " " * string(c))
            left *= string(c)
            left in tokens || (push!(tokens, left); push!(types, 1))
        end
    end
    tok = GGUFTokenizer(
        Dict{String, Any}(
            "tokenizer.ggml.model" => "gemma4", "tokenizer.ggml.tokens" => tokens, "tokenizer.ggml.token_type" => types,
            "tokenizer.ggml.merges" => merges, "tokenizer.ggml.bos_token_id" => UInt32(2), "tokenizer.ggml.eos_token_id" => UInt32(1),
        )
    )
    text = "hello world, the 日本 <|turn>user\nthe hello"
    ids = tokenize(tok, text; parse_special = true)
    out = sizehint!(Int32[], 2 * length(ids))
    buf = sizehint!(UInt8[], 2 * ncodeunits(text))
    # Warm: the caches hold the text's pieces and the buffers have room.
    tokenize!(empty!(out), tok, text; parse_special = true)
    detokenize!(empty!(buf), tok, ids)

    @test StrictMode.assert_enabled()
    # `:noalloc` is exempted for both calls in src, which allocate when a buffer or a cache
    # must grow; the steady-state measurements below gate the warm calls, on a fresh task as
    # well because each server request runs on its own task.
    @verify_strict GGUFTokenizer begin
        tokenize!(empty!(out), tok, text; parse_special = true)
        detokenize!(empty!(buf), tok, ids)
        is_eog(tok, Int32(1))
    end
    tk(out, tok, text) = tokenize!(empty!(out), tok, text; parse_special = true)
    dt(buf, tok, ids) = detokenize!(empty!(buf), tok, ids)
    for fresh_task in (false, true)
        @test iszero(steady_state_report(tk, out, tok, text; fresh_task, repeats = 3).bytes)
        @test iszero(steady_state_report(dt, buf, tok, ids; fresh_task, repeats = 3).bytes)
    end
    @test out == ids
    @test String(copy(buf)) == detokenize(tok, ids)
end

@testitem "tekken-num3 pre-tokenizer splits like llama.cpp's regex (synthetic)" begin
    using AnviLLM

    # The words of `s`, from `word_end_tekken_num3` as `fill_words!` calls it.
    function words(s)
        src = Vector{UInt8}(s)
        out = String[]
        pos = 1
        rem = 0
        while pos <= length(src)
            e, rem = AnviLLM.word_end_tekken_num3(src, pos, length(src), rem)
            @test e > pos
            push!(out, String(src[pos:(e - 1)]))
            pos = e
        end
        return out
    end

    # Digits in right-aligned groups of three.
    @test words("1234567") == ["1", "234", "567"]
    @test words("12345") == ["12", "345"]
    @test words("123") == ["123"]
    @test words("12") == ["12"]
    @test words("x1234y") == ["x", "1", "234", "y"]
    @test words("٣٤٥٦") == ["٣", "٤٥٦"]
    @test words("1234567890123") == ["1", "234", "567", "890", "123"]

    # Case-split words with an optional one-character prefix; no contractions.
    @test words("HelloWorld") == ["Hello", "World"]
    @test words("helloWorld") == ["hello", "World"]
    @test words("HELLO") == ["HELLO"]
    @test words("HELLOworld") == ["HELLOworld"]
    @test words(" Hello") == [" Hello"]
    @test words("\tHello") == ["\tHello"]
    @test words("(foo)") == ["(foo", ")"]
    @test words("don't") == ["don", "'t"]
    @test words("éA") == ["é", "A"]
    @test words("日本語") == ["日本語"]
    @test words("éx") == ["éx"]
    @test words("\n\nHello") == ["\n\n", "Hello"]
    @test words("a_b") == ["a", "_b"]

    # Punctuation takes one leading space and trailing newlines and slashes.
    @test words("foo!\n\nbar") == ["foo", "!\n\n", "bar"]
    @test words("a //b") == ["a", " //", "b"]
    @test words("a.\n/b") == ["a", ".\n/", "b"]
    # Letters without a case split (Lt, Lm) and marks; non-ASCII letters take either case, only
    # ASCII letters decide the split. Expected splits follow the regex; llama-tokenize on the
    # Nano vocabulary gave the same ids for each of these strings.
    @test words("ÉCOLE") == ["É", "COLE"]
    @test words("éCOLE") == ["é", "COLE"]
    @test words("ÉCOLEx") == ["ÉCOLEx"]
    @test words("ǅabc") == ["ǅabc"]
    @test words("abʰcd") == ["abʰcd"]
    @test words("\u0301abc") == ["\u0301abc"]
    @test words("a!\u0301b") == ["a", "!\u0301b"]
    @test words("a\u0301\u0301b") == ["a\u0301\u0301b"]
    @test words("!!\u0301") == ["!!\u0301"]
    # U+3000 is whitespace; \p{N} includes No and Nl.
    @test words("\u3000abc") == ["\u3000abc"]
    @test words("a\u3000\u3000b") == ["a", "\u3000", "\u3000b"]
    @test words("a\u3000\u3000\nb") == ["a", "\u3000\u3000\n", "b"]
    @test words("x²³y") == ["x", "²³", "y"]
    @test words("Ⅷ12") == ["Ⅷ12"]
    @test words("1234Ⅷ") == ["12", "34Ⅷ"]
    @test words("a ... b") == ["a", " ...", " b"]
    @test words("a\r\n!b") == ["a", "\r\n", "!b"]

    # Whitespace: up to the last newline, else all but the last character before a word.
    @test words("a   b") == ["a", "  ", " b"]
    @test words("a  \n b") == ["a", "  \n", " b"]
    @test words("a \n\n  b") == ["a", " \n\n", " ", " b"]
    @test words("a   ") == ["a", "   "]
    @test words("a  b") == ["a", " ", " b"]
    @test words("a ") == ["a", " "]
    @test join(words("Ünïcode 1234 　!\n"), "") == "Ünïcode 1234 　!\n"
end

@testitem "tekken-num3 tokenizer: whole words before merges, BOS (synthetic)" begin
    using AnviLLM

    # Byte-level vocabulary: every byte, the specials and the tokens "ba", "234" and "567", with
    # no merge that builds them (the one merge makes "qz").
    function vocab(pre)
        tokens = ["<s>", "</s>", "[INST]", "[/INST]"]
        types = Int32[3, 3, 3, 3]
        for c in AnviLLM.BYTE_CHARS
            push!(tokens, string(c))
            push!(types, 1)
        end
        append!(tokens, ["ba", "234", "567", "qz", "12", "345", "012"])
        append!(types, Int32[1, 1, 1, 1, 1, 1, 1])
        return GGUFTokenizer(
                Dict{String, Any}(
                    "tokenizer.ggml.model" => "gpt2", "tokenizer.ggml.pre" => pre,
                    "tokenizer.ggml.tokens" => tokens, "tokenizer.ggml.token_type" => types,
                    "tokenizer.ggml.merges" => ["q z"], "tokenizer.ggml.bos_token_id" => UInt32(0),
                    "tokenizer.ggml.eos_token_id" => UInt32(1),
                )
            ), tokens
    end
    tok, tokens = vocab("tekken-num3")
    id(s) = Int32(findfirst(==(s), tokens) - 1)
    @test tok.pre == AnviLLM.PRE_TEKKEN_NUM3
    @test tok.add_bos
    @test tokenize(tok, "1234567") == [id("<s>"), id("1"), id("234"), id("567")]
    @test tokenize(tok, "ba") == [id("<s>"), id("ba")]
    # " ba" is not a token: the word is cut into bytes, a space being 'Ġ'.
    @test tokenize(tok, "ba ba"; add_special = false) == [id("ba"), id(string(AnviLLM.BYTE_CHARS[0x20 + 1])), id("b"), id("a")]
    # Without `ignore_merges` (llama4), "ba" has no merge and falls to its bytes.
    other, _ = vocab("llama4")
    @test tokenize(other, "ba"; add_special = false) == [id("b"), id("a")]
    # A word starting a split (the text, or the part after a special) counts its digit run:
    # "12345" is "12", "345" wherever it starts.
    @test tokenize(tok, "12345"; add_special = false) == id.(["12", "345"])
    @test tokenize(tok, "[INST]12345"; parse_special = true, add_special = false) == id.(["[INST]", "12", "345"])
    # A long run overflows the output buffer, and the split resumes inside the run.
    run = "0"^150 * "12345"
    ids = tokenize(tok, run; add_special = false)
    @test length(ids) > ncodeunits(run) ÷ 2 + 16
    @test ids[(end - 1):end] == id.(["012", "345"])
    @test ids[1:2] == id.(["0", "0"])
    # Specials may start with '[' as well as '<'.
    @test tokenize(tok, "[INST]ba[/INST]</s>"; parse_special = true) == [id("<s>"), id("[INST]"), id("ba"), id("[/INST]"), id("</s>")]
    @test tokenize(tok, "<s>["; parse_special = true, add_special = false) == [id("<s>"), id("[")]
    @test tokenize(tok, "[INST"; add_special = false) == id.(["[", "I", "N", "S", "T"])
    @test_throws "no pre-tokenizer" vocab("tekken2")
end

@testitem "pixtral pre-tokenizer: single digits, marks inside letter runs, merges ignored (synthetic)" begin
    using AnviLLM

    # The words of `s`, from `word_end_tekken` in single-digit mode as `fill_words!` calls it.
    function words(s)
        src = Vector{UInt8}(s)
        out = String[]
        pos = 1
        rem = 0
        while pos <= length(src)
            e, rem = AnviLLM.word_end_tekken(src, pos, length(src), rem, Val(:single))
            @test e > pos
            push!(out, String(src[pos:(e - 1)]))
            pos = e
        end
        return out
    end

    @test words("abc123 Déf\n\nx") == ["abc", "1", "2", "3", " Déf", "\n\n", "x"]
    @test words("éx y") == ["éx", " y"]
    @test words("12345") == ["1", "2", "3", "4", "5"]
    @test AnviLLM.word_end_tekken_num3(Vector{UInt8}("12345"), 1, 5, 0)[1] == 3  # num3 groups "12", "345"
    @test words("٣٤x²") == ["٣", "٤", "x", "²"]
    @test words(" 12") == [" ", "1", "2"]
    @test words("a.1") == ["a", ".", "1"]

    # Byte-level vocabulary: every byte, the specials, "abcd" and the merge products "ab", "cd"; the
    # merges build "ab" and "cd" but nothing joins them.
    function vocab(pre; extra = Dict{String, Any}())
        tokens = ["<s>", "</s>"]
        types = Int32[3, 3]
        for c in AnviLLM.BYTE_CHARS
            push!(tokens, string(c))
            push!(types, 1)
        end
        append!(tokens, ["ab", "cd", "abcd", "12"])
        append!(types, Int32[1, 1, 1, 1])
        md = Dict{String, Any}(
            "tokenizer.ggml.model" => "gpt2", "tokenizer.ggml.pre" => pre,
            "tokenizer.ggml.tokens" => tokens, "tokenizer.ggml.token_type" => types,
            "tokenizer.ggml.merges" => ["a b", "c d"], "tokenizer.ggml.bos_token_id" => UInt32(0),
            "tokenizer.ggml.eos_token_id" => UInt32(1),
        )
        return GGUFTokenizer(merge(md, extra)), tokens
    end
    for pre in ("pixtral", "tekken")
        tok, tokens = vocab(pre)
        id(s) = Int32(findfirst(==(s), tokens) - 1)
        @test tok.pre == AnviLLM.PRE_TEKKEN
        @test tokenize(tok, "12345"; add_special = false) == id.(["1", "2", "3", "4", "5"])
        @test tokenize(tok, "abcd"; add_special = false) == [id("abcd")]
        @test tokenize(tok, "abcd") == [id("<s>"), id("abcd")]
    end
    # The same vocabulary without `ignore_merges` builds "ab" and "cd".
    tok, tokens = vocab("llama4")
    @test tokenize(tok, "abcd"; add_special = false) == Int32[findfirst(==("ab"), tokens) - 1, findfirst(==("cd"), tokens) - 1]
    # A digit-run word starting a split needs no count: the same ids after a special token.
    tok, tokens = vocab("pixtral")
    @test tokenize(tok, "</s>123"; parse_special = true, add_special = false) == Int32[1, [findfirst(==(string(c)), tokens) - 1 for c in "123"]...]
end

@testitem "pixtral BOS follows add_bos_token (synthetic)" begin
    using AnviLLM

    function vocab(extra)
        tokens = ["<s>", "</s>"]
        types = Int32[3, 3]
        for c in AnviLLM.BYTE_CHARS
            push!(tokens, string(c))
            push!(types, 1)
        end
        md = Dict{String, Any}(
            "tokenizer.ggml.model" => "gpt2", "tokenizer.ggml.pre" => "pixtral",
            "tokenizer.ggml.tokens" => tokens, "tokenizer.ggml.token_type" => types,
            "tokenizer.ggml.merges" => String[], "tokenizer.ggml.bos_token_id" => UInt32(0),
            "tokenizer.ggml.eos_token_id" => UInt32(1),
        )
        return GGUFTokenizer(merge(md, extra))
    end
    with_default = vocab(Dict{String, Any}())
    @test with_default.add_bos
    @test first(tokenize(with_default, "a")) == 0
    off = vocab(Dict{String, Any}("tokenizer.ggml.add_bos_token" => false))
    @test !off.add_bos
    @test first(tokenize(off, "a")) != 0
    on = vocab(Dict{String, Any}("tokenizer.ggml.add_bos_token" => true))
    @test first(tokenize(on, "a")) == 0
end

@testitem "inkling2 tokenizer: GPT-4o words, whole words before merges, no BOS (synthetic)" begin
    using AnviLLM

    # Byte-level vocabulary: every byte, one special and the tokens "ba" and "qz"; the one merge makes "qz"
    # and nothing builds "ba".
    function vocab(pre; extra = Dict{String, Any}())
        tokens = ["<|eos|>"]
        types = Int32[3]
        for c in AnviLLM.BYTE_CHARS
            push!(tokens, string(c))
            push!(types, 1)
        end
        append!(tokens, ["ba", "qz"])
        append!(types, Int32[1, 1])
        md = Dict{String, Any}(
            "tokenizer.ggml.model" => "gpt2", "tokenizer.ggml.pre" => pre,
            "tokenizer.ggml.tokens" => tokens, "tokenizer.ggml.token_type" => types,
            "tokenizer.ggml.merges" => ["q z"], "tokenizer.ggml.eos_token_id" => UInt32(0),
        )
        return GGUFTokenizer(merge(md, extra)), tokens
    end
    tok, tokens = vocab("inkling2")
    id(s) = Int32(findfirst(==(s), tokens) - 1)
    @test tok.pre == AnviLLM.PRE_LLAMA4
    @test !tok.add_bos
    @test tokenize(tok, "ba") == [id("ba")]
    @test tokenize(tok, "qz") == [id("qz")]
    # " ba" is not a token: the word is cut into bytes, a space being 'Ġ'.
    @test tokenize(tok, "ba ba") == [id("ba"), id(string(AnviLLM.BYTE_CHARS[0x20 + 1])), id("b"), id("a")]
    # The same vocabulary under llama4 has no whole-word step: "ba" falls to its bytes.
    other, _ = vocab("llama4")
    @test tokenize(other, "ba") == [id("b"), id("a")]
    @test tokenize(tok, "ba<|eos|>"; parse_special = true) == [id("ba"), id("<|eos|>")]
    # BOS follows tokenizer.ggml.add_bos_token alone.
    withbos, _ = vocab("inkling2"; extra = Dict{String, Any}("tokenizer.ggml.add_bos_token" => true, "tokenizer.ggml.bos_token_id" => UInt32(0)))
    @test tokenize(withbos, "ba") == [id("<|eos|>"), id("ba")]
end

@testitem "chunk_bounds keeps '/' after a newline run in the previous chunk for the Tekken and llama4 pre-tokenizers (synthetic)" begin
    using AnviLLM
    s = Vector{UInt8}("aaaaaaaaaaa\n/bbbbb\ncddddd")
    # The cut falls after the newline at 12 for qwen35, but "\n/" is one word of punctuation for the others.
    @test AnviLLM.chunk_bounds(s, 2, AnviLLM.SCHEME_BYTE_LEVEL, AnviLLM.PRE_QWEN35) == [1, 13, 26]
    for pre in (AnviLLM.PRE_TEKKEN, AnviLLM.PRE_TEKKEN_NUM3, AnviLLM.PRE_LLAMA4)
        @test AnviLLM.chunk_bounds(s, 2, AnviLLM.SCHEME_BYTE_LEVEL, pre) == [1, 20, 26]
    end
end
