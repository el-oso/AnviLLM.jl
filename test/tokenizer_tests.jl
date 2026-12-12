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

@testitem "qwen35 tokenizer matches llama.cpp (Qwen3.8-27B, real GGUF)" tags = [:real_model] begin
    using AnviLLM, GGUFForge

    const QWEN = "/home/el_oso/Documents/claude/ornith15/models/Qwen3.8-27B-pi-Q4_K_M.gguf"
    const ORNITH = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-35B-Q4_K_M.gguf"

    f = read_gguf(QWEN)
    tok = GGUFTokenizer(f)
    @test !tok.add_bos

    # Reference ids from llama.cpp's llama_tokenize, written by
    # bench/remeasure/tokenizer_reference.jl.
    cases = Tuple{Bool, String, Vector{Int32}}[]
    for line in eachline(joinpath(@__DIR__, "data", "qwen35_tokenizer_ref.txt"))
        ps, txt, ids = split(line, '\t'; limit = 3)
        push!(cases, (ps == "1", unescape_string(txt), isempty(ids) ? Int32[] : parse.(Int32, split(ids, ','))))
    end
    @test length(cases) == 102
    for (parse_special, text, ref) in cases
        @test tokenize(tok, text; parse_special) == ref
    end
    # Twice more, with the piece caches now holding every case; no BOS is added.
    for (parse_special, text, ref) in cases
        @test tokenize(tok, text; parse_special) == ref
        @test tokenize!(Int32[7], tok, text; parse_special) == [Int32(7); ref]
    end

    # Text survives a round trip (invalid UTF-8 is tokenized as U+FFFD). Control tokens
    # are printed only with `special = true`; user-defined tokens such as <think> always.
    for (parse_special, text, _) in cases
        (parse_special || !isvalid(text)) && continue
        @test detokenize(tok, tokenize(tok, text)) == text
    end
    chat = "<|im_start|>user\nHi<|im_end|>"
    ids = tokenize(tok, chat; parse_special = true)
    @test ids == Int32[248045, 846, 198, 12675, 248046]
    @test detokenize(tok, ids) == "user\nHi"
    @test detokenize(tok, ids; special = true) == chat
    @test detokenize(tok, tokenize(tok, "<think>x</think>")) == "<think>x</think>"
    @test_throws "token id 248320 is outside the vocabulary (0:248319)" detokenize(tok, Int32[248320])

    @test is_eog(tok, Int32(248046))    # <|im_end|>
    @test is_eog(tok, Int32(248044))    # <|endoftext|>
    @test !is_eog(tok, Int32(248045))   # <|im_start|>
    @test !is_eog(tok, Int32(9419))

    # Chunked tokenizing (texts of 1 MiB or more, one chunk per task) gives the
    # single-task ids, whatever the thread count.
    big = join((c[2] for c in cases if isvalid(c[2])), "\n")^400
    @test ncodeunits(big) >= AnviLLM.PARALLEL_MIN_BYTES
    serial = AnviLLM.tokenize_range!(Int32[], tok, AnviLLM.BPEWorkspace(tok), codeunits(big), 1, ncodeunits(big), false)
    @test AnviLLM.tokenize_parallel!(Int32[], tok, codeunits(big), false) == serial
    @test tokenize(tok, big) == serial

    # Another model with this vocabulary scheme.
    tok2 = GGUFTokenizer(read_gguf(ORNITH))
    for (parse_special, text, ref) in cases
        @test tokenize(tok2, text; parse_special) == ref
    end

    # The scheme comes from the metadata; an unknown one is an error, not a guess.
    md = copy(f.metadata)
    md["tokenizer.ggml.pre"] = "llama-bpe"
    @test_throws "AnviLLM has no pre-tokenizer for tokenizer.ggml.pre = \"llama-bpe\" (tokenizer.ggml.model = \"gpt2\")" GGUFTokenizer(md)
    md["tokenizer.ggml.model"] = "t5"
    @test_throws "AnviLLM has no tokenizer for tokenizer.ggml.model = \"t5\"" GGUFTokenizer(md)
end

@testitem "AbstractTokenizer contract: StrictMode, byte-level BPE (Qwen3.8-27B, real GGUF)" tags = [:real_model] begin
    using AnviLLM, GGUFForge, StrictMode

    const QWEN = "/home/el_oso/Documents/claude/ornith15/models/Qwen3.8-27B-pi-Q4_K_M.gguf"

    tok = GGUFTokenizer(read_gguf(QWEN))
    text = "It is a truth universally acknowledged, that a single man in possession of a good fortune, " *
        "must be in want of a wife.\n<|im_start|>user\nfunction fib(n::Int)\n    n < 2 && return n\nend\n" *
        "日本語のテキスト, 👍🏽, naïve — and a run of spaces:          end. It's 'quoted'.<think>"
    ids = tokenize(tok, text; parse_special = true)
    out = sizehint!(Int32[], 2 * length(ids))
    buf = sizehint!(UInt8[], 2 * ncodeunits(text))
    # Warm: the caches hold the text's pieces and the buffers have room.
    tokenize!(empty!(out), tok, text; parse_special = true)
    detokenize!(empty!(buf), tok, ids)

    @test StrictMode.assert_enabled()
    # Type stability gates (throws); allocations are measured below (see the gemma4 item).
    @verify_strict GGUFTokenizer begin
        tokenize!(empty!(out), tok, text; parse_special = true)
        detokenize!(empty!(buf), tok, ids)
        is_eog(tok, Int32(248046))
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

@testitem "byte-level word splitter: block masks agree with the scalar splitter" tags = [:real_model] begin
    using AnviLLM, GGUFForge, Random

    const QWEN = "/home/el_oso/Documents/claude/ornith15/models/Qwen3.8-27B-pi-Q4_K_M.gguf"

    tok = GGUFTokenizer(read_gguf(QWEN))
    ws = AnviLLM.BPEWorkspace(tok)
    # Word ends from `fill_words!` (block masks where they decide, else `word_end`)
    function block_ends(v, a, b)
        ends = Int[]
        scan = AnviLLM.WordScan(a)
        GC.@preserve v ws begin
            src, icache = AnviLLM.RawVec(v), AnviLLM.InlineView(ws)
            while true
                n, scan = AnviLLM.fill_words!(ws.batch, scan, src, b, icache)
                iszero(n) && break
                append!(ends, (ws.batch[j + 1].start for j in 1:n))
            end
        end
        return ends
    end
    function scalar_ends(v, a, b)
        ends = Int[]
        pos = a
        GC.@preserve v while pos <= b
            pos = AnviLLM.word_end(AnviLLM.RawVec(v), pos, b)
            push!(ends, pos)
        end
        return ends
    end
    # Alphabets that stress each rule: contractions, whitespace runs with and without
    # newlines, punctuation followed by letters and newlines, and non-ASCII characters.
    alphabets = [
        codeunits("aZq 0 9.,(\"'\n\r\t\v\f -_sStTlLdDeErRvVmM"), codeunits("abc  \n\n'.,;"),
        codeunits("aaaa bbbb cc  .\n'sdmtllvere"), codeunits("aZq 0 9.,(\"'\n\r\t -_sStT\u00e9\u3000\u0301"),
        codeunits("    \n\n\t x"),
    ]
    function check_random(ntrials)
        rng = Xoshiro(11)
        tried = 0
        for t in 1:ntrials
            v = rand(rng, alphabets[mod1(t, length(alphabets))], rand(rng, 1:700))
            s = String(copy(v))
            a = rand(rng, 1:min(length(v), 9))
            b = rand(rng, max(a, length(v) - 70):length(v))
            (isvalid(s) && isvalid(s, a) && (b == length(v) || isvalid(s, b + 1))) || continue
            tried += 1
            @test block_ends(v, a, b) == scalar_ends(v, a, b)
        end
        return tried
    end
    @test check_random(4000) > 2000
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
