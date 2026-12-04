# Writes a tokenizer reference file: llama.cpp's token ids for each case in
# `TOKENIZER_CASES` (and, for byte-level vocabularies, `BYTE_LEVEL_CASES`), with and without
# special-token parsing. One line per case and mode:
# `<parse_special 0|1>\t<escape_string(text)>\t<comma-separated ids>`.
#
# `tokenize_ref` is built from `tokenize_ref.cpp` in this directory.
#
#   julia --startup-file=no bench/remeasure/tokenizer_reference.jl <tokenize_ref> <model.gguf> [out] [byte-level]
#
# `out` defaults to test/data/gemma4_tokenizer_ref.txt; a fourth argument adds `BYTE_LEVEL_CASES`
# (test/data/qwen35_tokenizer_ref.txt was written with it, for a qwen35 GGUF); `qwen4` adds
# `qwen4_cases()` (test/data/qwen4_tokenizer_ref.txt, from a qwen4exp GGUF without split keys: llama.cpp
# loads every shard otherwise, even vocab only).
const TOKENIZER_CASES = [
    "",
    " ",
    "a",
    "Hello world",
    " Hello world ",
    "Hello  world   with    runs     of spaces",
    "\n", "\n\n", "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
    "line one\nline two\n\nline four\r\nwindows line\rcarriage",
    "\ttabs\t\tand\t\t\tmore tabs",
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
    "Le français n'est pas si difficile : « guillemets », œuvre, naïve, Noël.",
    "日本語のテキストと中文文本，还有한국어 문장.",
    "مرحبا بالعالم — Привет, мир! Γειά σου κόσμε. नमस्ते दुनिया",
    "Emoji: 👍🏽 👨‍👩‍👧‍👦 🇫🇷 ❤️ 🦀🐍🟣",
    "combining: é ä ñ; zero width:​|‍|; nbsp: ; private use: ",
    "math: ∀x ∈ ℝ, x² ≥ 0; ∑ᵢ αᵢ βᵢ ≈ ∫₀^∞ e^{-t} dt",
    "function fib(n::Int)\n    n < 2 && return n\n    return fib(n - 1) + fib(n - 2)\nend\n",
    "#include <stdio.h>\nint main(void) { printf(\"%d\\n\", 42); return 0; }\n",
    "{\"key\": [1, 2.5e-3, null, true], \"nested\": {\"a\": \"b\"}}",
    "URLs: https://example.com/path?q=1&r=2#frag and emails a.b@c.org",
    "numbers 0 1 12 123 1234 12345 123456789 3.14159 -42 1e10 0xFF",
    "<|turn>user\nWhat is 2+2?<turn|>\n<|turn>model\n",
    "<bos><eos><pad><unk><mask>",
    "<|tool_call>call:f{}<tool_call|><|\"|>quoted<|\"|>",
    "<unused0> <unused1>[multimodal]</s>",
    "<|tool_response>x<tool_response|> </s> <eos><turn|>",
    "<|tur n> <|turn <turn| <0x41> <0x0A>",
    "▁ already has the space marker ▁▁",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "ab"^60,
    "  leading spaces then\n  indented\n\t\ttabbed\n",
    String(UInt8[0x61, 0xff, 0x62, 0xc3, 0x28, 0x63, 0xe2, 0x82]),
    # overlong encodings of 'A', '/' and U+0000, a lone continuation byte, a truncated
    # 4-byte sequence, and a lead byte before a space
    String(UInt8[0x78, 0xc1, 0x81, 0x20, 0xe0, 0x80, 0xaf, 0x20, 0xc0, 0x80, 0x79, 0x80, 0xf0, 0x9f, 0x98, 0x20, 0xc3, 0x20, 0x7a]),
]

# Cases for the byte-level pre-tokenizers (contractions, digits, marks, whitespace runs
# around newlines, punctuation runs, non-ASCII whitespace, Qwen special tokens).
const BYTE_LEVEL_CASES = [
    "don't DON'T they'LL go it'S he'Ll we'Ve THEY'RE 'sound 'lx 'hello x'0 'ſ it'ſ fine",
    "I'm you'd we'll she's 's 't 're 've 'm 'll 'd '",
    "123 1234567 3rd abc1234def 1٢3x ١٢٣٤٥ ½ ⅷ ²",
    "hello, world! hi!\n\ndef hi !!\n\ndef  !!! a-b a - b ... price: \$5.99!",
    "hello\nhello \nhello \nx hello\n x hello  \n\n  x \n\n x  x \t",
    "  \n  hello\r\nhello a\r\n a\r\n  a\n \n a \n \t \n\n\n\t",
    "\u00a0word\u3000ideographic\u2003em\u2028line\u2029para\u0085next \u200b zero-width",
    "café cafe\u301 de\u301composed \u301leading \u301\u301two  \u301abc \t\u301abc !\u301 !\u301! !!\u301x 1\u301 2 '\u301s",
    "देवनागरी में परीक्षण अंग्रेज़ी టెస్ట్ తెలుగు עִבְרִית נִקּוּד الْعَرَبِيَّة a\u20ddb \u20dd",
    "\x01\x02 control\x7f del \ttab\x0bvtab\x0cff\x1cfs",
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello<|endoftext|>",
    "<tool_call>\n{\"name\": \"f\"}\n</tool_call><|vision_start|><|image_pad|><|vision_end|>[PAD248077]",
    "<|im_start <|im_end| <think <|fim_prefix|>x<|fim_suffix|>y<|fim_middle|>",
    "    def f(x):\n        return x  # comment\n\n\n\nclass A:\n\tpass\n",
    " "^40 * "x" * "\n"^7 * "\t"^5 * "y",
    "a" * "\u0301"^20 * " " * "!"^50 * "\n\r\n\r",
]

# Cases for Qwen4's byte-level vocabulary (ignore_merges): chat-template text, whole-word
# tokens, long runs, code, CJK, emoji, numbers and chunks of this repository's own text.
function qwen4_cases()
    root = joinpath(@__DIR__, "..", "..")
    chunks = [first(read(joinpath(root, f), String), n) for (f, n) in (("DESIGN.md", 3000), ("src/rope.jl", 2500), ("FEATURE_GAPS.md", 2000))]
    return [
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "<|im_start|>assistant\n<think>\nHmm</think><tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>",
        "<|im_start|>tool\n<tool_response>ok</tool_response><|im_end|><|endoftext|><|vision_start|><|image_pad|><|vision_end|>",
        "the quick brown fox jumps over the lazy dog; The Quick Brown Fox. THE QUICK",
        "internationalization antidisestablishmentarianism Konstantinopel supercalifragilistic",
        "def f(x):\n    return [i**2 for i in range(10) if i % 2 < 1]  # evens\n",
        "fn main() -> Result<(), Box<dyn std::error::Error>> { let v: Vec<u8> = vec![0; 1 << 20]; Ok(()) }",
        "SELECT a.id, COUNT(*) FROM t a JOIN u b ON a.id = b.id WHERE a.x >= 10 GROUP BY a.id;",
        "你好，世界！今天天气很好。我们去公园散步吧。東京都千代田区、こんにちは。안녕하세요 여러분",
        "😀😃😄😁 🧑🏽‍💻 🏳️‍🌈 ✌️ 1️⃣ 🇯🇵🇺🇸",
        "0 00 000 0000 00000 1234567890123 3.14159265358979 1,000,000 2026-12-04T19:45:04Z",
        "  \n\n   \t\t \r\n\r\n          x           y",
        "x"^500, " "^300, "\n"^64, "ab "^100, "日本"^100,
        chunks...,
    ]
end

function main(tool, gguf, out = joinpath(@__DIR__, "..", "..", "test", "data", "gemma4_tokenizer_ref.txt"), byte_level = false)
    cases = byte_level == "qwen4" ? filter(isvalid, [TOKENIZER_CASES; BYTE_LEVEL_CASES; qwen4_cases()]) :
        byte_level ? [TOKENIZER_CASES; BYTE_LEVEL_CASES] : TOKENIZER_CASES
    mkpath(dirname(out))
    open(out, "w") do io
        for text in cases, ps in (0, 1)
            path = tempname()
            write(path, text)
            ids = parse.(Int32, split(readchomp(`$tool $gguf $path $ps`)))
            rm(path)
            println(io, ps, '\t', escape_string(text), '\t', join(ids, ','))
        end
    end
    println("wrote ", 2 * length(cases), " cases to ", out)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2], get(ARGS, 3, joinpath(@__DIR__, "..", "..", "test", "data", "gemma4_tokenizer_ref.txt")), length(ARGS) >= 4 && (ARGS[4] == "qwen4" ? "qwen4" : true))
end
