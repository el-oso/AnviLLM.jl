# Writes test/data/llama4_tokenizer_ref.txt: llama.cpp's token ids, from its `llama-tokenize`
# tool, for a `tokenizer.ggml.pre == "llama4"` GGUF, with and without special-token parsing,
# in the format of tokenizer_reference.jl. The cases are that script's `TOKENIZER_CASES` and
# `BYTE_LEVEL_CASES`, `LLAMA4_CASES` below, and `NFUZZ` random strings of valid UTF-8 drawn
# from `FUZZ_POOL` (seeded; the file records the strings themselves).
#
#   julia --startup-file=no bench/remeasure/llama4_tokenizer_reference.jl <llama-tokenize> <model.gguf> [out]
#
# With `--check <files...>` after the model instead, it compares AnviLLM's ids for each whole
# file (and for a large random-UTF-8 text) with llama-tokenize's and prints the mismatches.
include("tokenizer_reference.jl")

using Random

const LLAMA4_CASES = [
    "Hello WORLD HELLOworld HELLOWorld helloWORLD hELLO A a I'M I'm i'M DON'T don't Don'T",
    "'S 'll 'LL 'Ll 'lL 'Re 'rE 'VE 've 'D 'M 'T x'S X'S x'sx X'Ll 'x '' ''s ' s",
    "it’s don’t CAN’T ‘quoted’ “double” it's’ ’s ’S",
    "Émile ÉCOLE éCOLE École ÀBC àbc ÆØÅ æøå ẞ ß ǅungla ǈ Ǆ İstanbul ΣΊΣΥΦΟΣ σίσυφος",
    "日本ABC 日本abc ABC日本 abc日本 ABCé ABCÉ Éabc ÉABC aÉb AÉB 中a 中A 中'S Ä'll",
    "e\u0301 E\u0301 E\u0301T e\u0301t \u0301abc a\u0301\u0301b  \u0301x !\u0301x \u0301\u0301 1\u0301 x\u0308\u0304y",
    "1 12 123 1234 12345 123456 1234567 12345678 123456789 1234567890 12345678901234567890",
    "3.14159 -0.5e-10 1,234,567 ١٢٣٤٥ ٣x ½¼ 1½ ²³ x² ⅷ 12٣45 ①②③ 0x1F 1_000_000 v1.2.3",
    "a1b2c3 abc123def 123abc ABC123 x12345y 99bottles",
    "  two spaces\n\n\nthree newlines\r\n\r\nCRLF\r\rCR\t\ttabs \t mixed\n \n \n end",
    "trailing spaces   ",
    "trailing newline\n",
    "trailing mixed \n \t ",
    "   ",
    "\n\n\n",
    " \n",
    "\t",
    "\r\n",
    "a\n/b\n//c !\n/d !/\n/ e\n\r/f /\n/",
    "!!! ??? ... --- === *** ### @@@ \$\$\$ %%% ^^^ &&& ((( ))) [[[ ]]] {{{ }}} ||| ~~~ ``` ;;; ::: ,,, <<< >>>",
    "!a !A !1 ! a  !a \t!a .Hello ,world \"quoted\" (paren) [bracket] {brace} #tag @user \$5",
    " !a  !!a .\n.\n\n./path/to/file.jl https://example.org/a/b?c=d#e",
    "👍🏽 👍🏿x 👨‍👩‍👧‍👦 🏳️‍🌈 🇯🇵🇫🇷 ❤️‍🔥 👩🏽‍💻 a👍b 1👍2 👍'S",
    "\u00a0nbsp\u00a0\u00a0x\u3000ideo\u2003em \u2028ls\u2029ps\u0085nel \u200bzwsp \ufeffbom \u180emvs",
    "x\x1cy\x1dz\x1e\x1f \x0bv\x0cf \x01\x02\x7f \x00nul",
    "مرحبا بالعالم الْعَرَبِيَّة हिन्दी नमस्ते दुनिया ক্ষ বাংলা தமிழ் ไทย ภาษาไทย 한국어 문장",
    "Привет, МИР! Мир'S ПРИВЕТмир приветМИР",
    "<|begin_of_text|><|header_start|>user<|header_end|>\n\nHi there<|eot|>",
    "<|start|>assistant<|message|>Hello<|eom|><|end_of_text|>",
    "<|image_start|><|image|><|patch|><|patch|><|image_end|><|vid_start|><|video|><|vid_frame_separator|><|vid_end|>",
    "<|reserved_special_token_2|> <|reserved_special_token_2047|> <|reserved_special_token_2048|> <|finetune_right_pad|>",
    "<|eot <|eot|x <|begin_of_text| <|<|eot|>|> < |eot|>",
    "x<|eot|>y <|eot|> z\n<|eot|>\n",
    "def f(x):\n    return x  # comment\n\n\n\nclass A:\n\tpass\n",
    "for (i, x) in pairs(v)\n    s += x^2 / i  # ∑\nend\n",
    "SELECT * FROM t WHERE a='b' AND c<>'d';",
    "{\"a\":1,\"b\":[true,false,null],\"c\":\"\\u00e9\"}",
]

# Characters the fuzz strings are drawn from, grouped so that every class of the pattern
# and the boundaries between them come up often.
const FUZZ_POOL = [
    collect("abcxyzABCXYZ"), collect("0123456789"), collect("     \t\n\n\r"), collect("'''"),
    collect("!?.,;:-_/\\\"()[]{}<>|@#\$%^&*~`+="), collect("sStTmMdDlLrReEvV"),
    collect("éÉßÆæΩωЖжİıǅ"), collect("日本中文한국"), ['\u0301', '\u0308', '\u093f', '\u094d', '\u0915', '\u0930'],
    collect("٣٤½²①"), ['\u00a0', '\u3000', '\u2028', '\u0085', '\u2003', '\u200b', '\ufeff'],
    collect("👍👨👩👧🏽🏿❤🇫🇷"), ['\u200d', '\ufe0f'], collect("€©™’‘“”…—–"),
    ['\x01', '\x0b', '\x0c', '\x1c', '\x1f', '\x7f'],
]
const NFUZZ = 400

function fuzz_char(rng)
    rand(rng) < 0.05 || return rand(rng, rand(rng, FUZZ_POOL))
    # any scalar value outside the surrogates
    while true
        c = rand(rng, 0x01:0x0010ffff)
        0xd800 <= c <= 0xdfff || return Char(c)
    end
    return
end
fuzz_string(rng, n) = String([fuzz_char(rng) for _ in 1:n])
fuzz_cases(seed = 0x6c6c616d) = (rng = Xoshiro(seed); [fuzz_string(rng, rand(rng, 1:80)) for _ in 1:NFUZZ])

function llama_ids(tool, gguf, text, parse_special)
    path = tempname()
    write(path, text)
    flags = parse_special ? String[] : ["--no-parse-special"]
    out = readchomp(pipeline(`$tool -m $gguf -f $path --ids --no-escape --log-disable $flags`; stderr = devnull))
    rm(path)
    s = strip(out, ['[', ']'])
    return isempty(s) ? Int32[] : parse.(Int32, split(s, ", "))
end

function write_reference(tool, gguf, out = joinpath(@__DIR__, "..", "..", "test", "data", "llama4_tokenizer_ref.txt"))
    cases = [TOKENIZER_CASES; BYTE_LEVEL_CASES; LLAMA4_CASES; fuzz_cases()]
    mkpath(dirname(out))
    open(out, "w") do io
        for text in cases, ps in (0, 1)
            println(io, ps, '\t', escape_string(text), '\t', join(llama_ids(tool, gguf, text, ps == 1), ','))
        end
    end
    println("wrote ", 2 * length(cases), " cases to ", out)
    return nothing
end

# AnviLLM against llama-tokenize on whole files and on a random text of `nbig` strings.
function check(tool, gguf, files; nbig = 40_000)
    @eval using AnviLLM, GGUFForge
    tok = Base.invokelatest(AnviLLM.GGUFTokenizer, Base.invokelatest(GGUFForge.read_gguf, gguf))
    rng = Xoshiro(0x62696766)
    texts = [(f, read(f, String)) for f in files]
    push!(texts, ("random UTF-8", join((fuzz_string(rng, rand(rng, 1:200)) for _ in 1:nbig), "")))
    bad = 0
    for (name, text) in texts, ps in (false, true)
        ours = Base.invokelatest(AnviLLM.tokenize, tok, text; parse_special = ps)
        ref = llama_ids(tool, gguf, text, ps)
        ok = ours == ref
        bad += !ok
        if !ok
            i = something(findfirst(k -> k > length(ours) || k > length(ref) || ours[k] != ref[k], 1:max(length(ours), length(ref))), 0)
            println("MISMATCH ", name, " parse_special=", ps, " at id ", i, ": ours ", ours[max(1, i - 3):min(end, i + 3)], " llama.cpp ", ref[max(1, i - 3):min(end, i + 3)])
        end
    end
    println(length(texts), " texts x 2 modes, ", bad, " mismatches, ", sum(t -> ncodeunits(t[2]), texts), " bytes")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) >= 3 && ARGS[3] == "--check"
        exit(check(ARGS[1], ARGS[2], ARGS[4:end]) > 0 ? 1 : 0)
    else
        write_reference(ARGS[1], ARGS[2], get(ARGS, 3, joinpath(@__DIR__, "..", "..", "test", "data", "llama4_tokenizer_ref.txt")))
    end
end
