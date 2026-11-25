# --- DRY sequence breakers as token sequences -----------------------------------------------

# Longest breaker llama.cpp's DRY keeps, in bytes, and longest token sequence after the first
# token of a breaker's tokenization.
const DRY_MAX_BREAKER_BYTES = 40
const DRY_MAX_TAIL_TOKENS = 20
# Most distinct breakers DRY keeps (`LLAMA_DRY_MAX_SEQ_BREAKERS`).
const DRY_MAX_BREAKERS = 64

"""
    dry_breakers(tok::GGUFTokenizer, strings) -> Vector{Pair{Int32, Vector{Int32}}}

The sequence breakers of DRY for the breaker texts `strings`, as llama.cpp's `llama_sampler_init_dry`
finds them: for every token whose text contains a breaker, the token with no tail (it is a breaker by
itself), and for every token whose text ends in the start of a breaker, the token with the
tokenization of the rest of the breaker as its tail (at most $DRY_MAX_TAIL_TOKENS tokens). Empty
breakers are skipped, longer ones cut to $DRY_MAX_BREAKER_BYTES bytes, and repeated ones used once; after $DRY_MAX_BREAKERS distinct breakers the rest are ignored.
"""
function dry_breakers(tok::GGUFTokenizer, strings)
    found = Dict{Int32, Vector{Vector{Int32}}}()
    order = Int32[]
    add!(t, tail) = push!(get!(() -> (push!(order, t); Vector{Int32}[]), found, t), tail)
    texts = [text_of(tok, Int32(t)) for t in 0:(tok.nvocab - 1)]
    seen = Set{Vector{UInt8}}()
    for s in strings
        b = collect(codeunits(String(s)))
        isempty(b) && continue
        length(b) > DRY_MAX_BREAKER_BYTES && resize!(b, DRY_MAX_BREAKER_BYTES)
        b in seen && continue
        # Each distinct breaker costs a scan of the vocabulary; breakers past the limit are ignored.
        length(seen) >= DRY_MAX_BREAKERS && break
        push!(seen, b)
        overlapping_sequences!(add!, found, tok, texts, b)
    end
    return Pair{Int32, Vector{Int32}}[t => tail for t in order for tail in found[t]]
end

# The text of token `t`, with special tokens as llama.cpp prints them for DRY.
text_of(tok::GGUFTokenizer, t::Int32) = detokenize!(UInt8[], tok, (t,); special = true)

# `get_overlapping_token_sequences` of llama.cpp for the breaker bytes `str`.
function overlapping_sequences!(add!, found, tok::GGUFTokenizer, texts, str::Vector{UInt8})
    str_len = length(str)
    for t in Int32(0):Int32(tok.nvocab - 1)
        word = texts[t + 1]
        if !isnothing(findfirst(str, word))
            add!(t, Int32[])
            continue
        end
        pos = findnext(==(str[1]), word, 1)
        while !isnothing(pos)
            matches = true
            i = 1
            while i < str_len && i + pos - 1 < length(word)
                if word[pos + i] != str[i + 1]
                    matches = false
                    break
                end
                i += 1
            end
            if matches
                rest = String(str[(i + 1):end])
                tail = tokenize(tok, rest; parse_special = false, add_special = false)
                length(tail) > DRY_MAX_TAIL_TOKENS && resize!(tail, DRY_MAX_TAIL_TOKENS)
                any(==(tail), get(found, t, Vector{Int32}[])) || add!(t, tail)
            end
            pos = findnext(==(str[1]), word, pos + 1)
        end
    end
    return nothing
end
