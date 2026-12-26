# The token ids of a unit of at most 15 bytes. `key` holds the length in its low byte and
# the bytes above it (0 marks a free slot); `n` is the number of ids. In the tokenizer's
# seed (at most 3 ids) they are `t1:t3`; in a workspace's table `t1` is their offset in
# the workspace's `arena`.
struct CachedPiece
    key::UInt128
    n::Int32
    t1::Int32
    t2::Int32
    t3::Int32
end

# A piece of more than 15 bytes: its bytes at `lbytes[boff:(boff + nbytes - 1)]` and its
# ids at `lids[ioff:(ioff + nids - 1)]` of the workspace; nbytes 0 marks a free slot.
struct LongPiece
    hash::UInt64
    boff::Int32
    nbytes::Int32
    ioff::Int32
    nids::Int32
end

"""
    HugeVector{T}(x, n)

A `Vector{T}` of `n` copies of `x` (`.v`) for tables probed at random. On Linux it lives in
a private anonymous memory mapping, 2 MiB-aligned and advised to use transparent huge
pages, so that random probes rarely miss the TLB; a finalizer releases the mapping.
Elsewhere it is an ordinary `Vector`.
"""
mutable struct HugeVector{T}
    v::Vector{T}
    map::Ptr{Cvoid}
    maplen::Int
    function HugeVector{T}(x, n::Integer) where {T}
        Sys.islinux() || return new(fill(convert(T, x), n), C_NULL, 0)
        huge = 1 << 21
        len = n * sizeof(T) + huge
        # PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS (Linux values); pages start zeroed
        p = ccall(:mmap, Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t, Cint, Cint, Cint, Int64), C_NULL, len, 0x03, 0x22, -1, 0)
        p == Ptr{Cvoid}(typemax(UInt)) && throw(OutOfMemoryError())
        aligned = Ptr{Cvoid}((UInt(p) + huge - 1) & ~UInt(huge - 1))
        ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), aligned, n * sizeof(T), 14)  # MADV_HUGEPAGE
        v = unsafe_wrap(Vector{T}, Ptr{T}(aligned), n; own = false)
        all(iszero, reinterpret(UInt8, [convert(T, x)])) || fill!(v, x)
        h = new(v, p, len)
        return finalizer(h) do h
            ccall(:munmap, Cint, (Ptr{Cvoid}, Csize_t), h.map, h.maplen)
        end
    end
end

"""
    PieceTable

Open-addressed table of `CachedPiece`s in a `HugeVector`.
"""
mutable struct PieceTable
    buf::HugeVector{CachedPiece}
    slots::Vector{CachedPiece}
    n::Int                              # occupied slots
    function PieceTable(nslots::Integer)
        ispow2(nslots) || throw(ArgumentError(lazy"slot count $nslots is not a power of two"))
        buf = HugeVector{CachedPiece}(CachedPiece(0, 0, 0, 0, 0), nslots)
        return new(buf, buf.v, 0)
    end
end


# A mergeable pair of adjacent symbols. `key = rank << 32 | left` orders pairs as llama.cpp
# does: lowest rank first, then leftmost. Symbols only grow (by absorbing their right
# neighbor) or vanish, so the pair is unchanged while `left` is alive, `right` is still
# its neighbor and `right` still has id `rid`.
struct QueuedPair
    key::UInt64
    right::Int32
    rid::Int32
    merged::Int32
end

# A word of the current batch of `split_words_raw!`: its first byte, and for a word of at
# most 15 bytes its key (`batch_word`) and the first of its pair of inline-cache entries;
# for a longer word, `long_key` and slot 1.
struct BatchWord
    key::UInt128
    start::Int
    slot::Int
end

# An inline-cache entry: a word's key and its 0 to 4 ids. `v12` holds the count in bits
# 0:2, the first id in bits 8:31 and the second in bits 32:63; `v34` the third and fourth.
struct InlineEntry
    key::UInt128
    v12::UInt64
    v34::UInt64
end

"""
    BPEWorkspace(tok)

Per-task state of a tokenizer: BPE scratch, and the caches that map a unit's bytes to its
token ids. Units of at most 15 bytes are looked up in a direct-mapped front cache
(`front_keys`, `front_vals`), then in `table`, then in the tokenizer's shared `seed`, then
run through BPE; units of 16 to 31 bytes in a second front cache (`mid_keys`, `mid_vals`),
then in `long`, as are longer ones. Ids live in the `arena` (short units) or `lids` (long
ones), and every cached value is an (offset, length) slice of them. The byte-level scheme
looks words of at most 15 bytes up in `inline` first, whose entries hold the ids; see
`split_words_raw!`.
"""
mutable struct BPEWorkspace
    buf::Vector{UInt8}                  # a piece with ' ' written as '▁'
    decoded::Vector{UInt8}              # a fragment that is not valid UTF-8, after `push_codepoint!`
    id::Vector{Int32}                   # interned string id per symbol, -1 if none
    start::Vector{Int32}
    len::Vector{Int32}                  # bytes; 0 once merged into the symbol on its left
    prev::Vector{Int32}                 # 0 at the start of the piece
    next::Vector{Int32}                 # 0 at the end of the piece
    heap::Vector{QueuedPair}            # smallest key first
    rank::Vector{Int32}                 # per symbol: rank of the pair it starts, see `merge_small!`
    merged::Vector{Int32}
    scratch::Vector{Int32}              # ids of a piece that missed every cache
    # `bpe_short!`: symbol ids, pair ranks, and links (next at 1:SHORT_BPE_MAX, previous at
    # SHORT_BPE_MAX + 1:2SHORT_BPE_MAX)
    msym::Vector{Int32}
    mstart::Vector{Int32}
    mrank::Vector{UInt32}
    mlink::Vector{UInt8}
    front_keys::Vector{UInt128}         # direct-mapped by `front_index`; 0 = empty
    front_vals::Vector{UInt64}          # offset << 32 | length in `arena`
    mid_keys::Vector{NTuple{2, UInt128}} # units of 16 to 31 bytes, direct-mapped by `mid_index`
    mid_vals::Vector{UInt64}            # offset << 32 | length in `lids`
    table::PieceTable                   # entries: (key, length, offset in `arena`)
    arena::Vector{Int32}
    long::Vector{LongPiece}
    nlong::Int
    lbytes::Vector{UInt8}
    lids::Vector{Int32}
    # byte-level scheme (`split_words_raw!`): a batch of words, and a direct-mapped cache
    # of pairs of entries by `inline_slot`, used when `inline_on`
    batch::Vector{BatchWord}
    inline::Vector{InlineEntry}
    ishift::Int
    inline_on::Bool
    # the mappings behind front_keys, front_vals, mid_keys, mid_vals and inline
    front_bufs::Tuple{HugeVector{UInt128}, HugeVector{UInt64}, HugeVector{NTuple{2, UInt128}}, HugeVector{UInt64}, HugeVector{InlineEntry}}
    fshift::Int                         # 64 - log2 of the front arrays' length
    mshift::Int                         # 64 - log2 of the medium arrays' length
    budget::Int                         # bytes the learned caches may use, see `learned_bytes`
end

"""
    GGUFTokenizer(f::GGUFForge.GGUFFile)

The text tokenizer stored in a GGUF file's `tokenizer.ggml.*` metadata, producing the
same token ids as llama.cpp's `llama_tokenize`. The scheme follows the metadata:

- `tokenizer.ggml.model == "gemma4"`: BPE over raw UTF-8 with spaces written as `▁`, the
  text split only into runs of newlines and runs of everything else, and `<0xXX>` tokens
  for bytes that no token covers;
- `tokenizer.ggml.model == "gpt2"` with `tokenizer.ggml.pre == "qwen35"`: byte-level BPE
  (each byte a symbol, named by GPT-2's byte alphabet) within the words of llama.cpp's
  Qwen3.5 pre-tokenizer (`word_end`);
- `tokenizer.ggml.model == "gpt2"` with `tokenizer.ggml.pre == "qwen4"`: the same as qwen35, with
  llama.cpp's `ignore_merges`: a word that is a vocabulary token is that token;
- `tokenizer.ggml.model == "gpt2"` with `tokenizer.ggml.pre == "llama4"`: the same
  byte-level BPE within the words of llama.cpp's GPT-4o pattern (`word_end_llama4`);
- `tokenizer.ggml.model == "gpt2"` with `tokenizer.ggml.pre == "tekken-num3"`: byte-level BPE
  within the words of llama.cpp's Tekken pattern with numbers in right-aligned groups of
  three digits (`word_end_tekken_num3`), and `ignore_merges`;
- `tokenizer.ggml.model == "gpt2"` with `tokenizer.ggml.pre == "tekken"` or `"pixtral"`: the same
  with every digit a word of its own (`word_end_tekken`), and `ignore_merges`;
- `tokenizer.ggml.model == "gpt2"` with `tokenizer.ggml.pre == "inkling2"`: the same as llama4, with
  `ignore_merges`.

Throws `ArgumentError` for any other tokenizer model or pre-tokenizer. BOS (and EOS) are
added as llama.cpp adds them: always for gemma4, otherwise as `tokenizer.ggml.add_bos_token`
(`add_eos_token`) says.

All strings are interned to `Int32` ids when the tokenizer is built: vocabulary tokens
keep their token id, and strings that appear only in merges get ids after the
vocabulary. Tokenizing then compares and looks up integers only.

With gemma4's scheme, BPE never merges across two adjacent characters that are not
adjacent in any string a symbol can become, so the text can be cut there and each unit
tokenized on its own, which gives the same ids; it is cut at such boundaries before
spaces and common punctuation. With the byte-level scheme the units are the
pre-tokenizer's words. Each unit is looked up in caches of earlier results before running
BPE (see [`BPEWorkspace`](@ref)). Caches belong to workspaces that the tokenizer keeps
between calls, one per concurrently running call or task, so the tokenizer can be used
from several tasks at once.

See [`tokenize`](@ref) and [`detokenize`](@ref).
"""
struct GGUFTokenizer <: AbstractTokenizer
    scheme::UInt8                       # SCHEME_SPACE_MARKER or SCHEME_BYTE_LEVEL
    pre::UInt8                          # byte-level: PRE_QWEN35, PRE_LLAMA4, PRE_TEKKEN_NUM3 or PRE_TEKKEN; else PRE_NONE
    nvocab::Int32
    attr::Vector{UInt8}                 # ATTR_* flags per token id + 1
    eog::Vector{Int32}                  # tokens that end generation, sorted
    # merges: open addressing, slot = (left << 32 | right, rank << 32 | merged id)
    merges::Vector{NTuple{2, UInt64}}
    merges_buf::HugeVector{NTuple{2, UInt64}}   # the mapping behind `merges`
    # `merge_short!` (both schemes): symbols are numbered in merge order (`pair_compact`,
    # `pair_real`); the rank of each merge, or typemax(UInt32), of a pair of numbers below
    # 2^PAIR_DENSE_BITS sits in `pair_dense` at left << PAIR_DENSE_BITS | right, and that of
    # every pair in `pair_flat` (open addressing by `pair_slot`; slot = key << 21 | rank with
    # key = left << 21 | right, typemax(UInt64) free); `merge_result`: the number each rank
    # makes. Used when `short_bpe`.
    pair_dense::Vector{UInt32}
    pair_flat::Vector{UInt64}
    merge_result::Vector{Int32}
    pair_compact::Vector{Int32}         # id + 1 => its merge-order number
    pair_real::Vector{Int32}            # merge-order number + 1 => id
    pair_bufs::Tuple{HugeVector{UInt32}, HugeVector{UInt64}}
    short_bpe::Bool
    # Byte-level with `ignore_merges` (pre "qwen4", "tekken", "pixtral", "tekken-num3" or "inkling2"): the hash (`word_hash`) of the bytes of each
    # normal token => its id; a word that is a token is that token, whatever the merges say.
    # Empty otherwise.
    word_ids::Dict{UInt64, Int32}
    # adjacent character pairs (left id << 32 | right id) inside some interned string;
    # open addressing, EMPTY_KEY marks a free slot
    joins::Vector{UInt64}
    # the same relation for characters of class 1:N_CLASS (see `char_class`), as bits
    # (a - 1) * N_CLASS + b - 1 of a bitset
    joinbits::Vector{UInt64}
    class_id::Vector{Int32}             # character class => id or -1
    # bit (c0 << 8) | c1 set when a piece may end between ASCII bytes c0 and c1
    asciicuts::Vector{UInt64}
    chars::Dict{UInt64, Int32}          # id of each string of 2 to 4 bytes, keyed by `charkey`
    ascii::Vector{Int32}                # one-byte strings: byte value + 1 => id or -1
    newline_runs::Vector{Int32}         # "\n"^k => token id or -1
    # byte value + 1 => id of the token that stands for the byte when a BPE result is not a
    # token, or -1: "<0xXX>" (gemma4), or the byte's own one-byte token (byte-level)
    byte_token::Vector{Int32}
    byte_sym::Vector{Int32}             # byte-level: byte value + 1 => id of its character, or -1
    specials::Vector{Int32}             # token ids, longest text first
    special_firsts::Vector{UInt8}       # the distinct first bytes of specials ('<', '[', ...), sorted
    special_next::NTuple{4, UInt64}     # bitset of the second bytes of specials (all when one has one byte)
    bos::Int32
    eos::Int32
    add_bos::Bool
    add_eos::Bool
    pieces::Vector{UInt8}               # text of every token as decoded, concatenated
    pieceoff::Vector{Int32}
    # BPE of every normal token of at most 15 bytes (with ' ' for '▁') that gives at most
    # 3 tokens, read-only and shared by all workspaces; see `seed_pieces!`
    seed::Vector{CachedPiece}
    pool::Vector{BPEWorkspace}          # idle workspaces, see `take_workspace!`
    parts::Vector{Vector{Int32}}        # idle chunk buffers, see `take_parts!`
    workers::Vector{BPEWorkspace}       # workspaces of parallel calls, see `take_workers!`
    workers_busy::Base.RefValue{Bool}
    lock::ReentrantLock
end

const ATTR_NORMAL = 0x01
const ATTR_UNKNOWN = 0x02
const ATTR_CONTROL = 0x04
const ATTR_USER_DEFINED = 0x08
const ATTR_BYTE = 0x10

# Matched as whole tokens before BPE.
const ATTR_SPECIAL = ATTR_UNKNOWN | ATTR_CONTROL | ATTR_USER_DEFINED
# Matched in text only with `parse_special`, decoded only with `special`.
const ATTR_HIDDEN = ATTR_UNKNOWN | ATTR_CONTROL

# GGUF token_type => attribute, for the types that have one.
const TYPE_ATTR = Dict(1 => ATTR_NORMAL, 2 => ATTR_UNKNOWN, 3 => ATTR_CONTROL, 4 => ATTR_USER_DEFINED, 6 => ATTR_BYTE)

# Token texts that llama.cpp (`llama_vocab::impl::load`) treats as ending generation in
# any vocabulary; each also gets the control attribute, so it is matched in text only
# with `parse_special` and decoded only with `special`.
const EOG_TEXTS = Set(
    [
        "<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>",
        "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]",
        "<|end_of_text|>", "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>",
        "<｜end▁of▁sentence｜>", "[e~[",
    ]
)

# Byte length of the UTF-8 character starting with byte `b`, by its high four bits; a
# continuation or invalid lead byte counts as one character of length 1.
const UTF8_LEN = ntuple(i -> (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4)[((i - 1) >> 4) + 1], 256)

# How text becomes BPE symbols. Space marker (gemma4): spaces are written as '▁', the text
# is split at runs of newlines, symbols are UTF-8 characters. Byte level (GPT-2 family):
# the pre-tokenizer splits the text into words, and each byte of a word is a symbol named
# by its character in GPT-2's byte alphabet (`BYTE_CHARS`).
const SCHEME_SPACE_MARKER = 0x01
const SCHEME_BYTE_LEVEL = 0x02

# The byte-level scheme's pre-tokenizer.
const PRE_NONE = 0x00
const PRE_QWEN35 = 0x01
const PRE_LLAMA4 = 0x02
const PRE_TEKKEN_NUM3 = 0x03
const PRE_TEKKEN = 0x04

# Capacity of a hash table for `n` entries: a power of two at least 2n and `lo` (n may be 0).
table_size(n, lo) = max(lo, nextpow(2, max(1, 2n)))

include("tokenizer_unicode.jl")

# Code point classes for the byte-level pre-tokenizer, as llama.cpp's `unicode_cpt_flags`
# (`tokenizer_unicode.jl`): \p{L}, \p{M}, \p{N} and \s. CP_IN is set for every code point
# and clear past the end of the text, where llama.cpp's flags are all zero.
const CP_LETTER = 0x01
const CP_MARK = 0x02
const CP_NUMBER = 0x04
const CP_SPACE = 0x08
const CP_IN = 0x10
const CP_WORD = CP_LETTER | CP_MARK
const CP_STOP = CP_SPACE | CP_LETTER | CP_MARK | CP_NUMBER

# Class of each code point 0:0x10FFFF, at index code point + 1.
const CP_CLASS = let t = Vector{UInt8}(undef, 0x00110000)
    for k in eachindex(UNICODE_RANGE_STARTS)
        lo = Int(UNICODE_RANGE_STARTS[k])
        hi = k < lastindex(UNICODE_RANGE_STARTS) ? Int(UNICODE_RANGE_STARTS[k + 1]) - 1 : 0x0010ffff
        fill!(view(t, (lo + 1):(hi + 1)), UNICODE_RANGE_CLASSES[k] | CP_IN)
    end
    for w in UNICODE_WHITESPACE
        t[w + 1] |= CP_SPACE
    end
    t
end

# GPT-2's byte alphabet: byte b is written as the character BYTE_CHARS[b + 1] (printable
# Latin-1 bytes as themselves, the others as U+0100 onwards, in byte order).
const BYTE_CHARS = let c = Vector{Char}(undef, 256), n = 0
    for b in 0:255
        if 0x21 <= b <= 0x7e || 0xa1 <= b <= 0xac || 0xae <= b <= 0xff
            c[b + 1] = Char(b)
        else
            c[b + 1] = Char(256 + n)
            n += 1
        end
    end
    c
end
const BYTE_OF_CHAR = Dict(c => UInt8(b - 1) for (b, c) in pairs(BYTE_CHARS))

@inline function charkey(bytes, i, n)
    k = UInt64(n)
    for j in i:(i + n - 1)
        k = (k << 8) | bytes[j]
    end
    return k
end

GGUFTokenizer(f::GGUFForge.GGUFFile) = GGUFTokenizer(f.metadata)

# From the `tokenizer.ggml.*` entries of GGUF metadata.
function GGUFTokenizer(md::AbstractDict{String})
    model = get(md, "tokenizer.ggml.model", nothing)
    pre = get(md, "tokenizer.ggml.pre", nothing)
    scheme = if model == "gemma4"
        SCHEME_SPACE_MARKER
    elseif model == "gpt2" && (pre == "qwen35" || pre == "qwen4" || pre == "llama4" || pre == "tekken-num3" || pre == "tekken" || pre == "pixtral" || pre == "inkling2")
        SCHEME_BYTE_LEVEL
    elseif model == "gpt2"
        throw(ArgumentError(lazy"AnviLLM has no pre-tokenizer for tokenizer.ggml.pre = $(repr(pre)) (tokenizer.ggml.model = \"gpt2\")"))
    else
        throw(ArgumentError(lazy"AnviLLM has no tokenizer for tokenizer.ggml.model = $(repr(model))"))
    end
    pretok = pre == "qwen35" || pre == "qwen4" ? PRE_QWEN35 : pre == "llama4" || pre == "inkling2" ? PRE_LLAMA4 : pre == "tekken-num3" ? PRE_TEKKEN_NUM3 : pre == "tekken" || pre == "pixtral" ? PRE_TEKKEN : PRE_NONE
    tokens = md["tokenizer.ggml.tokens"]::Vector{String}
    types = md["tokenizer.ggml.token_type"]
    merges = md["tokenizer.ggml.merges"]::Vector{String}
    length(types) == length(tokens) ||
        throw(ArgumentError(lazy"$(length(tokens)) tokens but $(length(types)) token types"))
    attr = UInt8[get(TYPE_ATTR, Int(t), 0x00) for t in types]
    eog = Set{Int32}()
    for key in ("eos", "eot", "eom")
        id = get(md, "tokenizer.ggml.$(key)_token_id", nothing)
        isnothing(id) || push!(eog, id)
    end
    for (i, t) in pairs(tokens)
        t in EOG_TEXTS || continue
        push!(eog, i - 1)
        attr[i] |= ATTR_CONTROL
    end
    # As in llama.cpp: with "<|tool_response>" present, "</s>" is an ordinary token.
    s_id = findfirst(==("</s>"), tokens)
    if !isnothing(s_id) && "<|tool_response>" in tokens
        delete!(eog, s_id - 1)
        attr[s_id] = ATTR_NORMAL
    end
    # As in llama.cpp: these are user-defined whatever their type, so they are matched in
    # text without `parse_special` and always decoded.
    for (i, t) in pairs(tokens)
        t in ("<|channel|>", "<|message|>", "<|start|>", "<|constrain|>") && (attr[i] = ATTR_USER_DEFINED)
    end

    ids = Dict{String, Int32}()
    sizehint!(ids, length(tokens) + length(merges))
    strs = String[]
    intern(s) = get!(() -> (push!(strs, s); Int32(length(strs) - 1)), ids, s)
    foreach(intern, tokens)
    length(strs) == length(tokens) || throw(ArgumentError("duplicate token strings in the vocabulary"))
    triples = NTuple{4, Int32}[]                    # (left, right, rank, result)
    sizehint!(triples, length(merges))
    for (rank, m) in pairs(merges)
        # The pair splits at the first space after the first byte, as llama.cpp splits it.
        sp = findnext(==(UInt8(' ')), codeunits(m), 2)
        isnothing(sp) && continue
        l, r = String(codeunits(m)[1:(sp - 1)]), String(codeunits(m)[(sp + 1):end])
        push!(triples, (intern(l), intern(r), Int32(rank - 1), intern(l * r)))
    end
    merges_buf = HugeVector{NTuple{2, UInt64}}(EMPTY_SLOT, table_size(length(triples), 16))
    table = merges_buf.v
    # Inserting in rank order keeps a repeated pair's first (lowest) rank.
    for (l, r, rank, m) in triples
        key = pair_key(l, r)
        i = slot_of(table, key)
        while table[i][1] != key && table[i] != EMPTY_SLOT
            i = (i & (length(table) - 1)) + 1
        end
        table[i] == EMPTY_SLOT && (table[i] = (key, (UInt64(rank) << 32) | (m % UInt32)))
    end

    if scheme == SCHEME_SPACE_MARKER
        chars, ascii, joins, joinbits, class_id, asciicuts, byte_token, newline_runs = space_marker_tables(tokens, strs, ids, attr)
        byte_sym = Int32[]
    else
        # The byte-level scheme cuts text at the pre-tokenizer's words only.
        chars, ascii, joins = Dict{UInt64, Int32}(), fill(Int32(-1), 256), [EMPTY_KEY]
        joinbits, class_id, asciicuts, newline_runs = zeros(UInt64, cld(N_CLASS^2, 64)), fill(Int32(-1), N_CLASS), zeros(UInt64, 1 << 9), Int32[]
        byte_sym = Int32[get(ids, string(c), Int32(-1)) for c in BYTE_CHARS]
        # As llama.cpp falls back, byte by byte of the written word, to one-byte tokens: only
        # bytes written as themselves (printable ASCII) can have one.
        byte_token = Int32[ncodeunits(string(c)) == 1 ? byte_sym[b] : Int32(-1) for (b, c) in pairs(BYTE_CHARS)]
        for c in BYTE_CHARS, u in codeunits(string(c))
            u >= 0x80 && haskey(ids, String([u])) &&
                throw(ArgumentError(lazy"the vocabulary has a token for the lone byte 0x$(string(u; base = 16)), which AnviLLM's byte-level fallback does not produce"))
        end
    end

    pair_bufs, merge_result, pair_compact, pair_real, short_bpe = pair_tables(scheme, triples, length(strs), byte_sym)
    word_ids = Dict{UInt64, Int32}()

    specials = Int32[i - 1 for i in eachindex(tokens) if !iszero(attr[i] & ATTR_SPECIAL)]
    sort!(specials; by = t -> -ncodeunits(tokens[t + 1]))
    # Special tokens are matched in one left-to-right scan over the positions of their first
    # bytes, trying the longest first. That equals splitting the text at each special in turn,
    # longest first, only if no special can start inside another: the first byte of a special
    # occurs in no special but at its start.
    special_firsts = sort!(unique(UInt8[first(codeunits(tokens[t + 1])) for t in specials]))
    for t in specials
        s = codeunits(tokens[t + 1])
        any(in(special_firsts), view(s, 2:length(s))) &&
            throw(ArgumentError(lazy"special token $(repr(tokens[t + 1])) contains the first byte of a special token after its start"))
    end

    next = zeros(UInt64, 4)
    for t in specials
        s = codeunits(tokens[t + 1])
        if length(s) == 1
            fill!(next, typemax(UInt64))
        else
            next[(s[2] >> 6) + 1] |= UInt64(1) << (s[2] & 63)
        end
    end
    special_next = Tuple(next)

    pieces = UInt8[]
    pieceoff = Int32[1]
    for (i, t) in pairs(tokens)
        a = attr[i]
        if !iszero(a & ATTR_SPECIAL)
            append!(pieces, codeunits(t))
        elseif !iszero(a & ATTR_NORMAL)
            scheme == SCHEME_SPACE_MARKER ? append!(pieces, codeunits(replace(t, '▁' => ' '))) : decode_bytes!(pieces, t)
        elseif !iszero(a & ATTR_BYTE)
            push!(pieces, parse(UInt8, t[4:5]; base = 16))
        end
        push!(pieceoff, length(pieces) + 1)
    end

    # llama.cpp adds BOS for gemma4 whatever the metadata says, and by default for the Tekken pre-tokenizers.
    add_bos = scheme == SCHEME_SPACE_MARKER || get(md, "tokenizer.ggml.add_bos_token", pretok == PRE_TEKKEN_NUM3 || pretok == PRE_TEKKEN)::Bool
    add_eos = get(md, "tokenizer.ggml.add_eos_token", false)::Bool
    bos = Int32(get(md, "tokenizer.ggml.bos_token_id", -1))
    eos = Int32(get(md, "tokenizer.ggml.eos_token_id", -1))
    add_bos && bos < 0 && throw(ArgumentError("the vocabulary adds BOS but has no tokenizer.ggml.bos_token_id"))
    add_eos && eos < 0 && throw(ArgumentError("the vocabulary adds EOS but has no tokenizer.ggml.eos_token_id"))
    if pre == "qwen4" || pre == "tekken-num3" || pre == "tekken" || pre == "pixtral" || pre == "inkling2"
        for (i, a) in pairs(attr)
            iszero(a & ATTR_NORMAL) && continue
            get!(word_ids, word_hash(pieces, pieceoff[i], pieceoff[i + 1] - 1), Int32(i - 1))
        end
    end
    tok = GGUFTokenizer(
        scheme, pretok, Int32(length(tokens)), attr, sort!(collect(eog)), table, merges_buf, pair_bufs[1].v, pair_bufs[2].v, merge_result, pair_compact, pair_real, pair_bufs, short_bpe,
        word_ids, joins, joinbits, class_id, asciicuts, chars, ascii, newline_runs,
        byte_token, byte_sym, specials, special_firsts, special_next, bos, eos, add_bos, add_eos, pieces, pieceoff, CachedPiece[], BPEWorkspace[], Vector{Int32}[], BPEWorkspace[],
        Ref(false), ReentrantLock(),
    )
    return seed_pieces!(tok)
end

# The tables of the space-marker (gemma4) scheme's cut rule and byte fallback.
function space_marker_tables(tokens, strs, ids, attr)
    chars = Dict{UInt64, Int32}()
    ascii = fill(Int32(-1), 256)
    for (i, s) in pairs(strs)
        n = ncodeunits(s)
        n == 1 && (ascii[codeunit(s, 1) + 1] = i - 1)   # noidiom
        1 < n <= 4 && (chars[charkey(codeunits(s), 1, n)] = i - 1)
    end
    char_id(bytes, i, n) = isone(n) ? ascii[bytes[i] + 1] : get(chars, charkey(bytes, i, n), Int32(-1))
    pairs_inside = Set{UInt64}()
    for s in strs
        b = codeunits(s)
        i = 1
        prev = Int32(-1)
        while i <= length(b)
            n = min(UTF8_LEN[b[i] + 1], length(b) - i + 1)
            id = char_id(b, i, n)
            i > 1 && prev >= 0 && id >= 0 && push!(pairs_inside, pair_key(prev, id))
            prev = id
            i += n
        end
    end
    joins = fill(EMPTY_KEY, table_size(length(pairs_inside), 16))
    for key in pairs_inside
        i = slot_of(joins, key)
        while joins[i] != EMPTY_KEY
            i = (i & (length(joins) - 1)) + 1
        end
        joins[i] = key
    end
    class_id = [ascii[1:128]; get(chars, charkey(codeunits("▁"), 1, 3), Int32(-1))]
    joinbits = zeros(UInt64, cld(N_CLASS^2, 64))
    for a in 1:N_CLASS, b in 1:N_CLASS
        bit = (a - 1) * N_CLASS + b - 1
        class_id[a] >= 0 && class_id[b] >= 0 && pair_key(class_id[a], class_id[b]) in pairs_inside &&
            (joinbits[bit >> 6 + 1] |= UInt64(1) << (bit & 63))
    end

    asciicuts = zeros(UInt64, 1 << 9)
    for c0 in 0:127, c1 in 0:127
        a, b = c0 == Int(' ') ? N_CLASS : c0 + 1, c1 == Int(' ') ? N_CLASS : c1 + 1
        bit = (a - 1) * N_CLASS + b - 1
        iszero((joinbits[bit >> 6 + 1] >> (bit & 63)) & 1) || continue
        cut = (c0 << 8) | c1
        asciicuts[cut >> 6 + 1] |= UInt64(1) << (cut & 63)
    end

    byte_token = [get(ids, "<0x" * uppercase(string(b; base = 16, pad = 2)) * ">", Int32(-1)) for b in 0x00:0xff]
    for b in eachindex(byte_token)
        t = byte_token[b]
        t >= 0 && iszero(attr[t + 1] & ATTR_BYTE) && (byte_token[b] = -1)
    end
    nlmax = maximum((ncodeunits(t) for t in tokens if !isempty(t) && all(==(UInt8('\n')), codeunits(t))); init = 0)
    newline_runs = [get(ids, "\n"^k, Int32(-1)) for k in 1:nlmax]
    return chars, ascii, joins, joinbits, class_id, asciicuts, byte_token, newline_runs
end

# Appends the bytes a byte-level token's text stands for, as llama.cpp's
# `llama_decode_text` gives them: each character of GPT-2's byte alphabet becomes its byte;
# any other character becomes "[UNK_BYTE_0x<its UTF-8 in hex><the token text>]".
function decode_bytes!(buf, t::String)
    for c in t
        b = get(BYTE_OF_CHAR, c, nothing)
        if isnothing(b)
            append!(buf, codeunits("[UNK_BYTE_0x" * bytes2hex(codeunits(string(c))) * t * "]"))
        else
            push!(buf, b)
        end
    end
    return buf
end

# Fills `tok.seed`, so that a text's common pieces (whole words, mostly) are found without
# running BPE even on the first call: the BPE of the text of every normal token of at most
# 15 bytes that gives at most 3 tokens. Entries are BPE results, so they cannot differ from
# what BPE gives for the piece.
function seed_pieces!(tok::GGUFTokenizer)
    ws = BPEWorkspace(tok)
    ids = Int32[]
    entries = CachedPiece[]
    for i in 1:tok.nvocab
        tok.attr[i] == ATTR_NORMAL || continue
        a, b = Int(tok.pieceoff[i]), Int(tok.pieceoff[i + 1]) - 1
        b - a + 1 <= 15 || continue
        if tok.scheme == SCHEME_SPACE_MARKER
            bpe_escaped!(empty!(ids), ws, tok, tok.pieces, a, b)
        else
            bpe_bytes!(empty!(ids), ws, tok, tok.pieces, a, b)
        end
        length(ids) <= 3 || continue
        push!(entries, CachedPiece(short_key(tok.pieces, a, b), length(ids), ids[1], get(ids, 2, 0), get(ids, 3, 0)))
    end
    seed = tok.seed
    resize!(seed, table_size(length(entries), 16))
    fill!(seed, CachedPiece(0, 0, 0, 0, 0))
    mask = length(seed) - 1
    for e in entries
        i = home_slot(seed, short_hash(e.key))
        while !isfree(seed[i])
            i = (i & mask) + 1
        end
        seed[i] = e
    end
    return tok
end

const EMPTY_KEY = typemax(UInt64)
const EMPTY_SLOT = (EMPTY_KEY, EMPTY_KEY)

pair_key(l, r) = (UInt64(l % UInt32) << 32) | UInt64(r % UInt32)

# Fibonacci hashing: the top bits of key * 2^64/φ index a power-of-two table.
@inline slot_of(table, key) = Int((key * 0x9e3779b97f4a7c15) >> (64 - trailing_zeros(length(table)))) + 1

# Characters with a dense class: ASCII byte b is class b + 1, except that ' ' and '▁' (the same
# character after escaping) are class 129; any
# other character is class 0.
const N_CLASS = 129

@inline function char_class(buf, i, c)
    isone(c) && return buf[i] == UInt8(' ') ? N_CLASS : Int(buf[i]) + 1
    c == 3 && buf[i] == 0xe2 && buf[i + 1] == 0x96 && buf[i + 2] == 0x81 && return N_CLASS  # noidiom
    return 0
end

@inline function joinbit(tok::GGUFTokenizer, a, b)
    bit = (a - 1) * N_CLASS + b - 1
    return !iszero((tok.joinbits[bit >> 6 + 1] >> (bit & 63)) & 1)
end

# Whether characters with ids l and r are adjacent in some interned string. When they are
# not, no symbol can ever span them.
@inline function joins(tok::GGUFTokenizer, l::Int32, r::Int32)
    (l < 0 || r < 0) && return false
    table = tok.joins
    key = pair_key(l, r)
    i = slot_of(table, key)
    while true
        k = table[i]
        k == key && return true
        k == EMPTY_KEY && return false
        i = (i & (length(table) - 1)) + 1
    end
    return
end

# (rank, merged id) of the pair (l, r), or (-1, -1) when the pair does not merge.
# The key and its value share one 16-byte slot, so a lookup usually reads one cache line.
@inline function merge_of(tok::GGUFTokenizer, l::Int32, r::Int32)
    table = tok.merges
    key = pair_key(l, r)
    i = slot_of(table, key)
    while true
        # In range: `slot_of` and the wrap below give an index in 1:length(table).
        k, v = @inbounds table[i]
        k == key && return (v >> 32) % Int32, v % Int32
        k == EMPTY_SLOT[1] && return Int32(-1), Int32(-1)
        i = (i & (length(table) - 1)) + 1
    end
    return
end

"""
    is_eog(tok::GGUFTokenizer, t) -> Bool

Whether token `t` ends generation, by llama.cpp's rule: the file's EOS/EOT/EOM ids plus
tokens whose text is a known end-of-turn marker.
"""
is_eog(tok::GGUFTokenizer, t) = insorted(t, tok.eog)

"""
    tokenize(tok::GGUFTokenizer, text::AbstractString; parse_special = false, add_special = true) -> Vector{Int32}

Token ids of `text`, as llama.cpp's `llama_tokenize` returns them. With `add_special` (the
default), BOS and EOS are added as the vocabulary says; without it the ids are those of
the text alone. With `parse_special = true`, the text of control
tokens (`<|turn>`, `<bos>`, …) becomes those tokens; user-defined tokens are matched
either way. See [`tokenize!`](@ref) for the form that writes into a caller's vector.
"""
tokenize(tok::GGUFTokenizer, text::AbstractString; parse_special::Bool = false, add_special::Bool = true) =
    tokenize!(sizehint!(Int32[], ncodeunits(text) < PARALLEL_MIN_BYTES ? ncodeunits(text) ÷ 3 + 16 : 1), tok, String(text); parse_special, add_special)

"""
    tokenize!(out::Vector{Int32}, tok::GGUFTokenizer, text::String; parse_special = false, add_special = true) -> out

Append the token ids of `text` to `out`, with BOS and EOS when `add_special`, as [`tokenize`](@ref) returns them.

Texts shorter than 1 MiB are tokenized on the calling task, and the call does not allocate
once `out` has room for the ids and the tokenizer's caches have seen the text's pieces.
Longer texts are cut into chunks just after runs of newlines and tokenized on
`Threads.nthreads()` threads, each with a workspace the tokenizer keeps for it, so that
repeated or similar texts find their units cached; the chunk buffers are kept too, and a
warm call that reuses `out` allocates only its tasks.
"""
function tokenize!(out::Vector{Int32}, tok::GGUFTokenizer, text::String; parse_special::Bool = false, add_special::Bool = true)
    s = codeunits(text)
    add_special && tok.add_bos && push!(out, tok.bos)
    if length(s) < PARALLEL_MIN_BYTES || isone(Threads.nthreads())
        ws = take_workspace!(tok)
        try
            tokenize_range!(out, tok, ws, s, 1, length(s), parse_special)
        finally
            return_workspace!(tok, ws)
        end
    else
        tokenize_parallel!(out, tok, s, parse_special)
    end
    add_special && tok.add_eos && push!(out, tok.eos)
    return out
end

function tokenize_parallel!(out, tok, s, parse_special)
    nw = Threads.nthreads()
    bounds = chunk_bounds(s, 4 * nw, tok.scheme, tok.pre)
    parts = take_parts!(tok, length(bounds) - 1)
    workers = take_workers!(tok, nw)
    try
        if isnothing(workers)
            # Another parallel call holds the workers: any idle workspace takes any chunk.
            @sync for k in eachindex(parts)
                Threads.@spawn begin
                    ws = take_workspace!(tok)
                    try
                        tokenize_range!(empty!(parts[k]), tok, ws, s, bounds[k], bounds[k + 1] - 1, parse_special)
                    finally
                        return_workspace!(tok, ws)
                    end
                end
            end
        else
            # Worker w always takes chunks w, w + nw, ..., so for a text seen before its
            # workspace already holds those chunks' units.
            @sync for w in 1:nw
                Threads.@spawn for k in w:nw:length(parts)
                    tokenize_range!(empty!(parts[k]), tok, workers[w], s, bounds[k], bounds[k + 1] - 1, parse_special)
                end
            end
        end
    finally
        isnothing(workers) || @lock tok.lock (tok.workers_busy[] = false)
    end
    n = length(out)
    resize!(out, n + sum(length, parts))
    for p in parts
        copyto!(out, n + 1, p, 1, length(p))
        n += length(p)
    end
    @lock tok.lock append!(tok.parts, parts)
    return out
end

# The tokenizer's parallel workspaces, at least `n` of them, if no other call holds them.
function take_workers!(tok::GGUFTokenizer, n)
    @lock tok.lock begin
        tok.workers_busy[] && return nothing
        tok.workers_busy[] = true
    end
    try
        while length(tok.workers) < n
            push!(tok.workers, worker_workspace(tok, n))
        end
    catch
        # The caller gets no workers and so never clears the flag.
        @lock tok.lock (tok.workers_busy[] = false)
        rethrow()
    end
    return tok.workers
end

# `n` id buffers for the chunks of a parallel call. They return to the tokenizer afterwards
# with their capacity, so later calls on texts of similar size do not allocate them.
function take_parts!(tok::GGUFTokenizer, n)
    # In call order, so that chunk i of the same text gets back the buffer it had.
    return @lock tok.lock begin
        m = min(n, length(tok.parts))
        append!(splice!(tok.parts, 1:m), [Int32[] for _ in 1:(n - m)])
    end
end

# Texts at least this long are cut into chunks tokenized in parallel.
const PARALLEL_MIN_BYTES = 1 << 20

# Starts of `n` chunks of `s` (and length(s) + 1), each start just after a run of
# newlines: with the byte-level scheme, followed by a character other than ASCII
# whitespace (the pre-tokenizer's whitespace words end at a newline run's end only then),
# and with llama4's and the Tekken pre-tokenizers', other than '/' (`[\r\n/]*` after punctuation takes it).
# llama.cpp always splits text there, and no special token contains a newline, so the
# chunks tokenize independently.
function chunk_bounds(s, n, scheme = SCHEME_SPACE_MARKER, pre = PRE_NONE)
    bounds = [1]
    for k in 1:(n - 1)
        p = max(last(bounds), (k * length(s)) ÷ n) + 1
        while p <= length(s) && !(s[p - 1] == UInt8('\n') && chunk_start(s[p], scheme) && !((pre == PRE_LLAMA4 || pre == PRE_TEKKEN_NUM3 || pre == PRE_TEKKEN) && s[p] == UInt8('/')))
            p += 1
        end
        p <= length(s) && p > last(bounds) && push!(bounds, p)
    end
    push!(bounds, length(s) + 1)
    return bounds
end
chunk_start(c::UInt8, scheme) =
    scheme == SCHEME_SPACE_MARKER ? c != UInt8('\n') : c < 0x80 && iszero(CP_CLASS[c + 1] & CP_SPACE)

# A workspace that no other task is using. Workspaces, with their caches, return to the
# tokenizer's pool for later calls.
function take_workspace!(tok::GGUFTokenizer)
    ws = @lock tok.lock isempty(tok.pool) ? nothing : pop!(tok.pool)
    # Built outside the lock: a new workspace copies the seed into its table.
    return isnothing(ws) ? BPEWorkspace(tok) : ws
end
return_workspace!(tok::GGUFTokenizer, ws::BPEWorkspace) = (@lock tok.lock push!(tok.pool, ws); nothing)

"""
    release!(tok::GGUFTokenizer) -> tok

Drop the workspaces and chunk buffers `tok` keeps between calls and release their memory
now; later calls build new ones, starting with cold caches. Throws `ArgumentError` while a
parallel call is using the tokenizer's workers.

A tokenizer keeps, at most: one workspace per task that has tokenized concurrently
(17 MiB of front caches plus a 64 MiB budget of learned caches each), `Threads.nthreads()`
parallel workers whose fronts and budget shrink with the thread count (see
`worker_workspace`; 2.2 MiB and 16 MiB each with 16 threads), and the chunk buffers of the
largest parallel call (about four bytes per byte of its text).
"""
function release!(tok::GGUFTokenizer)
    @lock tok.lock begin
        tok.workers_busy[] && throw(ArgumentError("release! while a parallel call is using the tokenizer's workers"))
        foreach(release_workspace!, tok.pool)
        foreach(release_workspace!, tok.workers)
        empty!(tok.pool)
        empty!(tok.workers)
        empty!(tok.parts)
    end
    # Collect the dropped buffers, then hand the blocks glibc keeps for reuse back to the
    # system.
    GC.gc()
    Sys.islinux() && try
        ccall(:malloc_trim, Cint, (Csize_t,), 0)
    catch
    end
    return tok
end

function release_workspace!(ws::BPEWorkspace)
    finalize(ws.table.buf)
    foreach(finalize, ws.front_bufs)
    return nothing
end

function tokenize_range!(out, tok, ws, s, a, b, parse_special)
    i = a
    frag = a
    while true
        p = next_special_start(tok, s, i, b)
        (isnothing(p) || p > b) && break
        i = p
        if i < b
            c = s[i + 1]
            if iszero((tok.special_next[(c >> 6) + 1] >> (c & 63)) & 1)
                i += 1
                continue
            end
        end
        t = match_special(tok, s, i, b, parse_special)
        if t < 0
            i += 1
        else
            bpe_fragment!(out, ws, tok, s, frag, i - 1)
            push!(out, t)
            i += tok.pieceoff[t + 2] - tok.pieceoff[t + 1]
            frag = i
        end
    end
    bpe_fragment!(out, ws, tok, s, frag, b)
    return out
end

# The first position in i:b of a byte that starts a special token, or nothing.
function next_special_start(tok::GGUFTokenizer, s, i, b)
    firsts = tok.special_firsts
    isempty(firsts) && return nothing
    isone(length(firsts)) && return findnext(==(only(firsts)), s, i)
    return findnext(in(firsts), view(s, 1:b), i)
end

function match_special(tok::GGUFTokenizer, s, i, b, parse_special)
    for t in tok.specials
        parse_special || iszero(tok.attr[t + 1] & ATTR_HIDDEN) || continue
        a = tok.pieceoff[t + 1]
        n = tok.pieceoff[t + 2] - a
        i + n - 1 <= b || continue
        all(j -> s[i + j] == tok.pieces[a + j], 0:(n - 1)) && return t
    end
    return Int32(-1)
end

# Text that is valid UTF-8 is unchanged by llama.cpp's decoding (`push_codepoint!`), so it
# is cut and cached as raw bytes, with ' ' read as '▁'; a piece is written with '▁' only
# when it misses the cache. Other text is decoded into `ws.decoded` first.
function bpe_fragment!(out, ws, tok, s, a, b)
    a > b && return out
    isvalid(String, view(s, a:b)) && return units!(out, ws, tok, s, a, b)
    buf = ws.decoded
    empty!(buf)
    j = a
    while j <= b
        if s[j] < 0x80
            push!(buf, s[j])
            j += 1
        else
            j = push_codepoint!(buf, s, j, b)
        end
    end
    return units!(out, ws, tok, buf, 1, length(buf))
end

# The text is cut into units and each unit's ids are looked up as in Gigatoken's
# SentencePiece encoder (https://github.com/marcelroed/gigatoken, MIT License,
# Copyright (c) 2026 Marcel Rød: `encode_units_impl`, `encode_unit`, `EncodeState`): a
# direct-mapped front cache whose keys and values are separate arrays, then a table, then
# BPE; every cached value is an (offset, length) slice of one arena of ids. The cut rule
# (`cuts_before`), the seed and the BPE are this tokenizer's own.

# `front_bits`/`mid_bits`: log2 of the front caches' sizes; `budget`: bytes for the caches
# that grow with the text (`learned_bytes`).
function BPEWorkspace(tok::GGUFTokenizer; front_bits = FRONT_BITS, mid_bits = MID_BITS, budget = CACHE_BUDGET)
    # The inline cache is only read for the byte-level scheme.
    ibits = tok.scheme == SCHEME_BYTE_LEVEL ? front_bits : 1
    fb = (
        HugeVector{UInt128}(0, 1 << front_bits), HugeVector{UInt64}(0, 1 << front_bits),
        HugeVector{NTuple{2, UInt128}}((UInt128(0), UInt128(0)), 1 << mid_bits), HugeVector{UInt64}(0, 1 << mid_bits),
        HugeVector{InlineEntry}(InlineEntry(0, 0, 0), 1 << ibits),
    )
    ws = BPEWorkspace(
        UInt8[], UInt8[], Int32[], Int32[], Int32[], Int32[], Int32[], QueuedPair[], Int32[], Int32[], Int32[],
        zeros(Int32, SHORT_BPE_MAX), zeros(Int32, SHORT_BPE_MAX + 1), zeros(UInt32, SHORT_BPE_MAX), zeros(UInt8, 2 * SHORT_BPE_MAX),
        fb[1].v, fb[2].v, fb[3].v, fb[4].v, PieceTable(16), Int32[],
        fill(LongPiece(0, 0, 0, 0, 0), LONG_SLOTS), 0, UInt8[], Int32[],
        fill(BatchWord(0, 0, 0), WORD_BATCH + 1), fb[5].v, 64 - ibits, tok.nvocab <= INLINE_ID_LIMIT,
        fb, 64 - front_bits, 64 - mid_bits, budget,
    )
    return reset_table!(ws, tok)
end

# The table starts small and learns the units that miss the front; the tokenizer's seed is
# read in place (`encode_miss!`), so workspaces built at once do not each copy it.
function reset_table!(ws::BPEWorkspace, tok::GGUFTokenizer)
    ws.table = PieceTable(TABLE_START_SLOTS)
    empty!(ws.arena)
    return ws
end

const TABLE_START_SLOTS = 1 << 14

# Bytes held by the caches that grow with the text: the table, the arena and the long-unit
# table with its bytes and ids (lengths, not capacities, which can be up to twice as much).
learned_bytes(ws::BPEWorkspace) =
    sizeof(ws.table.slots) + sizeof(ws.arena) + sizeof(ws.long) + sizeof(ws.lbytes) + sizeof(ws.lids)

# Empties everything a workspace has learned; the seed stays. The fronts are emptied too,
# since their values point into the arena and `lids`.
function forget!(ws::BPEWorkspace, tok::GGUFTokenizer)
    finalize(ws.table.buf)
    reset_table!(ws, tok)
    ws.long = fill(LongPiece(0, 0, 0, 0, 0), LONG_SLOTS)
    ws.nlong = 0
    foreach((ws.lbytes, ws.lids, ws.arena)) do v
        empty!(v)
        sizehint!(v, 0)
    end
    fill!(ws.front_keys, 0)
    fill!(ws.mid_keys, (UInt128(0), UInt128(0)))
    return ws
end

# Home slot of hash `h`: the first slot of a 64-byte-aligned pair, so that a lookup reads
# both slots of one cache line and can stop at a line with a free slot.
@inline pair_home(slots, h::UInt64) = (Int(h >> (64 - trailing_zeros(length(slots)))) & ~1) + 1

function table_insert!(t::PieceTable, e::CachedPiece)
    slots = t.slots
    mask = length(slots) - 1
    i = pair_home(slots, short_hash(e.key))
    while !isfree(slots[i])
        i = (i & mask) + 1
    end
    slots[i] = e
    t.n += 1
    return t
end

function grow_table!(ws::BPEWorkspace)
    old = ws.table
    ws.table = PieceTable(2 * length(old.slots))
    for e in old.slots
        isfree(e) || table_insert!(ws.table, e)
    end
    finalize(old.buf)
    return ws
end

const FRONT_BITS = 19                   # front cache: 2^19 keys (8 MiB) and values (4 MiB)
const LONG_SLOTS = 1 << 10
const CACHE_BUDGET = 64 << 20
# A workspace for one of `n` parallel workers. Each sees about 1/n of a text, so its front
# caches have log2(n) - 1 fewer bits than a single task's (2^16 short entries for 16
# workers) and its budget is the single task's divided by n/2, at least 16 MiB.
function worker_workspace(tok::GGUFTokenizer, n)
    d = max(0, floor(Int, log2(n)) - 1)
    return BPEWorkspace(tok; front_bits = max(14, FRONT_BITS - d), mid_bits = max(12, MID_BITS - d), budget = max(16 << 20, CACHE_BUDGET >> d))
end

# Front slot of `key` in front arrays of 2^(64 - shift) entries.
@inline front_index(key::UInt128, shift::Int) = Int((((key % UInt64) ⊻ ((key >> 64) % UInt64)) * 0x9e3779b97f4a7c15) >> shift) + 1

# Bytes before which a unit may end: space, the first byte of '▁', and the punctuation
# that most often ends a word. Testing fewer positions leaves longer units, whose BPE is
# the same as that of their parts.
const CUT_BYTES = (UInt8(' '), 0xe2, UInt8('.'), UInt8(','), UInt8('"'), UInt8(')'), UInt8(';'), UInt8(':'), UInt8('!'), UInt8('?'))

const V32 = NTuple{32, VecElement{UInt8}}

# Bits 0:31: which of the 32 bytes are in `CUT_BYTES`; bits 32:63: which are spaces. Each
# `bitcast <32 x i1>` compiles to one `vpmovmskb`.
const MOVEMASK_IR = let lines = String[], splat(x) = "<" * join(("i8 $x" for _ in 1:32), ", ") * ">"
    for (k, x) in enumerate(CUT_BYTES)
        push!(lines, "%e$k = icmp eq <32 x i8> %0, $(splat(x))")
    end
    acc = "%e1"
    for k in 2:length(CUT_BYTES)
        push!(lines, "%o$k = or <32 x i1> $acc, %e$k")
        acc = "%o$k"
    end
    join(lines, "\n") * """

        %m = bitcast <32 x i1> $acc to i32
        %s = bitcast <32 x i1> %e1 to i32
        %mz = zext i32 %m to i64
        %sz = zext i32 %s to i64
        %sh = shl i64 %sz, 32
        %r = or i64 %mz, %sh
        ret i64 %r
        """
end
@inline movemask(v::V32) = Base.llvmcall(MOVEMASK_IR, UInt64, Tuple{V32}, v)

@inline function is_cut_byte(c::UInt8)
    r = false
    for x in CUT_BYTES
        r |= c == x
    end
    return r
end

# Bit k set when `src[pos + k]` (pos + k <= b) may end a unit, for k in 0:63. With
# `spaceruns`, a space right after a space is left out (`prevspace`: src[pos - 1] is one).
# Also returns whether the block's last byte is a space.
@inline function cut_mask(src, pos, b, spaceruns, prevspace)
    if checkbounds(Bool, src, pos:(pos + 63))
        lo = movemask(GC.@preserve src unsafe_load(Ptr{V32}(pointer(src, pos))))
        hi = movemask(GC.@preserve src unsafe_load(Ptr{V32}(pointer(src, pos + 32))))
        m = (lo & 0xffffffff) | (hi << 32)
        ms = (lo >> 32) | (hi & 0xffffffff00000000)
        spaceruns && (m &= ~(ms & ((ms << 1) | UInt64(prevspace))))
        n = b - pos + 1
        return (n >= 64 ? m : m & ((UInt64(1) << n) - 1)), !iszero(ms >> 63)
    end
    m = UInt64(0)
    last = min(b, pos + 63)
    for p in pos:last
        c = src[p]
        cand = is_cut_byte(c) & !(spaceruns && c == UInt8(' ') && (p > pos ? src[p - 1] == UInt8(' ') : prevspace))
        m |= UInt64(cand) << (p - pos)
    end
    return m, src[last] == UInt8(' ')
end

const KEYMASK = ntuple(n -> (UInt128(1) << (8n)) - 1, 15)

@inline function short_key(src, a, b)
    n = b - a + 1
    if checkbounds(Bool, src, a:(a + 15))
        # One 16-byte load (little-endian, so src[a] lands in the low byte), masked to n bytes.
        w = GC.@preserve src unsafe_load(Ptr{UInt128}(pointer(src, a)))
        return ((w & KEYMASK[n]) << 8) | UInt128(n)
    end
    return short_key_bytes(src, a, b)
end

# `short_key` near the end of `src`, a byte at a time; a call of its own, so that its
# registers do not burden the loops that call `short_key`.
@noinline function short_key_bytes(src, a, b)
    key = UInt128(b - a + 1)
    for j in a:b
        key |= UInt128(src[j]) << (8 * (j - a + 1))
    end
    return key
end

# Hash of `src[a:b]` (more than 15 bytes), 8 bytes at a time.
@inline function long_hash(src, a, b)
    h = UInt64(b - a + 1) * 0x9e3779b97f4a7c15
    j = a
    while j + 7 <= b
        w = GC.@preserve src unsafe_load(Ptr{UInt64}(pointer(src, j)))
        h = (h ⊻ w) * 0x00000100000001b3
        h ⊻= h >> 32
        j += 8
    end
    w = UInt64(0)
    for i in j:b
        w = (w << 8) | src[i]
    end
    h = (h ⊻ w) * 0x9e3779b97f4a7c15
    return h ⊻ (h >> 29)
end

"""
    RawVec{T}(ptr, len)

A bounds-checked vector over memory at `ptr`: indexing is one compare and one load. As an
immutable value its pointer and length stay in registers, where a `Vector` field read
after a store through another pointer has to be loaded again. Valid only while the
memory's owner is alive and not resized, which callers ensure with `GC.@preserve`.
"""
struct RawVec{T} <: AbstractVector{T}
    ptr::Ptr{T}
    len::Int
end
RawVec(v::AbstractVector) = RawVec(pointer(v), length(v))
Base.size(v::RawVec) = (v.len,)
Base.IndexStyle(::Type{<:RawVec}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(v::RawVec, i::Int)
    @boundscheck checkbounds(v, i)
    return unsafe_load(v.ptr, i)
end
Base.@propagate_inbounds function Base.setindex!(v::RawVec, x, i::Int)
    @boundscheck checkbounds(v, i)
    unsafe_store!(v.ptr, x, i)
    return v
end
Base.pointer(v::RawVec, i::Integer = 1) = v.ptr + (i - 1) * sizeof(eltype(v))

memory_owner(src::Base.CodeUnits) = src.s
memory_owner(src) = src

# Units of `src[a:b]` (valid UTF-8): the text cut before characters that never join the
# character before them, tested at `CUT_BYTES` only. A unit may contain runs of newlines;
# its ids are those of its parts split at them (`bpe_unit!`), as llama.cpp splits text.
function cut_pieces!(out, ws, tok, src, a, b)
    a > b && return out
    b <= typemax(Int32) || throw(ArgumentError(lazy"text of $b bytes is longer than $(typemax(Int32))"))
    k = length(out)
    owner = memory_owner(src)
    # Room for one id per two bytes to start (text averages over three bytes per id); when a
    # unit does not fit, the scan stops before it and resumes there with more room.
    resize!(out, k + (b - a + 1) ÷ 2 + 16)
    start = a
    while true
        stop = 0
        GC.@preserve out owner ws tok begin
            k, stop = cut_pieces_raw!(RawVec(out), k, ws, tok, RawVec(src), start, b)
        end
        iszero(stop) && break
        resize!(out, max(2 * length(out), k + (b - stop + 1) ÷ 2 + 16, k + 64))
        start = stop
    end
    return resize!(out, k)
end

# Writes the ids of the units of src[a:b] to ov[k+1:...]. Returns the new k and 0, or, when
# the next unit might not fit in `ov` (each id covers at least one byte), the new k and
# that unit's start, before which every unit is done. A unit starts after a cut, so
# scanning again from there gives the same units.
function cut_pieces_raw!(ov, k, ws, tok, src, a, b)
    spaceruns = !joinbit(tok, N_CLASS, N_CLASS)    # two spaces never join: only a run's first space may cut
    asciicuts = RawVec(tok.asciicuts)
    # A unit found in the front cache (most of them) is written here; any other goes to
    # `encode_unit!`, after which the arena, which a miss may grow, is read again.
    front = FrontView(ws)
    unit = a
    pos = a
    prevspace = a > 1 && src[a - 1] == UInt8(' ')
    while pos <= b
        m, prevspace = cut_mask(src, pos, b, spaceruns, prevspace)
        while !iszero(m)
            p = pos + trailing_zeros(m)
            m &= m - 1
            if p > unit && cuts_before(asciicuts, tok, src, p)
                k + (p - unit) <= length(ov) || return k, unit
                k2 = front_hit(ov, k, front, src, unit, p - 1)
                if k2 < 0
                    k = encode_unit!(ov, k, ws, tok, src, unit, p - 1)
                    front = FrontView(ws)
                else
                    k = k2
                end
                unit = p
            end
        end
        pos += 64
    end
    if unit <= b
        k + (b - unit + 1) <= length(ov) || return k, unit
        k = encode_unit!(ov, k, ws, tok, src, unit, b)
    end
    return k, 0
end

# Pointers to a workspace's front arrays, arena and long-unit ids. In range by
# construction: indices into the front arrays come from `front_index`/`mid_index` with
# shifts matching the arrays' lengths, and a slice of
# `arena` or `lids` was recorded right after the append that created it.
struct FrontView
    keys::Ptr{UInt128}
    vals::Ptr{UInt64}
    arena::Ptr{Int32}
    mkeys::Ptr{NTuple{2, UInt128}}
    mvals::Ptr{UInt64}
    lids::Ptr{Int32}
    fshift::Int
    mshift::Int
end
FrontView(ws::BPEWorkspace) = FrontView(
    pointer(ws.front_keys), pointer(ws.front_vals), pointer(ws.arena),
    pointer(ws.mid_keys), pointer(ws.mid_vals), pointer(ws.lids), ws.fshift, ws.mshift,
)

# The new k if unit `src[a:b]` is in a front cache (its ids then written to ov[k+1:...]),
# else -1. Units of at most 15 bytes use the short front, of 16 to 31 the medium one.
@inline function front_hit(ov, k, front::FrontView, src, a, b)
    n = b - a + 1
    if n <= 15
        key = short_key(src, a, b)
        fi = front_index(key, front.fshift)
        unsafe_load(front.keys, fi) == key || return -1
        return write_slice(ov, k, front.arena, unsafe_load(front.vals, fi))
    elseif n <= 31
        key = mid_key(src, a, b)
        mi = mid_index(key, front.mshift)
        unsafe_load(front.mkeys, mi) == key || return -1
        return write_slice(ov, k, front.lids, unsafe_load(front.mvals, mi))
    end
    return -1
end

@inline function write_slice(ov, k, ids::Ptr{Int32}, v::UInt64)
    off = Int(v >> 32) - 1
    n = Int(v % UInt32)
    for j in 1:n
        # In range: `ov` has room for one id per byte of text, and each id covers a byte.
        @inbounds ov[k + j] = unsafe_load(ids, off + j)
    end
    return k + n
end

const MID_BITS = 17                     # medium front: 2^17 keys (4 MiB) and values (1 MiB)

# Key of a unit of 16 to 31 bytes: its first 16 bytes, then the rest and its length.
@inline function mid_key(src, a, b)
    n = b - a + 1
    if checkbounds(Bool, src, a:(a + 31))
        lo = GC.@preserve src unsafe_load(Ptr{UInt128}(pointer(src, a)))
        hi = GC.@preserve src unsafe_load(Ptr{UInt128}(pointer(src, a + 16)))
        return (lo, ((n == 16 ? UInt128(0) : hi & KEYMASK[n - 16]) << 8) | UInt128(n))
    end
    rest = n == 16 ? UInt128(0) : short_key(src, a + 16, b) & ~UInt128(0xff)
    return (short_key(src, a, a + 14) >> 8 | UInt128(src[a + 15]) << 120, rest | UInt128(n))
end

@inline function mid_index(key::NTuple{2, UInt128}, shift::Int)
    x = (key[1] % UInt64) ⊻ ((key[1] >> 64) % UInt64) ⊻ ((key[2] % UInt64) * 0x9e3779b97f4a7c15) ⊻ ((key[2] >> 64) % UInt64)
    return Int((x * 0x9e3779b97f4a7c15) >> shift) + 1
end

# Writes the ids of unit `src[a:b]` to ov[k+1:...] and returns the new k. As in Gigatoken,
# this is a call of its own whose common case (a front hit) loads only the front arrays
# and the arena; every other case is a call in tail position, so nothing is live across a
# call and the function needs no GC frame.
@noinline function encode_unit!(ov, k, ws, tok, src, a, b)
    b - a + 1 <= 15 || return encode_long!(ov, k, ws, tok, src, a, b)
    key = short_key(src, a, b)
    fi = front_index(key, ws.fshift)
    keys, vals, arena = ws.front_keys, ws.front_vals, ws.arena
    hit = false
    # The front arrays and arena are only read here, while ids are stored through `ov`:
    # `Const` in an alias scope tells LLVM those stores cannot change them.
    Base.Experimental.@aliasscope begin
        # In range: `front_index` with the workspace's shift indexes its front arrays.
        if @inbounds(Base.Experimental.Const(keys)[fi]) == key
            k = copy_slice!(ov, k, Base.Experimental.Const(arena), @inbounds(Base.Experimental.Const(vals)[fi]))
            hit = true
        end
    end
    hit && return k
    return encode_table!(ov, k, ws, tok, src, a, b, key, fi)
end

# The (offset << 32 | length) value of whichever of two loaded slots matched (`h0`: the
# first). On x86-64 this is Gigatoken's `test`/`cmovne` inline assembly
# (`pretoken_cache.rs`), selecting between the two values in registers rather than between
# their addresses.
@inline function select_value(h0::Bool, e0::CachedPiece, e1::CachedPiece)
    v0 = (UInt64(e0.t1 % UInt32) << 32) | UInt64(e0.n % UInt32)
    v1 = (UInt64(e1.t1 % UInt32) << 32) | UInt64(e1.n % UInt32)
    @static if Sys.ARCH === :x86_64
        return Base.llvmcall(
            """
            %r = call i64 asm "test \$1, \$1\\0Acmovne \$2, \$0", "=r,r,r,0"(i64 %0, i64 %1, i64 %2)
            ret i64 %r
            """, UInt64, Tuple{UInt64, UInt64, UInt64}, UInt64(h0), v0, v1,
        )
    else
        return ifelse(h0, v0, v1)
    end
end

# A front miss: the table, then BPE.
@noinline function encode_table!(ov, k, ws, tok, src, a, b, key, fi)
    slots = ws.table.slots
    mask = length(slots) - 1
    i = pair_home(slots, short_hash(key))
    while true
        # In range: i is odd and at most length(slots) - 1 (`pair_home`, and the step below).
        e0 = @inbounds slots[i]
        e1 = @inbounds slots[i + 1]
        h0 = e0.key == key
        if h0 | (e1.key == key)
            v = select_value(h0, e0, e1)
            @inbounds ws.front_keys[fi] = key
            @inbounds ws.front_vals[fi] = v
            return copy_slice!(ov, k, ws.arena, v)
        end
        (isfree(e0) | isfree(e1)) && break
        i = ((i + 1) & mask) + 1
    end
    return encode_miss!(ov, k, ws, tok, src, a, b, key, fi)
end

# Copies arena[off:(off + n - 1)] to ov[k+1:...], with v = off << 32 | n.
# In range: a slice is recorded right after the arena append that creates it, and emptying
# the arena also empties the front and table; `ov` has room for one id per byte of text,
# and each id covers at least one byte.
@inline function copy_slice!(ov, k, arena, v::UInt64)
    off = Int(v >> 32) - 1
    n = Int(v % UInt32)
    for j in 1:n
        @inbounds ov[k + j] = arena[off + j]
    end
    return k + n
end

@inline function copy_ids!(ov, k, ids)
    for j in eachindex(ids)
        ov[k + j] = ids[j]
    end
    return k + length(ids)
end

# A unit in neither the front nor the table: its ids come from the seed, or else from BPE,
# and go into the arena, the table and front slot `fi`.
@noinline function encode_miss!(ov, k, ws, tok, src, a, b, key, fi)
    ids = ws.scratch
    empty!(ids)
    j = seed_slot(tok.seed, key)
    if iszero(j)
        bpe_unit!(ids, ws, tok, src, a, b)
    else
        e = tok.seed[j]
        push!(ids, e.t1)
        e.n >= 2 && push!(ids, e.t2)
        e.n >= 3 && push!(ids, e.t3)
    end
    learned_bytes(ws) > ws.budget && forget!(ws, tok)
    2 * (ws.table.n + 1) > length(ws.table.slots) && grow_table!(ws)
    off = length(ws.arena) + 1
    append!(ws.arena, ids)
    table_insert!(ws.table, CachedPiece(key, length(ids), off, 0, 0))
    ws.front_keys[fi] = key
    ws.front_vals[fi] = (UInt64(off) << 32) | UInt64(length(ids))
    return copy_ids!(ov, k, ids)
end

# Slot of `key` in the seed, or 0.
function seed_slot(seed, key)
    isempty(seed) && return 0
    mask = length(seed) - 1
    i = home_slot(seed, short_hash(key))
    while true
        e = seed[i]
        e.key == key && return i
        isfree(e) && return 0
        i = (i & mask) + 1
    end
    return
end

@noinline function encode_long!(ov, k, ws, tok, src, a, b)
    h = long_hash(src, a, b)
    long = ws.long
    mask = length(long) - 1
    n = b - a + 1
    i = home_slot(long, h)
    while true
        e = long[i]
        isfree(e) && break
        if e.hash == h && Int(e.nbytes) == n && same_bytes(ws.lbytes, Int(e.boff), src, a, n)
            set_mid!(ws, src, a, b, e)
            lids = ws.lids
            off = Int(e.ioff) - 1
            for j in 1:Int(e.nids)
                ov[k + j] = lids[off + j]
            end
            return k + Int(e.nids)
        end
        i = (i & mask) + 1
    end
    return encode_long_miss!(ov, k, ws, tok, src, a, b, h)
end

@inline function same_bytes(lbytes, boff, src, a, n)
    checkbounds(lbytes, boff:(boff + n - 1))
    checkbounds(src, a:(a + n - 1))
    return GC.@preserve lbytes src iszero(ccall(:memcmp, Cint, (Ptr{UInt8}, Ptr{UInt8}, Csize_t), pointer(lbytes, boff), pointer(src, a), n))
end

@noinline function encode_long_miss!(ov, k, ws, tok, src, a, b, h)
    ids = ws.scratch
    empty!(ids)
    bpe_unit!(ids, ws, tok, src, a, b)
    learned_bytes(ws) > ws.budget && forget!(ws, tok)
    if 2 * (ws.nlong + 1) > length(ws.long)
        old = ws.long
        ws.long = fill(LongPiece(0, 0, 0, 0, 0), 2 * length(old))
        ws.nlong = 0
        foreach(e -> isfree(e) || long_insert!(ws, e), old)
    end
    e = LongPiece(h, length(ws.lbytes) + 1, b - a + 1, length(ws.lids) + 1, length(ids))
    append!(ws.lbytes, view(src, a:b))
    append!(ws.lids, ids)
    long_insert!(ws, e)
    set_mid!(ws, src, a, b, e)
    return copy_ids!(ov, k, ids)
end

# Records a long unit of at most 31 bytes in the medium front.
@inline function set_mid!(ws, src, a, b, e::LongPiece)
    b - a + 1 <= 31 || return ws
    key = mid_key(src, a, b)
    mi = mid_index(key, ws.mshift)
    # In range: `mid_index` with the workspace's shift indexes its medium arrays.
    @inbounds ws.mid_keys[mi] = key
    @inbounds ws.mid_vals[mi] = (UInt64(e.ioff) << 32) | UInt64(e.nids)
    return ws
end

function long_insert!(ws::BPEWorkspace, e::LongPiece)
    long = ws.long
    mask = length(long) - 1
    i = home_slot(long, e.hash)
    while !isfree(long[i])
        i = (i & mask) + 1
    end
    long[i] = e
    ws.nlong += 1
    return ws
end

# Whether no symbol can span the boundary before the character at `p`.
# `p` is a candidate bit position, at most `b` and greater than the unit start, so p - 1
# and p are in range; `bit` has 15 bits and `asciicuts` holds 2^15.
@inline function cuts_before(asciicuts::RawVec, tok, src, p)
    c0 = @inbounds src[p - 1]
    c1 = @inbounds src[p]
    if (c0 | c1) < 0x80
        bit = (Int(c0) << 8) | Int(c1)
        return !iszero((@inbounds(asciicuts[bit >> 6 + 1]) >> (bit & 63)) & 1)
    end
    return cuts_before_utf8(tok, src, p)
end

@noinline function cuts_before_utf8(tok, src, p)
    c = UTF8_LEN[src[p] + 1]
    q = p - 1
    while (src[q] & 0xc0) == 0x80       # noidiom
        q -= 1
    end
    class = char_class(src, p, c)
    prevclass = char_class(src, q, p - q)
    !iszero(class) && !iszero(prevclass) && return !joinbit(tok, prevclass, class)
    id = iszero(class) ? get(tok.chars, charkey(src, p, c), Int32(-1)) : tok.class_id[class]
    prev = iszero(prevclass) ? (isone(p - q) ? tok.ascii[src[q] + 1] : get(tok.chars, charkey(src, q, p - q), Int32(-1))) : tok.class_id[prevclass]
    return !joins(tok, prev, id)
end

# Ids of `src[a:b]` as llama.cpp gives them. Space marker: runs of newlines and the text
# between them are tokenized separately. Byte level: the unit is one word.
function bpe_unit!(out, ws, tok, src, a, b)
    tok.scheme == SCHEME_BYTE_LEVEL && return bpe_bytes!(out, ws, tok, src, a, b)
    i = a
    while i <= b
        nl = src[i] == UInt8('\n')
        j = i
        while j < b && (src[j + 1] == UInt8('\n')) == nl
            j += 1
        end
        nl ? bpe_piece!(out, ws, tok, src, i, j, true) : bpe_escaped!(out, ws, tok, src, i, j)
        i = j + 1
    end
    return out
end

# BPE of `src[a:b]` with ' ' written as '▁'.
function bpe_escaped!(out, ws, tok, src, a, b)
    buf = ws.buf
    empty!(buf)
    for j in a:b
        src[j] == UInt8(' ') ? append!(buf, (0xe2, 0x96, 0x81)) : push!(buf, src[j])
    end
    return bpe_piece!(out, ws, tok, buf, 1, length(buf), false)
end

@inline home_slot(table, h::UInt64) = Int(h >> (64 - trailing_zeros(length(table)))) + 1
@inline short_hash(key::UInt128) = ((key % UInt64) ⊻ ((key >> 64) % UInt64 * 0x9e3779b97f4a7c15)) * 0x9e3779b97f4a7c15
isfree(e::CachedPiece) = iszero(e.key)
isfree(e::LongPiece) = iszero(e.nbytes)

# Decodes the non-ASCII character at `s[j]` (text ends at `b`) and appends its UTF-8
# encoding to `buf`, returning the next index. This is llama.cpp's decoding: a lead byte
# whose continuation bytes are missing, or a stray continuation byte, becomes U+FFFD and
# consumes one byte; a valid sequence is re-encoded from its code point, so an overlong
# encoding becomes the shortest one.
function push_codepoint!(buf, s, j, b)
    c = s[j]
    n = iszero(c & 0x40) ? 0 : iszero(c & 0x20) ? 2 : iszero(c & 0x10) ? 3 : iszero(c & 0x08) ? 4 : 0
    valid = n > 0 && j + n - 1 <= b && all(k -> s[j + k] & 0xc0 == 0x80, 1:(n - 1))  # noidiom
    if !valid
        append!(buf, (0xef, 0xbf, 0xbd))
        return j + 1
    end
    cp = UInt32(c & (0xff >> (n + 1)))
    for k in 1:(n - 1)
        cp = (cp << 6) | (s[j + k] & 0x3f)
    end
    cp <= 0x0010ffff || throw(ArgumentError(lazy"invalid code point 0x$(string(cp; base = 16)) at byte $j"))
    if cp < 0x80
        push!(buf, cp % UInt8)
    elseif cp < 0x0800
        append!(buf, (0xc0 | (cp >> 6) % UInt8, 0x80 | (cp & 0x3f) % UInt8))
    elseif cp < 0x00010000
        append!(buf, (0xe0 | (cp >> 12) % UInt8, 0x80 | ((cp >> 6) & 0x3f) % UInt8, 0x80 | (cp & 0x3f) % UInt8))
    else
        append!(buf, (0xf0 | (cp >> 18) % UInt8, 0x80 | ((cp >> 12) & 0x3f) % UInt8, 0x80 | ((cp >> 6) & 0x3f) % UInt8, 0x80 | (cp & 0x3f) % UInt8))
    end
    return j + n
end

# Merges by rank, lowest first and leftmost among equal ranks, as llama.cpp does. Pieces of
# up to SMALL_MERGE_MAX symbols scan the pair ranks directly, as Gigatoken's
# `bpe_merge_symbols_ranked_slice` does; longer ones use a heap.
const SMALL_MERGE_MAX = 32
const NO_RANK = typemax(Int32)

function merge_small!(ws, tok)
    id, len, prev, next = ws.id, ws.len, ws.prev, ws.next
    cnt = length(id)
    rank = resize!(ws.rank, cnt)
    merged = resize!(ws.merged, cnt)
    for i in 1:cnt
        rank[i], merged[i] = pair_rank(tok, id, next, i)
    end
    # In range below: every array here has `cnt` entries, and `next`/`prev` hold 0 (tested
    # before use) or a symbol index in 1:cnt.
    @inbounds while true
        best = NO_RANK
        bi = 0
        for i in 1:cnt
            if rank[i] < best           # strict: the first, leftmost minimum wins
                best = rank[i]
                bi = i
            end
        end
        best == NO_RANK && break
        r = next[bi]
        id[bi] = merged[bi]
        len[bi] += len[r]
        len[r] = 0
        rank[r] = NO_RANK
        next[bi] = next[r]
        iszero(next[r]) || (prev[next[r]] = bi)
        rank[bi], merged[bi] = pair_rank(tok, id, next, bi)
        iszero(prev[bi]) || ((rank[prev[bi]], merged[prev[bi]]) = pair_rank(tok, id, next, prev[bi]))
    end
    return ws
end

# (rank, merged id) of the pair starting at symbol i, or (NO_RANK, 0) when there is none.
@inline function pair_rank(tok, id, next, i)
    # In range: i is a symbol index, and r is one when nonzero.
    r = @inbounds next[i]
    (iszero(r) || @inbounds(id[i]) < 0 || @inbounds(id[r]) < 0) && return NO_RANK, Int32(0)
    rank, m = merge_of(tok, @inbounds(id[i]), @inbounds(id[r]))
    return rank < 0 ? (NO_RANK, Int32(0)) : (rank, m)
end

function merge_heap!(ws, tok)
    id, len, prev, next, heap = ws.id, ws.len, ws.prev, ws.next, ws.heap
    empty!(heap)
    for k in 1:(length(id) - 1)
        push_pair!(heap, tok, id, next, Int32(k))
    end
    # In range below: heap entries name symbol indices, and `next`/`prev` hold 0 (tested
    # before use) or a symbol index.
    @inbounds while !isempty(heap)
        p = heap_pop!(heap)
        l = (p.key % UInt32) % Int32
        r = p.right
        (iszero(len[l]) || next[l] != r || id[r] != p.rid) && continue
        id[l] = p.merged
        len[l] += len[r]
        len[r] = 0
        next[l] = next[r]
        iszero(next[r]) || (prev[next[r]] = l)
        iszero(prev[l]) || push_pair!(heap, tok, id, next, prev[l])
        push_pair!(heap, tok, id, next, l)
    end
    return ws
end

function bpe_piece!(out, ws, tok, buf, a, b, newlines)
    if newlines && b - a + 1 <= length(tok.newline_runs) && tok.newline_runs[b - a + 1] >= 0
        push!(out, tok.newline_runs[b - a + 1])
        return out
    end
    tok.short_bpe && b - a + 1 <= SHORT_BPE_MAX && return bpe_piece_short!(out, ws, tok, buf, a, b)
    id, start, len, prev, next, heap = ws.id, ws.start, ws.len, ws.prev, ws.next, ws.heap
    foreach(empty!, (id, start, len, prev, next, heap))
    i = a
    while i <= b
        n = min(UTF8_LEN[buf[i] + 1], b - i + 1)
        push!(id, isone(n) ? tok.ascii[buf[i] + 1] : get(tok.chars, charkey(buf, i, n), Int32(-1)))
        push!(start, i)
        push!(len, n)
        push!(prev, length(id) - 1)
        push!(next, length(id) + 1)
        i += n
    end
    next[end] = 0
    length(id) <= SMALL_MERGE_MAX ? merge_small!(ws, tok) : merge_heap!(ws, tok)
    return push_symbols!(out, ws, tok, buf)
end

# Appends the ids of the merged symbols in `ws`; a symbol that is not a token contributes
# the `byte_token`s of its bytes in `buf`.
@inline function push_symbols!(out, ws, tok, buf)
    id, start, len, next = ws.id, ws.start, ws.len, ws.next
    k = Int32(1)
    while !iszero(k)
        t = id[k]
        if 0 <= t < tok.nvocab
            push!(out, t)
        else
            for j in start[k]:(start[k] + len[k] - 1)
                bt = tok.byte_token[buf[j] + 1]
                bt >= 0 && push!(out, bt)
            end
        end
        k = next[k]
    end
    return out
end

# --- Byte-level scheme -------------------------------------------------------------------

# The units of valid UTF-8 text `src[a:b]` and their ids, by the tokenizer's scheme.
units!(out, ws, tok, src, a, b) =
    tok.scheme == SCHEME_BYTE_LEVEL ? split_words!(out, ws, tok, src, a, b) : cut_pieces!(out, ws, tok, src, a, b)

# The words of `src[a:b]` (valid UTF-8) and their ids, as `cut_pieces!` does for the
# space-marker scheme's units.
function split_words!(out, ws, tok, src, a, b)
    a > b && return out
    b <= typemax(Int32) || throw(ArgumentError(lazy"text of $b bytes is longer than $(typemax(Int32))"))
    k = length(out)
    owner = memory_owner(src)
    resize!(out, k + (b - a + 1) ÷ 2 + 16)
    start = a
    while true
        stop = 0
        GC.@preserve out owner ws tok begin
            k, stop = if tok.pre == PRE_LLAMA4
                split_words_raw!(RawVec(out), k, ws, tok, RawVec(src), start, b, Llama4Words())
            elseif tok.pre == PRE_TEKKEN_NUM3
                split_words_raw!(RawVec(out), k, ws, tok, RawVec(src), start, b, TekkenWords(Val(:num3)))
            elseif tok.pre == PRE_TEKKEN
                split_words_raw!(RawVec(out), k, ws, tok, RawVec(src), start, b, TekkenWords(Val(:single)))
            else
                split_words_raw!(RawVec(out), k, ws, tok, RawVec(src), start, b)
            end
        end
        iszero(stop) && break
        resize!(out, max(2 * length(out), k + (b - stop + 1) ÷ 2 + 16, k + 64))
        start = stop
    end
    return resize!(out, k)
end

# Writes the ids of the words of src[a:b] to ov[k+1:...]. Returns the new k and 0, or, when
# the next word might not fit in `ov` (each id covers at least one byte, and up to 3 ids
# past the word's are written), the new k and that word's start, before which every word
# is done. Splitting again from a word's start gives the same words: the pre-tokenizers keep
# no state between words but what `WordScan` rebuilds at a start (tekken-num3 counts the digits
# left in a run there).
#
# As in Gigatoken, words are taken in batches: `fill_words!` splits up to WORD_BATCH of
# them, computing the key and inline-cache slot of each word of at most 15 bytes and
# starting to load that slot; then each word is looked up in the inline cache, whose
# entries hold up to 4 ids, and the rest go through `encode_unit!`.
function split_words_raw!(ov, k, ws, tok, src, a, b, words = Qwen35Words())
    batch = ws.batch
    icache = InlineView(ws)
    scan = WordScan(a)
    # `ov` and `batch` (through `ws`) are preserved by the caller; the loop below walks them
    # with raw pointers, so that its few values stay in registers.
    base = pointer(ov)
    while true
        n, scan = fill_words!(batch, scan, src, b, icache, words)
        iszero(n) && return k, 0
        # In range: batch[1:(n + 1)] was written by `fill_words!`, n <= WORD_BATCH, and
        # `batch` has WORD_BATCH + 1 entries.
        wp = Ptr{BatchWord}(pointer(batch))
        wend = wp + n * sizeof(BatchWord)
        dst = base + k * sizeof(Int32)                        # where ov[k + 1] goes
        lim = base + (length(ov) - 3) * sizeof(Int32)
        while wp < wend
            w = unsafe_load(wp)
            p = w.start
            q = unsafe_load(Ptr{Int}(wp + sizeof(BatchWord) + fieldoffset(BatchWord, 2)))
            if dst + (q - p) * sizeof(Int32) > lim
                return Int(dst - base) ÷ sizeof(Int32), p
            end
            # In range: `inline_slot` indexes a pair of entries of the inline cache (a word
            # longer than 15 bytes has slot 1, and its key matches no entry).
            e0 = unsafe_load(icache.entries, w.slot)
            e1 = unsafe_load(icache.entries, w.slot + 1)
            d0 = key_diff(e0.key, w.key)
            if iszero(pair_miss(d0, key_diff(e1.key, w.key)))
                h0 = iszero(d0)
                v12 = select_word(h0, e0.v12, e1.v12)
                v34 = select_word(h0, e0.v34, e1.v34)
                # In range: dst + 4 ids is at most ov[length(ov)] (checked above, q > p).
                unsafe_store!(Ptr{UInt64}(dst), ((v12 >> 8) & 0x00ffffff) | (v12 & 0xffffffff00000000))
                unsafe_store!(Ptr{UInt64}(dst + 8), v34)
                dst += Int(v12 & 0x07) * sizeof(Int32)
            else
                k = Int(dst - base) ÷ sizeof(Int32)
                k = miss_word!(ov, k, ws, tok, src, p, q, w.key, w.slot, icache)
                dst = base + k * sizeof(Int32)
            end
            wp += sizeof(BatchWord)
        end
        k = Int(dst - base) ÷ sizeof(Int32)
    end
    return
end

const WORD_BATCH = 256

# INLINE_MASK[n + 1]: the low n bytes of a UInt128, n in 0:15.
const INLINE_MASK = ntuple(i -> (UInt128(1) << (8 * (i - 1))) - 1, 16)

# Ids stored in an `InlineEntry` are below 2^24.
const INLINE_ID_LIMIT = 1 << 24

struct InlineView
    entries::Ptr{InlineEntry}
    shift::Int
    on::Bool            # the vocabulary's ids fit `InlineEntry`
end
InlineView(ws) = InlineView(pointer(ws.inline), ws.ishift, ws.inline_on)

@inline function inline_slot(key::UInt128, shift::Int)
    x = ((key % UInt64) ⊻ ((key >> 64) % UInt64)) * 0x9e3779b97f4a7c15
    # `shift` is in 1:63 (see `BPEWorkspace`), so masking it changes nothing.
    return (((x >> (shift & 63)) % Int) & ~1) + 1
end

# Nonzero where two 128-bit keys differ, as one 64-bit word.
@inline key_diff(a::UInt128, b::UInt128) = (((a ⊻ b) % UInt64) | (((a ⊻ b) >> 64) % UInt64))

# Zero when either entry of a pair matched (`d0`, `d1` from `key_diff`). The minimum is
# taken in inline assembly so that the hit test stays one branch: LLVM splits
# `d0 == 0 || d1 == 0` into two, and which entry matches is not predictable.
@inline function pair_miss(d0::UInt64, d1::UInt64)
    @static if Sys.ARCH === :x86_64
        return Base.llvmcall(
            """
            %r = call i64 asm "movq \$1, \$0\\0Acmpq \$1, \$2\\0Acmovbq \$2, \$0", "=&r,r,r"(i64 %0, i64 %1)
            ret i64 %r
            """, UInt64, Tuple{UInt64, UInt64}, d0, d1,
        )
    else
        return min(d0, d1)
    end
end

# The value of whichever of two loaded entries matched (`h0`: the first), selected in
# registers (see `select_value`).
@inline function select_word(h0::Bool, v0::UInt64, v1::UInt64)
    @static if Sys.ARCH === :x86_64
        return Base.llvmcall(
            """
            %r = call i64 asm "test \$1, \$1\\0Acmovne \$2, \$0", "=r,r,r,0"(i64 %0, i64 %1, i64 %2)
            ret i64 %r
            """, UInt64, Tuple{UInt64, UInt64, UInt64}, UInt64(h0), v0, v1,
        )
    else
        return ifelse(h0, v0, v1)
    end
end

# A word that missed the inline cache: its ids through `encode_unit!`, then, for a word
# with a key and at most 4 ids, into the first free entry of its pair, else the second (so
# that the first word placed in a pair keeps its entry). A call of its own, so that the
# lookup loop keeps its values in registers.
@noinline function miss_word!(ov, k, ws, tok, src, p, q, key, slot, icache)
    k1 = encode_unit!(ov, k, ws, tok, src, p, q - 1)
    n = k1 - k
    (icache.on & (key >> 120 <= 15) & (n <= 4)) || return k1
    id(i) = i <= n ? UInt64(ov[k + i] % UInt32) : UInt64(0)
    v12 = UInt64(n) | (id(1) << 8) | (id(2) << 32)
    v34 = id(3) | (id(4) << 32)
    e0 = unsafe_load(icache.entries, slot)
    i = iszero(e0.key) ? slot : slot + 1
    unsafe_store!(icache.entries, InlineEntry(key, v12, v34), i)
    return k1
end

const PREFETCH_IR = """
declare void @llvm.prefetch.p0(ptr, i32, i32, i32)
define void @entry(ptr %0) #0 {
  call void @llvm.prefetch.p0(ptr %0, i32 0, i32 3, i32 1)
  ret void
}
attributes #0 = { alwaysinline }
"""
# Starts loading the cache line at `p` into the L1 cache (`prefetcht0` on x86-64).
@inline prefetch(p::Ptr) = Base.llvmcall((PREFETCH_IR, "entry"), Cvoid, Tuple{Ptr{Cvoid}}, Ptr{Cvoid}(p))

# The splitter's position between batches: `pos` starts a word; `starts` and `bad` describe
# the block at `scan` (`block_starts`) when `have`, restricted to starts after `pos`.
struct WordScan
    pos::Int
    scan::Int
    first::Bool
    have::Bool
    starts::UInt64
    full::UInt64
    bad::UInt64
end
WordScan(a) = WordScan(a, a, true, false, 0, 0, 0)

# The byte-level pre-tokenizers, as `fill_words!`'s last argument.
struct Qwen35Words end
struct Llama4Words end
struct TekkenWords{D} end
TekkenWords(::Val{D}) where {D} = TekkenWords{D}()

# `fill_words!` for llama4's pre-tokenizer: every word end from `word_end_llama4`. Only
# `pos` of the `WordScan` is used.
@noinline function fill_words!(batch, s::WordScan, src, b, icache, ::Llama4Words)
    pos = s.pos
    tail = length(src) - 15
    n = 0
    while n < WORD_BATCH && pos <= b
        e = word_end_llama4(src, pos, b)
        n += 1
        batch[n] = batch_word(src, pos, e, icache, tail)
        pos = e
    end
    batch[n + 1] = BatchWord(long_key(0), pos, 1)
    return n, WordScan(pos)
end

# `fill_words!` for the Tekken pre-tokenizers: every word end from `word_end_tekken` (digit mode `D`).
# After the first batch, `scan` of the `WordScan` holds the digits left in the digit run at
# `pos`; a new `WordScan` (`first`) starts without that count and recounts the run.
@noinline function fill_words!(batch, s::WordScan, src, b, icache, ::TekkenWords{D}) where {D}
    pos = s.pos
    rem = s.first ? 0 : s.scan
    tail = length(src) - 15
    n = 0
    while n < WORD_BATCH && pos <= b
        e, rem = word_end_tekken(src, pos, b, rem, Val(D))
        n += 1
        batch[n] = batch_word(src, pos, e, icache, tail)
        pos = e
    end
    batch[n + 1] = BatchWord(long_key(0), pos, 1)
    return n, WordScan(pos, rem, false, false, 0, 0, 0)
end

# Splits up to WORD_BATCH words from `scan.pos` (up to `b`) into batch[1:n], with
# batch[n + 1].start the end of the last; returns n and the splitter's new position. Word
# ends come from `block_starts` where it decides them, else from `word_end`. A separate
# call, so that the splitter's state lives in registers for the whole batch.
@noinline function fill_words!(batch, s::WordScan, src, b, icache, ::Qwen35Words = Qwen35Words())
    pos, scan, first, have, starts, full, bad = s.pos, s.scan, s.first, s.have, s.starts, s.full, s.bad
    tail = length(src) - 15
    n = 0
    while n < WORD_BATCH && pos <= b
        if !have
            if scan + 64 <= b
                full, bad = block_starts(src, scan, b, first)
                first = false
                have = true
                ok, starts = starts_after(full, pos - scan)
                ok || (bad |= ALL_BITS << (pos - scan))
                continue
            end
            e = word_end(src, pos, b)
        else
            # The words the block decides: up to its first undecided bit at or after `pos`.
            badn = trailing_zeros(bad & (ALL_BITS << max(pos - scan, 0)))
            GC.@preserve batch begin
                n, starts, pos = block_words!(batch, n, starts, badn, scan, pos, src, icache, tail)
            end
            n < WORD_BATCH || break
            if iszero(starts) & (badn == 64)
                scan += 64
                have = false
                continue
            end
            e = word_end(src, pos, b)
            if e >= scan + 64
                scan += 64 * ((e - scan) >> 6)
                have = false
            else
                ok, starts = starts_after(full, e - scan)
                ok || (bad |= ALL_BITS << (e - scan))
            end
        end
        n += 1
        batch[n] = batch_word(src, pos, e, icache, tail)
        pos = e
    end
    batch[n + 1] = BatchWord(long_key(0), pos, 1)
    return n, WordScan(pos, scan, first, have, starts, full, bad)
end

# The words of the block at `scan` from `pos` whose ends `starts` gives, up to bit `badn`
# and up to batch[WORD_BATCH]; returns the new n, the starts left and the new `pos`. A
# call of its own, so that its few values stay in registers.
@noinline function block_words!(batch, n, starts, badn, scan, pos, src, icache, tail)
    # In range: entries n + 1 to WORD_BATCH of `batch` (a preserved `Vector`).
    wp = Ptr{BatchWord}(pointer(batch)) + n * sizeof(BatchWord)
    wend = Ptr{BatchWord}(pointer(batch)) + WORD_BATCH * sizeof(BatchWord)
    while wp < wend
        j = trailing_zeros(starts)
        j < badn || break
        e = scan + j
        starts &= starts - 1
        unsafe_store!(wp, batch_word(src, pos, e, icache, tail))
        wp += sizeof(BatchWord)
        pos = e
    end
    return Int(wp - Ptr{BatchWord}(pointer(batch))) ÷ sizeof(BatchWord), starts, pos
end

# The key of a word longer than 15 bytes: its length, at most 255, in the top byte. Every
# key in the inline cache has a length of at most 15 there, and an empty entry is 0, so it
# matches none.
@inline long_key(n) = UInt128(min(n, 255)) << 120

# The batch entry of word src[p:(e - 1)], starting to load its inline-cache entries. The
# key of a word of at most 15 bytes is its bytes with its length in the top byte (unlike
# `short_key`, no shift); `tail` is length(src) - 15, the last start of a 16-byte load.
@inline function batch_word(src, p, e, icache, tail)
    n = e - p
    n <= 15 || return BatchWord(long_key(n), p, 1)
    key = if p <= tail
        w = GC.@preserve src unsafe_load(Ptr{UInt128}(pointer(src, p)))
        (w & INLINE_MASK[(n & 15) + 1]) | (UInt128(n) << 120)
    else
        inline_key_bytes(src, p, e)
    end
    slot = inline_slot(key, icache.shift)
    prefetch(icache.entries + (slot - 1) * sizeof(InlineEntry))
    return BatchWord(key, p, slot)
end

@noinline function inline_key_bytes(src, p, e)
    key = UInt128(e - p) << 120
    for j in p:(e - 1)
        key |= UInt128(src[j]) << (8 * (j - p))
    end
    return key
end

# Whether the block's starts `full` include offset `off` (always so before the block), and
# the starts after it.
@inline function starts_after(full, off)
    off < 0 && return true, full
    return bit(full, off), full & ((ALL_BITS << off) << 1)
end

@inline bit(x::UInt64, i) = !iszero((x >> i) & 1)

const ALL_BITS = typemax(UInt64)

@inline is_letter(c::UInt8) = (c | 0x20) - UInt8('a') < 0x1a
@inline is_digit(c::UInt8) = c - UInt8('0') < 0x0a
@inline is_ascii_ws(c::UInt8) = (c == UInt8(' ')) | (c - 0x09 < 0x05)

# Byte classes of 32 bytes as bit masks, one compare per class and one `vpmovmskb` each:
# ASCII letters, ASCII digits, ASCII whitespace (\t \n \v \f \r and space), \r and \n,
# non-ASCII bytes, the apostrophe, and the space.
const BLOCK_MASKS_IR = let splat(x) = "<" * join(("i8 $x" for _ in 1:32), ", ") * ">"
    """
    %lo = or <32 x i8> %0, $(splat(32))
    %la = sub <32 x i8> %lo, $(splat(97))
    %l = icmp ult <32 x i8> %la, $(splat(26))
    %da = sub <32 x i8> %0, $(splat(48))
    %d = icmp ult <32 x i8> %da, $(splat(10))
    %wa = sub <32 x i8> %0, $(splat(9))
    %wc = icmp ult <32 x i8> %wa, $(splat(5))
    %s = icmp eq <32 x i8> %0, $(splat(32))
    %w = or <32 x i1> %wc, %s
    %n1 = icmp eq <32 x i8> %0, $(splat(10))
    %n2 = icmp eq <32 x i8> %0, $(splat(13))
    %n = or <32 x i1> %n1, %n2
    %h = icmp slt <32 x i8> %0, zeroinitializer
    %q = icmp eq <32 x i8> %0, $(splat(39))
    %ml = bitcast <32 x i1> %l to i32
    %md = bitcast <32 x i1> %d to i32
    %mw = bitcast <32 x i1> %w to i32
    %mn = bitcast <32 x i1> %n to i32
    %mh = bitcast <32 x i1> %h to i32
    %mq = bitcast <32 x i1> %q to i32
    %ms = bitcast <32 x i1> %s to i32
    %v0 = insertelement <8 x i32> undef, i32 %ml, i32 0
    %v1 = insertelement <8 x i32> %v0, i32 %md, i32 1
    %v2 = insertelement <8 x i32> %v1, i32 %mw, i32 2
    %v3 = insertelement <8 x i32> %v2, i32 %mn, i32 3
    %v4 = insertelement <8 x i32> %v3, i32 %mh, i32 4
    %v5 = insertelement <8 x i32> %v4, i32 %mq, i32 5
    %v6 = insertelement <8 x i32> %v5, i32 %ms, i32 6
    %v7 = insertelement <8 x i32> %v6, i32 0, i32 7
    ret <8 x i32> %v7
    """
end
const V8U32 = NTuple{8, VecElement{UInt32}}
@inline block_masks32(v::V32) = Base.llvmcall(BLOCK_MASKS_IR, V8U32, Tuple{V32}, v)

# The class masks of src[pos:(pos + 63)], bit j for src[pos + j]: letters, digits,
# whitespace, \r\n, non-ASCII, apostrophe, space. The caller ensures the 64 bytes are in
# `src`.
@inline function block_masks64(src, pos)
    lo = GC.@preserve src block_masks32(unsafe_load(Ptr{V32}(pointer(src, pos))))
    hi = GC.@preserve src block_masks32(unsafe_load(Ptr{V32}(pointer(src, pos + 32))))
    m(i) = UInt64(lo[i].value) | (UInt64(hi[i].value) << 32)
    return m(1), m(2), m(3), m(4), m(5), m(6), m(7)
end

# Spreads each set bit of `seed` upward through the contiguous set bits of `within`.
@inline function smear_up(seed::UInt64, within::UInt64)
    a, m = seed, within
    for sh in (1, 2, 4, 8, 16, 32)
        a |= (a << sh) & m
        m &= m << sh
    end
    return a
end

# The word starts in src[scan:(scan + 63)], bit j for src[scan + j], when every byte from
# src[scan - 2] to src[scan + 63] is ASCII, and the bits whose start or not this does not
# decide (`bad`); (0, all bits) for other blocks. Gigatoken's boundary algebra
# (`cl100k_family.rs`) for this pre-tokenizer: each rule of the split pattern becomes a
# bit-mask formula over the byte classes and the two bytes before the block. `first`:
# src[scan] starts a word, and the bytes before it do not matter. Requires scan + 64 <= b.
@inline function block_starts(src, scan, b, first::Bool)
    L, D, W, NL, H, Q, S = block_masks64(src, scan)
    iszero(H) || return UInt64(0), ALL_BITS
    pl = ps = pwt = po = pws = c2_os = UInt64(0)
    if !first
        c, c2 = src[scan - 1], src[scan - 2]
        (c >= 0x80) | (c2 >= 0x80) && return UInt64(0), ALL_BITS
        l, d, w, n = is_letter(c), is_digit(c), is_ascii_ws(c), is_crlf(c)
        pl = UInt64(l)
        ps = UInt64(c == UInt8(' '))
        pwt = UInt64(w & !n & (c != UInt8(' ')))
        po = UInt64(!l & !d & !w)
        pws = UInt64(w)
        c2_os = UInt64((c2 == UInt8(' ')) | !(is_letter(c2) | is_digit(c2) | is_ascii_ws(c2)))
    end
    WT = W & ~S & ~NL
    O = ~(L | D | W)
    # `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`: a punctuation character takes the letters after
    # it when it starts a word itself (the character before it is neither punctuation nor
    # a space).
    c_test = ((O | S) << 1) | po | ps
    b2back = (c_test << 1) | c2_os
    p_l = (L << 1) | pl
    p_s = (S << 1) | ps
    p_wt = (WT << 1) | pwt
    p_o = (O << 1) | po
    b_letters = L & ~p_l & ~p_s & ~p_wt & ~(p_o & ~b2back)
    # ` ?[^\s\p{L}\p{M}\p{N}]+`
    b_punct = O & ~p_o & ~p_s
    # `[\r\n]*` after a punctuation run
    abs_seed = NL & ((O << 1) | po)
    abs_n = iszero(abs_seed) ? UInt64(0) : smear_up(abs_seed, NL)
    ws_eff = W & ~abs_n
    bad = UInt64(0)
    # Whether the character after the block is not whitespace.
    c64 = src[scan + 64]
    nn64 = c64 < 0x80 ? !is_ascii_ws(c64) : iszero(char_at(src, scan + 64, b)[1] & CP_SPACE)
    (!iszero(abs_n >> 63) & !nn64) && (bad |= UInt64(1) << 63)
    nonws = ~ws_eff
    if !iszero(ws_eff >> 63) & !nn64
        iszero(nonws) && return UInt64(0), ALL_BITS
        bad |= ALL_BITS << (64 - leading_zeros(nonws))
    end
    # `\s+(?!\S)`, `\s+`: a run starts a word, and so does its last character when a
    # non-space follows.
    p_ws = (ws_eff << 1) | pws
    split_ok = (ws_eff & (nonws >> 1)) | (ws_eff & (UInt64(1) << 63) & ifelse(nn64, ALL_BITS, UInt64(0)))
    b_ws = ws_eff & (~p_ws | split_ok)
    # `\s*[\r\n]+`: a run with a newline is one word through its last newline, then the
    # rest of the run as above.
    runs_n = NL & ws_eff & ~bad
    while !iszero(runs_n)
        f = trailing_zeros(runs_n)
        below_gap = nonws & ((UInt64(1) << f) - 1)
        a = iszero(below_gap) ? 0 : 64 - leading_zeros(below_gap)
        e = trailing_zeros(nonws & (ALL_BITS << f))
        run_mask = (ALL_BITS << a) & ~(ALL_BITS << e)
        b_ws = (b_ws & ~run_mask) | (UInt64(1) << a)
        q = 63 - leading_zeros(NL & run_mask)
        if q + 1 < e
            tail_leads = ws_eff & run_mask & (ALL_BITS << (q + 1))
            b_ws |= (UInt64(1) << (q + 1)) | (UInt64(1) << (63 - leading_zeros(tail_leads)))
        end
        runs_n &= ~run_mask
    end
    starts = b_letters | D | b_punct | b_ws
    # `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
    cand = Q & starts & ~bad
    while !iszero(cand)
        i = trailing_zeros(cand)
        cand &= cand - 1
        if i >= 61
            bad |= ALL_BITS << i
            break
        end
        c1, c2 = src[scan + i + 1] | 0x20, src[scan + i + 2] | 0x20
        k = if (c1 == UInt8('s')) | (c1 == UInt8('d')) | (c1 == UInt8('m')) | (c1 == UInt8('t'))
            2
        elseif ((c1 == UInt8('l')) & (c2 == UInt8('l'))) | ((c1 == UInt8('v')) & (c2 == UInt8('e'))) | ((c1 == UInt8('r')) & (c2 == UInt8('e')))
            3
        else
            0
        end
        k > 0 && (starts = (starts & ~(UInt64(1) << (i + 1))) | (UInt64(1) << (i + k)))
    end
    return starts & ~bad, bad
end

# Code point of the `n`-byte UTF-8 character at src[i].
@inline function codepoint_at(src, i, n)
    c = UInt32(src[i])
    isone(n) && return c
    n == 2 && return ((c & 0x1f) << 6) | (src[i + 1] & 0x3f)
    n == 3 && return ((c & 0x0f) << 12) | (UInt32(src[i + 1] & 0x3f) << 6) | (src[i + 2] & 0x3f)
    return ((c & 0x07) << 18) | (UInt32(src[i + 1] & 0x3f) << 12) | (UInt32(src[i + 2] & 0x3f) << 6) | (src[i + 3] & 0x3f)
end

# Class of each byte that is a whole character (ASCII), 0 for the others; indexed by
# byte + 1, so every byte is in range.
const BYTE_CLASS = ntuple(i -> i <= 128 ? CP_CLASS[i] : 0x00, 256)
@inline byte_class(c::UInt8) = BYTE_CLASS[Int(c) + 1]

# Class (CP_* bits) and byte length of the character at src[i], or (0x00, 0) past `b`.
# The text is valid UTF-8, so a character never runs past `b`.
@inline function char_at(src, i, b)
    i > b && return 0x00, 0
    c = src[i]
    c < 0x80 && return byte_class(c), 1
    n = UTF8_LEN[c + 1]
    return CP_CLASS[codepoint_at(src, i, n) + 1], n
end

# End of the run of letters and marks (`[\p{L}\p{M}]*`) that starts at src[p].
@inline function scan_word(src, p, b)
    while p <= b
        c = src[p]
        if c < 0x80
            iszero(byte_class(c) & CP_WORD) && return p
            p += 1
        else
            g, m = char_at(src, p, b)
            iszero(g & CP_WORD) && return p
            p += m
        end
    end
    return p
end

@inline ascii_lower(c::UInt8) = UInt8('A') <= c <= UInt8('Z') ? c | 0x20 : c
@inline is_crlf(c::UInt8) = c == UInt8('\r') || c == UInt8('\n')

# End (exclusive) of the word that starts at src[pos], for valid UTF-8 text ending at `b`,
# as llama.cpp's `unicode_regex_split_custom_qwen35` splits it (that function, not the
# regex it implements, decides; they differ on the case folding of non-ASCII letters):
# `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
# Only ASCII letters lower-case to the contractions' letters in llama.cpp's tables.
function word_end(src, pos, b)
    c0 = src[pos]
    # The common words first: an ASCII letter, or a space and an ASCII letter, then
    # letters and marks (the letter rule below gives the same end).
    if !iszero(byte_class(c0) & CP_LETTER)
        return scan_word(src, pos + 1, b)
    elseif c0 == UInt8(' ') && pos < b && !iszero(byte_class(src[pos + 1]) & CP_LETTER)
        return scan_word(src, pos + 2, b)
    end
    f, n = char_at(src, pos, b)
    p1 = pos + n
    if c0 == UInt8('\'') && p1 <= b
        c1 = ascii_lower(src[p1])
        (c1 == UInt8('s') || c1 == UInt8('t') || c1 == UInt8('m') || c1 == UInt8('d')) && return p1 + 1
        if p1 + 1 <= b
            c2 = ascii_lower(src[p1 + 1])
            ((c1 == UInt8('r') && c2 == UInt8('e')) || (c1 == UInt8('v') && c2 == UInt8('e')) || (c1 == UInt8('l') && c2 == UInt8('l'))) &&
                return p1 + 2
        end
    end
    # [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if !is_crlf(c0) && iszero(f & CP_NUMBER)
        f1, _ = char_at(src, p1, b)
        if !iszero((f | f1) & CP_WORD)
            p = p1
            while true
                g, m = char_at(src, p, b)
                iszero(g & CP_WORD) && return p
                p += m
            end
        end
    end
    # \p{N}
    iszero(f & CP_NUMBER) || return p1
    # ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
    p = c0 == UInt8(' ') ? p1 : pos
    g, m = char_at(src, p, b)
    if iszero(g & CP_STOP)
        while iszero(g & CP_STOP) && !iszero(g)
            p += m
            g, m = char_at(src, p, b)
        end
        while p <= b && is_crlf(src[p])
            p += 1
        end
        return p
    end
    # `\s*[\r\n]+`, `\s+(?!\S)`, `\s+`
    q = pos
    nws = 0
    lastnl = 0
    lastws = pos
    while true
        g, m = char_at(src, q, b)
        iszero(g & CP_SPACE) && break
        is_crlf(src[q]) && (lastnl = q + 1)
        lastws = q
        nws += 1
        q += m
    end
    lastnl > 0 && return lastnl
    nws > 1 && q <= b && return lastws
    nws > 0 && return q
    return p1
end

# Character classes of llama4's pre-tokenizer. llama.cpp has no hand-written splitter for
# its pattern and runs it with std::regex over the text with each code point collapsed to
# one byte (`unicode_regex_split`): ASCII stays itself, and every other code point becomes
# a byte for whitespace, a letter, a number, or anything else. A non-ASCII letter is then
# both upper and lower case, and a mark (\p{M}) is neither a letter nor whitespace.
const L4_UPPER = 0x01      # A-Z, and non-ASCII letters
const L4_LOWER = 0x02      # a-z, and non-ASCII letters
const L4_DIGIT = 0x04      # 0-9, and non-ASCII numbers
const L4_SPACE = 0x08      # \t \n \v \f \r, space, and llama.cpp's non-ASCII whitespace
const L4_OTHER = 0x10
const L4_LETTER = L4_UPPER | L4_LOWER

const L4_ASCII = ntuple(256) do i
    c = UInt8(i - 1)
    UInt8('A') <= c <= UInt8('Z') ? L4_UPPER :
        UInt8('a') <= c <= UInt8('z') ? L4_LOWER :
        UInt8('0') <= c <= UInt8('9') ? L4_DIGIT :
        (c == UInt8(' ') || 0x09 <= c <= 0x0d) ? L4_SPACE : L4_OTHER
end

# Class (L4_* bits) and byte length of the character at src[i], or (0x00, 0) past `b`.
@inline function l4_char(src, i, b)
    i > b && return 0x00, 0
    c = src[i]
    c < 0x80 && return L4_ASCII[Int(c) + 1], 1
    n = UTF8_LEN[c + 1]
    g = CP_CLASS[codepoint_at(src, i, n) + 1]
    f = !iszero(g & CP_SPACE) ? L4_SPACE : !iszero(g & CP_LETTER) ? L4_LETTER : !iszero(g & CP_NUMBER) ? L4_DIGIT : L4_OTHER
    return f, n
end

# End of the run of characters of a class in `mask` that starts at src[p].
@inline function l4_run(src, p, b, mask)
    while true
        f, n = l4_char(src, p, b)
        iszero(f & mask) && return p
        p += n
    end
    return
end

# End after the optional contraction `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?` at src[p].
@inline function l4_contraction(src, p, b)
    (p + 1 <= b && src[p] == UInt8('\'')) || return p
    c1 = ascii_lower(src[p + 1])
    (c1 == UInt8('s') || c1 == UInt8('t') || c1 == UInt8('m') || c1 == UInt8('d')) && return p + 2
    if p + 2 <= b
        c2 = ascii_lower(src[p + 2])
        ((c1 == UInt8('r') && c2 == UInt8('e')) || (c1 == UInt8('v') && c2 == UInt8('e')) || (c1 == UInt8('l') && c2 == UInt8('l'))) &&
            return p + 3
    end
    return p
end

# End of the letter word at src[q] (a letter): the first alternative that matches, as a
# backtracking matcher takes them, of `U*L+C?` and `U+L*C?` (U upper, L lower, C a
# contraction). The greedy U* gives back characters only down to the last one that is
# also lower case.
@inline function l4_letters(src, q, b)
    u = l4_run(src, q, b, L4_UPPER)
    f, _ = l4_char(src, u, b)
    if !iszero(f & L4_LOWER)
        return l4_contraction(src, l4_run(src, u, b, L4_LOWER), b)
    end
    # U* backtracks to the last character of the run that is also lower case (non-ASCII),
    # and L+ is that character alone: every character after it in the run is A-Z.
    j = 0
    p = q
    while p < u
        g, n = l4_char(src, p, b)
        g == L4_LETTER && (j = p + n)
        p += n
    end
    j > 0 && return l4_contraction(src, j, b)
    # U+L*C?: the whole run; it is followed by no lower-case letter.
    return l4_contraction(src, u, b)
end

# End (exclusive) of the word that starts at src[pos], for valid UTF-8 text ending at `b`,
# as llama.cpp splits it for `tokenizer.ggml.pre == "llama4"` (`LLAMA_VOCAB_PRE_TYPE_GPT4O`):
# `[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
# with the classes of `l4_char` and the alternatives tried in order.
function word_end_llama4(src, pos, b)
    f, n = l4_char(src, pos, b)
    p1 = pos + n
    !iszero(f & L4_LETTER) && return l4_letters(src, pos, b)
    if iszero(f & L4_DIGIT) && !is_crlf(src[pos])
        # [^\r\n\p{L}\p{N}] before a letter word
        g, _ = l4_char(src, p1, b)
        iszero(g & L4_LETTER) || return l4_letters(src, p1, b)
    end
    # \p{N}{1,3}
    if !iszero(f & L4_DIGIT)
        p = p1
        for _ in 1:2
            g, m = l4_char(src, p, b)
            iszero(g & L4_DIGIT) && break
            p += m
        end
        return p
    end
    # ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    p = src[pos] == UInt8(' ') ? p1 : pos
    g, _ = l4_char(src, p, b)
    if g == L4_OTHER
        p = l4_run(src, p, b, L4_OTHER)
        while p <= b && (is_crlf(src[p]) || src[p] == UInt8('/'))
            p += 1
        end
        return p
    end
    # `\s*[\r\n]+`, `\s+(?!\S)`, `\s+`; here src[pos] is whitespace
    q = pos
    nws = 0
    lastnl = 0
    lastws = pos
    while true
        g, m = l4_char(src, q, b)
        g == L4_SPACE || break
        is_crlf(src[q]) && (lastnl = q + 1)
        lastws = q
        nws += 1
        q += m
    end
    lastnl > 0 && return lastnl
    nws > 1 && q <= b && return lastws
    return q
end

# Character classes of the Tekken pre-tokenizers, over code points as llama.cpp's regex
# sees them (`\p{L}`, `\p{M}`, `\p{N}`, `\s`):
const TK_UP = 0x01      # [^a-z] among \p{L}\p{M}: a letter or mark that upper-case words take
const TK_LOW = 0x02     # [^A-Z] among \p{L}\p{M}: a letter or mark that lower-case words take
const TK_NUM = 0x04     # \p{N}
const TK_SPACE = 0x08   # \s
const TK_PUNCT = 0x10   # [^\s\p{L}\p{N}] (marks included)
const TK_PRE = 0x20     # [^\r\n\p{L}\p{N}]: the optional prefix of a word

const TK_ASCII = ntuple(256) do i
    c = UInt8(i - 1)
    UInt8('A') <= c <= UInt8('Z') ? TK_UP :
        UInt8('a') <= c <= UInt8('z') ? TK_LOW :
        UInt8('0') <= c <= UInt8('9') ? TK_NUM :
        (c == UInt8(' ') || 0x09 <= c <= 0x0d) ? (TK_SPACE | (is_crlf(c) ? 0x00 : TK_PRE)) :
        (TK_PUNCT | TK_PRE)
end

# Class (TK_* bits) and byte length of the character at src[i], or (0x00, 0) past `b`.
@inline function tk_char(src, i, b)
    i > b && return 0x00, 0
    c = src[i]
    c < 0x80 && return TK_ASCII[Int(c) + 1], 1
    n = UTF8_LEN[c + 1]
    g = CP_CLASS[codepoint_at(src, i, n) + 1]
    f = if !iszero(g & CP_SPACE)
        TK_SPACE | TK_PRE
    elseif !iszero(g & CP_LETTER)
        TK_UP | TK_LOW
    elseif !iszero(g & CP_NUMBER)
        TK_NUM
    elseif !iszero(g & CP_MARK)
        TK_UP | TK_LOW | TK_PUNCT | TK_PRE
    else
        TK_PUNCT | TK_PRE
    end
    return f, n
end

# End of the run of characters with a class in `mask` that starts at src[p].
@inline function tk_run(src, p, b, mask)
    while true
        f, n = tk_char(src, p, b)
        iszero(f & mask) && return p
        p += n
    end
    return
end

# End of the match of `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+` at src[p] (with
# only the ASCII letters having a case), or 0. The greedy first run gives back characters
# only down to the last one that also takes lower case (a non-ASCII letter or mark).
@inline function tk_lower_word(src, p, b)
    q = p
    j = 0
    while true
        f, n = tk_char(src, q, b)
        iszero(f & TK_UP) && return iszero(f & TK_LOW) ? j : tk_run(src, q, b, TK_LOW)
        iszero(f & TK_LOW) || (j = q + n)
        q += n
    end
    return
end

# End of the match of `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*` at src[p], or 0.
@inline function tk_upper_word(src, p, b)
    u = tk_run(src, p, b, TK_UP)
    return u == p ? 0 : tk_run(src, u, b, TK_LOW)
end

# End (exclusive) of the word that starts at src[pos] and the digits left in its digit run,
# for valid UTF-8 text ending at `b`, as llama.cpp splits it for
# `tokenizer.ggml.pre == "tekken-num3"` (`LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3`, digit mode
# `Val(:num3)`) and for `"tekken"` / `"pixtral"` (`LLAMA_VOCAB_PRE_TYPE_TEKKEN`, `Val(:single)`:
# every digit is a word, `\p{N}`, and `rem` stays 0):
# `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
# with the classes of `tk_char` and the alternatives tried in order. A digit run of m digits
# splits into groups of 3 from its end, so the first group has m mod 3 digits (3 if none);
# `rem` is the number of digits left in the run at `pos` when `pos` is inside one (0
# otherwise), so that the run is counted once.
function word_end_tekken(src, pos, b, rem, ::Val{D}) where {D}
    f, n = tk_char(src, pos, b)
    p1 = pos + n
    # A prefix character, or none; a mark is both a prefix and a letter, so both are tried.
    pre = !iszero(f & TK_PRE)
    letter = !iszero(f & (TK_UP | TK_LOW))
    if pre
        e = tk_lower_word(src, p1, b)
        e > 0 && return e, 0
    end
    if letter
        e = tk_lower_word(src, pos, b)
        e > 0 && return e, 0
    end
    if pre
        e = tk_upper_word(src, p1, b)
        e > 0 && return e, 0
    end
    if letter
        e = tk_upper_word(src, pos, b)
        e > 0 && return e, 0
    end
    if !iszero(f & TK_NUM)
        D === :single && return p1, 0
        if rem <= 0
            rem = 0
            p = pos
            while true
                g, m = tk_char(src, p, b)
                iszero(g & TK_NUM) && break
                rem += 1
                p += m
            end
        end
        k = rem % 3 == 0 ? 3 : rem % 3
        p = pos
        for _ in 1:k
            _, m = tk_char(src, p, b)
            p += m
        end
        return p, rem - k
    end
    # ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    p = src[pos] == UInt8(' ') ? p1 : pos
    g, _ = tk_char(src, p, b)
    if !iszero(g & TK_PUNCT)
        p = tk_run(src, p, b, TK_PUNCT)
        while p <= b && (is_crlf(src[p]) || src[p] == UInt8('/'))
            p += 1
        end
        return p, 0
    end
    # `\s*[\r\n]+`, `\s+(?!\S)`, `\s+`; here src[pos] is whitespace
    q = pos
    nws = 0
    lastnl = 0
    lastws = pos
    while true
        g, m = tk_char(src, q, b)
        iszero(g & TK_SPACE) && break
        is_crlf(src[q]) && (lastnl = q + 1)
        lastws = q
        nws += 1
        q += m
    end
    lastnl > 0 && return lastnl, 0
    nws > 1 && q <= b && return lastws, 0
    return q, 0
end

word_end_tekken_num3(src, pos, b, rem) = word_end_tekken(src, pos, b, rem, Val(:num3))

# Units of at most SHORT_BPE_MAX bytes are merged by `merge_short!` (`bpe_short!`,
# `bpe_piece_short!`); its links are UInt8, so SHORT_BPE_MAX stays below 255.
const SHORT_BPE_MAX = 128
# `pair_dense` covers pairs of merge-order numbers below 2^PAIR_DENSE_BITS: the symbols of
# the earliest merges, which take part in most lookups (16 MiB).
const PAIR_DENSE_BITS = 11
const NO_PAIR = typemax(UInt32)
const PAIR_ID_BITS = 21

# The merge tables of `merge_short!` (see `GGUFTokenizer`), as Gigatoken's `PairRankTable`
# lays them out: a dense grid for small numbers and a flat table of 8-byte slots for all
# pairs, with symbols numbered in merge order so that the grid holds the common pairs. They
# are built when every id and rank fits 21 bits and, for the byte-level scheme, every byte
# has a symbol; otherwise `short_bpe` is false and the general merge is used.
function pair_tables(scheme, triples, nids, byte_sym)
    empty = (HugeVector{UInt32}(NO_PAIR, 1), HugeVector{UInt64}(typemax(UInt64), 1))
    nranks = isempty(triples) ? 0 : Int(maximum(t[3] for t in triples)) + 1
    ok = nids <= (1 << PAIR_ID_BITS) && nranks <= (1 << PAIR_ID_BITS) &&
        (scheme != SCHEME_BYTE_LEVEL || all(>=(0), byte_sym))
    ok || return empty, Int32[], Int32[], Int32[], false
    # Merge-order numbering: symbols in the order the merges, lowest rank first, first use
    # them, then the rest; the dense grid then holds the earliest merges' pairs.
    compact = fill(Int32(-1), nids)
    real = Int32[]
    number(id) = compact[id + 1] < 0 && (push!(real, id); compact[id + 1] = length(real) - 1)
    for (l, r, _, m) in triples
        number(l); number(r); number(m)
    end
    foreach(number, 0:(nids - 1))
    dense = HugeVector{UInt32}(NO_PAIR, 1 << (2 * PAIR_DENSE_BITS))
    flat = HugeVector{UInt64}(typemax(UInt64), table_size(length(triples), 64))
    result = zeros(Int32, nranks)
    mask = length(flat.v) - 1
    shift = 64 - trailing_zeros(length(flat.v))
    # Inserting in rank order keeps a repeated pair's first (lowest) rank.
    for (l, r, rank, m) in triples
        cl, cr = compact[l + 1], compact[r + 1]
        result[rank + 1] = compact[m + 1]
        key = (UInt64(cl) << PAIR_ID_BITS) | UInt64(cr)
        i = pair_slot(key, shift)
        while flat.v[i] != typemax(UInt64) && flat.v[i] >> PAIR_ID_BITS != key
            i = (i & mask) + 1
        end
        flat.v[i] == typemax(UInt64) || continue
        flat.v[i] = (key << PAIR_ID_BITS) | UInt64(rank)
        if iszero((cl | cr) >> PAIR_DENSE_BITS)
            dense.v[(Int(cl) << PAIR_DENSE_BITS) | Int(cr) + 1] = rank
        end
    end
    return (dense, flat), result, compact, real, true
end

@inline pair_slot(key::UInt64, shift) = Int((key * 0x9e3779b97f4a7c15) >> (shift & 63)) + 1

# The rank of merging symbols l and r (merge-order numbers, >= 0), or NO_PAIR.
@inline function short_rank(tok, l::Int32, r::Int32)
    if iszero((l | r) >> PAIR_DENSE_BITS)
        # In range: both ids are below 2^PAIR_DENSE_BITS.
        return unsafe_load(pointer(tok.pair_dense), (Int(l) << PAIR_DENSE_BITS) | Int(r) + 1)
    end
    flat = tok.pair_flat
    mask = length(flat) - 1
    key = (UInt64(l) << PAIR_ID_BITS) | UInt64(r)
    i = pair_slot(key, 64 - trailing_zeros(length(flat)))
    while true
        # In range: `pair_slot` and the wrap give an index in 1:length(flat).
        s = unsafe_load(pointer(flat), i)
        s >> PAIR_ID_BITS == key && return (s % UInt32) & ((UInt32(1) << PAIR_ID_BITS) - 1)
        s == typemax(UInt64) && return NO_PAIR
        i = (i & mask) + 1
    end
    return
end

# Merges ws.msym[1:n] (symbol ids, -1 for none) by rank, lowest first and leftmost among
# equals, as Gigatoken's `bpe_merge_symbols_short_scalar` does: a linked list in fixed
# arrays of SHORT_BPE_MAX entries and a scan for the lowest rank at each merge. Survivors
# are linked from 1 by ws.mlink[i] (n + 1 ends the list). Same result as `merge_small!`.
function merge_short!(ws, tok, n)
    # In range below: 1 <= n <= SHORT_BPE_MAX (the callers' limit), so every index into
    # sym and rank (1:n) and into link (1:2SHORT_BPE_MAX) is in its array, and links hold
    # 0, a symbol index, or n + 1 (tested before use).
    1 <= n <= SHORT_BPE_MAX || throw(ArgumentError("merge_short! takes 1 to SHORT_BPE_MAX symbols"))
    sym, rank, link = ws.msym, ws.mrank, ws.mlink
    P = SHORT_BPE_MAX                       # link[i] is next of i, link[P + i] its previous
    @inbounds for i in 1:n
        link[i] = i + 1
        link[P + i] = i - 1
    end
    @inbounds for i in 1:(n - 1)
        rank[i] = pair_rank_short(tok, sym[i], sym[i + 1])
    end
    @inbounds rank[n] = NO_PAIR
    @inbounds while true
        best = NO_PAIR
        bi = 0
        for i in 1:(n - 1)
            if rank[i] < best           # strict: the leftmost minimum wins
                best = rank[i]
                bi = i
            end
        end
        best == NO_PAIR && break
        dead = Int(link[bi])
        right = Int(link[dead])
        left = Int(link[P + bi])
        sym[bi] = tok.merge_result[best + 1]
        link[bi] = right
        rank[dead] = NO_PAIR
        if right <= n
            link[P + right] = bi
            rank[bi] = pair_rank_short(tok, sym[bi], sym[right])
        else
            rank[bi] = NO_PAIR
        end
        left >= 1 && (rank[left] = pair_rank_short(tok, sym[left], sym[bi]))
    end
    return ws
end

# `short_rank`, with NO_PAIR when either symbol has no id.
@inline pair_rank_short(tok, l::Int32, r::Int32) = ((l < 0) | (r < 0)) ? NO_PAIR : short_rank(tok, l, r)

# BPE of the word src[a:b], at most SHORT_BPE_MAX bytes, over GPT-2's byte alphabet,
# appending its ids to `out` (byte-level scheme). Same result as the general path of
# `bpe_bytes!`.
function bpe_short!(out, ws, tok, src, a, b)
    n = b - a + 1
    sym, link = ws.msym, ws.mlink
    for i in 1:n
        sym[i] = tok.pair_compact[tok.byte_sym[src[a + i - 1] + 1] + 1]
    end
    merge_short!(ws, tok, n)
    i = 1
    while i <= n
        t = tok.pair_real[sym[i] + 1]
        j = Int(link[i])
        if t < tok.nvocab
            push!(out, t)
        else
            # A merge result that is not a token: one-byte tokens of its bytes.
            for p in (a + i - 1):(a + j - 2)
                bt = tok.byte_token[src[p] + 1]
                bt >= 0 && push!(out, bt)
            end
        end
        i = j
    end
    return out
end

# `bpe_piece!` for a piece of at most SHORT_BPE_MAX bytes (space-marker scheme): the
# same result through `merge_short!`. ws.mstart[k] is where character k starts in `buf`.
function bpe_piece_short!(out, ws, tok, buf, a, b)
    sym, link, start = ws.msym, ws.mlink, ws.mstart
    i = a
    n = 0
    while i <= b
        n += 1
        k = n
        m = min(UTF8_LEN[buf[i] + 1], b - i + 1)
        id = isone(m) ? tok.ascii[buf[i] + 1] : get(tok.chars, charkey(buf, i, m), Int32(-1))
        sym[k] = id < 0 ? id : tok.pair_compact[id + 1]
        start[k] = i
        i += m
    end
    start[n + 1] = b + 1
    merge_short!(ws, tok, n)
    k = 1
    while k <= n
        t = sym[k] < 0 ? sym[k] : tok.pair_real[sym[k] + 1]
        j = Int(link[k])
        if 0 <= t < tok.nvocab
            push!(out, t)
        else
            # No token for the symbol: the byte tokens of its bytes.
            for p in start[k]:(start[j] - 1)
                bt = tok.byte_token[buf[p] + 1]
                bt >= 0 && push!(out, bt)
            end
        end
        k = j
    end
    return out
end
# FNV-1a of `src[a:b]`.
function word_hash(src, a, b)
    h = 0xcbf29ce484222325
    for i in a:b
        h = (h ⊻ src[i]) * 0x00000100000001b3
    end
    return h
end

# Whether the text of token `t` is exactly `src[a:b]`.
function same_bytes_of(tok::GGUFTokenizer, t, src, a, b)
    lo, hi = Int(tok.pieceoff[t + 1]), Int(tok.pieceoff[t + 2]) - 1
    hi - lo == b - a || return false
    for i in 0:(b - a)
        tok.pieces[lo + i] == src[a + i] || return false
    end
    return true
end

# BPE of the word `src[a:b]` over GPT-2's byte alphabet: one symbol per byte, its id that
# of the byte's character.
function bpe_bytes!(out, ws, tok, src, a, b)
    if !isempty(tok.word_ids)
        t = get(tok.word_ids, word_hash(src, a, b), Int32(-1))
        if t >= 0 && same_bytes_of(tok, t, src, a, b)
            return push!(out, t)
        end
    end
    tok.short_bpe && b - a + 1 <= SHORT_BPE_MAX && return bpe_short!(out, ws, tok, src, a, b)
    id, start, len, prev, next, heap = ws.id, ws.start, ws.len, ws.prev, ws.next, ws.heap
    foreach(empty!, (id, start, len, prev, next, heap))
    for i in a:b
        push!(id, tok.byte_sym[src[i] + 1])
        push!(start, i)
        push!(len, 1)
        push!(prev, length(id) - 1)
        push!(next, length(id) + 1)
    end
    next[end] = 0
    length(id) <= SMALL_MERGE_MAX ? merge_small!(ws, tok) : merge_heap!(ws, tok)
    return push_symbols!(out, ws, tok, src)
end

@inline function push_pair!(heap, tok, id, next, l::Int32)
    r = next[l]
    (iszero(r) || id[l] < 0 || id[r] < 0) && return heap
    rank, merged = merge_of(tok, id[l], id[r])
    rank < 0 && return heap
    return heap_push!(heap, QueuedPair((UInt64(rank) << 32) | UInt64(l), r, id[r], merged))
end

function heap_push!(h::Vector{QueuedPair}, x::QueuedPair)
    push!(h, x)
    i = length(h)
    # In range: 1 <= p < i <= length(h).
    @inbounds while i > 1
        p = i >> 1
        h[p].key <= x.key && break
        h[i] = h[p]
        i = p
    end
    h[i] = x
    return h
end

function heap_pop!(h::Vector{QueuedPair})
    top = h[1]
    x = pop!(h)
    n = length(h)
    iszero(n) && return top
    i = 1
    # In range: c (and c + 1 when tested) <= n = length(h), and i < c.
    @inbounds while (c = 2i) <= n
        c < n && h[c + 1].key < h[c].key && (c += 1)
        x.key <= h[c].key && break
        h[i] = h[c]
        i = c
    end
    h[i] = x
    return top
end

"""
    detokenize(tok::GGUFTokenizer, ids; special = false) -> String

The text of the token ids `ids`: `▁` becomes a space and `<0xXX>` tokens become their
byte. Control and unknown tokens contribute their text only when `special` is true.
"""
detokenize(tok::GGUFTokenizer, ids; special::Bool = false) = String(detokenize!(UInt8[], tok, ids; special))

"""
    detokenize!(buf::Vector{UInt8}, tok::GGUFTokenizer, ids; special = false) -> buf

Append the bytes of [`detokenize`](@ref)`(tok, ids; special)` to `buf`. Does not allocate
once `buf` has room for them. Throws `ArgumentError` for an id outside the vocabulary.
"""
function detokenize!(buf::Vector{UInt8}, tok::GGUFTokenizer, ids; special::Bool = false)
    for t in ids
        0 <= t < tok.nvocab || throw(ArgumentError(lazy"token id $t is outside the vocabulary (0:$(tok.nvocab - 1))"))
        special || iszero(tok.attr[t + 1] & ATTR_HIDDEN) || continue
        append!(buf, view(tok.pieces, tok.pieceoff[t + 1]:(tok.pieceoff[t + 2] - 1)))
    end
    return buf
end

# Both grow the caller's buffer, and `tokenize!` its caches and workspaces, when they lack room, so
# allocation is a property of the call sequence: the tokenizer tests require zero once warm.
@strict_exempt :noalloc tokenize! reason = "grows buffers and caches on demand; no allocation once warm"
@strict_exempt :noalloc detokenize! reason = "grows the caller's buffer on demand; no allocation once it has room"
# The parts of a workspace that allocate: building, pooling, growing and dropping its caches.
@strict_exempt :noalloc seed_pieces! reason = "builds the tokenizer's seed cache once"
@strict_exempt :noalloc take_workspace! reason = "builds a workspace when the pool is empty"
@strict_exempt :noalloc return_workspace! reason = "the pool grows to one workspace per concurrent task"
@strict_exempt :noalloc reset_table! reason = "replaces the workspace's table"
@strict_exempt :noalloc grow_table! reason = "doubles the workspace's table when it fills"
@strict_exempt :noalloc forget! reason = "replaces the workspace's caches"
@strict_exempt :noalloc release! reason = "drops the tokenizer's workspaces and runs the collector"
@strict_exempt :noalloc heap_push! reason = "grows the workspace's merge queue when a piece queues more pairs than it holds"
@verify GGUFTokenizer
