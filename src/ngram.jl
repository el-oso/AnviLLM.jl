# Draft-free speculation: drafts copied from the token history by the n-gram methods of
# llama.cpp (`--spec-type ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod` and
# `ngram-cache`; common/ngram-map.cpp, ngram-mod.cpp, ngram-cache.cpp). Each drafter takes the
# tokens so far, the last of which the target has not run, and proposes the tokens that
# followed an earlier occurrence of the text before it. They produce the drafts llama.cpp's do
# for the same history, ties in the cache's counts aside. Token ids are 0-based, as in the
# model; the code below indexes the history the way llama.cpp does (`at(hist, i)` is its
# `tokens[i]`) so that each loop reads like its original.

"""
    LookupDrafter

A source of draft tokens that reads the token history only. Each drafter implements
`lookup_begin!(d, prompt)`, which starts a request, `lookup_draft!(out, d, hist)`, which
fills `out` with the draft for `hist` (the prompt and the tokens chosen so far, ending in the
last one, which the target has not yet run; an empty draft is no proposal), and
`lookup_accept!(d, n)`, which reports how many tokens of the draft it made were kept.
"""
abstract type LookupDrafter end

# `tokens[i]` of llama.cpp's 0-based history.
@inline at(hist::Vector{Int}, i::Integer) = hist[i + 1]

lookup_begin!(::LookupDrafter, prompt::Vector{Int}) = nothing
lookup_accept!(::LookupDrafter, n::Int) = nothing

# --- ngram-simple ---------------------------------------------------------------------------

"""
    NgramSimple(n, m)

`ngram-simple`: the latest earlier place where the last `n` tokens occurred, and the `m`
tokens after it (fewer where the history ends first; a draft shorter than `n` is dropped).
`--spec-ngram-simple-size-n` and `-size-m`, defaults 12 and 48.
"""
struct NgramSimple <: LookupDrafter
    n::Int
    m::Int
end

function lookup_draft!(out::Vector{Int}, d::NgramSimple, hist::Vector{Int})
    empty!(out)
    cur_len = length(hist) - 1
    n, m = d.n, d.m
    # n + m + 1 tokens are needed before a draft is tried.
    cur_len <= n + m + 1 && return out
    sampled = hist[end]
    match_pos = 0   # position 0 is no match
    # Backwards, skipping the occurrence the history ends in.
    for j in (cur_len - n - 1):-1:1
        match = true
        for k in 0:(n - 1)
            p = k < n - 1 ? at(hist, cur_len - n + 1 + k) : sampled
            if at(hist, j + k) != p
                match = false
                break
            end
        end
        if match
            match_pos = j
            break
        end
    end
    iszero(match_pos) && return out
    copy_max = min(m, cur_len - (match_pos + n))
    copy_max < n && return out
    for j in 0:(copy_max - 1)
        push!(out, at(hist, match_pos + n + j))
    end
    return out
end

# --- ngram-map-k and ngram-map-k4v ------------------------------------------------------------

# Values kept for each key n-gram, and the entries of the hash map from n-grams to positions.
const NGRAM_MAP_VALUES = 4
const NGRAM_MAP_HASH_SIZE = 262144
# Counts saturate here.
const NGRAM_MAP_MAX_COUNT = 16380

mutable struct MapValue
    value_idx::Int      # where the m-gram begins in the history (0: unused)
    value_num::Int      # how often it followed the key
    n_accepted::Int     # tokens kept at the last draft that used it
end

mutable struct MapKey
    key_idx::Int        # where the key n-gram was first found
    stat_idx::Int       # the history up to here is counted in `key_num` and the values
    key_num::Int
    values::NTuple{NGRAM_MAP_VALUES, MapValue}
end

"""
    NgramMap(n, m, min_hits; key_only)

`ngram-map-k` (`key_only = true`) and `ngram-map-k4v`: a map from the key n-grams that recur
in the history to the (up to four) m-grams that followed them. A draft is the `m` tokens
(fewer when the last draft of the key kept fewer) after the latest earlier place of the last
`n` tokens; with values, only when the key has occurred `min_hits` times and one value is more
than twice as frequent as the others together. `--spec-ngram-map-k-size-n`, `-size-m`,
`-min-hits` (and the same for `map-k4v`), defaults 12, 48 and 1.
"""
mutable struct NgramMap <: LookupDrafter
    size_key::Int
    size_value::Int
    key_only::Bool
    min_hits::Int
    keys::Vector{MapKey}
    size_last_begin::Int      # tokens in the prompt at the start of the request
    last_draft_created::Bool
    last_draft_key::Int       # index into `keys` of the last draft's key (0: none)
    last_draft_value::Int     # which of its values the draft followed
    idx_last_check::Int
    key_map::Vector{UInt32}   # hash of an n-gram => where it begins (0: none)
    key_map_last_idx::Int     # the key map covers positions down to here
    key_tokens::Vector{Int}
end

function NgramMap(n::Integer, m::Integer, min_hits::Integer; key_only::Bool)
    return NgramMap(n, m, key_only, min_hits, MapKey[], 0, false, 0, 0, 0, zeros(UInt32, NGRAM_MAP_HASH_SIZE), 0, Int[])
end

# llama.cpp's `common_ngram_map_hash`: 32-bit multiplicative hash of `len` tokens from `start`.
function ngram_map_hash(v::Vector{Int}, start::Integer, len::Integer)
    h = UInt32(0)
    for i in 0:(len - 1)
        h = h * 0x9e3779b1 + (at(v, start + i) % UInt32)
    end
    return h
end

map_slot(h::UInt32) = Int(h % UInt32(NGRAM_MAP_HASH_SIZE)) + 1

# Whether the n-gram at `start` in `inp` is `kt`.
function same_ngram(inp::Vector{Int}, start::Integer, kt::Vector{Int}, n::Integer)
    for k in 0:(n - 1)
        at(inp, start + k) == kt[k + 1] || return false
    end
    return true
end

# Drops what a shorter history than before leaves out (a request whose prompt is shorter than
# the last, a conversation whose earlier turns were edited).
function lookup_begin!(map::NgramMap, tokens::Vector{Int})
    size_begin = length(tokens)
    idx_begin_cleanup = map.size_last_begin
    if idx_begin_cleanup > size_begin
        idx_begin_cleanup = size_begin > map.size_key + map.size_value ? size_begin - map.size_key - map.size_value : 0
    end
    if size_begin < map.idx_last_check
        for i in eachindex(map.key_map)
            k = map.key_map[i]
            !iszero(k) && k >= idx_begin_cleanup && (map.key_map[i] = 0)
        end
        map.key_map_last_idx = idx_begin_cleanup > 0 ? idx_begin_cleanup - 1 : 0
        for i in length(map.keys):-1:1
            key = map.keys[i]
            if key.key_idx >= idx_begin_cleanup
                deleteat!(map.keys, i)
                continue
            end
            map.key_only && continue
            for j in (NGRAM_MAP_VALUES - 1):-1:0
                value = key.values[j + 1]
                if !iszero(value.value_idx) && value.value_idx >= idx_begin_cleanup
                    # Later values move one slot left; the last slot is cleared.
                    for k in j:(NGRAM_MAP_VALUES - 2)
                        a, b = key.values[k + 1], key.values[k + 2]
                        a.value_idx, a.value_num, a.n_accepted = b.value_idx, b.value_num, b.n_accepted
                    end
                    last = key.values[NGRAM_MAP_VALUES]
                    last.value_idx = 0
                    last.value_num = 0
                end
            end
            iszero(key.values[1].value_idx) && deleteat!(map.keys, i)
        end
    end
    map.idx_last_check = size_begin
    map.size_last_begin = size_begin
    return nothing
end

function lookup_draft!(out::Vector{Int}, map::NgramMap, inp::Vector{Int})
    empty!(out)
    map.last_draft_created = false
    map.last_draft_key = 0
    map.last_draft_value = 0
    cur_len = length(inp) - 1
    sampled = inp[end]
    n, m = map.size_key, map.size_value
    cur_len < 2n + m && return out
    map.idx_last_check > cur_len && throw(ErrorException(lazy"the n-gram map checked $(map.idx_last_check) tokens, more than the history's $cur_len: lookup_begin! was not called for this request"))
    map.idx_last_check = cur_len
    map.size_last_begin > cur_len && throw(ErrorException(lazy"the prompt had $(map.size_last_begin) tokens, more than the history's $cur_len"))

    # The key n-gram: the last n tokens of the history.
    kt = map.key_tokens
    resize!(kt, n)
    for j in (cur_len - n + 1):(cur_len - 1)
        kt[j - (cur_len - n + 1) + 1] = at(inp, j)
    end
    kt[n] = sampled

    match_pos = 0
    idx_key = Int(map.key_map[map_slot(ngram_map_hash(kt, 0, n))])
    if !iszero(idx_key) && idx_key < cur_len - n - m - 1 && same_ngram(inp, idx_key, kt, n)
        match_pos = idx_key
    end
    if iszero(match_pos) && map.size_last_begin > n + m + 1
        # The prompt, latest first, past what the map covers.
        for j in (map.size_last_begin - n - m - 1):-1:(map.key_map_last_idx + 1)
            if same_ngram(inp, j, kt, n)
                match_pos = j
                break
            end
        end
    end
    if iszero(match_pos)
        # The tokens after the prompt, which a reasoning chat may later drop or reorder.
        for j in (cur_len - n - m - 1):-1:(max(map.size_last_begin, map.key_map_last_idx) + 1)
            if same_ngram(inp, j, kt, n)
                match_pos = j
                break
            end
        end
    end

    # Index the n-grams just searched, in the same order.
    if map.size_last_begin > n + m + 1
        for j in (map.size_last_begin - n - m - 1):-1:(map.key_map_last_idx + 1)
            s = map_slot(ngram_map_hash(inp, j, n))
            iszero(map.key_map[s]) && (map.key_map[s] = UInt32(j))
        end
    end
    for j in (cur_len - n - m - 1):-1:(max(map.size_last_begin, map.key_map_last_idx) + 1)
        s = map_slot(ngram_map_hash(inp, j, n))
        iszero(map.key_map[s]) && (map.key_map[s] = UInt32(j))
    end
    map.key_map_last_idx = max(cur_len - n - m - 1, map.key_map_last_idx)

    iszero(match_pos) && return out

    # The statistics of the key.
    key_offset = 0
    for i in eachindex(map.keys)
        if same_ngram(inp, map.keys[i].key_idx, kt, n)
            key_offset = i
            break
        end
    end
    if iszero(key_offset)
        push!(map.keys, MapKey(match_pos, 0, 0, ntuple(_ -> MapValue(0, 0, m), NGRAM_MAP_VALUES)))
        key_offset = length(map.keys)
    end
    key = map.keys[key_offset]
    key.key_num = min(key.key_num + 1, NGRAM_MAP_MAX_COUNT)

    if map.key_only
        # The m tokens after the key, fewer when the last draft kept fewer.
        for i in 0:(min(m, key.values[1].n_accepted) - 1)
            push!(out, at(inp, match_pos + n + i))
        end
        map.last_draft_created = true
        map.last_draft_key = key_offset
        map.last_draft_value = 1
        return out
    end

    key.key_num < map.min_hits && return out

    # Count the m-grams that followed the key since the statistics were last brought up to date.
    for i in key.stat_idx:match_pos
        same_ngram(inp, i, kt, n) || continue
        value_at = i + n
        idx_value = 0
        for v in 1:NGRAM_MAP_VALUES
            val = key.values[v]
            if iszero(val.value_idx)
                # An empty slot: a new m-gram after the key.
                val.value_idx = value_at
                val.value_num = 0
                val.n_accepted = m
                idx_value = v
                break
            end
            same = true
            for j in 0:(m - 1)
                if at(inp, value_at + j) != at(inp, val.value_idx + j)
                    same = false
                    break
                end
            end
            if same
                idx_value = v
                break
            end
        end
        if idx_value > 0
            val = key.values[idx_value]
            val.value_num = min(val.value_num + 1, NGRAM_MAP_MAX_COUNT)
        end
    end
    key.stat_idx = match_pos

    max_occur = 0
    slot_max = 1
    for v in 1:NGRAM_MAP_VALUES
        c = key.values[v].value_num
        if c > max_occur
            max_occur = c
            slot_max = v
        end
    end
    sum_occur = 0
    for v in 1:NGRAM_MAP_VALUES
        v == slot_max || (sum_occur += key.values[v].value_num)
    end
    # The most frequent value must be more than twice as frequent as the rest together.
    sum_occur > 0 && max_occur < 2 * sum_occur && return out

    # The tokens are those after the latest match, not after the most frequent value's first one.
    for i in 0:(min(m, key.values[slot_max].n_accepted) - 1)
        push!(out, at(inp, match_pos + n + i))
    end
    map.last_draft_created = true
    map.last_draft_key = key_offset
    map.last_draft_value = slot_max
    return out
end

function lookup_accept!(map::NgramMap, n::Int)
    map.last_draft_created || return nothing
    map.keys[map.last_draft_key].values[map.last_draft_value].n_accepted = n
    return nothing
end

# --- ngram-mod --------------------------------------------------------------------------------

const NGRAM_MOD_SIZE = 4 * 1024 * 1024
const NGRAM_MOD_EMPTY = Int32(-1)

"""
    NgramMod(n_match, n_min, n_max)

`ngram-mod`: a hash table from the hash of `n_match` tokens to the token that followed them
last, over the prompt and the reply. A draft follows the table token by token, up to `n_max`
tokens, and is dropped when it ends before `n_min`. The table empties when more than a quarter
of it is used after a prompt, and after five drafts in a row of which under a quarter was kept.
`--spec-ngram-mod-n-match`, `-n-min` and `-n-max`, defaults 24, 48 and 64.
"""
mutable struct NgramMod <: LookupDrafter
    n_match::Int
    n_min::Int
    n_max::Int
    entries::Vector{Int32}
    used::Int
    i_last::Int        # history positions below this are in the table
    n_draft_last::Int
    n_low::Int
    buf::Vector{Int}
end

function NgramMod(n_match::Integer, n_min::Integer, n_max::Integer)
    n_match >= 1 || throw(ArgumentError(lazy"n_match = $n_match must be at least 1"))
    n_min >= 0 && n_max >= 0 || throw(ArgumentError(lazy"n_min = $n_min and n_max = $n_max must not be negative"))
    return NgramMod(n_match, n_min, n_max, fill(NGRAM_MOD_EMPTY, NGRAM_MOD_SIZE), 0, 0, 0, 0, Int[])
end

# The slot of the `d.n_match` tokens from `start`.
function mod_slot(d::NgramMod, v::Vector{Int}, start::Integer)
    res = UInt64(0)
    for i in 0:(d.n_match - 1)
        res = res * 0x5851f42d4c957f2d + (Int64(at(v, start + i)) % UInt64)
    end
    return Int(res % UInt64(NGRAM_MOD_SIZE)) + 1
end

# Records that the token at `start + n_match` follows the n-gram at `start`.
function mod_add!(d::NgramMod, v::Vector{Int}, start::Integer)
    i = mod_slot(d, v, start)
    d.entries[i] == NGRAM_MOD_EMPTY && (d.used += 1)
    d.entries[i] = Int32(at(v, start + d.n_match))
    return nothing
end

function mod_reset!(d::NgramMod)
    fill!(d.entries, NGRAM_MOD_EMPTY)
    d.used = 0
    return nothing
end

function lookup_begin!(d::NgramMod, prompt::Vector{Int})
    d.i_last = 0
    d.n_draft_last = 0
    n = d.n_match
    length(prompt) < n && return nothing
    for i in 0:(length(prompt) - n - 1)
        mod_add!(d, prompt, i)
    end
    d.i_last = length(prompt) - n
    d.used / NGRAM_MOD_SIZE > 0.25 && mod_reset!(d)
    return nothing
end

function lookup_draft!(out::Vector{Int}, d::NgramMod, hist::Vector{Int})
    empty!(out)
    d.n_draft_last = 0
    cur_len = length(hist) - 1
    n = d.n_match
    cur_len < n && return out
    # The table takes the new tokens in chunks.
    if d.i_last + 32 < cur_len
        for i in d.i_last:(cur_len - n - 1)
            mod_add!(d, hist, i)
        end
        d.i_last = cur_len - n
    end
    buf = d.buf
    resize!(buf, n + d.n_max)
    for i in 0:(n - 2)
        buf[i + 1] = at(hist, cur_len - n + 1 + i)
    end
    buf[n] = hist[end]
    total = n + d.n_max
    for i in 0:(d.n_max - 1)
        token = d.entries[mod_slot(d, buf, i)]
        if token == NGRAM_MOD_EMPTY
            i < d.n_min && return out
            total = n + i
            break
        end
        buf[n + i + 1] = Int(token)
    end
    for i in (n + 1):total
        push!(out, buf[i])
    end
    d.n_draft_last = length(out)
    return out
end

function lookup_accept!(d::NgramMod, n::Int)
    d.n_draft_last > 0 || return nothing
    if n / d.n_draft_last < 0.25
        d.n_low += 1
        if d.n_low >= 5
            mod_reset!(d)
            d.n_low = 0
            d.i_last = 0
        end
    else
        d.n_low = 0
    end
    return nothing
end

# --- ngram-cache ------------------------------------------------------------------------------

const NGRAM_MIN = 1
const NGRAM_MAX = 4
const NGRAM_STATIC = 2
const NGRAM_NULL = Int32(-1)

# An n-gram of up to `NGRAM_MAX` tokens, the rest `NGRAM_NULL`; the tokens that followed it, with counts.
const NgramKey = NTuple{NGRAM_MAX, Int32}
const NgramPart = Dict{Int32, Int32}
const NgramTable = Dict{NgramKey, NgramPart}

ngram_key(v::Vector{Int}, start::Integer, size::Integer) = ntuple(k -> k <= size ? Int32(at(v, start + k - 1)) : NGRAM_NULL, Val(NGRAM_MAX))

# A draft is aborted when the counts of the n-gram's followers are under these (by n-gram size).
const DRAFT_MIN_SAMPLE_LAX = (2, 2, 1, 1)
const DRAFT_MIN_PERCENT_LAX = (66, 50, 50, 50)
const DRAFT_MIN_SAMPLE_STRICT = (4, 3, 2, 2)
const DRAFT_MIN_PERCENT_STRICT = (75, 66, 66, 66)

"""
    NgramCache(; static = nothing, dynamic = nothing)

`ngram-cache`: the lookup decoding of llama.cpp's `llama-lookup`. Three tables map n-grams of 1
to 4 tokens to the counts of the tokens that followed them: one of this server's own prompts and
replies (`context`), one loaded from the `dynamic` file (`-lcd`, merged with `context` and saved
when the server stops), and a read-only one loaded from the `static` file (`-lcs`) of a text
corpus. A draft token is the best follower of the longest n-gram the context table is sure of,
else of the dynamic table's, each weighted by the static table; failing both, the static
table's follower of the last two tokens. Up to 8 tokens are drafted.
When counts tie, the lower token id wins (llama.cpp takes the first in a hash map's order).
"""
mutable struct NgramCache <: LookupDrafter
    n_draft::Int
    context::NgramTable
    dynamic::NgramTable
    static::NgramTable
    cache_size::Int
    dynamic_path::Union{Nothing, String}
    work::Vector{Int}
end

function NgramCache(; static::Union{Nothing, AbstractString} = nothing, dynamic::Union{Nothing, AbstractString} = nothing)
    st = isnothing(static) ? NgramTable() : ngram_cache_load(static)
    dy = isnothing(dynamic) || !ispath(dynamic) ? NgramTable() : ngram_cache_load(dynamic)
    return NgramCache(8, NgramTable(), dy, st, 0, isnothing(dynamic) ? nothing : String(dynamic), Int[])
end

# Counts the n-grams of `NGRAM_MIN` to `NGRAM_MAX` tokens that end in the last `nnew` tokens of `inp`.
function ngram_cache_update!(cache::NgramTable, inp::Vector{Int}, nnew::Integer)
    inp_size = length(inp)
    for size in NGRAM_MIN:NGRAM_MAX
        for i in max(inp_size - nnew, size):(inp_size - 1)
            part = get!(NgramPart, cache, ngram_key(inp, i - size, size))
            token = Int32(at(inp, i))
            part[token] = get(part, token, Int32(0)) + Int32(1)
        end
    end
    return cache
end

# The `i`th token of `inp` followed by the draft (whose first entry is the token `inp` ends in).
@inline spec_token(inp::Vector{Int}, draft::Vector{Int}, i::Integer) = i < length(inp) ? at(inp, i) : draft[2 + i - length(inp)]

# A token from the static table alone: its commonest follower of `ngram`, if sure enough.
function try_draft_static(static::NgramTable, ngram::NgramKey)
    part = get(static, ngram, nothing)
    isnothing(part) && return NGRAM_NULL
    max_count = Int32(0)
    sum_count = 0
    max_token = NGRAM_NULL
    for (token, count) in part
        if count > max_count || (count == max_count && token < max_token)
            max_token = token
            max_count = count
        end
        sum_count += count
    end
    sum_count < DRAFT_MIN_SAMPLE_LAX[NGRAM_STATIC] && return NGRAM_NULL
    100 * max_count < DRAFT_MIN_PERCENT_LAX[NGRAM_STATIC] * sum_count && return NGRAM_NULL
    return max_token
end

# A token from `primary` (the context or dynamic table), weighted by the static follower counts
# `part_static`: the follower of the longest n-gram of `ngrams` whose followers are enough and agree enough.
function try_draft_primary(primary::NgramTable, ngrams::NTuple{NGRAM_MAX, NgramKey}, part_static::Union{Nothing, NgramPart}, min_sample, min_percent)
    for i in NGRAM_MAX:-1:1
        part = get(primary, ngrams[i], nothing)
        isnothing(part) && continue
        max_primary = 0
        max_static = 0
        sum_primary = 0
        max_token = NGRAM_NULL
        for (token, c) in part
            count_primary = Int(c)
            s = isnothing(part_static) ? nothing : get(part_static, token, nothing)
            count_static = isnothing(s) ? 1 : 100 * Int(s)
            p, q = count_primary * count_static, max_primary * max_static
            if p > q || (p == q && token < max_token)
                max_token = token
                max_primary = count_primary
                max_static = count_static
            end
            sum_primary += count_primary
        end
        sum_primary < min_sample[i] && continue
        100 * max_primary < min_percent[i] * sum_primary && continue
        return max_token
    end
    return NGRAM_NULL
end

function lookup_draft!(out::Vector{Int}, d::NgramCache, inp::Vector{Int})
    empty!(out)
    inp_size = length(inp)
    # The context table takes the whole history, so that n-grams ending in the new tokens have their lead.
    if d.cache_size < inp_size
        ngram_cache_update!(d.context, inp, inp_size - d.cache_size)
        d.cache_size = inp_size
    end
    # The longest n-gram reaches `NGRAM_MAX` tokens back; llama.cpp reads before the history here.
    inp_size < NGRAM_MAX && return out
    work = d.work
    empty!(work)
    push!(work, inp[end])
    while length(work) - 1 < d.n_draft
        start_static = inp_size - NGRAM_STATIC + length(work) - 1
        ngram_static = ntuple(k -> k <= NGRAM_STATIC ? Int32(spec_token(inp, work, start_static + k - 1)) : NGRAM_NULL, Val(NGRAM_MAX))
        part_static = get(d.static, ngram_static, nothing)
        ngrams = ntuple(Val(NGRAM_MAX)) do s
            start = inp_size - s + length(work) - 1
            ntuple(k -> k <= s ? Int32(spec_token(inp, work, start + k - 1)) : NGRAM_NULL, Val(NGRAM_MAX))
        end
        token = try_draft_primary(d.context, ngrams, part_static, DRAFT_MIN_SAMPLE_LAX, DRAFT_MIN_PERCENT_LAX)
        token == NGRAM_NULL && (token = try_draft_primary(d.dynamic, ngrams, part_static, DRAFT_MIN_SAMPLE_STRICT, DRAFT_MIN_PERCENT_STRICT))
        token == NGRAM_NULL && (token = try_draft_static(d.static, ngram_static))
        token == NGRAM_NULL && break
        push!(work, Int(token))
    end
    for i in 2:length(work)
        push!(out, work[i])
    end
    return out
end

lookup_begin!(d::NgramCache, ::Vector{Int}) = (d.cache_size = 0; nothing)

# Adds the counts of `add` to `target`.
function ngram_cache_merge!(target::NgramTable, add::NgramTable)
    for (ngram, part) in add
        into = get!(NgramPart, target, ngram)
        for (token, count) in part
            into[token] = get(into, token, Int32(0)) + count
        end
    end
    return target
end

"""
    ngram_cache_save(path, cache)
    ngram_cache_load(path) -> cache

llama.cpp's lookup cache file (`common_ngram_cache_save`): for each n-gram its four tokens
(`-1` past its length), the number of followers, then each follower and its count, all
little-endian `Int32`.
"""
function ngram_cache_save(path::AbstractString, cache::NgramTable)
    words = Int32[]
    for (ngram, part) in cache
        isempty(part) && throw(ArgumentError("an n-gram has no followers"))
        append!(words, ngram)
        push!(words, Int32(length(part)))
        for (token, count) in part
            count > 0 || throw(ArgumentError(lazy"count $count of token $token is not positive"))
            push!(words, token, count)
        end
    end
    write(path, map(htol, words))
    return nothing
end

function ngram_cache_load(path::AbstractString)
    bytes = read(path)
    iszero(length(bytes) % 4) || throw(ArgumentError(lazy"$path is not a lookup cache: its size is not a multiple of 4 bytes"))
    words = map(ltoh, reinterpret(Int32, bytes))
    cache = NgramTable()
    i = 1
    while i <= length(words)
        i + NGRAM_MAX <= length(words) || throw(ArgumentError(lazy"$path ends inside an n-gram"))
        ngram = NgramKey(ntuple(k -> words[i + k - 1], Val(NGRAM_MAX)))
        ntokens = words[i + NGRAM_MAX]
        ntokens > 0 || throw(ArgumentError(lazy"$path has an n-gram with $ntokens followers"))
        i += NGRAM_MAX + 1
        i + 2 * ntokens - 1 <= length(words) || throw(ArgumentError(lazy"$path ends inside the followers of an n-gram"))
        part = NgramPart()
        for _ in 1:ntokens
            words[i + 1] > 0 || throw(ArgumentError(lazy"$path has the non-positive count $(words[i + 1])"))
            part[words[i]] = words[i + 1]
            i += 2
        end
        cache[ngram] = part
    end
    return cache
end

# --- the drafters of a run ---------------------------------------------------------------------

"""
    Lookup(types; <parameters>)

The lookup drafters of `types` (names as llama.cpp's `--spec-type`: `"ngram-simple"`,
`"ngram-map-k"`, `"ngram-map-k4v"`, `"ngram-mod"`, `"ngram-cache"`), asked in that order: the
draft of a cycle is the first non-empty one, cut to the room the cycle has. The parameters
are the flags' names with underscores, with llama.cpp's defaults: `spec_ngram_simple_size_n = 12`,
`spec_ngram_simple_size_m = 48`, `spec_ngram_simple_min_hits = 1`, the same three for
`spec_ngram_map_k_` and `spec_ngram_map_k4v_`, `spec_ngram_mod_n_match = 24`,
`spec_ngram_mod_n_min = 48`, `spec_ngram_mod_n_max = 64`, and the lookup caches
`lookup_cache_static` and `lookup_cache_dynamic` (paths; `nothing`).
"""
mutable struct Lookup{T <: Tuple}
    drafters::T
    draft::Vector{Int}
    source::Int        # the drafter of the latest non-empty draft, 0 if the latest was empty
end

const LOOKUP_TYPES = ("ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache")

function Lookup(
        types::AbstractVector{<:AbstractString};
        spec_ngram_simple_size_n = 12, spec_ngram_simple_size_m = 48, spec_ngram_simple_min_hits = 1,
        spec_ngram_map_k_size_n = 12, spec_ngram_map_k_size_m = 48, spec_ngram_map_k_min_hits = 1,
        spec_ngram_map_k4v_size_n = 12, spec_ngram_map_k4v_size_m = 48, spec_ngram_map_k4v_min_hits = 1,
        spec_ngram_mod_n_match = 24, spec_ngram_mod_n_min = 48, spec_ngram_mod_n_max = 64,
        lookup_cache_static = nothing, lookup_cache_dynamic = nothing,
    )
    for t in types
        t in LOOKUP_TYPES || throw(ArgumentError("unknown lookup type $(repr(t)); the types are " * join(LOOKUP_TYPES, ", ")))
    end
    check(name, v, lo, hi = typemax(Int)) = lo <= v <= hi || throw(ArgumentError(lazy"$name = $v must be between $lo and $hi"))
    for (name, size_n, size_m, hits) in (
            ("ngram-simple", spec_ngram_simple_size_n, spec_ngram_simple_size_m, spec_ngram_simple_min_hits),
            ("ngram-map-k", spec_ngram_map_k_size_n, spec_ngram_map_k_size_m, spec_ngram_map_k_min_hits),
            ("ngram-map-k4v", spec_ngram_map_k4v_size_n, spec_ngram_map_k4v_size_m, spec_ngram_map_k4v_min_hits),
        )
        name in types || continue
        check("$name size n", size_n, 1, 1024)
        check("$name size m", size_m, 1, 1024)
        check("$name min hits", hits, 1)
    end
    if "ngram-mod" in types
        check("ngram-mod n-match", spec_ngram_mod_n_match, 1, 1024)
        check("ngram-mod n-min", spec_ngram_mod_n_min, 0, 1024)
        check("ngram-mod n-max", spec_ngram_mod_n_max, 0, 1024)
    end
    drafters = LookupDrafter[]
    "ngram-simple" in types && push!(drafters, NgramSimple(spec_ngram_simple_size_n, spec_ngram_simple_size_m))
    "ngram-map-k" in types && push!(drafters, NgramMap(spec_ngram_map_k_size_n, spec_ngram_map_k_size_m, spec_ngram_map_k_min_hits; key_only = true))
    "ngram-map-k4v" in types && push!(drafters, NgramMap(spec_ngram_map_k4v_size_n, spec_ngram_map_k4v_size_m, spec_ngram_map_k4v_min_hits; key_only = false))
    "ngram-mod" in types && push!(drafters, NgramMod(spec_ngram_mod_n_match, spec_ngram_mod_n_min, spec_ngram_mod_n_max))
    "ngram-cache" in types && push!(drafters, NgramCache(static = lookup_cache_static, dynamic = lookup_cache_dynamic))
    isempty(drafters) && throw(ArgumentError("no lookup type given"))
    # A tuple of the concrete drafter types, so that each call dispatches statically.
    t = Tuple{map(typeof, drafters)...}(Tuple(drafters))
    return Lookup(t, Int[], 0)
end

"""
    lookup_limit(l::Lookup) -> Int

The longest draft the drafters of `l` can make.
"""
lookup_limit(l::Lookup) = maximum(draft_limit, l.drafters)
draft_limit(d::NgramSimple) = d.m
draft_limit(d::NgramMap) = d.size_value
draft_limit(d::NgramMod) = d.n_max
draft_limit(d::NgramCache) = d.n_draft

lookup_begin!(l::Lookup, prompt::Vector{Int}) = (l.source = 0; foreach(d -> lookup_begin!(d, prompt), l.drafters); nothing)

"""
    lookup_draft!(l::Lookup, hist, nmax) -> draft

The draft of the first of `l`'s drafters that has one for `hist` (the tokens so far, ending in the
one the target has not run), at most `nmax` tokens; `l.draft`, empty when none has.
"""
function lookup_draft!(l::Lookup, hist::Vector{Int}, nmax::Int)
    empty!(l.draft)
    l.source = 0
    nmax > 0 || return l.draft
    l.source = first_draft!(l.draft, l.drafters, hist, nmax, 1)
    return l.draft
end

first_draft!(out::Vector{Int}, ::Tuple{}, hist::Vector{Int}, nmax::Int, i::Int) = 0
function first_draft!(out::Vector{Int}, ds::Tuple, hist::Vector{Int}, nmax::Int, i::Int)
    lookup_draft!(out, first(ds), hist)
    if !isempty(out)
        length(out) > nmax && resize!(out, nmax)
        return i
    end
    return first_draft!(out, Base.tail(ds), hist, nmax, i + 1)
end

"""
    lookup_accept!(l::Lookup, n)

Tells the drafter that made the latest draft that `n` of its tokens were kept.
"""
function lookup_accept!(l::Lookup, n::Int)
    iszero(l.source) || accept_at!(l.drafters, l.source, n)
    return nothing
end
accept_at!(::Tuple{}, i::Int, n::Int) = nothing
accept_at!(ds::Tuple, i::Int, n::Int) = isone(i) ? lookup_accept!(first(ds), n) : accept_at!(Base.tail(ds), i - 1, n)

"""
    lookup_close!(l::Lookup)

Ends the run: an `ngram-cache` with a dynamic file merges what it counted into it and writes it.
"""
function lookup_close!(l::Lookup)
    foreach(close_drafter!, l.drafters)
    return nothing
end
close_drafter!(::LookupDrafter) = nothing
function close_drafter!(d::NgramCache)
    isnothing(d.dynamic_path) && return nothing
    ngram_cache_merge!(d.dynamic, d.context)
    empty!(d.context)
    d.cache_size = 0
    ngram_cache_save(d.dynamic_path, d.dynamic)
    return nothing
end

"""
    spec_types_from_names(names) -> (lookup, mtp, dflash)

Splits the comma-separated `--spec-type` names of llama.cpp: the lookup types (see
[`Lookup`](@ref)), whether `draft-mtp` is among them, and the DFlash type among them
(`nothing`, `:dflash` or `:dflash2`; `:dflash2` if both are named). `none` is ignored, and so is `draft-loop`, which
[`spec_loop_draft`](@ref) reads; the other types llama.cpp has throw `ArgumentError`.
"""
function spec_types_from_names(names::AbstractString)
    lookup = String[]
    mtp = false
    dflash = nothing
    for name in split(names, ',')
        name = strip(name)
        if name == "draft-mtp"
            mtp = true
        elseif name == "draft-dflash2"
            dflash = :dflash2
        elseif name == "draft-dflash"
            dflash === :dflash2 || (dflash = :dflash)
        elseif name in LOOKUP_TYPES
            name in lookup || push!(lookup, name)
        elseif name != "none" && name != "draft-loop"
            known = ("draft-simple", "draft-eagle3", "draft-dspark")
            throw(ArgumentError(name in known ? lazy"speculative type $name is not supported" : lazy"unknown speculative type $(repr(name))"))
        end
    end
    return lookup, mtp, dflash
end

"""
    spec_loop_draft(names) -> Bool

Whether the comma-separated `--spec-type` names include `draft-loop`: a looped model drafting its own tokens at one
loop ([`LoopDraft`](@ref)).
"""
spec_loop_draft(names::AbstractString) = any(name -> strip(name) == "draft-loop", split(names, ','))
