# Grammar-constrained decoding: the pushdown automaton of a GBNF grammar, run over the bytes
# of the vocabulary's tokens.
#
# The semantics are llama.cpp's (`llama_grammar_*` in src/llama-grammar.cpp): the grammar's
# state is a set of pushdown stacks, each positioned at a terminal; a token is allowed when
# its text (as `detokenize!` writes it, special tokens included) is accepted from some stack,
# and a token that ends in the middle of a UTF-8 character is allowed when some continuation
# could satisfy the grammar. End-of-generation tokens are allowed exactly when some stack is
# empty, and a token with no text never is.
#
# Three structures make the automaton cheap to run:
#
#  - Stacks are interned as nodes of a tree (a node is a grammar position and the stack
#    below it), so a stack is an integer and a set of stacks a sorted vector of integers.
#  - A state is an interned set of stacks plus the pending bytes of a partial UTF-8
#    character, so it too is an integer. Each state has a row of 256 byte transitions that
#    fills in as bytes are tried: the grammar's deterministic automaton over bytes, built
#    lazily.
#  - The vocabulary is a trie of the tokens' bytes. The tokens allowed in a state are found by
#    a depth-first walk of the trie that follows byte transitions and drops a subtree when
#    its transition is dead, so a restrictive state costs a few nodes, not the vocabulary.
#
# A state's allowed-token mask is a bitset over the logits. Masks are computed only when a
# sampled token is rejected, and cached by state and by content.

const EMPTY_STACK = Int32(1)
const DEAD = Int32(-1)

"""
    TokenTrie(pieces, eog, nlogits)

The vocabulary as a trie of token texts. `pieces(id)` gives the bytes of the 0-based token
`id` for `id` in `0:nvocab-1` (`nvocab` is `length(eog)`), `eog[id + 1]` says whether it ends
generation, and `nlogits` is the length of the logits vector (at least `nvocab`). Tokens
with no text and end-of-generation tokens are not in the trie.
"""
struct TokenTrie
    nvocab::Int
    nlogits::Int
    bytes::Vector{UInt8} # every token's text, concatenated
    offsets::Vector{Int32} # token id + 1 => start of its text in `bytes`; one more entry at the end
    first_child::Vector{Int32} # node 1 is the root
    next_sibling::Vector{Int32}
    node_byte::Vector{UInt8}
    token_head::Vector{Int32} # node => first token (id + 1) whose text ends there, or 0
    token_next::Vector{Int32} # token id + 1 => the next at the same node, or 0
    eog_ids::Vector{Int32}
    usable::Vector{UInt32} # bitset of the tokens in the trie
end

nwords(nlogits) = cld(nlogits, 32)

@inline setbit!(words::Vector{UInt32}, id) = (words[(id >> 5) + 1] |= UInt32(1) << (id & 31); nothing)
@inline testbit(words::Vector{UInt32}, id) = !iszero(words[(id >> 5) + 1] & (UInt32(1) << (id & 31)))

function TokenTrie(pieces, eog::AbstractVector{Bool}, nlogits::Integer)
    nvocab = length(eog)
    nlogits >= nvocab || throw(ArgumentError("nlogits = $nlogits is below the vocabulary size $nvocab"))
    bytes = UInt8[]
    offsets = Vector{Int32}(undef, nvocab + 1)
    for id in 0:(nvocab - 1)
        offsets[id + 1] = length(bytes) + 1
        piece = pieces(id)
        nul = findfirst(iszero, piece)
        append!(bytes, isnothing(nul) ? piece : view(piece, 1:(nul - 1))) # a NUL ends the text
    end
    offsets[nvocab + 1] = length(bytes) + 1
    len(id) = Int(offsets[id + 2] - offsets[id + 1])
    ids = Int32[id for id in 0:(nvocab - 1) if !eog[id + 1] && len(id) > 0]
    usable = zeros(UInt32, nwords(nlogits))
    foreach(id -> setbit!(usable, id), ids)
    function text_less(a, b)
        la, lb = len(a), len(b)
        oa, ob = Int(offsets[a + 1]) - 1, Int(offsets[b + 1]) - 1
        for k in 1:min(la, lb)
            x, y = bytes[oa + k], bytes[ob + k]
            x == y || return x < y
        end
        return la < lb
    end
    sort!(ids; lt = text_less)
    first_child, next_sibling, last_child = Int32[0], Int32[0], Int32[0]
    node_byte, token_head = UInt8[0x00], Int32[0]
    token_next = zeros(Int32, nvocab)
    path = Int32[1] # path[d + 1] is the node at depth d of the previous token
    prev = nothing
    for id in ids
        l = len(id)
        o = Int(offsets[id + 1]) - 1
        lcp = 0
        if !isnothing(prev)
            po = Int(offsets[prev + 1]) - 1
            m = min(l, len(prev))
            while lcp < m && bytes[o + lcp + 1] == bytes[po + lcp + 1]
                lcp += 1
            end
        end
        resize!(path, lcp + 1)
        for d in (lcp + 1):l
            node = Int32(length(first_child) + 1)
            push!(first_child, 0)
            push!(next_sibling, 0)
            push!(last_child, 0)
            push!(node_byte, bytes[o + d])
            push!(token_head, 0)
            parent = path[end]
            if iszero(first_child[parent])
                first_child[parent] = node
            else
                next_sibling[last_child[parent]] = node
            end
            last_child[parent] = node
            push!(path, node)
        end
        node = path[end]
        token_next[id + 1] = token_head[node]
        token_head[node] = id + 1
        prev = id
    end
    return TokenTrie(
        nvocab, Int(nlogits), bytes, offsets, first_child, next_sibling, node_byte, token_head, token_next,
        Int32[id for id in 0:(nvocab - 1) if eog[id + 1]], usable,
    )
end

piece_range(t::TokenTrie, id) = Int(t.offsets[id + 1]):(Int(t.offsets[id + 2]) - 1)

# --- the grammar ---------------------------------------------------------------------------

mutable struct MaskEntry
    const uid::Int
    const words::Vector{UInt32}
    const allowed::Int # tokens the mask allows
    stamp::Int
end

const MASK_SERIAL = Threads.Atomic{Int}(0)

"""
    Grammar(gbnf::Gbnf)

The automaton of a parsed grammar, with the caches that make running it cheap: interned
stacks and states, byte transitions, and allowed-token masks. A `Grammar` is used by one
request at a time.
"""
mutable struct Grammar
    const etype::Vector{UInt8} # the grammar's elements, rules concatenated
    const evalue::Vector{UInt32}
    const rule_start::Vector{Int32} # 0-based rule index + 1 => index of its first element
    const root::Int
    const has_tokens::Bool
    # interned stacks; node 1 is the empty stack
    const parent::Vector{Int32}
    const top::Vector{Int32} # the element position at the top of the stack
    const stack_ids::Dict{UInt64, Int32}
    const advanced::Vector{Union{Nothing, Vector{Int32}}}
    const char_steps::Dict{UInt64, Vector{Int32}}
    # interned states
    const state_stacks::Vector{Vector{Int32}}
    const state_partial::Vector{UInt32} # the bits of the pending UTF-8 character
    const state_remain::Vector{Int8} # bytes it still needs
    const rows::Vector{Vector{Int32}} # byte + 1 => next state, `DEAD`, or 0 when not yet computed
    const state_ids::Dict{Tuple{Vector{Int32}, UInt32, Int8}, Int32}
    initial::Int32
    # masks
    const mask_of::Dict{Int32, MaskEntry}
    const mask_by_content::Dict{UInt64, Vector{MaskEntry}}
    clock::Int
    masks_built::Int
end

"States a grammar may hold at the start of a request; a larger automaton is rebuilt."
const MAX_STATES = 20_000
"Allowed-token masks a grammar keeps."
const MAX_MASKS = 256

function Grammar(g::Gbnf)
    etype, evalue = UInt8[], UInt32[]
    rule_start = Int32[]
    for rule in g.rules
        push!(rule_start, length(etype) + 1)
        for e in rule
            push!(etype, e.type)
            push!(evalue, e.value)
        end
    end
    gr = Grammar(
        etype, evalue, rule_start, g.root, any(t -> t == G_TOKEN || t == G_TOKEN_NOT, etype),
        Int32[], Int32[], Dict{UInt64, Int32}(), Union{Nothing, Vector{Int32}}[], Dict{UInt64, Vector{Int32}}(),
        Vector{Int32}[], UInt32[], Int8[], Vector{Int32}[], Dict{Tuple{Vector{Int32}, UInt32, Int8}, Int32}(), 0,
        Dict{Int32, MaskEntry}(), Dict{UInt64, Vector{MaskEntry}}(), 0, 0,
    )
    reset_states!(gr)
    return gr
end

# Forgets the interned stacks and states and the masks; the grammar itself is kept.
function reset_states!(g::Grammar)
    empty!(g.parent); empty!(g.top); empty!(g.stack_ids); empty!(g.advanced); empty!(g.char_steps)
    empty!(g.state_stacks); empty!(g.state_partial); empty!(g.state_remain); empty!(g.rows); empty!(g.state_ids)
    empty!(g.mask_of); empty!(g.mask_by_content)
    push!(g.parent, 0); push!(g.top, 0); push!(g.advanced, nothing) # the empty stack
    stacks = Int32[]
    pos = Int(g.rule_start[g.root + 1])
    while true
        s = is_end(g, pos) ? EMPTY_STACK : push_stack!(g, EMPTY_STACK, pos)
        append!(stacks, advance(g, s))
        while !is_end(g, pos)
            pos += 1
        end
        g.etype[pos] == G_ALT || break
        pos += 1
    end
    g.initial = intern_state!(g, stacks, UInt32(0), Int8(0))
    g.initial == DEAD && throw(GrammarError("the grammar accepts nothing"))
    return g
end

@inline is_end(g::Grammar, pos) = g.etype[pos] == G_END || g.etype[pos] == G_ALT

function push_stack!(g::Grammar, parent::Int32, pos::Integer)
    key = (UInt64(parent) << 32) | UInt64(pos)
    return get!(g.stack_ids, key) do
        push!(g.parent, parent)
        push!(g.top, pos)
        push!(g.advanced, nothing)
        Int32(length(g.parent))
    end
end

# The stacks that the stack `s` leads to by expanding rule references until each is
# positioned at a terminal (or is empty).
function advance(g::Grammar, s::Int32)
    memo = g.advanced[s]
    isnothing(memo) || return memo
    out = Int32[]
    todo = Int32[s]
    seen = Set{Int32}()
    while !isempty(todo)
        cur = pop!(todo)
        cur in seen && continue
        push!(seen, cur)
        if cur == EMPTY_STACK
            push!(out, cur)
            continue
        end
        p = Int(g.top[cur])
        t = g.etype[p]
        if t == G_RULE_REF
            sub = Int(g.rule_start[g.evalue[p] + 1])
            while true
                nxt = g.parent[cur]
                is_end(g, p + 1) || (nxt = push_stack!(g, nxt, p + 1))
                is_end(g, sub) || (nxt = push_stack!(g, nxt, sub))
                push!(todo, nxt)
                while !is_end(g, sub)
                    sub += 1
                end
                g.etype[sub] == G_ALT || break
                sub += 1
            end
        elseif t == G_CHAR || t == G_CHAR_NOT || t == G_CHAR_ANY || t == G_TOKEN || t == G_TOKEN_NOT
            push!(out, cur)
        else
            error("grammar stack at an element that is not a terminal or a rule reference")
        end
    end
    sort!(unique!(out))
    return g.advanced[s] = out
end

# Whether the code point `cp` satisfies the character class at `p`, and the position after it.
function match_char(g::Grammar, p::Int, cp::UInt32)
    positive = g.etype[p] == G_CHAR || g.etype[p] == G_CHAR_ANY
    found = false
    while true
        if g.etype[p + 1] == G_RNG_UPPER
            found |= g.evalue[p] <= cp <= g.evalue[p + 1]
            p += 2
        elseif g.etype[p] == G_CHAR_ANY
            found = true
            p += 1
        else
            found |= g.evalue[p] == cp
            p += 1
        end
        g.etype[p] == G_CHAR_ALT || break
    end
    return found == positive, p
end

# Whether some completion of the partial UTF-8 character (`value`, `remain` bytes to go) can
# satisfy the character class at `p`, as llama.cpp decides it for a token that ends inside a
# character: a negated class whose ranges merely overlap the completions rejects.
function match_partial(g::Grammar, p::Int, value::UInt32, remain::Integer)
    positive = g.etype[p] == G_CHAR || g.etype[p] == G_CHAR_ANY
    (remain < 0 || (remain == 1 && value < 2)) && return false
    low = value << (remain * 6)
    high = low | ((UInt32(1) << (remain * 6)) - UInt32(1))
    if iszero(low)
        remain == 2 && (low = UInt32(1) << 11)
        remain == 3 && (low = UInt32(1) << 16)
    end
    while true
        if g.etype[p + 1] == G_RNG_UPPER
            g.evalue[p] <= high && low <= g.evalue[p + 1] && return positive
            p += 2
        elseif g.etype[p] == G_CHAR_ANY
            return true
        else
            low <= g.evalue[p] <= high && return positive
            p += 1
        end
        g.etype[p] == G_CHAR_ALT || break
    end
    return !positive
end

# Whether a completion of the partial character can satisfy the class at `p`. It prunes only
# what no completion can satisfy, so a complete character is decided by `match_char` alone.
function partial_possible(g::Grammar, p::Int, value::UInt32, remain::Integer)
    positive = g.etype[p] == G_CHAR || g.etype[p] == G_CHAR_ANY
    positive && return match_partial(g, p, value, remain)
    (remain < 0 || (remain == 1 && value < 2)) && return false
    low = value << (remain * 6)
    high = low | ((UInt32(1) << (remain * 6)) - UInt32(1))
    if iszero(low)
        remain == 2 && (low = UInt32(1) << 11)
        remain == 3 && (low = UInt32(1) << 16)
    end
    while true
        if g.etype[p + 1] == G_RNG_UPPER
            g.evalue[p] <= low && high <= g.evalue[p + 1] && return false
            p += 2
        else
            g.evalue[p] == low == high && return false
            p += 1
        end
        g.etype[p] == G_CHAR_ALT || break
    end
    return true
end

# Whether a token may end in `state`: not inside a character that no stack accepts (llama.cpp's rule).
function ends_ok(g::Grammar, state::Int32)
    remain = Int(g.state_remain[state])
    iszero(remain) && return true
    value = g.state_partial[state]
    return any(s -> is_char_top(g, s) && match_partial(g, Int(g.top[s]), value, remain), g.state_stacks[state])
end

@inline function is_char_top(g::Grammar, s::Int32)
    s == EMPTY_STACK && return false
    t = g.etype[g.top[s]]
    return t == G_CHAR || t == G_CHAR_NOT || t == G_CHAR_ANY
end

# The stacks reached from stack `s` by the code point `cp`.
function step_char(g::Grammar, s::Int32, cp::UInt32)
    is_char_top(g, s) || return Int32[]
    return get!(g.char_steps, (UInt64(s) << 32) | cp) do
        matched, np = match_char(g, Int(g.top[s]), cp)
        matched || return Int32[]
        nxt = g.parent[s]
        is_end(g, np) || (nxt = push_stack!(g, nxt, np))
        advance(g, nxt)
    end
end

# The state with these stacks and pending character, or `DEAD` when no stack remains.
function intern_state!(g::Grammar, stacks::Vector{Int32}, partial::UInt32, remain::Int8)
    isempty(stacks) && return DEAD
    sort!(unique!(stacks))
    key = (stacks, partial, remain)
    id = get(g.state_ids, key, Int32(0))
    iszero(id) || return id
    length(g.state_stacks) >= 8 * MAX_STATES &&
        throw(GrammarError("the grammar has too many states ($(length(g.state_stacks))); simplify it"))
    push!(g.state_stacks, stacks)
    push!(g.state_partial, partial)
    push!(g.state_remain, remain)
    push!(g.rows, zeros(Int32, 256))
    id = Int32(length(g.state_stacks))
    g.state_ids[key] = id
    return id
end

# The state after the byte `b` from `state`, or `DEAD`.
@inline function step_byte!(g::Grammar, state::Int32, b::UInt8)
    v = g.rows[state][b + 1]
    iszero(v) || return v
    return g.rows[state][b + 1] = compute_step(g, state, b)
end

is_continuation(b::UInt8) = (b & 0xc0) == UInt8(0x80)

function compute_step(g::Grammar, state::Int32, b::UInt8)
    stacks = g.state_stacks[state]
    remain = Int(g.state_remain[state])
    value = g.state_partial[state]
    if remain > 0
        is_continuation(b) || return DEAD
        value = (value << 6) | UInt32(b & 0x3f)
        remain -= 1
        iszero(remain) && return step_code_point(g, stacks, value)
    elseif b < 0x80
        return step_code_point(g, stacks, UInt32(b))
    else
        # A continuation byte cannot start a character.
        is_continuation(b) && return DEAD
        remain = UTF8_LEN[(b >> 4) + 1] - 1
        value = UInt32(b & ((UInt8(1) << (7 - remain)) - UInt8(1)))
    end
    kept = Int32[s for s in stacks if is_char_top(g, s) && partial_possible(g, Int(g.top[s]), value, remain)]
    return intern_state!(g, kept, value, Int8(remain))
end

function step_code_point(g::Grammar, stacks, cp::UInt32)
    next = Int32[]
    for s in stacks
        append!(next, step_char(g, s, cp))
    end
    return intern_state!(g, next, UInt32(0), Int8(0))
end

@inline accepting(g::Grammar, state::Int32) = insorted(EMPTY_STACK, g.state_stacks[state])

"""
    accept_token(g::Grammar, trie::TokenTrie, state, id) -> state

The state after the 0-based token `id` from `state`, or 0 when the grammar does not allow it.
End-of-generation tokens leave the state as it is and are allowed only in an accepting state.
"""
function accept_token(g::Grammar, trie::TokenTrie, state::Int32, id::Integer)
    (0 <= id < trie.nvocab) || return Int32(0)
    if insorted(Int32(id), trie.eog_ids)
        return accepting(g, state) ? state : Int32(0)
    end
    r = piece_range(trie, id)
    isempty(r) && return Int32(0)
    s = state
    for k in r
        s = step_byte!(g, s, trie.bytes[k])
        s == DEAD && break
    end
    s != DEAD && !ends_ok(g, s) && (s = DEAD)
    if g.has_tokens
        next = s == DEAD ? Int32[] : copy(g.state_stacks[s])
        partial, remain = s == DEAD ? (UInt32(0), Int8(0)) : (g.state_partial[s], g.state_remain[s])
        for st in g.state_stacks[state]
            st == EMPTY_STACK && continue
            p = Int(g.top[st])
            t = g.etype[p]
            if (t == G_TOKEN && g.evalue[p] == id) || (t == G_TOKEN_NOT && g.evalue[p] != id)
                nxt = g.parent[st]
                is_end(g, p + 1) || (nxt = push_stack!(g, nxt, p + 1))
                append!(next, advance(g, nxt))
            end
        end
        s = intern_state!(g, next, partial, remain)
    end
    return s == DEAD ? Int32(0) : s
end

# --- masks -----------------------------------------------------------------------------------

function walk_mask!(words, g::Grammar, t::TokenTrie, node::Int32, state::Int32)
    tok = ends_ok(g, state) ? t.token_head[node] : Int32(0)
    while !iszero(tok)
        setbit!(words, tok - 1)
        tok = t.token_next[tok]
    end
    child = t.first_child[node]
    while !iszero(child)
        next = step_byte!(g, state, t.node_byte[child])
        next == DEAD || walk_mask!(words, g, t, child, next)
        child = t.next_sibling[child]
    end
    return nothing
end

"""
    compute_mask(g::Grammar, trie::TokenTrie, state) -> Vector{UInt32}

The bitset (bit `id` of the words, 0-based) of the tokens that [`accept_token`](@ref) allows
from `state`.
"""
function compute_mask(g::Grammar, t::TokenTrie, state::Int32)
    words = zeros(UInt32, nwords(t.nlogits))
    walk_mask!(words, g, t, Int32(1), state)
    if g.has_tokens
        for s in g.state_stacks[state]
            s == EMPTY_STACK && continue
            p = Int(g.top[s])
            if g.etype[p] == G_TOKEN
                id = Int(g.evalue[p])
                id < t.nvocab && testbit(t.usable, id) && setbit!(words, id)
            elseif g.etype[p] == G_TOKEN_NOT
                words .|= t.usable
                id = Int(g.evalue[p])
                id < t.nlogits && (words[(id >> 5) + 1] &= ~(UInt32(1) << (id & 31)))
            end
        end
    end
    if accepting(g, state)
        foreach(id -> setbit!(words, id), t.eog_ids)
    end
    return words
end

function content_hash(words::Vector{UInt32})
    h = UInt64(0xcbf29ce484222325)
    for w in words
        h = (h ⊻ w) * 0x00000100000001b3
    end
    return h
end

"""
    mask_for!(g::Grammar, trie::TokenTrie, state) -> MaskEntry

The allowed-token mask of `state`, from the cache or computed. Entries with equal content
are shared, and the least recently used are dropped beyond $MAX_MASKS. Throws
[`GrammarError`](@ref) when no token is allowed.
"""
function mask_for!(g::Grammar, t::TokenTrie, state::Int32)
    entry = get(g.mask_of, state, nothing)
    if isnothing(entry)
        words = compute_mask(g, t, state)
        g.masks_built += 1
        h = content_hash(words)
        bucket = get!(() -> MaskEntry[], g.mask_by_content, h)
        i = findfirst(e -> e.words == words, bucket)
        if isnothing(i)
            all(iszero, words) &&
                throw(GrammarError("the grammar allows no token here: no token of the vocabulary continues the output"))
            entry = MaskEntry(Threads.atomic_add!(MASK_SERIAL, 1) + 1, words, sum(count_ones, words), g.clock + 1)
            push!(bucket, entry)
            evict_masks!(g)
        else
            entry = bucket[i]
        end
        g.mask_of[state] = entry
    end
    entry.stamp = (g.clock += 1)
    return entry
end

function evict_masks!(g::Grammar)
    total = sum(length, values(g.mask_by_content))
    total > MAX_MASKS || return nothing
    stamps = sort!([e.stamp for b in values(g.mask_by_content) for e in b])
    cut = stamps[total - MAX_MASKS ÷ 2]
    for (h, bucket) in g.mask_by_content
        filter!(e -> e.stamp > cut, bucket)
        isempty(bucket) && delete!(g.mask_by_content, h)
    end
    filter!(kv -> kv.second.stamp > cut, g.mask_of)
    return nothing
end
