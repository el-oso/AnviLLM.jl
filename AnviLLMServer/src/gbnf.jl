# The GBNF grammar parser, following llama.cpp's `llama_grammar_parser` (src/llama-grammar.cpp):
# the same syntax, the same repetition rewriting into helper rules, and the same limits.
#
# A grammar is a flat vector of elements. Each rule is a run of elements ending in `G_END`;
# alternatives within a rule are separated by `G_ALT`. A character class is a `G_CHAR` or
# `G_CHAR_NOT` element followed by any number of `G_RNG_UPPER` (the upper end of the range
# that starts at the previous element) and `G_CHAR_ALT` (another alternative of the class).

const G_END = 0x00
const G_ALT = 0x01
const G_RULE_REF = 0x02
const G_CHAR = 0x03
const G_CHAR_NOT = 0x04
const G_RNG_UPPER = 0x05
const G_CHAR_ALT = 0x06
const G_CHAR_ANY = 0x07
const G_TOKEN = 0x08
const G_TOKEN_NOT = 0x09

const MAX_REPETITION_THRESHOLD = 2000
const GRAMMAR_RECURSIVE_LIMIT = 256

"""
    GrammarError(message)

A grammar or JSON schema that cannot be used; reported to the client as an HTTP 400.
"""
struct GrammarError <: Exception
    message::String
end
Base.showerror(io::IO, e::GrammarError) = print(io, e.message)

struct Elem
    type::UInt8
    value::UInt32
end

"""
    Gbnf

A parsed grammar: `rules[i + 1]` holds the elements of rule `i` (0-based, as in the
elements' `G_RULE_REF` values), `names` maps rule names to indices, and `root` is the index
of the start rule.
"""
struct Gbnf
    rules::Vector{Vector{Elem}}
    names::Dict{String, Int}
    root::Int
end

mutable struct GbnfParser
    const src::Vector{UInt8} # the text followed by a NUL, so that reads past the end see NUL
    const symbols::Dict{String, Int}
    const rules::Vector{Vector{Elem}}
    const token_id::Any # text -> token id, or nothing without a vocabulary
end

# The byte at `pos` (1-based); NUL at and past the end.
@inline byte_at(p::GbnfParser, pos) = pos <= length(p.src) ? p.src[pos] : 0x00

is_digit_char(c) = UInt8('0') <= c <= UInt8('9')
is_word_char(c) = (UInt8('a') <= c <= UInt8('z')) || (UInt8('A') <= c <= UInt8('Z')) || c == UInt8('-') || is_digit_char(c)

at_end(p::GbnfParser, pos) = iszero(byte_at(p, pos))

# The grammar text from `pos` on, for messages.
near(p::GbnfParser, pos) = String(p.src[min(pos, length(p.src)):(length(p.src) - 1)])

fail(p::GbnfParser, what, pos) = throw(GrammarError("$what at $(near(p, pos))"))

function parse_hex(p::GbnfParser, pos, size)
    value = UInt32(0)
    start = pos
    while pos < start + size && !at_end(p, pos)
        c = byte_at(p, pos)
        value <<= 4
        if UInt8('a') <= c <= UInt8('f')
            value += c - UInt8('a') + 10
        elseif UInt8('A') <= c <= UInt8('F')
            value += c - UInt8('A') + 10
        elseif is_digit_char(c)
            value += c - UInt8('0')
        else
            break
        end
        pos += 1
    end
    pos == start + size || fail(p, "expecting $size hex chars", start)
    return value, pos
end

const UTF8_LEN = (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4)

# The code point at `pos`, decoded as llama.cpp does (the input is assumed to be UTF-8).
function decode_utf8_at(p::GbnfParser, pos)
    first = byte_at(p, pos)
    len = UTF8_LEN[(first >> 4) + 1]
    value = UInt32(first & ((UInt8(1) << (8 - len)) - 1))
    pos += 1
    stop = pos - 1 + len
    while pos < stop && !at_end(p, pos)
        value = (value << 6) + (byte_at(p, pos) & 0x3f)
        pos += 1
    end
    return value, pos
end

function parse_char(p::GbnfParser, pos)
    c = byte_at(p, pos)
    if c == UInt8('\\')
        e = byte_at(p, pos + 1)
        e == UInt8('x') && return parse_hex(p, pos + 2, 2)
        e == UInt8('u') && return parse_hex(p, pos + 2, 4)
        e == UInt8('U') && return parse_hex(p, pos + 2, 8)
        e == UInt8('t') && return UInt32('\t'), pos + 2
        e == UInt8('r') && return UInt32('\r'), pos + 2
        e == UInt8('n') && return UInt32('\n'), pos + 2
        e in (UInt8('\\'), UInt8('"'), UInt8('['), UInt8(']'), UInt8('-')) && return UInt32(e), pos + 2
        fail(p, "unknown escape", pos)
    elseif !iszero(c)
        return decode_utf8_at(p, pos)
    end
    throw(GrammarError("unexpected end of input"))
end

function parse_space(p::GbnfParser, pos, newline_ok)
    while true
        c = byte_at(p, pos)
        if c == UInt8('#')
            while !at_end(p, pos) && byte_at(p, pos) != UInt8('\r') && byte_at(p, pos) != UInt8('\n')
                pos += 1
            end
        elseif c == UInt8(' ') || c == UInt8('\t') || (newline_ok && (c == UInt8('\r') || c == UInt8('\n')))
            pos += 1
        else
            return pos
        end
    end
    return
end

function parse_name(p::GbnfParser, pos)
    stop = pos
    while is_word_char(byte_at(p, stop))
        stop += 1
    end
    stop == pos && fail(p, "expecting name", pos)
    return stop
end

function parse_int_end(p::GbnfParser, pos)
    stop = pos
    while is_digit_char(byte_at(p, stop))
        stop += 1
    end
    stop == pos && fail(p, "expecting integer", pos)
    return stop
end

function parse_uint(p::GbnfParser, pos, stop, ::Type{T}) where {T}
    v = tryparse(T, String(p.src[pos:(stop - 1)]))
    isnothing(v) && fail(p, "integer out of range", pos)
    return v
end

# `<[id]>` or `<token>` (a text that is one token of the vocabulary), at `pos`.
function parse_token(p::GbnfParser, pos)
    start = pos
    byte_at(p, pos) == UInt8('<') || fail(p, "expecting '<'", pos)
    pos += 1
    if byte_at(p, pos) == UInt8('[')
        pos += 1
        stop = parse_int_end(p, pos)
        id = parse_uint(p, pos, stop, UInt64)
        id > typemax(UInt32) && fail(p, "parsed token id is too big", pos)
        pos = stop
        byte_at(p, pos) == UInt8(']') || fail(p, "expecting ']'", pos)
        pos += 1
        byte_at(p, pos) == UInt8('>') || fail(p, "expecting '>'", pos)
        return UInt32(id), pos + 1
    end
    isnothing(p.token_id) && fail(p, "no vocab to parse token", start)
    while !at_end(p, pos) && byte_at(p, pos) != UInt8('>')
        pos += 1
    end
    byte_at(p, pos) == UInt8('>') || fail(p, "expecting '>'", pos)
    pos += 1
    text = String(p.src[start:(pos - 1)])
    id = p.token_id(text)
    isnothing(id) && throw(GrammarError("invalid token '$text'"))
    return UInt32(id), pos
end

symbol_id!(p::GbnfParser, name::AbstractString) = get!(() -> length(p.symbols), p.symbols, String(name))

function generate_symbol_id!(p::GbnfParser, base)
    id = length(p.symbols)
    p.symbols[string(base, '_', id)] = id
    return id
end

function add_rule!(p::GbnfParser, id, rule)
    while length(p.rules) <= id
        push!(p.rules, Elem[])
    end
    return p.rules[id + 1] = rule
end

function parse_alternates(p::GbnfParser, pos, rule_name, rule_id, is_nested, depth)
    rule = Elem[]
    pos = parse_sequence(p, pos, rule_name, rule, is_nested, depth)
    while byte_at(p, pos) == UInt8('|')
        push!(rule, Elem(G_ALT, 0))
        pos = parse_space(p, pos + 1, true)
        pos = parse_sequence(p, pos, rule_name, rule, is_nested, depth)
    end
    push!(rule, Elem(G_END, 0))
    add_rule!(p, rule_id, rule)
    return pos
end

const NO_MAX = typemax(UInt64)

function parse_sequence(p::GbnfParser, pos, rule_name, rule::Vector{Elem}, is_nested, depth)
    last_sym_start = length(rule)
    n_prev_rules = UInt64(1)

    # Rewrites the item that starts at `last_sym_start` into `min_times` copies followed by
    # helper rules for the optional rest, as llama.cpp does.
    function repeat_item!(min_times::UInt64, max_times::UInt64)
        no_max = max_times == NO_MAX
        last_sym_start == length(rule) && fail(p, "expecting preceding item to */+/?/{", pos)
        prev_rule = rule[(last_sym_start + 1):end]
        total_rules = UInt64(1)
        if !no_max && max_times > 0
            total_rules = max_times
        elseif min_times > 0
            total_rules = min_times
        end
        if widemul(n_prev_rules, total_rules) > MAX_REPETITION_THRESHOLD
            throw(GrammarError("number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, please reduce the number of repetitions or rule complexity"))
        end
        if iszero(min_times)
            resize!(rule, last_sym_start)
        else
            for _ in 2:min_times
                append!(rule, prev_rule)
            end
        end
        last_rec_rule_id = 0
        n_opt = no_max ? UInt64(1) : max_times - min_times
        rec_rule = copy(prev_rule)
        for i in 0:(Int(n_opt) - 1)
            resize!(rec_rule, length(prev_rule))
            rec_rule_id = generate_symbol_id!(p, rule_name)
            if i > 0 || no_max
                push!(rec_rule, Elem(G_RULE_REF, no_max ? rec_rule_id : last_rec_rule_id))
            end
            push!(rec_rule, Elem(G_ALT, 0))
            push!(rec_rule, Elem(G_END, 0))
            add_rule!(p, rec_rule_id, copy(rec_rule))
            last_rec_rule_id = rec_rule_id
        end
        n_opt > 0 && push!(rule, Elem(G_RULE_REF, last_rec_rule_id))
        n_prev_rules *= total_rules
        return nothing
    end

    while !at_end(p, pos)
        c = byte_at(p, pos)
        if c == UInt8('"') # literal string
            pos += 1
            last_sym_start = length(rule)
            n_prev_rules = UInt64(1)
            while byte_at(p, pos) != UInt8('"')
                at_end(p, pos) && throw(GrammarError("unexpected end of input"))
                ch, pos = parse_char(p, pos)
                push!(rule, Elem(G_CHAR, ch))
            end
            pos = parse_space(p, pos + 1, is_nested)
        elseif c == UInt8('[') # character class
            pos += 1
            start_type = G_CHAR
            if byte_at(p, pos) == UInt8('^')
                pos += 1
                start_type = G_CHAR_NOT
            end
            last_sym_start = length(rule)
            n_prev_rules = UInt64(1)
            while byte_at(p, pos) != UInt8(']')
                at_end(p, pos) && throw(GrammarError("unexpected end of input"))
                ch, pos = parse_char(p, pos)
                type = last_sym_start < length(rule) ? G_CHAR_ALT : start_type
                push!(rule, Elem(type, ch))
                if byte_at(p, pos) == UInt8('-') && byte_at(p, pos + 1) != UInt8(']')
                    at_end(p, pos + 1) && throw(GrammarError("unexpected end of input"))
                    endch, pos = parse_char(p, pos + 1)
                    push!(rule, Elem(G_RNG_UPPER, endch))
                end
            end
            pos = parse_space(p, pos + 1, is_nested)
        elseif c == UInt8('<') || c == UInt8('!') # token
            type = G_TOKEN
            if c == UInt8('!')
                type = G_TOKEN_NOT
                pos += 1
            end
            id, stop = parse_token(p, pos)
            last_sym_start = length(rule)
            n_prev_rules = UInt64(1)
            push!(rule, Elem(type, id))
            pos = parse_space(p, stop, is_nested)
        elseif is_word_char(c) # rule reference
            stop = parse_name(p, pos)
            id = symbol_id!(p, String(p.src[pos:(stop - 1)]))
            pos = parse_space(p, stop, is_nested)
            last_sym_start = length(rule)
            n_prev_rules = UInt64(1)
            push!(rule, Elem(G_RULE_REF, id))
        elseif c == UInt8('(') # group
            depth >= GRAMMAR_RECURSIVE_LIMIT &&
                throw(GrammarError("grammar recursion depth limit exceeded (max $GRAMMAR_RECURSIVE_LIMIT), please reduce nesting depth"))
            pos = parse_space(p, pos + 1, true)
            n_rules_before = length(p.symbols)
            sub_id = generate_symbol_id!(p, rule_name)
            pos = parse_alternates(p, pos, rule_name, sub_id, true, depth + 1)
            n_prev_rules = UInt64(max(1, length(p.symbols) - n_rules_before))
            last_sym_start = length(rule)
            push!(rule, Elem(G_RULE_REF, sub_id))
            byte_at(p, pos) == UInt8(')') || fail(p, "expecting ')'", pos)
            pos = parse_space(p, pos + 1, is_nested)
        elseif c == UInt8('.')
            last_sym_start = length(rule)
            n_prev_rules = UInt64(1)
            push!(rule, Elem(G_CHAR_ANY, 0))
            pos = parse_space(p, pos + 1, is_nested)
        elseif c == UInt8('*')
            pos = parse_space(p, pos + 1, is_nested)
            repeat_item!(UInt64(0), NO_MAX)
        elseif c == UInt8('+')
            pos = parse_space(p, pos + 1, is_nested)
            repeat_item!(UInt64(1), NO_MAX)
        elseif c == UInt8('?')
            pos = parse_space(p, pos + 1, is_nested)
            repeat_item!(UInt64(0), UInt64(1))
        elseif c == UInt8('{')
            pos = parse_space(p, pos + 1, is_nested)
            is_digit_char(byte_at(p, pos)) || fail(p, "expecting an int", pos)
            stop = parse_int_end(p, pos)
            min_times = parse_uint(p, pos, stop, UInt64)
            pos = parse_space(p, stop, is_nested)
            max_times = NO_MAX
            if byte_at(p, pos) == UInt8('}')
                max_times = min_times
                pos = parse_space(p, pos + 1, is_nested)
            elseif byte_at(p, pos) == UInt8(',')
                pos = parse_space(p, pos + 1, is_nested)
                if is_digit_char(byte_at(p, pos))
                    stop = parse_int_end(p, pos)
                    max_times = parse_uint(p, pos, stop, UInt64)
                    pos = parse_space(p, stop, is_nested)
                end
                byte_at(p, pos) == UInt8('}') || fail(p, "expecting '}'", pos)
                pos = parse_space(p, pos + 1, is_nested)
            else
                fail(p, "expecting ','", pos)
            end
            min_times > MAX_REPETITION_THRESHOLD &&
                throw(GrammarError("number of repetitions exceeds sane defaults, please reduce the number of repetitions"))
            max_times != NO_MAX && max_times > MAX_REPETITION_THRESHOLD && (max_times = NO_MAX)
            repeat_item!(min_times, max_times)
        else
            break
        end
    end
    return pos
end

function parse_rule(p::GbnfParser, pos)
    name_end = parse_name(p, pos)
    name = String(p.src[pos:(name_end - 1)])
    pos = parse_space(p, name_end, false)
    rule_id = symbol_id!(p, name)
    (byte_at(p, pos) == UInt8(':') && byte_at(p, pos + 1) == UInt8(':') && byte_at(p, pos + 2) == UInt8('=')) ||
        fail(p, "expecting ::=", pos)
    pos = parse_space(p, pos + 3, true)
    pos = parse_alternates(p, pos, name, rule_id, false, 0)
    c = byte_at(p, pos)
    if c == UInt8('\r')
        pos += byte_at(p, pos + 1) == UInt8('\n') ? 2 : 1
    elseif c == UInt8('\n')
        pos += 1
    elseif !iszero(c)
        fail(p, "expecting newline or end", pos)
    end
    return parse_space(p, pos, true)
end

@inline is_end_of_sequence(e::Elem) = e.type == G_END || e.type == G_ALT

# Whether rule `i` can reach itself through first positions, which llama.cpp rejects.
function left_recursive(rules, i, visited, in_progress, may_be_empty, depth = 0)
    in_progress[i + 1] && return true
    depth > GRAMMAR_RECURSIVE_LIMIT &&
        throw(GrammarError("grammar rules are chained more than $GRAMMAR_RECURSIVE_LIMIT levels deep"))
    in_progress[i + 1] = true
    rule = rules[i + 1]
    at_start = true
    for e in rule
        if is_end_of_sequence(e)
            if at_start
                may_be_empty[i + 1] = true
                break
            end
            at_start = true
        else
            at_start = false
        end
    end
    recurse = true
    for e in rule
        if e.type == G_RULE_REF && recurse
            left_recursive(rules, Int(e.value), visited, in_progress, may_be_empty, depth + 1) && return true
            may_be_empty[Int(e.value) + 1] || (recurse = false)
        elseif is_end_of_sequence(e)
            recurse = true
        else
            recurse = false
        end
    end
    in_progress[i + 1] = false
    visited[i + 1] = true
    return false
end

"""
    parse_gbnf(text; token_id = nothing, root = "root") -> Gbnf

Parse the GBNF grammar `text`. `token_id(text)` gives the id of the vocabulary token whose
text is `text`, or `nothing`; without it only `<[id]>` tokens parse. Throws
[`GrammarError`](@ref) for syntax errors, undefined rules, a missing `root` rule, left
recursion and repetitions beyond llama.cpp's limits.
"""
function parse_gbnf(text::AbstractString; token_id = nothing, root::AbstractString = "root")
    p = GbnfParser(push!(collect(codeunits(String(text))), 0x00), Dict{String, Int}(), Vector{Elem}[], token_id)
    pos = parse_space(p, 1, true)
    while !at_end(p, pos)
        pos = parse_rule(p, pos)
    end
    names = Dict{Int, String}(v => k for (k, v) in p.symbols)
    for (i, rule) in enumerate(p.rules)
        isempty(rule) && throw(GrammarError("Undefined rule identifier '$(names[i - 1])'"))
        for e in rule
            if e.type == G_RULE_REF && (e.value >= length(p.rules) || isempty(p.rules[e.value + 1]))
                throw(GrammarError("Undefined rule identifier '$(get(names, Int(e.value), "?"))'"))
            end
        end
    end
    isempty(p.rules) && throw(GrammarError("the grammar has no rules"))
    haskey(p.symbols, root) || throw(GrammarError("grammar does not contain a '$root' symbol"))
    n = length(p.rules)
    visited, in_progress, may_be_empty = falses(n), falses(n), falses(n)
    for i in 0:(n - 1)
        visited[i + 1] && continue
        left_recursive(p.rules, i, visited, in_progress, may_be_empty) &&
            throw(GrammarError("unsupported grammar, left recursion detected for nonterminal '$(names[i])'"))
    end
    return Gbnf(p.rules, p.symbols, p.symbols[root])
end
