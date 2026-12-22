# The parser arena that llama.cpp builds a chat format's reply parser in (common/peg-parser.cpp),
# for the one thing the server needs of it: the GBNF grammar `build_grammar` writes for the
# parser. Parsing itself is done by the reply parsers in reply.jl and muse_reply.jl.
#
# Parsers are nodes of an arena addressed by their 0-based position, as in llama.cpp; the
# position appears in the grammar as part of the names of the rules that stand for `until` and
# `ac` nodes (`until-29`), so a format's builder has to add nodes in the order llama.cpp's does,
# unused ones included.

abstract type GpNode end
struct GpEps <: GpNode end
struct GpLiteral <: GpNode
    text::String
end
mutable struct GpSeq <: GpNode
    children::Vector{Int}
end
mutable struct GpChoice <: GpNode
    children::Vector{Int}
end
mutable struct GpRepeat <: GpNode
    child::Int
    min::Int
    max::Int # -1: unbounded
end
mutable struct GpAnd <: GpNode # positive lookahead
    child::Int
end
mutable struct GpNot <: GpNode # negative lookahead
    child::Int
end
struct GpAny <: GpNode end
struct GpSpace <: GpNode end
struct GpChars <: GpNode
    pattern::String # a GBNF character class
    min::Int
    max::Int
end
struct GpString <: GpNode # the inside of a quoted string
    delimiter::Char
end
struct GpUntil <: GpNode
    delimiters::Vector{String}
end
mutable struct GpSchema <: GpNode
    child::Int
    name::String
    node::Union{Nothing, SNode}
    raw::Bool # the grammar accepts a raw string that matches the schema
end
mutable struct GpRule <: GpNode
    name::String
    child::Int
    trigger::Bool
end
struct GpRef <: GpNode
    name::String
end
mutable struct GpAtomic <: GpNode
    child::Int
end
mutable struct GpTag <: GpNode
    child::Int
    tag::String
end
mutable struct GpGbnf <: GpNode # a child whose grammar is the given text
    child::Int
    grammar::String
end
mutable struct GpAc <: GpNode # a child whose grammar matches up to and including a delimiter
    child::Int
    delimiters::Vector{String}
    prefix::String # of the rule names: `ac` (`p.ac`) or `until` (`p.through`)
end

mutable struct GpArena
    nodes::Vector{GpNode}
    rules::Dict{String, Int}
    root::Int
end
GpArena() = GpArena(GpNode[], Dict{String, Int}(), -1)

function gp_add!(a::GpArena, node::GpNode)
    push!(a.nodes, node)
    return length(a.nodes) - 1
end

gp_node(a::GpArena, id::Int) = a.nodes[id + 1]

# Builders: each adds nodes and returns the id of the last.

gp_eps(a) = gp_add!(a, GpEps())
gp_literal(a, text::AbstractString) = gp_add!(a, GpLiteral(String(text)))
gp_space(a) = gp_add!(a, GpSpace())
gp_any(a) = gp_add!(a, GpAny())
gp_chars(a, pattern::AbstractString, min = 1, max = -1) = gp_add!(a, GpChars(String(pattern), min, max))
gp_string_content(a, delimiter::Char) = gp_add!(a, GpString(delimiter))
gp_until_one_of(a, delimiters::AbstractVector{<:AbstractString}) = gp_add!(a, GpUntil(String.(delimiters)))
gp_until(a, delimiter::AbstractString) = gp_until_one_of(a, [delimiter])
gp_rest(a) = gp_until_one_of(a, String[])
gp_repeat(a, p::Int, min, max) = gp_add!(a, GpRepeat(p, min, max))
gp_optional(a, p::Int) = gp_repeat(a, p, 0, 1)
gp_zero_or_more(a, p::Int) = gp_repeat(a, p, 0, -1)
gp_peek(a, p::Int) = gp_add!(a, GpAnd(p))
gp_negate(a, p::Int) = gp_add!(a, GpNot(p))
gp_ref(a, name::AbstractString) = gp_add!(a, GpRef(String(name)))
gp_atomic(a, p::Int) = gp_add!(a, GpAtomic(p))
gp_tag(a, tag::AbstractString, p::Int) = gp_add!(a, GpTag(p, String(tag)))
gp_gbnf(a, p::Int, grammar::AbstractString) = gp_add!(a, GpGbnf(p, String(grammar)))
gp_ac(a, p::Int, delimiters::AbstractVector{<:AbstractString}) = gp_add!(a, GpAc(p, String.(delimiters), "ac"))
# `p.until(delimiter)` and `p.through(content, delimiter)` for a `delimiter` node that is a literal,
# possibly under tags and atomics.
function gp_delimiter_text(a, id::Int)
    n = gp_node(a, id)
    while n isa Union{GpTag, GpAtomic}
        n = gp_node(a, n.child)
    end
    return (n::GpLiteral).text
end
gp_until_node(a, delimiter::Int) = gp_add!(a, GpUntil([gp_delimiter_text(a, delimiter)]))
gp_through(a, content::Int, delimiter::Int) = gp_add!(a, GpAc(content, [gp_delimiter_text(a, delimiter)], "until"))
gp_schema(a, p::Int, name::AbstractString, node, raw = false) = gp_add!(a, GpSchema(p, String(name), node, raw))

# Sequences and choices absorb the sequences and choices among their children.
function gp_sequence(a, ids::AbstractVector{Int})
    flat = Int[]
    for id in ids
        n = gp_node(a, id)
        n isa GpSeq ? append!(flat, n.children) : push!(flat, id)
    end
    return gp_add!(a, GpSeq(flat))
end

function gp_choice(a, ids::AbstractVector{Int})
    flat = Int[]
    for id in ids
        n = gp_node(a, id)
        n isa GpChoice ? append!(flat, n.children) : push!(flat, id)
    end
    return gp_add!(a, GpChoice(flat))
end

# `x + y`, `x | y` and `x << y` (a sequence with whitespace between) of llama.cpp's parser handles.
gp_plus(a, x::Int, y::Int) = gp_sequence(a, [x, y])
gp_or(a, x::Int, y::Int) = gp_choice(a, [x, y])
function gp_shift(a, x::Int, y::Int)
    s = gp_space(a)
    return gp_sequence(a, [x, s, y])
end

# `text + x`: the literal is made once `x` exists.
gp_lit_plus(a, text, x::Int) = gp_plus(a, gp_literal(a, text), x)
# `x + text`, `x | text`, `x << text`
gp_plus_lit(a, x::Int, text) = gp_plus(a, x, gp_literal(a, text))
gp_or_lit(a, x::Int, text) = gp_or(a, x, gp_literal(a, text))
gp_shift_lit(a, x::Int, text) = gp_shift(a, x, gp_literal(a, text))

# A named rule over `p`; returns a reference to it. A rule defined twice under the same name
# keeps the later definition.
function gp_rule(a::GpArena, name::AbstractString, p::Int; trigger::Bool = false)
    clean = format_rule_name(name)
    id = gp_add!(a, GpRule(clean, p, trigger))
    a.rules[clean] = id
    return gp_ref(a, clean)
end

# A named rule over what `build()` returns, defined once: a rule that exists is only referred to.
# The rule is registered before `build` runs, so that it can refer to itself.
function gp_rule(build, a::GpArena, name::AbstractString; trigger::Bool = false)
    clean = format_rule_name(name)
    haskey(a.rules, clean) && return gp_ref(a, clean)
    placeholder = gp_any(a)
    a.rules[clean] = gp_add!(a, GpRule(clean, placeholder, trigger))
    p = build()
    a.rules[clean] = gp_add!(a, GpRule(clean, p, trigger))
    return gp_ref(a, clean)
end

gp_trigger_rule(a, name, p::Int) = gp_rule(a, name, p; trigger = true)
gp_trigger_rule(build, a, name) = gp_rule(build, a, name; trigger = true)

# The rule that `id` refers to, or `id` itself.
function gp_resolve(a::GpArena, id::Int)
    n = gp_node(a, id)
    n isa GpRef || return id
    return get(a.rules, n.name) do
        throw(GrammarError("Rule not found: " * n.name))
    end
end

# Points every child that is a reference at the rule it names, and makes `root` the root.
function gp_build!(a::GpArena, root::Int)
    for n in a.nodes
        if n isa GpSeq || n isa GpChoice
            n.children .= [gp_resolve(a, c) for c in n.children]
        elseif n isa Union{GpRepeat, GpAnd, GpNot, GpTag, GpAtomic, GpGbnf, GpAc, GpSchema, GpRule}
            n.child = gp_resolve(a, n.child)
        end
    end
    a.root = gp_resolve(a, root)
    return a
end

# JSON values as parsers (`common_peg_parser_builder::json*`).

function gp_json_number(a)
    return gp_rule(a, "json-number") do
        digit1_9 = gp_chars(a, "[1-9]", 1, 1)
        digits = gp_chars(a, "[0-9]")
        zero = gp_literal(a, "0")
        tail = gp_chars(a, "[0-9]", 0, -1)
        int_seq = gp_sequence(a, [digit1_9, tail])
        int_part = gp_choice(a, [zero, int_seq])
        dot = gp_literal(a, ".")
        frac = gp_sequence(a, [dot, digits])
        e1 = gp_literal(a, "e")
        e2 = gp_literal(a, "E")
        ee = gp_choice(a, [e1, e2])
        sign = gp_optional(a, gp_chars(a, "[+-]", 1, 1))
        exp = gp_sequence(a, [ee, sign, digits])
        stop = gp_negate(a, gp_chars(a, "[0-9.eE+-]", 1, 1))
        minus = gp_optional(a, gp_literal(a, "-"))
        frac_opt = gp_optional(a, frac)
        exp_opt = gp_optional(a, exp)
        return gp_sequence(a, [minus, int_part, frac_opt, exp_opt, stop])
    end
end

function gp_json_string(a)
    return gp_rule(a, "json-string") do
        open = gp_literal(a, "\"")
        body = gp_string_content(a, '"')
        close = gp_literal(a, "\"")
        return gp_sequence(a, [open, body, close])
    end
end

function gp_json_bool(a)
    return gp_rule(a, "json-bool") do
        t = gp_literal(a, "true")
        f = gp_literal(a, "false")
        return gp_choice(a, [t, f])
    end
end

gp_json_null(a) = gp_rule(() -> gp_literal(a, "null"), a, "json-null")

function gp_json_object(a)
    return gp_rule(a, "json-object") do
        ws = gp_space(a)
        key = gp_json_string(a)
        colon = gp_literal(a, ":")
        value = gp_json(a)
        member = gp_sequence(a, [key, ws, colon, ws, value])
        comma = gp_literal(a, ",")
        rest = gp_zero_or_more(a, gp_sequence(a, [ws, comma, ws, member]))
        members = gp_sequence(a, [member, rest])
        open = gp_literal(a, "{")
        close = gp_literal(a, "}")
        tail = gp_sequence(a, [members, ws, gp_literal(a, "}")])
        return gp_sequence(a, [open, ws, gp_choice(a, [close, tail])])
    end
end

function gp_json_array(a)
    return gp_rule(a, "json-array") do
        ws = gp_space(a)
        value = gp_json(a)
        comma = gp_literal(a, ",")
        elements = gp_sequence(a, [value, gp_zero_or_more(a, gp_sequence(a, [ws, comma, ws, gp_json(a)]))])
        open = gp_literal(a, "[")
        close = gp_literal(a, "]")
        tail = gp_sequence(a, [elements, ws, gp_literal(a, "]")])
        return gp_sequence(a, [open, ws, gp_choice(a, [close, tail])])
    end
end

function gp_json(a)
    return gp_rule(a, "json-value") do
        o = gp_json_object(a)
        arr = gp_json_array(a)
        s = gp_json_string(a)
        n = gp_json_number(a)
        b = gp_json_bool(a)
        nul = gp_json_null(a)
        return gp_choice(a, [o, arr, s, n, b, nul])
    end
end

# --- the grammar -----------------------------------------------------------------------------

# `ch` as it is written inside a GBNF character class.
function gbnf_class_char(ch::UInt32)
    ch in (UInt32('-'), UInt32(']'), UInt32('['), UInt32('\\')) && return "\\" * Char(ch)
    ch == UInt32('\n') && return "\\n"
    ch == UInt32('\t') && return "\\t"
    ch == UInt32('\r') && return "\\r"
    0x20 <= ch <= 0x7e && return string(Char(ch))
    ch <= 0xff && return "\\x" * uppercase(string(ch; base = 16, pad = 2))
    ch <= 0xffff && return "\\u" * uppercase(string(ch; base = 16, pad = 4))
    return "\\U" * uppercase(string(ch; base = 16, pad = 8))
end

gbnf_class(chars, negate) = (negate ? "[^" : "[") * join(gbnf_class_char.(chars)) * "]"

# A trie of the delimiters' code points whose states are numbered in the order they are added,
# with failure links: llama.cpp's `common_aho_corasick`.
struct AhoCorasick
    children::Vector{Dict{UInt32, Int}} # state + 1 => code point => state
    fail::Vector{Int}
    match::Vector{Int} # state + 1 => index of the longest delimiter ending there, -1 for none
    alphabet::Vector{UInt32}
end

function AhoCorasick(strings::AbstractVector{<:AbstractString})
    children = [Dict{UInt32, Int}()]
    pattern = [-1]
    npatterns = 0
    for w in strings
        cur = 0
        for c in w
            nxt = get(children[cur + 1], UInt32(c), -1)
            if nxt < 0
                push!(children, Dict{UInt32, Int}())
                push!(pattern, -1)
                nxt = length(children) - 1
                children[cur + 1][UInt32(c)] = nxt
            end
            cur = nxt
        end
        if pattern[cur + 1] < 0
            pattern[cur + 1] = npatterns
            npatterns += 1
        end
    end
    n = length(children)
    fail = zeros(Int, n)
    order = Int[]
    queue = [0]
    while !isempty(queue)
        u = popfirst!(queue)
        push!(order, u)
        for ch in sort!(collect(keys(children[u + 1])))
            v = children[u + 1][ch]
            if u != 0
                f = fail[u + 1]
                while f != 0 && !haskey(children[f + 1], ch)
                    f = fail[f + 1]
                end
                w = get(children[f + 1], ch, -1)
                fail[v + 1] = (w >= 0 && w != v) ? w : 0
            end
            push!(queue, v)
        end
    end
    match = fill(-1, n)
    for u in order
        match[u + 1] = pattern[u + 1] >= 0 ? pattern[u + 1] : (u != 0 ? match[fail[u + 1] + 1] : -1)
    end
    alphabet = sort!(unique!(UInt32[ch for d in children for ch in keys(d)]))
    return AhoCorasick(children, fail, match, alphabet)
end

ac_terminal(ac::AhoCorasick, s) = ac.match[s + 1] >= 0

function ac_next(ac::AhoCorasick, state, ch)
    while state != 0 && !haskey(ac.children[state + 1], ch)
        state = ac.fail[state + 1]
    end
    return get(ac.children[state + 1], ch, 0)
end

# The rules of the automaton of `strings`, one per non-terminal state, named from `prefix`, with
# the right-hand side `rhs(completing, buckets, specific, state_name)` for each; the name of the
# start state.
function ac_rules!(rhs, c::SchemaConverter, prefix::String, strings::Vector{String})
    ac = AhoCorasick(strings)
    state_name(s) = iszero(s) ? prefix : string(prefix, '-', lpad(s, 2, '0'))
    for q in 0:(length(ac.children) - 1)
        ac_terminal(ac, q) && continue
        buckets = Dict{Int, Vector{UInt32}}()
        completing = UInt32[]
        specific = UInt32[]
        for ch in ac.alphabet
            d = ac_next(ac, q, ch)
            if ac_terminal(ac, d)
                push!(completing, ch)
                push!(specific, ch)
            elseif d != 0
                push!(get!(() -> UInt32[], buckets, d), ch)
                push!(specific, ch)
            end
        end
        add_rule!(c, state_name(q), rhs(completing, buckets, specific, state_name))
    end
    ac_terminal(ac, 0) && add_rule!(c, prefix, "|")
    return state_name(0)
end

# The strings that contain none of `strings`.
function excluding_grammar!(c::SchemaConverter, prefix, strings)
    return ac_rules!(c, prefix, strings) do _, buckets, specific, state_name
        rhs = "|"
        for d in sort!(collect(keys(buckets)))
            rhs *= " " * gbnf_class(buckets[d], false) * " " * state_name(d) * " |"
        end
        return rhs * " " * gbnf_class(specific, true) * " " * state_name(0)
    end
end

# Everything up to and including the first of `strings`.
function including_grammar!(c::SchemaConverter, prefix, strings)
    return ac_rules!(c, prefix, strings) do completing, buckets, specific, state_name
        alts = String[]
        isempty(completing) || push!(alts, gbnf_class(completing, false))
        for d in sort!(collect(keys(buckets)))
            push!(alts, gbnf_class(buckets[d], false) * " " * state_name(d))
        end
        push!(alts, gbnf_class(specific, true) * " " * state_name(0))
        return join(alts, " | ")
    end
end

# The names of the rules reachable from `id`, itself included when it is a rule.
function gp_reachable(a::GpArena, id::Int)
    reachable, visited = Set{String}(), Set{String}()
    function visit(id)
        n = gp_node(a, id)
        if n isa Union{GpSeq, GpChoice}
            foreach(visit, n.children)
        elseif n isa Union{GpRepeat, GpAnd, GpNot, GpTag, GpAtomic, GpGbnf, GpAc, GpSchema}
            visit(n.child)
        elseif n isa GpRule
            if !(n.name in visited)
                push!(visited, n.name)
                push!(reachable, n.name)
                visit(n.child)
            end
        elseif n isa GpRef
            visit(
                get(a.rules, n.name) do
                    throw(GrammarError("Rule not found: " * n.name))
                end
            )
        end
        return
    end
    visit(id)
    return reachable
end

function count_suffix(min, max)
    max == -1 && iszero(min) && return "*"
    max == -1 && min == 1 && return "+"
    max == -1 && return "{$min,}"
    min == max && return "{$min}"
    return "{$min,$max}"
end

"""
    gp_grammar(arena, lazy) -> String

The GBNF grammar of the parser in `arena` (`common_peg_arena::build_grammar`): the rules reachable
from the root, or, with `lazy`, those reachable from the trigger rules, under a root that
chooses among them.
"""
function gp_grammar(a::GpArena, lazy::Bool)
    c = SchemaConverter(false)
    delegates(s::GpSchema) = isnothing(s.node) || (s.raw && may_be_string(s.node))
    function effective(id)
        while true
            n = gp_node(a, id)
            if n isa Union{GpTag, GpAtomic}
                id = n.child
            elseif n isa GpSchema && delegates(n)
                id = n.child
            else
                return n
            end
        end
        return
    end
    function gbnf(id)
        n = gp_node(a, id)
        n isa Union{GpEps, GpAnd, GpNot} && return ""
        n isa GpLiteral && return format_literal(n.text)
        if n isa GpSeq
            s = ""
            for child in n.children
                g = gbnf(child)
                isempty(g) && continue
                isempty(s) || (s *= " ")
                s *= effective(child) isa Union{GpChoice, GpSeq} ? "(" * g * ")" : g
            end
            return s
        elseif n isa GpChoice
            s = ""
            for child in n.children
                isempty(s) || (s *= " | ")
                g = gbnf(child)
                s *= effective(child) isa GpChoice ? "(" * g * ")" : g
            end
            return s
        elseif n isa GpRepeat
            g = gbnf(n.child)
            effective(n.child) isa Union{GpChoice, GpSeq} && (g = "(" * g * ")")
            iszero(n.min) && n.max == 1 && return g * "?"
            n.min == 1 && n.max == 1 && return g
            return g * count_suffix(n.min, n.max)
        elseif n isa GpAny
            return "."
        elseif n isa GpSpace
            return "space"
        elseif n isa GpChars
            iszero(n.min) && n.max == 1 && return n.pattern * "?"
            n.min == 1 && n.max == 1 && return n.pattern
            return n.pattern * count_suffix(n.min, n.max)
        elseif n isa GpString
            d = n.delimiter
            return "( [^$d\\\\] | \"\\\\\" ( [$d\\\\/ bfnrt] | \"u\" [0-9a-fA-F]{4} ) )*"
        elseif n isa GpUntil
            isempty(n.delimiters) && return ".*"
            return excluding_grammar!(c, "until-$id", n.delimiters)
        elseif n isa GpSchema
            delegates(n) && return gbnf(n.child)
            return visit!(c, n.node, n.name == "root" ? "" : n.name)
        elseif n isa Union{GpRule, GpRef}
            return n.name
        elseif n isa Union{GpTag, GpAtomic}
            return gbnf(n.child)
        elseif n isa GpGbnf
            return n.grammar
        elseif n isa GpAc
            return including_grammar!(c, "$(n.prefix)-$id", n.delimiters)
        end
        error("unknown parser node ", typeof(n))
    end
    reachable = Set{String}()
    if lazy
        for (name, id) in a.rules
            n = gp_node(a, id)
            if n isa GpRule && n.trigger
                push!(reachable, name)
                union!(reachable, gp_reachable(a, id))
            end
        end
    else
        union!(reachable, gp_reachable(a, a.root))
    end
    for name in sort!(collect(keys(a.rules)))
        name in reachable || continue
        n = gp_node(a, a.rules[name])
        n isa GpRule && add_rule!(c, n.name, gbnf(n.child))
    end
    if lazy
        triggers = sort!(String[n.name for n in (gp_node(a, id) for id in values(a.rules)) if n isa GpRule && n.trigger])
        add_rule!(c, "root", join(triggers, " | "))
    elseif a.root >= 0
        add_rule!(c, "root", gbnf(a.root))
    end
    check_errors(c)
    return format_grammar(c)
end
