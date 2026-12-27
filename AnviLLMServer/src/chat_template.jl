# A Jinja subset, enough to render the chat templates stored in GGUF files.
#
# Templates are untrusted input: they are parsed into plain data structures and
# evaluated by this file only; no Julia code from a template is ever executed.
# Lexing (whitespace control, trim_blocks/lstrip_blocks) and evaluation follow
# llama.cpp's own Jinja engine (common/jinja) so that the rendered text is identical.

"""
    ChatTemplateError(message)

Thrown for a template that cannot be parsed, for a runtime error while rendering
(wrong types, unknown filters, ...), and for `raise_exception(...)` in the template.
"""
struct ChatTemplateError <: Exception
    message::String
end

Base.showerror(io::IO, e::ChatTemplateError) = print(io, "ChatTemplateError: ", e.message)

tplerror(parts...) = throw(ChatTemplateError(string(parts...)))

"The Jinja `undefined` value (a missing variable, key or index)."
struct Undefined end

const UNDEFINED = Undefined()

# Control bytes.
const SP = 0x20
const TAB = 0x09
const LF = 0x0a
const CR = 0x0d
const BS = 0x08
const FF = 0x0c

# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

@enum TokenKind::UInt8 begin
    TK_TEXT
    TK_NUMBER
    TK_STRING
    TK_IDENT
    TK_EQUALS
    TK_LPAREN
    TK_RPAREN
    TK_OPEN_STMT
    TK_CLOSE_STMT
    TK_OPEN_EXPR
    TK_CLOSE_EXPR
    TK_LBRACKET
    TK_RBRACKET
    TK_LBRACE
    TK_RBRACE
    TK_COMMA
    TK_DOT
    TK_COLON
    TK_PIPE
    TK_ADD
    TK_MUL
    TK_CMP
    TK_UNARY
    TK_COMMENT
    TK_EOF
end

struct Token
    kind::TokenKind
    text::String
    pos::Int
end

# Order matters: the longest match among overlapping prefixes comes first.
const PUNCTUATION = Pair{String, TokenKind}[
    "{%-" => TK_OPEN_STMT, "-%}" => TK_CLOSE_STMT, "{{-" => TK_OPEN_EXPR, "-}}" => TK_CLOSE_EXPR,
    "{%" => TK_OPEN_STMT, "%}" => TK_CLOSE_STMT, "{{" => TK_OPEN_EXPR, "}}" => TK_CLOSE_EXPR,
    "(" => TK_LPAREN, ")" => TK_RPAREN, "{" => TK_LBRACE, "}" => TK_RBRACE,
    "[" => TK_LBRACKET, "]" => TK_RBRACKET, "," => TK_COMMA, "." => TK_DOT,
    ":" => TK_COLON, "|" => TK_PIPE,
    "<=" => TK_CMP, ">=" => TK_CMP, "==" => TK_CMP, "!=" => TK_CMP, "<" => TK_CMP, ">" => TK_CMP,
    "+" => TK_ADD, "-" => TK_ADD, "~" => TK_ADD,
    "*" => TK_MUL, "/" => TK_MUL, "%" => TK_MUL,
    "=" => TK_EQUALS,
]

const ESCAPES = Dict{UInt8, UInt8}(
    UInt8('n') => LF, UInt8('t') => TAB, UInt8('r') => CR, UInt8('b') => BS,
    UInt8('f') => FF, UInt8('v') => 0x0b, UInt8('\\') => UInt8('\\'),
    UInt8('\'') => UInt8('\''), UInt8('"') => UInt8('"'),
)

mutable struct Lexer
    src::Vector{UInt8}
    pos::Int  # 0-based offset of the next byte
    tokens::Vector{Token}
    curly_depth::Int
end

byte_at(lx::Lexer, i::Int) = (i >= 0 && i < length(lx.src)) ? lx.src[i + 1] : 0x00

# Is the byte `off` ahead of the cursor one of `chars`? (False past the end.)
function next_is(lx::Lexer, off::Int, chars::AbstractString)
    lx.pos + off < length(lx.src) || return false
    b = byte_at(lx, lx.pos + off)
    return any(c -> b == UInt8(c), chars)
end

is_space(b::UInt8) = b == SP || (TAB <= b <= CR)
is_trim_space(b::UInt8) = b == SP || b == TAB || b == CR || b == LF
is_digit(b::UInt8) = UInt8('0') <= b <= UInt8('9')
is_word(b::UInt8) = is_digit(b) || (UInt8('a') <= b <= UInt8('z')) || (UInt8('A') <= b <= UInt8('Z')) || b == UInt8('_')

function strip_leading(bytes::Vector{UInt8})
    i = 1
    while i <= length(bytes) && is_trim_space(bytes[i])
        i += 1
    end
    return bytes[i:end]
end

function strip_trailing(bytes::Vector{UInt8})
    j = length(bytes)
    while j >= 1 && is_trim_space(bytes[j])
        j -= 1
    end
    return bytes[1:j]
end

function consume_digits!(lx::Lexer)
    start = lx.pos
    while is_digit(byte_at(lx, lx.pos))
        lx.pos += 1
    end
    return String(lx.src[(start + 1):lx.pos])
end

function consume_numeric!(lx::Lexer)
    num = consume_digits!(lx)
    if byte_at(lx, lx.pos) == UInt8('.') && lx.pos + 1 < length(lx.src) && is_digit(byte_at(lx, lx.pos + 1))
        lx.pos += 1
        num *= "." * consume_digits!(lx)
    end
    return num
end

function consume_string!(lx::Lexer, quote_byte::UInt8)
    out = UInt8[]
    n = length(lx.src)
    while true
        lx.pos < n || tplerror("unterminated string literal")
        b = byte_at(lx, lx.pos)
        b == quote_byte && break
        if b == UInt8('\\')
            lx.pos += 1
            lx.pos < n || tplerror("unexpected end of input after escape character")
            esc = byte_at(lx, lx.pos)
            haskey(ESCAPES, esc) || tplerror("unknown escape character \\", Char(esc))
            push!(out, ESCAPES[esc])
        else
            push!(out, b)
        end
        lx.pos += 1
    end
    return String(out)
end

# Text between `%}`/`}}`/`#}` and the next tag. Applies trim_blocks (a newline right after
# a block tag is dropped), lstrip_blocks (indentation before a block tag is dropped) and the
# explicit `-` markers. Returns true when a text token was emitted.
function lex_text!(lx::Lexer)
    n = length(lx.src)
    start_pos = lx.pos
    can_remove_newline = false
    strip_before = false
    if lx.pos > 3
        c0 = byte_at(lx, lx.pos - 3)
        c1 = byte_at(lx, lx.pos - 2)
        c2 = byte_at(lx, lx.pos - 1)
        strip_before = c0 == UInt8('-') && (c1 == UInt8('%') || c1 == UInt8('}') || c1 == UInt8('#')) && c2 == UInt8('}')
        can_remove_newline = (c1 == UInt8('#') || c1 == UInt8('%') || c1 == UInt8('-')) && c2 == UInt8('}')
    end
    start = lx.pos
    stop = start
    while lx.pos < n && !(byte_at(lx, lx.pos) == UInt8('{') && next_is(lx, 1, "%{#"))
        lx.pos += 1
        stop = lx.pos
    end
    # lstrip_blocks: drop the indentation in front of `{%`, `{#`.
    if byte_at(lx, lx.pos) == UInt8('{') && next_is(lx, 1, "%#-")
        current = stop
        while current > start
            c = byte_at(lx, current - 1)
            if current == 1
                stop = 0
                break
            end
            if c == LF
                stop = current
                break
            end
            is_space(c) || break
            current -= 1
        end
    end
    text = lx.src[(start + 1):stop]
    if can_remove_newline && !isempty(text) && text[1] == LF
        popfirst!(text)
    end
    strip_before && (text = strip_leading(text))
    if byte_at(lx, lx.pos) == UInt8('{') && next_is(lx, 1, "{%#") && next_is(lx, 2, "-")
        text = strip_trailing(text)
    end
    isempty(text) && return false
    push!(lx.tokens, Token(TK_TEXT, String(text), start_pos))
    return true
end

function lex_comment!(lx::Lexer)
    start_pos = lx.pos
    lx.pos += 2
    first = lx.pos
    n = length(lx.src)
    while !(byte_at(lx, lx.pos) == UInt8('#') && next_is(lx, 1, "}"))
        lx.pos + 2 < n || tplerror("missing end of comment tag")
        lx.pos += 1
    end
    push!(lx.tokens, Token(TK_COMMENT, String(lx.src[(first + 1):lx.pos]), start_pos))
    lx.pos += 2
    return
end

function tokenize(source::String)
    isempty(source) && return Token[]
    raw = codeunits(source)
    src = UInt8[]
    i = 1
    while i <= length(raw)
        b = raw[i]
        if b == CR
            i < length(raw) && raw[i + 1] == LF && (i += 1)
            push!(src, LF)
        else
            push!(src, b)
        end
        i += 1
    end
    raw[end] == LF && pop!(src)  # a single trailing newline is not part of the template
    lx = Lexer(src, 0, Token[], 0)
    n = length(src)
    while lx.pos < n
        start_pos = lx.pos
        last_kind = isempty(lx.tokens) ? TK_CLOSE_STMT : lx.tokens[end].kind
        if last_kind == TK_CLOSE_STMT || last_kind == TK_CLOSE_EXPR || last_kind == TK_COMMENT
            lex_text!(lx) && continue
        end
        if byte_at(lx, lx.pos) == UInt8('{') && next_is(lx, 1, "#")
            lex_comment!(lx)
            continue
        end
        while is_space(byte_at(lx, lx.pos))
            lx.pos += 1
        end
        lx.pos >= n && break
        ch = byte_at(lx, lx.pos)
        closing = ch == UInt8('-') && next_is(lx, 1, "%}")
        if !closing && (ch == UInt8('-') || ch == UInt8('+'))
            start_pos = lx.pos
            prev = isempty(lx.tokens) ? TK_EOF : lx.tokens[end].kind
            (prev == TK_TEXT || prev == TK_EOF) && tplerror("unexpected character: ", Char(ch))
            binary = prev in (TK_IDENT, TK_NUMBER, TK_STRING, TK_RPAREN, TK_RBRACKET)
            if !binary
                lx.pos += 1
                num = consume_numeric!(lx)
                push!(lx.tokens, Token(isempty(num) ? TK_UNARY : TK_NUMBER, string(Char(ch), num), start_pos))
                continue
            end
        end
        matched = false
        for (seq, kind) in PUNCTUATION
            start_pos = lx.pos
            seq == "}}" && lx.curly_depth > 0 && continue
            len = ncodeunits(seq)
            if lx.pos + len <= n && @view(lx.src[(lx.pos + 1):(lx.pos + len)]) == codeunits(seq)
                push!(lx.tokens, Token(kind, seq, start_pos))
                if kind == TK_OPEN_EXPR
                    lx.curly_depth = 0
                elseif kind == TK_LBRACE
                    lx.curly_depth += 1
                elseif kind == TK_RBRACE
                    lx.curly_depth -= 1
                end
                lx.pos += len
                matched = true
                break
            end
        end
        matched && continue
        if ch == UInt8('\'') || ch == UInt8('"')
            start_pos = lx.pos
            lx.pos += 1
            str = consume_string!(lx, ch)
            push!(lx.tokens, Token(TK_STRING, str, start_pos))
            lx.pos += 1
        elseif is_digit(ch)
            start_pos = lx.pos
            push!(lx.tokens, Token(TK_NUMBER, consume_numeric!(lx), start_pos))
        elseif is_word(ch)
            start_pos = lx.pos
            while is_word(byte_at(lx, lx.pos))
                lx.pos += 1
            end
            push!(lx.tokens, Token(TK_IDENT, String(lx.src[(start_pos + 1):lx.pos]), start_pos))
        else
            tplerror("unexpected character '", Char(ch), "' at offset ", lx.pos)
        end
    end
    return lx.tokens
end

# ---------------------------------------------------------------------------
# Syntax tree
# ---------------------------------------------------------------------------

abstract type Ex end
abstract type Stmt end

struct Lit <: Ex
    value::Any
end
struct Name <: Ex
    name::String
end
struct ListLit <: Ex
    items::Vector{Ex}
end
struct DictLit <: Ex
    keys::Vector{Ex}
    values::Vector{Ex}
end
struct Not <: Ex
    arg::Ex
end
struct Binary <: Ex
    op::String
    left::Ex
    right::Ex
end
struct Ternary <: Ex
    cond::Ex
    yes::Ex
    no::Ex
end
struct CallArgs
    pos::Vector{Ex}
    kw::Vector{Pair{String, Ex}}
end
struct TestExpr <: Ex
    arg::Ex
    negate::Bool
    name::String
    args::CallArgs
end
struct FilterExpr <: Ex
    arg::Ex
    name::String
    args::CallArgs
end
struct CallExpr <: Ex
    callee::Ex
    args::CallArgs
end
struct Attr <: Ex
    obj::Ex
    key::String
end
struct Index <: Ex
    obj::Ex
    index::Ex
end
struct SliceExpr <: Ex
    obj::Ex
    start::Union{Nothing, Ex}
    stop::Union{Nothing, Ex}
    step::Union{Nothing, Ex}
end

struct TextStmt <: Stmt
    text::String
end
struct OutputStmt <: Stmt
    expr::Ex
end
struct IfStmt <: Stmt
    cond::Ex
    body::Vector{Stmt}
    alt::Vector{Stmt}
end
struct ForStmt <: Stmt
    vars::Vector{String}
    tuple::Bool
    iter::Ex
    cond::Union{Nothing, Ex}
    body::Vector{Stmt}
    alt::Vector{Stmt}
end
struct SetStmt <: Stmt
    name::String
    value::Ex
end
struct SetTupleStmt <: Stmt
    names::Vector{String}
    value::Ex
end
struct SetAttrStmt <: Stmt
    obj::Ex
    key::String
    value::Ex
end
struct SetBlockStmt <: Stmt
    name::String
    body::Vector{Stmt}
end
struct Param
    name::String
    default::Union{Nothing, Ex}
end
struct MacroStmt <: Stmt
    name::String
    params::Vector{Param}
    body::Vector{Stmt}
end

# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

mutable struct Parser
    tokens::Vector{Token}
    cur::Int
    source::String
end

const EOF_TOKEN = Token(TK_EOF, "", 0)

peek_token(p::Parser, off::Int = 0) = (p.cur + off <= length(p.tokens)) ? p.tokens[p.cur + off] : EOF_TOKEN

function line_col(source::String, pos::Int)
    line = 1
    col = 1
    for b in codeunits(source)[1:min(pos, ncodeunits(source))]
        if b == LF
            line += 1
            col = 1
        else
            col += 1
        end
    end
    return "line $line, column $col"
end

function perr(p::Parser, msg::String)
    t = peek_token(p)
    return tplerror("template syntax error at ", line_col(p.source, t.pos), ": ", msg, t.kind == TK_EOF ? " (unexpected end of template)" : " (got '$(t.text)')")
end

function next!(p::Parser)
    p.cur <= length(p.tokens) || perr(p, "unexpected end of template")
    t = p.tokens[p.cur]
    p.cur += 1
    return t
end

function expect!(p::Parser, kind::TokenKind, what::String)
    peek_token(p).kind == kind || perr(p, "expected " * what)
    return next!(p)
end

is_kind(p::Parser, kind::TokenKind) = peek_token(p).kind == kind
is_ident(p::Parser, name::String) = peek_token(p).kind == TK_IDENT && peek_token(p).text == name

function is_statement(p::Parser, names)
    return peek_token(p, 0).kind == TK_OPEN_STMT && peek_token(p, 1).kind == TK_IDENT && peek_token(p, 1).text in names
end

function expect_ident!(p::Parser, name::String)
    is_ident(p, name) || perr(p, "expected '$name'")
    return next!(p)
end

function parse_template(source::String)
    p = Parser(tokenize(source), 1, source)
    body = Stmt[]
    while p.cur <= length(p.tokens)
        stmt = parse_any!(p)
        isnothing(stmt) || push!(body, stmt)
    end
    return body
end

function parse_body!(p::Parser, terminators)
    body = Stmt[]
    while !is_statement(p, terminators)
        p.cur <= length(p.tokens) || perr(p, "missing the closing '" * first(terminators) * "' tag")
        stmt = parse_any!(p)
        isnothing(stmt) || push!(body, stmt)
    end
    return body
end

function parse_any!(p::Parser)
    t = peek_token(p)
    if t.kind == TK_COMMENT
        next!(p)
        return nothing
    elseif t.kind == TK_TEXT
        next!(p)
        return TextStmt(t.text)
    elseif t.kind == TK_OPEN_STMT
        return parse_statement!(p)
    elseif t.kind == TK_OPEN_EXPR
        next!(p)
        e = parse_expression!(p)
        expect!(p, TK_CLOSE_EXPR, "}}")
        return OutputStmt(e)
    end
    return perr(p, "unexpected token")
end

function parse_statement!(p::Parser)
    expect!(p, TK_OPEN_STMT, "{%")
    is_kind(p, TK_IDENT) || perr(p, "expected a statement name")
    name = next!(p).text
    if name == "set"
        return parse_set!(p)
    elseif name == "if"
        stmt = parse_if!(p)
        expect!(p, TK_OPEN_STMT, "{%")
        expect_ident!(p, "endif")
        expect!(p, TK_CLOSE_STMT, "%}")
        return stmt
    elseif name == "for"
        stmt = parse_for!(p)
        expect!(p, TK_OPEN_STMT, "{%")
        expect_ident!(p, "endfor")
        expect!(p, TK_CLOSE_STMT, "%}")
        return stmt
    elseif name == "macro"
        stmt = parse_macro!(p)
        expect!(p, TK_OPEN_STMT, "{%")
        expect_ident!(p, "endmacro")
        expect!(p, TK_CLOSE_STMT, "%}")
        return stmt
    elseif name in ("generation", "endgeneration")
        # Transformers marks the assistant tokens of a training mask with these tags; as in
        # llama.cpp they render nothing and their body is ordinary template text.
        expect!(p, TK_CLOSE_STMT, "%}")
        return TextStmt("")
    end
    return perr(p, "unknown statement '$name'")
end

function parse_if!(p::Parser)
    cond = parse_expression!(p)
    expect!(p, TK_CLOSE_STMT, "%}")
    body = parse_body!(p, ("elif", "else", "endif"))
    alt = Stmt[]
    if is_statement(p, ("elif",))
        p.cur += 2
        push!(alt, parse_if!(p))
    elseif is_statement(p, ("else",))
        p.cur += 2
        expect!(p, TK_CLOSE_STMT, "%}")
        alt = parse_body!(p, ("endif",))
    end
    return IfStmt(cond, body, alt)
end

function parse_for!(p::Parser)
    vars = String[]
    push!(vars, expect!(p, TK_IDENT, "a loop variable").text)
    tuple = false
    while is_kind(p, TK_COMMA)
        next!(p)
        tuple = true
        push!(vars, expect!(p, TK_IDENT, "a loop variable").text)
    end
    expect_ident!(p, "in")
    # `for x in xs if cond`: the condition filters the items, so the iterable is not a ternary.
    iter = parse_or!(p)
    cond = nothing
    if is_ident(p, "if")
        next!(p)
        cond = parse_or!(p)
    end
    expect!(p, TK_CLOSE_STMT, "%}")
    body = parse_body!(p, ("endfor", "else"))
    alt = Stmt[]
    if is_statement(p, ("else",))
        p.cur += 2
        expect!(p, TK_CLOSE_STMT, "%}")
        alt = parse_body!(p, ("endfor",))
    end
    return ForStmt(vars, tuple, iter, cond, body, alt)
end

function parse_macro!(p::Parser)
    name = expect!(p, TK_IDENT, "a macro name").text
    expect!(p, TK_LPAREN, "(")
    params = Param[]
    while !is_kind(p, TK_RPAREN)
        pname = expect!(p, TK_IDENT, "a parameter name").text
        default = nothing
        if is_kind(p, TK_EQUALS)
            next!(p)
            default = parse_expression!(p)
        end
        push!(params, Param(pname, default))
        is_kind(p, TK_COMMA) && next!(p)
    end
    expect!(p, TK_RPAREN, ")")
    expect!(p, TK_CLOSE_STMT, "%}")
    body = parse_body!(p, ("endmacro",))
    return MacroStmt(name, params, body)
end

function parse_set!(p::Parser)
    target = parse_expression!(p)
    names = nothing
    if is_kind(p, TK_COMMA)
        items = Ex[target]
        while is_kind(p, TK_COMMA)
            next!(p)
            push!(items, parse_expression!(p))
        end
        all(e -> e isa Name, items) || perr(p, "can only unpack into plain names")
        names = String[e.name for e in items]
    end
    if is_kind(p, TK_EQUALS)
        next!(p)
        value = parse_expression_sequence!(p)
        expect!(p, TK_CLOSE_STMT, "%}")
        if !isnothing(names)
            return SetTupleStmt(names, value)
        elseif target isa Name
            return SetStmt(target.name, value)
        elseif target isa Attr
            return SetAttrStmt(target.obj, target.key, value)
        end
        return perr(p, "invalid assignment target")
    end
    target isa Name && isnothing(names) || perr(p, "a block set needs a plain name")
    expect!(p, TK_CLOSE_STMT, "%}")
    body = parse_body!(p, ("endset",))
    p.cur += 2
    expect!(p, TK_CLOSE_STMT, "%}")
    return SetBlockStmt(target.name, body)
end

# `a, b` is a list; a single expression stays itself.
function parse_expression_sequence!(p::Parser)
    first_expr = parse_expression!(p)
    is_kind(p, TK_COMMA) || return first_expr
    items = Ex[first_expr]
    while is_kind(p, TK_COMMA)
        next!(p)
        push!(items, parse_expression!(p))
    end
    return ListLit(items)
end

function parse_expression!(p::Parser)
    a = parse_or!(p)
    if is_ident(p, "if")
        next!(p)
        cond = parse_or!(p)
        # `a if cond` without `else` is undefined when cond is false.
        if is_ident(p, "else")
            next!(p)
            return Ternary(cond, a, parse_expression!(p))
        end
        return Ternary(cond, a, Lit(UNDEFINED))
    end
    return a
end

function parse_or!(p::Parser)
    left = parse_and!(p)
    while is_ident(p, "or")
        next!(p)
        left = Binary("or", left, parse_and!(p))
    end
    return left
end

function parse_and!(p::Parser)
    left = parse_not!(p)
    while is_ident(p, "and")
        next!(p)
        left = Binary("and", left, parse_not!(p))
    end
    return left
end

function parse_not!(p::Parser)
    if is_ident(p, "not")
        next!(p)
        return Not(parse_not!(p))
    end
    return parse_comparison!(p)
end

function parse_comparison!(p::Parser)
    left = parse_additive!(p)
    while true
        if is_ident(p, "not") && peek_token(p, 1).kind == TK_IDENT && peek_token(p, 1).text == "in"
            p.cur += 2
            op = "not in"
        elseif is_ident(p, "in")
            next!(p)
            op = "in"
        elseif is_kind(p, TK_CMP)
            op = next!(p).text
        else
            break
        end
        left = Binary(op, left, parse_additive!(p))
    end
    return left
end

function parse_additive!(p::Parser)
    left = parse_multiplicative!(p)
    while is_kind(p, TK_ADD)
        op = next!(p).text
        left = Binary(op, left, parse_multiplicative!(p))
    end
    return left
end

function parse_multiplicative!(p::Parser)
    left = parse_test!(p)
    while is_kind(p, TK_MUL)
        op = next!(p).text
        left = Binary(op, left, parse_test!(p))
    end
    return left
end

no_call_args() = CallArgs(Ex[], Pair{String, Ex}[])

# Whether the next token begins a bare test argument rather than the rest of the expression.
function starts_test_argument(p::Parser)
    t = peek_token(p)
    t.kind in (TK_NUMBER, TK_STRING, TK_LBRACKET, TK_LBRACE) && return true
    return t.kind == TK_IDENT && !(t.text in ("else", "or", "and", "is", "if", "in", "not"))
end

function parse_test!(p::Parser)
    operand = parse_filter!(p)
    while is_ident(p, "is")
        next!(p)
        negate = false
        if is_ident(p, "not")
            next!(p)
            negate = true
        end
        name = expect!(p, TK_IDENT, "a test name").text
        args = if is_kind(p, TK_LPAREN)
            parse_args!(p)
        elseif starts_test_argument(p)
            # Jinja's `x is name arg`: one bare primary expression as the argument.
            CallArgs(Ex[parse_primary!(p)], Pair{String, Ex}[])
        else
            no_call_args()
        end
        operand = TestExpr(operand, negate, name, args)
    end
    return operand
end

function parse_filter!(p::Parser)
    operand = parse_call_member!(p)
    while is_kind(p, TK_PIPE)
        next!(p)
        name = expect!(p, TK_IDENT, "a filter name").text
        args = is_kind(p, TK_LPAREN) ? parse_args!(p) : no_call_args()
        operand = FilterExpr(operand, name, args)
    end
    return operand
end

function parse_call_member!(p::Parser)
    expr = parse_member!(p, parse_primary!(p))
    while is_kind(p, TK_LPAREN)
        expr = parse_member!(p, CallExpr(expr, parse_args!(p)))
    end
    return expr
end

function parse_args!(p::Parser)
    expect!(p, TK_LPAREN, "(")
    pos = Ex[]
    kw = Pair{String, Ex}[]
    while !is_kind(p, TK_RPAREN)
        arg = parse_expression!(p)
        if is_kind(p, TK_EQUALS)
            arg isa Name || perr(p, "keyword argument names must be plain names")
            next!(p)
            push!(kw, arg.name => parse_expression!(p))
        else
            isempty(kw) || perr(p, "positional argument after keyword argument")
            push!(pos, arg)
        end
        if is_kind(p, TK_COMMA)
            next!(p)
        elseif !is_kind(p, TK_RPAREN)
            perr(p, "expected ',' or ')'")
        end
    end
    expect!(p, TK_RPAREN, ")")
    return CallArgs(pos, kw)
end

function parse_member!(p::Parser, obj::Ex)
    while is_kind(p, TK_DOT) || is_kind(p, TK_LBRACKET)
        if next!(p).kind == TK_DOT
            obj = Attr(obj, expect!(p, TK_IDENT, "an attribute name").text)
        else
            obj = parse_subscript!(p, obj)
            expect!(p, TK_RBRACKET, "]")
        end
    end
    return obj
end

# `[expr]` or a slice `[start:stop:step]` with any part omitted.
function parse_subscript!(p::Parser, obj::Ex)
    parts = Union{Nothing, Ex}[]
    is_slice = false
    while !is_kind(p, TK_RBRACKET)
        if is_kind(p, TK_COLON)
            push!(parts, nothing)
            next!(p)
            is_slice = true
        else
            push!(parts, parse_expression!(p))
            if is_kind(p, TK_COLON)
                next!(p)
                is_slice = true
            end
        end
    end
    if is_slice
        get_part(i) = i <= length(parts) ? parts[i] : nothing
        return SliceExpr(obj, get_part(1), get_part(2), get_part(3))
    end
    length(parts) == 1 || perr(p, "expected one subscript expression")
    return Index(obj, parts[1])
end

function parse_primary!(p::Parser)
    t = next!(p)
    if t.kind == TK_NUMBER
        return Lit(occursin('.', t.text) ? parse(Float64, t.text) : parse(Int64, t.text))
    elseif t.kind == TK_STRING
        val = t.text
        while is_kind(p, TK_STRING)
            val *= next!(p).text
        end
        return Lit(val)
    elseif t.kind == TK_IDENT
        return Name(t.text)
    elseif t.kind == TK_LPAREN
        e = parse_expression_sequence!(p)
        expect!(p, TK_RPAREN, ")")
        return e
    elseif t.kind == TK_LBRACKET
        items = Ex[]
        while !is_kind(p, TK_RBRACKET)
            push!(items, parse_expression!(p))
            is_kind(p, TK_COMMA) && next!(p)
        end
        next!(p)
        return ListLit(items)
    elseif t.kind == TK_LBRACE
        ks = Ex[]
        vs = Ex[]
        while !is_kind(p, TK_RBRACE)
            push!(ks, parse_expression!(p))
            expect!(p, TK_COLON, ":")
            push!(vs, parse_expression!(p))
            is_kind(p, TK_COMMA) && next!(p)
        end
        next!(p)
        return DictLit(ks, vs)
    end
    p.cur -= 1
    return perr(p, "unexpected token")
end

# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------
#
# Jinja value        Julia value
# none               nothing
# undefined          UNDEFINED
# boolean            Bool
# integer / float    Integer / AbstractFloat
# string             AbstractString (string operations see bytes)
# list / tuple       AbstractVector
# mapping            AbstractDict with string keys (JSON.Object keeps insertion order)

struct MacroValue
    stmt::MacroStmt
end

struct BuiltinFunction
    name::String
end

struct BoundMethod
    receiver::Any
    name::String
end

# `loop` inside a for statement.
struct LoopInfo
    index0::Int
    length::Int
    previtem::Any
    nextitem::Any
end

const Scope = Dict{String, Any}

# The message content of the capability probe (see `ChatTemplate`): a string, or an array of
# parts, with an identity that records how the template treats it. A template treats a value
# as an array with `|selectattr`, an integer subscript or a `for` loop over it, and a string
# with `is string`. Every other value ignores the `note_*` functions.
mutable struct ProbeString <: AbstractString
    text::String
    used_as_array::Bool
    tested_string::Bool
end

ProbeString(text::AbstractString) = ProbeString(String(text), false, false)

Base.ncodeunits(s::ProbeString) = ncodeunits(s.text)
Base.codeunit(::ProbeString) = UInt8
Base.codeunit(s::ProbeString, i::Integer) = codeunit(s.text, i)
Base.isvalid(s::ProbeString, i::Integer) = isvalid(s.text, i)
Base.iterate(s::ProbeString, i::Int = firstindex(s.text)) = iterate(s.text, i)
Base.String(s::ProbeString) = s.text

mutable struct ProbeArray <: AbstractVector{Any}
    items::Vector{Any}
    used_as_array::Bool
end

ProbeArray(items::AbstractVector) = ProbeArray(Vector{Any}(items), false)

Base.size(a::ProbeArray) = size(a.items)
Base.getindex(a::ProbeArray, i::Int) = a.items[i]

note_array_use!(v) = nothing
note_array_use!(v::Union{ProbeString, ProbeArray}) = (v.used_as_array = true; nothing)
note_string_test!(v) = nothing
note_string_test!(v::ProbeString) = (v.tested_string = true; nothing)
# `name` is the built-in a template reaches for on `v`.
note_builtin_use!(v, name::AbstractString) = name == "selectattr" ? note_array_use!(v) : nothing

isint(v) = v isa Integer && !(v isa Bool)
isnum(v) = isint(v) || v isa AbstractFloat

function kind_of(v)
    v isa AbstractString && return :string
    v isa Bool && return :bool
    v isa Integer && return :int
    v isa AbstractFloat && return :float
    isnothing(v) && return :none
    v isa Undefined && return :undefined
    v isa AbstractVector && return :array
    v isa AbstractDict && return :object
    return :other
end

truthy(v) = false
truthy(v::Bool) = v
truthy(v::Integer) = !iszero(v)
truthy(v::AbstractFloat) = !iszero(v)
truthy(v::AbstractString) = !isempty(v)
truthy(v::AbstractVector) = !isempty(v)
truthy(v::AbstractDict) = !isempty(v)
truthy(v::Union{BuiltinFunction, BoundMethod, MacroValue, LoopInfo}) = true

function float_string(x::AbstractFloat)
    s = Printf.@sprintf("%f", x)
    s = rstrip(s, '0')
    return endswith(s, '.') ? s * "0" : s
end

# The text of a value, as `{{ value }}` and string concatenation see it.
jstring(v::AbstractString) = String(v)
jstring(v::Bool) = v ? "True" : "False"
jstring(v::Integer) = string(v)
jstring(v::AbstractFloat) = float_string(v)
jstring(v::AbstractVector) = "[" * join((jrepr(x) for x in v), ", ") * "]"
jstring(v::AbstractDict) = "{" * join((jrepr(k) * ": " * jrepr(x) for (k, x) in v), ", ") * "}"
function jstring(v)
    isnothing(v) && return "None"
    v isa Undefined && tplerror("cannot convert an undefined value to a string")
    return tplerror("cannot convert a ", kind_of(v), " value to a string")
end

jrepr(v::AbstractString) = occursin('\'', v) ? to_json(v) : "'" * v * "'"
jrepr(v) = jstring(v)

# ---- output ----

emit(out::IO, v::AbstractString) = (write(out, v); nothing)
emit(out::IO, v::Union{Bool, Integer, AbstractFloat}) = (write(out, jstring(v)); nothing)
function emit(out::IO, v::AbstractVector)
    for x in v
        emit(out, x)
    end
    return
end
emit(out::IO, v) = nothing  # none, undefined, mappings and functions print nothing

# ---- JSON ----

function json_string!(io::IO, s::AbstractString)
    write(io, '"')
    for b in codeunits(s)
        if b == UInt8('"')
            write(io, "\\\"")
        elseif b == UInt8('\\')
            write(io, "\\\\")
        elseif b == BS
            write(io, "\\b")
        elseif b == FF
            write(io, "\\f")
        elseif b == LF
            write(io, "\\n")
        elseif b == CR
            write(io, "\\r")
        elseif b == TAB
            write(io, "\\t")
        elseif b < SP
            write(io, Printf.@sprintf("\\u%04x", b))
        else
            write(io, b)
        end
    end
    write(io, '"')
    return
end

function json!(io::IO, v)
    if isnothing(v) || v isa Undefined
        write(io, "null")
    elseif v isa Bool
        write(io, v ? "true" : "false")
    elseif v isa Integer
        write(io, string(v))
    elseif v isa AbstractFloat
        write(io, Printf.@sprintf("%g", v))
    elseif v isa AbstractString
        json_string!(io, v)
    elseif v isa AbstractVector
        write(io, '[')
        for (i, x) in enumerate(v)
            i > 1 && write(io, ", ")
            json!(io, x)
        end
        write(io, ']')
    elseif v isa AbstractDict
        write(io, '{')
        first_item = true
        for (k, x) in v
            first_item || write(io, ", ")
            first_item = false
            json_string!(io, jstring(k))
            write(io, ": ")
            json!(io, x)
        end
        write(io, '}')
    else
        write(io, "null")
    end
    return
end

# `tojson` as llama.cpp prints it: ", " and ": " separators, UTF-8 left as is, mapping
# keys in insertion order.
function to_json(v)
    io = IOBuffer()
    json!(io, v)
    return String(take!(io))
end

# ---- equality, comparison, membership ----

function jequal(a, b)
    if isnum(a) || a isa Bool
        return (isnum(b) || b isa Bool) && a == b
    elseif a isa AbstractString
        return b isa AbstractString && String(a) == String(b)
    elseif isnothing(a)
        return isnothing(b)
    elseif a isa Undefined
        return b isa Undefined
    elseif a isa AbstractVector
        return b isa AbstractVector && length(a) == length(b) && all(jequal(x, y) for (x, y) in zip(a, b))
    elseif a isa AbstractDict
        b isa AbstractDict && length(a) == length(b) || return false
        return all(jequal(ka, kb) && jequal(va, vb) for ((ka, va), (kb, vb)) in zip(a, b))
    end
    return false
end

function jcontains(haystack, needle)
    if haystack isa Undefined
        return false
    elseif haystack isa AbstractVector
        return any(x -> jequal(needle, x), haystack)
    elseif haystack isa AbstractString
        needle isa AbstractString || tplerror("'in' on a string needs a string on the left, got ", kind_of(needle))
        return occursin(needle, haystack)
    elseif haystack isa AbstractDict
        return needle isa AbstractString && haskey(haystack, needle)
    end
    return tplerror("'in' needs a list, string or mapping on the right, got ", kind_of(haystack))
end

function binary_op(op::String, l, r)
    if op == "==" || op == "!="
        return jequal(l, r) == (op == "==")
    end
    concat = op == "+" || op == "~"
    if l isa Undefined || r isa Undefined
        if r isa Undefined && (op == "in" || op == "not in")
            return op == "not in"
        end
        if concat
            # Concatenating with undefined or none treats it as the empty string.
            (l isa Undefined || isnothing(l)) && r isa AbstractString && return String(r)
            (r isa Undefined || isnothing(r)) && l isa AbstractString && return String(l)
        end
        return tplerror("cannot apply '", op, "' to an undefined value")
    elseif isnothing(l) || isnothing(r)
        if concat
            isnothing(l) && r isa AbstractString && return String(r)
            isnothing(r) && l isa AbstractString && return String(l)
        end
        return tplerror("cannot apply '", op, "' to none")
    end
    if isnum(l) && isnum(r)
        if op == "+"
            return l + r
        elseif op == "-"
            return l - r
        elseif op == "*"
            return l * r
        elseif op == "/"
            return Float64(l) / Float64(r)
        elseif op == "%"
            iszero(r) && tplerror("modulo by zero")
            return rem(l, r)
        elseif op == "<"
            return l < r
        elseif op == ">"
            return l > r
        elseif op == "<="
            return l <= r
        elseif op == ">="
            return l >= r
        end
    end
    if l isa AbstractVector && r isa AbstractVector
        op == "+" && return Any[l; r]
    elseif r isa AbstractVector
        op == "in" && return jcontains(r, l)
        op == "not in" && return !jcontains(r, l)
    end
    if (l isa AbstractString || r isa AbstractString) && concat
        return jstring(l) * jstring(r)
    end
    if op == "*" && ((l isa AbstractString && isint(r)) || (isint(l) && r isa AbstractString))
        s, n = l isa AbstractString ? (l, r) : (r, l)
        return n <= 0 ? "" : repeat(String(s), n)
    end
    if l isa AbstractString && r isa AbstractString
        op == "in" && return jcontains(r, l)
        op == "not in" && return !jcontains(r, l)
    end
    if r isa AbstractDict
        op == "in" && return jcontains(r, l)
        op == "not in" && return !jcontains(r, l)
    end
    return tplerror("unsupported operation: ", kind_of(l), " ", op, " ", kind_of(r))
end

# ---------------------------------------------------------------------------
# Slicing and indexing (bytes for strings, as llama.cpp does)
# ---------------------------------------------------------------------------

# 0-based offsets selected by Python's `seq[start:stop:step]` (start/stop already defaulted).
function slice_offsets(len::Int, start::Int, stop::Int, step::Int)
    iszero(step) && tplerror("slice step cannot be zero")
    if step > 0
        start = start < 0 ? max(len + start, 0) : min(start, len)
        stop = stop < 0 ? max(len + stop, 0) : min(stop, len)
    else
        start = start < 0 ? max(len + start, 0) : min(start, len - 1)
        stop = stop < -1 ? max(len + stop, -1) : min(stop, len - 1)
    end
    out = Int[]
    i = start
    while (step > 0 ? i < stop : i > stop)
        0 <= i < len && push!(out, i)
        i += step
    end
    return out
end

function as_int(v)
    isint(v) || v isa Bool || tplerror("expected an integer, got ", kind_of(v))
    return Int(v)
end

function slice_value(obj, start, stop, step)
    obj isa AbstractVector || obj isa AbstractString || tplerror("cannot slice a ", kind_of(obj))
    len = obj isa AbstractString ? ncodeunits(obj) : length(obj)
    step_i = isnothing(step) ? 1 : as_int(step)
    start_i = isnothing(start) ? (step_i < 0 ? len - 1 : 0) : as_int(start)
    stop_i = isnothing(stop) ? (step_i < 0 ? -1 : len) : as_int(stop)
    offs = slice_offsets(len, start_i, stop_i, step_i)
    if obj isa AbstractString
        bytes = codeunits(obj)
        return String(UInt8[bytes[o + 1] for o in offs])
    end
    return Any[obj[firstindex(obj) + o] for o in offs]
end

# ---------------------------------------------------------------------------
# Built-in filters and methods
# ---------------------------------------------------------------------------

const KwArgs = Vector{Pair{String, Any}}

function argval(pos::Vector{Any}, kw::KwArgs, name::String, i::Int, default)
    for (k, v) in kw
        k == name && return v
    end
    return i <= length(pos) ? pos[i] : default
end

no_args(name, pos, kw) = (isempty(pos) && isempty(kw)) || tplerror(name, " takes no arguments")

function strip_string(s::AbstractString, left::Bool, right::Bool, chars)
    bytes = codeunits(s)
    matches(b) = isnothing(chars) ? is_space(b) : b in codeunits(chars)
    lo = 1
    hi = length(bytes)
    left && while lo <= hi && matches(bytes[lo])
        lo += 1
    end
    right && while hi >= lo && matches(bytes[hi])
        hi -= 1
    end
    return String(bytes[lo:hi])
end

ascii_case(s::AbstractString, upper::Bool) = String(
    UInt8[
        upper ? (UInt8('a') <= b <= UInt8('z') ? b - SP : b) : (UInt8('A') <= b <= UInt8('Z') ? b + SP : b)
            for b in codeunits(s)
    ]
)

function b_default(v, pos, kw)
    d = argval(pos, kw, "default_value", 1, "")
    boolean = truthy(argval(pos, kw, "boolean", 2, false))
    missing_value = boolean ? !truthy(v) : (v isa Undefined || isnothing(v))
    return missing_value ? d : v
end

function b_tojson(v, pos, kw)
    no_args("tojson", pos, kw)
    return to_json(v)
end

# `string` and `safe` print numbers as JSON, booleans as True/False, none as None.
function b_string(v, pos, kw)
    no_args("string", pos, kw)
    v isa AbstractString && return String(v)
    v isa Bool && return jstring(v)
    isnum(v) && return to_json(v)
    v isa Undefined && return ""
    return jstring(v)
end

function b_safe(v, pos, kw)
    v isa AbstractString || isnum(v) || v isa Bool || isnothing(v) || v isa Undefined || tplerror("'safe' does not apply to a ", kind_of(v))
    return b_string(v, pos, kw)
end

function b_length(v, pos, kw)
    no_args("length", pos, kw)
    v isa AbstractString && return ncodeunits(v)
    v isa Undefined && return 0
    return length(v)
end

function b_split(v, pos, kw)
    delim = String(argval(pos, kw, "sep", 1, " "))
    maxsplit = as_int(argval(pos, kw, "maxsplit", 2, -1))
    isempty(delim) && tplerror("empty separator")
    rest = String(v)
    parts = Any[]
    while !iszero(maxsplit)
        r = findfirst(delim, rest)
        isnothing(r) && break
        push!(parts, String(rest[1:prevind(rest, first(r))]))
        rest = String(rest[nextind(rest, last(r)):end])
        maxsplit -= 1
    end
    push!(parts, rest)
    return parts
end

function b_replace(v, pos, kw)
    old = String(argval(pos, kw, "old", 1, UNDEFINED))
    new = String(argval(pos, kw, "new", 2, UNDEFINED))
    count = as_int(argval(pos, kw, "count", 3, -1))
    count > 0 && tplerror("replace with a count is not supported")
    isempty(old) && tplerror("replace with an empty pattern is not supported")
    return replace(String(v), old => new)
end

optional_chars(pos, kw) = (c = argval(pos, kw, "chars", 1, UNDEFINED); c isa Undefined ? nothing : String(c))

b_strip(v, pos, kw) = strip_string(v, true, true, optional_chars(pos, kw))
b_lstrip(v, pos, kw) = strip_string(v, true, false, optional_chars(pos, kw))
b_rstrip(v, pos, kw) = strip_string(v, false, true, optional_chars(pos, kw))

function b_startswith(v, pos, kw)
    prefix = argval(pos, kw, "prefix", 1, UNDEFINED)
    prefix isa AbstractString || tplerror("startswith needs a string")
    return startswith(String(v), String(prefix))
end

function b_endswith(v, pos, kw)
    suffix = argval(pos, kw, "suffix", 1, UNDEFINED)
    suffix isa AbstractString || tplerror("endswith needs a string")
    return endswith(String(v), String(suffix))
end

function b_join(v, pos, kw)
    delim = argval(pos, kw, "d", 1, "")
    attribute = argval(pos, kw, "attribute", 2, UNDEFINED)
    items = String[]
    for x in v
        if !(attribute isa Undefined)
            x = lookup(x, attribute)
        end
        (x isa AbstractString || isnum(x)) || tplerror("join() can only join strings and numbers")
        push!(items, jstring(x))
    end
    return join(items, String(delim))
end

function b_first(v, pos, kw)
    no_args("first", pos, kw)
    return v isa AbstractVector && !isempty(v) ? v[firstindex(v)] : UNDEFINED
end

function b_last(v, pos, kw)
    no_args("last", pos, kw)
    return v isa AbstractVector && !isempty(v) ? v[lastindex(v)] : UNDEFINED
end

function b_list(v, pos, kw)
    no_args("list", pos, kw)
    return v isa AbstractVector ? Any[x for x in v] : Any[]
end

function b_reverse(v, pos, kw)
    no_args("reverse", pos, kw)
    return v isa AbstractVector ? Any[x for x in reverse(v)] : Any[]
end

# The items ordered by `attribute` (or themselves); numbers compare with numbers and strings with
# strings, as llama.cpp's `sort`. Its `case_sensitive` argument is ignored there too.
function b_sort(v, pos, kw)
    v isa AbstractVector || tplerror("sort: the input must be an array")
    descending = argval(pos, kw, "reverse", 1, false) === true
    attribute = argval(pos, kw, "attribute", 3, UNDEFINED)
    key(x) = attribute isa Undefined ? x : lookup(x, attribute)
    function before(a, b)
        a, b = key(a), key(b)
        (isnum(a) && isnum(b)) || (a isa AbstractString && b isa AbstractString) ||
            tplerror("sort: cannot compare these values")
        return descending ? a > b : a < b
    end
    return Any[x for x in sort(collect(Any, v); lt = before)]
end

# Jinja2's attribute path: `"a.b.0"` looks up `a`, then `b`, then index 0; an integer is one index.
function attribute_path(x, attribute)
    attribute isa AbstractString || return lookup(x, attribute)
    for part in split(attribute, '.')
        x = lookup(x, all(isdigit, part) && !isempty(part) ? parse(Int, part) : String(part))
    end
    return x
end

# Jinja2's `unique`: the first of the items that compare equal, by `attribute` when given and,
# unless `case_sensitive`, with strings compared in lowercase.
function b_unique(v, pos, kw)
    length(pos) <= 2 || tplerror("unique takes at most case_sensitive and attribute")
    for (k, _) in kw
        k in ("case_sensitive", "attribute") || tplerror("unique got an unexpected keyword argument '", k, "'")
    end
    case_sensitive = truthy(argval(pos, kw, "case_sensitive", 1, false))
    attribute = argval(pos, kw, "attribute", 2, UNDEFINED)
    function key(x)
        attribute isa Undefined || (x = attribute_path(x, attribute))
        return !case_sensitive && x isa AbstractString ? lowercase(x) : x
    end
    seen, result = Any[], Any[]
    for x in v
        k = key(x)
        any(s -> jequal(s, k), seen) && continue
        push!(seen, k)
        push!(result, x)
    end
    return result
end

function b_map(v, pos, kw)
    v isa AbstractVector || return Any[]
    attribute = argval(pos, kw, "attribute", 99, UNDEFINED)
    if attribute isa Undefined
        isempty(pos) && tplerror("map needs a filter name or attribute=")
        pos[1] isa AbstractString || tplerror("map: the filter name must be a string")
        return Any[apply_filter(String(pos[1]), x, Any[], KwArgs()) for x in v]
    end
    default = argval(pos, kw, "default", 99, UNDEFINED)
    return Any[(r = lookup(x, attribute); r isa Undefined ? default : r) for x in v]
end

function b_dictsort(v, pos, kw)
    no_args("dictsort", pos, kw)
    result = JSON.Object{String, Any}()
    for k in sort!(String[String(k) for k in keys(v)])
        result[k] = v[k]
    end
    return result
end

function b_get(v, pos, kw)
    key = argval(pos, kw, "key", 1, UNDEFINED)
    key isa AbstractString || tplerror("get: the key must be a string")
    default = argval(pos, kw, "default", 2, nothing)
    return get(v, String(key), default)
end

b_keys(v, pos, kw) = Any[k for k in keys(v)]
b_values(v, pos, kw) = Any[x for x in values(v)]
b_items(v, pos, kw) = Any[Any[k, x] for (k, x) in v]
b_empty_list(v, pos, kw) = Any[]
b_empty_string(v, pos, kw) = ""
b_undefined(v, pos, kw) = UNDEFINED
b_zero(v, pos, kw) = 0
b_upper(v, pos, kw) = ascii_case(v, true)
b_lower(v, pos, kw) = ascii_case(v, false)
b_abs(v, pos, kw) = abs(v)
b_int(v, pos, kw) = v isa AbstractFloat ? trunc(Int, v) : Int(v)
b_float(v, pos, kw) = Float64(v)
b_none_string(v, pos, kw) = "None"
b_repr_string(v, pos, kw) = jstring(v)

const BUILTINS = Dict{Symbol, Dict{String, Function}}(
    :string => Dict(
        "default" => b_default, "upper" => b_upper, "lower" => b_lower, "strip" => b_strip,
        "lstrip" => b_lstrip, "rstrip" => b_rstrip, "length" => b_length,
        "startswith" => b_startswith, "endswith" => b_endswith, "split" => b_split,
        "replace" => b_replace, "string" => b_string, "safe" => b_safe, "tojson" => b_tojson,
    ),
    :array => Dict(
        "default" => b_default, "list" => b_list, "first" => b_first, "last" => b_last,
        "length" => b_length, "string" => b_repr_string, "tojson" => b_tojson,
        "map" => b_map, "join" => b_join, "reverse" => b_reverse, "sort" => b_sort, "unique" => b_unique,
    ),
    :object => Dict(
        "get" => b_get, "keys" => b_keys, "values" => b_values, "items" => b_items,
        "tojson" => b_tojson, "string" => b_repr_string, "length" => b_length,
        "dictsort" => b_dictsort,
    ),
    :int => Dict(
        "default" => b_default, "abs" => b_abs, "int" => b_int, "float" => b_float,
        "safe" => b_safe, "string" => b_string, "tojson" => b_tojson,
    ),
    :float => Dict(
        "default" => b_default, "abs" => b_abs, "int" => b_int, "float" => b_float,
        "safe" => b_safe, "string" => b_string, "tojson" => b_tojson,
    ),
    :bool => Dict(
        "default" => b_default, "int" => b_int, "float" => b_float,
        "safe" => b_safe, "string" => b_string, "tojson" => b_tojson,
    ),
    :none => Dict(
        "default" => b_default, "tojson" => b_tojson, "string" => b_none_string,
        "safe" => b_none_string, "items" => b_empty_list, "map" => b_empty_list,
    ),
    :undefined => Dict(
        "default" => b_default, "items" => b_empty_list, "length" => b_zero, "list" => b_empty_list,
        "first" => b_undefined, "last" => b_undefined, "join" => b_empty_string,
        "lower" => b_empty_string, "upper" => b_empty_string, "strip" => b_empty_string,
        "string" => b_empty_string, "safe" => b_empty_string, "map" => b_empty_list,
    ),
    :other => Dict{String, Function}(),
)

const FILTER_ALIASES = Dict("count" => "length", "d" => "default", "trim" => "strip")

# Filters that first turn a non-string input into its text.
const STRING_FILTERS = ("lower", "replace", "strip", "upper")

function apply_filter(name::String, input, pos::Vector{Any}, kw::KwArgs)
    note_builtin_use!(input, name)
    name = get(FILTER_ALIASES, name, name)
    if name in STRING_FILTERS && !(input isa AbstractString) && !(input isa Undefined)
        input = jstring(input)
    end
    table = BUILTINS[kind_of(input)]
    haskey(table, name) || tplerror("unknown filter '", name, "' for a ", kind_of(input), " value")
    return table[name](input, pos, kw)
end

has_builtin(v, name::String) = haskey(BUILTINS[kind_of(v)], name)

# Item or attribute of `obj` named by `key` (a string for mappings, an integer for lists).
function lookup(obj, key)
    if obj isa AbstractDict
        return key isa AbstractString ? get(obj, String(key), UNDEFINED) : UNDEFINED
    elseif obj isa AbstractVector && isint(key)
        i = Int(key)
        i < 0 && (i += length(obj))
        return 0 <= i < length(obj) ? obj[firstindex(obj) + i] : UNDEFINED
    end
    return UNDEFINED
end

# ---------------------------------------------------------------------------
# Tests (`x is name`)
# ---------------------------------------------------------------------------

function run_test(name::String, v)
    if name == "defined"
        return !(v isa Undefined)
    elseif name == "undefined"
        return v isa Undefined
    elseif name == "none"
        return isnothing(v)
    elseif name == "string"
        return v isa AbstractString
    elseif name == "mapping"
        return v isa AbstractDict
    elseif name == "iterable" || name == "sequence"
        return v isa AbstractVector || v isa AbstractString || v isa Undefined
    elseif name == "boolean"
        return v isa Bool
    elseif name == "true"
        return v isa Bool && v
    elseif name == "false"
        return v isa Bool && !v
    elseif name == "number"
        return isnum(v)
    elseif name == "integer"
        return isint(v)
    elseif name == "float"
        return v isa AbstractFloat
    end
    return tplerror("unknown test '", name, "'")
end

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

const GLOBAL_FUNCTIONS = ("namespace", "range", "raise_exception", "strftime_now")

# The scope entry holding the render's current time; no template variable can have this name.
const NOW_KEY = "%now"

evaluate(e::Lit, sc::Scope) = e.value

function evaluate(e::Name, sc::Scope)
    v = get(sc, e.name, UNDEFINED)
    v isa Undefined && e.name in GLOBAL_FUNCTIONS && return BuiltinFunction(e.name)
    return v
end

evaluate(e::ListLit, sc::Scope) = Any[evaluate(x, sc) for x in e.items]

function evaluate(e::DictLit, sc::Scope)
    d = JSON.Object{String, Any}()
    for (k, v) in zip(e.keys, e.values)
        key = evaluate(k, sc)
        key isa AbstractString || tplerror("mapping keys must be strings, got ", kind_of(key))
        d[String(key)] = evaluate(v, sc)
    end
    return d
end

evaluate(e::Not, sc::Scope) = !truthy(evaluate(e.arg, sc))

function evaluate(e::Binary, sc::Scope)
    l = evaluate(e.left, sc)
    e.op == "and" && return truthy(l) ? evaluate(e.right, sc) : l
    e.op == "or" && return truthy(l) ? l : evaluate(e.right, sc)
    return binary_op(e.op, l, evaluate(e.right, sc))
end

evaluate(e::Ternary, sc::Scope) = truthy(evaluate(e.cond, sc)) ? evaluate(e.yes, sc) : evaluate(e.no, sc)

function evaluate_args(args::CallArgs, sc::Scope)
    pos = Any[evaluate(a, sc) for a in args.pos]
    kw = KwArgs()
    for (k, a) in args.kw
        push!(kw, k => evaluate(a, sc))
    end
    return pos, kw
end

function evaluate(e::TestExpr, sc::Scope)
    v = evaluate(e.arg, sc)
    if e.name == "sameas"
        isempty(e.args.kw) && length(e.args.pos) == 1 || tplerror("test 'sameas' takes one argument")
        return (v === evaluate(only(e.args.pos), sc)) != e.negate
    end
    isempty(e.args.pos) && isempty(e.args.kw) || tplerror("test '", e.name, "' takes no arguments")
    e.name == "string" && note_string_test!(v)
    return run_test(e.name, v) != e.negate
end

function evaluate(e::FilterExpr, sc::Scope)
    input = evaluate(e.arg, sc)
    pos, kw = evaluate_args(e.args, sc)
    return apply_filter(e.name, input, pos, kw)
end

function evaluate(e::Attr, sc::Scope)
    obj = evaluate(e.obj, sc)
    obj isa LoopInfo && return loop_attribute(obj, e.key)
    note_builtin_use!(obj, e.key)
    # A built-in method wins over a mapping key of the same name for `obj.name`.
    has_builtin(obj, e.key) && return BoundMethod(obj, e.key)
    obj isa AbstractDict && return get(obj, e.key, UNDEFINED)
    return UNDEFINED
end

function loop_attribute(l::LoopInfo, key::String)
    key == "index" && return l.index0 + 1
    key == "index0" && return l.index0
    key == "revindex" && return l.length - l.index0
    key == "revindex0" && return l.length - l.index0 - 1
    key == "first" && return iszero(l.index0)
    key == "last" && return l.index0 == l.length - 1
    key == "length" && return l.length
    key == "previtem" && return l.previtem
    key == "nextitem" && return l.nextitem
    return UNDEFINED
end

function evaluate(e::Index, sc::Scope)
    obj = evaluate(e.obj, sc)
    key = evaluate(e.index, sc)
    key isa Undefined && return UNDEFINED
    (key isa AbstractString || isnum(key) || key isa Bool || isnothing(key)) || tplerror("unhashable subscript of type ", kind_of(key))
    obj isa Undefined && return UNDEFINED
    isint(key) ? note_array_use!(obj) : key isa AbstractString && note_builtin_use!(obj, key)
    if obj isa AbstractDict
        v = lookup(obj, key)
        v isa Undefined && key isa AbstractString && has_builtin(obj, key) && return BoundMethod(obj, String(key))
        return v
    elseif obj isa AbstractVector
        isint(key) && return lookup(obj, key)
    elseif obj isa AbstractString
        if isint(key)
            bytes = codeunits(obj)
            return 0 <= key < length(bytes) ? String(UInt8[bytes[key + 1]]) : UNDEFINED
        end
    end
    key isa AbstractString || tplerror("cannot subscript a ", kind_of(obj), " with a ", kind_of(key))
    return has_builtin(obj, key) ? BoundMethod(obj, String(key)) : UNDEFINED
end

function evaluate(e::SliceExpr, sc::Scope)
    obj = evaluate(e.obj, sc)
    part(x) = isnothing(x) ? nothing : evaluate(x, sc)
    return slice_value(obj, part(e.start), part(e.stop), part(e.step))
end

function evaluate(e::CallExpr, sc::Scope)
    callee = evaluate(e.callee, sc)
    pos, kw = evaluate_args(e.args, sc)
    return call_value(callee, pos, kw, sc)
end

call_value(f::BoundMethod, pos, kw, sc) = BUILTINS[kind_of(f.receiver)][f.name](f.receiver, pos, kw)

function call_value(f::BuiltinFunction, pos, kw, sc)
    if f.name == "namespace"
        isempty(pos) || tplerror("namespace() takes keyword arguments only")
        ns = JSON.Object{String, Any}()
        for (k, v) in kw
            ns[k] = v
        end
        return ns
    elseif f.name == "strftime_now"
        isempty(kw) && length(pos) == 1 && pos[1] isa AbstractString || tplerror("strftime_now() takes one string")
        # Local time, as llama.cpp's std::localtime.
        return Libc.strftime(pos[1], sc[NOW_KEY])
    elseif f.name == "range"
        isempty(kw) || tplerror("range() takes no keyword arguments")
        1 <= length(pos) <= 3 || tplerror("range() takes 1 to 3 arguments")
        nums = Int[as_int(x) for x in pos]
        start, stop, step = length(nums) == 1 ? (0, nums[1], 1) : length(nums) == 2 ? (nums[1], nums[2], 1) : (nums[1], nums[2], nums[3])
        iszero(step) && tplerror("range() step must not be zero")
        return Any[i for i in start:step:(step > 0 ? stop - 1 : stop + 1)]
    end
    # raise_exception
    length(pos) == 1 && pos[1] isa AbstractString || tplerror("raise_exception() takes one string")
    return tplerror("Jinja Exception: ", pos[1])
end

function call_value(f::MacroValue, pos, kw, caller::Scope)
    params = f.stmt.params
    length(pos) <= length(params) || tplerror("macro '", f.stmt.name, "' takes at most ", length(params), " arguments")
    for (k, _) in kw
        any(p -> p.name == k, params) || tplerror("macro '", f.stmt.name, "' has no parameter '", k, "'")
    end
    # Macros see the variables of the place they are called from.
    sc = copy(caller)
    for (i, param) in enumerate(params)
        idx = findfirst(kv -> first(kv) == param.name, kw)
        if !isnothing(idx)
            sc[param.name] = last(kw[idx])
        elseif i <= length(pos)
            sc[param.name] = pos[i]
        elseif !isnothing(param.default)
            sc[param.name] = evaluate(param.default, caller)
        else
            tplerror("macro '", f.stmt.name, "' is missing the argument '", param.name, "'")
        end
    end
    return render_block(f.stmt.body, sc)
end

call_value(f, pos, kw, sc) = tplerror("cannot call a ", kind_of(f), " value")

# ---- statements ----

function render_block(body::Vector{Stmt}, sc::Scope)
    out = IOBuffer()
    exec_block(out, body, sc)
    return String(take!(out))
end

function exec_block(out::IO, body::Vector{Stmt}, sc::Scope)
    for s in body
        exec(out, s, sc)
    end
    return
end

exec(out::IO, s::TextStmt, sc::Scope) = (write(out, s.text); nothing)
exec(out::IO, s::OutputStmt, sc::Scope) = emit(out, evaluate(s.expr, sc))

function exec(out::IO, s::IfStmt, sc::Scope)
    exec_block(out, truthy(evaluate(s.cond, sc)) ? s.body : s.alt, sc)
    return
end

function bind_loop_vars!(scope::Scope, s::ForStmt, item)
    if s.tuple
        item isa AbstractVector || tplerror("cannot unpack a ", kind_of(item), " into ", length(s.vars), " loop variables")
        length(item) == length(s.vars) || tplerror("expected ", length(s.vars), " values to unpack, got ", length(item))
        for (name, v) in zip(s.vars, item)
            scope[name] = v
        end
    else
        scope[s.vars[1]] = item
    end
    return scope
end

loop_scope(s::ForStmt, sc::Scope, item) = bind_loop_vars!(copy(sc), s, item)

function exec(out::IO, s::ForStmt, sc::Scope)
    iterable = evaluate(s.iter, sc)
    note_array_use!(iterable)
    items = if iterable isa Undefined
        Any[]
    elseif iterable isa AbstractVector
        Any[x for x in iterable]
    elseif iterable isa AbstractDict
        # A single loop variable sees the keys; two see key and value.
        s.tuple ? Any[Any[k, v] for (k, v) in iterable] : Any[k for k in keys(iterable)]
    else
        tplerror("cannot iterate over a ", kind_of(iterable))
    end
    isnothing(s.cond) || filter!(item -> truthy(evaluate(s.cond, loop_scope(s, sc, item))), items)
    if isempty(items)
        exec_block(out, s.alt, sc)
        return
    end
    scope = copy(sc)
    n = length(items)
    for (i, item) in enumerate(items)
        bind_loop_vars!(scope, s, item)
        scope["loop"] = LoopInfo(i - 1, n, i > 1 ? items[i - 1] : UNDEFINED, i < n ? items[i + 1] : UNDEFINED)
        exec_block(out, s.body, scope)
    end
    return
end

function exec(out::IO, s::SetStmt, sc::Scope)
    sc[s.name] = evaluate(s.value, sc)
    return
end

function exec(out::IO, s::SetTupleStmt, sc::Scope)
    v = evaluate(s.value, sc)
    v isa AbstractVector || tplerror("cannot unpack a ", kind_of(v))
    length(v) == length(s.names) || tplerror("expected ", length(s.names), " values to unpack, got ", length(v))
    for (name, x) in zip(s.names, v)
        sc[name] = x
    end
    return
end

function exec(out::IO, s::SetAttrStmt, sc::Scope)
    obj = evaluate(s.obj, sc)
    obj isa AbstractDict || tplerror("cannot assign to an attribute of a ", kind_of(obj))
    obj[s.key] = evaluate(s.value, sc)
    return
end

function exec(out::IO, s::SetBlockStmt, sc::Scope)
    sc[s.name] = render_block(s.body, sc)
    return
end

function exec(out::IO, s::MacroStmt, sc::Scope)
    sc[s.name] = MacroValue(s)
    return
end

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

"""
    ChatTemplate(source::AbstractString)

Parse a Jinja chat template (the text of a GGUF file's `tokenizer.chat_template`) once;
render it any number of times with [`render`](@ref). Throws [`ChatTemplateError`](@ref)
for a template that does not parse.

The template language is the subset that chat templates use: `if`/`elif`/`else`, `for`
(with `loop.*`, tuple unpacking and `else`), `set` (names, tuples, `namespace` attributes
and blocks), `macro`, comments, whitespace control (`{%-`, `-%}`, trim_blocks and
lstrip_blocks as llama.cpp applies them), expressions with filters, tests, method calls,
subscripts, slices and conditional expressions.
"""
struct ChatTemplate
    source::String
    body::Vector{Stmt}
    supports_string_content::Bool
    supports_typed_content::Bool
    supports_parallel_tool_calls::Bool
    supports_object_arguments::Bool
end

function ChatTemplate(source::AbstractString)
    body = parse_template(String(source))
    string_content, typed_content = probe_content_support(body)
    object_arguments, parallel = probe_tool_calls(body)
    return ChatTemplate(String(source), body, string_content, typed_content, parallel, object_arguments)
end

const CONTENT_PROBE_MARKER = "STRING_MARKER"

# llama.cpp's probe for how a template takes `message.content` (common/jinja/caps.cpp,
# `caps_get`, first case): render one user message whose content is a marker string and watch
# what the template does with it. Typed content is supported when the template used the
# content as an array; string content is not supported when rendering failed or when the
# template used the content as an array and the marker is missing from the output. A template
# that tests the content with `is string` is rendered a second time with the content as an
# array of one text part; typed content is supported too when that render succeeds and uses
# the content as an array.
function probe_content_support(body::Vector{Stmt})
    content = ProbeString(CONTENT_PROBE_MARKER)
    rendered = render_probe(body, content)
    typed = content.used_as_array
    string = !isnothing(rendered) && !(typed && !occursin(CONTENT_PROBE_MARKER, rendered))
    if content.tested_string
        parts = ProbeArray([JSON.Object{String, Any}("type" => "text", "text" => CONTENT_PROBE_MARKER)])
        !isnothing(render_probe(body, parts)) && parts.used_as_array && (typed = true)
    end
    return string, typed
end

# The rendering of `body` for one user message with `content`, or `nothing` when the template raises.
render_probe(body::Vector{Stmt}, content) = render_messages_probe(body, Any[JSON.Object{String, Any}("role" => "user", "content" => content)])

# The rendering of `body` for `messages` and `tools`, or `nothing` when the template raises.
function render_messages_probe(body::Vector{Stmt}, messages::AbstractVector, tools::AbstractVector = Any[])
    sc = Scope(
        NOW_KEY => time(),
        "true" => true, "True" => true, "false" => false, "False" => false,
        "none" => nothing, "None" => nothing,
        "messages" => messages,
        "tools" => tools,
        "bos_token" => "",
        "eos_token" => "",
        "add_generation_prompt" => true,
    )
    return try
        render_block(body, sc)
    catch e
        e isa ChatTemplateError || rethrow()
        nothing
    end
end

# A mapping that remembers which of its keys the template read, by looking one up or by going
# through its entries.
struct ProbeDict <: AbstractDict{String, Any}
    items::JSON.Object{String, Any}
    read::Set{String}
end

ProbeDict(pairs::Pair...) = ProbeDict(JSON.Object{String, Any}(pairs...), Set{String}())

Base.length(d::ProbeDict) = length(d.items)
Base.haskey(d::ProbeDict, key) = haskey(d.items, key)
Base.getindex(d::ProbeDict, key) = (push!(d.read, String(key)); d.items[key])
Base.get(d::ProbeDict, key, default) = haskey(d.items, key) ? d[key] : default
function Base.iterate(d::ProbeDict, state...)
    r = iterate(d.items, state...)
    isnothing(r) || push!(d.read, first(first(r)))
    return r
end

const PROBE_TOOLS = Any[
    JSON.Object{String, Any}(
        "name" => "tool", "type" => "function", "function" => JSON.Object{String, Any}(
            "name" => "tool1", "description" => "Tool description", "parameters" => JSON.Object{String, Any}(
                "type" => "object", "properties" => JSON.Object{String, Any}("arg" => JSON.Object{String, Any}("type" => "string", "description" => "Arg description")),
                "required" => Any["arg"],
            ),
        ),
    ),
]

# A conversation with an assistant turn that calls `calls`, as caps.cpp builds it.
function tool_call_probe(calls)
    obj(pairs...) = JSON.Object{String, Any}(pairs...)
    return Any[
        obj("role" => "user", "content" => "User message"),
        obj("role" => "assistant", "content" => "", "tool_calls" => calls),
        obj("role" => "tool", "content" => "Tool response", "tool_call_id" => "call00001"),
        obj("role" => "assistant", "content" => "The tool response was 'tool response'"),
        obj("role" => "user", "content" => "User message"),
    ]
end

function probe_call(id, arguments)
    obj(pairs...) = JSON.Object{String, Any}(pairs...)
    return ProbeDict("id" => id, "type" => "function", "function" => obj("name" => "tool1", "arguments" => arguments))
end

# The render of a conversation that has assistant turns; some templates need a `reasoning_content`
# on each of them, which a second try supplies.
function render_with_calls(body, messages)
    out = render_messages_probe(body, messages, PROBE_TOOLS)
    isnothing(out) || return out
    added = false
    for m in messages
        m["role"] == "assistant" && !haskey(m, "reasoning_content") && (m["reasoning_content"] = ""; added = true)
    end
    return added ? render_messages_probe(body, messages, PROBE_TOOLS) : nothing
end

# llama.cpp's probes of tool calls in history (common/jinja/caps.cpp): whether the template reads the
# arguments of a call as a mapping (`supports_object_arguments`: it reads the argument `arg` of a
# call whose arguments are an object), and whether it reads the second of two calls in one turn
# (`supports_parallel_tool_calls`; true unless the render fails or never touches that call).
function probe_tool_calls(body::Vector{Stmt})
    arguments = ProbeDict("arg" => "value")
    call = probe_call("call00001", arguments)
    rendered = render_with_calls(body, tool_call_probe(Any[call]))
    object_arguments = !isnothing(rendered) && "arg" in arguments.read
    args = object_arguments ? JSON.Object{String, Any}("arg" => "value") : "{\"arg\": \"value\"}"
    second = probe_call("call00002", args)
    rendered = render_with_calls(body, tool_call_probe(Any[probe_call("call00001", args), second]))
    parallel = !isnothing(rendered) && "function" in second.read
    return object_arguments, parallel
end

"""
    content_format(template::ChatTemplate)::Symbol

How `template_context` hands message content to `template`, as llama.cpp decides from the
template's probe: `:joined` (text parts joined into one string) when the template takes
string content only, `:typed` (every content an array of `{type, text}` parts) when it takes
typed content only, and `:as_sent` (strings stay strings, part arrays stay part arrays) when
it takes both or neither.
"""
function content_format(t::ChatTemplate)
    t.supports_string_content == t.supports_typed_content && return :as_sent
    return t.supports_string_content ? :joined : :typed
end

"""
    render(template::ChatTemplate, context::AbstractDict; now = time())::String

Render `template` with the top-level variables in `context` (string keys). Values are plain
Julia: dictionaries, vectors, strings, numbers, `Bool` and `nothing` (Jinja `none`). `now`
(Unix time) is the instant `strftime_now(format)` formats, in local time.
Throws [`ChatTemplateError`](@ref) on a runtime error and for `raise_exception(...)`.
"""
function render(t::ChatTemplate, context::AbstractDict; now::Real = time())::String
    sc = Scope(
        NOW_KEY => now,
        "true" => true, "True" => true, "false" => false, "False" => false,
        "none" => nothing, "None" => nothing,
    )
    for (k, v) in context
        sc[String(k)] = v
    end
    return render_block(t.body, sc)
end

Base.show(io::IO, t::ChatTemplate) = print(io, "ChatTemplate(", ncodeunits(t.source), " bytes)")

# ---------------------------------------------------------------------------
# Template context from an OpenAI chat-completions request
# ---------------------------------------------------------------------------

function text_content(content)
    isnothing(content) && return ""
    content isa AbstractString && return String(content)
    content isa AbstractVector || tplerror("message content must be a string or an array, got ", kind_of(content))
    parts = Any[]
    for part in content
        part isa AbstractDict && get(part, "type", nothing) == "text" || tplerror("unsupported content part: only text parts are accepted")
        push!(parts, JSON.Object{String, Any}("type" => "text", "text" => String(part["text"])))
    end
    return parts
end

# Text parts joined with a newline, none before the first non-empty text (llama.cpp's
# `messages_inp_normalizer::concat_content_parts`).
function concat_text_parts(parts)
    text = ""
    for part in parts
        isempty(text) || (text *= "\n")
        text *= part["text"]
    end
    return text
end

function message_context(msg, format::Symbol, object_arguments::Bool)
    msg isa AbstractDict || tplerror("each message must be an object")
    haskey(msg, "role") || tplerror("message without a role")
    role = String(msg["role"])
    haskey(msg, "content") || haskey(msg, "tool_calls") || tplerror("a message needs 'content' or 'tool_calls'")
    content = text_content(get(msg, "content", nothing))
    content isa AbstractVector && isempty(content) && (content = "")
    if format === :joined && content isa AbstractVector
        content = concat_text_parts(content)
    elseif format === :typed && content isa AbstractString
        content = Any[JSON.Object{String, Any}("type" => "text", "text" => content)]
    end
    m = JSON.Object{String, Any}("role" => role == "developer" ? "system" : role, "content" => content)
    reasoning = get(msg, "reasoning_content", nothing)
    reasoning isa AbstractString && !isempty(reasoning) && (m["reasoning_content"] = String(reasoning))
    name = get(msg, "name", nothing)
    name isa AbstractString && !isempty(name) && (m["name"] = String(name))
    id = get(msg, "tool_call_id", nothing)
    id isa AbstractString && !isempty(id) && (m["tool_call_id"] = String(id))
    calls = get(msg, "tool_calls", nothing)
    if !isnothing(calls) && !isempty(calls)
        m["tool_calls"] = Any[tool_call_context(c, object_arguments) for c in calls]
    end
    return m
end

function tool_call_context(call, object_arguments::Bool)
    get(call, "type", nothing) == "function" || tplerror("unsupported tool call type")
    fn = get(call, "function", nothing)
    fn isa AbstractDict && haskey(fn, "name") || tplerror("tool call without a function name")
    args = get(fn, "arguments", nothing)
    if object_arguments && args isa AbstractString
        args = try
            JSON.parse(args)
        catch e
            tplerror("tool call arguments are not valid JSON: ", sprint(showerror, e))
        end
    elseif !object_arguments && !(args isa AbstractString)
        args = to_json(args)
    end
    c = JSON.Object{String, Any}(
        "type" => "function",
        "function" => JSON.Object{String, Any}("name" => String(fn["name"]), "arguments" => args),
    )
    id = get(call, "id", nothing)
    id isa AbstractString && !isempty(id) && (c["id"] = String(id))
    return c
end

function tool_context(tool)
    get(tool, "type", nothing) == "function" || tplerror("unsupported tool type")
    fn = get(tool, "function", nothing)
    fn isa AbstractDict && haskey(fn, "name") || tplerror("tool without a function name")
    # `defer_loading` sits on the function or on the tool; the function's wins.
    defer = get(fn, "defer_loading", get(tool, "defer_loading", false))
    defer isa Bool || tplerror("Expected 'defer_loading' to be a boolean, got ", jstring(defer))
    f = JSON.Object{String, Any}(
        "name" => String(fn["name"]),
        "description" => String(get(fn, "description", "")),
        "parameters" => get(fn, "parameters", JSON.Object{String, Any}()),
    )
    defer && (f["defer_loading"] = true)
    return JSON.Object{String, Any}("type" => "function", "function" => f)
end

"""
    template_context(request::AbstractDict; bos_token = "", eos_token = "",
                     enable_thinking = true, content_format = :joined,
                     object_arguments = true)::JSON.Object{String,Any}

The variables llama.cpp's server hands to a chat template for an OpenAI chat-completions
`request` (a parsed JSON body): `messages`, `tools` (when given), `bos_token`, `eos_token`,
`enable_thinking`, `add_generation_prompt` (set only when true, default true) and every entry
of `request["chat_template_kwargs"]`. A request's `reasoning_effort` replaces the kwarg of that
name; a string value is set as both `reasoning_effort` and `reasoning_strength` (unless the
kwargs set the latter), and `"none"` or `"off"` turns thinking off and leaves both unset.

With `preserve_reasoning = true`, the variables `preserve_thinking` (true) and `clear_thinking`, `truncate_history_thinking` and
`drop_thinking` (false) are set as llama-server sets them, unless `chat_template_kwargs` has a boolean `preserve_reasoning`,
which decides instead; a kwarg of one of those names replaces the variable.

Messages are normalized: the `developer` role becomes `system`; `content_format` (see
[`content_format`](@ref), which derives it from a template) sets the content: `:joined` makes
it a string with text parts joined by a newline, `:typed` an array of `{type, text}` parts
(a string becomes one part), `:as_sent` leaves strings and part arrays as the request has them;
`reasoning_content`, `name` and `tool_call_id` are kept when non-empty; tool call
arguments given as a JSON string are parsed into a mapping when `object_arguments` is true
(templates that iterate over the arguments need that) and printed as a JSON string
otherwise.

The result is for [`render`](@ref). A template that starts with `bos_token` yields a prompt
that already begins with it; callers whose tokenizer also adds BOS drop that prefix.
"""
function template_context(
        request::AbstractDict; bos_token::AbstractString = "", eos_token::AbstractString = "",
        enable_thinking::Bool = true, content_format::Symbol = :joined, object_arguments::Bool = true,
        preserve_reasoning::Bool = false,
    )
    haskey(request, "messages") || tplerror("the request has no 'messages'")
    messages = request["messages"]
    messages isa AbstractVector || tplerror("'messages' must be an array")
    kwargs = get(request, "chat_template_kwargs", JSON.Object{String, Any}())
    kwargs isa AbstractDict || tplerror("'chat_template_kwargs' must be an object")
    effort = get(request, "reasoning_effort", nothing)
    effort in ("none", "off") && (enable_thinking = false)
    ctx = JSON.Object{String, Any}()
    ctx["messages"] = Any[message_context(m, content_format, object_arguments) for m in messages]
    ctx["bos_token"] = String(bos_token)
    ctx["eos_token"] = String(eos_token)
    ctx["enable_thinking"] = enable_thinking
    tools = get(request, "tools", nothing)
    if tools isa AbstractVector && !isempty(tools)
        ctx["tools"] = Any[tool_context(t) for t in tools]
    end
    if effort isa AbstractString && !isempty(effort)
        kwargs = copy(kwargs)
        effort in ("none", "off") ? delete!(kwargs, "reasoning_effort") : (kwargs["reasoning_effort"] = String(effort))
    end
    # A string `reasoning_effort` also sets `reasoning_strength`, the name some templates read
    # (Muse Glimmer); an explicit `reasoning_strength` in the kwargs wins.
    level = get(kwargs, "reasoning_effort", nothing)
    if level isa AbstractString && !isempty(level)
        ctx["reasoning_effort"] = ctx["reasoning_strength"] = String(level)
    end
    # llama-server keeps earlier turns' reasoning unless `preserve_reasoning` is false; templates
    # read it under these names, and an explicit kwarg of the same name replaces the variable.
    preserve = get(kwargs, "preserve_reasoning", preserve_reasoning)
    if preserve isa Bool && (preserve_reasoning || haskey(kwargs, "preserve_reasoning"))
        ctx["preserve_reasoning"] = preserve
        ctx["preserve_thinking"] = preserve
        ctx["clear_thinking"] = ctx["truncate_history_thinking"] = ctx["drop_thinking"] = !preserve
    end
    for (k, v) in kwargs
        ctx[String(k)] = v
    end
    if get(request, "add_generation_prompt", true) === true
        ctx["add_generation_prompt"] = true
    end
    return ctx
end

const EFFORT_CANDIDATES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
const EFFORT_PROBES = Dict{String, Tuple{Vector{String}, Vector{String}}}()
const EFFORT_LOCK = ReentrantLock()

"""
    reasoning_effort_levels(t::ChatTemplate) -> (levels, rejected)

The reasoning effort levels a template honors and the ones it refuses, found as llama.cpp's
capability probe does (`common/jinja/caps.cpp`): each of `none minimal low medium high xhigh
max` is rendered into a one-message conversation; a level whose render raises is `rejected`
(`none` never is: the server answers it by turning thinking off), a level that renders as an unknown
level does is not honored, and levels that render alike are aliases of which the highest is kept.
A template that reads neither `reasoning_effort` nor `reasoning_strength` has no levels.
"""
function reasoning_effort_levels(t::ChatTemplate)
    (occursin("reasoning_effort", t.source) || occursin("reasoning_strength", t.source)) || return (String[], String[])
    return lock(EFFORT_LOCK) do
        get!(EFFORT_PROBES, t.source) do
            probe_effort_levels(t)
        end
    end
end

function probe_effort_levels(t::ChatTemplate)
    request = JSON.Object{String, Any}("messages" => Any[JSON.Object{String, Any}("role" => "user", "content" => "User message")])
    function rendered(effort)
        ctx = template_context(request; content_format = content_format(t))
        ctx["reasoning_effort"] = ctx["reasoning_strength"] = effort
        try
            return render(t, ctx)
        catch e
            e isa ChatTemplateError || rethrow()
            return nothing
        end
    end
    unknown = rendered("REASONING_EFFORT_UNKNOWN")
    renders = String[]
    levels = String[]
    rejected = String[]
    for level in EFFORT_CANDIDATES
        r = rendered(level)
        if isnothing(r)
            level == "none" || push!(rejected, level)
            continue
        end
        r == unknown && continue
        i = findfirst(==(r), renders)
        if isnothing(i)
            push!(renders, r)
            push!(levels, level)
        else
            levels[i] = level
        end
    end
    # A template that honors no level fails the probe for another reason: its failures say nothing about the levels.
    isempty(levels) && empty!(rejected)
    return (levels, rejected)
end
