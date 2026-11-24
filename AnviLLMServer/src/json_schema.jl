# JSON schema to GBNF, following llama.cpp's converter (common/json-schema.cpp builds a typed
# tree from the schema, common/json-schema-to-grammar.cpp turns the tree into rules). The
# supported keywords, the rewriting of each into rules, the rule names and the errors are the
# same, so the grammar text for a schema is llama.cpp's.
#
# Keywords outside the supported subset are ignored, as llama.cpp ignores them; a schema it
# rejects (an unknown `type`, an external `$ref`, malformed bounds, nesting beyond 128
# levels, ...) is a `GrammarError`.

const SCHEMA_RECURSIVE_LIMIT = 128

abstract type SNode end
struct AnyNode <: SNode end
mutable struct RefNode <: SNode
    ref::String
    target::Union{Nothing, SNode}
end
struct AnyOfNode <: SNode
    children::Vector{SNode}
end
struct AllOfNode <: SNode
    children::Vector{SNode}
end
struct ConstNode <: SNode
    value::Any
end
struct EnumNode <: SNode
    values::Vector{Any}
end
struct NullNode <: SNode end
struct BoolNode <: SNode end
struct NumberNode <: SNode end
struct IntegerNode <: SNode
    minimum::Int64
    maximum::Int64
end
struct StringNode <: SNode
    pattern::String
    format::Symbol # :none, :uuid, :date, :time or :date_time
    min_length::Int
    max_length::Int # -1: unbounded
end
struct ArrayNode <: SNode
    items::SNode
    min_items::Int
    max_items::Int # -1: unbounded
end
struct TupleNode <: SNode
    items::Vector{SNode}
end
struct SProperty
    name::String
    schema::SNode
    required::Bool
end
struct ObjectNode <: SNode
    properties::Vector{SProperty}
    additional::Union{Nothing, SNode}
end

# --- the schema to a tree ------------------------------------------------------------------

mutable struct SchemaBuilder
    const root::Any
    const refs::Dict{String, Union{Nothing, SNode}}
    const pending::Vector{RefNode}
    depth::Int
end

schema_fail(path, msg) = throw(GrammarError("JSON schema error at $path: $msg"))

is_json_int(v) = v isa Integer && !(v isa Bool)
is_json_number(v) = v isa Real && !(v isa Bool)

function get_count(schema, key, path, default)
    haskey(schema, key) || return default
    v = schema[key]
    (is_json_int(v) && v >= 0) || schema_fail(path, "$key must be a non-negative integer")
    return Int(v)
end

# A fractional bound is rounded inwards, towards the integers it still admits.
function get_bound(schema, key, path, round_up)
    v = schema[key]
    is_json_int(v) && return Int64(v)
    is_json_number(v) || schema_fail(path, "$key must be a number")
    return Int64(round_up ? ceil(v) : floor(v))
end

function get_format(schema, path)
    haskey(schema, "format") || return :none
    f = schema["format"]
    f isa AbstractString || schema_fail(path, "format must be a string")
    f == "date" && return :date
    f == "time" && return :time
    f == "date-time" && return :date_time
    (f == "uuid" || (length(f) == 5 && startswith(f, "uuid") && '1' <= f[5] <= '5')) && return :uuid
    return :none
end

function resolve_ref(b::SchemaBuilder, ref, path)
    target = b.root
    tokens = split(ref[2:end], "/"; keepempty = true)
    for sel in tokens[2:end]
        if target isa AbstractDict && haskey(target, sel)
            target = target[sel]
        elseif target isa AbstractVector
            idx = tryparse(Int, sel)
            (isnothing(idx) || idx < 0 || idx >= length(target)) &&
                schema_fail(path, "cannot resolve \$ref $ref, $sel is out of range")
            target = target[idx + 1]
        else
            schema_fail(path, "cannot resolve \$ref $ref, $sel not found")
        end
    end
    return target
end

function build_ref(b::SchemaBuilder, value, path)
    value isa AbstractString || schema_fail(path, "\$ref must be a string")
    ref = String(value)
    startswith(ref, "#/") || schema_fail(path, "unsupported \$ref $ref, only references into the same document are supported")
    if !haskey(b.refs, ref)
        b.refs[ref] = nothing # a cycle back to this $ref stops here
        b.refs[ref] = build_node(b, resolve_ref(b, ref, path), ref)
    end
    node = RefNode(ref, nothing)
    push!(b.pending, node)
    return node
end

function build_alternatives(b::SchemaBuilder, alts, path)
    alts isa AbstractVector || schema_fail(path, "must be an array of schemas")
    isempty(alts) && schema_fail(path, "must not be empty")
    return SNode[build_node(b, alt, "$path/$(i - 1)") for (i, alt) in enumerate(alts)]
end

function build_object(b::SchemaBuilder, schema, path)
    required = Set{String}()
    if haskey(schema, "required") && schema["required"] isa AbstractVector
        for name in schema["required"]
            name isa AbstractString && push!(required, String(name))
        end
    end
    props = SProperty[]
    if haskey(schema, "properties")
        properties = schema["properties"]
        properties isa AbstractDict || schema_fail(path, "properties must be an object")
        for (name, prop) in properties
            push!(props, SProperty(String(name), build_node(b, prop, "$path/properties/$name"), String(name) in required))
        end
    end
    additional = nothing
    if haskey(schema, "additionalProperties")
        a = schema["additionalProperties"]
        if a isa Bool
            a && (additional = AnyNode())
        elseif a isa AbstractDict
            additional = build_node(b, a, "$path/additionalProperties")
        else
            schema_fail(path, "additionalProperties must be a boolean or a schema")
        end
    elseif !haskey(schema, "properties")
        additional = AnyNode() # {"type": "object"} on its own accepts any object
    end
    return ObjectNode(props, additional)
end

function build_array(b::SchemaBuilder, schema, path)
    items = AnyNode()
    if haskey(schema, "items") || haskey(schema, "prefixItems")
        # "items" wins when both are present
        key = haskey(schema, "items") ? "items" : "prefixItems"
        v = schema[key]
        if v isa AbstractVector
            return TupleNode(SNode[build_node(b, item, "$path/$key/$(i - 1)") for (i, item) in enumerate(v)])
        end
        items = build_node(b, v, "$path/$key")
    end
    return ArrayNode(items, get_count(schema, "minItems", path, 0), get_count(schema, "maxItems", path, -1))
end

function build_string(schema, path)
    pattern = ""
    if haskey(schema, "pattern")
        schema["pattern"] isa AbstractString || schema_fail(path, "pattern must be a string")
        pattern = String(schema["pattern"])
    end
    return StringNode(pattern, get_format(schema, path), get_count(schema, "minLength", path, 0), get_count(schema, "maxLength", path, -1))
end

function build_integer(schema, path)
    lo, hi = typemin(Int64), typemax(Int64)
    if haskey(schema, "minimum")
        lo = get_bound(schema, "minimum", path, true)
    elseif haskey(schema, "exclusiveMinimum")
        lo = get_bound(schema, "exclusiveMinimum", path, false) + 1
    end
    if haskey(schema, "maximum")
        hi = get_bound(schema, "maximum", path, false)
    elseif haskey(schema, "exclusiveMaximum")
        hi = get_bound(schema, "exclusiveMaximum", path, true) - 1
    end
    return IntegerNode(lo, hi)
end

function build_node(b::SchemaBuilder, schema, path)
    b.depth += 1
    try
        b.depth > SCHEMA_RECURSIVE_LIMIT && throw(GrammarError("JSON schema is nested more than $SCHEMA_RECURSIVE_LIMIT levels deep"))
        return build_node_impl(b, schema, path)
    finally
        b.depth -= 1
    end
end

function build_node_impl(b::SchemaBuilder, schema, path)
    schema isa AbstractDict || schema_fail(path, "schema must be an object")
    haskey(schema, "\$ref") && return build_ref(b, schema["\$ref"], path)
    if haskey(schema, "oneOf") || haskey(schema, "anyOf")
        key = haskey(schema, "oneOf") ? "oneOf" : "anyOf"
        return AnyOfNode(build_alternatives(b, schema[key], "$path/$key"))
    end
    type = get(schema, "type", nothing)
    if type isa AbstractVector
        isempty(type) && schema_fail(path, "type must not be empty")
        children = SNode[]
        for (i, t) in enumerate(type)
            alt = Dict{String, Any}(k => v for (k, v) in schema)
            alt["type"] = t
            push!(children, build_node(b, alt, "$path/type/$(i - 1)"))
        end
        return AnyOfNode(children)
    end
    haskey(schema, "const") && return ConstNode(schema["const"])
    if haskey(schema, "enum")
        values = schema["enum"]
        (values isa AbstractVector && !isempty(values)) || schema_fail(path, "enum must be a non-empty array")
        return EnumNode(Any[v for v in values])
    end
    (isnothing(type) || type isa AbstractString) || schema_fail(path, "type must be a string or an array of strings")
    type_name = isnothing(type) ? "" : String(type)
    has_properties = haskey(schema, "properties") || (haskey(schema, "additionalProperties") && schema["additionalProperties"] != true)
    if isempty(type_name)
        # Without a type the structural keywords decide.
        has_properties && return build_object(b, schema, path)
        haskey(schema, "allOf") && return AllOfNode(build_alternatives(b, schema["allOf"], "$path/allOf"))
        (haskey(schema, "items") || haskey(schema, "prefixItems")) && return build_array(b, schema, path)
        if haskey(schema, "pattern") || haskey(schema, "minLength") || haskey(schema, "maxLength") || get_format(schema, path) != :none
            return build_string(schema, path)
        end
        return AnyNode()
    end
    if type_name == "object"
        !has_properties && haskey(schema, "allOf") && return AllOfNode(build_alternatives(b, schema["allOf"], "$path/allOf"))
        return build_object(b, schema, path)
    elseif type_name == "string"
        haskey(schema, "allOf") && return AllOfNode(build_alternatives(b, schema["allOf"], "$path/allOf"))
        return build_string(schema, path)
    elseif type_name == "array"
        return build_array(b, schema, path)
    elseif type_name == "integer"
        return build_integer(schema, path)
    elseif type_name == "number"
        return NumberNode()
    elseif type_name == "boolean"
        return BoolNode()
    elseif type_name == "null"
        return NullNode()
    end
    return schema_fail(path, "unrecognized type $type_name")
end

# The tree of `schema` (parsed JSON) with its `$ref` targets resolved.
function build_schema(schema)
    b = SchemaBuilder(schema, Dict{String, Union{Nothing, SNode}}(), RefNode[], 0)
    root = build_node(b, schema, "#")
    for node in b.pending
        node.target = b.refs[node.ref]
    end
    return root
end

# --- the tree to rules ----------------------------------------------------------------------

const INT_MAX = Int(typemax(Int32))

function build_repetition(item_rule, min_items, max_items, separator_rule = "")
    has_max = max_items != INT_MAX
    iszero(max_items) && return ""
    iszero(min_items) && max_items == 1 && return item_rule * "?"
    if isempty(separator_rule)
        min_items == 1 && !has_max && return item_rule * "+"
        iszero(min_items) && !has_max && return item_rule * "*"
        return string(item_rule, '{', min_items, ',', has_max ? string(max_items) : "", '}')
    end
    result = item_rule * " " * build_repetition(
        "(" * separator_rule * " " * item_rule * ")", iszero(min_items) ? 0 : min_items - 1, has_max ? max_items - 1 : max_items,
    )
    iszero(min_items) && (result = "(" * result * ")?")
    return result
end

function build_min_max_int!(out::IO, min_value::Int64, max_value::Int64, decimals_left::Int = 16, top_level::Bool = true)
    has_min = min_value != typemin(Int64)
    has_max = max_value != typemax(Int64)
    digit_range(from::Char, to::Char) = print(out, '[', from == to ? string(from) : string(from, '-', to), ']')
    function more_digits(min_digits, max_digits)
        print(out, "[0-9]")
        min_digits == max_digits && min_digits == 1 && return nothing
        print(out, '{', min_digits)
        if max_digits != min_digits
            print(out, ',')
            max_digits != INT_MAX && print(out, max_digits)
        end
        print(out, '}')
        return nothing
    end
    function uniform_range(from::String, to::String)
        i = 0
        while i < length(from) && i < length(to) && from[i + 1] == to[i + 1]
            i += 1
        end
        i > 0 && print(out, '"', from[1:i], '"')
        if i < length(from) && i < length(to)
            i > 0 && print(out, ' ')
            sub_len = length(from) - i - 1
            if sub_len > 0
                from_sub, to_sub = from[(i + 2):end], to[(i + 2):end]
                sub_zeros, sub_nines = "0"^sub_len, "9"^sub_len
                to_reached = false
                print(out, '(')
                if from_sub == sub_zeros
                    digit_range(from[i + 1], to[i + 1] - 1)
                    print(out, ' ')
                    more_digits(sub_len, sub_len)
                else
                    print(out, '[', from[i + 1], "] (")
                    uniform_range(from_sub, sub_nines)
                    print(out, ')')
                    if from[i + 1] < to[i + 1] - 1
                        print(out, " | ")
                        if to_sub == sub_nines
                            digit_range(from[i + 1] + 1, to[i + 1])
                            to_reached = true
                        else
                            digit_range(from[i + 1] + 1, to[i + 1] - 1)
                        end
                        print(out, ' ')
                        more_digits(sub_len, sub_len)
                    end
                end
                if !to_reached
                    print(out, " | ")
                    digit_range(to[i + 1], to[i + 1])
                    print(out, ' ')
                    uniform_range(sub_zeros, to_sub)
                end
                print(out, ')')
            else
                print(out, '[', from[i + 1], '-', to[i + 1], ']')
            end
        end
        return nothing
    end

    if has_min && has_max
        if min_value < 0 && max_value < 0
            print(out, "\"-\" (")
            build_min_max_int!(out, -max_value, -min_value, decimals_left, true)
            print(out, ')')
            return nothing
        end
        if min_value < 0
            print(out, "\"-\" (")
            build_min_max_int!(out, Int64(0), -min_value, decimals_left, true)
            print(out, ") | ")
            min_value = 0
        end
        min_s, max_s = string(min_value), string(max_value)
        for digits in length(min_s):(length(max_s) - 1)
            uniform_range(min_s, "9"^digits)
            min_s = "1" * "0"^digits
            print(out, " | ")
        end
        uniform_range(min_s, max_s)
        return nothing
    end

    less_decimals = max(decimals_left - 1, 1)
    if has_min
        if min_value < 0
            print(out, "\"-\" (")
            build_min_max_int!(out, typemin(Int64), -min_value, decimals_left, false)
            print(out, ") | [0] | [1-9] ")
            more_digits(0, decimals_left - 1)
        elseif iszero(min_value)
            if top_level
                print(out, "[0] | [1-9] ")
                more_digits(0, less_decimals)
            else
                more_digits(1, decimals_left)
            end
        elseif min_value <= 9
            c = Char(Int('0') + min_value)
            range_start = top_level ? '1' : '0'
            if c > range_start
                digit_range(range_start, c - 1)
                print(out, ' ')
                more_digits(1, less_decimals)
                print(out, " | ")
            end
            digit_range(c, '9')
            print(out, ' ')
            more_digits(0, less_decimals)
        else
            min_s = string(min_value)
            len = length(min_s)
            c = min_s[1]
            if c > '1'
                digit_range(top_level ? '1' : '0', c - 1)
                print(out, ' ')
                more_digits(len, less_decimals)
                print(out, " | ")
            end
            digit_range(c, c)
            print(out, " (")
            build_min_max_int!(out, parse(Int64, min_s[2:end]), typemax(Int64), less_decimals, false)
            print(out, ')')
            if c < '9'
                print(out, " | ")
                digit_range(c + 1, '9')
                print(out, ' ')
                more_digits(len - 1, less_decimals)
            end
        end
        return nothing
    end

    if has_max
        if max_value >= 0
            if top_level
                print(out, "\"-\" [1-9] ")
                more_digits(0, less_decimals)
                print(out, " | ")
            end
            build_min_max_int!(out, Int64(0), max_value, decimals_left, true)
        else
            print(out, "\"-\" (")
            build_min_max_int!(out, -max_value, typemax(Int64), decimals_left, false)
            print(out, ')')
        end
        return nothing
    end
    throw(GrammarError("At least one of min_value or max_value must be set"))
end

const SPACE_RULE = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}"

const PRIMITIVE_RULES = Dict{String, Tuple{String, Vector{String}}}(
    "boolean" => ("(\"true\" | \"false\")", []),
    "decimal-part" => ("[0-9]{1,16}", []),
    "integral-part" => ("[0] | [1-9] [0-9]{0,15}", []),
    "number" => ("(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?", ["integral-part", "decimal-part"]),
    "integer" => ("(\"-\"? integral-part)", ["integral-part"]),
    "value" => ("object | array | string | number | boolean | null", ["object", "array", "string", "number", "boolean", "null"]),
    "object" => ("\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"", ["string", "value"]),
    "array" => ("\"[\" space ( value (\",\" space value)* )? space \"]\"", ["value"]),
    "uuid" => ("\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"", []),
    "char" => ("[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", []),
    "string" => ("\"\\\"\" char* \"\\\"\"", ["char"]),
    "null" => ("\"null\"", []),
)

const STRING_FORMAT_RULES = Dict{String, Tuple{String, Vector{String}}}(
    "date" => ("[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", []),
    "time" => ("([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", []),
    "date-time" => ("date \"T\" time", ["date", "time"]),
    "date-string" => ("\"\\\"\" date \"\\\"\"", ["date"]),
    "time-string" => ("\"\\\"\" time \"\\\"\"", ["time"]),
    "date-time-string" => ("\"\\\"\" date-time \"\\\"\"", ["date-time"]),
)

is_reserved_name(name) = name == "root" || haskey(PRIMITIVE_RULES, name) || haskey(STRING_FORMAT_RULES, name)

function format_literal(literal::AbstractString)
    out = IOBuffer()
    print(out, '"')
    for c in literal
        c == '\r' ? print(out, "\\r") : c == '\n' ? print(out, "\\n") : c == '"' ? print(out, "\\\"") : c == '\\' ? print(out, "\\\\") : print(out, c)
    end
    print(out, '"')
    return String(take!(out))
end

# A rule name made of letters, digits and dashes: runs of any other character become one dash.
function format_rule_name(name::AbstractString)
    out = IOBuffer()
    in_invalid = false
    for c in name
        if ('a' <= c <= 'z') || ('A' <= c <= 'Z') || ('0' <= c <= '9') || c == '-'
            print(out, c)
            in_invalid = false
        elseif !in_invalid
            print(out, '-')
            in_invalid = true
        end
    end
    return String(take!(out))
end

# The length of the GBNF escape at byte `pos` (1-based) of `pattern`, or 0 when it is not one.
function gbnf_escape_length(pattern::Vector{UInt8}, pos)
    (pos + 1 > length(pattern) || pattern[pos] != UInt8('\\')) && return 0
    e = pattern[pos + 1]
    n_hex = 0
    if e == UInt8('x')
        n_hex = 2
    elseif e == UInt8('u')
        n_hex = 4
    elseif e == UInt8('U')
        n_hex = 8
    elseif e in (UInt8('t'), UInt8('r'), UInt8('n'), UInt8('\\'), UInt8('"'), UInt8('['), UInt8(']'), UInt8('-'))
        return 2
    else
        return 0
    end
    pos + 1 + n_hex > length(pattern) && return 0
    for k in (pos + 2):(pos + 1 + n_hex)
        h = pattern[k]
        (UInt8('0') <= h <= UInt8('9') || UInt8('a') <= h <= UInt8('f') || UInt8('A') <= h <= UInt8('F')) || return 0
    end
    return 2 + n_hex
end

struct UnsupportedPattern <: Exception
    msg::String
end
struct InvalidPattern <: Exception
    msg::String
end

mutable struct SchemaConverter
    const dotall::Bool
    rules::Dict{String, String}
    const refs_being_resolved::Set{String}
    const errors::Vector{String}
    const warnings::Vector{String}
    depth::Int
end

SchemaConverter(dotall::Bool = false) =
    SchemaConverter(dotall, Dict{String, String}("space" => SPACE_RULE), Set{String}(), String[], String[], 0)

function add_rule!(c::SchemaConverter, name, rule)
    esc = format_rule_name(name)
    if !haskey(c.rules, esc) || c.rules[esc] == rule
        c.rules[esc] = rule
        return esc
    end
    i = 0
    while haskey(c.rules, esc * string(i)) && c.rules[esc * string(i)] != rule
        i += 1
    end
    key = esc * string(i)
    c.rules[key] = rule
    return key
end

function add_primitive!(c::SchemaConverter, name, (content, deps))
    n = add_rule!(c, name, content)
    for dep in deps
        entry = get(PRIMITIVE_RULES, dep, nothing)
        entry = isnothing(entry) ? get(STRING_FORMAT_RULES, dep, nothing) : entry
        if isnothing(entry)
            push!(c.errors, "Rule $dep not known")
            continue
        end
        haskey(c.rules, dep) || add_primitive!(c, dep, entry)
    end
    return n
end

primitive!(c, name) = add_primitive!(c, name, PRIMITIVE_RULES[name])

function visit_pattern!(c::SchemaConverter, pattern, name)
    snapshot = copy(c.rules)
    try
        return pattern_to_rule!(c, pattern, name)
    catch err
        if err isa UnsupportedPattern
            c.rules = snapshot
            push!(c.warnings, "pattern $pattern is not supported ($(err.msg)), accepting any string")
            return add_rule!(c, name, primitive!(c, "string"))
        elseif err isa InvalidPattern
            c.rules = snapshot
            push!(c.errors, "Invalid pattern $pattern: $(err.msg)")
            return ""
        end
        rethrow()
    end
end

const NON_LITERAL = Set(UInt8.(collect("|.()[]{}*+?^\$")))
const ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS = Set(UInt8.(collect("^\$.[]()|{}*+?")))

bytes_string(v) = String(copy(v))

function pattern_to_rule!(c::SchemaConverter, pattern::String, name)
    (length(pattern) < 2 || pattern[1] != '^' || pattern[end] != '\$') && throw(UnsupportedPattern("not anchored with '^' and '\$'"))
    sub = collect(codeunits(pattern))[2:(end - 1)]
    sub_rule_ids = Dict{String, String}()
    n = length(sub)
    i = 1 # 1-based position in `sub`
    paren_depth = 0
    to_rule((s, is_literal)) = is_literal ? "\"" * s * "\"" : s

    function transform()
        seq = Tuple{String, Bool}[]
        function get_dot()
            rule = c.dotall ? "[\\U00000000-\\U0010FFFF]" : "[^\\x0A\\x0D]"
            return add_rule!(c, "dot", rule)
        end
        function join_seq()
            ret = Tuple{String, Bool}[]
            literal = ""
            for item in seq
                if item[2]
                    literal *= item[1]
                else
                    isempty(literal) || (push!(ret, (literal, true)); literal = "")
                    push!(ret, item)
                end
            end
            isempty(literal) || push!(ret, (literal, true))
            return (join(map(to_rule, ret), " "), false)
        end
        while i <= n
            ch = sub[i]
            if ch == UInt8('.')
                push!(seq, (get_dot(), false))
                i += 1
            elseif ch == UInt8('(')
                i += 1
                if i <= n && sub[i] == UInt8('?')
                    if i + 1 <= n && sub[i + 1] == UInt8(':')
                        i += 2
                    else
                        throw(UnsupportedPattern("unsupported group syntax"))
                    end
                end
                paren_depth += 1
                paren_depth > SCHEMA_RECURSIVE_LIMIT && throw(UnsupportedPattern("pattern nesting too deep"))
                push!(seq, ("(" * to_rule(transform()) * ")", false))
            elseif ch == UInt8(')')
                i += 1
                iszero(paren_depth) && throw(InvalidPattern("unbalanced parentheses"))
                paren_depth -= 1
                return join_seq()
            elseif ch == UInt8('^') || ch == UInt8('\$')
                throw(UnsupportedPattern("anchor inside the pattern"))
            elseif ch == UInt8('[')
                sq = UInt8[ch]
                i += 1
                while i <= n && sub[i] != UInt8(']')
                    if sub[i] == UInt8('\\')
                        el = gbnf_escape_length(sub, i)
                        iszero(el) && throw(UnsupportedPattern("unsupported escape in character class: " * bytes_string(sub[i:min(i + 1, n)])))
                        append!(sq, sub[i:(i + el - 1)])
                        i += el
                    else
                        push!(sq, sub[i])
                        i += 1
                    end
                end
                i > n && throw(InvalidPattern("unterminated character class"))
                push!(sq, UInt8(']'))
                i += 1
                push!(seq, (bytes_string(sq), false))
            elseif ch == UInt8('|')
                push!(seq, ("|", false))
                i += 1
            elseif ch == UInt8('*') || ch == UInt8('+') || ch == UInt8('?')
                isempty(seq) && throw(InvalidPattern("nothing to repeat"))
                seq[end] = (to_rule(seq[end]) * Char(ch), false)
                i += 1
            elseif ch == UInt8('{')
                cb = UInt8[ch]
                i += 1
                while i <= n && sub[i] != UInt8('}')
                    push!(cb, sub[i])
                    i += 1
                end
                i > n && throw(UnsupportedPattern("unterminated curly brackets"))
                push!(cb, UInt8('}'))
                i += 1
                nums = split(bytes_string(cb[2:(end - 1)]), ","; keepempty = true)
                (length(nums) == 1 || length(nums) == 2) || throw(UnsupportedPattern("wrong number of values in curly brackets"))
                min_times, max_times = 0, INT_MAX
                parse_count(s) = (v = tryparse(Int, strip(s)); isnothing(v) ? throw(UnsupportedPattern("invalid number in curly brackets")) : v)
                if length(nums) == 1
                    min_times = max_times = parse_count(nums[1])
                else
                    isempty(nums[1]) || (min_times = parse_count(nums[1]))
                    isempty(nums[2]) || (max_times = parse_count(nums[2]))
                end
                isempty(seq) && throw(InvalidPattern("nothing to repeat"))
                s, is_lit = seq[end]
                if !is_lit
                    sub_id = get(sub_rule_ids, s, "")
                    if isempty(sub_id)
                        sub_id = add_rule!(c, name * "-" * string(length(sub_rule_ids) + 1), s)
                        sub_rule_ids[s] = sub_id
                    end
                    s = sub_id
                end
                seq[end] = (build_repetition(is_lit ? "\"" * s * "\"" : s, min_times, max_times, ""), false)
            else
                literal = UInt8[]
                is_non_literal(b) = b in NON_LITERAL
                while i <= n
                    if sub[i] == UInt8('\\')
                        i == n && throw(InvalidPattern("trailing backslash"))
                        nxt = sub[i + 1]
                        if nxt in ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS
                            i += 1
                            push!(literal, sub[i])
                            i += 1
                        else
                            el = gbnf_escape_length(sub, i)
                            iszero(el) && throw(UnsupportedPattern("unsupported escape: " * bytes_string(sub[i:(i + 1)])))
                            append!(literal, sub[i:(i + el - 1)])
                            i += el
                        end
                    elseif sub[i] == UInt8('"')
                        append!(literal, codeunits("\\\""))
                        i += 1
                    elseif !is_non_literal(sub[i]) && (i == n || isempty(literal) || sub[i + 1] == UInt8('.') || !is_non_literal(sub[i + 1]))
                        push!(literal, sub[i])
                        i += 1
                    else
                        break
                    end
                end
                isempty(literal) && throw(UnsupportedPattern("unsupported character: " * Char(ch)))
                push!(seq, (bytes_string(literal), true))
            end
        end
        return join_seq()
    end

    rule = to_rule(transform())
    paren_depth > 0 && throw(InvalidPattern("unbalanced parentheses"))
    return add_rule!(c, name, "\"\\\"\" (" * rule * ") \"\\\"\"")
end

# A rule matching a JSON string that is none of `strings`.
function not_strings!(c::SchemaConverter, strings::Vector{String})
    # A trie over code points: node => (children by code point, whether a string ends here).
    children = [Dict{UInt32, Int}()]
    terminal = [false]
    for s in strings
        cur = 1
        for ch in s
            cp = UInt32(ch)
            nxt = get(children[cur], cp, 0)
            if iszero(nxt)
                push!(children, Dict{UInt32, Int}())
                push!(terminal, false)
                nxt = length(children)
                children[cur][cp] = nxt
            end
            cur = nxt
        end
        terminal[cur] = true
    end
    char_rule = primitive!(c, "char")
    out = IOBuffer()
    print(out, "[\"] ( ")
    function visit(idx, depth)
        depth >= SCHEMA_RECURSIVE_LIMIT &&
            throw(GrammarError("JSON schema property name is longer than $SCHEMA_RECURSIVE_LIMIT chars"))
        rejects = ""
        first = true
        for cp in sort!(collect(keys(children[idx])))
            child = children[idx][cp]
            ch = string(Char(cp))
            rejects *= ch
            first ? (first = false) : print(out, " | ")
            print(out, '[', ch, ']')
            if isempty(children[child])
                print(out, ' ', char_rule, '+')
            else
                print(out, " (")
                visit(child, depth + 1)
                print(out, ')')
            end
        end
        isempty(children[idx]) || print(out, " | [^\"", rejects, "] ", char_rule, '*')
        return nothing
    end
    visit(1, 0)
    print(out, " )")
    terminal[1] || print(out, '?')
    print(out, " [\"]")
    return String(take!(out))
end

function resolve_ref!(c::SchemaConverter, node::RefNode)
    i = findfirst('#', node.ref)
    fragment = isnothing(i) ? node.ref : node.ref[(i + 1):end]
    ref_name = "ref" * format_rule_name(fragment)
    if !haskey(c.rules, ref_name) && !(node.ref in c.refs_being_resolved)
        if isnothing(node.target)
            push!(c.errors, "Unresolved \$ref " * node.ref)
            return ""
        end
        push!(c.refs_being_resolved, node.ref)
        ref_name = visit!(c, node.target, ref_name)
        delete!(c.refs_being_resolved, node.ref)
    end
    return ref_name
end

function build_object_rule!(c::SchemaConverter, properties::Vector{Tuple{String, SNode}}, required::Set{String}, name, additional)
    required_props, optional_props, prop_names = String[], String[], String[]
    kv_rule_names = Dict{String, String}()
    dash = isempty(name) ? "" : "-"
    for (prop_name, prop_schema) in properties
        prop_rule_name = visit!(c, prop_schema, name * dash * prop_name)
        kv_rule_names[prop_name] = add_rule!(c, name * dash * prop_name * "-kv", format_literal(JSON.json(prop_name)) * " space \":\" space " * prop_rule_name)
        push!(prop_name in required ? required_props : optional_props, prop_name)
        push!(prop_names, prop_name)
    end
    if !isnothing(additional)
        sub_name = name * dash * "additional"
        value_rule = additional isa AnyNode ? primitive!(c, "value") : visit!(c, additional, sub_name * "-value")
        key_rule = isempty(prop_names) ? primitive!(c, "string") : add_rule!(c, sub_name * "-k", not_strings!(c, prop_names))
        kv_rule_names["*"] = add_rule!(c, sub_name * "-kv", key_rule * " \":\" space " * value_rule)
        push!(optional_props, "*")
    end
    isempty(required_props) && isempty(optional_props) && return "\"{\" space \"}\""
    rule = "\"{\" space "
    for (i, p) in enumerate(required_props)
        i > 1 && (rule *= " \",\" space ")
        rule *= kv_rule_names[p]
    end
    if !isempty(optional_props)
        rule *= " ("
        isempty(required_props) || (rule *= " \",\" space ( ")
        function recursive_refs(ks, first_is_optional)
            isempty(ks) && return ""
            k = ks[1]
            kv = kv_rule_names[k]
            comma_ref = "( \",\" space " * kv * " )"
            res = first_is_optional ? comma_ref * (k == "*" ? "*" : "?") : kv * (k == "*" ? " " * comma_ref * "*" : "")
            if length(ks) > 1
                res *= " " * add_rule!(c, name * dash * k * "-rest", recursive_refs(ks[2:end], true))
            end
            return res
        end
        for i in eachindex(optional_props)
            i > 1 && (rule *= " | ")
            rule *= recursive_refs(optional_props[i:end], false)
        end
        isempty(required_props) || (rule *= " )")
        rule *= " )?"
    end
    return rule * " space \"}\""
end

constant_rule(value) = format_literal(JSON.json(value))

function visit_all_of!(c::SchemaConverter, schema::AllOfNode, name, rule_name)
    required = Set{String}()
    properties = Tuple{String, SNode}[]
    enum_values = Dict{String, Int}()
    leaves = SNode[]
    function add_component(comp, is_required, depth)
        depth >= SCHEMA_RECURSIVE_LIMIT && throw(GrammarError("JSON schema is nested more than $SCHEMA_RECURSIVE_LIMIT levels deep"))
        if comp isa RefNode
            isnothing(comp.target) || add_component(comp.target, is_required, depth + 1)
        elseif comp isa ObjectNode
            for prop in comp.properties
                push!(properties, (prop.name, prop.schema))
                is_required && push!(required, prop.name)
            end
        elseif comp isa EnumNode
            for v in comp.values
                k = constant_rule(v)
                enum_values[k] = get(enum_values, k, 0) + 1
            end
        elseif is_required && !(comp isa AnyNode)
            push!(leaves, comp)
        end
        return nothing
    end
    for child in schema.children
        if child isa AnyOfNode
            for alt in child.children
                add_component(alt, false, 0)
            end
        else
            add_component(child, true, 0)
        end
    end
    if !isempty(enum_values)
        intersection = [k for k in sort!(collect(keys(enum_values))) if enum_values[k] == length(schema.children)]
        isempty(intersection) || return add_rule!(c, rule_name, "(" * join(intersection, " | ") * ")")
    end
    if isempty(properties) && !isempty(leaves)
        length(leaves) == 1 && return visit!(c, leaves[1], name)
        if all(l -> l isa IntegerNode || l isa NumberNode, leaves)
            ints = [l for l in leaves if l isa IntegerNode]
            lo = isempty(ints) ? typemin(Int64) : maximum(l -> l.minimum, ints)
            hi = isempty(ints) ? typemax(Int64) : minimum(l -> l.maximum, ints)
            lo > hi && throw(GrammarError("allOf has an empty numeric range"))
            return isempty(ints) ? visit!(c, leaves[1], name) : visit!(c, IntegerNode(lo, hi), name)
        end
    end
    return add_rule!(c, rule_name, build_object_rule!(c, properties, required, name, nothing))
end

function visit!(c::SchemaConverter, schema::SNode, name::AbstractString)
    c.depth += 1
    try
        c.depth > SCHEMA_RECURSIVE_LIMIT && throw(GrammarError("JSON schema is nested more than $SCHEMA_RECURSIVE_LIMIT levels deep"))
        rule_name = is_reserved_name(name) ? name * "-" : isempty(name) ? "root" : String(name)
        sub_name = name * (isempty(name) ? "" : "-")
        return visit_node!(c, schema, String(name), rule_name, sub_name)
    finally
        c.depth -= 1
    end
end

visit_node!(c, s::RefNode, name, rule_name, sub_name) = add_rule!(c, rule_name, resolve_ref!(c, s))
function visit_node!(c, s::AnyOfNode, name, rule_name, sub_name)
    rules = [visit!(c, alt, name * (isempty(name) ? "alternative-" : "-") * string(i - 1)) for (i, alt) in enumerate(s.children)]
    return add_rule!(c, rule_name, join(rules, " | "))
end
visit_node!(c, s::AllOfNode, name, rule_name, sub_name) = visit_all_of!(c, s, name, rule_name)
visit_node!(c, s::ConstNode, name, rule_name, sub_name) = add_rule!(c, rule_name, constant_rule(s.value))
visit_node!(c, s::EnumNode, name, rule_name, sub_name) = add_rule!(c, rule_name, "(" * join(constant_rule.(s.values), " | ") * ")")
function visit_node!(c, s::ObjectNode, name, rule_name, sub_name)
    if isempty(s.properties) && s.additional isa AnyNode
        return add_rule!(c, rule_name, primitive!(c, "object"))
    end
    props = Tuple{String, SNode}[(p.name, p.schema) for p in s.properties]
    required = Set{String}(p.name for p in s.properties if p.required)
    return add_rule!(c, rule_name, build_object_rule!(c, props, required, name, s.additional))
end
function visit_node!(c, s::TupleNode, name, rule_name, sub_name)
    rule = "\"[\" space "
    for (i, item) in enumerate(s.items)
        i > 1 && (rule *= " \",\" space ")
        rule *= visit!(c, item, sub_name * "tuple-" * string(i - 1))
    end
    return add_rule!(c, rule_name, rule * " space \"]\"")
end
function visit_node!(c, s::ArrayNode, name, rule_name, sub_name)
    if s.items isa AnyNode && iszero(s.min_items) && s.max_items < 0
        return add_primitive!(c, rule_name == "root" ? "root" : "array", PRIMITIVE_RULES["array"])
    end
    item_rule = visit!(c, s.items, sub_name * "item")
    max_items = s.max_items < 0 ? INT_MAX : s.max_items
    return add_rule!(c, rule_name, "\"[\" space " * build_repetition(item_rule, s.min_items, max_items, "\",\" space") * " space \"]\"")
end
function visit_node!(c, s::StringNode, name, rule_name, sub_name)
    isempty(s.pattern) || return visit_pattern!(c, s.pattern, rule_name)
    s.format == :uuid && return add_primitive!(c, rule_name == "root" ? "root" : "uuid", PRIMITIVE_RULES["uuid"])
    if s.format != :none
        prim = (s.format == :date ? "date" : s.format == :time ? "time" : "date-time") * "-string"
        return add_rule!(c, rule_name, add_primitive!(c, prim, STRING_FORMAT_RULES[prim]))
    end
    if s.min_length > 0 || s.max_length >= 0
        char_rule = primitive!(c, "char")
        max_len = s.max_length < 0 ? INT_MAX : s.max_length
        return add_rule!(c, rule_name, "\"\\\"\" " * build_repetition(char_rule, s.min_length, max_len) * " \"\\\"\"")
    end
    return add_primitive!(c, rule_name == "root" ? "root" : "string", PRIMITIVE_RULES["string"])
end
function visit_node!(c, s::IntegerNode, name, rule_name, sub_name)
    if s.minimum == typemin(Int64) && s.maximum == typemax(Int64)
        return add_primitive!(c, rule_name == "root" ? "root" : "integer", PRIMITIVE_RULES["integer"])
    end
    out = IOBuffer()
    print(out, '(')
    build_min_max_int!(out, s.minimum, s.maximum)
    print(out, ')')
    return add_rule!(c, rule_name, String(take!(out)))
end
visit_node!(c, s::NumberNode, name, rule_name, sub_name) = add_primitive!(c, rule_name == "root" ? "root" : "number", PRIMITIVE_RULES["number"])
visit_node!(c, s::BoolNode, name, rule_name, sub_name) = add_primitive!(c, rule_name == "root" ? "root" : "boolean", PRIMITIVE_RULES["boolean"])
visit_node!(c, s::NullNode, name, rule_name, sub_name) = add_primitive!(c, rule_name == "root" ? "root" : "null", PRIMITIVE_RULES["null"])
visit_node!(c, s::AnyNode, name, rule_name, sub_name) = add_rule!(c, rule_name, primitive!(c, "value"))

function check_errors(c::SchemaConverter)
    isempty(c.errors) || throw(GrammarError("JSON schema conversion failed:\n" * join(c.errors, "\n")))
    isempty(c.warnings) || @warn "JSON schema conversion was incomplete: $(join(c.warnings, "; "))"
    return nothing
end

format_grammar(c::SchemaConverter) = join((string(k, " ::= ", c.rules[k], '\n') for k in sort!(collect(keys(c.rules)))))

"""
    json_schema_to_gbnf(schema) -> String

The GBNF grammar, as llama.cpp's `json_schema_to_grammar` writes it, for the parsed JSON
`schema`. Throws [`GrammarError`](@ref) for a schema it cannot convert.
"""
function json_schema_to_gbnf(schema)
    root = try
        build_schema(schema)
    catch err
        err isa GrammarError && throw(GrammarError("JSON schema conversion failed:\n" * err.message))
        rethrow()
    end
    c = SchemaConverter(false)
    visit!(c, root, "")
    check_errors(c)
    return format_grammar(c)
end
