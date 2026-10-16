# Text assembly for streamed generation: UTF-8 character boundaries, stop strings, and the
# helpers the reply parsers share.

"""
    utf8_complete_length(bytes::Vector{UInt8}) -> Int

Length of the longest prefix of `bytes` that does not end inside a UTF-8 sequence.
"""
function utf8_complete_length(bytes::Vector{UInt8})
    n = length(bytes)
    for back in 1:min(3, n)
        b = bytes[n - back + 1]
        0x80 <= b < 0xc0 && continue # continuation byte: the sequence's lead is further back
        need = b >= 0xf0 ? 4 : b >= 0xe0 ? 3 : b >= 0xc0 ? 2 : 1
        return need > back ? n - back : n
    end
    return n
end

"""
    TextDecoder()

Turns the bytes of successive tokens into text that ends at character boundaries: the
bytes of an unfinished trailing character wait in the decoder until the rest arrives.
Invalid bytes become U+FFFD.
"""
mutable struct TextDecoder
    pending::Vector{UInt8}
end
TextDecoder() = TextDecoder(UInt8[])

scrub(s::String) = isvalid(s) ? s : String(map(c -> isvalid(c) ? c : '�', collect(s)))

"""
    decode!(d::TextDecoder, bytes) -> String

Append `bytes` and return the text of all characters now complete.
"""
function decode!(d::TextDecoder, bytes::AbstractVector{UInt8})
    append!(d.pending, bytes)
    n = utf8_complete_length(d.pending)
    text = String(d.pending[1:n])
    deleteat!(d.pending, 1:n)
    return scrub(text)
end

"""
    flush!(d::TextDecoder) -> String

The bytes still waiting for the rest of their character, as text.
"""
function flush!(d::TextDecoder)
    text = scrub(String(d.pending))
    empty!(d.pending)
    return text
end

"""
    partial_suffix(s, delimiters) -> Int

Number of bytes in the longest suffix of `s` that is a proper prefix of one of the
`delimiters`: text that may turn into a delimiter with more input.
"""
function partial_suffix(s::AbstractString, delimiters)
    n = ncodeunits(s)
    best = 0
    for d in delimiters
        for k in min(ncodeunits(d) - 1, n):-1:(best + 1)
            if isvalid(s, n - k + 1) && all(j -> codeunit(s, n - k + j) == codeunit(d, j), 1:k)
                best = k
                break
            end
        end
    end
    return best
end

"""
    StopFilter(stops)

Releases generated text up to the first stop string and never any part of one: a suffix
that could still become a stop string is held back until the next text decides it.
"""
mutable struct StopFilter
    stops::Vector{String}
    held::String
    hit::Union{Nothing, String}
end
StopFilter(stops) = StopFilter(filter(!isempty, String.(stops)), "", nothing)

"""
    feed!(f::StopFilter, text) -> String

The text released by appending `text`. After a stop string appears, `f.hit` holds it and
nothing more is released.
"""
function feed!(f::StopFilter, text::AbstractString)
    isnothing(f.hit) || return ""
    s = f.held * text
    first_at, hit = typemax(Int), nothing
    for stop in f.stops
        r = findfirst(stop, s)
        if !isnothing(r) && first(r) < first_at
            first_at, hit = first(r), stop
        end
    end
    if !isnothing(hit)
        f.hit, f.held = hit, ""
        return slice(s, 1, first_at - 1)
    end
    keep = partial_suffix(s, f.stops)
    f.held = slice(s, ncodeunits(s) - keep + 1, ncodeunits(s))
    return slice(s, 1, ncodeunits(s) - keep)
end

"""
    finish!(f::StopFilter) -> String

The held text, once generation ended without completing a stop string.
"""
function finish!(f::StopFilter)
    text = f.held
    f.held = ""
    return text
end

# --- helpers for parsing replies --------------------------------------------------------

# Bytes `a` through `b` of `s` (empty when `b < a`).
slice(s::AbstractString, a::Integer, b::Integer) = String(codeunits(s)[a:b])

isspace_byte(b::UInt8) = b === UInt8(' ') || 0x09 <= b <= 0x0d

function skip_space(s::AbstractString, i::Integer)
    while i <= ncodeunits(s) && isspace_byte(codeunit(s, i))
        i += 1
    end
    return i
end

function startswith_at(s::AbstractString, prefix::AbstractString, i::Integer)
    i + ncodeunits(prefix) - 1 <= ncodeunits(s) || return false
    return all(j -> codeunit(s, i + j - 1) == codeunit(prefix, j), 1:ncodeunits(prefix))
end

# The text of `s` from byte `i` up to the first of `delimiters`, and where that delimiter
# is as `(pos, delimiter)`, or `nothing` when none occurs. With `partial`, a trailing
# piece that could still turn into a delimiter is left out.
function take_until(s::AbstractString, i::Integer, delimiters, partial::Bool)
    hit = nothing
    for d in delimiters
        r = findnext(d, s, i)
        if !isnothing(r) && (isnothing(hit) || first(r) < hit.pos)
            hit = (pos = first(r), delimiter = d)
        end
    end
    isnothing(hit) || return slice(s, i, hit.pos - 1), hit
    e = ncodeunits(s)
    partial && (e -= partial_suffix(slice(s, i, e), delimiters))
    return slice(s, i, e), nothing
end
