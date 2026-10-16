# Prompt chunks: `prefill!` runs up to `chunk` positions through the model at once, with
# matrix products (`matmul!`) and chunk attention (`chunk_attention!`) in place of the
# per-position matvecs and attention, and leaves the sequence state as a run of `forward!`
# over the same tokens would: every position's keys and values in the caches and the last
# position's logits in `st.logits`.
#
# Each block with a chunk path has `chunk_rows` (the rows its first operations write per
# token into `y`), `chunk_weights` (every weight the chunk path multiplies), `chunk_head!` (its
# first operations on the first normalized copy) and `chunk_middle!` (like `middle!`,
# returning the last product's input).

"""
    PrefillBuffers

A state's buffers for chunks of up to `chunk` positions: the residual stream `x`, its
normalized copies `h` and a block's output `o` (`chunk` columns of `n` values each), the
blocks' first outputs `y` and attention outputs `att`, the packed activations of
`matmul!` (`packed`), and the chunk's token ids and positions on the device.
"""
struct PrefillBuffers{V, P, I}
    x::V
    h::V
    o::V
    y::V
    att::V
    packed::P
    rows::I
    pos::I
    chunk::Int
    parts::Int
end

free_arrays!(p::PrefillBuffers) = foreach(free_arrays!, (p.x, p.h, p.o, p.y, p.att, p.packed, p.rows, p.pos))

chunk_rows(b) = throw(ArgumentError(lazy"prompt chunks are not implemented for $(nameof(typeof(b))) blocks"))
chunk_att(b) = 0

chunk_rows(a::Attention) = projection_rows(spec(a))
chunk_att(a::Attention) = spec(a).hd * spec(a).nh
chunk_weights(a::Attention) = (a.proj..., a.wo)

chunk_rows(g::GLU) = 2 * g.gate.M
chunk_weights(g::GLU) = (g.gate, g.up, g.down)

function prefill_buffers(m::Model, to_device, chunk::Int, parts::Int)
    blocks = [s.block for kind in m.kinds for layer in kind for s in layer]
    ncopies = maximum(s -> length(s.pre), (s for kind in m.kinds for layer in kind for s in layer))
    rows = maximum(chunk_rows, blocks)
    att = maximum(chunk_att, blocks)
    packed = maximum(w -> matmul_scratch_length(w.fmt, w.K, chunk; parts), (w for b in blocks for w in chunk_weights(b)))
    n = m.nembd
    z(len) = to_device(zeros(Float32, len))
    return PrefillBuffers(
        z(n * chunk), z(ncopies * n * chunk), z(n * chunk), z(rows * chunk), z(max(att, 1) * chunk),
        to_device(zeros(Float16, packed)), to_device(zeros(Int32, chunk)), to_device(zeros(Int32, chunk)), chunk, parts,
    )
end

# `y[t * ldy + yoff .+ (1:w.M)] = w * x[t * w.K .+ (1:w.K)]` for the chunk's `T` tokens.
chunk_matmul!(pre::PrefillBuffers, y, w::QWeight, x, T; ldy = w.M, yoff = 0) =
    matmul!(y, w.data, view(x, 1:(w.K * T)), w.fmt, w.K, w.M; parts = pre.parts, packed = pre.packed, ldy, yoff)

# The first projection, into each token's column of `projection_rows` values.
chunk_head!(pre::PrefillBuffers, a::Attention, T) = chunk_matmul!(pre, pre.y, first(a.proj), pre.h, T; ldy = projection_rows(spec(a)))

# `act.(gate h, up h)` into the first `gate.M * T` values of `y`.
function chunk_head!(pre::PrefillBuffers, g::GLU, T)
    M = g.gate.M
    yg = view(pre.y, 1:(M * T))
    yu = view(pre.y, (M * T + 1):(2M * T))
    chunk_matmul!(pre, yg, g.gate, pre.h, T)
    chunk_matmul!(pre, yu, g.up, pre.h, T)
    yg .= g.act.(yg, yu)
    return nothing
end

chunk_middle!(g::GLU, ::Nothing, st, m, p, T) = view(st.pre.y, 1:(g.gate.M * T))

function chunk_middle!(a::Attention, c::KVCache, st, m, p, T)
    pre = st.pre
    s = spec(a)
    R = projection_rows(s)
    off = first(a.proj).M
    for w in Base.tail(a.proj)
        chunk_matmul!(pre, pre.y, w, pre.h, T; ldy = R, yoff = off)
        off += w.M
    end
    nq = s.hd * s.nh
    nk = s.hd * s.nkv
    ko = s.gated ? 2nq : nq
    vo = s.values_are_keys ? ko : ko + nk
    y = view(pre.y, 1:(R * T))
    attn_heads!(
        y, R, 0, ko, vo, c.k, c.v, a.q_norm, a.k_norm, a.factors, view(pre.pos, 1:T), s.rope_base, m.eps, s.hd, s.nh, s.nkv;
        rot = s.rot, vnorm = s.vnorm, qscale = s.scale,
    )
    att = view(pre.att, 1:(nq * T))
    chunk_attention!(att, y, R, 0, c.k, c.v, p, s.hd, s.nh, s.nkv; s.window)
    if s.gated
        ar = reshape(att, nq, T)
        ar .*= sigmoid.(view(reshape(y, R, T), (nq + 1):(2nq), :))
    end
    return att
end

# The tail product of `s` on its input `a`, the residual step over the chunk, and the
# first operations of the next sublayer `nxt` (for the output head: the last token only).
function chunk_junction!(st, m, s::Sublayer, a, nxt, T)
    pre = st.pre
    n = m.nembd
    x = view(pre.x, 1:(n * T))
    o = view(pre.o, 1:(n * T))
    w = tail_weight(s.block)
    isnothing(w) && throw(ArgumentError(lazy"prompt chunks need a last product in $(nameof(typeof(s.block))) blocks"))
    chunk_matmul!(pre, o, w, a, T)
    residual_norm!(x, pre.h, o, s.post, nxt.pre, s.scale, m.eps; n)
    chunk_next!(st, m, nxt, T)
    return nothing
end

chunk_next!(st, m, s::Sublayer, T) = chunk_head!(st.pre, s.block, T)
function chunk_next!(st, m, o::OutputHead, T)
    n = m.nembd
    matvec!(st.logits, o.w, view(st.pre.h, ((T - 1) * n + 1):(T * n)), m.ids0)
    return nothing
end

function chunk_sublayers!(st, m, subs::Tuple{Any, Any, Vararg}, ss::Tuple, i, p, T)
    s = first(subs)
    a = chunk_middle!(s.block, first(ss), st, m, p, T)
    chunk_junction!(st, m, s, a, subs[2], T)
    return chunk_sublayers!(st, m, Base.tail(subs), Base.tail(ss), i, p, T)
end

function chunk_sublayers!(st, m, subs::Tuple{Any}, ss::Tuple{Any}, i, p, T)
    s = only(subs)
    a = chunk_middle!(s.block, only(ss), st, m, p, T)
    if i < nlayers(m)
        with_layer((layer, _) -> chunk_junction!(st, m, s, a, first(layer), T), m, st.states, i + 1)
    else
        chunk_junction!(st, m, s, a, m.output, T)
    end
    return nothing
end

function prefill_chunk!(st::ModelState, m::Model, tokens, p::Integer)
    pre = st.pre
    T = length(tokens)
    n = m.nembd
    copyto!(pre.rows, 1, Int32.(tokens), 1, T)
    view(pre.pos, 1:T) .= Int32(p):Int32(p + T - 1)
    x = view(pre.x, 1:(n * T))
    launch_dequant_rows!(m.embed.fmt, x, m.embed.data, view(pre.rows, 1:T), n)
    x .*= m.embed_scale
    with_layer(m, st.states, 1) do layer, _
        s = first(layer)
        for (j, w) in enumerate(s.pre)
            rmsnorm!(view(pre.h, ((j - 1) * n * T + 1):(j * n * T)), x, w, m.eps, n)
        end
        chunk_head!(pre, s.block, T)
    end
    for i in eachindex(m.order)
        with_layer((layer, ss) -> chunk_sublayers!(st, m, layer, ss, i, p, T), m, st.states, i)
    end
    c = m.output.softcap
    iszero(c) || (st.logits .= c .* tanh.(st.logits ./ c))
    return nothing
end

"""
    prefill!(st, m, tokens, pos = 0) -> logits

Runs `tokens` at positions `pos .+ (0:length(tokens)-1)` through model `m` in chunks of the
state's `chunk` positions (see [`ModelState`](@ref)), and returns the last position's
logits (`st.logits`). The state then holds what `forward!` over the same tokens would have
left: the next `forward!` continues at position `pos + length(tokens)`. Throws
`ArgumentError` for a state made without `chunk`, positions past its `nctx`, or tokens
outside the vocabulary.
"""
function prefill!(st::ModelState, m::Model, tokens::AbstractVector{<:Integer}, pos::Integer = 0)
    pre = st.pre
    isnothing(pre) && throw(ArgumentError("the state has no chunk buffers: make it with ModelState(m, to_device; chunk)"))
    N = length(tokens)
    N > 0 || throw(ArgumentError("no tokens to run"))
    0 <= pos && pos + N <= st.nctx || throw(ArgumentError(lazy"positions $pos:$(pos + N - 1) outside the state's 0:$(st.nctx - 1)"))
    all(t -> 0 <= t < m.embed.M, tokens) || throw(ArgumentError(lazy"tokens outside the vocabulary 0:$(m.embed.M - 1)"))
    check_sync!(st.sync)
    for c in Iterators.partition(eachindex(tokens), pre.chunk)
        prefill_chunk!(st, m, view(tokens, c), pos + (first(c) - firstindex(tokens)))
    end
    return st.logits
end
