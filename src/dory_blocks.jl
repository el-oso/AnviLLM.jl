# The `NCBlock` (src/hcstatic.jl) methods of Dory2's attention mixer: an `Attention` without rotation, window, gate or
# norms, over every earlier position, run by `projected_attention!` (src/token_indexer.jl). Its state is its
# `KVCache`, and its scratch the buffers `projected_attention!` names.

nc_state(a::Attention, nctx, cache, to_device, chunk) = state_for(a, nctx, cache, to_device, chunk)

nc_buffers(a::Attention, c::KVCache, tokens) = projected_buffers(spec(a), c.nslots; tokens)

nc_mixer!(u, a::Attention, c::KVCache, h, st, m, pos) = projected_attention!(u, a, c, h, st.pos, pos, 1; work = st.buf)

# A chunk keeps its projections and attention output in the prefill scratch; `chunk_dense_attention!` reads the
# decode scratch's `ia_scores`.
nc_chunk_buffers(a::Attention, chunk, nctx) = (ia_y = projection_rows(spec(a)) * chunk, ia_att = spec(a).hd * spec(a).nh * chunk)

function nc_chunk_mixer!(u, a::Attention, c::KVCache, h, st, m, p, T)
    pre = st.pre
    sp = spec(a)
    nq = sp.hd * sp.nh
    length(pre.buf.ia_att) >= nq * T || throw(ArgumentError(lazy"the prefill scratch holds fewer than $T tokens"))
    y = projected_heads!(pre.buf.ia_y, a, c, u, h, view(pre.pos, 1:T), p, T; pre)
    att = chunk_dense_attention!(view(pre.buf.ia_att, 1:(nq * T)), a, c, st, m, p, T, y, projection_rows(sp); scores = st.buf.ia_scores)
    return chunk_matmul!(pre, u, a.wo, att, T)
end

# --- The looped layers and the seams of the loop ---------------------------------------------
# A dory2 model is a list of one-`Sublayer` layers, `Sublayer(block, (), nothing, 1.0f0)`, as for `NCBlock`: each
# block updates the hidden vector `st.x` itself in its middle, and the residual step forms only the output head's
# input. The seams carry the loop's values between the layers in the buffers `dory_hin` (the input layers' output),
# `dory_state` (the loop state) and `dory_loopin` (the current loop's input, `state + hin`), which every seam names.

"""
    LoopAdapter(down, up, agate)

The low-rank adapter of a conditioned layer: `h .+= up ((down h) .* agate)`, `down` and `up` the physical block's
`QWeight`s and `agate` the loop's `rank` gate values.
"""
struct LoopAdapter{D <: QWeight, U <: QWeight, G}
    down::D
    up::U
    agate::G
end

"""
    LoopFiLM(shift, gate, adapter)

The loop conditioning of a `DoryLayer` beyond its scale (folded into its `pre`): `shift` is added to the normalized
input, the `adapter` (a [`LoopAdapter`](@ref) or `nothing`) adds its term, and the op's output is multiplied by `gate`
before the residual.
"""
struct LoopFiLM{S, G, A <: Union{Nothing, LoopAdapter}}
    shift::S
    gate::G
    adapter::A
end

"""
    DoryLayer(op, pre, cond, key)

A virtual layer of a dory2 model (llama.cpp's `build_layer`): `x .+= gate .* op(h)`, `h = rmsnorm(x) .* pre .+ shift`
plus the adapter's term, where `op` is a [`HouseholderDeltaNet`](@ref), an [`Attention`](@ref) or a
[`ReluSqFFN`](@ref), and `cond` a [`LoopFiLM`](@ref) (`gate` and `shift`) or `nothing` (an input layer: `x .+= op(h)`).
A conditioned layer's `pre` is `attn_norm .* scale`, folded on the host. `key = (p, i)`, the physical block `p` and
the loop `i` (0 for the input and output layers, and for recurrent attention that keeps one cache for every loop),
is its `state_key`: layers with the same key read the same state, and a state built for a model of more loops holds
every key of a model of fewer.
"""
struct DoryLayer{O, P, C <: Union{Nothing, LoopFiLM}}
    op::O
    pre::P
    cond::C
    key::Tuple{Int, Int}
end

"""
    LoopBegin(n)

The start of the loop: `hin = x`, `state = x` (`n` values each).
"""
struct LoopBegin
    n::Int
end

"""
    LoopEntry(i, escale, eshift, mix)

The entry of loop `i`: `loopin = state + hin`, and `x = loopin` for `i = 1`; for a later loop
`x = rmsnorm(loopin) .* escale .+ eshift`, plus `hin .* mix` with input mixing (`mix` is `nothing` without). `escale`
is `entry_norm .* entry_scale`, folded on the host; the first loop's three are `nothing`.
"""
struct LoopEntry{E, S, M}
    i::Int
    escale::E
    eshift::S
    mix::M
end

"""
    LoopExit(update, bias, alpha, gate, last)

The exit of a loop: `β = sigmoid.(update * loopin .+ bias) .* alpha`, `new = state + β .* (x - state)`,
`state += gate .* (new - state)`, as llama.cpp orders them; the `last` loop's exit then sets `x = state`.
"""
struct LoopExit{W <: QWeight, B, A, G}
    update::W
    bias::B
    alpha::A
    gate::G
    last::Bool
end

const DoryBlock = Union{DoryLayer, LoopBegin, LoopEntry, LoopExit}

head(::DoryBlock) = nothing
tail_weight(::DoryBlock) = nothing
middle_name(::DoryLayer) = "dory_layer"
middle_name(::LoopBegin) = "loop_begin"
middle_name(::LoopEntry) = "loop_entry"
middle_name(::LoopExit) = "loop_exit"
residual_name(::DoryBlock) = "l_out"
grid_keys(l::DoryLayer) = grid_keys(l.op)

state_key(l::DoryLayer) = l.key

state_for(l::DoryLayer, nctx::Int, cache, to_device, chunk::Int = 1) = nc_state(l.op, nctx, cache, to_device, chunk)
state_for(::Union{LoopBegin, LoopEntry, LoopExit}, nctx::Int, cache, to_device, chunk::Int = 1) = nothing

adapter_rank(::Nothing) = 0
adapter_rank(c::LoopFiLM) = isnothing(c.adapter) ? 0 : c.adapter.down.M

function buffers(l::DoryLayer, state)
    n = length(l.pre)
    r = adapter_rank(l.cond)
    own = iszero(r) ? (y = 1, dory_h = n, dory_u = n) : (y = 1, dory_h = n, dory_u = n, dory_a = r)
    return merge_buffers(own, nc_buffers(l.op, state, 1))
end
seam_buffers(n) = (y = 1, dory_hin = n, dory_state = n, dory_loopin = n)
buffers(b::LoopBegin, state) = seam_buffers(b.n)
buffers(e::LoopEntry, state) = isnothing(e.eshift) ? (y = 1,) : seam_buffers(length(e.eshift))
buffers(e::LoopExit, state) = seam_buffers(length(e.bias))

# The op's output `u` of the normalized input `h`: a mixer reads its state, the MLP has none.
dory_op!(u, op::ReluSqFFN, state, h, st, m, pos) = nc_ffn!(u, op, h, nothing, st, m)
dory_op!(u, op, state, h, st, m, pos) = nc_mixer!(u, op, state, h, st, m, pos)

condition!(h, u, ::Nothing, st) = nothing
function condition!(h, u, c::LoopFiLM, st)
    h .+= c.shift
    a = c.adapter
    isnothing(a) && return nothing
    r = view(st.buf.dory_a, 1:(a.down.M))
    cols_project!(r, a.down, h, 1)
    r .*= a.agate
    cols_project!(u, a.up, r, 1)
    h .+= u
    return nothing
end

function middle!(l::DoryLayer, state, st, m, pos)
    n = m.nembd
    length(l.pre) == n || throw(DimensionMismatch(lazy"the layer's norm has $(length(l.pre)) values; the model has $n"))
    x, h, u = view(st.x, 1:n), view(st.buf.dory_h, 1:n), view(st.buf.dory_u, 1:n)
    rmsnorm!(h, x, l.pre, m.eps, n)
    condition!(h, u, l.cond, st)
    dory_op!(u, l.op, state, h, st, m, pos)
    if isnothing(l.cond)
        x .+= u
    else
        x .+= l.cond.gate .* u
    end
    return nothing
end

# The seams copy with broadcasts: `copyto!` between device views is a host-side memcpy, which invalidates the capture
# of a step graph.
seam(st, name, n) = view(getfield(st.buf, name), 1:n)

function middle!(::LoopBegin, state, st, m, pos)
    n = m.nembd
    x = view(st.x, 1:n)
    seam(st, :dory_hin, n) .= x
    seam(st, :dory_state, n) .= x
    return nothing
end

function middle!(e::LoopEntry, state, st, m, pos)
    n = m.nembd
    x, hin, loopin = view(st.x, 1:n), seam(st, :dory_hin, n), seam(st, :dory_loopin, n)
    loopin .= seam(st, :dory_state, n) .+ hin
    if isone(e.i)
        x .= loopin
    else
        rmsnorm!(x, loopin, e.escale, m.eps, n)
        if isnothing(e.mix)
            x .+= e.eshift
        else
            x .= (x .+ e.eshift) .+ hin .* e.mix
        end
    end
    return nothing
end

function middle!(e::LoopExit, state, st, m, pos)
    n = m.nembd
    x, s, p = view(st.x, 1:n), seam(st, :dory_state, n), view(st.o, 1:n)
    # `st.o`, the block output scratch no dory block otherwise uses, takes the update's product.
    matvec!(p, e.update, seam(st, :dory_loopin, n), m.ids0)
    s .= s .+ ((s .+ (sigmoid.(p .+ e.bias) .* e.alpha) .* (x .- s)) .- s) .* e.gate
    e.last && (x .= s)
    return nothing
end

first_input!(::ModelState, ::Model, ::Sublayer{<:DoryBlock}) = nothing
residual!(::ModelState, ::Model, ::Sublayer{<:DoryBlock}, ::Sublayer{<:DoryBlock}, a) = nothing
function residual!(st::ModelState, m::Model, ::Sublayer{<:DoryBlock}, nxt::OutputHead, a)
    rmsnorm!(view(st.h, 1:(m.nembd)), view(st.x, 1:(m.nembd)), nxt.pre, m.eps, m.nembd)
    return nothing
end

# --- A chunk ---------------------------------------------------------------------------------
# The blocks run on the chunk's `T` positions at once, as `middle!` does on one: `pre.x` holds every position's hidden
# vector (`n` values each), and the prefill scratch holds `T` columns of each buffer `middle!` names. Every product goes
# through `chunk_matmul!`.

chunk_rows(::DoryBlock) = 0
dory_ffn(f::ReluSqFFN) = f
dory_ffn(_) = nothing
adapter_weights(::Nothing) = ()
adapter_weights(c::LoopFiLM) = isnothing(c.adapter) ? () : (c.adapter.down, c.adapter.up)
# The weights of a layer's products besides its FFN's.
dory_weights(l::DoryLayer) = (mixer_weights(l.op)..., adapter_weights(l.cond)...)
chunk_packed(l::DoryLayer, chunk, parts) = products_packed((nc_products(dory_ffn(l.op), chunk, parts)..., map(w -> (w, chunk, parts), dory_weights(l))...))
chunk_packed(::Union{LoopBegin, LoopEntry}, chunk, parts) = 0
chunk_packed(e::LoopExit, chunk, parts) = matmul_scratch_length(e.update.fmt, e.update.K, chunk; parts)
few_weights(l::DoryLayer) = (nc_few_weights(dory_ffn(l.op))..., dory_weights(l)...)
few_weights(::Union{LoopBegin, LoopEntry}) = ()
few_weights(e::LoopExit) = (e.update,)

function chunk_buffers(l::DoryLayer, chunk, nctx)
    n = length(l.pre)
    r = adapter_rank(l.cond)
    own = iszero(r) ? (dory_h = n * chunk, dory_u = n * chunk) : (dory_h = n * chunk, dory_u = n * chunk, dory_a = r * chunk)
    return merge_buffers(own, nc_chunk_buffers(l.op, chunk, nctx))
end
chunk_seam_buffers(n, chunk) = (dory_hin = n * chunk, dory_state = n * chunk, dory_loopin = n * chunk)
chunk_buffers(b::LoopBegin, chunk, nctx) = chunk_seam_buffers(b.n, chunk)
chunk_buffers(e::LoopEntry, chunk, nctx) = isnothing(e.eshift) ? (;) : chunk_seam_buffers(length(e.eshift), chunk)
chunk_buffers(e::LoopExit, chunk, nctx) = chunk_seam_buffers(length(e.bias), chunk)

chunk_head!(::PrefillBuffers, ::DoryBlock, T) = nothing
chunk_first_input!(st, m, ::Sublayer{<:DoryBlock}, T) = nothing

dory_chunk_op!(u, op::ReluSqFFN, state, h, st, m, p, T) = nc_chunk_ffn!(u, op, h, nothing, st, m, T)
dory_chunk_op!(u, op, state, h, st, m, p, T) = nc_chunk_mixer!(u, op, state, h, st, m, p, T)

chunk_condition!(h, u, ::Nothing, st, n, T) = nothing
function chunk_condition!(h, u, c::LoopFiLM, st, n, T)
    reshape(h, n, T) .+= c.shift
    a = c.adapter
    isnothing(a) && return nothing
    R = a.down.M
    r = view(st.pre.buf.dory_a, 1:(R * T))
    chunk_matmul!(st.pre, r, a.down, h, T)
    reshape(r, R, T) .*= a.agate
    chunk_matmul!(st.pre, u, a.up, r, T)
    h .+= u
    return nothing
end

function chunk_middle!(l::DoryLayer, state, st, m, p, T)
    pre = st.pre
    n = m.nembd
    length(l.pre) == n || throw(DimensionMismatch(lazy"the layer's norm has $(length(l.pre)) values; the model has $n"))
    x, h, u = view(pre.x, 1:(n * T)), view(pre.buf.dory_h, 1:(n * T)), view(pre.buf.dory_u, 1:(n * T))
    rmsnorm!(h, x, l.pre, m.eps, n)
    chunk_condition!(h, u, l.cond, st, n, T)
    dory_chunk_op!(u, l.op, state, h, st, m, p, T)
    if isnothing(l.cond)
        x .+= u
    else
        reshape(x, n, T) .+= l.cond.gate .* reshape(u, n, T)
    end
    return nothing
end

chunk_seam(st, name, n, T) = view(getfield(st.pre.buf, name), 1:(n * T))

function chunk_middle!(::LoopBegin, state, st, m, p, T)
    n = m.nembd
    x = view(st.pre.x, 1:(n * T))
    chunk_seam(st, :dory_hin, n, T) .= x
    chunk_seam(st, :dory_state, n, T) .= x
    return nothing
end

function chunk_middle!(e::LoopEntry, state, st, m, p, T)
    n = m.nembd
    x, hin, loopin = view(st.pre.x, 1:(n * T)), chunk_seam(st, :dory_hin, n, T), chunk_seam(st, :dory_loopin, n, T)
    loopin .= chunk_seam(st, :dory_state, n, T) .+ hin
    if isone(e.i)
        x .= loopin
    else
        rmsnorm!(x, loopin, e.escale, m.eps, n)
        X = reshape(x, n, T)
        if isnothing(e.mix)
            X .+= e.eshift
        else
            X .= (X .+ e.eshift) .+ reshape(hin, n, T) .* e.mix
        end
    end
    return nothing
end

function chunk_middle!(e::LoopExit, state, st, m, p, T)
    n = m.nembd
    x, s, q = view(st.pre.x, 1:(n * T)), chunk_seam(st, :dory_state, n, T), view(st.pre.o, 1:(n * T))
    chunk_matmul!(st.pre, q, e.update, chunk_seam(st, :dory_loopin, n, T), T)
    S, X, Q = reshape(s, n, T), reshape(x, n, T), reshape(q, n, T)
    S .= S .+ ((S .+ (sigmoid.(Q .+ e.bias) .* e.alpha) .* (X .- S)) .- S) .* e.gate
    e.last && (x .= s)
    return nothing
end

# The output head reads every position's final norm (`all_logits!` and `on_chunk` read them all).
chunk_head_read!(st, m, nxt::OutputHead{<:QWeight, <:AbstractVector}, T) =
    (rmsnorm!(view(st.pre.h, 1:(m.nembd * T)), view(st.pre.x, 1:(m.nembd * T)), nxt.pre, m.eps, m.nembd); nothing)

function chunk_junction!(st, m, ::Sublayer{<:DoryBlock}, a, nxt, T, head)
    chunk_head_read!(st, m, nxt, T)
    chunk_next!(st, m, nxt, T, head)
    return nothing
end
