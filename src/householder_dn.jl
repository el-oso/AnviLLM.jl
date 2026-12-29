# The gated delta net of nemochonk's and dory2's recurrent layers: per token, `r` Householder-style
# updates of a `dk × dv` state per head (llama.cpp's `build_gdp` and its gated delta net op).

"""
    HDNSpec(; heads = 24, kheads = heads, dk = 128, dv = 64, r = 3, conv = 4, eps_l2 = 1f-6, eps_norm, decay_min = 0f0, norm_group = dv)

The shape of a [`HouseholderDeltaNet`](@ref): `heads` value heads of size `dv <= dk` and
`kheads` key heads of size `dk`, `r` updates per token, a convolution of `conv` taps over
`kheads * dk * (1 + r) + r * heads * dv` channels laid out as the queries `[khead][dk]`, the keys
`[update][khead][dk]` and the values `[update][head][dv]`. `kheads` divides `heads`, and value
head `h` (0-based) reads key head `h ÷ (heads ÷ kheads)`. `eps_l2` is added to the squared norm
of a query or key (`x / sqrt(sum(x²) + eps_l2)`); the output's RMS norm takes groups of
`norm_group` consecutive values (a divisor of `heads * dv`) with epsilon `eps_norm`.

`ssm_a` is stored negative in the GGUF (a layer's values lie in about `-2550 .. -7e-6`), so the
decay of the first update is `exp(softplus(alpha + dt_bias) * a)` with no further sign change.
`decay_min` is the optional GGUF key `<arch>.ssm.decay_min`: the Nano GGUF has no such key, and
llama.cpp then reads `0` and does not clamp. A negative `decay_min` clamps the exponent
`softplus(alpha + dt_bias) * a` to `[decay_min, 0]`; zero or more means no clamp.
"""
Base.@kwdef struct HDNSpec
    heads::Int = 24
    kheads::Int = heads
    dk::Int = 128
    dv::Int = 64
    r::Int = 3
    conv::Int = 4
    eps_l2::Float32 = 1.0f-6
    eps_norm::Float32
    decay_min::Float32 = 0.0f0
    norm_group::Int = dv
    function HDNSpec(heads, kheads, dk, dv, r, conv, eps_l2, eps_norm, decay_min, norm_group)
        kheads > 0 && iszero(heads % kheads) || throw(ArgumentError(lazy"kheads = $kheads must divide heads = $heads"))
        norm_group > 0 && iszero((heads * dv) % norm_group) || throw(ArgumentError(lazy"norm_group = $norm_group must divide heads * dv = $(heads * dv)"))
        r >= 0 || throw(ArgumentError(lazy"r = $r updates per token must not be negative"))
        return new(heads, kheads, dk, dv, r, conv, eps_l2, eps_norm, decay_min, norm_group)
    end
end

hdn_channels(S::HDNSpec) = S.kheads * S.dk * (1 + S.r) + S.r * S.heads * S.dv
# The rows of the projections of one token, in the order of `hdn_offsets`.
hdn_offsets(S::HDNSpec) =
let nq = S.kheads * S.dk, nk = S.r * nq, nv = S.r * S.heads * S.dv, ng = S.heads * S.dv
    (q = 0, k = nq, v = nq + nk, gate = nq + nk + nv, alpha = nq + nk + nv + ng, beta = nq + nk + nv + ng + S.heads, rows = nq + nk + nv + ng + S.heads + S.r * S.heads)
end

"""
    HouseholderDeltaNet(spec::HDNSpec, wq, wk, wv, wgate, walpha, wbeta, conv, dt_bias, a, norm, wo)

The recurrent mixer of a nemochonk layer. `wq`, `wk`, `wv`, `wgate`, `walpha`, `wbeta` and `wo`
are `QWeight`s, each of its own format (the first six read the layer's `n` normalized inputs; `wo` reads
`heads * dv` values); `conv` holds each channel's `spec.conv` taps contiguously, oldest first;
`dt_bias` and `a` have one value per head; `norm` has `heads * dv` values.

[`householder_mix!`](@ref) runs it. Its state is a [`RecurrentState`](@ref) from `state_for`: the
convolution's `conv - 1` previous inputs of each channel, and per head the state `S` of
`dk × dv` values, `S[i, j]` at `(i - 1) * dv + j` (key-major, as `GatedDeltaNet` keeps its
state); llama.cpp pads the values to `dk` columns, which stay zero and are not stored. Trails and snapshots
(`enable_trail!`, `rollback!`, `snapshot`) treat it as they treat `GatedDeltaNet`'s.
"""
struct HouseholderDeltaNet{Q <: QWeight, K <: QWeight, U <: QWeight, G <: QWeight, A <: QWeight, B <: QWeight, W <: QWeight, V}
    spec::HDNSpec
    wq::Q
    wk::K
    wv::U
    wgate::G
    walpha::A
    wbeta::B
    conv::V
    dt_bias::V
    a::V
    norm::V
    wo::W
    function HouseholderDeltaNet(spec::HDNSpec, wq::Q, wk::K, wv::U, wgate::G, walpha::A, wbeta::B, conv::V, dt_bias::V, a::V, norm::V, wo::W) where {Q <: QWeight, K <: QWeight, U <: QWeight, G <: QWeight, A <: QWeight, B <: QWeight, W <: QWeight, V}
        S = spec
        S.dv <= S.dk || throw(ArgumentError(lazy"the values (dv = $(S.dv)) are padded to the keys, so dv must not exceed dk = $(S.dk)"))
        S.conv >= 2 || throw(ArgumentError(lazy"convolution width $(S.conv) must be at least 2"))
        n = wq.K
        for (name, w, rows) in (
                ("wq", wq, S.kheads * S.dk), ("wk", wk, S.r * S.kheads * S.dk), ("wv", wv, S.r * S.heads * S.dv),
                ("wgate", wgate, S.heads * S.dv), ("walpha", walpha, S.heads), ("wbeta", wbeta, S.r * S.heads),
            )
            w.K == n || throw(DimensionMismatch(lazy"$name takes $(w.K) inputs, wq takes $n"))
            w.M == rows || throw(DimensionMismatch(lazy"$name gives $(w.M) rows; the spec needs $rows"))
        end
        wo.K == S.heads * S.dv || throw(DimensionMismatch(lazy"wo takes $(wo.K) values, the heads give $(S.heads * S.dv)"))
        length(conv) == S.conv * hdn_channels(S) || throw(DimensionMismatch(lazy"conv has $(length(conv)) taps; $(hdn_channels(S)) channels of $(S.conv) need $(S.conv * hdn_channels(S))"))
        length(dt_bias) == length(a) == S.heads || throw(DimensionMismatch(lazy"dt_bias and a need $(S.heads) values"))
        length(norm) == S.heads * S.dv || throw(DimensionMismatch(lazy"norm needs $(S.heads * S.dv) values, has $(length(norm))"))
        return new{Q, K, U, G, A, B, W, V}(spec, wq, wk, wv, wgate, walpha, wbeta, conv, dt_bias, a, norm, wo)
    end
end

spec(d::HouseholderDeltaNet) = d.spec

state_for(d::HouseholderDeltaNet, nctx::Int, cache, to_device, chunk::Int = 1) =
let (nconv, ns) = hdn_state_lengths(spec(d))
    RecurrentState(to_device(zeros(Float32, nconv)), to_device(zeros(Float32, ns)))
end

# The Float32 values of a layer's convolution state and of its recurrent state.
hdn_state_lengths(S::HDNSpec) = ((S.conv - 1) * hdn_channels(S), S.heads * S.dk * S.dv)

# `x / sqrt(sum(x²) + eps)` per group of `N` values (ggml's `rms_norm(eps / n) / sqrt(n)`).
@kernel function hdn_l2norm_kernel!(y, x, eps, ::Val{N}, ::Val{WG}, ::Val{W}, backend) where {N, WG, W}
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    buf = @localmem Float32 (WG,)
    part = @localmem Float32 (32,)
    base = (gi - 1) * N
    acc = 0.0f0
    for i in li:WG:N
        acc = muladd(x[base + i], x[base + i], acc)
    end
    s = 1.0f0 / sqrt(group_sum!(buf, part, li, acc, Val(WG), Val(W), backend) + eps)
    for i in li:WG:N
        y[base + i] = x[base + i] * s
    end
end

function hdn_l2norm!(y, x, eps, n)
    backend = get_backend(x)
    W = default_reduction_width(backend)
    wg = clamp(nextpow(2, n), W, 256)
    check_workgroup_memory("hdn_l2norm_kernel!", 4 * (wg + 32), backend)
    hdn_l2norm_kernel!(backend, wg)(y, x, Float32(eps), Val(Int(n)), Val(wg), Val(W), backend; ndrange = wg * (length(x) ÷ n))
    return y
end

# `gates[t * H + h + 1]` is token `t`'s decay of head `h` (applied once per token, on its first
# update); `gates[T * H + (t * R + u) * H + h + 1]` is the `sigmoid(beta)` of its update `u`.
@kernel function hdn_gates_kernel!(gates, y, ldy, ao, bo, dt_bias, a, decay_min, T, ::Val{H}, ::Val{R}) where {H, R}
    g = @index(Global, Linear) - 1
    if g < T * R * H
        t, rest = divrem(g, R * H)
        u, h = divrem(rest, H)
        gates[T * H + g + 1] = sigmoid(y[t * ldy + bo + u * H + h + 1])
        if iszero(u)
            e = softplus(y[t * ldy + ao + h + 1] + dt_bias[h + 1]) * a[h + 1]
            decay_min < 0.0f0 && (e = clamp(e, decay_min, 0.0f0))
            gates[t * H + h + 1] = exp(e)
        end
    end
end

# A workgroup takes `JB` value columns of head `h`, `IC` adjacent lanes per column, each lane
# holding `DK ÷ IC` of its column's rows of state in registers from the chunk's first token to
# its last (the layout of `delta_chunk_kernel!`). Per token: the decay, then `R` updates
# `S += k_u (β_u (v_u - Sᵀ k_u))ᵀ`, then the output `Sᵀ q / sqrt(DK)` times `silu` of the gate.
# `qk` holds each token's queries and then its keys by update, `KH` key heads each (value head
# `h` reads key head `h ÷ (H ÷ KH)`); the columns of `S` past `DV` would see zero values and
# stay zero, so they are not computed.
@kernel function hdn_chunk_kernel!(
        o, state, trail, nsave, qk, v, gates, y, ldy, goff, T, ::Val{H}, ::Val{KH}, ::Val{DK}, ::Val{DV}, ::Val{R}, ::Val{JB}, ::Val{IC}, ::Val{TR}, backend
    ) where {H, KH, DK, DV, R, JB, IC, TR}
    li = @index(Local, Linear)
    g = @index(Group, Linear) - 1
    h, jb = divrem(g, DV ÷ JB)
    jl, lane = divrem(li - 1, IC)
    j = jb * JB + jl + 1
    sb = h * DK * DV + j + lane * DV
    s = rows_strided(state, sb, Val(IC * DV), Val(DK ÷ IC))
    for t in 0:(T - 1)
        TR && t < nsave && store_strided!(trail, sb + t * H * DK * DV, s, Val(IC * DV))
        qo = t * KH * DK * (1 + R) + h ÷ (H ÷ KH) * DK + lane + 1
        s = scale_state(s, gates[t * H + h + 1])
        s = hdn_updates(s, qk, v, gates, qo + KH * DK, t * R * H * DV + h * DV + j, T * H + t * R * H + h + 1, Val(R), Val(KH * DK), Val(H * DV), Val(H), Val(IC), Val(DK ÷ IC), backend)
        q = rows_strided(qk, qo, Val(IC), Val(DK ÷ IC))
        acc = xor_sum(fma_dot(0.0f0, s, q), Val(IC), backend)
        if iszero(lane)
            o[t * H * DV + h * DV + j] = acc / sqrt(Float32(DK)) * silu(y[t * ldy + goff + h * DV + j])
        end
    end
    store_strided!(state, sb, s, Val(IC * DV))
end

# `U` updates of a lane's rows `s`, in order. Update `u` (from 0) reads its lane's rows of the key at
# `qk[ko + u * KD]`, its value at `v[vo + u * HV]` and its `sigmoid(beta)` at `gates[go + u * H]`. A recursion
# over `U`: each update is straight-line code at constant offsets from `ko`, `vo` and `go`.
@inline hdn_updates(s, qk, v, gates, ko, vo, go, ::Val{0}, ::Val, ::Val, ::Val, ::Val, ::Val, backend) = s
@inline function hdn_updates(s, qk, v, gates, ko, vo, go, ::Val{U}, ::Val{KD}, ::Val{HV}, ::Val{H}, ::Val{IC}, ::Val{RL}, backend) where {U, KD, HV, H, IC, RL}
    k = rows_strided(qk, ko, Val(IC), Val(RL))
    sk = xor_sum(fma_dot(0.0f0, s, k), Val(IC), backend)
    s = update_state(s, k, (v[vo] - sk) * gates[go])
    return hdn_updates(s, qk, v, gates, ko + KD, vo + HV, go + H, Val(U - 1), Val(KD), Val(HV), Val(H), Val(IC), Val(RL), backend)
end

"""
    hdn_shape(backend, dk, dv) -> (ic, jb)

The lanes per value column and the value columns per workgroup a backend prefers for `hdn_chunk_kernel!`, for
keys of `dk` and values of `dv`. Generic: 16 rows of state per lane, as many lanes as a wavefront holds, in workgroups of up to
256 lanes; without lane exchanges (`has_lane_xor`) a lane holds a whole column. A backend may define its own;
`hdn_launch_shape` replaces a shape that does not fit `dk`, `dv` and the wavefront.
"""
function hdn_shape(backend, dk, dv)
    ic = has_lane_xor(backend) ? min(default_reduction_width(backend), nextpow(2, cld(dk, 16))) : 1
    return ic, gcd(dv, 256 ÷ ic)
end

# Whether `ic` lanes per column and `jb` columns per workgroup divide `dk` and `dv` and, with several lanes per
# column, fill whole wavefronts of `W` lanes (a column's lanes exchange within one wavefront).
hdn_shape_fits(ic, jb, dk, dv, W) = ic >= 1 && jb >= 1 && iszero(dk % ic) && iszero(dv % jb) && (ic == 1 || iszero(jb * ic % W))

# The shape `hdn_chunk_kernel!` launches in: the backend's `hdn_shape` where it fits, else one lane per column,
# which fits every `dk` and `dv`.
function hdn_launch_shape(backend, dk, dv)
    ic, jb = hdn_shape(backend, dk, dv)
    return hdn_shape_fits(ic, jb, dk, dv, default_reduction_width(backend)) ? (ic, jb) : (1, gcd(dv, 256))
end

"""
    householder_mix!(y, d::HouseholderDeltaNet, r::RecurrentState, x, T; trail = T > 1, work, pre = nothing) -> y

Runs `d` over `T` tokens in order: `x` holds the `T` columns of `n` normalized inputs, `y`
receives `T` columns of `n` outputs, and `r` becomes the state after the last token. With `trail`
(and a trail enabled on `r`), slot `j` of its trails receives the state after the first `j` tokens, as
`conv_chunk!` and `delta_chunk!` do. The order is `nemochonk`'s `build_gdp`: the projections, the convolution and SiLU,
the L2 norms of queries and keys, the gates, the `r` updates per token in one kernel launch,
the output times `silu(wgate x)`, the RMS norm of each group of `norm_group` values times `norm`, and `wo`.
`work` holds the arrays of [`hdn_buffers`](@ref) (a model state's `buf` does, and [`hdn_work`](@ref) allocates them); without it each call allocates its own.
With `pre`, the `PrefillBuffers` of a prompt chunk, the projections go through `chunk_matmul!`; without it they are
column products (`cols_project!`).
"""
function householder_mix!(y::DenseVec{Float32}, d::HouseholderDeltaNet, r::RecurrentState, x::DenseVec{Float32}, T::Integer; trail::Bool = T > 1, work = hdn_work(d, x, T), pre = nothing)
    S = spec(d)
    H, KH, DK, DV, R = S.heads, S.kheads, S.dk, S.dv, S.r
    n = d.wq.K
    length(x) == n * T || throw(DimensionMismatch(lazy"x has $(length(x)) values; $T columns of $n need $(n * T)"))
    length(y) == d.wo.M * T || throw(DimensionMismatch(lazy"y has $(length(y)) values; $T columns of $(d.wo.M) need $(d.wo.M * T)"))
    length(r.conv) == (S.conv - 1) * hdn_channels(S) && length(r.s) == H * DK * DV || throw(DimensionMismatch("the state does not belong to a $H-head, dk = $DK, dv = $DV delta net"))
    T >= 1 || throw(ArgumentError(lazy"T = $T must be positive"))
    off = hdn_offsets(S)
    ldy = off.rows
    p = view(work.hdn_proj, 1:(ldy * T))
    for (w, o) in ((d.wq, off.q), (d.wk, off.k), (d.wv, off.v), (d.wgate, off.gate), (d.walpha, off.alpha), (d.wbeta, off.beta))
        chunk_project!(pre, p, w, x, T; ldy, yoff = o)
    end
    nqk = KH * DK * (1 + R)
    qk = view(work.hdn_qk, 1:(nqk * T))
    v = view(work.hdn_v, 1:(R * H * DV * T))
    # Taken before the convolution advances `r.conv`: a `work` too short for `T` throws with the state as it was.
    gates = view(work.hdn_gates, 1:((R + 1) * H * T))
    att = view(work.hdn_att, 1:(H * DV * T))
    conv_chunk!(qk, v, p, r.conv, d.conv, S.conv, silu, T; ldx = ldy, nqk, trail = trail ? trail_or(r.conv_trail, r.conv) : r.conv)
    hdn_l2norm!(qk, qk, S.eps_l2, DK)
    backend = get_backend(y)
    hdn_gates_kernel!(backend, 256)(gates, p, ldy, off.alpha, off.beta, d.dt_bias, d.a, S.decay_min, Int(T), Val(H), Val(R); ndrange = T * R * H)
    st_trail = trail ? trail_or(r.s_trail, r.s) : r.s
    nsave = st_trail === r.s ? 0 : min(Int(T), length(st_trail) ÷ length(r.s))
    ic, jb = hdn_launch_shape(backend, DK, DV)
    hdn_chunk_kernel!(backend, jb * ic)(
        att, r.s, st_trail, nsave, qk, v, gates, p, ldy, off.gate, Int(T), Val(H), Val(KH), Val(DK), Val(DV), Val(R), Val(jb), Val(ic), Val(nsave > 0), backend;
        ndrange = H * DV * ic
    )
    rmsnorm!(att, att, nothing, S.eps_norm, S.norm_group)
    reshape(att, H * DV, T) .*= d.norm
    chunk_project!(pre, y, d.wo, att, T)
    return y
end

"""
    hdn_buffers(d::HouseholderDeltaNet; tokens = 1) -> NamedTuple
    hdn_buffers(S::HDNSpec; tokens = 1) -> NamedTuple

The scratch `householder_mix!` needs for up to `tokens` positions per call, by name: lengths of
`Float32`s, as every block's `buffers` gives them.
"""
hdn_buffers(d::HouseholderDeltaNet; tokens::Integer = 1) = hdn_buffers(spec(d); tokens)
function hdn_buffers(S::HDNSpec; tokens::Integer = 1)
    H = S.heads
    return (
        hdn_proj = hdn_offsets(S).rows * tokens, hdn_qk = S.kheads * S.dk * (1 + S.r) * tokens, hdn_v = S.r * H * S.dv * tokens,
        hdn_gates = (S.r + 1) * H * tokens, hdn_att = H * S.dv * tokens,
    )
end

buffers(d::HouseholderDeltaNet, ::RecurrentState; tokens::Integer = 1) = hdn_buffers(d; tokens)

"""
    hdn_work(d::HouseholderDeltaNet, like, T) -> NamedTuple

The device arrays of `hdn_buffers(d; tokens = T)`, allocated like `like`.
"""
hdn_work(d::HouseholderDeltaNet, like, T::Integer) = map(len -> similar(like, Float32, len), hdn_buffers(d; tokens = T))
