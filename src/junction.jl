# The junction between two blocks — the first block's last matvec, the residual step and
# the next block's first operation — as one persistent kernel, in four stages: the last
# matvec's rows; each item's partial sums for both norms; the residual update of `x`
# together with the normalized copies `h`; the first operation's rows. Each wave takes
# the next item of a stage from that stage's counter until none is left, then waits until
# the previous stage's items are all complete before starting the next one. Every item it
# waits for was taken by a wave that is running and finishes it without waiting on
# anything, so no wait depends on how many workgroups are resident: the grid can be larger
# than the device holds, and workgroups that start after others have finished find nothing
# left to do. The partial sums come from fixed items added in a fixed order, so the results
# do not depend on which wave took which item. A next block without a first operation skips
# that stage; a block without a last matvec (its middle wrote the output) runs its junction
# as separate launches.
#
# It is used with `ModelState(...; persistent = true)`; on the R9700 it measured 0.2–3%
# slower than separate launches for gemma-4-31B, gemma-4-26B-A4B and Qwen3.8-27B, so it is
# not the default (DESIGN.md).
#
# Each launch counts from zero in its own set of counters, one of `JUNCTION_SLOTS` used in
# turn; a launch clears the set two launches ahead, which by then no kernel uses. A wave
# reads a counter before taking from it, so waves that find a stage exhausted do not
# contend for it.
#
# The counters need device-scope atomics and fences: a backend provides them by defining
# `has_grid_sync`, `take_item!`, `claim_index`, `complete_item!`, `await_count!`,
# `clear_counters!`, `count_reached` and `resident_groups` (see `ext/AnviLLMAMDGPUExt.jl`).
# Without them the junction runs as separate launches.

"""
    has_grid_sync(backend) -> Bool

Whether `backend` provides the device-scope atomics the persistent junction kernel needs.
"""
has_grid_sync(::KernelAbstractions.Backend) = false

# take_item!(ctr, i, n, lane, backend): asks counter `i` for its next index if it is still
# below `n`; the answer (`n` or more when none is left) is read with claim_index(t,
# backend) -> Int, the same for every lane of the wave, so other work can run between the
# two.
function take_item! end
function claim_index end
@inline claim_item!(ctr, i, n, lane, backend) = claim_index(take_item!(ctr, i, n, lane, backend), backend)
# complete_item!(ctr, i, lane, backend): makes the wave's writes visible device-wide, then
# counts one completed item on counter `i`.
function complete_item! end
# await_count!(ctr, i, target, err, lane, backend) -> Bool: returns once counter `i`
# reaches `target`, with the counted items' writes visible to the wave; false (and `err`
# set) if it gave up waiting.
function await_count! end
# clear_counters!(ctr, first, n, lane, backend): zeroes counters `first:first+n-1`.
function clear_counters! end
# count_reached(ctr, i, n, lane, backend) -> Bool: whether counter `i` has reached `n`,
# the same for every lane of the wave.
function count_reached end
# resident_groups(kernel, args, groupsize) -> (per_mp, mps): how many workgroups of
# `kernel` launched with `args` the backend reports can be resident on one
# multiprocessor, and the device's multiprocessors (HIP on RDNA: a WGP of two compute
# units).
function resident_groups end

const JUNCTION_WG = 64
# The grid is the occupancy the backend reports for each kernel, at most this many
# workgroups per multiprocessor. More than are resident at once costs time: the late ones
# pass through the stages with nothing to do. On the R9700, 12 per WGP measured as fast as
# or faster than 8, 10 and 16 for Qwen3.8-27B and within 1% of 16 for the gemma-4 models,
# and the full reported occupancy (up to 32 for gemma-4's kernels) up to 25% slower
# (DESIGN.md).
const JUNCTION_MAX_GROUPS_PER_MP = 12
# Values per lane of a residual or normalization item.
const JUNCTION_ITEM = 8
# Bounds the residual items; `part` keeps four partial sums per item.
const JUNCTION_MAX_ITEMS = 1024
# Counters per launch (offsets within a launch's set): items taken by each stage, and
# items completed by each stage that another waits for.
const TAKE_TAIL, TAKE_SQ, TAKE_RES, TAKE_HEAD = 0, 1, 2, 3
const DONE_TAIL, DONE_SQ, DONE_RES = 4, 5, 6
const JUNCTION_COUNTERS = 7
const JUNCTION_SLOTS = 4
# Words between counters: one 128-byte cache line each.
const COUNTER_STRIDE = 32

# 1 / rms from a total sum of squares; 1 when the output norm is `NoNorm`.
@inline inv_rms_of(w, total, N, eps) = 1.0f0 / sqrt(total / N + eps)
@inline inv_rms_of(::NoNorm, total, N, eps) = 1.0f0

# Items of a matvec stage: `R` consecutive rows per `Lp`-lane segment, `W ÷ Lp` segments
# per wave.
@inline stage_items(::Val{K}, ::Val{M}, ::Val{Lp}, ::Val{NR}, ::Val{R}, ::Val{W}) where {K, M, Lp, NR, R, W} = cld(M, (W ÷ Lp) * R)

# One item's dot products: `R` rows of one matrix computed together, each activation value
# loaded once for all of them (`row_dots`), or one row of a gate/up pair.
@inline head_dots(fmt, wa, ::Nothing, x, r0, ::Val{R}, M, NSB, plane, Lp, L, ::Val{NR}) where {R, NR} =
    row_dots(fmt, wa, x, 0, r0, Val(R), M, NSB, 0, 0, plane, Lp, L, Val(NR))
@inline head_dots(fmt, wa, wb::AbstractArray, x, r0, ::Val{1}, M, NSB, plane, Lp, L, ::Val{NR}) where {NR} =
    (row_dot2(fmt, wa, wb, x, 0, 0, r0, M, NSB, 0, 0, plane, Lp, L, NR),)
@inline zero_heads(::Nothing, ::Val{R}) where {R} = zero_tuple(Val(R))
@inline zero_heads(wb::AbstractArray, ::Val{1}) = ((0.0f0, 0.0f0),)
@inline reduce_head(::Nothing, plane, Lp, a, backend) = tree_reduce!(nothing, 0, plane, Lp, a, backend)
@inline reduce_head(wb, plane, Lp, (a1, a2), backend) =
    (tree_reduce!(nothing, 0, plane, Lp, a1, backend), tree_reduce!(nothing, 0, plane, Lp, a2, backend))
@inline head_result(::Nothing, act, a) = a
@inline head_result(wb, act, (a1, a2)) = act(a1, a2)
# y[r + 1] for the rows r = r0, r0 + 1, ... below M.
@inline function store_heads!(y, r0, M, ok, wb, act, sums::NTuple{R}) where {R}
    ntuple(Val(R)) do i
        r = r0 + i - 1
        r < M && (y[r + 1] = ok ? head_result(wb, act, sums[i]) : NaN32)
        nothing
    end
    return nothing
end

# y = Wa x, or act.(Wa x, Wb x), each wave taking items from counter `ci` and, with
# `di > 0`, counting each completed one on counter `di`; with `ok` false its rows are NaN.
# A wave asks for its next item before computing the current one, so the counter's round
# trip overlaps the computation. No matrix (`wa === nothing`): nothing.
@inline function stage_matvec!(
        y, wa, wb, fmt, act, x, ok, ctr, ci, di, lane, backend, ::Val{K}, ::Val{M}, ::Val{Lp}, ::Val{NR}, ::Val{R}, ::Val{W}
    ) where {K, M, Lp, NR, R, W}
    NSB = K ÷ block_elems(fmt)
    L = chunks_per_block(fmt) * NSB
    spw = W ÷ Lp
    nb = cld(M, spw * R)
    seg, plane = divrem(lane, Lp)
    b = claim_item!(ctr, ci, nb, lane, backend)
    while b < nb
        nxt = take_item!(ctr, ci, nb, lane, backend)
        r0 = (b * spw + seg) * R
        dots = r0 < M ? head_dots(fmt, wa, wb, x, r0, Val(R), M, NSB, plane, Lp, L, Val(NR)) : zero_heads(wb, Val(R))
        sums = map(v -> reduce_head(wb, plane, Lp, v, backend), dots)
        iszero(plane) && store_heads!(y, r0, M, ok, wb, act, sums)
        di > 0 && complete_item!(ctr, di, lane, backend)
        b = claim_index(nxt, backend)
    end
    return nothing
end
@inline stage_matvec!(y, ::Nothing, wb, fmt, act, x, ok, ctr, ci, di, lane, backend, ::Val, ::Val, ::Val, ::Val, ::Val, ::Val) = nothing

# The sum over the wave of `v`, in the same order on every wave.
@inline wave_sum(v, ::Val{W}, backend) where {W} = tree_reduce!(nothing, 0, 0, W, v, backend)
# This lane's share of the sum of `v[off .+ (1:n)]`, every `W`-th value. The loop is a
# `while` loop: a range with a run-time step can throw (zero step), which would put an
# exception path into the kernel.
@inline function strided_sum(v, off, n, lane, ::Val{W}) where {W}
    acc = 0.0f0
    i = lane + 1
    while i <= n
        acc += v[off + i]
        i += W
    end
    return acc
end
# The sum of `v[off .+ (1:n)]` over the wave, as a Float64.
@inline part_total(v, off, n, lane, ::Val{W}, backend) where {W} = Float64(wave_sum(strided_sum(v, off, n, lane, Val(W)), Val(W), backend))

# y1 = W1 a (or, without W1, y1 as given);  x = (x + rmsnorm(y1) .* n1) * scale, that norm
# with `post_eps`;
# h = rmsnorm(x) .* n2 for each weight of the tuple `n2s`, one copy after another;
# y3 = W3a h, or act.(W3a h, W3b h) (or nothing, without W3a). `ctr` holds this launch's
# counters, from index `c0`; the launch clears those at `c2`. A wave that gave up waiting
# writes NaN for its rows of y3.
@kernel function junction_kernel!(
        y3, h, x, y1, a, w1, fmt1, w3a, w3b, fmt3, act, n1, n2s, scale, post_eps, eps, ctr, err, part,
        c0, c2, ::Val{N}, v1::Tuple, v3::Tuple, ::Val{W}, backend
    ) where {N, W}
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    lane = (li - 1) % W
    IV = W * JUNCTION_ITEM
    nitems = cld(N, IV)
    (isone(gi) && li <= W) && clear_counters!(ctr, c2, JUNCTION_COUNTERS, lane, backend)
    # A wave that starts after the last stage has handed out all its items has nothing to do.
    nlast = isnothing(w3a) ? nitems : stage_items(v3..., Val(W))
    if !count_reached(ctr, isnothing(w3a) ? c0 + DONE_RES : c0 + TAKE_HEAD, nlast, lane, backend)
        junction_stages!(
            y3, h, x, y1, a, w1, fmt1, w3a, w3b, fmt3, act, n1, n2s, scale, post_eps, eps, ctr, err, part, c0, lane, Val(N), v1, v3, Val(W), backend
        )
    end
end

@inline function junction_stages!(
        y3, h, x, y1, a, w1, fmt1, w3a, w3b, fmt3, act, n1, n2s, scale, post_eps, eps, ctr, err, part, c0, lane, ::Val{N}, v1, v3, ::Val{W}, backend
    ) where {N, W}
    IV = W * JUNCTION_ITEM
    nitems = cld(N, IV)
    stage_matvec!(y1, w1, nothing, fmt1, nothing, a, true, ctr, c0 + TAKE_TAIL, c0 + DONE_TAIL, lane, backend, v1..., Val(W))
    n1items = isnothing(w1) ? 0 : stage_items(v1..., Val(W))
    ok = await_count!(ctr, c0 + DONE_TAIL, n1items, err, lane, backend)

    # Each item's sums of y1², x², x·y1n and y1n² (y1n = y1 .* n1), into the four
    # `JUNCTION_MAX_ITEMS`-long regions of `part`: with them both norms are known before x
    # changes, since sum(xn²) = scale² (sum(x²) + 2 s1 sum(x y1n) + s1² sum(y1n²)).
    it = claim_item!(ctr, c0 + TAKE_SQ, nitems, lane, backend)
    while it < nitems
        d = a2 = b = c = 0.0f0
        for k in 0:(JUNCTION_ITEM - 1)
            i = it * IV + k * W + lane + 1
            if i <= N
                yi = y1[i]
                yn = scaled(yi, n1, i)
                xi = x[i]
                d = muladd(yi, yi, d)
                a2 = muladd(xi, xi, a2)
                b = muladd(xi, yn, b)
                c = muladd(yn, yn, c)
            end
        end
        sd, sa, sb, sc = wave_sum(d, Val(W), backend), wave_sum(a2, Val(W), backend), wave_sum(b, Val(W), backend), wave_sum(c, Val(W), backend)
        if iszero(lane)
            part[it + 1] = sd
            part[JUNCTION_MAX_ITEMS + it + 1] = sa
            part[2JUNCTION_MAX_ITEMS + it + 1] = sb
            part[3JUNCTION_MAX_ITEMS + it + 1] = sc
        end
        complete_item!(ctr, c0 + DONE_SQ, lane, backend)
        it = claim_item!(ctr, c0 + TAKE_SQ, nitems, lane, backend)
    end
    ok &= await_count!(ctr, c0 + DONE_SQ, nitems, err, lane, backend)

    # The residual step and the normalized copies together. A wave adds up the partial sums
    # only once it has an item; the combination is in Float64, so that a residual which
    # nearly cancels its update loses no more than the separate launch would.
    it = claim_item!(ctr, c0 + TAKE_RES, nitems, lane, backend)
    if it < nitems
        td = part_total(part, 0, nitems, lane, Val(W), backend)
        ta = part_total(part, JUNCTION_MAX_ITEMS, nitems, lane, Val(W), backend)
        tb = part_total(part, 2JUNCTION_MAX_ITEMS, nitems, lane, Val(W), backend)
        tc = part_total(part, 3JUNCTION_MAX_ITEMS, nitems, lane, Val(W), backend)
        s1 = inv_rms_of(n1, Float32(td), N, post_eps)
        sq = Float64(scale)^2 * (ta + 2 * Float64(s1) * tb + Float64(s1)^2 * tc)
        s2 = Float32(1 / sqrt(sq / N + Float64(eps)))
        while it < nitems
            for k in 0:(JUNCTION_ITEM - 1)
                i = it * IV + k * W + lane + 1
                if i <= N
                    xn = (x[i] + scaled(y1[i] * s1, n1, i)) * scale
                    x[i] = xn
                    store_scaled!(h, xn * s2, n2s, i, i, N, 0, 1, 0)
                end
            end
            complete_item!(ctr, c0 + DONE_RES, lane, backend)
            it = claim_item!(ctr, c0 + TAKE_RES, nitems, lane, backend)
        end
    end
    ok &= await_count!(ctr, c0 + DONE_RES, nitems, err, lane, backend)

    return stage_matvec!(y3, w3a, w3b, fmt3, act, h, ok, ctr, c0 + TAKE_HEAD, 0, lane, backend, v3..., Val(W))
end

"""
    GridSync(to_device)

The counters of the persistent junction kernel for one sequence (`JUNCTION_SLOTS` sets,
used in turn by successive launches, `launches` so far), the error flag a wait that gave
up sets, the residual items' sums of squares, and the grid size chosen per kernel
specialization.
"""
mutable struct GridSync{U, P}
    ctr::U
    err::U
    part::P
    launches::Int
    groups::Dict{Any, Int}
end

GridSync(to_device) = GridSync(
    to_device(zeros(UInt32, JUNCTION_SLOTS * JUNCTION_COUNTERS * COUNTER_STRIDE)), to_device(zeros(UInt32, 1)),
    to_device(zeros(Float32, 4JUNCTION_MAX_ITEMS)), 0, Dict{Any, Int}()
)

# A block without a last matvec (its middle wrote the output) has nothing for the residual
# step to follow within the kernel, and its junction runs as separate launches.
junction!(g::GridSync, st::ModelState, m::Model, s::Sublayer, a, nxt) =
    isnothing(tail_weight(s.block)) ? junction!(nothing, st, m, s, a, nxt) :
    junction!(g, head_output(st, nxt), st.h, st.x, st.o, a, tail_weight(s.block), head(nxt), s.post, nxt.pre, s.scale, m.eps; post_eps = post_norm_eps(s, m))

# The weights of a block's first operation, for the kernel's last stage.
head_weights(op::Matvec) = (op.w, nothing, nothing)
head_weights(op::GatedMatvec) = (op.gate, op.up, op.act)
head_weights(::Nothing) = (nothing, nothing, nothing)

# A matvec stage's sizes as type parameters.
phase_sizes(::Nothing, wb, backend) = (Val(0), Val(0), Val(1), Val(1), Val(1))
phase_sizes(w::QWeight, wb, backend) =
    (Val(w.K), Val(w.M), map(Val, tiling(chunks_per_block(w.fmt) * (w.K ÷ block_elems(w.fmt)), backend))..., Val(item_rows(w, wb)))
# Rows per segment in one item of a matvec stage (one for a gate/up pair).
item_rows(w, wb) = isnothing(wb) ? 2 : 1
# Workgroups launched, from the occupancy the backend reports.
junction_groups(per_mp, mps) = mps * clamp(per_mp, 1, JUNCTION_MAX_GROUPS_PER_MP)

data_or_nothing(w::QWeight) = w.data
data_or_nothing(::Nothing) = nothing
fmt_or_nothing(w::QWeight) = w.fmt
fmt_or_nothing(::Nothing) = nothing

function junction!(g::GridSync, y3, h, x, y1, a, w1, op, n1, n2, scale, eps; post_eps = eps)
    w3a, w3b, act = head_weights(op)
    n2s = n2 isa Tuple ? n2 : (n2,)
    N = length(x)
    length(y1) >= N && length(h) >= N * length(n2s) ||
        throw(DimensionMismatch(lazy"buffers too short for $N values: y1 has $(length(y1)), h $(length(h)) for $(length(n2s)) copies"))
    isnothing(w1) || (w1.M == N && length(a) >= w1.K) ||
        throw(DimensionMismatch(lazy"the last matvec gives $(w1.M) values for x of $N, or its input has $(length(a)) < $(w1.K)"))
    isnothing(w3a) || (w3a.K == N && length(y3) >= w3a.M) ||
        throw(DimensionMismatch(lazy"the next operation takes $(w3a.K) values for x of $N, or its output has $(length(y3)) < $(w3a.M)"))
    isnothing(w3b) || check_weight_eltype(w3a.fmt, w3a.data, w3b.data)
    backend = get_backend(x)
    W = default_reduction_width(backend)
    nitems = cld(N, W * JUNCTION_ITEM)
    nitems <= JUNCTION_MAX_ITEMS ||
        throw(ArgumentError(lazy"$N values make $nitems residual items, more than $JUNCTION_MAX_ITEMS"))
    slot = g.launches % JUNCTION_SLOTS
    c0 = slot * JUNCTION_COUNTERS + 1
    c2 = (slot + 2) % JUNCTION_SLOTS * JUNCTION_COUNTERS + 1
    kern = junction_kernel!(backend, JUNCTION_WG)
    args = (
        y3, h, x, y1, a, data_or_nothing(w1), fmt_or_nothing(w1), data_or_nothing(w3a), data_or_nothing(w3b), fmt_or_nothing(w3a), act,
        n1, n2s, Float32(scale), Float32(post_eps), Float32(eps), g.ctr, g.err, g.part, c0, c2, Val(N), phase_sizes(w1, nothing, backend), phase_sizes(w3a, w3b, backend),
        Val(W), backend,
    )
    ng = get!(g.groups, typeof(args)) do
        per_mp, mps = resident_groups(kern, args, JUNCTION_WG)
        junction_groups(per_mp, mps)
    end
    g.launches += 1
    kern(args...; ndrange = JUNCTION_WG * ng)
    return nothing
end

# Throws if a junction kernel since the last check gave up waiting for a stage, after
# resetting the counters.
function check_sync!(g::GridSync)
    iszero(only(Array(g.err))) && return nothing
    fill!(g.ctr, 0)
    fill!(g.err, 0)
    g.launches = 0
    throw(ErrorException("a persistent junction kernel gave up waiting for a stage to complete; the logits of that step contain NaN"))
end
check_sync!(::Nothing) = nothing
