# The matrix product of a weight with a few activation vectors (up to `COLS_MAX`), for
# chunks of a few tokens. `cols_lanes` lanes share each row, and a lane takes `cols_rows`
# rows of the weight: it unpacks the quantized values of its chunk of each row once and
# multiplies them into every column's sum, loading each activation once for all the rows, so
# the weights are read and unpacked once whatever the number of columns and the activations
# are read once per `cols_rows` rows. A
# value is formed as `alpha * q + beta` (the sub-group's scale and minimum with the
# super-scales folded in) before the multiply-add, not as `matvec_gather!` forms its dot
# products, so the sums differ from its by float rounding.

const COLS_MAX = 8
# Chunks of up to `SHORT_MAX` positions (a speculative verification block) take `prefill!`'s short route:
# recorded and replayed launches, `attention!` `COLS_MAX` positions per launch, and every position's
# logits by `cols_project!`. Their other products take `matmul!` beyond `COLS_MAX` positions, or
# `cols_project!` on a backend without `has_chunk_matmul`.
const SHORT_MAX = 16
# Lanes sharing a row, at most the reduction width. A Q4_K or Q5_K chunk spans 64 contiguous
# activations and a Q8_0 chunk 32, so each lane of a row reads activations from a cache line
# of its own; with few lanes per row, the lanes of a wavefront (on other rows) read the same
# lines. With 32 lanes per row the activation loads, not the weights, bound the product of 3
# or more columns.
# FQ4_G256's chunks are Q4_K's 64 values, so it takes Q4_K's settings here, unmeasured.
cols_lanes(::Union{Q4KFormat, Q5KFormat, FQ4_G256Format}) = 4
cols_lanes(::Q8_0Format) = 8
cols_lanes(fmt) = typemax(Int)
# Rows per lane for `T` columns. Each adds `T` sums and a fetched chunk to the lane's
# registers and shares the lane's activation loads. A lane keeps at most 16 sums: with 24 or
# more the kernel allocates its tuples of sums on the heap.
# The rows per lane of the other formats depend on `T`, and the segments per row (`split_segments`) on the rows per
# lane, so a column's sums are added in an order that depends on how many columns share the launch: the same column
# in chunks of different sizes can differ in its last bits, within the product's rounding bound.
cols_rows(::Union{Q4KFormat, Q5KFormat, FQ4_G256Format, Q8_0Format}, T) = 2
cols_rows(fmt, T) = clamp(16 ÷ T, 1, 4)
# Lanes below which the rows' chunks are split among segments (`split_segments`).
cols_split_lanes(::Union{Q4KFormat, Q5KFormat, FQ4_G256Format, Q8_0Format}) = 1 << 14
cols_split_lanes(fmt) = SPLIT_LANES
# Whether a chunk's products are summed apart before they are added to the lane's sums. With
# few lanes per row a lane adds a long run of chunks, and adding each product to its sums
# directly rounds the result two to three times as far from the exact product as
# `matvec_gather!` does; summed apart it rounds no farther.
sums_apart(fmt) = cols_lanes(fmt) < 32

@inline raw_value(::Union{AffineMin, Offset, ScaledOffset}, q) = Float32(q)
@inline raw_value(rule::Union{Signed8, Plain, Table, IQ1Delta}, q) = elem_value(rule, q)

# A sub-group's value is `alpha * raw + beta`.
@inline value_affine(::AffineMin, d, dmin, sc, mn) = (d * sc, -(dmin * mn))
@inline value_affine(::Offset{C}, d, dmin, sc, mn) where {C} = (d * sc, -(Float32(C) * (d * sc)))
@inline value_affine(::ScaledOffset, d, o, sc, mn) = (d * sc, (d * sc) * o)
@inline value_affine(::Union{Signed8, Plain, Table, IQ1Delta}, d, dmin, sc, mn) = (d * sc, 0.0f0)

# Sub-group `s`'s `(alpha, beta)` of a fetched chunk.
@inline function sub_affine(rule, fetched, s)
    (d, dmin), scmn, _ = fetched
    sc, mn = scmn[s + 1]
    return value_affine(rule, d, dmin, sc, mn)
end

# Byte `b` of word `wi` of sub-group `s` of a fetched chunk, as a value.
@inline element_value(fmt, rule, fetched, ab, s, wi, b) =
    muladd(ab[1], raw_value(rule, gather_byte(fmt, group_word(fmt, fetched[3], s, wi), s, b)), ab[2])

# The sums `acc` (a tuple per row of one per column) after one more element: its value in
# each row, `vs`, times each column's activation, `xv`.
@inline fma_rows(acc::NTuple{R}, vs::NTuple{R}, xv) where {R} = ntuple(i -> fma_row(acc[i], vs[i], xv), Val(R))
@inline fma_row(acc::NTuple{T}, v, xv::NTuple{T}) where {T} = ntuple(t -> muladd(v, xv[t], acc[t]), Val(T))

# The sums after the products of one fetched chunk per row with the activations at `xbase`
# (`K` values between columns).
@inline function chunk_dots(fmt::AbstractQuantFormat, fetched::NTuple{R}, xp, xbase, K, acc::NTuple{R, NTuple{T, Float32}}) where {R, T}
    rule = value_rule(fmt)
    nwp = words_per_subgroup(fmt)
    epw = elems_per_word(fmt)
    part = sums_apart(fmt) ? ntuple(_ -> zero_tuple(Val(T)), Val(R)) : acc
    # Unrolled, so that the fetched words are indexed by constants and stay in registers: NVPTX leaves these loops
    # rolled and reads the words from local memory (Q4_K 3072 × 3072 at one column: 24.4 µs rolled, 18.4 unrolled).
    KernelAbstractions.Extras.@unroll for s in 0:(nsubgroups(fmt) - 1)
        abs = map(f -> sub_affine(rule, f, s), fetched)
        xoff = xbase + s * subgroup_xstride(fmt)
        KernelAbstractions.Extras.@unroll for wi in 0:(nwp - 1)
            KernelAbstractions.Extras.@unroll for b in 0:(epw - 1)
                vs = map((f, ab) -> element_value(fmt, rule, f, ab, s, wi, b), fetched, abs)
                xv = ntuple(t -> xload(xp, xoff + wi * epw + b + 1 + (t - 1) * K), Val(T))
                part = fma_rows(part, vs, xv)
            end
        end
    end
    return sums_apart(fmt) ? map((a, p) -> map(+, a, p), acc, part) : part
end

# Whether `col_dots` keeps its loop over chunks rolled. LLVM unrolls FQ4_G256's and Q8_0's fully, which on the
# R9700 takes 256 VGPRs and spills (at K = 6656, T = 8: FQ4 31 KB of scratch, 14 ms instead of 0.4 and 43 s to
# compile; Q8_0 20 KB, 13.3 ms instead of 0.69). Rolled, BF16 and IQ3_S at T = 8 are 1.7-2.2 times slower, so the
# formats that keep it rolled are listed one by one. The order of every sum is the same either way.
rolled_chunks(fmt) = false
rolled_chunks(::Union{FQ4_G256Format, Q8_0Format}) = true

@inline function col_rep(fmt, w, xp, rows, r0, M, NSB, K, lane, L, acc)
    lane < L || return acc
    j, xbase = chunk_at(fmt, 0, r0, M, NSB, 0, 0, lane)[2:3]
    cur = map(r -> chunk_fetch(fmt, w, chunk_at(fmt, 0, r, M, NSB, 0, 0, lane)[1], j), rows)
    return chunk_dots(fmt, cur, xp, xbase, K, acc)
end

# Rows `r0 .+ (0:R-1)`'s dot products with `T` activation vectors. A lane fetches a chunk of
# each row only when it multiplies it: holding the next chunks too leaves too few registers.
@inline function col_dots(fmt::AbstractQuantFormat, w, x, r0, M, NSB, K, ::Val{R}, ::Val{T}, plane, Lphys, L, nreps) where {R, T}
    xp = reinterpret(Core.LLVMPtr{Float32, 1}, pointer(x))
    rows = ntuple(i -> min(r0 + i - 1, M - 1), Val(R))
    acc = ntuple(_ -> ntuple(_ -> 0.0f0, Val(T)), Val(R))
    if rolled_chunks(fmt)
        KernelAbstractions.Extras.@unroll 1 for rep in 0:(nreps - 1)
            acc = col_rep(fmt, w, xp, rows, r0, M, NSB, K, plane + rep * Lphys, L, acc)
        end
    else
        for rep in 0:(nreps - 1)
            acc = col_rep(fmt, w, xp, rows, r0, M, NSB, K, plane + rep * Lphys, L, acc)
        end
    end
    return acc
end

@inline flatten_rows(acc::NTuple{R}) where {R} = foldl((a, b) -> (a..., b...), acc)

@kernel function mv_cols!(y, w, x, fmt, ldy, yoff, ::Val{Kv}, ::Val{Mv}, ::Val{T}, ::Val{Lpv}, ::Val{NRv}, ::Val{WGv}, ::Val{R}, ::Val{SK}, backend) where {Kv, Mv, T, Lpv, NRv, WGv, R, SK}
    K = Kv; M = Mv; Lphys = Lpv; WG = WGv
    NSB = K ÷ block_elems(fmt)
    L = chunks_per_block(fmt) * NSB
    rowgroups = WG ÷ Lphys ÷ SK
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    wv, plane = divrem(li - 1, Lphys)
    rslot, seg = divrem(wv, SK)
    r0 = ((gi - 1) * rowgroups + rslot) * R
    buf = @localmem Float32 (WGv,)
    part = @localmem Float32 (WGv ÷ Lpv * R * T,)
    accs = r0 < M ? flatten_rows(col_dots(fmt, w, x, r0, M, NSB, K, Val(R), Val(T), seg * Lphys + plane, Lphys * SK, L, NRv)) : zero_tuple(Val(R * T))
    accs = reduce_each(buf, li, plane, Lphys, accs, backend)
    accs = combine_segments!(part, wv, rslot, plane, accs, Val(SK))
    if iszero(plane) && iszero(seg)
        store_cols!(y, ldy, yoff, r0, M, accs, Val(T))
    end
end

# `accs` holds row after row of `T` columns' sums.
@inline function store_cols!(y, ldy, yoff, r0, M, accs::NTuple{N}, ::Val{T}) where {N, T}
    ntuple(Val(N)) do k
        i, t = divrem(k - 1, T)
        r = r0 + i
        r < M && (y[t * ldy + yoff + r + 1] = accs[k])
        nothing
    end
    return nothing
end

# The launch of `matvec_cols!` for `T` columns of a `K × M`-weight: `L` chunks per row, `Lphys` lanes per row segment, `R`
# rows per lane and `SK` segments per row.
function cols_schedule(fmt, K, M, T, backend)
    L = chunks_per_block(fmt) * (K ÷ block_elems(fmt))
    Lphys = min(cols_lanes(fmt), tiling(L, backend)[1])
    WG = workgroup(fmt)
    R = cols_rows(fmt, T)
    return (; L, Lphys, WG, R, SK = split_segments(M, R, 1, Lphys, L, WG, cols_split_lanes(fmt)))
end

"""
    matvec_cols!(y, w::QWeight, x, T; ldy = w.M, yoff = 0) -> y

`y[(t - 1) * ldy + yoff + r] = (W x_t)[r]` for the `T <= COLS_MAX` activation vectors
`x_t = x[(t - 1) * w.K .+ (1:w.K)]`: the products `matvec!` gives, up to float rounding. The order of a column's sums, and so
its rounding, depends on `T` (`cols_schedule`).
"""
function matvec_cols!(y::DenseVec{Float32}, w::QWeight, x::DenseVec{Float32}, T::Integer; ldy::Integer = w.M, yoff::Integer = 0)
    (; fmt, K, M) = w
    0 < T <= COLS_MAX || throw(ArgumentError(lazy"$T columns are not in 1:$COLS_MAX"))
    ldy >= M && yoff >= 0 && length(y) >= (T - 1) * ldy + yoff + M ||
        throw(ArgumentError(lazy"y has $(length(y)) values; $T columns of M = $M at ldy = $ldy, yoff = $yoff need $((T - 1) * ldy + yoff + M)"))
    check_matvec_args(K, M, K, T, length(w.data) * sizeof(eltype(w.data)), block_bytes(fmt), block_elems(fmt), length(x), T * M) == 1 ||
        throw(ArgumentError("matvec_cols! takes a weight of one matrix"))
    backend = get_backend(w.data)
    (; L, Lphys, WG, R, SK) = cols_schedule(fmt, K, M, T, backend)
    nreps = cld(L, Lphys * SK)
    groups = padded_groups(cld(M, WG ÷ Lphys ÷ SK * R), WG)
    check_workgroup_memory("mv_cols!", 4 * (WG + WG ÷ Lphys * R * Int(T)), backend)
    mv_cols!(backend, WG)(y, w.data, x, fmt, Int(ldy), Int(yoff), Val(K), Val(M), Val(Int(T)), Val(Lphys), Val(nreps), Val(WG), Val(R), Val(SK), backend; ndrange = groups * WG)
    return y
end

# `y[(t - 1) * ldy + yoff + r] = (W x_t)[r]` for any number `T` of columns of `x`, `COLS_MAX` columns
# per `matvec_cols!` launch from the first. A column's sum order depends on its launch's column count only
# through the launch's schedule (`cols_schedule`: rows per lane and segments per row). Where the schedule is the
# same for every column count, a column's product equals the one a launch of fewer columns gives it, bit for
# bit; elsewhere they may differ in the last bits. The generic schedules keep it the same for Q4_K, Q5_K and
# Q8_0 (constant `cols_rows`); the CUDA extension's schedules for Q4_K and Q6_K split rows into fewer segments
# above one column.
function cols_project!(y, w::QWeight, x, T; ldy = w.M, yoff = 0)
    for t0 in 0:COLS_MAX:(T - 1)
        nc = min(COLS_MAX, T - t0)
        matvec_cols!(view(y, (t0 * ldy + 1):length(y)), w, view(x, (t0 * w.K + 1):((t0 + nc) * w.K)), nc; ldy, yoff)
    end
    return y
end
