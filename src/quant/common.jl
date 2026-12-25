# A contiguous, one-based 1-D view of an `Array`: the `SubArray` that `view(a, range)` gives on
# the CPU. A view of a device array is itself a device array, so it needs no entry here.
const ArrayView{T} = SubArray{T, 1, <:Array, <:Tuple{Union{UnitRange{Int}, Base.OneTo{Int}}}, true}

# A dense vector, or a contiguous view of an `Array`. The kernels read through raw `pointer`
# arithmetic that assumes contiguous storage starting at index 1.
const DenseVec{T} = Union{DenseVector{T}, ArrayView{T}}

# Extends KernelAbstractions' internal POCL adaptor so that a contiguous view of an `Array`
# reaches a CPU kernel as a device vector over the view's own elements, as the `Array` itself
# does; Adapt's default wraps the parent's device array in a `SubArray`, which the kernel
# compiler cannot lower. Depends on non-public KernelAbstractions names (`POCL.KernelAdaptor`,
# `POCL.CLDeviceArray`, `POCL.AS`), present in KernelAbstractions 0.10.1 through 0.10.9.
function Adapt.adapt_structure(::KernelAbstractions.POCL.KernelAdaptor, v::ArrayView{T}) where {T}
    isbitstype(T) || throw(ArgumentError(lazy"a view of an Array of $T cannot be passed to a CPU kernel"))
    ptr = reinterpret(Core.LLVMPtr{T, KernelAbstractions.POCL.AS.CrossWorkgroup}, pointer(v))
    return KernelAbstractions.POCL.CLDeviceArray{T, 1, KernelAbstractions.POCL.AS.CrossWorkgroup}(size(v), ptr)
end

# The widest cross-lane reduction group this package assumes without any vendor-specific
# knowledge of a GPU's real subgroup/wavefront width. A backend extension (e.g.
# `ext/AnviLLMAMDGPUExt.jl`, which activates only once that vendor's package is loaded —
# `AMDGPU` is a weak dependency, not an ordinary one) overrides this for its own
# `KernelAbstractions.Backend` type with the hardware's actual queried value; this generic
# fallback is a safe default shared by every real GPU vendor's common subgroup sizes (32
# on AMD RDNA and NVIDIA warps alike).
@inline default_reduction_width(::KernelAbstractions.Backend) = 32

# A row's logical chunk count `L` need not be a power of two or fit in one reduction
# group — e.g. a 5120-wide hidden dimension gives 80 Q4_K chunks per row. `Lphys` is the
# physical group width used for the shared-memory tree reduction: capped at `backend`'s
# reduction width and rounded up to a power of two so the halving reduction stays valid
# and never spans more lanes than one workgroup segment holds. `nreps` is how many
# logical chunks each physical lane folds in before that reduction.
@inline function tiling(L, backend)
    width = default_reduction_width(backend)
    Lphys = min(width, nextpow(2, L))
    nreps = cld(L, Lphys)
    return Lphys, nreps
end

# Workgroup count `gx` (of `WG` threads each), padded so the x-dimension thread count is not
# within 2048 threads at or below a multiple of 65536: on gfx1201 with ROCm 7.1 such a
# one-slot dispatch takes over 20 µs whatever its work, which a plain HIP C++ kernel
# reproduces (bench/remeasure/dispatch_band.hip). The padding groups' rows are past `M`,
# so they do nothing.
function padded_groups(gx, WG)
    total = gx * WG
    edge = 65536 * cld(total, 65536)
    return edge - total < 2048 ? edge ÷ WG + 1 : gx
end

# Host-side validation of one matvec launch's shape arguments, run before any grid size
# or kernel argument is derived from them. The kernels assume whole quantization blocks of
# `blockelems` values (`K ÷ blockelems` per weight row) and 16-byte-aligned activation rows
# (`xstride` in units of 4 floats), and they read the weights and activations through
# unchecked vector loads, so every array's length is checked here against the span the
# launch touches. `wbytes` is the weight buffer's size in bytes and `blockbytes` the
# on-disk size of one block. Returns the number of expert matrices the weight buffer holds.
function check_matvec_args(K, M, xstride, nu, wbytes, blockbytes, blockelems, xlen, ylen)
    M > 0 || throw(ArgumentError(lazy"M = $M must be positive"))
    xstride >= 0 && iszero(xstride % 4) ||
        throw(ArgumentError(lazy"xstride = $xstride must be a non-negative multiple of 4 (activation rows are read as 16-byte vectors)"))
    nu >= 1 || throw(ArgumentError(lazy"ids must select at least one expert slot, got $nu"))
    ne = expert_count(K, M, wbytes, blockbytes, blockelems)
    xneed = (nu - 1) * xstride + K
    xlen >= xneed ||
        throw(ArgumentError(lazy"x has $xlen values but $nu slots at xstride = $xstride with K = $K read $xneed"))
    ylen >= nu * M ||
        throw(ArgumentError(lazy"y has $ylen values but $nu slots × M = $M need $(nu * M)"))
    return ne
end

# Number of `M × K` expert matrices in a weight buffer of `wbytes` bytes whose rows are
# `K ÷ blockelems` blocks of `blockbytes` each.
function expert_count(K, M, wbytes, blockbytes, blockelems)
    K > 0 && iszero(K % blockelems) ||
        throw(ArgumentError(lazy"K = $K must be a positive multiple of $blockelems (one quantization block)"))
    M > 0 || throw(ArgumentError(lazy"M = $M must be positive"))
    expert_bytes = M * (K ÷ blockelems) * blockbytes
    wbytes > 0 && iszero(wbytes % expert_bytes) ||
        throw(ArgumentError(lazy"weight buffer of $wbytes bytes is not a whole number of (M = $M) × (K = $K) expert matrices of $expert_bytes bytes"))
    return wbytes ÷ expert_bytes
end


# The routing-weight-fused launches also take `ystage`, room for one `M`-row per slot, which
# the kernel does not need (it sums the slots within the launch), and write `yout`.
function check_routed_args(nu, M, rwlen, ystagelen, youtlen)
    rwlen >= nu || throw(ArgumentError(lazy"rw has $rwlen routing weights but ids has $nu slots"))
    ystagelen >= nu * M ||
        throw(ArgumentError(lazy"ystage has $ystagelen values but $nu slots × M = $M need $(nu * M)"))
    youtlen >= M || throw(ArgumentError(lazy"yout has $youtlen values but M = $M"))
    return nothing
end

# Reduction of `acc` across the `Lphys`-wide lane segment the calling lane belongs to,
# dispatched on `backend` so a vendor extension can override it with a hardware shuffle
# instruction (see `ext/AnviLLMAMDGPUExt.jl`) while this generic method stays correct for
# any `KernelAbstractions` backend with no such primitive. `li` is this lane's 1-based
# local-linear index, `plane` its 0-based position within its own `Lphys`-wide segment.
# Every lane must call this with its own `acc`, including lanes whose row is out of bounds
# (pass `acc = 0.0f0`) — the generic path's `@synchronize` barrier requires every lane in
# the workgroup to reach it, so none may return early before calling this. The return
# value is only the correctly-reduced segment total for the lane with `plane == 0`; every
# other lane's return value is unspecified.
@inline function tree_reduce!(buf, li, plane, Lphys, acc, ::KernelAbstractions.Backend)
    buf[li] = acc
    @synchronize
    o = Lphys ÷ 2
    while o >= 1
        if plane < o
            buf[li] += buf[li + o]
        end
        @synchronize
        o ÷= 2
    end
    return buf[li]
end

# y[slot*M+r+1] = sum_k W[ids[slot]][r,k]*x[k,slot] for every (row, slot) the launching
# grid covers. `xstride == 0` broadcasts one activation vector to every slot; `xstride ==
# K` gives each slot its own activation row (e.g. after an upstream per-slot gather). A
# non-expert tensor is the NE=1 case: `ids` has one entry, 0. Each group of `SK`
# `Lphys`-lane segments computes `R` consecutive rows: segment `seg` takes every `SK`-th
# run of `Lphys` chunks (split-K, for matrices with too few rows to fill the device), and
# each activation value is loaded once for all `R` rows.
@kernel function mv_id!(y, w, x, ids, fmt, ::Val{Kv}, ::Val{Mv}, ::Val{XSv}, ::Val{Lpv}, ::Val{NRv}, ::Val{WGv}, ::Val{R}, ::Val{SK}, ::Val{PF}, backend) where {Kv, Mv, XSv, Lpv, NRv, WGv, R, SK, PF}
    K = Kv; M = Mv; XSTRIDE = XSv; Lphys = Lpv; nreps = NRv; WG = WGv
    NSB = K ÷ block_elems(fmt)
    L = chunks_per_block(fmt) * NSB
    rowgroups = WG ÷ Lphys ÷ SK

    li = @index(Local, Linear)
    gi, gj = @index(Group, NTuple)
    tid = li - 1
    slot = gj - 1
    wv, plane = divrem(tid, Lphys)
    rslot, seg = divrem(wv, SK)
    r0 = ((gi - 1) * rowgroups + rslot) * R

    # `@kernel` hoists `@localmem` above the body's other statements, so the size must be
    # the type parameter itself, not the local `WG`.
    buf = @localmem Float32 (WGv,)
    part = @localmem Float32 (WGv,)
    accs = r0 < M ? row_dots(fmt, w, x, Int(ids[slot + 1]), r0, Val(R), M, NSB, XSTRIDE, slot, seg * Lphys + plane, Lphys * SK, L, Val(nreps), Val(PF)) : zero_tuple(Val(R))
    accs = reduce_each(buf, li, plane, Lphys, accs, backend)
    accs = combine_segments!(part, wv, rslot, plane, accs, Val(SK))
    if iszero(plane) && iszero(seg)
        store_rows!(y, slot * M, r0, M, accs)
    end
end

@inline zero_tuple(::Val{R}) where {R} = ntuple(_ -> 0.0f0, Val(R))
@inline reduce_each(buf, li, plane, Lphys, accs::Tuple, backend) = map(a -> tree_reduce!(buf, li, plane, Lphys, a, backend), accs)
# The sums of a row group's `SK` segments, through workgroup memory (`part`, `R` values per
# segment); with one segment, the segment's own.
@inline combine_segments!(part, wv, rslot, plane, accs::NTuple{R}, ::Val{1}) where {R} = accs
@inline function combine_segments!(part, wv, rslot, plane, accs::NTuple{R}, ::Val{SK}) where {R, SK}
    if iszero(plane)
        ntuple(i -> (part[wv * R + i] = accs[i]; nothing), Val(R))
    end
    @synchronize
    return ntuple(i -> sum(ntuple(s -> part[(rslot * SK + s - 1) * R + i], Val(SK))), Val(R))
end
# y[off + r + 1] = accs[r - r0 + 1] for the rows r0, r0 + 1, ... below M.
@inline function store_rows!(y, off, r0, M, accs::NTuple{R}) where {R}
    ntuple(Val(R)) do i
        r = r0 + i - 1
        r < M && (y[off + r + 1] = accs[i])
        nothing
    end
    return nothing
end

# Rows each segment computes in one pass over the activations (`mv_id!`'s `R`); formats
# where sharing those reads pays define their own method (contracts.jl).
rows_per_segment(fmt, K, M, nu) = 1
# The rows on `backend`: `rows_per_segment(fmt, K, M, nu)` unless the backend's extension
# defines a method.
rows_per_segment(fmt, K, M, nu, backend) = rows_per_segment(fmt, K, M, nu)

# Lanes sharing each row (`mv_id!`'s `Lphys`, capped at the reduction width); formats whose
# products run faster with fewer define their own method (contracts.jl). Below the
# reduction width a lane reads the activations of a run of chunks while lanes on other rows
# of its wavefront read the same lines, and it fetches each chunk only when it multiplies it,
# leaving the registers to its `R` rows.
mv_lanes(fmt, K::Integer, nu::Integer) = typemax(Int)
mv2_lanes(fmt, nu) = typemax(Int)
# The lanes on `backend`: `mv_lanes(fmt, K, nu)` and `mv2_lanes(fmt, nu)` unless the backend's
# extension defines a method.
mv_lanes(fmt, K::Integer, nu::Integer, backend) = mv_lanes(fmt, K, nu)
mv2_lanes(fmt, nu, backend) = mv2_lanes(fmt, nu)

# Segments sharing each row (`mv_id!`'s `SK`): doubled while the launch would keep fewer
# than `target` lanes busy and each segment still has chunks of its own.
const SPLIT_LANES = 1 << 15
function split_segments(M, R, nu, Lphys, L, WG, target = SPLIT_LANES)
    lanes = cld(M, R) * nu * Lphys
    sk = 1
    while 2sk <= WG ÷ Lphys && lanes * sk < target && Lphys * 2sk <= L
        sk *= 2
    end
    return sk
end

# The launch wrappers take `DenseVec`s: the kernels read `w` and `x` through raw
# `pointer` arithmetic that assumes contiguous, 1-based storage, which is what `DenseArray`
# promises (`ROCArray`, `CuArray`, `Array`) and what a view or offset-axes wrapper does not.
# single_matvec!(fmt, y, w, x, ids, K, M, backend) -> Bool: a backend's own kernel for
# `launch_mv_id!` with one slot (`ids` of length 1, the slot's expert `ids[1]`), or `false`
# where it has none for these arguments.
single_matvec!(fmt, y, w, x, ids, K, M, backend) = false

# The launch of `mv_id!` for `nu` slots of a `K × M`-weight: `L` chunks per row, the reduction `width`, `Lphys` lanes per row
# segment, `R` rows per lane and `SK` segments per row.
function mv_schedule(fmt, K, M, nu, backend)
    L = chunks_per_block(fmt) * (K ÷ block_elems(fmt))
    width, _ = tiling(L, backend)
    Lphys = min(mv_lanes(fmt, K, nu, backend), width)
    WG = workgroup(fmt)
    R = rows_per_segment(fmt, K, M, nu, backend)
    SK = split_segments(M, R, nu, Lphys, L, WG, Lphys < width ? cols_split_lanes(fmt) : SPLIT_LANES)
    return (; L, width, Lphys, WG, R, SK)
end

function launch_mv_id!(fmt, y::DenseVec{Float32}, w::DenseVec, x::DenseVec{Float32}, ids::DenseVec{<:Integer}, K, M, xstride)
    nu = length(ids)
    check_matvec_args(K, M, xstride, nu, length(w) * sizeof(eltype(w)), block_bytes(fmt), block_elems(fmt), length(x), length(y))
    L = chunks_per_block(fmt) * (K ÷ block_elems(fmt))
    backend = KernelAbstractions.get_backend(w)
    single_matvec!(fmt, y, w, x, ids, K, M, backend) && return nothing
    (; width, Lphys, WG, R, SK) = mv_schedule(fmt, K, M, nu, backend)
    # `combine_segments!` stores `R` sums per segment in `WG` values of workgroup memory.
    SK == 1 || R <= Lphys || throw(ArgumentError(lazy"$R rows per lane exceed the $Lphys lanes of a segment, with $SK segments per row"))
    nreps = cld(L, Lphys * SK)
    rows_per_wg = WG ÷ Lphys ÷ SK * R
    gx = padded_groups(cld(M, rows_per_wg), WG)
    kern = mv_id!(backend, (WG, 1))
    kern(y, w, x, ids, fmt, Val(K), Val(M), Val(xstride), Val(Lphys), Val(nreps), Val(WG), Val(R), Val(SK), Val(Lphys == width), backend; ndrange = (gx * WG, nu))
    return nothing
end

# Gate and up projections share one input activation and one expert selection; loading x
# once per lane and computing both dot products in the same dispatch avoids a second,
# otherwise-identical pass over the same activations. With `epi === nothing` the two dot
# products go to `y1` and `y2`; otherwise `epi(dot1, dot2)` goes to `y1` (a gated
# activation, `y2` unused). `halves` (`expert_pair`) says where slot `s`'s two matrices are.
# Each `Lphys`-lane segment computes `R` consecutive rows of both matrices (`mv_id!`'s
# `rows_per_segment` and `mv2_lanes`, for a single slot).
@kernel function mv_id2!(y1, y2, w1, w2, x, ids, fmt, epi, halves, ::Val{Kv}, ::Val{Mv}, ::Val{XSv}, ::Val{Lpv}, ::Val{NRv}, ::Val{WGv}, ::Val{R}, backend) where {Kv, Mv, XSv, Lpv, NRv, WGv, R}
    K = Kv; M = Mv; XSTRIDE = XSv; Lphys = Lpv; nreps = NRv; WG = WGv
    NSB = K ÷ block_elems(fmt)
    L = chunks_per_block(fmt) * NSB
    rows_per_wg = WG ÷ Lphys

    li = @index(Local, Linear)
    gi, gj = @index(Group, NTuple)
    tid = li - 1
    slot = gj - 1
    rloc, plane = divrem(tid, Lphys)
    r = ((gi - 1) * rows_per_wg + rloc) * R

    buf = @localmem Float32 (WGv,)
    e1, e2 = expert_pair(halves, Int(ids[slot + 1]))
    accs = r < M ? pair_dots(Val(R), fmt, w1, w2, x, e1, e2, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps) : zero_tuple(Val(2R))
    sums = reduce_each(buf, li, plane, Lphys, accs, backend)
    if iszero(plane)
        ntuple(Val(R)) do i
            r + i - 1 < M && store2!(epi, y1, y2, slot * M + r + i, sums[i], sums[R + i])
            nothing
        end
    end
end

# The experts of `w1` and of `w2` that slot `s`, routed to expert `e`, multiplies: `e` of each
# (`Val(false)`), or, with each expert's two matrices stacked in one buffer that is then read
# as experts of half the rows (`Val(true)`), its first and second halves.
@inline expert_pair(::Val{false}, e) = (e, e)
@inline expert_pair(::Val{true}, e) = (2e, 2e + 1)

# Row `r` of each matrix, or rows `r .+ (0:R-1)` of the first and then of the second.
@inline pair_dots(::Val{1}, fmt, w1, w2, x, e1, e2, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps) =
    row_dot2(fmt, w1, w2, x, e1, e2, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)
@inline pair_dots(::Val{R}, fmt, w1, w2, x, e1, e2, r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps) where {R} =
    row_dots2_each(fmt, w1, w2, x, e1, e2, r, Val(R), M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps)

@inline function store2!(::Nothing, y1, y2, i, a, b)
    y1[i] = a
    y2[i] = b
    return nothing
end
@inline function store2!(epi, y1, y2, i, a, b)
    y1[i] = epi(a, b)
    return nothing
end

# pair_matvec!(fmt, y1, y2, w1, w2, x, ids, K, M, epi, halves, backend) -> Bool: a backend's
# own kernel for `launch_mv_id2!` with one slot, or `false` where it has none for these
# arguments.
pair_matvec!(fmt, y1, y2, w1, w2, x, ids, K, M, epi, halves, backend) = false

function launch_mv_id2!(fmt, y1::DenseVec{Float32}, y2::DenseVec{Float32}, w1::DenseVec, w2::DenseVec, x::DenseVec{Float32}, ids::DenseVec{<:Integer}, K, M, xstride, epi = nothing, halves::Val = Val(false))
    nu = length(ids)
    check_matvec_args(K, M, xstride, nu, length(w1) * sizeof(eltype(w1)), block_bytes(fmt), block_elems(fmt), length(x), length(y1))
    length(w2) == length(w1) ||
        throw(ArgumentError(lazy"the two weight buffers must hold the same experts: $(length(w1)) vs $(length(w2)) words"))
    length(y2) >= nu * M ||
        throw(ArgumentError(lazy"y2 has $(length(y2)) values but $nu slots × M = $M need $(nu * M)"))
    L = chunks_per_block(fmt) * (K ÷ block_elems(fmt))
    backend = KernelAbstractions.get_backend(w1)
    pair_matvec!(fmt, y1, y2, w1, w2, x, ids, K, M, epi, halves, backend) && return nothing
    width, wreps = tiling(L, backend)
    # `mv2_lanes` lanes per row, each fetching its chunks as it multiplies them for
    # `rows_per_segment` rows of each matrix (`row_dots2_each`), when the matrices have rows
    # enough to keep `cols_split_lanes` lanes busy without splitting K.
    R = rows_per_segment(fmt, K, M, nu)
    narrow = mv2_lanes(fmt, nu, backend) < width && cld(M, R) * mv2_lanes(fmt, nu, backend) >= cols_split_lanes(fmt)
    Lphys = narrow ? mv2_lanes(fmt, nu, backend) : width
    R = narrow ? R : 1
    nreps = narrow ? cld(L, Lphys) : wreps
    WG = workgroup(fmt)
    rows_per_wg = WG ÷ Lphys * R
    gx = padded_groups(cld(M, rows_per_wg), WG)
    kern = mv_id2!(backend, (WG, 1))
    kern(y1, y2, w1, w2, x, ids, fmt, epi, halves, Val(K), Val(M), Val(xstride), Val(Lphys), Val(nreps), Val(WG), Val(R), backend; ndrange = (gx * WG, nu))
    return nothing
end

# Threads per workgroup of `mv_id_rw!`: `workgroup(fmt)` unless the format defines its own
# (contracts.jl). It sets the number of segments a row's slots are spread over, and so the
# order in which the slot sums are added.
rw_workgroup(fmt) = workgroup(fmt)

# Matvec with each slot's routing weight folded in and the slots summed into `yout`, in one
# launch: a workgroup's `S = WG ÷ Lphys` segments share one row, segment `seg` taking slots
# `seg`, `seg + S`, …, and their sums are added in workgroup memory in segment order. With
# at most `S` slots, each row is summed slot by slot in slot order. `nu` is the slot count,
# a per-launch batch quantity rather than a model-shape constant, so it stays an ordinary
# kernel argument: a new slot count reuses the compiled kernel.
@kernel function mv_id_rw!(yout, w, x, ids, rw, fmt, nu, ::Val{Kv}, ::Val{Mv}, ::Val{XSv}, ::Val{Lpv}, ::Val{NRv}, ::Val{WGv}, backend) where {Kv, Mv, XSv, Lpv, NRv, WGv}
    K = Kv; M = Mv; XSTRIDE = XSv; Lphys = Lpv; nreps = NRv; WG = WGv
    NSB = K ÷ block_elems(fmt)
    L = chunks_per_block(fmt) * NSB
    S = WG ÷ Lphys

    li = @index(Local, Linear)
    r = @index(Group, Linear) - 1
    seg, plane = divrem(li - 1, Lphys)

    buf = @localmem Float32 (WGv,)
    part = @localmem Float32 (WGv,)
    acc = 0.0f0
    # Every lane takes the same number of rounds: the reduction's barriers need all of them.
    for k in 0:(cld(nu, S) - 1)
        slot = seg + k * S
        ok = r < M && slot < nu
        a = ok ? row_dot(fmt, w, x, Int(ids[slot + 1]), r, M, NSB, XSTRIDE, slot, plane, Lphys, L, nreps) : 0.0f0
        a = tree_reduce!(buf, li, plane, Lphys, a, backend)
        acc = ok ? (iszero(k) ? rw[slot + 1] * a : acc + rw[slot + 1] * a) : acc
    end
    total = combine_segments!(part, seg, 0, plane, (acc,), Val(S))[1]
    if r < M && isone(li)
        yout[r + 1] = total
    end
end

function launch_mv_id_rw!(fmt, ystage::DenseVec{Float32}, yout::DenseVec{Float32}, w::DenseVec, x::DenseVec{Float32}, ids::DenseVec{<:Integer}, rw::DenseVec{Float32}, K, M, xstride)
    nu = length(ids)
    check_matvec_args(K, M, xstride, nu, length(w) * sizeof(eltype(w)), block_bytes(fmt), block_elems(fmt), length(x), length(ystage))
    check_routed_args(nu, M, length(rw), length(ystage), length(yout))
    L = chunks_per_block(fmt) * (K ÷ block_elems(fmt))
    backend = KernelAbstractions.get_backend(w)
    Lphys, nreps = tiling(L, backend)
    WG = rw_workgroup(fmt)
    # Each of the workgroup's segments reduces one slot over `Lphys` lanes.
    WG >= Lphys && iszero(WG % Lphys) || throw(ArgumentError(lazy"a workgroup of $WG threads does not hold whole segments of $Lphys lanes"))
    kern = mv_id_rw!(backend, WG)
    kern(yout, w, x, ids, rw, fmt, nu, Val(K), Val(M), Val(xstride), Val(Lphys), Val(nreps), Val(WG), backend; ndrange = padded_groups(M, WG) * WG)
    return nothing
end
