# Quantized weight matrix times a matrix of activations, one column per token: the
# product a prompt chunk needs, through `mma_tile`.
#
# `K` is worked through in passes of `mm_kp(P)` values. Within a pass the values of each chunk
# of a block are stored together, and the activations are stored in the same order, so a
# pass needs no particular arrangement of a format's values along `K`. The activations are
# first converted once (`mm_pack_kernel!`) into their `Float16` parts in pass order. A
# workgroup then takes `MM_TM` weight rows and `MM_TN` tokens: per pass it dequantizes its
# rows' chunks with `chunk_values!` (the decode and rounding of `dequant_rows!`) into local
# memory as `Float16` parts, and each wavefront multiplies 32 of the rows by `16 * MM_NTW`
# tokens, reading the tokens' parts straight from the packed activations.
#
# `matmul_experts!` runs the same kernel over a list of tiles, each one expert's matrix by a
# run of that expert's slots (`expert_slots!`), with `tn` slots per tile. Activations shared by
# a token's slots (`gather`) are packed once per token, and each slot reads its token's column.

const MM_TM = 64
const MM_TN = 128
# Slots per expert tile: narrow when an expert averages at most 16 slots, wide otherwise (measured
# faster at 16 and 32 slots per expert in the chunk's 4096 slots). A tile's wavefronts take one
# 16-token tile each (`MM_NTW_E`): a wavefront whose tokens all lie past the tile's last slot
# runs nothing, so narrower wavefronts skip more of a mostly empty tile.
const MM_TN_E_NARROW = 32
const MM_TN_E = 64
const MM_NTW_E = 1
expert_tn(E, n) = n <= 16 * E ? MM_TN_E_NARROW : MM_TN_E
# 16-token tiles per wavefront: a wavefront takes 32 rows by `16 * MM_NTW` tokens.
const MM_NTW = 2
# `matmul!` of at most 16 tokens takes one 16-token tile (TN = 16, NTW = 1): every wavefront of the
# wide tile multiplies, so at 16 tokens three quarters of its multiplies are of copies of the last
# token. Measured on Muse Glimmer's Q4_K shapes at 16 tokens: 46.7 ms of products per call against
# 88.9 with the wide tile (floor 23.3; bench/remeasure/cols16_kernels.jl).
mm_workgroup(TM, TN, NTW) = TM ÷ 32 * (TN ÷ (16 * NTW)) * 32
# Values of K per pass with `P` parts: 128 with one part, 64 with two (measured on the 31B's
# products at 512 tokens: 464 ms against 518 with one part, 1250 against 1200 with two).
mm_kp(P) = P == 1 ? 128 : 64
# Each stored weight row is padded by 8 values (16 bytes), so that the 16 rows a tile reads
# at once start in different local-memory banks.
mm_kpad(P) = mm_kp(P) + 8
# The bytes of workgroup memory `mm_kernel!` and `mm_experts_kernel!` hold: one `Float16` plane
# of `TM` rows per part (one value for the unused second plane).
mm_local_bytes(TM, P) = 2 * (TM * mm_kpad(P) + (P == 2 ? TM * mm_kpad(P) : 1))

# Values of one chunk, and of one of its sub-groups.
mm_chunk_values(fmt) = nsubgroups(fmt) * words_per_subgroup(fmt) * elems_per_word(fmt)
mm_group_values(fmt) = words_per_subgroup(fmt) * elems_per_word(fmt)
# Chunks of a row, and values of a row in pass order (whole passes).
mm_chunks(fmt, K) = K ÷ block_elems(fmt) * chunks_per_block(fmt)
mm_packed_length(fmt, K, P) = cld(mm_chunks(fmt, K), mm_kp(P) ÷ mm_chunk_values(fmt)) * mm_kp(P)

# Stores each value written into it as its `Float16` parts, one local-memory plane per part:
# the value itself (`P = 1`), or its rounding and the rounded remainder (`P = 2`, about 22
# significant bits).
struct PartsStore{P, A}
    planes::A
end
PartsStore{P}(planes) where {P} = PartsStore{P, typeof(planes)}(planes)
@inline function Base.setindex!(s::PartsStore{1}, v, i)
    s.planes[1][i] = Float16(v)
    return s
end
@inline function Base.setindex!(s::PartsStore{2}, v, i)
    hi = Float16(v)
    s.planes[1][i] = hi
    s.planes[2][i] = Float16(v - hi)
    return s
end

# A lane's 8 values starting after `i0`, from each plane: `mma_parts_sum`'s tile parts.
@inline frag(s::PartsStore{P}, i0) where {P} = ntuple(q -> load8(s.planes[q], i0), Val(P))

# Position along `K` of value `u` (0-based) of pass `p`, and whether it exists (the last pass
# can hold fewer chunks).
@inline function mm_kpos(fmt, u, p, nch, KP)
    CV = mm_chunk_values(fmt)
    go, rem = divrem(u, CV)
    s, e = divrem(rem, mm_group_values(fmt))
    g = p * (KP ÷ CV) + go
    sb, j = divrem(g, chunks_per_block(fmt))
    return sb * block_elems(fmt) + chunk_xoffset(fmt, j) + s * subgroup_xstride(fmt) + e, g < nch
end

# The column of `x` packed as column `t`: `t` itself, or `cols[t + 1]`.
@inline mm_col(::Nothing, t) = t
@inline mm_col(cols, t) = Int(cols[t + 1])

# Activation `i` of `x`, or with a pair `(u, f)`, `f(x[i], u[i])`.
@inline mm_value(x, ::Nothing, i) = x[i]
@inline mm_value(x, (u, f), i) = f(x[i], u[i])

# The activations `act.(gate, up)` of a fused gate/up projection's output `x`, which holds `2F`
# values per column (its `F` gate values, then its `F` up values), as the `F`-value columns' flat
# index `i`.
struct GLUHalves{F, A}
    act::A
end
GLUHalves{F}(act::A) where {F, A} = GLUHalves{F, A}(act)
# Not inlined: in the pack kernel the compiler otherwise contracts the activation's last product
# into the arithmetic that splits it into Float16 parts, which changes the parts.
@noinline glu_value(act, g, u) = act(g, u)
@inline function mm_value(x, g::GLUHalves{F}, i) where {F}
    s, j = divrem(i - 1, F)
    return glu_value(g.act, x[2F * s + j + 1], x[2F * s + F + j + 1])
end

# `xp[(q * T + t) * KT + i]`: part `q` of column `t`'s value `i` (1-based) in pass order, `KT`
# values per column, zero past the row's last chunk; column `t` is `x`'s column `mm_col(cols, t)`.
# With a pair `(u, f)` the activations are `f.(x, u)`.
@kernel function mm_pack_kernel!(xp, x, pair, cols, T, fmt, ::Val{K}, ::Val{KT}, ::Val{P}) where {K, KT, P}
    g = @index(Global, Linear) - 1
    tok, i = divrem(g, KT)
    if tok < T
        p, u = divrem(i, mm_kp(P))
        k, valid = mm_kpos(fmt, u, p, mm_chunks(fmt, K), mm_kp(P))
        v = valid ? mm_value(x, pair, mm_col(cols, tok) * K + k + 1) : 0.0f0
        hi = Float16(v)
        xp[tok * KT + i + 1] = hi
        if P == 2
            xp[(T + tok) * KT + i + 1] = Float16(v - hi)
        end
    end
end

# The token at `t` and the next `NTW - 1` tiles' (16 apart), clamped to the tile's last token `tend - 1`.
@inline mm_tokens(t, tend, ::Val{NTW}) where {NTW} = ntuple(j -> min(t + 16 * (j - 1), tend - 1), Val(NTW))

# Whether a wavefront whose first token is `t` has a token in the tile. One matrix's wavefronts all run
# (a partial last tile's repeat its last token): for one matrix, the skip costs more than it saves.
@inline mm_active(::Nothing, t, tend) = true
@inline mm_active(tiles, t, tend) = t < tend

# Workgroup column `gt`'s tile: the first weight row (`e * M` for expert `e`), its columns
# `t0:(tend - 1)`, and whether the tile exists. `tiles` is `nothing` (one matrix, every
# column) or `[n; e₁; s₁; s₁′; …]`, `n` tiles of expert `eᵢ` over columns `sᵢ:(sᵢ′ - 1)`.
@inline mm_tile(::Nothing, gt, T, M, TN) = (0, (gt - 1) * TN, T, true)
@inline function mm_tile(tiles, gt, T, M, TN)
    gt > tiles[1] && return (0, 0, 1, false)
    b = 3 * (gt - 1) + 1
    return (Int(tiles[b + 1]) * M, Int(tiles[b + 2]), Int(tiles[b + 3]), true)
end

# B fragments of the token tiles: each token's 8 packed values after `off`, per part.
@inline mm_bfrags(xp, toks::NTuple{NTW}, T, KT, off, ::Val{P}) where {NTW, P} =
    ntuple(j -> ntuple(q -> vload8(xp, ((q - 1) * T + toks[j]) * KT + off), Val(P)), Val(NTW))

# The 2 × `NTW` tiles of a wavefront, `acc[NTW * i + j + 1] += A_i * B_j`.
@inline function mm_step(acc::NTuple{N}, a1, a2, b::NTuple{NTW}, backend) where {N, NTW}
    return ntuple(Val(N)) do t
        i, j = divrem(t - 1, NTW)
        mma_parts_sum(iszero(i) ? a1 : a2, b[j + 1], acc[t], backend)
    end
end

# One pass: `acc` plus the products of the pass's first `NK` slices of 16 values. The wavefront's
# first A row tile starts at `ws` index `wa`, its tokens' values at packed offset `xo`.
@inline function mm_pass(acc, ws, wa, xp, toks, T, KT, xo, ::Val{P}, ::Val{NK}, backend) where {P, NK}
    for k0 in 0:16:(16NK - 1)
        a1 = frag(ws, wa + k0)
        a2 = frag(ws, wa + 16 * mm_kpad(P) + k0)
        acc = mm_step(acc, a1, a2, mm_bfrags(xp, toks, T, KT, xo + k0, Val(P)), backend)
    end
    return acc
end

# The weights this lane writes for pass `p`, loaded (`chunk_load`): job `jj` is chunk `go` of
# tile row `rr` for `job = li - 1 + (jj - 1) * WG < TM * CPP`. Jobs past the last row or chunk
# load the tile's first chunk instead, and write zeros.
@inline function mm_loads(fmt, w, p, li, r0, e0, M, ::Val{K}, ::Val{P}, ::Val{TM}, ::Val{WG}) where {K, P, TM, WG}
    NSB = K ÷ block_elems(fmt)
    CPP = mm_kp(P) ÷ mm_chunk_values(fmt)
    return ntuple(Val(cld(TM * CPP, WG))) do jj
        job = li - 1 + (jj - 1) * WG
        rr, go = divrem(job, CPP)
        g = p * CPP + go
        valid = job < TM * CPP && r0 + rr < M && g < mm_chunks(fmt, K)
        sb, j = divrem(valid ? g : 0, chunks_per_block(fmt))
        (valid, chunk_load(fmt, w, ((e0 + (valid ? r0 + rr : r0)) * NSB + sb) * block_stride(fmt), j))
    end
end

# The loaded weights into local memory, each job's chunk at its row and place in the pass, rows `kpad` values apart.
@inline function mm_stores!(ws, fmt, loads::NTuple{NJ}, li, ::Val{P}, ::Val{TM}, ::Val{WG}, kpad = mm_kpad(P)) where {NJ, P, TM, WG}
    CV = mm_chunk_values(fmt)
    CPP = mm_kp(P) ÷ CV
    ntuple(Val(NJ)) do jj
        job = li - 1 + (jj - 1) * WG
        if job < TM * CPP
            rr, go = divrem(job, CPP)
            obase = rr * kpad + go * CV
            valid, ld = loads[jj]
            if valid
                chunk_store!(fmt, ws, ld, obase, mm_group_values(fmt))
            else
                for i in 1:CV
                    ws[obase + i] = 0.0f0
                end
            end
        end
        nothing
    end
    return nothing
end

# The kernel's two parts, written once for `mm_kernel!` and `mm_experts_kernel!`: a tile's setup, and
# its passes and stores.
const MM_SETUP = quote
    li = @index(Local, Linear)
    gm, gt = @index(Group, NTuple)
    e0, t0, tend, live = mm_tile(tiles, gt, T, M, TN)
    WG = mm_workgroup(TM, TN, NTW)
    KP = mm_kp(P)
    KPAD = mm_kpad(P)
    r0 = (gm - 1) * TM
    wave, lane = divrem(li - 1, 32)
    wn, wm = divrem(wave, TM ÷ 32)
    r = lane % 16
    half = lane ÷ 16
    # One `@localmem` per plane: a single call site allocates a single array.
    wh = @localmem Float16 (TM * mm_kpad(P),)
    wl = @localmem Float16 (P == 2 ? TM * mm_kpad(P) : 1,)
    ws = PartsStore{P}(P == 2 ? (wh, wl) : (wh,))
    # This lane's token in each of the wavefront's token tiles, the tile's last real token
    # for tiles past `tend` (their sums are not stored). A wavefront whose tokens all lie past `tend`
    # runs no multiplies: its sums are zero and not stored.
    toks = mm_tokens(t0 + wn * 16 * NTW + r, tend, Val(NTW))
    bcols = map(t -> mm_col(cols, t), toks)
    acc = ntuple(_ -> zero8(), Val(2 * NTW))
    active = mm_active(tiles, t0 + wn * 16 * NTW, tend)
end

const MM_PASSES = quote
    # The weights of the next pass are loaded before this pass's multiplies, which hide the
    # loads' latency, and written to local memory after them.
    NP = live ? KT ÷ KP : 0
    # The last pass holds only `K % KP` real values (the rest are zeros): it multiplies just their slices.
    tail = cld(mm_chunks(fmt, K) * mm_chunk_values(fmt) % KP, 16)
    loads = mm_loads(fmt, w, 0, li, r0, e0, M, Val(K), Val(P), Val(TM), Val(WG))
    for p in 0:(NP - 1)
        mm_stores!(ws, fmt, loads, li, Val(P), Val(TM), Val(WG))
        @synchronize
        p + 1 < NP && (loads = mm_loads(fmt, w, p + 1, li, r0, e0, M, Val(K), Val(P), Val(TM), Val(WG)))
        # A sum restarted every pass: `mma_tile`'s own accumulation loses accuracy over long
        # chains (measured: error growing with K, 9e-5 at K = 17408 against 3e-6 this way).
        pass = if active && !iszero(tail) && p == NP - 1
            mm_pass(ntuple(_ -> zero8(), Val(2 * NTW)), ws, (wm * 32 + r) * KPAD + 8 * half, xp, bcols, NC, KT, p * KP + 8 * half, Val(P), Val(tail), backend)
        elseif active
            mm_pass(ntuple(_ -> zero8(), Val(2 * NTW)), ws, (wm * 32 + r) * KPAD + 8 * half, xp, bcols, NC, KT, p * KP + 8 * half, Val(P), Val(KP ÷ 16), backend)
        else
            ntuple(_ -> zero8(), Val(2 * NTW))
        end
        acc = map((s, q) -> map(+, s, q), acc, pass)
        @synchronize
    end
    for i in 0:1, j in 0:(NTW - 1)
        tok = t0 + wn * 16 * NTW + 16 * j + r
        c = acc[i * NTW + j + 1]
        for k in 1:8
            row = r0 + wm * 32 + 16 * i + 8 * half + k - 1
            if live && row < M && tok < tend
                y[tok * ldy + yoff + row + 1] = c[k]
            end
        end
    end
end

# `mm_kernel!` multiplies one matrix. `mm_experts_kernel!` multiplies a list of tiles; its workgroups
# past the last tile run nothing, not even the first weight loads (the whole workgroup together).
# `mm_kernel!` has no branch for them: its register allocation is sensitive to the shape of the code.
@eval @kernel function mm_kernel!(y, w, xp, cols, tiles, fmt, T, NC, ldy, yoff, ::Val{K}, ::Val{M}, ::Val{KT}, ::Val{P}, ::Val{TM}, ::Val{TN}, ::Val{NTW}, backend) where {K, M, KT, P, TM, TN, NTW}
    $MM_SETUP
    $MM_PASSES
end

@eval @kernel function mm_experts_kernel!(y, w, xp, cols, tiles, fmt, T, NC, ldy, yoff, ::Val{K}, ::Val{M}, ::Val{KT}, ::Val{P}, ::Val{TM}, ::Val{TN}, ::Val{NTW}, backend) where {K, M, KT, P, TM, TN, NTW}
    $MM_SETUP
    if live
        $MM_PASSES
    end
end

"""
    has_chunk_matmul(backend) -> Bool

Whether `matmul!` on `backend` multiplies all of its columns together, through `mma_tile`
or through the backend's own `packed_matmul!`, rather than one matvec per column. Prompt
chunks of more than `SHORT_MAX` positions need it.
"""
has_chunk_matmul(backend) = mma_products(backend)

# packed_matmul!(y, w, x, pair, xp, fmt, K, M, T, KT, parts, ldy, yoff, backend): `matmul!`'s
# product on a backend with `has_chunk_matmul` and without `mma_tile`: the activations `x`
# (or `pair`'s `f.(x, u)`) converted into `xp` as `mm_pack_kernel!` writes them (`parts`
# planes of `T` columns of `KT` values each, in pass order), then multiplied; column `t` goes
# to `y[t * ldy + yoff .+ (1:M)]`.
function packed_matmul! end

# --- Int8 tile products -------------------------------------------------------------------------
#
# A backend whose tile multiply takes 8-bit integers multiplies a weight's raw quants with activations rounded
# to 8 bits per block of 32 (`few_round`): the integer sum of each scale group of the weight is exact, and is
# scaled and added in `Float32`. `K` goes in passes of 128, 4 blocks of 32 in order along `K`. Within a pass
# both operands are stored in the order the tile multiply's lanes load them (`int8_word`).

"""
    has_int8_matmul(fmt, backend) -> Bool

Whether `matmul!(…; int8 = true)` on `backend` multiplies a `fmt` weight's quants with activations rounded to
8 bits, rather than `Float16` parts of both.
"""
has_int8_matmul(fmt, backend) = false

"""
    has_int8_route(backend) -> Bool

Whether `backend` has [`has_int8_matmul`](@ref) for any format.
"""
has_int8_route(backend) = any(fmt -> has_int8_matmul(fmt, backend), (Q4KFormat(), Q6KFormat(), Q8_0Format()))

"""
    int8_shape(backend, M, T) -> Bool

Whether a prompt chunk's product of `M` rows by `T` columns takes the int8 product on a `backend` that has one
([`has_int8_matmul`](@ref)): a rule of the backend, from its measured times. `matmul!` does not consult it.
"""
int8_shape(backend, M, T) = true

# packed_int8_matmul!(y, w, x, pair, xp, fmt, K, M, T, KT, ldy, yoff, backend): `matmul!`'s int8 product on a
# backend with `has_int8_matmul` for `fmt`: the activations `x` (or `pair`'s `f.(x, u)`) rounded into `xp`
# (`T * KT` bytes of quants, then each block's scales), then multiplied; column `t` goes to
# `y[t * ldy + yoff .+ (1:M)]`.
function packed_int8_matmul! end

# Word `wi` (4 consecutive quants, one per byte) of block `b` of a pass, as a word index of the packed pass: of
# each pair of blocks, position `32h + 16a + 4t + j` is byte `16t + 8h + 4a + j`, so that 16 bytes hold the 4
# words a lane of an 8-bit tile multiply takes from the pair.
@inline int8_word(b, wi) = 16 * (b >> 1) + 4 * (wi & 3) + 2 * (b & 1) + (wi >> 2)

# Four 32-bit values to the 16-byte-aligned byte offset `o` of `p`, as one store.
@inline function store16!(p::Core.LLVMPtr{T, AS}, o, v::NTuple{4, E}) where {T, AS, E}
    unsafe_store!(reinterpret(Core.LLVMPtr{NTuple{4, VecElement{E}}, AS}, p + o), map(VecElement, v), 1, Val(16))
    return nothing
end

# The weights this lane writes for pass `p` of an int8 tile of `TM` rows from row `r0`, loaded: job
# `li - 1 + (jj - 1) * WG` covers `2 * 16` bytes of quants (Q6_K) or `4 * 16` (Q4_K, Q8_0) of one row of the
# tile, each 16 bytes from one job. Q4_K: `mm_loads`' jobs, a chunk of two blocks of 32. Q6_K: job `(rr, t)`
# loads the two chunks that hold words `t` and `4 + t` of each of the pass's 4 blocks. Q8_0: job `(rr, m)`
# loads blocks `2m` and `2m + 1` of the pass. A job past the last row or block loads the tile's first block
# instead and writes zeros.
@inline int8_loads(fmt::Q4KFormat, w, p, li, r0, M, ::Val{K}, ::Val{TM}, ::Val{WG}) where {K, TM, WG} =
    mm_loads(fmt, w, p, li, r0, 0, M, Val(K), Val(1), Val(TM), Val(WG))
@inline function int8_loads(fmt::Q6KFormat, w, p, li, r0, M, ::Val{K}, ::Val{TM}, ::Val{WG}) where {K, TM, WG}
    NSB = K ÷ block_elems(fmt)
    sb, half = divrem(p, 2)
    return ntuple(Val(cld(4TM, WG))) do jj
        rr, t = divrem(li - 1 + (jj - 1) * WG, 4)
        valid = r0 + rr < M
        base = ((valid ? r0 + rr : r0) * NSB + sb) * block_stride(fmt)
        (valid, chunk_load(fmt, w, base, 8half + t), chunk_load(fmt, w, base, 8half + 4 + t))
    end
end
@inline function int8_loads(fmt::Q8_0Format, w, p, li, r0, M, ::Val{K}, ::Val{TM}, ::Val{WG}) where {K, TM, WG}
    NSB = K ÷ block_elems(fmt)
    return ntuple(Val(cld(2TM, WG))) do jj
        rr, m = divrem(li - 1 + (jj - 1) * WG, 2)
        b = 4p + 2m
        v0 = r0 + rr < M && b < NSB
        v1 = r0 + rr < M && b + 1 < NSB
        (
            v0, chunk_load(fmt, w, ((v0 ? r0 + rr : r0) * NSB + (v0 ? b : 0)) * block_stride(fmt), 0),
            v1, chunk_load(fmt, w, ((v1 ? r0 + rr : r0) * NSB + (v1 ? b + 1 : 0)) * block_stride(fmt), 0),
        )
    end
end

# Q6_K's quants less 32, as signed bytes of a word: its values are `d sc (q - 32)`.
@inline q6_signed(v) = ((v | 0x80808080) - 0x20202020) ⊻ 0x80808080

# One job's loaded weights (`int8_loads`) into the tile's rows: the quants as 8-bit integers at their packed
# places in `pq` (rows `rpad` bytes apart) and each scale group's `Float32` factors in `ps` (rows `spad` bytes
# apart), zeros for a job past the matrix. Per pair of blocks `m` the factors are 16 bytes: Q4_K
# `(d sc, -dmin m)` of each block; Q8_0 `(d, 0)` of each block; Q6_K `d sc` of each block's two groups of 16.
@inline function chunk_store_q!(fmt::Q4KFormat, pq, ps, (valid, ((d, dmin), scmn, words)), job, rpad, spad)
    rr, m = divrem(job, 2)
    ntuple(Val(4)) do t1
        t = t1 - 1
        v = (group_word(fmt, words, 0, t), group_word(fmt, words, 0, 4 + t), group_word(fmt, words, 1, t), group_word(fmt, words, 1, 4 + t))
        store16!(pq, rr * rpad + 64m + 16t, map(x -> ifelse(valid, x, UInt32(0)), v))
    end
    sc = (d * scmn[1][1], -(dmin * scmn[1][2]), d * scmn[2][1], -(dmin * scmn[2][2]))
    return store16!(ps, rr * spad + 16m, map(x -> ifelse(valid, x, 0.0f0), sc))
end
@inline function chunk_store_q!(fmt::Q8_0Format, pq, ps, (v0, ((d0, _), _, w0), v1, ((d1, _), _, w1)), job, rpad, spad)
    rr, m = divrem(job, 2)
    ntuple(Val(4)) do t1
        t = t1 - 1
        v = (ifelse(v0, w0[t + 1], UInt32(0)), ifelse(v0, w0[t + 5], UInt32(0)), ifelse(v1, w1[t + 1], UInt32(0)), ifelse(v1, w1[t + 5], UInt32(0)))
        store16!(pq, rr * rpad + 64m + 16t, v)
    end
    return store16!(ps, rr * spad + 16m, (ifelse(v0, d0, 0.0f0), 0.0f0, ifelse(v1, d1, 0.0f0), 0.0f0))
end
@inline function chunk_store_q!(fmt::Q6KFormat, pq, ps, (valid, ((d, _), sc0, w0), (_, sc1, w1)), job, rpad, spad)
    rr, t = divrem(job, 4)
    ntuple(Val(2)) do m1
        m = m1 - 1
        v = (q6_signed(group_word(fmt, w0, 2m, 0)), q6_signed(group_word(fmt, w1, 2m, 0)), q6_signed(group_word(fmt, w0, 2m + 1, 0)), q6_signed(group_word(fmt, w1, 2m + 1, 0)))
        store16!(pq, rr * rpad + 64m + 16t, map(x -> ifelse(valid, x, UInt32(0)), v))
        if iszero(t)
            sc = (d * sc0[2m + 1][1], d * sc1[2m + 1][1], d * sc0[2m + 2][1], d * sc1[2m + 2][1])
            store16!(ps, rr * spad + 16m, map(x -> ifelse(valid, x, 0.0f0), sc))
        end
        nothing
    end
    return nothing
end

"""
    matmul_scratch_length(fmt, K, T; parts = 2) -> Int

Length of the `Float16` vector `matmul!` needs as `packed` for `T` columns of `K`
activations multiplied by a `fmt` matrix.
"""
matmul_scratch_length(fmt::AbstractQuantFormat, K::Integer, T::Integer; parts::Integer = 2) = parts * T * mm_packed_length(fmt, K, parts)

"""
    matmul!(y, w, x, fmt, K, M; parts = 2, packed = nothing, ldy = M, yoff = 0, pair = nothing, int8 = false) -> y

`y[:, t] = W * x[:, t]` for every token `t`, where `W` is the `M × K` weight matrix stored in
`fmt` in `w` (row `r`'s blocks at `r * K ÷ block_elems(fmt)`, as for `matvec_gather!`), `x`
holds `T = length(x) ÷ K` columns of `K` activations, and `y[t * ldy + yoff .+ (1:M)]` gets
column `t` of the product.
Weights and activations enter the tile multiplies as `parts` `Float16` values each (1 or 2;
2 keeps about 22 significant bits); sums are `Float32`. On a backend without `mma_tile` but
with `has_chunk_matmul`, the backend's `packed_matmul!` multiplies the converted
activations; on any other backend it runs the matvec once per column instead. Throws
`ArgumentError` for mismatched sizes.
With `pair = (u, f)` the activations are `f.(x, u)` (`u` of `x`'s length), formed as they are
converted, as for a gated feed-forward block's last product.

With `int8 = true`, on a backend with [`has_int8_matmul`](@ref) for `fmt`, the activations enter as 8-bit
integers instead, rounded per block of 32 along `K` to 127 steps of the block's largest magnitude, and the
weight as its quants: each scale group's integer sum is exact, and is scaled and added in `Float32`. A format
without it takes the `Float16` product. `int8` needs `parts = 1` and a backend with [`has_int8_route`](@ref).
`int8 = true` takes the int8 product at every `T`, also where the `Float16` one is faster ([`int8_shape`](@ref)
says where that is; the caller chooses).

`packed`, a device vector of at least [`matmul_scratch_length`](@ref) `Float16` values,
holds the activations converted for the tile multiplies. Without it each call allocates and
frees one, and calls [`settle_frees!`](@ref) after freeing it.
"""
function matmul!(
        y::DenseVec{Float32}, w::DenseVec, x::DenseVec{Float32}, fmt::AbstractQuantFormat, K::Integer, M::Integer;
        parts::Integer = 2, packed::Union{Nothing, DenseVec{Float16}} = nothing, ldy::Integer = M, yoff::Integer = 0,
        pair::Union{Nothing, Tuple{DenseVec{Float32}, Any}} = nothing, int8::Bool = false,
    )
    nsb, rem = divrem(K, block_elems(fmt))
    K > 0 && iszero(rem) || throw(ArgumentError(lazy"K = $K is not a positive multiple of $(block_elems(fmt))"))
    T, xrem = divrem(length(x), K)
    iszero(xrem) || throw(ArgumentError(lazy"x has $(length(x)) values, not a whole number of columns of K = $K"))
    isnothing(pair) || length(first(pair)) == length(x) || throw(DimensionMismatch(lazy"the pair's u has $(length(first(pair))) values, x $(length(x))"))
    ldy >= M && yoff >= 0 || throw(ArgumentError(lazy"ldy = $ldy must be at least M = $M and yoff = $yoff not negative"))
    length(y) >= (T - 1) * ldy + yoff + M || throw(ArgumentError(lazy"y has $(length(y)) values but $T columns of M = $M need $((T - 1) * ldy + yoff + M)"))
    sizeof(w) >= M * nsb * block_bytes(fmt) || throw(ArgumentError(lazy"w has $(sizeof(w)) bytes but $M rows need $(M * nsb * block_bytes(fmt))"))
    parts in (1, 2) || throw(ArgumentError(lazy"parts must be 1 or 2, got $parts"))
    need = matmul_scratch_length(fmt, K, T; parts)
    isnothing(packed) || length(packed) >= need || throw(ArgumentError(lazy"packed has $(length(packed)) values but needs $need"))
    backend = get_backend(y)
    if int8
        parts == 1 || throw(ArgumentError(lazy"the int8 product takes its activations as one part of 8 bits, not parts = $parts"))
        has_int8_route(backend) || throw(ArgumentError(lazy"$backend has no int8 product"))
    end
    iszero(T) && return y
    mma = has_mma_tile(backend) && default_reduction_width(backend) == 32
    if mma || has_chunk_matmul(backend)
        KT = mm_packed_length(fmt, K, parts)
        xp = isnothing(packed) ? similar(x, Float16, need) : packed
        if int8 && has_int8_matmul(fmt, backend)
            packed_int8_matmul!(y, w, x, pair, xp, fmt, Int(K), Int(M), Int(T), KT, Int(ldy), Int(yoff), backend)
        elseif mma
            mm_pack_kernel!(backend, 256)(xp, x, pair, nothing, Int(T), fmt, Val(Int(K)), Val(KT), Val(Int(parts)); ndrange = T * KT)
            TN, NTW = T <= 16 ? (16, 1) : (MM_TN, MM_NTW)
            WG = mm_workgroup(MM_TM, TN, NTW)
            check_workgroup_memory("mm_kernel!", mm_local_bytes(MM_TM, Int(parts)), backend)
            mm_kernel!(backend, (WG, 1))(
                y, w, xp, nothing, nothing, fmt, Int(T), Int(T), Int(ldy), Int(yoff), Val(Int(K)), Val(Int(M)), Val(KT), Val(Int(parts)), Val(MM_TM), Val(TN), Val(NTW), backend;
                ndrange = (cld(M, MM_TM) * WG, cld(T, TN)),
            )
        else
            packed_matmul!(y, w, x, pair, xp, fmt, Int(K), Int(M), Int(T), KT, Int(parts), Int(ldy), Int(yoff), backend)
        end
        if isnothing(packed)
            KernelAbstractions.unsafe_free!(xp)
            settle_frees!(backend)
        end
    else
        ldy == M && iszero(yoff) || throw(ArgumentError(lazy"a strided y (ldy, yoff) needs has_chunk_matmul, which $backend does not provide"))
        ids = KernelAbstractions.zeros(backend, Int32, T)
        xa = isnothing(pair) ? x : last(pair).(x, first(pair))
        launch_mv_id!(fmt, y, w, xa, ids, K, M, K)
    end
    return y
end

"""
    matmul_experts!(y, w, x, fmt, K, M, slots; gather = false, glu = nothing, parts = 2, packed) -> y

The products of a chunk's slots with their experts' matrices: for each of the `S` slots of
`slots` (an [`ExpertSlots`](@ref) from `expert_slots!`), `y[s * M .+ (1:M)] = W_e * x[:, c + 1]`,
where `W_e` is the `M × K` matrix of the slot's expert `e` (rows `e * M .+ (0:M-1)` of `w`,
stored as for `matmul!`), and `c` is the slot's token `slots.tok[s + 1]` with `gather`, else `s`.
With `glu = act`, column `c` of `x` holds `2K` values, `K` of a gate and then `K` of an up
projection, and the activations are `act.(gate, up)`.
`packed` holds at least `matmul_scratch_length(fmt, K, S; parts)` values. Needs `mma_tile`.
"""
function matmul_experts!(
        y::DenseVec{Float32}, w::DenseVec, x::DenseVec{Float32}, fmt::AbstractQuantFormat, K::Integer, M::Integer,
        slots::ExpertSlots; gather::Bool = false, glu = nothing, parts::Integer = 2, packed::DenseVec{Float16},
    )
    S = slots.n
    K > 0 && iszero(K % block_elems(fmt)) || throw(ArgumentError(lazy"K = $K is not a positive multiple of $(block_elems(fmt))"))
    ncols = gather ? S ÷ slots.k : S
    xk = isnothing(glu) ? K : 2K
    length(x) >= ncols * xk || throw(ArgumentError(lazy"x has $(length(x)) values, $ncols columns of $xk need $(ncols * xk)"))
    length(y) >= S * M || throw(ArgumentError(lazy"y has $(length(y)) values but $S slots of M = $M need $(S * M)"))
    sizeof(w) >= slots.E * M * (K ÷ block_elems(fmt)) * block_bytes(fmt) ||
        throw(ArgumentError(lazy"w has $(sizeof(w)) bytes, too few for $(slots.E) experts of $M rows"))
    parts in (1, 2) || throw(ArgumentError(lazy"parts must be 1 or 2, got $parts"))
    need = matmul_scratch_length(fmt, K, S; parts)
    length(packed) >= need || throw(ArgumentError(lazy"packed has $(length(packed)) values but needs $need"))
    backend = get_backend(y)
    has_mma_tile(backend) && default_reduction_width(backend) == 32 ||
        throw(ArgumentError(lazy"matmul_experts! needs mma_tile, which $backend does not provide"))
    KT = mm_packed_length(fmt, K, parts)
    pair = isnothing(glu) ? nothing : GLUHalves{Int(K)}(glu)
    mm_pack_kernel!(backend, 256)(packed, x, pair, nothing, ncols, fmt, Val(Int(K)), Val(KT), Val(Int(parts)); ndrange = ncols * KT)
    WG = mm_workgroup(MM_TM, slots.tn, MM_NTW_E)
    check_workgroup_memory("mm_experts_kernel!", mm_local_bytes(MM_TM, Int(parts)), backend)
    mm_experts_kernel!(backend, (WG, 1))(
        y, w, packed, gather ? slots.tok : nothing, slots.tiles, fmt, S, ncols, Int(M), 0, Val(Int(K)), Val(Int(M)), Val(KT), Val(Int(parts)), Val(MM_TM), Val(slots.tn), Val(MM_NTW_E), backend;
        ndrange = (cld(M, MM_TM) * WG, max_tiles(slots)),
    )
    return y
end
