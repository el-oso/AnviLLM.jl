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

const MM_TM = 64
const MM_TN = 128
# 16-token tiles per wavefront: a wavefront takes 32 rows by `16 * MM_NTW` tokens.
const MM_NTW = 2
mm_workgroup(TM, NTW) = TM ÷ 32 * (MM_TN ÷ (16 * NTW)) * 32
# Values of K per pass with `P` parts: 128 with one part, 64 with two (measured on the 31B's
# products at 512 tokens: 464 ms against 518 with one part, 1250 against 1200 with two).
mm_kp(P) = P == 1 ? 128 : 64
# Each stored weight row is padded by 8 values (16 bytes), so that the 16 rows a tile reads
# at once start in different local-memory banks.
mm_kpad(P) = mm_kp(P) + 8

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

# `xp[(q * T + t) * KT + i]`: part `q` of token `t`'s value `i` (1-based) in pass order, `KT`
# values per token, zero past the row's last chunk.
@kernel function mm_pack_kernel!(xp, x, fmt, ::Val{K}, ::Val{KT}, ::Val{P}) where {K, KT, P}
    g = @index(Global, Linear) - 1
    T = length(x) ÷ K
    tok, i = divrem(g, KT)
    if tok < T
        p, u = divrem(i, mm_kp(P))
        k, valid = mm_kpos(fmt, u, p, mm_chunks(fmt, K), mm_kp(P))
        v = valid ? x[tok * K + k + 1] : 0.0f0
        hi = Float16(v)
        xp[tok * KT + i + 1] = hi
        if P == 2
            xp[(T + tok) * KT + i + 1] = Float16(v - hi)
        end
    end
end

# The token at `t` and the next `NTW - 1` tiles' (16 apart), clamped to the last token `T - 1`.
@inline mm_tokens(t, T, ::Val{NTW}) where {NTW} = ntuple(j -> min(t + 16 * (j - 1), T - 1), Val(NTW))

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

# One pass: `acc` plus the products of the pass's 4 slices of 16 values. The wavefront's
# first A row tile starts at `ws` index `wa`, its tokens' values at packed offset `xo`.
@inline function mm_pass(acc, ws, wa, xp, toks, T, KT, xo, ::Val{P}, backend) where {P}
    for k0 in 0:16:(mm_kp(P) - 1)
        a1 = frag(ws, wa + k0)
        a2 = frag(ws, wa + 16 * mm_kpad(P) + k0)
        acc = mm_step(acc, a1, a2, mm_bfrags(xp, toks, T, KT, xo + k0, Val(P)), backend)
    end
    return acc
end

@kernel function mm_kernel!(y, w, xp, fmt, T, ldy, yoff, ::Val{K}, ::Val{M}, ::Val{KT}, ::Val{P}, ::Val{TM}, ::Val{NTW}, backend) where {K, M, KT, P, TM, NTW}
    li = @index(Local, Linear)
    gm, gt = @index(Group, NTuple)
    WG = mm_workgroup(TM, NTW)
    NSB = K ÷ block_elems(fmt)
    NCH = mm_chunks(fmt, K)
    CV = mm_chunk_values(fmt)
    KP = mm_kp(P)
    KPAD = mm_kpad(P)
    CPP = KP ÷ CV
    r0 = (gm - 1) * TM
    t0 = (gt - 1) * MM_TN
    wave, lane = divrem(li - 1, 32)
    wn, wm = divrem(wave, TM ÷ 32)
    r = lane % 16
    half = lane ÷ 16
    # One `@localmem` per plane: a single call site allocates a single array.
    wh = @localmem Float16 (TM * mm_kpad(P),)
    wl = @localmem Float16 (P == 2 ? TM * mm_kpad(P) : 1,)
    ws = PartsStore{P}(P == 2 ? (wh, wl) : (wh,))
    # This lane's token in each of the wavefront's 4 token tiles, the last real token for
    # tiles past `T` (their sums are not stored).
    toks = mm_tokens(t0 + wn * 16 * NTW + r, T, Val(NTW))
    acc = ntuple(_ -> zero8(), Val(2 * NTW))
    for p in 0:(KT ÷ KP - 1)
        # Weights: chunk `go` of row `rr`, or zeros past the last row or chunk.
        for job in (li - 1):WG:(TM * CPP - 1)
            rr, go = divrem(job, CPP)
            row = r0 + rr
            g = p * CPP + go
            obase = rr * KPAD + go * CV
            if row < M && g < NCH
                sb, j = divrem(g, chunks_per_block(fmt))
                chunk_values!(fmt, ws, w, (row * NSB + sb) * block_stride(fmt), j, obase, mm_group_values(fmt))
            else
                for i in 1:CV
                    ws[obase + i] = 0.0f0
                end
            end
        end
        @synchronize
        # A sum restarted every pass: `mma_tile`'s own accumulation loses accuracy over long
        # chains (measured: error growing with K, 9e-5 at K = 17408 against 3e-6 this way).
        pass = mm_pass(ntuple(_ -> zero8(), Val(2 * NTW)), ws, (wm * 32 + r) * KPAD + 8 * half, xp, toks, T, KT, p * KP + 8 * half, Val(P), backend)
        acc = map((s, q) -> map(+, s, q), acc, pass)
        @synchronize
    end
    for i in 0:1, j in 0:(NTW - 1)
        tok = t0 + wn * 16 * NTW + 16 * j + r
        c = acc[i * NTW + j + 1]
        for k in 1:8
            row = r0 + wm * 32 + 16 * i + 8 * half + k - 1
            if row < M && tok < T
                y[tok * ldy + yoff + row + 1] = c[k]
            end
        end
    end
end

"""
    matmul_scratch_length(fmt, K, T; parts = 2) -> Int

Length of the `Float16` vector `matmul!` needs as `packed` for `T` columns of `K`
activations multiplied by a `fmt` matrix.
"""
matmul_scratch_length(fmt::AbstractQuantFormat, K::Integer, T::Integer; parts::Integer = 2) = parts * T * mm_packed_length(fmt, K, parts)

"""
    matmul!(y, w, x, fmt, K, M; parts = 2, packed = nothing, ldy = M, yoff = 0) -> y

`y[:, t] = W * x[:, t]` for every token `t`, where `W` is the `M × K` weight matrix stored in
`fmt` in `w` (row `r`'s blocks at `r * K ÷ block_elems(fmt)`, as for `matvec_gather!`), `x`
holds `T = length(x) ÷ K` columns of `K` activations, and `y[t * ldy + yoff .+ (1:M)]` gets
column `t` of the product.
Weights and activations enter the tile multiplies as `parts` `Float16` values each (1 or 2;
2 keeps about 22 significant bits); sums are `Float32`. On a backend without `mma_tile` it
runs the matvec once per column instead. Throws `ArgumentError` for mismatched sizes.

`packed`, a device vector of at least [`matmul_scratch_length`](@ref) `Float16` values,
holds the activations converted for the tile multiplies. Without it each call allocates and
frees one, and calls [`settle_frees!`](@ref) after freeing it.
"""
function matmul!(
        y::DenseVector{Float32}, w::DenseVector, x::DenseVector{Float32}, fmt::AbstractQuantFormat, K::Integer, M::Integer;
        parts::Integer = 2, packed::Union{Nothing, DenseVector{Float16}} = nothing, ldy::Integer = M, yoff::Integer = 0,
    )
    nsb, rem = divrem(K, block_elems(fmt))
    K > 0 && iszero(rem) || throw(ArgumentError(lazy"K = $K is not a positive multiple of $(block_elems(fmt))"))
    T, xrem = divrem(length(x), K)
    iszero(xrem) || throw(ArgumentError(lazy"x has $(length(x)) values, not a whole number of columns of K = $K"))
    ldy >= M && yoff >= 0 || throw(ArgumentError(lazy"ldy = $ldy must be at least M = $M and yoff = $yoff not negative"))
    length(y) >= (T - 1) * ldy + yoff + M || throw(ArgumentError(lazy"y has $(length(y)) values but $T columns of M = $M need $((T - 1) * ldy + yoff + M)"))
    sizeof(w) >= M * nsb * block_bytes(fmt) || throw(ArgumentError(lazy"w has $(sizeof(w)) bytes but $M rows need $(M * nsb * block_bytes(fmt))"))
    parts in (1, 2) || throw(ArgumentError(lazy"parts must be 1 or 2, got $parts"))
    need = matmul_scratch_length(fmt, K, T; parts)
    isnothing(packed) || length(packed) >= need || throw(ArgumentError(lazy"packed has $(length(packed)) values but needs $need"))
    iszero(T) && return y
    backend = get_backend(y)
    if has_mma_tile(backend) && default_reduction_width(backend) == 32
        KT = mm_packed_length(fmt, K, parts)
        xp = isnothing(packed) ? similar(x, Float16, need) : packed
        mm_pack_kernel!(backend, 256)(xp, x, fmt, Val(Int(K)), Val(KT), Val(Int(parts)); ndrange = T * KT)
        WG = mm_workgroup(MM_TM, MM_NTW)
        mm_kernel!(backend, (WG, 1))(
            y, w, xp, fmt, Int(T), Int(ldy), Int(yoff), Val(Int(K)), Val(Int(M)), Val(KT), Val(Int(parts)), Val(MM_TM), Val(MM_NTW), backend;
            ndrange = (cld(M, MM_TM) * WG, cld(T, MM_TN)),
        )
        if isnothing(packed)
            KernelAbstractions.unsafe_free!(xp)
            settle_frees!(backend)
        end
    else
        ldy == M && iszero(yoff) || throw(ArgumentError(lazy"a strided y (ldy, yoff) needs mma_tile, which $backend does not provide"))
        ids = KernelAbstractions.zeros(backend, Int32, T)
        launch_mv_id!(fmt, y, w, x, ids, K, M, K)
    end
    return y
end
