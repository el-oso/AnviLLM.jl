# CUDA extension (NVIDIA GPUs): the device memory the driver has left to allocate, the
# release of what CUDA.jl's memory pool keeps for reuse, the workgroup memory limit, the
# compiler options of the package's kernels, recorded steps (CUDA graphs), product schedules,
# lane exchanges by warp shuffles (`lane_xor`) with the Householder chunk kernel's shape (`hdn_shape`),
# and on the tensor cores the tile products of a chunk's columns (`packed_matmul!`, `packed_int8_matmul!`) and the
# attention of a prompt chunk (`tensor_chunk_attention!`).
#
# The other backend hooks keep their generic fallbacks, so the generic KernelAbstractions
# kernels run as they are. `mma_tile` is not provided: no mapping of its 16 × 16 tile onto
# NVIDIA's matrix instructions is written here, so decode attention and the expert products
# take their paths without matrix instructions. `has_grid_sync` stays false, and there is no
# expert offload (`host_alloc` and the copies and captures of src/offload.jl).
#
# A block holds 48 KiB of static shared memory; more needs dynamic shared memory, which
# KernelAbstractions' `@localmem` does not allocate. The generic limit is 64 KiB.
module AnviLLMCUDAExt

using AnviLLM: AnviLLM
using CUDA: CUDA, CUDABackend

# The driver's count. It treats what CUDA.jl's memory pool has cached as used, so it undercounts
# what can be allocated until `reclaim_device_memory!` returns the pool's cache to the driver.
AnviLLM.free_device_memory(::CUDABackend) = Int(first(CUDA.memory_info()))
AnviLLM.reclaim_device_memory!(::CUDABackend) = (CUDA.reclaim(); nothing)

AnviLLM.workgroup_memory_bytes(::CUDABackend) = 49152

# Several tokens of a prompt chunk to a workgroup (`attention_tokens_kernel!`), each cached key and value read once for
# all of them, in one launch per group of a chunk. Its grid has a workgroup per key/value head and 64 positions, too few
# to fill the device at prompt lengths of hundreds, so a workgroup takes 2 tokens rather than as many as its queries
# fit (dory2's 512-token prompt on an RTX 4070: 196 ms against 209 ms at 10 tokens to a workgroup).
AnviLLM.batched_attention(::CUDABackend) = true
AnviLLM.attention_tokens_cap(::CUDABackend) = 2

# Lane exchanges by warp shuffles, for the kernels that need no `mma_tile`. The shuffle waits for every lane of
# the warp, so a kernel that calls it runs whole warps through the same calls.
@inline AnviLLM.lane_xor(v::Float32, mask, ::CUDABackend) = CUDA.shfl_xor_sync(0xffffffff, v, mask)
@inline AnviLLM.lane_xor(v::Float32, ::Val{M}, b::CUDABackend) where {M} = AnviLLM.lane_xor(v, M, b)
AnviLLM.has_lane_xor(::CUDABackend) = true

# The Householder chunk kernel in workgroups of one warp, 8 lanes to a column: the fastest of a sweep on an RTX 4070
# (sm_89) at dory2's shape (96 heads, dk 64, dv 32, 3 updates; 64 and 512 tokens) over 1 to 16 lanes per column and
# workgroups of 32 to 256 lanes. Shapes that 8 lanes and 4 columns do not divide take the generic shape, and one
# lane per column where that does not fill warps (`hdn_launch_shape`).
AnviLLM.hdn_shape(b::CUDABackend, dk, dv) =
    iszero(dk % 8) && iszero(dv % 4) ? (8, 4) : invoke(AnviLLM.hdn_shape, Tuple{Any, Any, Any}, b, dk, dv)

# Recorded steps: CUDA graphs. `CUDA.capture` records on a stream of its own, which is the task's stream while
# `f` runs, so the launches go into the graph. An executable graph is updated in place when the driver accepts
# the new graph (the same nodes with new grids or arguments), else instantiated anew.
AnviLLM.has_graphs(::CUDABackend) = true
AnviLLM.graph_handle(::CUDABackend) = CUDA.CuGraphExec
# The captured graph is destroyed once the executable graph holds its launches: until then it keeps the memory of
# every array they use allocated.
function AnviLLM.record_launches(f, ::CUDABackend, old)
    graph = CUDA.capture(f)
    try
        !isnothing(old) && CUDA.update(old, graph; throw_error = false) && return old
        return CUDA.instantiate(graph)
    finally
        finalize(graph)
    end
end
AnviLLM.replay!(exec::CUDA.CuGraphExec, ::CUDABackend) = (CUDA.launch(exec); nothing)

# Kernels compile with every call inlined, as AMDGPU.jl always compiles them. Without it the closures that
# the quantized products map over rows, columns and lanes stay calls that pass their tuples through local
# memory, and a product runs several times slower (`mv_cols!` of 8 columns about 10 times).
AnviLLM.launch_backend(b::CUDABackend) = CUDABackend(; b.prefer_blocks, always_inline = true, b.fastmath, b.rdc)

# Reduction across the calling lane's `Lphys`-wide segment by warp shuffles, without workgroup memory or
# barriers: segments never straddle a warp (`Lphys` is at most the reduction width, 32), so XOR with a power of
# two below `Lphys` pairs lanes of one segment. The sums are added in the generic method's order. The shuffles name
# the segment's lanes, which all reach the call (`tree_reduce!`'s contract), and wait for them, so the result does not
# depend on how the warp happens to be converged.
@inline function AnviLLM.tree_reduce!(buf, li, plane, Lphys, acc, ::CUDABackend)
    first = (CUDA.laneid() - 1) & -Lphys
    mask = (Lphys == 32 ? 0xffffffff : (UInt32(1) << Lphys) - UInt32(1)) << first
    o = Lphys ÷ 2
    while o >= 1
        acc += CUDA.shfl_xor_sync(mask, acc, o)
        o ÷= 2
    end
    return acc
end

# Q4_K and Q6_K product schedules from a sweep on an RTX 4070 (sm_89) over workgroup size, lanes per row,
# rows per lane and segments per row, at dory2's shapes (K = 3072 or 12288, M = 1536 to 131072) with the
# weights read from memory. Q4_K keeps the generic 4 lanes per row; above one column it takes one segment per
# row (3072→3072, 8 columns: 88 µs with one segment, 198 with the generic 4). Q6_K takes 16 lanes and 2 rows in
# 64 threads, with 4 segments at one column (12288→3072: 70 µs against 80 to 96 with the generic schedules).
function AnviLLM.cols_schedule(fmt::AnviLLM.Q4KFormat, K, M, T, backend::CUDABackend)
    s = invoke(AnviLLM.cols_schedule, Tuple{Any, Any, Any, Any, Any}, fmt, K, M, T, backend)
    isone(T) || return (; s..., SK = 1)
    # At one column the best schedule depends on how many workgroups the 2-segment schedule gives per
    # multiprocessor. Under 2: up to 4 segments, no more than the row's chunks fill, and a power of 2, which the
    # workgroup's lane groups divide into (3072→96: 6.3 µs against 9.6; 3072→512: 8.2 against 10.1). Under 8:
    # workgroups of 32 (3072→1536: 11.3 against 13.0; 3072→3072: 17.1 against 18.3). Above: 4 rows per lane
    # (3072→9216: 41.7 against 45.3).
    groups = cld(M, s.WG ÷ s.Lphys ÷ 2 * s.R) / AnviLLM.multiprocessor_count(backend)
    groups < 2 && return (; s..., SK = prevpow(2, clamp(s.L ÷ s.Lphys, 1, 4)))
    groups < 8 && return (; s..., WG = 32, SK = clamp(s.L ÷ s.Lphys, 1, 2))
    return (; s..., R = 4, SK = clamp(s.L ÷ s.Lphys, 1, 2))
end
function AnviLLM.cols_schedule(fmt::AnviLLM.Q6KFormat, K, M, T, ::CUDABackend)
    L = AnviLLM.chunks_per_block(fmt) * (K ÷ AnviLLM.block_elems(fmt))
    return (; L, Lphys = 16, WG = 64, R = 2, SK = q6k_segments(L, T))
end
q6k_segments(L, T) = isone(T) ? prevpow(2, clamp(L ÷ 16, 1, 4)) : 1

# One slot (`mv_id!`): the same schedules at one column, Q4_K with 4 lanes per row in place of 8, and 4 rows per
# lane in one segment where that still leaves 4 workgroups per multiprocessor (3072→12288: 58.6 µs against 67.9
# with 2 rows; with fewer workgroups 4 rows lose, 3072→3072: 26.9 against 20.5).
function AnviLLM.mv_schedule(fmt::AnviLLM.Q4KFormat, K, M, nu, backend::CUDABackend)
    s = invoke(AnviLLM.mv_schedule, Tuple{Any, Any, Any, Any, Any}, fmt, K, M, nu, backend)
    isone(nu) || return s
    Lphys, WG = 4, 64
    cld(M, WG ÷ Lphys * 4) >= 4 * AnviLLM.multiprocessor_count(backend) && return (; s..., Lphys, WG, R = 4, SK = 1)
    R = 2
    sk = AnviLLM.split_segments(M, R, 1, Lphys, s.L, WG, AnviLLM.cols_split_lanes(fmt))
    return (; s..., Lphys, WG, R, SK = min(sk, 2))
end
AnviLLM.multiprocessor_count(::CUDABackend) = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
function AnviLLM.mv_schedule(fmt::AnviLLM.Q6KFormat, K, M, nu, backend::CUDABackend)
    s = invoke(AnviLLM.mv_schedule, Tuple{Any, Any, Any, Any, Any}, fmt, K, M, nu, backend)
    isone(nu) || return s
    return (; s..., Lphys = 16, WG = 64, R = 2, SK = q6k_segments(s.L, 1))
end


# --- Products of a whole chunk: tensor-core tiles -------------------------------------------

# `matmul!`'s products run through `packed_matmul!` below, so prompt chunks are not capped.
AnviLLM.has_chunk_matmul(::CUDABackend) = true

# D = A B + C for one warp: `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, A 16 × 16 and B 16 × 8 in `Float16`,
# C and D 16 × 8 in `Float32`. Lane `(g, t) = divrem(lane, 4)` holds A's rows g and g + 8 at k = 2t, 2t + 1 (`a1`,
# `a2`) and 2t + 8, 2t + 9 (`a3`, `a4`), B's column g at the same k (`b1`, `b2`), each register two `Float16` (lower k
# in the low half), and C's and D's rows g, g + 8 at columns 2t, 2t + 1 as (g, 2t), (g, 2t + 1), (g + 8, 2t),
# (g + 8, 2t + 1). The sums are not rounded to nearest: on sm_89 they round toward zero, a unit of 2^-23.
@inline function mma16816(a1::UInt32, a2::UInt32, a3::UInt32, a4::UInt32, b1::UInt32, b2::UInt32, c::NTuple{4, Float32})
    return Base.llvmcall(
        """
        %r = call { float, float, float, float } asm "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {\$0,\$1,\$2,\$3}, {\$4,\$5,\$6,\$7}, {\$8,\$9}, {\$10,\$11,\$12,\$13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f"(i32 %0, i32 %1, i32 %2, i32 %3, i32 %4, i32 %5, float %6, float %7, float %8, float %9)
        %d0 = extractvalue { float, float, float, float } %r, 0
        %d1 = extractvalue { float, float, float, float } %r, 1
        %d2 = extractvalue { float, float, float, float } %r, 2
        %d3 = extractvalue { float, float, float, float } %r, 3
        %v0 = insertvalue [4 x float] undef, float %d0, 0
        %v1 = insertvalue [4 x float] %v0, float %d1, 1
        %v2 = insertvalue [4 x float] %v1, float %d2, 2
        %v3 = insertvalue [4 x float] %v2, float %d3, 3
        ret [4 x float] %v3
        """, NTuple{4, Float32}, Tuple{UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, Float32, Float32, Float32, Float32},
        a1, a2, a3, a4, b1, b2, c[1], c[2], c[3], c[4],
    )
end

# The tile product. A block takes `TC_TM` rows (one warp's two 16-row tiles) and `TN` tokens, a warp `8NB` of them;
# `K` is worked through in `mm_kernel!`'s passes, the pass's weights dequantized into shared memory by its loads and
# the activations read from `xp` as `mm_pack_kernel!` packs them. The pass order along `K` is free, so within a pass
# the kernel relabels positions: lane `(g, t)` reads the packed values 8t .. 8t + 7 of each 32-value window (one
# 16-byte load), the first 4 as k = 2t, 2t + 1, 2t + 8, 2t + 9 of the window's first `mma16816` and the last 4 as
# the same k of its second, so a pass takes an even number of slices of 16 (`packed_matmul!` checks). Each pass's sums
# start from zero and are added to the block's in order, as `mm_kernel!`'s are. With `S` > 1 the block takes the
# passes `z * cld(NP, S) .+ (0:(cld(NP, S) - 1))` of the `NP` (`z` its third block index) and writes its sums to
# `part`, which `tc_reduce!` adds in order of `z`.
const TC_TM = 32
# Shared rows of `mm_kp(P) + 32` values: the 16-byte loads of a quarter warp (rows g and g + 1, t = 0..3) then fall
# in distinct banks.
tc_kpad(P) = AnviLLM.mm_kp(P) + 32
tc_shared(P) = TC_TM * tc_kpad(P)

@inline function lds8(p::Core.LLVMPtr{Float16, AS}, i) where {AS}
    v = unsafe_load(reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, AS}, p + 2i), 1, Val(16))
    return (v[1].value, v[2].value, v[3].value, v[4].value)
end

@inline half1(v) = (v[1], v[2])
@inline half2(v) = (v[3], v[4])

# acc[i * NB + j + 1] += A_i B_j for the warp's 2 row tiles and NB token tiles, over the part pairs `mm_kernel!`
# multiplies (both parts of one operand against the high part of the other).
@inline function tc_step(acc::NTuple{N}, af, bf, ::Val{NB}, ::Val{P}) where {N, NB, P}
    return ntuple(Val(N)) do x
        i, j = divrem(x - 1, NB)
        c = acc[x]
        for qa in 1:P, qb in 1:P
            if qa + qb <= P + 1
                (r1, r3), (r2, r4) = af[i + 1][qa]
                b1, b2 = bf[j + 1][qb]
                c = mma16816(r1, r2, r3, r4, b1, b2, c)
            end
        end
        c
    end
end

# The sums of one pass of `NK` (even) slices of 16 values, from zero.
@inline function tc_pass(pa::NTuple{P}, xpp, abase, bbase, t, ::Val{NK}, ::Val{NB}, KPAD) where {P, NK, NB}
    acc = ntuple(_ -> (0.0f0, 0.0f0, 0.0f0, 0.0f0), Val(2NB))
    for s in 0:(NK ÷ 2 - 1)
        k0 = 32s + 8t
        af = ntuple(i -> ntuple(q -> (lds8(pa[q], abase + 16(i - 1) * KPAD + k0), lds8(pa[q], abase + (16(i - 1) + 8) * KPAD + k0)), Val(P)), Val(2))
        bf = ntuple(j -> ntuple(q -> lds8(xpp, bbase[j][q] + k0), Val(P)), Val(NB))
        acc = tc_step(acc, map(x -> map(((u, l),) -> (half1(u), half1(l)), x), af), map(x -> map(half1, x), bf), Val(NB), Val(P))
        acc = tc_step(acc, map(x -> map(((u, l),) -> (half2(u), half2(l)), x), af), map(x -> map(half2, x), bf), Val(NB), Val(P))
    end
    return acc
end

function tc_kernel!(y, part, w, xp, fmt, T, ldy, yoff, ::Val{K}, ::Val{M}, ::Val{KT}, ::Val{P}, ::Val{TN}, ::Val{NB}, ::Val{S}) where {K, M, KT, P, TN, NB, S}
    TM = TC_TM
    KP = AnviLLM.mm_kp(P)
    KPAD = tc_kpad(P)
    WN = 8NB
    WG = (TN ÷ WN) * 32
    li = Int(CUDA.threadIdx().x)
    r0 = (Int(CUDA.blockIdx().x) - 1) * TM
    t0 = (Int(CUDA.blockIdx().y) - 1) * TN
    z = Int(CUDA.blockIdx().z) - 1
    wn, lane = divrem(li - 1, 32)
    g, t = divrem(lane, 4)
    wh = CUDA.CuStaticSharedArray(Float16, tc_shared(P))
    wl = CUDA.CuStaticSharedArray(Float16, P == 2 ? tc_shared(P) : 1)
    ws = AnviLLM.PartsStore{P}(P == 2 ? (wh, wl) : (wh,))
    pa = P == 2 ? (pointer(wh), pointer(wl)) : (pointer(wh),)
    # The lane's B column in each token tile, clamped to the last token (whose sums are then not stored).
    bbase = ntuple(j -> ntuple(q -> ((q - 1) * T + min(t0 + wn * WN + 8(j - 1) + g, T - 1)) * KT, Val(P)), Val(NB))
    abase = g * KPAD
    acc = ntuple(_ -> (0.0f0, 0.0f0, 0.0f0, 0.0f0), Val(2NB))
    NP = KT ÷ KP
    tail = cld(AnviLLM.mm_chunks(fmt, K) * AnviLLM.mm_chunk_values(fmt) % KP, 16)
    NPS = cld(NP, S)
    p1 = z * NPS
    p2 = min(NP, p1 + NPS) - 1
    xpp = pointer(xp)
    if p1 <= p2
        loads = AnviLLM.mm_loads(fmt, w, p1, li, r0, 0, M, Val(K), Val(P), Val(TM), Val(WG))
        for p in p1:p2
            AnviLLM.mm_stores!(ws, fmt, loads, li, Val(P), Val(TM), Val(WG), KPAD)
            CUDA.sync_threads()
            p < p2 && (loads = AnviLLM.mm_loads(fmt, w, p + 1, li, r0, 0, M, Val(K), Val(P), Val(TM), Val(WG)))
            bb = map(x -> map(o -> o + p * KP, x), bbase)
            pass = if !iszero(tail) && p == NP - 1
                tc_pass(pa, xpp, abase, bb, t, Val(tail), Val(NB), KPAD)
            else
                tc_pass(pa, xpp, abase, bb, t, Val(KP ÷ 16), Val(NB), KPAD)
            end
            acc = map((s, q) -> map(+, s, q), acc, pass)
            CUDA.sync_threads()
        end
    end
    # `let`: a closure over the reassigned `acc` would box it.
    let acc = acc
        ntuple(Val(2NB)) do x
            i, j = divrem(x - 1, NB)
            c = acc[x]
            ntuple(Val(4)) do e
                row = r0 + 16i + g + 8((e - 1) ÷ 2)
                tok = t0 + wn * WN + 8j + 2t + (e - 1) % 2
                if row < M && tok < T
                    if S == 1
                        y[tok * ldy + yoff + row + 1] = c[e]
                    else
                        part[(z * T + tok) * M + row + 1] = c[e]
                    end
                end
                nothing
            end
            nothing
        end
    end
    return nothing
end

function tc_reduce!(y, part, M, T, ldy, yoff, ::Val{S}) where {S}
    i = (Int(CUDA.blockIdx().x) - 1) * Int(CUDA.blockDim().x) + Int(CUDA.threadIdx().x) - 1
    if i < M * T
        tok, row = divrem(i, M)
        v = part[tok * M + row + 1]
        for z in 1:(S - 1)
            v += part[(z * T + tok) * M + row + 1]
        end
        y[tok * ldy + yoff + row + 1] = v
    end
    return nothing
end

# The tokens of a block (`TN`), the 8-token tiles of a warp (`NB`) and the split of `K` (`S`) of the tile product of
# `T` columns of `M` rows and `KT` packed values per part (`P` parts), on a device of `nsm` multiprocessors. `K` is
# split only for more than `SHORT_MAX` columns, which `launch_chunk!` launches directly rather than recording, so the
# split's scratch is allocated per product; then into the fewest of 2, 4 and 8 that give `8 nsm` blocks where the
# unsplit product gives fewer than `4 nsm`, each split keeping at least 3 passes.
#
# A block of 33 to 64 tokens takes 4 warps of 16 tokens (NB = 2): dory2's 512-token prompt in chunks of 64 takes 191 ms
# with them against 209.5 ms with 2 warps of 32 (RTX 4070).
function tc_shape(KT, M, T, P, nsm)
    NB = T <= 8 ? 1 : T <= 16 ? 2 : T <= 32 ? 4 : T <= 64 ? 2 : 4
    TN = T <= 32 ? 8NB : T <= 64 ? 64 : 128
    blocks = cld(M, TC_TM) * cld(T, TN)
    (T <= AnviLLM.SHORT_MAX || blocks >= 4nsm) && return (TN, NB, 1)
    NP = KT ÷ AnviLLM.mm_kp(P)
    S = 1
    while S < 8 && blocks * S < 8nsm && NP ÷ (2S) >= 3
        S *= 2
    end
    return (TN, NB, S)
end

function AnviLLM.packed_matmul!(y, w, x, pair, xp, fmt, K, M, T, KT, parts, ldy, yoff, backend::CUDABackend)
    iszero(UInt(pointer(xp)) % 16) || throw(ArgumentError("the packed activations must start on a 16-byte boundary"))
    iseven(cld(AnviLLM.mm_chunks(fmt, K) * AnviLLM.mm_chunk_values(fmt) % AnviLLM.mm_kp(parts), 16)) ||
        throw(ArgumentError(lazy"the last pass of K = $K holds an odd number of 16-value slices, which the tile product does not read"))
    AnviLLM.mm_pack_kernel!(backend, 256)(xp, x, pair, nothing, T, fmt, Val(K), Val(KT), Val(parts); ndrange = T * KT)
    TN, NB, S = tc_shape(KT, M, T, parts, AnviLLM.multiprocessor_count(backend))
    S > 1 && CUDA.is_capturing() &&
        throw(ArgumentError(lazy"a product of $T columns splits K and allocates its scratch per product, which a recording cannot hold"))
    part = S > 1 ? similar(y, Float32, S * M * T) : y
    CUDA.@cuda always_inline = true threads = (TN ÷ 8NB) * 32 blocks = (cld(M, TC_TM), cld(T, TN), S) tc_kernel!(
        y, part, w, xp, fmt, T, ldy, yoff, Val(K), Val(M), Val(KT), Val(parts), Val(TN), Val(NB), Val(S)
    )
    if S > 1
        CUDA.@cuda threads = 256 blocks = cld(M * T, 256) tc_reduce!(y, part, M, T, ldy, yoff, Val(S))
        CUDA.unsafe_free!(part)
    end
    return y
end

# --- The int8 tile product -----------------------------------------------------------------------

AnviLLM.has_int8_matmul(::Union{AnviLLM.Q4KFormat, AnviLLM.Q6KFormat, AnviLLM.Q8_0Format}, ::CUDABackend) = true

# m16n8k32 and m16n8k16 of signed bytes with `Int32` sums: `d = c + A B` for A 16 × k (rows), B k × 8 (columns)
# and C, D 16 × 8, exact. Lane `(g, t) = divrem(lane, 4)` holds, 4 bytes to a word in order of k: of A, row `g`
# (`a0`, and `a2` for k from 16) and row `g + 8` (`a1`, `a3`) at k = 4t .. 4t + 3; of B, column `g` at
# k = 4t .. 4t + 3 (`b0`, and `b1` for k from 16); of C and D, `(g, 2t)`, `(g, 2t + 1)`, `(g + 8, 2t)`,
# `(g + 8, 2t + 1)`.
@inline function mma_s8_k32(a0::UInt32, a1::UInt32, a2::UInt32, a3::UInt32, b0::UInt32, b1::UInt32, c::NTuple{4, Int32})
    return Base.llvmcall(
        """
        %r = call { i32, i32, i32, i32 } asm "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {\$0,\$1,\$2,\$3}, {\$4,\$5,\$6,\$7}, {\$8,\$9}, {\$10,\$11,\$12,\$13};", "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r"(i32 %0, i32 %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i32 %9)
        %d0 = extractvalue { i32, i32, i32, i32 } %r, 0
        %d1 = extractvalue { i32, i32, i32, i32 } %r, 1
        %d2 = extractvalue { i32, i32, i32, i32 } %r, 2
        %d3 = extractvalue { i32, i32, i32, i32 } %r, 3
        %v0 = insertvalue [4 x i32] undef, i32 %d0, 0
        %v1 = insertvalue [4 x i32] %v0, i32 %d1, 1
        %v2 = insertvalue [4 x i32] %v1, i32 %d2, 2
        %v3 = insertvalue [4 x i32] %v2, i32 %d3, 3
        ret [4 x i32] %v3
        """, NTuple{4, Int32}, Tuple{UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, Int32, Int32, Int32, Int32},
        a0, a1, a2, a3, b0, b1, c[1], c[2], c[3], c[4],
    )
end
@inline function mma_s8_k16(a0::UInt32, a1::UInt32, b0::UInt32, c::NTuple{4, Int32})
    return Base.llvmcall(
        """
        %r = call { i32, i32, i32, i32 } asm "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {\$0,\$1,\$2,\$3}, {\$4,\$5}, {\$6}, {\$7,\$8,\$9,\$10};", "=r,=r,=r,=r,r,r,r,r,r,r,r"(i32 %0, i32 %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6)
        %d0 = extractvalue { i32, i32, i32, i32 } %r, 0
        %d1 = extractvalue { i32, i32, i32, i32 } %r, 1
        %d2 = extractvalue { i32, i32, i32, i32 } %r, 2
        %d3 = extractvalue { i32, i32, i32, i32 } %r, 3
        %v0 = insertvalue [4 x i32] undef, i32 %d0, 0
        %v1 = insertvalue [4 x i32] %v0, i32 %d1, 1
        %v2 = insertvalue [4 x i32] %v1, i32 %d2, 2
        %v3 = insertvalue [4 x i32] %v2, i32 %d3, 3
        ret [4 x i32] %v3
        """, NTuple{4, Int32}, Tuple{UInt32, UInt32, UInt32, Int32, Int32, Int32, Int32},
        a0, a1, b0, c[1], c[2], c[3], c[4],
    )
end

# The tile multiplies start their sums from `TC8_BIAS`, the bits of the `Float32` 2^23 + 2^22: for an integer sum
# `S` below 2^22 in magnitude the biased sum's bits are the `Float32` `TC8_FBIAS + S` exactly, so `tc8_float`
# converts without an integer-to-float instruction. A scale group's sum is at most 32 · 128 · 127 = 520192.
const TC8_BIAS = reinterpret(Int32, 0x4b400000)
const TC8_FBIAS = 1.2582912f7
@inline tc8_float(d) = reinterpret(Float32, d) - TC8_FBIAS

# A block takes `TC8_TM` rows and 128 tokens, each of its 4 warps the block's 4 row tiles of 16 by 4 token tiles of
# 8. Shared rows of quants are `TC8_RPAD` bytes apart and rows of scales `TC8_SPAD`, so that the 16-byte loads of
# a quarter warp fall in distinct banks.
const TC8_TM = 64
const TC8_WG = 128
const TC8_RPAD = 192
const TC8_SPAD = 48

@inline function ld16(p::Core.LLVMPtr{T, AS}, o, ::Type{E}) where {T, AS, E}
    v = unsafe_load(reinterpret(Core.LLVMPtr{NTuple{4, VecElement{E}}, AS}, p + o), 1, Val(16))
    return (v[1].value, v[2].value, v[3].value, v[4].value)
end
# The value of warp lane `lane` (0-based).
@inline shuffle(x, lane) = CUDA.shfl_sync(0xffffffff, x, lane + 1)
@inline bytes4(a, b, c, d) = UInt32(a % UInt8) | (UInt32(b % UInt8) << 8) | (UInt32(c % UInt8) << 16) | (UInt32(d % UInt8) << 24)
@inline retype(::Type{E}, p::Core.LLVMPtr{T, AS}) where {E, T, AS} = reinterpret(Core.LLVMPtr{E, AS}, p)

# The activations for the int8 product, one thread per token and block of 32 along `KT` (whole passes of 128):
# `few_round`'s quants as bytes at their packed places (`int8_word`) in `xq` (`KT` bytes per token), and in `xs`
# each block's scale `dx`, with `PAIRS` followed by `dx Σ xq`. A block past `K` is zeros.
function mm_pack8_kernel!(xq, xs, x, pair, T, ::Val{K}, ::Val{KT}, ::Val{PAIRS}) where {K, KT, PAIRS}
    i = (Int(CUDA.blockIdx().x) - 1) * Int(CUDA.blockDim().x) + Int(CUDA.threadIdx().x) - 1
    tok, b = divrem(i, KT ÷ 32)
    if tok < T
        valid = 32b < K
        o = tok * K + (valid ? 32b : 0)
        d, q = AnviLLM.few_round(ntuple(k -> AnviLLM.mm_value(x, pair, o + k), Val(32)))
        d = ifelse(valid, d, 0.0f0)
        pq = retype(UInt32, pointer(xq))
        ps = retype(Float32, pointer(xs))
        p, bb = divrem(b, 4)
        ntuple(Val(8)) do w1
            wi = w1 - 1
            word = bytes4(q[4wi + 1], q[4wi + 2], q[4wi + 3], q[4wi + 4])
            unsafe_store!(pq, ifelse(valid, word, UInt32(0)), tok * (KT ÷ 4) + 32p + AnviLLM.int8_word(bb, wi) + 1, Val(4))
            nothing
        end
        if PAIRS
            unsafe_store!(ps, d, 2(tok * (KT ÷ 32) + b) + 1, Val(4))
            unsafe_store!(ps, d * Float32(AnviLLM.few_fold((a, k) -> a + q[k + 1], Int32(0), Val(32))), 2(tok * (KT ÷ 32) + b) + 2, Val(4))
        else
            unsafe_store!(ps, d, tok * (KT ÷ 32) + b + 1, Val(4))
        end
    end
    return nothing
end

# One block of 32 for one output tile: `c` plus the block's scaled integer sums. `R` holds the weight's factors of
# rows g and g + 8 and `s` the activations' of tokens 2t and 2t + 1, each for the pair's two blocks. Q4_K and
# Q8_0: `fma(α, dx F(S), c)` then `fma(β, sx, ·)`. Q6_K: the same for each of its two scale groups of 16, without
# a minimum.
@inline function tc8_block(c, ::Val{h}, fmt, u, l, v, R, s) where {h}
    d = mma_s8_k32(u[2h + 1], l[2h + 1], u[2h + 2], l[2h + 2], v[2h + 1], v[2h + 2], (TC8_BIAS, TC8_BIAS, TC8_BIAS, TC8_BIAS))
    return ntuple(Val(4)) do e
        rs = R[(e - 1) ÷ 2 + 1]
        ts = s[(e - 1) % 2 + 1]
        fma(rs[2h + 2], ts[2h + 2], fma(rs[2h + 1], ts[2h + 1] * tc8_float(d[e]), c[e]))
    end
end
@inline function tc8_block(c, ::Val{h}, ::AnviLLM.Q6KFormat, u, l, v, R, s) where {h}
    d0 = mma_s8_k16(u[2h + 1], l[2h + 1], v[2h + 1], (TC8_BIAS, TC8_BIAS, TC8_BIAS, TC8_BIAS))
    d1 = mma_s8_k16(u[2h + 2], l[2h + 2], v[2h + 2], (TC8_BIAS, TC8_BIAS, TC8_BIAS, TC8_BIAS))
    return ntuple(Val(4)) do e
        rs = R[(e - 1) ÷ 2 + 1]
        dx = s[(e - 1) % 2 + 1][2h + 1]
        fma(rs[2h + 2], dx * tc8_float(d1[e]), fma(rs[2h + 1], dx * tc8_float(d0[e]), c[e]))
    end
end
# The token scales this lane loaded (token g of tile t) to every lane that needs them: tokens 2t and 2t + 1 of
# tile j come from lanes 4 (2t + e - 1) + j - 1.
@inline token_scales(ch, t) = ntuple(j -> ntuple(e -> map(x -> shuffle(x, 4(2t + e - 1) + j - 1), ch), Val(2)), Val(4))
# The first `NH` of blocks 2m and 2m + 1 of the pass into `acc`. `gvp`: the byte offsets of the lane's 4 token
# columns' pass in the packed quants; `svp`: of the lane's token's scales of the pass; `D`: Q6_K's token scales of
# the pass, loaded once for its 4 blocks.
@inline function tc8_pair(acc::NTuple{4}, m, ::Val{NH}, fmt, pq, pw, px, ps, g, t, gvp, svp, D) where {NH}
    V = ntuple(j -> ld16(px, gvp[j] + 64m + 16t, UInt32), Val(4))
    S = if fmt isa AnviLLM.Q6KFormat
        map(x -> map(d -> (d[2m + 1], 0.0f0, d[2m + 2], 0.0f0), x), D)
    else
        token_scales(ld16(ps, svp + 16m, Float32), t)
    end
    return ntuple(Val(4)) do i
        row = 16(i - 1) + g
        u = ld16(pq, row * TC8_RPAD + 64m + 16t, UInt32)
        l = ld16(pq, (row + 8) * TC8_RPAD + 64m + 16t, UInt32)
        # Lane (g, t) loads the factors of row g + 8 (t % 2); rows g and g + 8 come from lanes 4g and 4g + 1.
        wr = ld16(pw, TC8_SPAD * (row + 8(t % 2)) + 16m, Float32)
        R = (map(x -> shuffle(x, 4g), wr), map(x -> shuffle(x, 4g + 1), wr))
        a4 = acc[i]
        ntuple(Val(4)) do j
            c = tc8_block(a4[j], Val(0), fmt, u, l, V[j], R, S[j])
            NH == 2 ? tc8_block(c, Val(1), fmt, u, l, V[j], R, S[j]) : c
        end
    end
end
# The first `NBL` blocks of a pass into `acc`.
@inline function tc8_pass(acc, ::Val{NBL}, fmt, pq, pw, px, ps, g, t, gvp, svp) where {NBL}
    D = fmt isa AnviLLM.Q6KFormat ? token_scales(ld16(ps, svp, Float32), t) : nothing
    acc = tc8_pair(acc, 0, Val(min(NBL, 2)), fmt, pq, pw, px, ps, g, t, gvp, svp, D)
    return NBL > 2 ? tc8_pair(acc, 1, Val(NBL - 2), fmt, pq, pw, px, ps, g, t, gvp, svp, D) : acc
end

# The lane's loaded weights (`int8_loads`) into the block's shared rows.
@inline function tc8_stores!(fmt, pq, pw, loads::NTuple{NJ}, li) where {NJ}
    ntuple(jj -> AnviLLM.chunk_store_q!(fmt, pq, pw, loads[jj], li - 1 + (jj - 1) * TC8_WG, TC8_RPAD, TC8_SPAD), Val(NJ))
    return nothing
end

# The int8 tile product. Per pass of 128 along `K` the block's lanes write its rows' quants and scale factors to
# shared memory (`chunk_store_q!`), then each warp multiplies them with its tokens' quants from `xq`, one tile
# multiply per scale group, and adds each group's scaled sum to the output's `Float32` sum, which runs across the
# passes. A last pass of fewer than 4 blocks multiplies only those. Column `t` goes to `out[t * ld + off .+ (1:M)]`;
# with `S` > 1 the block takes the passes of split `z` as `tc_kernel!` does and its sums go `z * T` columns further,
# for `tc_reduce!`.
# The quants and the scales of the activations come as two arrays: with one, the scales at an offset, the product of
# 3072 by 3072 at 512 columns takes 163 µs against 151 (RTX 4070).
# Q6_K's weights are loaded just before they are stored (its loads are byte loads, which the multiplies do not
# hide as well as they hide Q4_K's); the others' during the pass before.
function tc8_kernel!(out, w, xq, xs, fmt, T, ld, off, ::Val{K}, ::Val{M}, ::Val{KT}, ::Val{S}) where {K, M, KT, S}
    NP = KT ÷ 128
    late = fmt isa AnviLLM.Q6KFormat
    li = Int(CUDA.threadIdx().x)
    r0 = (Int(CUDA.blockIdx().x) - 1) * TC8_TM
    t0 = (Int(CUDA.blockIdx().y) - 1) * 128
    z = Int(CUDA.blockIdx().z) - 1
    wn, lane = divrem(li - 1, 32)
    g, t = divrem(lane, 4)
    wq = CUDA.CuStaticSharedArray(UInt32, TC8_TM * TC8_RPAD ÷ 4)
    ws = CUDA.CuStaticSharedArray(Float32, TC8_TM * TC8_SPAD ÷ 4)
    pq, pw, px, ps = pointer(wq), pointer(ws), pointer(xq), pointer(xs)
    # Bytes of token scales per pass: `(dx, sx)` per block, or Q6_K's `dx` alone.
    SB = late ? 16 : 32
    # The lane's token column in each token tile and the token whose scales it loads, clamped to the last token
    # (whose sums are then not stored).
    gv = ntuple(j -> min(t0 + 32wn + 8(j - 1) + g, T - 1) * KT, Val(4))
    sv = SB * min(t0 + 32wn + 8t + g, T - 1) * NP
    zero4 = (0.0f0, 0.0f0, 0.0f0, 0.0f0)
    acc = ntuple(_ -> (zero4, zero4, zero4, zero4), Val(4))
    tail = (K ÷ 32) % 4
    NPS = cld(NP, S)
    p1 = z * NPS
    p2 = min(NP, p1 + NPS) - 1
    if p1 <= p2
        loads = AnviLLM.int8_loads(fmt, w, p1, li, r0, M, Val(K), Val(TC8_TM), Val(TC8_WG))
        for p in p1:p2
            late && p > p1 && (loads = AnviLLM.int8_loads(fmt, w, p, li, r0, M, Val(K), Val(TC8_TM), Val(TC8_WG)))
            tc8_stores!(fmt, pq, pw, loads, li)
            CUDA.sync_threads()
            !late && p < p2 && (loads = AnviLLM.int8_loads(fmt, w, p + 1, li, r0, M, Val(K), Val(TC8_TM), Val(TC8_WG)))
            gvp = map(o -> o + 128p, gv)
            acc = if !iszero(tail) && p == NP - 1
                tc8_pass(acc, Val(tail), fmt, pq, pw, px, ps, g, t, gvp, sv + SB * p)
            else
                tc8_pass(acc, Val(4), fmt, pq, pw, px, ps, g, t, gvp, sv + SB * p)
            end
            CUDA.sync_threads()
        end
    end
    # `let`: a closure over the reassigned `acc` would box it.
    let acc = acc
        ntuple(Val(4)) do i
            ntuple(Val(4)) do j
                ntuple(Val(4)) do e
                    row = r0 + 16(i - 1) + g + 8((e - 1) ÷ 2)
                    tok = t0 + 32wn + 8(j - 1) + 2t + (e - 1) % 2
                    if row < M && tok < T
                        out[((S == 1 ? 0 : z * T) + tok) * ld + off + row + 1] = acc[i][j][e]
                    end
                    nothing
                end
                nothing
            end
            nothing
        end
    end
    return nothing
end

# The products the prompt route takes as int8: from 128 columns, more than 4 row tiles and 16 blocks. The kernel's
# blocks are 64 rows by 128 columns whatever the shape, where the `Float16` one's follow it. Measured on an RTX 4070
# with the 4B model's products at 5 to 512 columns, the int8 product is the faster one for these shapes at K = 3072
# and 12288; at K = 256 (256 by 3072) it is the faster one only at 512 columns and 7 to 18% slower at 128 to 256,
# which the rule, having no term in K, takes as int8 too.
AnviLLM.int8_shape(::CUDABackend, M, T) = T >= 128 && M > 4TC8_TM && cld(M, TC8_TM) * cld(T, 128) >= 16

# The split of `K` of the int8 product of `T` columns of `M` rows and `KT` packed values per column, on a device
# of `nsm` multiprocessors: doubled, to at most 4 and to no fewer than 3 passes per block, while the blocks are fewer
# than the multiprocessors or a block has more than 48 passes. Measured at 512 columns (RTX 4070, 46
# multiprocessors), this is within 10% of the fastest of 1, 2 and 4 for every product of the 4B model. A recording
# cannot hold the scratch of a split, so the at most `SHORT_MAX` columns it takes are not split.
function tc8_split(KT, M, T, nsm)
    T <= AnviLLM.SHORT_MAX && return 1
    blocks = cld(M, TC8_TM) * cld(T, 128)
    NP = KT ÷ 128
    S = 1
    while S < 4 && NP ÷ (2S) >= 3 && (blocks * S < nsm || NP ÷ S > 48)
        S *= 2
    end
    return S
end

# The int8 product with `S` splits of `K`.
function int8_product!(y, w, x, pair, xp, fmt, K, M, T, KT, ldy, yoff, S)
    iszero(UInt(pointer(xp)) % 16) || throw(ArgumentError("the packed activations must start on a 16-byte boundary"))
    S > 1 && CUDA.is_capturing() &&
        throw(ArgumentError(lazy"a product of $T columns splits K and allocates its scratch per product, which a recording cannot hold"))
    # `xp` as bytes: `T * KT` of quants, then the scales, 8 bytes per block of 32 or Q6_K's 4.
    pairs = !(fmt isa AnviLLM.Q6KFormat)
    nq = T * KT ÷ 2
    xq, xs = view(xp, 1:nq), view(xp, (nq + 1):(nq + nq ÷ (pairs ? 4 : 8)))
    CUDA.@cuda always_inline = true threads = 256 blocks = cld(T * (KT ÷ 32), 256) mm_pack8_kernel!(xq, xs, x, pair, T, Val(K), Val(KT), Val(pairs))
    part = S > 1 ? similar(y, Float32, S * M * T) : y
    out, ld, off = S > 1 ? (part, M, 0) : (y, ldy, yoff)
    CUDA.@cuda always_inline = true threads = TC8_WG blocks = (cld(M, TC8_TM), cld(T, 128), S) tc8_kernel!(out, w, xq, xs, fmt, T, ld, off, Val(K), Val(M), Val(KT), Val(S))
    if S > 1
        CUDA.@cuda threads = 256 blocks = cld(M * T, 256) tc_reduce!(y, part, M, T, ldy, yoff, Val(S))
        CUDA.unsafe_free!(part)
    end
    return y
end

AnviLLM.packed_int8_matmul!(y, w, x, pair, xp, fmt, K, M, T, KT, ldy, yoff, backend::CUDABackend) =
    int8_product!(y, w, x, pair, xp, fmt, K, M, T, KT, ldy, yoff, tc8_split(KT, M, T, AnviLLM.multiprocessor_count(backend)))

# --- Attention of a prompt chunk on the tensor cores -------------------------------------------

# A block takes one key/value head and `16 NTG` tokens: warp `w` takes query head `kvh G + w % G` and the 16 tokens
# `16 (w ÷ G) .+ (0:15)` of the block, one per row of its tiles. The keys go in tiles of `TCA_BC` positions from
# position 0, staged in shared memory once for all the block's warps: K by position (`[pos][dim]`) and V transposed
# (`[dim][pos]`), each row padded by 32 values so that the 16-byte reads of a quarter warp (two rows) fall in distinct
# banks. A tile's scores are `mma16816` from zero over the dimensions, relabeled as `tc_pass` relabels them; the
# weights go from the scores' C layout to the A layout of the value multiply without a shuffle, because the key
# columns of each 32-position window are relabeled by `tile_pos`. The softmax is online, in `Float32`.
const TCA_BC = 64
tca_kstride(HD) = HD + 32
const TCA_VSTRIDE = TCA_BC + 32

# The position, within its tile, of key column `c` (0..7) of score tile `j` (0 or 1) of slice `s` (0 or 1) of the
# 32-position window `w`. Slice `s` of window `w` is the k = 16 slice of the value multiply that holds positions
# `32w + 8t + 4s .+ (0:3)` at k = 2t, 2t + 1, 2t + 8, 2t + 9, so that a lane's B fragment of V is one 16-byte read of
# 8 consecutive positions; score tile `j` gives that slice's k = 2t + 8j, 2t + 8j + 1 from its columns 2t, 2t + 1.
@inline tile_pos(w, s, j, c) = 32w + 8(c ÷ 2) + 4s + 2j + c % 2

@inline pack2(a, b) = UInt32(reinterpret(UInt16, a)) | (UInt32(reinterpret(UInt16, b)) << 16)
@inline pack8(x) = (pack2(x[1], x[2]), pack2(x[3], x[4]), pack2(x[5], x[6]), pack2(x[7], x[8]))
# 8 values as `P` `Float16` parts, each packed in pairs: the rounding, then the rounded remainder.
@inline function parts8(x::NTuple{8}, ::Val{P}) where {P}
    hi = map(Float16, x)
    P == 1 && return (pack8(hi),)
    return (pack8(hi), pack8(map((v, a) -> Float16(Float32(v) - Float32(a)), x, hi)))
end

@inline function sts16(p::Core.LLVMPtr{Float16, AS}, i, v::NTuple{4, UInt32}) where {AS}
    unsafe_store!(reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, AS}, p + 2i), map(VecElement, v), 1, Val(16))
    return nothing
end

# The scores of one 8-key tile for the lane's rows g and g + 8: the key `k0` values past `kl` in the staged K, against the
# query fragments `qf` (per 32-dimension window, per part, the two rows' 4 registers).
@inline function tca_scores(qf::NTuple{NS}, kl, k0, ::Val{P}) where {NS, P}
    return Base.afoldl((0.0f0, 0.0f0, 0.0f0, 0.0f0), ntuple(identity, Val(NS))...) do c, sd
        kv = lds8(kl, k0 + 32(sd - 1))
        tca_qk(qf[sd], kv[3], kv[4], Val(2), tca_qk(qf[sd], kv[1], kv[2], Val(1), c))
    end
end

# `acc` plus the weights of one slice (its `P` parts) times the B fragment `b1`, `b2` of V.
@inline tca_pv(pf::Tuple{Any}, b1, b2, acc) = mma16816(pf[1][1], pf[1][2], pf[1][3], pf[1][4], b1, b2, acc)
@inline tca_pv(pf::Tuple{Any, Any}, b1, b2, acc) = tca_pv((pf[2],), b1, b2, tca_pv((pf[1],), b1, b2, acc))

# `c` plus the query parts `qp` (the two rows' registers) of half `H` of a 32-dimension window times the key fragment.
@inline tca_qk(qp::Tuple{Any}, b1, b2, ::Val{1}, c) = mma16816(qp[1][1][1], qp[1][2][1], qp[1][1][2], qp[1][2][2], b1, b2, c)
@inline tca_qk(qp::Tuple{Any}, b1, b2, ::Val{2}, c) = mma16816(qp[1][1][3], qp[1][2][3], qp[1][1][4], qp[1][2][4], b1, b2, c)
@inline tca_qk(qp::Tuple{Any, Any}, b1, b2, h, c) = tca_qk((qp[2],), b1, b2, h, tca_qk((qp[1],), b1, b2, h, c))

# One operand's 8-value loads of tile `kt` (in rounds of `NT` threads), as `Float16`, positions clamped to `cap`. K
# (`VT` false) by position-major chunks of 8 dimensions; V (`VT` true) with the position fastest, so that the
# transposing stores of a warp fall in distinct banks. Index arithmetic is in `Int32` (the method checks the caches'
# lengths).
@inline function tca_coords(i, ::Val{HD}, ::Val{VT}) where {HD, VT}
    if VT
        ch, pl = divrem(i, Int32(TCA_BC))
    else
        pl, ch = divrem(i, Int32(HD ÷ 8))
    end
    return pl, ch
end
@inline function tca_loads(c, fmt, kt, li, kvh, cap, last, flag, ::Val{HD}, ::Val{NKV}, ::Val{NT}, vt::Val{VT}) where {HD, NKV, NT, VT}
    NK8 = Int32(TCA_BC * (HD ÷ 8))
    return ntuple(Val(cld(TCA_BC * (HD ÷ 8), NT))) do r
        i = Int32(li - 1 + (r - 1) * NT)
        pl, ch = tca_coords(i, Val(HD), vt)
        pos = min(kt * Int32(TCA_BC) + pl, cap)
        x = if i < NK8
            AnviLLM.cache_load8(c, fmt, Int((pos * Int32(NKV) + kvh) * Int32(HD) + 8ch))
        else
            # The load's own type (Float32 for a block format): a union of the two tuples spills.
            ntuple(_ -> isnothing(fmt) ? zero(Float16) : 0.0f0, Val(8))
        end
        h = map(Float16, x)
        tca_check!(flag, fmt, vt, h, x, (i < NK8) & (kt * Int32(TCA_BC) + pl <= last))
        h
    end
end

# Sets `flag[1]` for 8 loaded values `x`, as `Float16` `h`, of a position up to the block's last key (`keep`) that the
# kernel cannot attend as exact attention would. A value (`VT`) that is not finite: its zero weight in the rows before
# its position gives NaN there. A key past the Float16 range though finite in Float32: it would score as Inf. A Float16
# cache's keys are Float16 already, and F8E4M3's decode to at most 448 in magnitude (code 0x7E is the Float16 1.75
# scaled by 2^8; 0x7F is NaN), so neither can overflow; a key that is not finite is masked where it is past a row, and
# exact attention gives the same Inf or NaN elsewhere.
@inline function tca_check!(flag, fmt, ::Val{true}, h, x, keep)
    keep & (Base.Cartesian.@ncall 8 (|) k -> !isfinite(h[k])) && (flag[1] = UInt32(1))
    return nothing
end
@inline tca_check!(flag, ::Union{Nothing, AnviLLM.F8E4M3Format}, ::Val{false}, h, x, keep) = nothing
@inline function tca_check!(flag, fmt, ::Val{false}, h, x, keep)
    keep & (Base.Cartesian.@ncall 8 (|) k -> isinf(h[k]) & isfinite(x[k])) && (flag[1] = UInt32(1))
    return nothing
end
# Sets `flag[1]` when one of 8 queries is finite but past the Float16 range: its Float16 part would be Inf.
@inline function tca_query_check!(flag, x)
    (Base.Cartesian.@ncall 8 (|) k -> (abs(x[k]) >= 65520.0f0) & (abs(x[k]) < Inf32)) && (flag[1] = UInt32(1))
    return nothing
end

@inline function tca_stores!(p, loads::NTuple{NL}, li, ::Val{HD}, ::Val{NT}, vt::Val{VT}) where {NL, HD, NT, VT}
    NK8 = Int32(TCA_BC * (HD ÷ 8))
    ntuple(Val(NL)) do r
        i = Int32(li - 1 + (r - 1) * NT)
        pl, ch = tca_coords(i, Val(HD), vt)
        x = loads[r]
        if i < NK8
            if VT
                Base.Cartesian.@nexprs 8 k -> unsafe_store!(p, x[k], (8ch + k - 1) * TCA_VSTRIDE + pl + 1)
            else
                sts16(p, pl * tca_kstride(HD) + 8ch, pack8(x))
            end
        end
        nothing
    end
    return nothing
end

function tca_kernel!(att, y, kc, vc, kfmt, vfmt, flag, R, qo, p0, T, ns, ::Val{HD}, ::Val{NKV}, ::Val{G}, ::Val{NTG}, ::Val{P}) where {HD, NKV, G, NTG, P}
    KST = tca_kstride(HD)
    NT = 32 * G * NTG
    li = Int(CUDA.threadIdx().x)
    wp, lane = divrem(li - 1, 32)
    g, tq = divrem(lane, 4)
    kvh = Int(CUDA.blockIdx().x) - 1
    tb0 = (Int(CUDA.blockIdx().y) - 1) * 16NTG
    h = kvh * G + wp % G
    tw0 = tb0 + 16(wp ÷ G)
    lastkey = p0 + min(tb0 + 16NTG, T) - 1
    ntiles = lastkey ÷ TCA_BC + 1
    active = tw0 < T
    # The lane's rows; those past the last token repeat it and are not stored.
    tg, tg8 = min(tw0 + g, T - 1), min(tw0 + g + 8, T - 1)
    Pg, Pg8 = p0 + tg, p0 + tg8
    wfirst, wlast = p0 + tw0, p0 + min(tw0 + 15, T - 1)
    ks = CUDA.CuStaticSharedArray(Float16, TCA_BC * tca_kstride(HD))
    vs = CUDA.CuStaticSharedArray(Float16, HD * TCA_VSTRIDE)
    kp, vp = pointer(ks), pointer(vs)
    # The lane's own rows of K (key column g) and of V (dimension g), at its 8 values (8tq); every read adds a constant.
    kl, vl = kp + 2 * (tile_pos(0, 0, 0, g) * KST + 8tq), vp + 2 * (g * TCA_VSTRIDE + 8tq)
    # The query fragments, per 32-dimension window and part, the two rows' 4 registers. At parts 1 they are held
    # through the key loop; at parts 2 both parts are rebuilt from `y` for each tile, which keeps the kernel within its
    # registers.
    qparts(::Val{Q}) where {Q} = ntuple(Val(HD ÷ 32)) do sd
        i0 = qo + h * HD + 32(sd - 1) + 8tq
        a, b = parts8(AnviLLM.vload8(y, tg * R + i0), Val(Q)), parts8(AnviLLM.vload8(y, tg8 * R + i0), Val(Q))
        ((a[1], b[1]), (a[Q], b[Q]))
    end
    qhi = map(q -> (q[1],), qparts(Val(1)))
    if active
        ntuple(Val(HD ÷ 32)) do sd
            i0 = qo + h * HD + 32(sd - 1) + 8tq
            tca_query_check!(flag, AnviLLM.vload8(y, tg * R + i0))
            tca_query_check!(flag, AnviLLM.vload8(y, tg8 * R + i0))
        end
    end
    m1 = m2 = -Inf32
    z1 = z2 = 0.0f0
    o = ntuple(_ -> (0.0f0, 0.0f0, 0.0f0, 0.0f0), Val(HD ÷ 8))
    # A key past a row's position gives a score the mask replaces, whatever the cell holds; a value there is multiplied
    # by a zero weight, so it must be finite, and values are clamped to the block's last key.
    kcap, vcap = Int32(ns - 1), Int32(lastkey)
    kvh32 = Int32(kvh)
    ldk(kt) = tca_loads(kc, kfmt, Int32(kt), li, kvh32, kcap, vcap, flag, Val(HD), Val(NKV), Val(NT), Val(false))
    ldv(kt) = tca_loads(vc, vfmt, Int32(kt), li, kvh32, vcap, vcap, flag, Val(HD), Val(NKV), Val(NT), Val(true))
    for kt in 0:(ntiles - 1)
        # Each tile is loaded, stored and multiplied in turn: holding the next tile's loads in registers through the
        # multiplies spills them on sm_89.
        tca_stores!(kp, ldk(kt), li, Val(HD), Val(NT), Val(false))
        tca_stores!(vp, ldv(kt), li, Val(HD), Val(NT), Val(true))
        CUDA.sync_threads()
        k0 = kt * TCA_BC
        # A tile wholly past the warp's last row changes none of its sums, so the warp skips it.
        if active && k0 <= wlast
            qf = P == 1 ? qhi : map(q -> (q[1], q[2]), qparts(Val(2)))
            raw = ntuple(Val(8)) do J
                w, s, j = (J - 1) ÷ 4, ((J - 1) ÷ 2) % 2, (J - 1) % 2
                tca_scores(qf, kl, (32w + 4s + 2j) * KST, Val(P))
            end
            # The causal mask: a score past its row's position is -Inf (its weight 0).
            sc = ntuple(Val(8)) do J
                w, s, j = (J - 1) ÷ 4, ((J - 1) ÷ 2) % 2, (J - 1) % 2
                pa = k0 + tile_pos(w, s, j, 2tq)
                c = raw[J]
                (ifelse(pa > Pg, -Inf32, c[1]), ifelse(pa + 1 > Pg, -Inf32, c[2]), ifelse(pa > Pg8, -Inf32, c[3]), ifelse(pa + 1 > Pg8, -Inf32, c[4]))
            end
            mx1 = mapreduce(c -> max(c[1], c[2]), max, sc)
            mx2 = mapreduce(c -> max(c[3], c[4]), max, sc)
            mx1 = max(mx1, CUDA.shfl_xor_sync(0xffffffff, mx1, 1))
            mx1 = max(mx1, CUDA.shfl_xor_sync(0xffffffff, mx1, 2))
            mx2 = max(mx2, CUDA.shfl_xor_sync(0xffffffff, mx2, 1))
            mx2 = max(mx2, CUDA.shfl_xor_sync(0xffffffff, mx2, 2))
            n1, n2 = max(m1, mx1), max(m2, mx2)
            a1 = n1 == -Inf32 ? 1.0f0 : exp(m1 - n1)
            a2 = n2 == -Inf32 ? 1.0f0 : exp(m2 - n2)
            m1, m2 = n1, n2
            pw = map(c -> (exp(c[1] - n1), exp(c[2] - n1), exp(c[3] - n2), exp(c[4] - n2)), sc)
            z1 = Base.afoldl((z, c) -> z + c[1] + c[2], z1 * a1, pw...)
            z2 = Base.afoldl((z, c) -> z + c[3] + c[4], z2 * a2, pw...)
            # The weights of slice `S` (window `(S - 1) ÷ 2`, slice `(S - 1) % 2`) from its two score tiles.
            pf = ntuple(Val(4)) do S
                c0, c1 = pw[2S - 1], pw[2S]
                parts8((c0[1], c0[2], c0[3], c0[4], c1[1], c1[2], c1[3], c1[4]), Val(P))
            end
            o = let o = o
                ntuple(Val(HD ÷ 8)) do nd
                    acc = o[nd]
                    acc = (acc[1] * a1, acc[2] * a1, acc[3] * a2, acc[4] * a2)
                    vo = 8(nd - 1) * TCA_VSTRIDE
                    v0, v1 = lds8(vl, vo), lds8(vl, vo + 32)
                    acc = tca_pv(pf[1], v0[1], v0[2], acc)
                    acc = tca_pv(pf[2], v0[3], v0[4], acc)
                    acc = tca_pv(pf[3], v1[1], v1[2], acc)
                    tca_pv(pf[4], v1[3], v1[4], acc)
                end
            end
        end
        CUDA.sync_threads()
    end
    if active
        z1 += CUDA.shfl_xor_sync(0xffffffff, z1, 1)
        z1 += CUDA.shfl_xor_sync(0xffffffff, z1, 2)
        z2 += CUDA.shfl_xor_sync(0xffffffff, z2, 1)
        z2 += CUDA.shfl_xor_sync(0xffffffff, z2, 2)
        nq = HD * G * NKV
        let o = o, z1 = z1, z2 = z2
            ntuple(Val(HD ÷ 8)) do nd
                d = h * HD + 8(nd - 1) + 2tq + 1
                c = o[nd]
                if tw0 + g < T
                    att[(tw0 + g) * nq + d] = c[1] / z1
                    att[(tw0 + g) * nq + d + 1] = c[2] / z1
                end
                if tw0 + g + 8 < T
                    att[(tw0 + g + 8) * nq + d] = c[3] / z2
                    att[(tw0 + g + 8) * nq + d + 1] = c[4] / z2
                end
                nothing
            end
        end
    end
    return nothing
end

# Warps per block: the `G` query heads of a key/value head times `tca_groups(G)` groups of 16 tokens, about 6 in all.
tca_groups(G) = max(1, 6 ÷ G)

function AnviLLM.tensor_chunk_attention(::CUDABackend, kcache, vcache, window, hd, nh, nkv, parts)
    iszero(window) && hd in (64, 128) && nkv > 0 && iszero(nh % nkv) || return false
    G = nh ÷ nkv
    32 * G * tca_groups(G) <= 1024 || return false
    return parts in (1, 2) && tca_cache(kcache, parts) && tca_cache(vcache, parts)
end
# Float16 caches at one or two parts; block-format caches at one part (their values enter the multiplies as one
# Float16 part each).
tca_cache(c, parts) = c isa AnviLLM.DenseVec{Float16} || parts == 1 && c isa AnviLLM.BlockRows{<:AnviLLM.KVBlockFormat, <:AnviLLM.DenseVec{UInt8}}

AnviLLM.tensor_chunk_overflow(::CUDABackend) = true

function AnviLLM.tensor_chunk_attention!(out::AnviLLM.DenseVec{Float32}, y::AnviLLM.DenseVec{Float32}, R, qo, kcache, vcache, p0, hd, nh, nkv, parts, backend::CUDABackend; overflow)
    AnviLLM.tensor_chunk_attention(backend, kcache, vcache, 0, hd, nh, nkv, parts) ||
        throw(ArgumentError(lazy"tensor_chunk_attention! takes window 0, hd 64 or 128, nkv > 0 key/value heads that divide the nh query heads into groups of at most 32 (one warp per query head of a block of at most 1024 threads), and Float16 caches at parts 1 or 2 or block-format caches at parts 1; got hd $hd, nh $nh, nkv $nkv, parts $parts, caches $(typeof(kcache)) and $(typeof(vcache))"))
    T, rem = divrem(length(out), hd * nh)
    iszero(rem) || throw(DimensionMismatch(lazy"out has $(length(out)) values, not a whole number of tokens of hd * nh = $(hd * nh)"))
    length(y) >= (T - 1) * R + qo + hd * nh || throw(DimensionMismatch(lazy"y has $(length(y)) values, too few for $T tokens of R = $R"))
    n = AnviLLM.cache_length(kcache)
    ns, crem = divrem(n, hd * nkv)
    AnviLLM.cache_length(vcache) == n && ns > 0 && iszero(crem) || throw(DimensionMismatch(lazy"caches must be equal positive multiples of hd * nkv = $(hd * nkv)"))
    n <= typemax(Int32) || throw(ArgumentError(lazy"caches of $n values are past the kernel's 32-bit indices"))
    p0 >= 0 || throw(ArgumentError(lazy"p0 = $p0 is negative"))
    p0 + T <= ns || throw(ArgumentError(lazy"a cache of $ns slots cannot hold the $(p0 + T) positions $T tokens from $p0 attend"))
    iszero(R % 8) && iszero(qo % 8) && iszero(UInt(pointer(y)) % 16) ||
        throw(ArgumentError(lazy"the queries are read 8 at a time: R = $R and qo = $qo must be multiples of 8 and y must start on a 16-byte boundary"))
    all(c -> iszero(UInt(pointer(AnviLLM.cache_data(c))) % 16), (kcache, vcache)) ||
        throw(ArgumentError("the caches must start on 16-byte boundaries"))
    overflow isa AnviLLM.DenseVec{UInt32} && length(overflow) >= 1 ||
        throw(ArgumentError(lazy"overflow must be a vector of at least one UInt32, got $(typeof(overflow))"))
    CUDA.is_capturing() && throw(ArgumentError(lazy"tensor_chunk_attention! of $T tokens is launched directly; a recording cannot hold its host positions"))
    iszero(T) && return out
    G = nh ÷ nkv
    NTG = tca_groups(G)
    CUDA.@cuda always_inline = true threads = 32G * NTG blocks = (nkv, cld(T, 16NTG)) tca_kernel!(
        out, y, AnviLLM.cache_data(kcache), AnviLLM.cache_data(vcache), AnviLLM.cache_block_format(kcache), AnviLLM.cache_block_format(vcache),
        overflow, Int(R), Int(qo), Int(p0), T, ns, Val(Int(hd)), Val(Int(nkv)), Val(G), Val(NTG), Val(Int(parts)),
    )
    return out
end
end
