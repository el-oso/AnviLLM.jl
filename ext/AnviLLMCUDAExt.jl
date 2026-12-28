# CUDA extension (NVIDIA GPUs): the device memory the driver has left to allocate, the
# release of what CUDA.jl's memory pool keeps for reuse, the workgroup memory limit, the
# compiler options of the package's kernels, recorded steps (CUDA graphs), product schedules,
# and the tile product of a chunk's columns on the tensor cores (`packed_matmul!`).
#
# The other backend hooks keep their generic fallbacks, so the generic KernelAbstractions
# kernels run as they are. `mma_tile` is not provided: no mapping of its 16 × 16 tile onto
# NVIDIA's matrix instructions is written here, so attention and the expert products take their
# paths without matrix instructions. `has_grid_sync` stays false, and there is no expert offload
# (`host_alloc` and the copies and captures of src/offload.jl).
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
# all of them. One launch per token costs dory2 6.3 ms of a 64-position chunk's 29 ms on an RTX 4070. Its grid has a
# workgroup per key/value head and 64 positions, too few to fill the device at prompt lengths of hundreds, so a
# workgroup takes 2 tokens rather than as many as its queries fit (10 for dory2: a 512-token prompt in 209 ms at
# k = 1; 1 to 3 tokens: 195.6 to 196.6 ms).
AnviLLM.batched_attention(::CUDABackend) = true
AnviLLM.attention_tokens_cap(::CUDABackend) = 2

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
# A block of 33 to 64 tokens takes 4 warps of 16 tokens (NB = 2), not 2 of 32: dory2's 512-token prompt in chunks of 64
# takes 191.0 ms with 4 warps against 209.5 with 2 and 195.5 with 8 (k = 1, RTX 4070).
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

end
