# `mm_pack_kernel!` (one value per thread) against a form that converts `U` consecutive
# values of one sub-group per thread (`U` the smaller of the sub-group's size and 8), which
# are consecutive in `x` as well: time of each (median of 5 after a warm-up) and whether
# they write the same `packed`.
#
#   julia --project=<env with AnviLLM, Metal> bench/remeasure/metal_pack.jl MODEL.gguf T [names...]
using AnviLLM, GGUFForge, Metal, Statistics, Printf
using AnviLLM.KernelAbstractions: @kernel, @index

@kernel function pack_units_kernel!(xp, x, T, fmt, ::Val{K}, ::Val{KT}, ::Val{U}) where {K, KT, U}
    g = @index(Global, Linear) - 1
    tok, iu = divrem(g, KT ÷ U)
    if tok < T
        i0 = iu * U
        p, u = divrem(i0, AnviLLM.mm_kp(1))
        k, valid = AnviLLM.mm_kpos(fmt, u, p, AnviLLM.mm_chunks(fmt, K), AnviLLM.mm_kp(1))
        for e in 0:(U - 1)
            xp[tok * KT + i0 + e + 1] = valid ? Float16(x[tok * K + k + e + 1]) : zero(Float16)
        end
    end
end


# The same with 32-bit index arithmetic (the GPU has no 64-bit integer multiply): pass
# order is chunk-major, so value `i` of a column is in chunk `i ÷ CV` of the row.
@kernel function pack_units32_kernel!(xp, x, T, fmt, ::Val{K}, ::Val{KT}, ::Val{U}) where {K, KT, U}
    g = (@index(Global, Linear) - 1) % Int32
    tok, iu = divrem(g, Int32(KT ÷ U))
    if tok < T
        i0 = iu * Int32(U)
        go, rem = divrem(i0, Int32(AnviLLM.mm_chunk_values(fmt)))
        s, e = divrem(rem, Int32(AnviLLM.mm_group_values(fmt)))
        sb, j = divrem(go, Int32(AnviLLM.chunks_per_block(fmt)))
        k = sb * Int32(AnviLLM.block_elems(fmt)) + AnviLLM.chunk_xoffset(fmt, j) % Int32 + s * Int32(AnviLLM.subgroup_xstride(fmt)) + e
        valid = go < Int32(AnviLLM.mm_chunks(fmt, K))
        base = tok * Int32(K) + k
        obase = tok * Int32(KT) + i0
        for d in Int32(0):Int32(U - 1)
            xp[obase + d + Int32(1)] = valid ? Float16(x[base + d + Int32(1)]) : zero(Float16)
        end
    end
end
path = ARGS[1]
T = parse(Int, ARGS[2])
names = length(ARGS) > 2 ? ARGS[3:end] : ["blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_qkv.weight"]
f = read_gguf(path)
function timed(g)
    g(); Metal.synchronize()
    return median(
        map(1:5) do _
            t0 = time_ns(); g(); Metal.synchronize(); (time_ns() - t0) / 1.0e3
        end
    )
end
for name in names
    wq = AnviLLM.QWeight(f, name, MtlArray)
    K, fmt = wq.K, wq.fmt
    x = MtlArray(Float32.(sin.(1:(K * T)) .* 0.5))
    KT = AnviLLM.mm_packed_length(fmt, K, 1)
    a = Metal.zeros(Float16, T * KT)
    b = Metal.fill(Float16(7), T * KT)
    c = Metal.fill(Float16(7), T * KT)
    U = min(AnviLLM.mm_group_values(fmt), 8)
    old!() = AnviLLM.mm_pack_kernel!(MetalBackend(), 256)(a, x, nothing, nothing, T, fmt, Val(K), Val(KT), Val(1); ndrange = T * KT)
    new!() = pack_units_kernel!(MetalBackend(), 256)(b, x, T, fmt, Val(K), Val(KT), Val(U); ndrange = T * KT ÷ U)
    new32!() = pack_units32_kernel!(MetalBackend(), 256)(c, x, Int32(T), fmt, Val(K), Val(KT), Val(U); ndrange = T * KT ÷ U)
    t1, t2, t3 = timed(old!), timed(new!), timed(new32!)
    @printf("%-24s K=%5d T=%4d U=%d: mm_pack_kernel! %6.0f µs, %d per thread %6.0f µs, with Int32 %6.0f µs, same: %s %s\n", name, K, T, U, t1, U, t2, t3, Array(a) == Array(b), Array(a) == Array(c))
end
