# Two measurements for the Q4_0 matvec on gemma-4-26B, cold weights (protocol of
# `format_cmp.jl`):
#
# 1. Streaming floor: a kernel that only reads a buffer of the same size as each weight
#    (16-byte loads, summed so the loads are kept), to compare the matvecs with what one
#    launch over that many bytes can do on this card, instead of with 640 GB/s.
# 2. Fusion: weights that share an input (q/k/v, gate/up) concatenated row-wise into one
#    Q4_0 matrix, so one launch computes all their outputs; float and int8 (input packed
#    beforehand), against one launch per weight.
#
#   julia --startup-file=no --project=bench bench/remeasure/launch_levers.jl <actdir>
include(joinpath(@__DIR__, "q4_0_intdot_real.jl"))

const V4 = NTuple{4, VecElement{UInt32}}

@kernel function stream_kernel!(out, w, ::Val{NV}, ::Val{PER}) where {NV, PER}
    i = @index(Global, Linear) - 1
    p = reinterpret(LLVMPtr{V4, 1}, pointer(w))
    acc = UInt32(0)
    for k in 0:(PER - 1)
        j = i + k * (NV ÷ PER)
        if j < NV
            v = unsafe_load(p, j + 1, Val(16))
            acc ⊻= v[1].value ⊻ v[2].value ⊻ v[3].value ⊻ v[4].value
        end
    end
    out[i + 1] = acc
end

function stream_floor(nbytes; per = 4, wg = 256)
    nv = nbytes ÷ 16
    ncopy = cld(256 << 20, nbytes)
    ws = [AMDGPU.rand(UInt32, nv * 4) for _ in 1:ncopy]
    nthreads = AnviLLM.padded_groups(cld(cld(nv, per), wg), wg) * wg
    out = AMDGPU.zeros(UInt32, nthreads)
    k = stream_kernel!(AMDGPU.ROCBackend(), wg)
    g = i -> k(out, ws[i], Val(nv), Val(per); ndrange = nthreads)
    g(1); AMDGPU.synchronize()
    warm()
    t = timeit(g, ncopy)
    foreach(AMDGPU.unsafe_free!, ws)
    return t
end

function fusion(f, act, names)
    loaded = [load_expert_weights(f, n) for n in names]
    K = loaded[1][3]
    Ms = [l[4] for l in loaded]
    Mt = sum(Ms)
    x = ROCArray(read_bin(joinpath(act, names[1] * ".bin"), Float32)[2][1:K])
    xq = pack_q8!(AMDGPU.zeros(Float32, K), x, K)
    ids = ROCArray(Int32[0])
    fused_h = reduce(vcat, [l[1] for l in loaded])
    ncopy = cld(256 << 20, sizeof(fused_h))
    wf = [ROCArray(fused_h) for _ in 1:ncopy]
    ws = [[ROCArray(l[1]) for _ in 1:ncopy] for l in loaded]
    yf = AMDGPU.zeros(Float32, Mt)
    ys = [AMDGPU.zeros(Float32, m) for m in Ms]

    # The fused launch must give each weight's own outputs.
    matvec_gather!(Q4_0Format(), yf, wf[1], x, ids, K, Mt, 0)
    foreach(j -> matvec_gather!(Q4_0Format(), ys[j], ws[j][1], x, ids, K, Ms[j], 0), eachindex(Ms))
    Array(yf) == reduce(vcat, Array.(ys)) || error("$names: fused outputs differ from separate ones")

    cases = (
        ("float separate", i -> foreach(j -> matvec_gather!(Q4_0Format(), ys[j], ws[j][i], x, ids, K, Ms[j], 0), eachindex(Ms))),
        ("float fused", i -> matvec_gather!(Q4_0Format(), yf, wf[i], x, ids, K, Mt, 0)),
        ("int8 separate", i -> foreach(j -> AnviLLM.launch_mv_id!(Q40Int(), ys[j], ws[j][i], xq, ids, K, Ms[j], 0), eachindex(Ms))),
        ("int8 fused", i -> AnviLLM.launch_mv_id!(Q40Int(), yf, wf[i], xq, ids, K, Mt, 0)),
    )
    println(join(replace.(names, r"^blk\.0\." => "", ".weight" => ""), "+"), " (K=$K M=$Mt, ", round(sizeof(fused_h) / 2^20, digits = 2), " MiB)")
    for (label, g) in cases
        g(1); AMDGPU.synchronize()
        warm()
        println("  ", rpad(label, 16), round(timeit(g, ncopy), digits = 2), " us")
    end
    println("  ", rpad("stream floor", 16), round(stream_floor(sizeof(fused_h)), digits = 2), " us")
    flush(stdout)
    foreach(AMDGPU.unsafe_free!, wf)
    foreach(w -> foreach(AMDGPU.unsafe_free!, w), ws)
    return nothing
end

function levers_main(act)
    println(AMDGPU.device())
    f = read_gguf(joinpath(MODELS, GEMMA))
    println("streaming floor per weight size (cold):")
    for name in ("blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_output.weight")
        nbytes = sizeof(load_expert_weights(f, name)[1])
        ts = [stream_floor(nbytes; per) for per in (1, 4, 16)]
        println(
            "  ", rpad(name, 28), lpad(round(nbytes / 2^20, digits = 2), 6), " MiB  per-thread loads 1/4/16: ",
            join(round.(ts, digits = 2), " / "), " us  (640 GB/s: ", round(nbytes / 640.0e9 * 1.0e6, digits = 2), ")"
        )
        flush(stdout)
    end
    fusion(f, act, ["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"])
    fusion(f, act, ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"])
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && levers_main(ARGS[1])
