# Q4_0 integer-dot matvec that packs the Float32 activations itself: each workgroup first
# quantizes x into local memory (int8 quants, Float32 scale and Int32 sum per 32-value
# block, eight work-items per block, as `pack_q8!` does), then computes its eight rows with
# `sudot4` reading x from local memory. No separate packing launch. One slot, xstride 0.
#
# Compared, cold, with the float path and with `pack_q8!` + the int8 matvec, on single
# weights and on row-wise concatenations of weights that share an input (q/k/v, gate/up).
#
#   julia --startup-file=no --project=bench bench/remeasure/q4_0_intdot_lds.jl <actdir>
include(joinpath(@__DIR__, "launch_levers.jl"))

const LDS_WG = 256
const LDS_LPHYS = 32

@kernel function mv_q40_lds!(y, w, x, ::Val{K}, ::Val{M}, ::Val{NREPS}, backend) where {K, M, NREPS}
    NSB = K ÷ 32
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    tid = li - 1
    xs = @localmem Int32 (K ÷ 4,)
    xd = @localmem Float32 (K ÷ 32,)
    xsum = @localmem Int32 (K ÷ 32,)
    red = @localmem Float32 (LDS_WG,)

    # Pack: pass p covers 4-value groups p*WG .. p*WG+WG-1; a block's eight groups are in
    # one pass because WG is a multiple of 8.
    for p in 0:(cld(K ÷ 4, LDS_WG) - 1)
        t = p * LDS_WG + tid
        b, sub = divrem(t, 8)
        lb = tid - sub
        active = t < K ÷ 4
        v = active ? (x[4t + 1], x[4t + 2], x[4t + 3], x[4t + 4]) : (0.0f0, 0.0f0, 0.0f0, 0.0f0)
        red[li] = max(abs(v[1]), abs(v[2]), abs(v[3]), abs(v[4]))
        @synchronize
        amax = red[lb + 1]
        for j in 2:8
            amax = max(amax, red[lb + j])
        end
        d = amax / 127
        inv = iszero(d) ? 0.0f0 : 1 / d
        q = map(a -> unsafe_trunc(Int8, round(a * inv, RoundNearestTiesAway)), v)
        @synchronize
        red[li] = reinterpret(Float32, Int32(q[1]) + Int32(q[2]) + Int32(q[3]) + Int32(q[4]))
        @synchronize
        if active
            xs[t + 1] = reinterpret(Int32, UInt32(q[1] % UInt8) | (UInt32(q[2] % UInt8) << 8) | (UInt32(q[3] % UInt8) << 16) | (UInt32(q[4] % UInt8) << 24))
            if iszero(sub)
                sm = Int32(0)
                for j in 1:8
                    sm += reinterpret(Int32, red[lb + j])
                end
                xd[b + 1] = d
                xsum[b + 1] = sm
            end
        end
        @synchronize
    end

    rloc, plane = divrem(tid, LDS_LPHYS)
    r = (gi - 1) * (LDS_WG ÷ LDS_LPHYS) + rloc
    bp = reinterpret(LLVMPtr{UInt8, 1}, pointer(w))
    acc = 0.0f0
    if r < M
        for rep in 0:(NREPS - 1)
            b = plane + rep * LDS_LPHYS
            if b < NSB
                base = (r * NSB + b) * 18
                dw = Float32(reinterpret(Float16, UInt16(w[base + 1]) | (UInt16(w[base + 2]) << 8)))
                qw = ntuple(i -> unsafe_load(reinterpret(LLVMPtr{UInt32, 1}, bp + (base + 2 + 4 * (i - 1))), 1, Val(2)), Val(4))
                s = Int32(0)
                Base.Cartesian.@nexprs 4 k -> begin
                    s = sudot4((qw[k] & 0x0f0f0f0f) % Int32, xs[8b + k], s)
                    s = sudot4(((qw[k] >> 4) & 0x0f0f0f0f) % Int32, xs[8b + 4 + k], s)
                end
                acc = muladd(dw * xd[b + 1], Float32(s - Int32(8) * xsum[b + 1]), acc)
            end
        end
    end
    acc = AnviLLM.tree_reduce!(red, li, plane, LDS_LPHYS, acc, backend)
    if r < M && iszero(plane)
        y[r + 1] = acc
    end
end

function mv_q40_lds!(y, w, x, K, M)
    length(x) == K && length(y) >= M && sizeof(w) >= M * (K ÷ 32) * 18 || throw(DimensionMismatch("K=$K M=$M: x $(length(x)), y $(length(y)), w $(sizeof(w)) bytes"))
    backend = AMDGPU.ROCBackend()
    gx = AnviLLM.padded_groups(cld(M, LDS_WG ÷ LDS_LPHYS), LDS_WG)
    mv_q40_lds!(backend, LDS_WG)(y, w, x, Val(K), Val(M), Val(cld(K ÷ 32, LDS_LPHYS)), backend; ndrange = gx * LDS_WG)
    return y
end

function lds_case(f, act, names)
    loaded = [load_expert_weights(f, n) for n in names]
    K = loaded[1][3]
    M = sum(l -> l[4], loaded)
    wh = reduce(vcat, [l[1] for l in loaded])
    x = ROCArray(read_bin(joinpath(act, names[1] * ".bin"), Float32)[2][1:K])
    xq = AMDGPU.zeros(Float32, K)
    ids = ROCArray(Int32[0])
    ncopy = cld(256 << 20, sizeof(wh))
    ws = [ROCArray(wh) for _ in 1:ncopy]
    yf, yp, yl = (AMDGPU.zeros(Float32, M) for _ in 1:3)

    matvec_gather!(Q4_0Format(), yf, ws[1], x, ids, K, M, 0)
    pack_q8!(xq, x, K)
    AnviLLM.launch_mv_id!(Q40Int(), yp, ws[1], xq, ids, K, M, 0)
    mv_q40_lds!(yl, ws[1], x, K, M)
    a, b, c = Array(yf), Array(yp), Array(yl)
    rel(u, v) = maximum(abs.(u .- v)) / maximum(abs.(v))
    label = join(replace.(names, r"^blk\.0\." => "", ".weight" => ""), "+")
    println(label, " (K=$K M=$M)  in-kernel vs packed int8: ", rel(c, b), "  vs float: ", round(rel(c, a), sigdigits = 3))

    cases = (
        ("float", i -> matvec_gather!(Q4_0Format(), yf, ws[i], x, ids, K, M, 0)),
        ("pack + int8", i -> (pack_q8!(xq, x, K); AnviLLM.launch_mv_id!(Q40Int(), yp, ws[i], xq, ids, K, M, 0))),
        ("int8, x pre-packed", i -> AnviLLM.launch_mv_id!(Q40Int(), yp, ws[i], xq, ids, K, M, 0)),
        ("int8, packs in-kernel", i -> mv_q40_lds!(yl, ws[i], x, K, M)),
    )
    for (lab, g) in cases
        g(1); AMDGPU.synchronize()
        warm()
        println("  ", rpad(lab, 24), round(timeit(g, ncopy), digits = 2), " us")
    end
    flush(stdout)
    foreach(AMDGPU.unsafe_free!, ws)
    return nothing
end

function lds_main(act)
    println(AMDGPU.device())
    f = read_gguf(joinpath(MODELS, GEMMA))
    for names in (
            ["blk.0.ffn_gate.weight"], ["blk.0.ffn_down.weight"], ["blk.0.attn_q.weight"], ["blk.0.attn_output.weight"],
            ["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"], ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
        )
        lds_case(f, act, names)
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && lds_main(ARGS[1])
