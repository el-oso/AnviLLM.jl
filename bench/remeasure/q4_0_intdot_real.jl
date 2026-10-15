# The Q4_0 integer-dot prototype (`q4_0_intdot_proto.jl`) on real activations: the inputs
# llama.cpp feeds each of gemma-4-26B's weights for one prompt (`dump_matmul_inputs.cpp`,
# `activation_prompt.txt`).
#
# Accuracy: for every Q4_0 weight and NTOK tokens spread over the prompt, the float path
# and the int8 path (activations packed on the GPU by `pack_q8!`) against the Float64
# product of ggml's own dequantization of the weights with the same activations. Errors
# per output vector: ‖y − ref‖₂ / ‖ref‖₂ and max|y − ref| / max|ref|.
#
# Time: on blk.0's Q4_0 shapes, per launch, cold weights (protocol of `format_cmp.jl`):
# the float matvec; the int8 matvec on an already packed input; the packing alone; and
# packing followed by the int8 matvec. Then the weights that share an input (q/k/v,
# gate/up), timed together with one packing per group (`timing_group`).
#
#   ./dump_matmul_inputs <gemma-4-26B gguf> bench/remeasure/activation_prompt.txt <actdir>
#   julia --startup-file=no --project=bench bench/remeasure/q4_0_intdot_real.jl <actdir>
include(joinpath(@__DIR__, "q4_0_intdot_proto.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "ggml_ref.jl"))
using Printf

const NTOK = 32      # tokens per dense weight
const NTOK_EXP = 8   # tokens per expert weight: each slot dequantizes a whole expert

function read_bin(path, T)
    return open(path) do io
        ne = [read(io, Int64) for _ in 1:4]
        return ne, read!(io, Vector{T}(undef, prod(ne)))
    end
end

# Columns are rows of the weight: K × M, Float64.
function dequant(raw, dt, e, K, M)
    rowbytes = (K ÷ 32) * 18
    return Float64.(reshape(ggml_row(raw, dt, e * M * rowbytes, K * M, M * rowbytes), K, M))
end

relerrs(y, ref) = (sqrt(sum(abs2, y .- ref) / sum(abs2, ref)), maximum(abs.(y .- ref)) / maximum(abs.(ref)))

function check_pack(x, K)
    xq = AMDGPU.zeros(Float32, K)
    pack_q8!(xq, ROCArray(x), K)
    # Bitwise: the packed Int32 sums of negative blocks are NaN patterns as Float32.
    reinterpret(UInt32, Array(xq)) == reinterpret(UInt32, pack_q8(x)) || error("GPU packing differs from pack_q8")
    return nothing
end

function accuracy(f, act)
    stats = Dict{String, Vector{NTuple{4, Float64}}}()
    worst = Dict{String, Tuple{Float64, String}}()
    checked = false
    for name in GGUFForge.tensor_names(f)
        GGUFForge.tensor_meta(f, name).dtype === :Q4_0 || continue
        path = joinpath(act, name * ".bin")
        isfile(path) || error("no activations for $name")
        wh, dt, K, M = load_expert_weights(f, name)
        raw = GGUFForge.raw_tensor_bytes(f, name)
        ne, X = read_bin(path, Float32)
        ne[1] == K || error("$name: activation length $(ne[1]) ≠ K = $K")
        isexp = isfile(joinpath(act, name * ".ids.bin"))
        nx = isexp ? ne[2] : 1                      # input vectors per token
        T = isexp ? ne[3] : ne[2]
        X = reshape(X, K, nx, T)
        ids = isexp ? reshape(read_bin(joinpath(act, name * ".ids.bin"), Int32)[2], :, T) : zeros(Int32, 1, T)
        nex = n_experts(Q4_0Format(), wh, K, M)
        all(in(0:(nex - 1)), ids) || error("$name: expert ids outside 0:$(nex - 1)")
        if !checked
            check_pack(X[:, 1, 1], K)
            checked = true
        end
        w = ROCArray(wh)
        nu = size(ids, 1)
        xstride = nx == 1 ? 0 : K
        Wd = isexp ? nothing : dequant(raw, dt, 0, K, M)
        y = AMDGPU.zeros(Float32, M * nu)
        yq = AMDGPU.zeros(Float32, M * nu)
        xq = AMDGPU.zeros(Float32, nx * K)
        kind = replace(name, r"^blk\.\d+\." => "", ".weight" => "")
        println(stderr, "checking ", name); flush(stderr)
        for t in unique(round.(Int, range(1, T, length = isexp ? NTOK_EXP : NTOK)))
            xt = vec(X[:, :, t])
            idt = ROCArray(ids[:, t])
            xg = ROCArray(xt)
            matvec_gather!(Q4_0Format(), y, w, xg, idt, K, M, xstride)
            pack_q8!(xq, xg, K)
            AnviLLM.launch_mv_id!(Q40Int(), yq, w, xq, idt, K, M, xstride)
            yh, yqh = Float64.(Array(y)), Float64.(Array(yq))
            (all(isfinite, yh) && all(isfinite, yqh)) || error("$name token $t: non-finite output")
            for i in 1:nu
                We = isexp ? dequant(raw, dt, ids[i, t], K, M) : Wd
                ref = We' * Float64.(xt[(i - 1) * (xstride ÷ K) * K .+ (1:K)])
                seg = ((i - 1) * M + 1):(i * M)
                ef, efm = relerrs(yh[seg], ref)
                eq, eqm = relerrs(yqh[seg], ref)
                push!(get!(stats, kind, NTuple{4, Float64}[]), (ef, efm, eq, eqm))
                eq > get(worst, kind, (0.0, ""))[1] && (worst[kind] = (eq, "$name token $t slot $i"))
            end
        end
        AMDGPU.unsafe_free!(w)
    end
    @printf("%-16s %6s  %22s  %22s  %10s\n", "weight", "vecs", "float rel L2 med/max", "int8 rel L2 med/max", "int8 relmax")
    for kind in sort(collect(keys(stats)))
        s = stats[kind]
        c(j) = getindex.(s, j)
        @printf(
            "%-16s %6d  %10.2e %10.2e  %10.2e %10.2e  %10.2e\n", kind, length(s),
            median(c(1)), maximum(c(1)), median(c(3)), maximum(c(3)), maximum(c(4))
        )
    end
    println("worst int8 rel L2 per weight kind:")
    for kind in sort(collect(keys(worst)))
        println("  ", kind, ": ", round(worst[kind][1], sigdigits = 3), " (", worst[kind][2], ")")
    end
    return nothing
end

function timing(f, act, name)
    wh, dt, K, M = load_expert_weights(f, name)
    ne, X = read_bin(joinpath(act, name * ".bin"), Float32)
    nex = n_experts(Q4_0Format(), wh, K, M)
    nx = nex == 1 ? 1 : ne[2]
    nu = nex == 1 ? 1 : NU
    xstride = nx == 1 ? 0 : K
    nx in (1, nu) || error("$name: $nx input vectors per token, $nu slots")
    x = ROCArray(X[1:(nx * K)])
    xq = AMDGPU.zeros(Float32, nx * K)
    pack_q8!(xq, x, K)
    y = AMDGPU.zeros(Float32, M * nu)
    if nex == 1
        ws = [ROCArray(wh) for _ in 1:cld(256 << 20, sizeof(wh))]
        sets = [ROCArray(Int32[0])]
        wof = i -> ws[i]
        idf = _ -> sets[1]
        ncold = length(ws)
    else
        w = ROCArray(wh)
        perm = randperm(MersenneTwister(7), nex) .- 1
        sets = [ROCArray(Int32.(perm[(nu * s + 1):(nu * s + nu)])) for s in 0:(nex ÷ nu - 1)]
        wof = _ -> w
        idf = i -> sets[i]
        ncold = length(sets)
    end
    cases = (
        ("float", i -> matvec_gather!(Q4_0Format(), y, wof(i), x, idf(i), K, M, xstride)),
        ("int8 matvec", i -> AnviLLM.launch_mv_id!(Q40Int(), y, wof(i), xq, idf(i), K, M, xstride)),
        ("pack", _ -> pack_q8!(xq, x, K)),
        ("pack + int8", i -> (pack_q8!(xq, x, K); AnviLLM.launch_mv_id!(Q40Int(), y, wof(i), xq, idf(i), K, M, xstride))),
    )
    print(rpad("$name (K=$K M=$M nu=$nu)", 46))
    for (label, g) in cases
        g(1); AMDGPU.synchronize()
        warm()
        print("  ", label, " ", round(timeit(g, ncold), digits = 2))
    end
    println(" us (cold)")
    flush(stdout)
    return nothing
end

# Weights that read the same input vector, timed together as llama.cpp's Vulkan backend
# runs them: the float path launches one matvec per weight; the int8 path packs the input
# once and launches one int8 matvec per weight. Cold weights, dense only.
function timing_group(f, act, names)
    loaded = [load_expert_weights(f, n) for n in names]
    K = loaded[1][3]
    all(l -> l[3] == K && l[2] === :Q4_0, loaded) || error("$names: not all Q4_0 with K = $K")
    X1 = read_bin(joinpath(act, names[1] * ".bin"), Float32)[2]
    all(n -> read_bin(joinpath(act, n * ".bin"), Float32)[2] == X1, names) || error("$names do not share an input")
    x = ROCArray(X1[1:K])
    xq = AMDGPU.zeros(Float32, K)
    ids = ROCArray(Int32[0])
    ncopy = minimum(l -> cld(256 << 20, sizeof(l[1])), loaded)
    ws = [[ROCArray(l[1]) for _ in 1:ncopy] for l in loaded]
    ys = [AMDGPU.zeros(Float32, l[4]) for l in loaded]
    fl = i -> foreach(j -> matvec_gather!(Q4_0Format(), ys[j], ws[j][i], x, ids, K, loaded[j][4], 0), eachindex(loaded))
    iq = i -> (pack_q8!(xq, x, K); foreach(j -> AnviLLM.launch_mv_id!(Q40Int(), ys[j], ws[j][i], xq, ids, K, loaded[j][4], 0), eachindex(loaded)))
    print(rpad(join(replace.(names, r"^blk\.0\." => "", ".weight" => ""), "+"), 32))
    for (label, g) in (("float", fl), ("pack once + int8", iq))
        g(1); AMDGPU.synchronize()
        warm()
        print("  ", label, " ", round(timeit(g, ncopy), digits = 2))
    end
    println(" us per group (cold)")
    flush(stdout)
    foreach(w -> foreach(AMDGPU.unsafe_free!, w), ws)
    return nothing
end

function real_main(act)
    println(AMDGPU.device())
    f = read_gguf(joinpath(MODELS, GEMMA))
    accuracy(f, act)
    for name in (
            "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.attn_q.weight",
            "blk.0.attn_k.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.weight",
        )
        GGUFForge.tensor_meta(f, name).dtype === :Q4_0 && timing(f, act, name)
    end
    timing_group(f, act, ["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"])
    timing_group(f, act, ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"])
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && real_main(ARGS[1])
