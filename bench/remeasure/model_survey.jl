# Every weight tensor of a GGUF model through AnviLLM: for each tensor with two or more
# dimensions, whether AnviLLM has a kernel for its ggml type and shape; for every tensor it
# has one for, a matvec on the GPU checked against ggml's own C dequantization of the same
# rows (`test/ggml_ref.jl`), up to 8 expert slots; and for each distinct
# (type, K, M, experts) shape, a cold and hot per-launch time against the DRAM streaming
# floor (weight bytes per launch at 640 GB/s). cold = expert tensors rotate through disjoint
# 8-expert sets, dense tensors through copies of the buffer totalling at least 256 MB;
# hot = one set / one buffer. 1 s of GPU warm-up before each timed block, 3 reps x 1000
# launches, median.
#
#   julia --startup-file=no --project=bench bench/remeasure/model_survey.jl <model.gguf>...
using AMDGPU, AnviLLM, GGUFForge, Random, Statistics, Printf
include(joinpath(@__DIR__, "..", "..", "test", "ggml_ref.jl"))

const NU = 8
const NREP = 3
const NLAUNCH = 1000
const BW = 640.0e9
const TOL = 1.0e-5

function warm(sec = 1)
    a = AMDGPU.rand(Float32, 1 << 26)
    b = similar(a)
    t0 = time()
    while time() - t0 < sec
        b .= a .* 2.0f0 .+ 1.0f0
        AMDGPU.synchronize()
    end
    return
end

# A device trap sets one exception flag shared by every kernel, which AMDGPU.jl reports at the
# next launch, whatever that launch is; checking it after each step names the step that
# trapped instead.
function checkpoint(label)
    AMDGPU.synchronize()
    dev = AMDGPU.device()
    AMDGPU.has_exception(dev) && error("GPU exception during $label: ", AMDGPU.get_exception_info_string(dev))
    return nothing
end

function timeit(f, n)
    ts = Float64[]
    for _ in 1:NREP
        t = AMDGPU.@elapsed for i in 1:NLAUNCH
            f(mod1(i, n))
        end
        push!(ts, t / NLAUNCH)
    end
    return median(ts) * 1.0e6
end

# (status, detail): :nokernel, :shape, or :ok with the relative error against ggml.
function check(f, name, rng)
    m = GGUFForge.tensor_meta(f, name)
    fmt = quant_format(m.dtype)
    isnothing(fmt) && return (:nokernel, "")
    K, M = m.dims[end], m.dims[end - 1]
    iszero(K % block_elems(fmt)) || return (:shape, "K = $K")
    wh, dt, _, _ = load_expert_weights(f, name)
    ne = n_experts(fmt, wh, K, M)
    nu = min(NU, ne)
    idsh = Int32.(sort(randperm(rng, ne)[1:nu]) .- 1)
    x = randn(rng, Float32, K)
    y = AMDGPU.zeros(Float32, M * nu)
    matvec_gather!(fmt, y, ROCArray(wh), ROCArray(x), ROCArray(idsh), K, M, 0)
    checkpoint("check of $name")
    yh = Array(y)
    rowbytes = (K ÷ block_elems(fmt)) * block_bytes(fmt)
    raw = GGUFForge.raw_tensor_bytes(f, name)
    rows = [(i, e, r) for (i, e) in enumerate(idsh) for r in unique((0, M ÷ 2, M - 1))]
    ref = [ggml_row_dot(raw, dt, Int(e) * M + r, K, rowbytes, x) for (_, e, r) in rows]
    got = [Float64(yh[(i - 1) * M + r + 1]) for (i, _, r) in rows]
    err = maximum(abs.(got .- ref)) / maximum(abs.(ref))
    return (:ok, err, (dt, K, M, ne))
end

function time_shape(f, name, rng)
    wh, dt, K, M = load_expert_weights(f, name)
    fmt = quant_format(dt)
    ne = n_experts(fmt, wh, K, M)
    nu = min(NU, ne)
    bytes = nu * M * (K ÷ block_elems(fmt)) * block_bytes(fmt)
    x = ROCArray(randn(rng, Float32, K))
    y = AMDGPU.zeros(Float32, M * nu)
    if ne == 1
        ws = [ROCArray(wh) for _ in 1:cld(256 << 20, sizeof(wh))]
        ids = ROCArray(Int32[0])
        cold = i -> matvec_gather!(fmt, y, ws[i], x, ids, K, M, 0)
        ncold = length(ws)
    else
        w = ROCArray(wh)
        perm = randperm(rng, ne) .- 1
        sets = [ROCArray(Int32.(perm[(nu * s + 1):(nu * s + nu)])) for s in 0:(ne ÷ nu - 1)]
        cold = i -> matvec_gather!(fmt, y, w, x, sets[i], K, M, 0)
        ncold = length(sets)
    end
    hot = _ -> cold(1)
    cold(1)
    checkpoint("first launch of $name")
    warm()
    checkpoint("warm-up before $name")
    tc = timeit(cold, ncold)
    checkpoint("cold timing of $name")
    warm()
    checkpoint("warm-up before hot $name")
    th = timeit(hot, 1)
    checkpoint("hot timing of $name")
    return tc, th, bytes / BW * 1.0e6
end

function survey(path)
    println("\n#### ", basename(path))
    f = read_gguf(path)
    rng = MersenneTwister(1)
    counts = Dict{Symbol, Int}()
    unsupported = Dict{String, Int}()
    worst = 0.0
    shapes = Dict{Any, String}()
    for name in GGUFForge.tensor_names(f)
        length(GGUFForge.tensor_meta(f, name).dims) >= 2 || continue
        res = check(f, name, rng)
        st = res[1]
        counts[st] = get(counts, st, 0) + 1
        if st === :ok
            worst = max(worst, res[2])
            res[2] > TOL && println("  ERROR above tolerance: $name  rel err $(res[2])")
            get!(shapes, res[3], name)
        else
            dtype = GGUFForge.tensor_meta(f, name).dtype
            key = st === :nokernel ? "no kernel for $dtype" : "shape $(res[2]) ($dtype)"
            unsupported[key] = get(unsupported, key, 0) + 1
        end
        AMDGPU.synchronize()
        GC.gc(false)
    end
    total = sum(values(counts))
    nok = get(counts, :ok, 0)
    @printf("  tensors: %d; run and checked: %d (max rel err vs ggml %.2e); not run: %d\n", total, nok, worst, total - nok)
    for (k, n) in sort(collect(unsupported); by = last, rev = true)
        println("    not run: $n × $k")
    end
    println("  timing per distinct shape (µs per launch; 8 slots for expert tensors):")
    @printf("    %-7s %6s %7s %4s  %8s %8s %8s %6s  %s\n", "type", "K", "M", "ne", "cold", "hot", "floor", "eff", "example tensor")
    for (key, name) in sort(collect(shapes); by = x -> (String(x[1][1]), x[1][2], x[1][3]))
        dt, K, M, ne = key
        tc, th, fl = time_shape(f, name, rng)
        @printf("    %-7s %6d %7d %4d  %8.2f %8.2f %8.2f %5.0f%%  %s\n", dt, K, M, ne, tc, th, fl, 100 * fl / tc, name)
        flush(stdout)
        GC.gc()
    end
    return nothing
end

function main(paths)
    println(AMDGPU.device(), "  tolerance vs ggml: $TOL (max |gpu - ggml| / max |ggml| over checked rows)")
    for p in paths
        survey(p)
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
