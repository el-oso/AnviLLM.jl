# How far the loop constants of a dory2 file at one loop count are from those at another: loop 1 of k = 1 against
# loop 1 of k = LOOPS (default 4), and the output layers' constants of k = 1 against those of k = LOOPS. A k = 1 pass
# and loop 1 of a k = LOOPS pass run the same weights; they compute the same values only where these constants are equal.
#
#   julia +1.13 --project=ENV bench/dory2/loop_distance.jl MODEL.gguf
#
# SPEED_DEVICE is cuda (the default), amdgpu or cpu: the device `loop_constants` forms its products on. Only host
# arrays are compared.
#
# Per constant, the relative L2 distance ‖a − b‖ / ‖b‖ of the vector the layer applies (`scale` = 1 + gamma, `gate` =
# 1 + gate, `shift`, `agate`, the exit gate), and for `scale` and `gate` also that of the part the condition sets
# (the vector less 1). The last line gives the Float32 rounding bound of a product of `ncond` terms, the size a
# difference would have if the two conditions were equal up to rounding.
using AnviLLM, GGUFForge, LinearAlgebra, Printf, Statistics

const DEVICE = get(ENV, "SPEED_DEVICE", "cuda")
if DEVICE == "cuda"
    using CUDA
    const DevArray = CuArray
elseif DEVICE == "amdgpu"
    using AMDGPU
    const DevArray = ROCArray
elseif DEVICE == "cpu"
    const DevArray = Array
else
    error("SPEED_DEVICE is $(repr(DEVICE)), not \"cuda\", \"amdgpu\" or \"cpu\"")
end

length(ARGS) == 1 || error("usage: loop_distance.jl MODEL.gguf")
const K = let s = get(ENV, "LOOPS", "4"), k = tryparse(Int, s)
    !isnothing(k) && k > 1 || error("LOOPS is $(repr(s)), not a loop count above 1")
    k
end

f = read_gguf(ARGS[1])
p = AnviLLM.dory2_params(f.metadata)
c = AnviLLM.loop_constants(f, p, K, DevArray)

rel(a, b) = norm(Float64.(a) .- Float64.(b)) / norm(Float64.(b))
rec = p.ninput:(p.ninput + p.nrec - 1)
out = (p.ninput + p.nrec):(p.ninput + p.nrec + p.nout - 1)

# The distances of one constant over `blocks`, between loop `ia` of `ka` and loop `ib` of `kb`; `offset` is what the
# recipe adds to the head's output.
function block_distances(name, v, blocks, (ka, ia), (kb, ib), offset)
    d = [rel(v[ka][ia][q], v[kb][ib][q]) for q in blocks]
    @printf("  %-22s min %.3e  median %.3e  max %.3e", name, minimum(d), median(d), maximum(d))
    if !iszero(offset)
        e = [rel(v[ka][ia][q] .- offset, v[kb][ib][q] .- offset) for q in blocks]
        @printf("   less %g: min %.3e  median %.3e  max %.3e", offset, minimum(e), median(e), maximum(e))
    end
    println()
    return d
end

function compare(title, blocks, a, b)
    println(title, " (", length(blocks), " blocks)")
    block_distances("scale = 1 + gamma", c.scale, blocks, a, b, 1.0f0)
    block_distances("shift", c.shift, blocks, a, b, 0.0f0)
    block_distances("gate = 1 + gate", c.gate, blocks, a, b, 1.0f0)
    isnothing(c.agate) || block_distances("adapter gate", c.agate, blocks, a, b, 0.0f0)
    return nothing
end

println(basename(ARGS[1]), ": ", p.ninput, " input, ", p.nrec, " recurrent, ", p.nout, " output blocks; ncond ", p.ncond, "; max_loops ", p.max_loops)
@printf("condition of loop 1: k = 1 against k = %d: %.3e\n", K, rel(c.cond[1][1], c.cond[K][1]))
compare("recurrent blocks, loop 1 of k = 1 against loop 1 of k = $K", rec, (1, 1), (K, 1))
@printf("  %-22s %.3e\n", "exit gate", rel(c.exit_gate[1][1], c.exit_gate[K][1]))
@printf("condition of the last loop: k = 1 against k = %d: %.3e\n", K, rel(c.cond[1][1], c.cond[K][K]))
compare("output blocks, k = 1 against k = $K", out, (1, 1), (K, K))
# For scale: the distances between loops of one count, which the model is trained to tell apart.
compare("recurrent blocks, loop 1 against loop 2 of k = $K", rec, (K, 1), (K, 2))
u = 2.0^-24
@printf("Float32 rounding bound of a product of ncond = %d terms: %.3e\n", p.ncond, p.ncond * u / (1 - p.ncond * u))
