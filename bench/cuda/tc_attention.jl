# The tensor-core chunk attention (`tensor_chunk_attention!`) alone, at dory2's attention shape (hd 128, 24 query
# heads, 8 key/value heads) over caches of 2048 positions: Float16 at parts 1 and 2, then Q8_0 and Q4_0 at parts 1
# (with the overflow flag): the kernel's registers, local and shared memory and resident blocks per multiprocessor,
# then the time of a chunk of 512 tokens at p0 = 0, 512, 1024 and 1536 (warm, median of 5 launches) and the time of
# dory2's 6 attention layers per 64 tokens. Then the same chunks through `attention!` in groups of COLS_MAX tokens,
# the route `chunk_dense_attention!` takes for caches `tensor_chunk_attention` refuses.
#
#   julia +1.13 --project=ENV bench/cuda/tc_attention.jl
using AnviLLM, CUDA, Printf, Random, Statistics
const ext = Base.get_extension(AnviLLM, :AnviLLMCUDAExt)

flush_print(a...) = (println(a...); flush(stdout))
rng = Xoshiro(5)
hd, nh, nkv, ns, T = 128, 24, 8, 2048, 512
G = nh ÷ nkv
NTG = ext.tca_groups(G)
nq = hd * nh
R = nq + 2 * hd * nkv
f16 = Tuple(CuArray(Float16.(randn(rng, Float32, hd * nkv * ns))) for _ in 1:2)
blocks(f) = AnviLLM.BlockRows(f, CuArray(reduce(vcat, [AnviLLM.quantize_kv_row!(zeros(UInt8, AnviLLM.kv_row_bytes(f, hd)), f, randn(rng, Float32, hd)) for _ in 1:(nkv * ns)])))
y = CuArray(randn(rng, Float32, R * T) ./ 8)
out = CUDA.zeros(Float32, nq * T)
flag = CUDA.zeros(UInt32, 1)
q8, q4 = (blocks(Q8_0Format()), blocks(Q8_0Format())), (blocks(Q4_0Format()), blocks(Q4_0Format()))

for (name, (kc, vc), parts) in (("F16", f16, 1), ("F16", f16, 2), ("Q8_0", q8, 1), ("Q4_0", q4, 1))
    overflow = kc isa CuArray ? nothing : flag
    args = (out, y, AnviLLM.cache_data(kc), AnviLLM.cache_data(vc), AnviLLM.cache_block_format(kc), AnviLLM.cache_block_format(vc), overflow, R, 0, 0, T, ns, Val(hd), Val(nkv), Val(G), Val(NTG), Val(parts))
    k = @cuda launch = false always_inline = true ext.tca_kernel!(args...)
    mem = CUDA.memory(k)
    flush_print(
        "$name parts $parts: registers ", CUDA.registers(k), ", local ", mem.local, " B, shared ", mem.shared, " B, threads ",
        32G * NTG, ", resident blocks per SM ", CUDA.active_blocks(k.fun, 32G * NTG),
    )
    for p0 in (0, 512, 1024, 1536)
        run() = AnviLLM.tensor_chunk_attention!(out, y, R, 0, kc, vc, p0, hd, nh, nkv, parts, CUDABackend(); overflow)
        run()
        CUDA.synchronize()
        t = median([CUDA.@elapsed(run()) for _ in 1:5]) * 1.0e3
        flush_print(@sprintf("%s parts %d p0 %4d: %.4f ms per launch of %d tokens, 6 layers %.4f ms per 64 tokens", name, parts, p0, t, T, 6t * 64 / T))
    end
end
iszero(only(Array(flag))) || error("the overflow flag is set over random caches")

scores = CUDA.zeros(Float32, AnviLLM.attention_scratch_length(ns, nh, hd; tokens = AnviLLM.COLS_MAX))
for (name, (kc, vc)) in (("F16", f16), ("Q8_0", q8), ("Q4_0", q4)), p0 in (0, 512, 1024, 1536)
    pos = CuArray(Int32.(p0 .+ (0:(T - 1))))
    function run()
        for t0 in 0:AnviLLM.COLS_MAX:(T - 1)
            n = min(AnviLLM.COLS_MAX, T - t0)
            AnviLLM.attention!(
                view(out, (t0 * nq + 1):((t0 + n) * nq)), view(y, (t0 * R + 1):(R * T)), kc, vc, scores, 0, p0 + t0 + n - 1, hd, nh, nkv, ns;
                last_from = view(pos, (t0 + 1):(t0 + n)), window = 0, tokens = n, qstride = R,
            )
        end
        return nothing
    end
    run()
    CUDA.synchronize()
    t = median([CUDA.@elapsed(run()) for _ in 1:5]) * 1.0e3
    flush_print(@sprintf("attention! by %d, %s p0 %4d: %.4f ms per %d tokens", AnviLLM.COLS_MAX, name, p0, t, T))
end
