# The tensor-core chunk attention (`tensor_chunk_attention!`) alone, at dory2's attention shape (hd 128, 24 query
# heads, 8 key/value heads) over Float16 caches of 2048 positions, at parts 1 and 2: the kernel's registers, local
# and shared memory and resident blocks per multiprocessor, then the time of a chunk of 512 tokens at p0 = 0, 512,
# 1024 and 1536 (warm, median of 5 launches) and the time of dory2's 6 attention layers per 64 tokens.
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
kc, vc = (CuArray(Float16.(randn(rng, Float32, hd * nkv * ns))) for _ in 1:2)
y = CuArray(randn(rng, Float32, R * T) ./ 8)
out = CUDA.zeros(Float32, nq * T)

for parts in (1, 2)
    args = (out, y, kc, vc, nothing, nothing, R, 0, 0, T, ns, Val(hd), Val(nkv), Val(G), Val(NTG), Val(parts))
    k = @cuda launch = false always_inline = true ext.tca_kernel!(args...)
    mem = CUDA.memory(k)
    flush_print(
        "parts $parts: registers ", CUDA.registers(k), ", local ", mem.local, " B, shared ", mem.shared, " B, threads ",
        32G * NTG, ", resident blocks per SM ", CUDA.active_blocks(k.fun, 32G * NTG),
    )
    for p0 in (0, 512, 1024, 1536)
        run() = AnviLLM.tensor_chunk_attention!(out, y, R, 0, kc, vc, p0, hd, nh, nkv, parts, CUDABackend())
        run()
        CUDA.synchronize()
        t = median([CUDA.@elapsed(run()) for _ in 1:5]) * 1.0e3
        flush_print(@sprintf("parts %d p0 %4d: %.4f ms per launch of %d tokens, 6 layers %.4f ms per 64 tokens", parts, p0, t, T, 6t * 64 / T))
    end
end
