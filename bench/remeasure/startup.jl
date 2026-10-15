# Startup time in a fresh process: package load, reading the GGUF file, loading the model
# to the GPU, the state, the first token step (prompt token 1 at position 0), the second,
# and the first step that records a HIP graph's update (position 64, where attention
# reaches a second chunk). Each phase is timed with the device synchronized.
#
#   julia --project=bench bench/remeasure/startup.jl [31b|26b|qwen27b]
t0 = time()
using AnviLLM, GGUFForge, AMDGPU, Printf
t_using = time() - t0

const MODELS = Dict(
    "31b" => "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
    "26b" => "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
    "qwen27b" => "ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf",
)
file = MODELS[get(ARGS, 1, "26b")]

phase(f) = (t = time(); r = f(); AMDGPU.synchronize(); (r, time() - t))

f, t_read = phase(() -> read_gguf(joinpath("/home/el_oso/Documents/claude/ornith15/models", file)))
m, t_load = phase(() -> load_model(f, ROCArray; nctx = 2048))
st, t_state = phase(() -> ModelState(m, ROCArray; nctx = 2048))
_, t_first = phase(() -> forward!(st, m, Int32(2), 0))
_, t_second = phase(() -> forward!(st, m, Int32(2), 1))
_, t_greedy = phase(() -> greedy!(st))
for p in 2:63
    forward!(st, m, Int32(2), p)
end
_, t_64 = phase(() -> forward!(st, m, Int32(2), 64))
_, t_65 = phase(() -> forward!(st, m, Int32(2), 65))
@printf(
    "%s: using %.2f s, read_gguf %.2f s, load_model %.2f s, ModelState %.2f s, first step %.2f s, second %.3f s, greedy! %.2f s, position 64 %.2f s, 65 %.3f s; total %.1f s\n",
    file, t_using, t_read, t_load, t_state, t_first, t_second, t_greedy, t_64, t_65, time() - t0
)
