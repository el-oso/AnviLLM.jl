# Time to first token: run from the shell under `time` (Julia's own startup included).
# Loads the model, decodes the first prompt token at position 0 and reads the greedy
# token back.
#
#   time julia --project=bench bench/remeasure/ttft.jl [31b|26b|qwen27b]
using AnviLLM, GGUFForge, AMDGPU

const MODELS = Dict(
    "31b" => "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
    "26b" => "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
    "qwen27b" => "ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf",
)
f = read_gguf(joinpath("/home/el_oso/Documents/claude/ornith15/models", MODELS[get(ARGS, 1, "26b")]))
m = load_model(f, ROCArray; nctx = 2048)
st = ModelState(m, ROCArray; nctx = 2048)
forward!(st, m, Int32(2), 0)
greedy!(st)
println("first token: ", only(Array(st.row)))
