# The share of the draft head's proposals the engine keeps on the requests of server_speed.jl.
#
#   julia --project=AnviLLMServer bench/remeasure/server_acceptance.jl [depth_chars]
using AnviLLMServer, JSON

const MODELS = "/home/el_oso/Documents/claude/ornith15/models"
depth = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 0
question = "Write a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works."
context = ""
if depth > 0
    src = joinpath(@__DIR__, "..", "..", "src")
    text = join((join(filter(!isempty, readlines(joinpath(src, f))), "\n") for f in sort(readdir(src)) if endswith(f, ".jl")), "\n")
    context = first(text, depth) * "\n\n"
end
body = JSON.parse(
    JSON.json(
        Dict(
            "messages" => [Dict("role" => "user", "content" => context * question)], "max_tokens" => 128, "temperature" => 0, "seed" => 1,
            "chat_template_kwargs" => Dict("enable_thinking" => false),
        )
    )
)
engine = Engine(joinpath(MODELS, "Qwen3.8-27B-pi-Q4_K_M.gguf"); ctx = depth ÷ 3 + 4096, draft = joinpath(MODELS, "mtp", "mtp-Qwen3.8-27B-pi-Q8_0.gguf"), draft_max = 2)
spec = AnviLLMServer.gen_spec(body)
for _ in 1:2
    c = complete(engine, body, spec)
    sp = engine.draft.speculator
    println(
        "prompt_tokens=$(c.prompt_tokens) completion_tokens=$(c.completion_tokens) cycles=$(sp.cycles) drafted=$(sp.drafted) ",
        "accepted=$(sp.accepted) kept=$(round(100 * sp.accepted / sp.drafted; digits = 1))% tokens/cycle=$(round(c.completion_tokens / sp.cycles; digits = 2))",
    )
end
close(engine)
