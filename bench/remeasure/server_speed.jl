# Decode speed through an OpenAI-compatible chat server (`anvillm serve` or `llama-server`),
# greedy, 128 tokens, whole replies and streamed.
#
#   julia --project=AnviLLMServer bench/remeasure/server_speed.jl URL [depth_chars]
#
# The same chat request is sent once untimed (it runs the prompt), then three times each
# whole and streamed with the prompt already in the server's cache. `depth_chars`
# characters of the repository's source text (about 3.2 per token) come before the question.
# Whole replies are rated by completion tokens over the request's wall time; streamed ones
# by the tokens after the first over the time from the first to the last content chunk, and
# over the time from the first to the last chunk of reasoning or content (a model that reasons
# puts most of its tokens in reasoning_content).
# Prints medians and a hash of the reply text, which is the same when two servers agree.
using HTTP, JSON

url = ARGS[1]
depth = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 0
question = "Write a Julia function that computes the n-th Fibonacci number iteratively, and explain how it works."
context = ""
if depth > 0
    src = joinpath(@__DIR__, "..", "..", "src")
    text = join((filter(!isempty, readlines(joinpath(src, f))) |> l -> join(l, "\n") for f in sort(readdir(src)) if endswith(f, ".jl")), "\n")
    context = first(text, depth) * "\n\n"
end

function request(; stream)
    body = Dict(
        "messages" => [Dict("role" => "user", "content" => context * question)], "max_tokens" => 128, "temperature" => 0, "seed" => 1,
        "stream" => stream, "chat_template_kwargs" => Dict("enable_thinking" => false),
    )
    stream && (body["stream_options"] = Dict("include_usage" => true))
    return JSON.json(body)
end

function whole()
    t0 = time_ns()
    r = HTTP.post(url * "/v1/chat/completions", ["Content-Type" => "application/json"], request(stream = false); readtimeout = 1800)
    t = (time_ns() - t0) / 1.0e9
    j = JSON.parse(String(r.body))
    return j["usage"]["completion_tokens"] / t, j["choices"][1]["message"]["content"], j["usage"]["prompt_tokens"]
end

nonempty(x) = x isa AbstractString && !isempty(x)

function streamed()
    first_t = last_t = first_any = last_any = 0.0
    n = 0
    text = IOBuffer()
    # curl reads the stream; HTTP.jl's client cannot read llama-server's.
    file = tempname()
    write(file, request(stream = true))
    for line in eachline(`curl -sN -H "Content-Type: application/json" --data-binary @$file $url/v1/chat/completions`)
        startswith(line, "data: ") || continue
        data = line[7:end]
        data == "[DONE]" && continue
        j = JSON.parse(data)
        if isempty(j["choices"])
            n = j["usage"]["completion_tokens"]
            continue
        end
        delta = j["choices"][1]["delta"]
        c = get(delta, "content", nothing)
        r = get(delta, "reasoning_content", nothing)
        now = time_ns() / 1.0e9
        if nonempty(c) || nonempty(r)
            iszero(first_any) && (first_any = now)
            last_any = now
        end
        nonempty(c) || continue
        iszero(first_t) && (first_t = now)
        last_t = now
        print(text, c)
    end
    rm(file)
    return (n - 1) / (last_t - first_t), String(take!(text)), (n - 1) / (last_any - first_any)
end

_, _, prompt_tokens = whole()
rates = [whole() for _ in 1:3]
srates = [streamed() for _ in 1:3]
digest(s) = string(hash(s); base = 16)
median(x) = sort(x)[cld(length(x), 2)]
println("prompt_tokens=$prompt_tokens")
println("whole    ", round(median(first.(rates)); digits = 2), " tok/s  reply ", digest(rates[1][2]), allequal(r[2] for r in rates) ? "" : " (replies differ)")
println("streamed ", round(median(first.(srates)); digits = 2), " tok/s  reply ", digest(srates[1][2]), allequal(r[2] for r in srates) ? "" : " (replies differ)")
println("streamed ", round(median(last.(srates)); digits = 2), " tok/s  over all deltas (reasoning and content)")
