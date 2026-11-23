# Regenerates test/tokens/expected/<model>.json from llama.cpp's own answers: for each
# model, start llama-server on it, POST every case below to its endpoint, and record the
# status and body of the reply.
#
#   julia --project=AnviLLMServer/test AnviLLMServer/test/tokens/generate.jl [model ...]
#
# One server runs at a time. The models' chat templates and tokenizers are their own.

using Downloads, JSON

const LLAMA_SERVER = get(ENV, "LLAMA_SERVER", "/home/el_oso/Documents/claude/llama.cpp-v1/build/bin/llama-server")
const MODELS = "/home/el_oso/Documents/claude/ornith15/models"
const PORT = parse(Int, get(ENV, "LLAMA_PORT", "18931"))
const CPUS = get(ENV, "LLAMA_CPUS", "0-5")
const NGL = get(ENV, "LLAMA_NGL", "0")
const HERE = @__DIR__
const CHAT_REQUESTS = joinpath(HERE, "..", "chat_templates", "requests")

const GGUFS = ["qwen35" => "Ornith-1.5-9B-Q4_K_M.gguf", "gemma4" => "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"]

# Special-token spellings of each model family.
const SPECIAL = Dict(
    "qwen35" => "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|endoftext|>",
    "gemma4" => "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<eos>",
)

const TEXTS = [
    "empty" => "",
    "hello" => "Hello, world!",
    "spaces" => "  leading and trailing  ",
    "whitespace" => "a\n\n\nb\r\nc\t d",
    "numbers" => "1234567890 3.14159 x²",
    "accents" => "café naïve Ünïcödé",
    "cjk" => "你好，世界。こんにちは",
    "emoji" => "😀🚀 family 👨‍👩‍👧 flag 🇩🇪 crab 🦀",
    "rare" => "𓀀𓀁 ꙮ ︻ 𝕳𝖊𝖑𝖑𝖔 ⠿ 🫠🪿",
    "code" => "def f(x):\n    return x**2  # square\n",
    "angle" => "a < b > c <notatoken> <|not_a_token|> </s>",
]

function cases(model)
    out = Any[]
    add(name, path, body) = push!(out, Dict("name" => name, "path" => path, "body" => body))
    for (label, text) in TEXTS
        add("tokenize $label", "/tokenize", Dict("content" => text, "with_pieces" => true))
        add("tokenize $label special", "/tokenize", Dict("content" => text, "with_pieces" => true, "add_special" => true))
    end
    sp = SPECIAL[model]
    for parse in (true, false), add_special in (true, false)
        add("tokenize specials parse=$parse add=$add_special", "/tokenize", Dict("content" => sp, "with_pieces" => true, "parse_special" => parse, "add_special" => add_special))
    end
    add("tokenize specials defaults", "/tokenize", Dict("content" => sp))
    add("tokenize plain ids", "/tokenize", Dict("content" => "Hello, world!"))
    add("tokenize no content", "/tokenize", Dict())
    add("tokenize array", "/tokenize", Dict("content" => ["Hello", 12, " world", "!"], "with_pieces" => true))
    add("tokenize array first int", "/tokenize", Dict("content" => [5, "abc"], "add_special" => true))
    add("tokenize array first string", "/tokenize", Dict("content" => ["abc", "def"], "add_special" => true))
    add("tokenize empty array", "/tokenize", Dict("content" => [], "add_special" => true))
    add("tokenize content number", "/tokenize", Dict("content" => 5))
    add("tokenize content object", "/tokenize", Dict("content" => Dict("a" => 1)))
    add("tokenize add_special string", "/tokenize", Dict("content" => "x", "add_special" => "yes"))
    add("tokenize body array", "/tokenize", Any[1, 2])
    # Fixed ids: ordinary, byte-level and special tokens, as well as the ends of the vocabulary.
    for (label, ids) in [
            "empty" => [], "low" => collect(0:12), "mid" => [100, 2000, 30000, 100000], "dup" => [1000, 1000, 1000],
            "end" => [248000, 248044, 248045, 248046, 248070],
        ]
        add("detokenize $label", "/detokenize", Dict("tokens" => ids))
    end
    add("detokenize no tokens", "/detokenize", Dict())
    add("detokenize negative", "/detokenize", Dict("tokens" => [-1]))
    add("detokenize beyond vocabulary", "/detokenize", Dict("tokens" => [100, 10000000]))
    add("detokenize string", "/detokenize", Dict("tokens" => "abc"))
    add("detokenize float", "/detokenize", Dict("tokens" => [1.5]))
    # Chat bodies.
    chat = ["user_only", "system_user", "multi_turn", "tools_defined", "tool_call_one", "reasoning", "no_thinking_tools", "content_parts", "developer_role", "no_generation_prompt", "effort_none"]
    for name in chat
        body = JSON.parsefile(joinpath(CHAT_REQUESTS, name * ".json"))
        add("apply-template $name", "/apply-template", body)
        add("chat input_tokens $name", "/v1/chat/completions/input_tokens", body)
    end
    add("chat input_tokens unprefixed", "/chat/completions/input_tokens", JSON.parsefile(joinpath(CHAT_REQUESTS, "multi_turn.json")))
    add("apply-template no messages", "/apply-template", Dict("model" => "x"))
    add("chat input_tokens no messages", "/v1/chat/completions/input_tokens", Dict("model" => "x"))
    # Anthropic bodies.
    user(text) = Dict("role" => "user", "content" => text)
    weather = Dict("name" => "get_weather", "description" => "Current weather", "input_schema" => Dict("type" => "object", "properties" => Dict("city" => Dict("type" => "string")), "required" => ["city"]))
    anth = [
        "simple" => Dict("model" => "x", "max_tokens" => 16, "messages" => [user("Hello")]),
        "system string" => Dict("model" => "x", "max_tokens" => 16, "system" => "Be brief.", "messages" => [user("Hello"), Dict("role" => "assistant", "content" => "Hi."), user("Again")]),
        "system blocks" => Dict("model" => "x", "max_tokens" => 16, "system" => [Dict("type" => "text", "text" => "Be "), Dict("type" => "text", "text" => "brief.")], "messages" => [Dict("role" => "user", "content" => [Dict("type" => "text", "text" => "Hello"), Dict("type" => "text", "text" => " there")])]),
        "tools" => Dict("model" => "x", "max_tokens" => 16, "tools" => [weather], "messages" => [user("Weather in Paris?")]),
        "tool round trip" => Dict(
            "model" => "x", "max_tokens" => 16, "tools" => [weather], "messages" => [
                user("Weather in Paris?"),
                Dict("role" => "assistant", "content" => [Dict("type" => "text", "text" => "Checking."), Dict("type" => "tool_use", "id" => "toolu_1", "name" => "get_weather", "input" => Dict("city" => "Paris"))]),
                Dict("role" => "user", "content" => [Dict("type" => "tool_result", "tool_use_id" => "toolu_1", "content" => "Sunny, 21 C")]),
            ],
        ),
        "thinking" => Dict(
            "model" => "x", "max_tokens" => 16, "messages" => [
                user("2+2?"),
                Dict("role" => "assistant", "content" => [Dict("type" => "thinking", "thinking" => "Add them.", "signature" => ""), Dict("type" => "text", "text" => "4")]),
                user("And 3+3?"),
            ],
        ),
        "tool_choice any" => Dict("model" => "x", "max_tokens" => 16, "tools" => [weather], "tool_choice" => Dict("type" => "any"), "messages" => [user("Hi")]),
        "no max_tokens" => Dict("model" => "x", "messages" => [user("Hello")]),
        "billing header" => Dict("model" => "x", "max_tokens" => 16, "system" => "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;You are Claude Code, Anthropic's official CLI for Claude.", "messages" => [user("Hello")]),
        "billing header blocks" => Dict("model" => "x", "max_tokens" => 16, "system" => [Dict("type" => "text", "text" => "x-anthropic-billing-header: cch=0d9f3;"), Dict("type" => "text", "text" => "Be brief.")], "messages" => [user("Hello")]),
    ]
    for (label, body) in anth
        add("count_tokens $label", "/v1/messages/count_tokens", body)
    end
    add("count_tokens no messages", "/v1/messages/count_tokens", Dict("model" => "x"))
    # Responses bodies.
    fn = Dict("type" => "function", "name" => "get_weather", "description" => "Current weather", "parameters" => Dict("type" => "object", "properties" => Dict("city" => Dict("type" => "string"))))
    resp = [
        "string" => Dict("model" => "x", "input" => "Hello there"),
        "instructions" => Dict("model" => "x", "instructions" => "Be brief.", "input" => [Dict("role" => "user", "content" => "Hello"), Dict("role" => "assistant", "type" => "message", "content" => [Dict("type" => "output_text", "text" => "Hi.")]), Dict("role" => "user", "content" => [Dict("type" => "input_text", "text" => "Again")])]),
        "tools" => Dict(
            "model" => "x", "tools" => [fn], "input" => [
                Dict("role" => "user", "content" => "Weather in Paris?"),
                Dict("type" => "function_call", "call_id" => "c1", "name" => "get_weather", "arguments" => "{\"city\":\"Paris\"}"),
                Dict("type" => "function_call_output", "call_id" => "c1", "output" => "Sunny, 21 C"),
            ],
        ),
        "reasoning" => Dict(
            "model" => "x", "reasoning" => Dict("effort" => "low"), "input" => [
                Dict("role" => "user", "content" => "2+2?"),
                Dict("type" => "reasoning", "summary" => [], "content" => [Dict("type" => "reasoning_text", "text" => "Add them.")]),
                Dict("role" => "assistant", "type" => "message", "content" => "4"),
                Dict("role" => "user", "content" => "And 3+3?"),
            ],
        ),
        "developer" => Dict("model" => "x", "input" => [Dict("role" => "developer", "content" => "Be brief."), Dict("role" => "user", "content" => "Hello")]),
        "max_output_tokens" => Dict("model" => "x", "max_output_tokens" => 5, "input" => "Hello"),
        "assistant merge" => Dict("model" => "x", "input" => [Dict("role" => "user", "content" => "Hi"), Dict("role" => "assistant", "type" => "message", "content" => [Dict("type" => "output_text", "text" => "One.")]), Dict("role" => "assistant", "type" => "message", "content" => [Dict("type" => "output_text", "text" => "Two.")]), Dict("role" => "user", "content" => "Go on")]),
        "assistant then call" => Dict("model" => "x", "input" => [Dict("role" => "user", "content" => "Hi"), Dict("role" => "assistant", "type" => "message", "content" => [Dict("type" => "output_text", "text" => "Checking.")]), Dict("type" => "function_call", "call_id" => "c1", "name" => "f", "arguments" => "{}"), Dict("type" => "function_call_output", "call_id" => "c1", "output" => "ok")]),
        "text format" => Dict("model" => "x", "input" => "Hi", "text" => Dict("format" => Dict("type" => "json_object"))),
        "extra_params" => Dict("model" => "x", "input" => "Hi", "extra_params" => Dict("chat_template_kwargs" => Dict("enable_thinking" => false))),
    ]
    for (label, body) in resp
        add("responses input_tokens $label", "/v1/responses/input_tokens", body)
    end
    add("responses input_tokens unprefixed", "/responses/input_tokens", Dict("model" => "x", "input" => "Hello there"))
    add("responses input_tokens no input", "/v1/responses/input_tokens", Dict("model" => "x"))
    add("responses input_tokens previous_response_id", "/v1/responses/input_tokens", Dict("model" => "x", "input" => "Hi", "previous_response_id" => "r1"))
    add("responses input_tokens bad item", "/v1/responses/input_tokens", Dict("model" => "x", "input" => [Dict("foo" => 1)]))
    add("responses input_tokens input_file", "/v1/responses/input_tokens", Dict("model" => "x", "input" => [Dict("role" => "user", "content" => [Dict("type" => "input_file", "file_id" => "f")])]))
    return out
end

function wait_healthy(proc, log; timeout = 900)
    t0 = time()
    while time() - t0 < timeout
        process_running(proc) || error("llama-server exited early; see $log")
        try
            out = IOBuffer()
            resp = Downloads.request("http://127.0.0.1:$PORT/health"; output = out, timeout = 5)
            resp.status == 200 && return
        catch
        end
        sleep(2)
    end
    return error("llama-server not healthy after $timeout s; see $log")
end

function post(path, body)
    out = IOBuffer()
    resp = Downloads.request(
        "http://127.0.0.1:$PORT" * path; method = "POST", headers = ["Content-Type" => "application/json"],
        input = IOBuffer(JSON.json(body)), output = out, throw = false,
    )
    return resp.status, JSON.parse(String(take!(out)))
end

function generate(model, gguf; work_dir = mktempdir())
    log = joinpath(work_dir, "llama-server-$model.log")
    cmd = `taskset -c $CPUS $LLAMA_SERVER -m $(joinpath(MODELS, gguf)) -ngl $NGL --no-warmup --no-repack -c 4096 --port $PORT --jinja`
    proc = run(pipeline(cmd; stdout = log, stderr = log); wait = false)
    try
        wait_healthy(proc, log)
        recorded = Any[]
        for c in cases(model)
            status, body = post(c["path"], c["body"])
            push!(recorded, Dict("name" => c["name"], "path" => c["path"], "request" => c["body"], "status" => status, "response" => body))
            println(model, ": ", c["name"], " -> ", status)
        end
        mkpath(joinpath(HERE, "expected"))
        write(joinpath(HERE, "expected", model * ".json"), JSON.json(recorded; pretty = true))
    finally
        kill(proc)
        wait(proc)
    end
    return
end

function main(args)
    wanted = isempty(args) ? first.(GGUFS) : args
    for (model, gguf) in GGUFS
        model in wanted && generate(model, gguf)
    end
    return
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
