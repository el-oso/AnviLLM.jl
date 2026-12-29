# Device memory of a dory2 model served from `anvillm serve --models-dir DIR` on CUDA, against the
# router's layout: the context the router chose, nvidia-smi's used memory after one 4096-token
# request, and the check of server_gpu_tests ("router: contexts computed for the service models
# stay within the measured peaks"): the process's memory beyond its weights, less the states at the
# chosen context, is at most STATE_SLACK.
#
#   julia +1.13 --project=ENV bench/dory2/fit.jl URL DIR CACHE SERVER_PID IDLE_USED_MIB
#
# DIR holds the one GGUF the server serves and its NAME.anvillm.toml; CACHE is the server's
# --cache-type-k/v; IDLE_USED_MIB is nvidia-smi's used memory before the server started. The
# request's text is cut from the six bench/nano/prompts texts so that the chat prompt is 4096
# tokens by the server's own count (/v1/chat/completions/input_tokens). This process does not
# use the GPU. Exits 1 when the check fails.
using AnviLLMServer, Printf
const S = AnviLLMServer
const HTTP, JSON = S.HTTP, S.JSON

length(ARGS) == 5 || error("usage: fit.jl URL DIR CACHE SERVER_PID IDLE_USED_MIB")
url, dir, cache = ARGS[1], ARGS[2], ARGS[3]
pid, idle_mib = parse(Int, ARGS[4]), parse(Int, ARGS[5])
const NPROMPT = 4096
const MiB, GiB = 2^20, 2^30

entry = only(S.discover_models(dir; cache_type_k = cache, cache_type_v = cache))
isnothing(entry.error) || error("the override file is refused: $(entry.error)")
l, id = entry.layout, entry.id

post(path, body) = JSON.parse(String(HTTP.post(url * path, ["Content-Type" => "application/json"], JSON.json(body); readtimeout = 900).body))
models() = only(filter(m -> m["id"] == id, JSON.parse(String(HTTP.get(url * "/v1/models").body))["data"]))

# The used memory (MiB) of process `pid` in the output of `nvidia-smi --query-compute-apps=pid,used_memory
# --format=csv,noheader,nounits`. Throws when `pid` is not listed: the memory check needs the server's own figure.
function process_mib(apps::AbstractString, pid::Integer)
    for line in split(apps, '\n')
        f = strip.(split(line, ','))
        length(f) == 2 && tryparse(Int, f[1]) == pid && return parse(Int, f[2])
    end
    error("nvidia-smi does not list the server process $pid among the compute processes:\n$apps")
end

# nvidia-smi's used memory of the card and of the server process, MiB.
function used_mib()
    total = parse(Int, strip(first(split(readchomp(`nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`), '\n'))))
    return total, process_mib(readchomp(`nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`), pid)
end
total_mib = parse(Int, strip(readchomp(`nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits`)))

planned = models()["meta"]["n_ctx"]
before = used_mib()

# The first token request loads the model.
words = join((read(joinpath(@__DIR__, "..", "nano", "prompts", p * ".txt"), String) for p in ("dispatch_types_03", "performance_05", "metaprogramming_02", "strings_io_dates_04", "lessons_07", "linalg_sparse_02")), "\n")
t0 = time()
ids = post("/tokenize", Dict("model" => id, "content" => repeat(words, 12), "add_special" => false))["tokens"]
load_s = time() - t0
loaded = used_mib()
length(ids) > NPROMPT || error("the text has only $(length(ids)) tokens")
body(n) = Dict{String, Any}(
    "model" => id, "temperature" => 0, "max_tokens" => 16,
    "messages" => Any[Dict("role" => "user", "content" => post("/detokenize", Dict("model" => id, "tokens" => ids[1:n]))["content"])],
)
count_tokens(b) = post("/v1/chat/completions/input_tokens", b)["input_tokens"]
n = NPROMPT - (count_tokens(body(100)) - 100)
b = body(n)
for _ in 1:8
    c = count_tokens(b)
    c == NPROMPT && break
    global n += NPROMPT - c
    global b = body(n)
end
count_tokens(b) == NPROMPT || error("no cut of the text gives a $NPROMPT-token prompt")

peak = Ref(first(loaded))
running = Ref(true)
sampler = Threads.@spawn while running[]
    peak[] = max(peak[], first(used_mib()))
    sleep(0.2)
end
t1 = time()
reply = try
    post("/v1/chat/completions", b)
finally
    running[] = false
    wait(sampler)
end
request_s = time() - t1
after = used_mib()
ctx = models()["meta"]["n_ctx"]

states = S.state_bytes(l, ctx)
beyond = after[2] * MiB - l.weights        # the process's device memory beyond its weights
slack = beyond - states
idle_free = (total_mib - idle_mib) * MiB
@printf("model %s, cache %s, %s\n", id, cache, join(("$k = $(getfield(entry, k))" for k in (:loops, :loops_max, :loop_kv)), ", "))
@printf("layout: weights %.3f GiB, fixed %.3f GiB, %d bytes per position, trained %d\n", l.weights / GiB, l.fixed / GiB, l.per_position, entry.trained)
@printf("card %d MiB; used before the server %d MiB; before loading %d MiB (process %d)\n", total_mib, idle_mib, before...)
@printf("context: planned %d before loading, chosen %d; fit_context at the idle free memory (%.2f GiB) %d\n", planned, ctx, idle_free / GiB, S.fit_context(idle_free, l; margin = S.MARGIN, entry.trained))
@printf("load (first /tokenize) %.1f s: used %d MiB (process %d)\n", load_s, loaded...)
@printf(
    "request: %d prompt tokens, %d generated, %.1f s; used after %d MiB (process %d), peak while it ran %d MiB\n",
    reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"], request_s, after..., peak[]
)
@printf(
    "states at ctx %d: %.3f GiB; process beyond weights %.3f GiB; used - state_bytes %.3f GiB (STATE_SLACK %.2f): %s\n",
    ctx, states / GiB, beyond / GiB, slack / GiB, S.STATE_SLACK / GiB, slack <= S.STATE_SLACK ? "PASS" : "FAIL"
)
@printf("free after the request %.2f GiB (DEVICE_RESERVE %.2f)\n", (total_mib - after[1]) / 1024, S.DEVICE_RESERVE / GiB)
reply["usage"]["prompt_tokens"] == NPROMPT || error("the request ran $(reply["usage"]["prompt_tokens"]) prompt tokens, not $NPROMPT")
slack <= S.STATE_SLACK || exit(1)
