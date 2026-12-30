# The HTTP endpoints and the `anvillm` command line.

mutable struct Responder
    http::HTTP.Stream
    started::Bool # whether the status line and headers have been sent
end

function begin_response(r::Responder, status, type; length = nothing)
    HTTP.setstatus(r.http, status)
    HTTP.setheader(r.http, "Content-Type" => type)
    isnothing(length) || HTTP.setheader(r.http, "Content-Length" => string(length))
    HTTP.startwrite(r.http)
    return r.started = true
end

function send_json!(r::Responder, status, data)
    body = JSON.json(data)
    begin_response(r, status, "application/json"; length = ncodeunits(body))
    write(r.http, body)
    return nothing
end

function start_sse!(r::Responder)
    HTTP.setheader(r.http, "Cache-Control" => "no-cache")
    return begin_response(r, 200, "text/event-stream")
end

function sse!(r::Responder, text::AbstractString)
    isempty(text) || write(r.http, text)
    return nothing
end

"Seconds of silence on an open event stream after which the server sends a comment, llama-server's `--sse-ping-interval`."
const SSE_PING_INTERVAL = 30

# A function of the prompt position, called after each prompt chunk, that sends an SSE comment (`:`) when nothing
# has gone to the client for `SSE_PING_INTERVAL` seconds, so that a client with an idle timeout keeps waiting
# through a long prompt, as llama-server's ping does.
function keepalive(r, interval = SSE_PING_INTERVAL)
    sent = Ref(time())
    return function (_)
        t = time()
        t - sent[] >= interval || return nothing
        sent[] = t
        return sse!(r, ":\n\n")
    end
end

# The request body with the engine's defaults for the fields it leaves out; a request that turns thinking off gets the
# architecture's settings for that (`Engine.non_thinking`) over the model's.
function with_defaults(e, body)
    defaults = e.defaults
    hasproperty(e, :non_thinking) && !isempty(e.non_thinking) && thinking_off(e, body) && (defaults = merge(defaults, e.non_thinking))
    return isempty(defaults) ? body : merge(defaults, body)
end

# Where an engine's request defaults keep the server's reasoning budget. `gen_spec` never reads them from a request.
const SERVER_BUDGET_KEY = "server_reasoning_budget_tokens"
const SERVER_BUDGET_MESSAGE_KEY = "server_reasoning_budget_message"

# The server's reasoning budget (tokens, message), which a request's own fields override.
server_reasoning_budget(e::Engine) = (get(e.defaults, SERVER_BUDGET_KEY, -1), get(e.defaults, SERVER_BUDGET_MESSAGE_KEY, ""))
server_reasoning_budget(e) = (-1, "")

# The constraint that applies to requests that name none: the server's `--grammar` or `--json-schema`.
default_constraint(e::Engine) = e.constraint
default_constraint(e) = nothing

# The model's tokenizer and suppressed tokens, which `gen_spec` reads `logit_bias` and
# `ignore_eos` with; an engine without them has no vocabulary to bias.
vocabulary(e::Engine) = (; tokenizer = e.tokenizer, suppress = e.suppress, breakers = e.breakers)
vocabulary(e) = (;)

"""
    warm!(e::Engine) -> e

Runs [`warm_request`](@ref) through `e` at every loop count a request can name (once for a model
without loops), so that the first real request does not compile the prompt, decode and sampling
paths. Then puts the engine back to the default loop count and forgets the request's state. The
warm-up does not draft, so on an engine with a draft head, a DFlash drafter or a lookup, the first
request that drafts still compiles the drafting path.
Every loop count runs: the model of one loop, and the state views below `loops_max`, differ in
type from the others, so they compile separately. Like the rest of a load, the warm-up cannot be
cancelled by the client of the job it runs in. A warm-up that fails closes `e` and rethrows.
"""
function warm!(e::Engine)
    t = @elapsed try
        uncancellable() do
            for k in (iszero(loop_limit(e)) ? (nothing,) : 1:loop_limit(e))
                body = warm_request(k)
                complete(e, body, gen_spec(with_defaults(e, body); default_constraint = default_constraint(e), reasoning_budget = server_reasoning_budget(e), vocabulary(e)...))
            end
        end
        iszero(e.loops) || use_loops!(e, e.default_loops)
        invalidate!(e)
        reset!(e.state)
    catch
        close(e)
        rethrow()
    end
    log_request("warm-up: ", seconds(t), " s")
    return e
end

"""
    warm_request(k) -> Dict

The request [`warm!`](@ref) runs at loop count `k` (`nothing` for a model without loops): a
two-token reply to "Hi" with the server's sampling and a fixed seed. It asks for token
probabilities, so it decodes without drafting: a drafter's n-gram tables would otherwise keep
its tokens.
"""
function warm_request(k)
    body = Dict{String, Any}(
        "messages" => [Dict("role" => "user", "content" => "Hi")], "max_tokens" => 2, "seed" => 0, "logprobs" => true, "top_logprobs" => 1,
    )
    isnothing(k) || (body["num_loops"] = k)
    return body
end

# `e` is an `Engine`, or anything with its `alias` and `defaults` and a `complete` method;
# `r` is the request's `Responder`, or the `Relay` of the worker job that answers it.
function chat_completions(e, r, body)
    spec = gen_spec(with_defaults(e, body); default_constraint = default_constraint(e), reasoning_budget = server_reasoning_budget(e), vocabulary(e)...)
    id = random_id("chatcmpl-")
    differ = ReplyDiffer()
    post = spec.post_sampling_probs
    if !spec.stream
        c = complete(e, body, spec)
        advance!(differ, c.reply)
        logprobs = isempty(c.probs) ? nothing : probs_json(c.probs, post)
        return send_json!(r, 200, chat_response(id, e.alias, c.reply, differ.ids, c.finish, c.prompt_tokens, c.completion_tokens; logprobs, c.loops))
    end
    # With probabilities, a token's go out with the chunks its text causes, as llama-server sends them: on the last of
    # the token's chunks, and on none when the token causes none, except that the first token's go on the role chunk
    # when it causes no other (the role chunk waits for the first token).
    wants = spec.n_probs > 0
    latest = Ref{Union{Nothing, TokenProbs}}(nothing)
    role_pending, ntokens = wants, 0
    function take()
        t = latest[]
        latest[] = nothing
        return isnothing(t) ? nothing : probs_json((t,), post)
    end
    function send_role(logprobs)
        role_pending = false
        return sse!(r, sse(chunk_json(id, e.alias, obj("role" => "assistant", "content" => nothing); logprobs)))
    end
    settle() = role_pending && ntokens > 0 && send_role(take())
    function emit(reply)
        d = advance!(differ, reply)
        isempty(d) && return nothing
        role_pending && send_role(nothing)
        return sse!(r, sse(chunk_json(id, e.alias, d; logprobs = take())))
    end
    begin_stream(_) = (start_sse!(r); wants ? nothing : send_role(nothing))
    on_token(t) = (settle(); ntokens += 1; latest[] = t)
    options = wants ? (; on_token) : (;)
    c = complete(e, body, spec; on_start = begin_stream, on_prefill = reply -> advance!(differ, reply), on_reply = emit, on_chunk = keepalive(r), options...)
    # Text the stop filter held back is sent with the end-of-generation token and with no other.
    ended_by_eog_token = c.finish === :stop && isnothing(c.stop_string)
    last_token = latest[]
    latest[] = ended_by_eog_token && !isnothing(last_token) ? last(c.probs) : nothing
    emit(c.reply)
    latest[] = last_token
    settle()
    role_pending && send_role(nothing)
    sse!(r, sse(chunk_json(id, e.alias, obj(), openai_finish(c.finish, c.reply))))
    spec.include_usage && sse!(r, sse(usage_chunk_json(id, e.alias, c.prompt_tokens, c.completion_tokens, c.loops)))
    return sse!(r, sse("[DONE]"))
end

function messages(e, r, anthropic_body)
    body = anthropic_to_openai(anthropic_body)
    spec = gen_spec(with_defaults(e, body); default_constraint = default_constraint(e), reasoning_budget = server_reasoning_budget(e), vocabulary(e)...)
    id = random_id("msg_")
    differ = ReplyDiffer()
    stop_reason(c) = isnothing(c.stop_string) ? anthropic_stop_reason(c.finish, c.reply) : "stop_sequence"
    if !spec.stream
        c = complete(e, body, spec)
        advance!(differ, c.reply)
        return send_json!(r, 200, message_response(id, e.alias, c.reply, differ.ids, c.finish, c.stop_string, c.prompt_tokens, c.completion_tokens; c.loops))
    end
    stream = AnthropicStream(id, e.alias)
    emit(reply) = sse!(r, block_events!(stream, advance!(differ, reply)))
    function begin_stream(prompt_tokens)
        start_sse!(r)
        return sse!(r, message_start(stream, prompt_tokens))
    end
    c = complete(e, body, spec; on_start = begin_stream, on_prefill = reply -> advance!(differ, reply), on_reply = emit, on_chunk = keepalive(r))
    emit(c.reply)
    return sse!(r, message_stop(stream, stop_reason(c), c.stop_string, c.completion_tokens; c.loops))
end

function request_body(http::HTTP.Stream)
    body = try
        JSON.parse(String(read(http)))
    catch e
        throw(bad_request("the request body is not valid JSON: " * sprint(showerror, e)))
    end
    body isa AbstractDict || throw(bad_request("the request body must be a JSON object"))
    return body
end

function authorized(http::HTTP.Stream, api_key)
    isnothing(api_key) && return true
    HTTP.header(http, "x-api-key") == api_key && return true
    # As llama-server: the Authorization header may carry the key with or without "Bearer ".
    return chopprefix(HTTP.header(http, "Authorization"), "Bearer ") == api_key
end

function error_response(e)
    e isa ApiError && return e
    e isa ChatTemplateError && return bad_request(e.message)
    e isa ArgumentError && return bad_request(e.msg)
    return ApiError(500, "server_error", sprint(showerror, e))
end

# --- model metadata and the llama.cpp web UI --------------------------------------------------

"The model facts `/props` and `/v1/models` report, read from the engine."
model_info(e::Engine) = (;
    keep = e.keep, alias = e.alias, path = e.path, nctx = e.nctx, template = e.template.source, bos = e.bos, eos = e.eos, cache_types = e.cache_types,
    speculative = !isnothing(e.draft), sampling = sampling_params(e.defaults),
)

build_info() = "anvillm " * string(pkgversion(@__MODULE__))

"""
    props_json(info, ui) -> JSON.Object

The body of `GET /props` as llama-server sends it in single-model mode, which the llama.cpp web
UI reads at startup. `info` is [`model_info`](@ref); `ui` says whether the UI is served.
The generation settings are the model's sampling defaults (`info.sampling`), under the names
of llama-server's `task_params::to_json` (`typical_p`, `repeat_last_n`, `samplers`, ...); the
adaptive-p sampler, which this server does not have, is reported at its disabled values.
`dry_sequence_breakers`, `cache_type_k` and `cache_type_v` are not in llama-server's
`/props`: they name the DRY breakers' texts and the cache types.
"""
function props_json(info, ui::Bool)
    d = info.sampling
    params = obj(
        "n_predict" => -1, "max_tokens" => -1, "seed" => -1, "stop" => Any[],
        "temperature" => d.temperature, "dynatemp_range" => d.dynatemp_range, "dynatemp_exponent" => d.dynatemp_exponent,
        "top_k" => d.top_k, "top_p" => d.top_p, "min_p" => d.min_p, "top_n_sigma" => d.top_n_sigma,
        "xtc_probability" => d.xtc_probability, "xtc_threshold" => d.xtc_threshold, "typical_p" => d.typical_p,
        "repeat_last_n" => d.penalty_last_n, "repeat_penalty" => d.repeat_penalty,
        "presence_penalty" => d.presence_penalty, "frequency_penalty" => d.frequency_penalty,
        "dry_multiplier" => d.dry_multiplier, "dry_base" => d.dry_base, "dry_allowed_length" => d.dry_allowed_length,
        "dry_penalty_last_n" => d.dry_penalty_last_n, "dry_sequence_breakers" => d.dry_sequence_breakers,
        "mirostat" => d.mirostat, "mirostat_tau" => d.mirostat_tau, "mirostat_eta" => d.mirostat_eta,
        "adaptive_target" => -1.0, "adaptive_decay" => 0.9,
        "n_keep" => info.keep, "n_discard" => 0, "ignore_eos" => false, "stream" => false, "n_probs" => 0,
        "min_keep" => d.min_keep, "samplers" => String.(d.samplers),
    )
    return obj(
        "default_generation_settings" => obj("params" => params, "n_ctx" => info.nctx, "speculative" => info.speculative),
        "total_slots" => 1,
        "model_alias" => info.alias,
        "model_path" => info.path,
        "cache_type_k" => info.cache_types[1],
        "cache_type_v" => info.cache_types[2],
        "role" => "model",
        "modalities" => obj("vision" => false, "video" => false, "audio" => false),
        "endpoint_slots" => false,
        "endpoint_props" => false,
        "endpoint_metrics" => false,
        "ui" => ui,
        "ui_settings" => obj(),
        "chat_template" => info.template,
        "bos_token" => info.bos,
        "eos_token" => info.eos,
        "build_info" => build_info(),
        "is_sleeping" => false,
        "cors_proxy_enabled" => false,
    )
end

"The body of `GET /v1/models`: the OpenAI list, with the `models` list llama-server adds."
function models_json(info)
    entry = obj(
        "id" => info.alias, "aliases" => Any[], "tags" => Any[], "object" => "model", "created" => round(Int, time()),
        "owned_by" => "anvillm", "meta" => obj("n_ctx" => info.nctx),
    )
    legacy = obj("name" => info.alias, "model" => info.alias, "capabilities" => Any["completion"])
    return obj("object" => "list", "data" => Any[entry], "models" => Any[legacy])
end

const CONTENT_TYPES = Dict(
    "html" => "text/html; charset=utf-8", "js" => "text/javascript; charset=utf-8", "css" => "text/css; charset=utf-8",
    "json" => "application/json", "webmanifest" => "application/manifest+json", "svg" => "image/svg+xml",
    "png" => "image/png", "ico" => "image/x-icon", "txt" => "text/plain; charset=utf-8", "wasm" => "application/wasm",
    "woff2" => "font/woff2",
)

"""
    ui_root(ui) -> Union{Nothing, String}

The resolved path of the UI directory `ui`, `nothing` for `nothing`. Throws `ArgumentError`
unless `ui` is a directory holding `index.html`.
"""
function ui_root(ui)
    isnothing(ui) && return nothing
    isfile(joinpath(ui, "index.html")) || throw(ArgumentError("no index.html in the UI directory $ui"))
    return realpath(ui)
end

"""
    ui_asset(root, path, gzip) -> Union{Nothing, NamedTuple}

The file under the UI directory `root` (already a `realpath`) that the request path `path`
names, or `nothing`. `/` is `index.html`. With `gzip`, the copy under `_gzip/` is preferred,
the layout of a llama.cpp UI build. A path that, after percent-decoding and resolving
symbolic links, leaves `root`, and anything under `_gzip/` itself, names nothing.
"""
function ui_asset(root::AbstractString, path::AbstractString, gzip::Bool)
    rel = path == "/" ? "index.html" : lstrip(HTTP.URIs.unescapeuri(path), '/')
    ('\0' in rel || isempty(rel) || first(splitpath(rel)) == "_gzip") && return nothing
    function inside(dir)
        file = normpath(joinpath(dir, rel))
        isfile(file) || return nothing
        real = realpath(file)
        return startswith(real, root * "/") ? real : nothing
    end
    gz = gzip ? inside(joinpath(root, "_gzip")) : nothing
    file = isnothing(gz) ? inside(root) : gz
    isnothing(file) && return nothing
    type = get(CONTENT_TYPES, lstrip(last(splitext(rel)), '.'), "application/octet-stream")
    return (; file, type, gzip = !isnothing(gz), rel)
end

# Hashed build outputs never change under their name; everything else is revalidated.
function send_asset!(r::Responder, a)
    HTTP.setheader(r.http, "Cache-Control" => startswith(a.rel, "_app/immutable/") ? "public, max-age=31536000, immutable" : "no-cache")
    a.gzip && HTTP.setheader(r.http, "Content-Encoding" => "gzip")
    HTTP.setheader(r.http, "Vary" => "Accept-Encoding")
    if a.rel == "index.html"
        HTTP.setheader(r.http, "Cross-Origin-Embedder-Policy" => "require-corp")
        HTTP.setheader(r.http, "Cross-Origin-Opener-Policy" => "same-origin")
    end
    body = read(a.file)
    begin_response(r, 200, a.type; length = length(body))
    write(r.http, body)
    return nothing
end

feature_disabled() = ApiError(403, "feature_disabled", "this feature is disabled")

# What the routes that differ between one model and a router (router.jl) answer.
# Single-model mode serves its model whatever a request's `model` names.
models_body(e, target) = models_json(model_info(e))
props_body(w::Worker, resp, target, ui) = props_json(model_info(w.backend), ui)
with_engine(f, e, body, target) = f(e)
handle_router!(w::Worker, method, path, target, http, resp) = false

# The token routes need the model's tokenizer and template, not the device: they answer in the
# handler, even while another request generates.
token_job(f, w::Worker, r, body, target, what) = f(w.backend, body)

# How the watchdog's report names a request's job.
job_name(method, path, body) = (m = get(body, "model", nothing); isnothing(m) ? "$method $path" : "$method $path, model $m")

# The worker's backend is an `Engine` or a `Router`, or anything with a `model_info` method;
# only the generation routes need an `Engine`. They run as jobs on the worker.
function handle(w::Worker, api_key, ui, http::HTTP.Stream)
    backend = w.backend
    # A live client acknowledges within milliseconds; the worker's timeout is sized for the
    # device's slowest step, so the bound on a silent client is shorter, and never longer.
    bound_unacked!(http.stream, min(UNACKED, w.timeout))
    r = Responder(http, false)
    target = http.message.target
    path = first(split(target, '?'))
    anthropic = path == "/v1/messages"
    try
        method = http.message.method
        if method == "GET" && path in ("/health", "/v1/health")
            read(http)
            return send_json!(r, 200, obj("status" => "ok"))
        end
        if method == "GET" && !isnothing(ui)
            asset = ui_asset(ui, path, occursin("gzip", HTTP.header(http, "Accept-Encoding")))
            if !isnothing(asset)
                read(http)
                return send_asset!(r, asset)
            end
        end
        authorized(http, api_key) || (read(http); throw(ApiError(401, "authentication_error", "invalid API key")))
        if handle_router!(w, method, path, target, http, r)
        elseif method == "GET" && path in ("/v1/models", "/models")
            read(http)
            send_json!(r, 200, models_body(backend, target))
        elseif method == "GET" && path == "/props"
            read(http)
            send_json!(r, 200, props_body(w, r, target, !isnothing(ui)))
        elseif path in ("/tools", "/cors-proxy") && method in ("GET", "POST")
            read(http)
            throw(feature_disabled())
        elseif method == "POST" && path == "/v1/streams/lookup"
            read(http) # no stream outlives its request, so there is nothing to resume
            send_json!(r, 200, Any[])
        elseif method == "POST" && path in ("/v1/chat/completions", "/chat/completions")
            body = request_body(http)
            run_job!(relay -> with_engine(e -> chat_completions(e, relay, body), backend, body, target), w, r, job_name(method, path, body))
        elseif anthropic && method == "POST"
            body = request_body(http)
            run_job!(relay -> with_engine(e -> messages(e, relay, body), backend, body, target), w, r, job_name(method, path, body))
        elseif method == "POST" && haskey(TOKEN_ROUTES, path)
            body = request_body(http)
            send_json!(r, 200, token_job(TOKEN_ROUTES[path], w, r, body, target, job_name(method, path, body)))
        else
            read(http)
            throw(ApiError(404, "not_found_error", "no endpoint $method $path"))
        end
    catch caught
        # What a worker job threw arrives with the job's backtrace.
        err = caught isa CapturedException ? caught.ex : caught
        err isa InterruptException && rethrow()
        err isa Base.IOError && return nothing # the client went away
        # The client went away; closed, the connection is not answered with an error.
        err isa Cancelled && return close(http.stream)
        apierr = error_response(err)
        apierr.status >= 500 && @error "request failed" exception = (caught isa CapturedException ? caught : (err, catch_backtrace()))
        payload = anthropic ? anthropic_error(apierr) : openai_error(apierr)
        try
            if r.started
                sse!(r, anthropic ? sse("error", payload) : sse(payload))
            else
                send_json!(r, apierr.status, payload)
            end
        catch
        end
    end
    return nothing
end

"""
    ModelServer

A running server: its `engine` (an [`Engine`](@ref), or a [`Router`](@ref) in router
mode), the [`Worker`](@ref) that runs its requests, and the HTTP listener. `close` drops the
client connections, stops the listener and frees the loaded model.
"""
struct ModelServer{B}
    engine::B
    worker::Worker{B}
    http::HTTP.Server
    host::String
    port::Int
end

end_streams!(engine) = nothing

function Base.close(s::ModelServer)
    end_streams!(s.engine)
    # Their jobs are cancelled, and no handler waits on a client that stopped reading.
    drop_clients!(s.http)
    close(s.http)
    close(s.worker)
    return nothing
end

Base.wait(s::ModelServer) = wait(s.http)

# llama.cpp's integer n-gram options, which `AnviLLM.Lookup` takes as keywords of the same names.
const LOOKUP_INT_FLAGS = (
    "--spec-ngram-simple-size-n", "--spec-ngram-simple-size-m", "--spec-ngram-simple-min-hits",
    "--spec-ngram-map-k-size-n", "--spec-ngram-map-k-size-m", "--spec-ngram-map-k-min-hits",
    "--spec-ngram-map-k4v-size-n", "--spec-ngram-map-k4v-size-m", "--spec-ngram-map-k4v-min-hits",
    "--spec-ngram-mod-n-match", "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max",
)

# The type of the draft file `draft`: `nothing` without one, `:dflash` for a file of architecture `dflash`, else `:mtp`
# (a path that is not a file is taken for a draft head; loading it reports the problem). `override_kv` applies to the
# draft file's metadata, as `AnviLLM.read_split_gguf` takes it: the model's when the draft is the model file itself.
function draft_kind(draft; override_kv = ())
    isnothing(draft) && return nothing
    isfile(draft) || return :mtp
    return get(AnviLLM.read_split_gguf(draft; override_kv).metadata, "general.architecture", nothing) == "dflash" ? :dflash : :mtp
end

# The model's metadata overrides when `draft` is the model file itself, else none.
same_file_overrides(draft, model_path, override_kv) = !isnothing(draft) && isfile(draft) && samefile(draft, model_path) ? override_kv : ()

# `draft_max` limited to the proposals a DFlash drafter's block holds: its `block_size` less the token the block starts from.
# A larger value is clamped with a warning that names `origin`, where the value came from.
function clamp_draft_max(draft, draft_max, origin = "--draft-max"; override_kv = ())
    draft_kind(draft; override_kv) === :dflash || return draft_max
    block = Int(get(AnviLLM.read_split_gguf(draft; override_kv).metadata, "dflash.block_size", 16))
    draft_max < block && return draft_max
    @warn "$origin is $draft_max, which does not fit the DFlash drafter's block of $block; using $(block - 1)"
    return block - 1
end

# llama.cpp's `--spec-draft-n-max 0` (`--draft-max 0`) turns speculation off: no draft file and no lookup, whatever the other options name.
speculation_options(draft, draft_max, spec_type, lookup_options) = iszero(draft_max) ? (nothing, 1, nothing, (;)) : (draft, draft_max, spec_type, lookup_options)

# The lookup drafters `spec_type` names (llama.cpp's `--spec-type`), `nothing` when it names none. The draft file's type
# (`draft-mtp` for a draft head, `draft-dflash` or `draft-dflash2` for a DFlash drafter) goes with `draft`; without `spec_type`
# the lookup options are not given and `draft` runs as its file's type.
function spec_lookup(spec_type, draft, options; override_kv = ())
    if isnothing(spec_type)
        isempty(options) || throw(ArgumentError("the n-gram options and lookup caches need spec_type"))
        return nothing
    end
    types, mtp, dflash = AnviLLM.spec_types_from_names(spec_type)
    kind = draft_kind(draft; override_kv)
    mtp && isnothing(draft) && throw(ArgumentError("--spec-type draft-mtp needs --draft"))
    mtp && kind === :dflash && throw(ArgumentError("--spec-type draft-mtp needs an MTP head; $draft is a DFlash drafter"))
    if !isnothing(dflash)
        kind === :dflash || throw(ArgumentError("--spec-type draft-$dflash needs a --draft file of architecture dflash"))
        variant = AnviLLM.dflash_variant(AnviLLM.read_split_gguf(draft; override_kv))
        variant === :DFLASH2 || throw(ArgumentError("--spec-type draft-$dflash needs a DFLASH2 drafter; $draft is the $variant variant"))
    end
    !mtp && isnothing(dflash) && !isnothing(draft) && throw(ArgumentError("--draft is the draft file's type ($(kind === :dflash ? "draft-dflash" : "draft-mtp")): add it to --spec-type"))
    isempty(types) && return nothing
    return AnviLLM.Lookup(types; options...)
end


"""
    serve(model_path; host = "127.0.0.1", port = 8080, ctx = 32768, chunk = 512,
          alias = nothing, api_key = nothing, api_key_file = nothing, ssl_cert = nothing,
          ssl_key = nothing, draft = nothing, draft_max = nothing, draft_min = 0, draft_p_min = nothing, draft_p_cum = nothing, draft_sampling = :greedy,
          spec_type = nothing, lookup_options = (;), ui = nothing, watchdog = WATCHDOG,
          cache_type_k = "f16", cache_type_v = "f16", constraint = nothing, context_shift = false, keep = 0, expert_cache_mib = nothing,
          expert_static_mib = 0, expert_host_mib = 0, expert_calibration = nothing, expert_disk_cache_mib = 2048, host_budget_mib = 16384,
          rope = RopeScaling(), ctx_checkpoints = 32, checkpoint_min_step = 8192, cache_ram_mib = 8192,
          reasoning_budget = -1, reasoning_budget_message = "", loops = nothing, loops_max = nothing, loop_kv = nothing) -> ModelServer

Load the GGUF model at `model_path` and serve it on `host:port`: `GET /health`,
`GET /v1/models`, `POST /v1/chat/completions` (OpenAI) and `POST /v1/messages` (Anthropic),
streaming and not. One request runs at a time, on a [`Worker`](@ref); a request whose client
closes the connection ends after the token or prompt chunk being run. When a request makes
no progress (no token, no prompt chunk, no step of a model load) for `watchdog` seconds, the
process prints where it is stuck and exits with status 1. With `api_key`, requests need it as a bearer
token or `x-api-key`; `api_key_file` reads the key from a file instead (its trailing newline is
dropped) and excludes `api_key`. With `ssl_cert` and `ssl_key`, the paths of a PEM certificate
chain and its private key, the server speaks HTTPS; give both or neither. With `draft`, the path of
the model's next-token-prediction block, replies are
decoded speculatively with up to `draft_max` proposals per step (see [`Engine`](@ref)); without `draft_max`, 1 for the own
head of a nemochonk model (Mistral 5 Nano) and 2 otherwise.
With `spec_type`, llama.cpp's comma-separated `--spec-type` names, the n-gram types (`ngram-simple`, `ngram-map-k`,
`ngram-map-k4v`, `ngram-mod`, `ngram-cache`) also draft from the token history, as long as the types' m-gram sizes and `ngram-mod`'s maximum; `draft-mtp`
names the draft head and goes with `draft`; the n-gram types also run without it. `lookup_options` holds their parameters (see [`AnviLLM.Lookup`](@ref)).
With `ui`, the path of a llama.cpp web UI build (its `dist` directory), the UI is served at `/`
without an API key and the endpoints it reads at startup (`GET /props`) are answered.
`cache_type_k` and `cache_type_v` name the key and value cache types ([`cache_format`](@ref)).
With `context_shift`, a reply that fills the context discards old tokens and continues instead of
ending with `length`; `keep` is the number of tokens it keeps from the start of the prompt
(`-1`: all of it) unless a request sets `n_keep` (see [`Engine`](@ref)).
With `constraint`, a [`Constraint`](@ref), replies to requests that give no `grammar`, `json_schema` or
`response_format` are constrained by it.
With `expert_cache_mib`, a mixture-of-experts model's experts stay in host memory and the device holds
that many MiB of expert slots (see [`Engine`](@ref)).
With `expert_host_mib` or an `expert_calibration`, the experts are held in tiers: `expert_static_mib` MiB of device slots, `expert_host_mib` MiB of pinned host memory, the rest in the file, of which the most recently read `expert_disk_cache_mib` MiB stay in the page cache (see [`Engine`](@ref)).
The host tier, the prompt cache (`cache_ram_mib`) and the disk tier's page cache (`expert_disk_cache_mib`, or the disk tier's size when smaller) must fit in `host_budget_mib` MiB together, or `serve` throws `ArgumentError`.
With `chat_template_kwargs`, an object, its entries are the chat template's variables for every request, under the entries of the request's own `chat_template_kwargs`.
Without `prefill_assistant`, a request whose last message is the assistant's keeps it as a whole message instead of continuing it.
With `rope`, an `AnviLLM.RopeScaling`, the rotary embedding is scaled as llama.cpp's `--rope-scaling` and `--yarn-*` options do (see [`Engine`](@ref)).
`ctx_checkpoints`, `checkpoint_min_step` and `cache_ram_mib` are llama.cpp's `--ctx-checkpoints`, `--checkpoint-min-step` and `--cache-ram` (see [`Engine`](@ref)).
`reasoning_budget` and `reasoning_budget_message` are llama.cpp's `--reasoning-budget` and `--reasoning-budget-message`: the tokens a reasoning block may hold
(-1: no limit, 0: end it at once) and the text forced before its end tag when the budget is spent; a request's `reasoning_budget_tokens` and `reasoning_budget_message` override them.
`loops`, `loops_max` and `loop_kv` are a dory2 model's `--loops`, `--loops-max` and `--loop-kv` (see [`Engine`](@ref)); defaults come from the file.
`override_kv` is llama.cpp's `--override-kv`, as `AnviLLM.parse_override_kv` returns it (see [`Engine`](@ref)).
"""
function serve(
        model_path::AbstractString; host::AbstractString = "127.0.0.1", port::Integer = 8080, ctx::Integer = 32768,
        chunk::Integer = 512, alias = nothing, api_key = nothing, api_key_file = nothing,
        ssl_cert = nothing, ssl_key = nothing, draft = nothing, draft_max::Union{Nothing, Integer} = nothing,
        draft_min::Integer = 0, draft_p_min::Union{Nothing, Real} = nothing, draft_p_cum::Union{Nothing, Real} = nothing, draft_sampling::Symbol = :greedy, spec_type::Union{Nothing, AbstractString} = nothing, lookup_options::NamedTuple = (;), ui = nothing, watchdog::Real = WATCHDOG,
        cache_type_k::AbstractString = "f16", cache_type_v::AbstractString = "f16",
        context_shift::Bool = false, keep::Integer = 0,
        expert_cache_mib::Union{Nothing, Integer} = nothing,
        expert_static_mib::Integer = 0, expert_host_mib::Integer = 0, expert_calibration::Union{Nothing, AbstractString} = nothing,
        expert_disk_cache_mib::Integer = AnviLLM.DEFAULT_DISK_CACHE_MIB,
        host_budget_mib::Integer = DEFAULT_HOST_BUDGET_MIB,
        constraint::Union{Nothing, Constraint} = nothing, chat_template_kwargs::Union{Nothing, AbstractDict} = nothing,
        prefill_assistant::Bool = true, rope::AnviLLM.RopeScaling = AnviLLM.NO_ROPE_SCALING,
        ctx_checkpoints::Integer = DEFAULT_CTX_CHECKPOINTS, checkpoint_min_step::Integer = DEFAULT_CHECKPOINT_MIN_STEP, cache_ram_mib::Integer = DEFAULT_CACHE_RAM_MIB,
        reasoning_budget::Integer = -1, reasoning_budget_message::AbstractString = "",
        loops::Union{Nothing, Integer} = nothing, loops_max::Union{Nothing, Integer} = nothing, loop_kv::Union{Nothing, Symbol} = nothing,
        override_kv = (),
    )
    # Resolved before the model loads so that bad options fail at once.
    api_key, _ = serve_credentials(api_key, api_key_file, ssl_cert, ssl_key)
    ui_root(ui) # fail before the model loads
    tiered = expert_host_mib > 0 || !isnothing(expert_calibration)
    disk_mib = if tiered
        f = AnviLLM.read_split_gguf(model_path; override_kv)
        try
            disk_cache_mib(f, expert_static_mib, expert_host_mib, tiered, expert_disk_cache_mib)
        finally
            unmap!(f)
        end
    else
        0
    end
    cache_k, cache_v = cache_format(cache_type_k), cache_format(cache_type_v)
    defaults = isnothing(chat_template_kwargs) ? Dict{String, Any}() : Dict{String, Any}("chat_template_kwargs" => chat_template_kwargs)
    prefill_assistant || (defaults["prefill_assistant"] = false)
    reasoning_budget_defaults!(defaults, reasoning_budget, reasoning_budget_message)
    isnothing(draft) && (draft_min != 0 || something(draft_p_min, 0) != 0 || something(draft_p_cum, 0) != 0 || draft_sampling !== :greedy) &&
        throw(ArgumentError("draft_min, draft_p_min, draft_p_cum and draft_sampling need a draft file"))
    # A last_loop dory2 model keeps no checkpoints or prompt cache, so its cache_ram_mib takes no host memory.
    f = AnviLLM.read_split_gguf(model_path; override_kv)
    _, _, kv = try
        loop_settings(f.metadata, loops, loops_max, loop_kv)
    finally
        unmap!(f)
    end
    msg = host_budget_error(expert_host_mib, kv === :last_loop ? 0 : cache_ram_mib, host_budget_mib, disk_mib)
    isnothing(msg) || throw(ArgumentError(msg))
    draft_max = something(draft_max, cli_draft_max(model_path, draft; override_kv))
    draft, draft_max, spec_type, lookup_options = speculation_options(draft, draft_max, spec_type, lookup_options)
    dkv = same_file_overrides(draft, model_path, override_kv)
    lookup = spec_lookup(spec_type, draft, lookup_options; override_kv = dkv)
    loop_draft = !isnothing(spec_type) && AnviLLM.spec_loop_draft(spec_type)
    draft_max = clamp_draft_max(draft, draft_max, "--draft-max (model $(basename(model_path)))"; override_kv = dkv)
    engine = warm!(Engine(model_path; ctx, chunk, alias, draft, draft_max, loop_draft, draft_min, draft_p_min, draft_p_cum, draft_sampling, lookup, cache_k, cache_v, constraint, context_shift, keep, expert_cache_mib, expert_static_mib, expert_host_mib, expert_calibration, expert_disk_cache_mib, defaults, rope, ctx_checkpoints, checkpoint_min_step, cache_ram_mib, loops, loops_max, loop_kv, override_kv))
    return serve(engine; host, port, api_key, ssl_cert, ssl_key, ui, watchdog)
end

# Sets the server's reasoning budget in the engine's request defaults: a setting they already hold (a model's
# override file) stays.
function reasoning_budget_defaults!(defaults, tokens::Integer, message::AbstractString)
    -1 <= tokens <= typemax(Int32) || throw(ArgumentError("reasoning_budget = $tokens must be between -1 and $(typemax(Int32))"))
    tokens >= 0 && get!(defaults, SERVER_BUDGET_KEY, Int(tokens))
    isempty(message) || get!(defaults, SERVER_BUDGET_MESSAGE_KEY, String(message))
    return defaults
end

"""
    serve_credentials(api_key, api_key_file, ssl_cert, ssl_key) -> (api_key, sslconfig)

Resolve the key (from `api_key_file` when given) and build the `MbedTLS.SSLConfig` for the
certificate and key files, or `nothing` without them. Throws `ArgumentError` when both
`api_key` and `api_key_file` are given, when only one of `ssl_cert` and `ssl_key` is, or when
a file is missing or the key file is empty.
"""
function serve_credentials(api_key, api_key_file, ssl_cert, ssl_key)
    isnothing(api_key) || isnothing(api_key_file) || throw(ArgumentError("give api_key or api_key_file, not both"))
    isnothing(ssl_cert) == isnothing(ssl_key) || throw(ArgumentError("ssl_cert and ssl_key go together: give both or neither"))
    for f in (api_key_file, ssl_cert, ssl_key)
        isnothing(f) || isfile(f) || throw(ArgumentError("no such file: $f"))
    end
    if !isnothing(api_key_file)
        api_key = chomp(read(api_key_file, String))
        isempty(api_key) && throw(ArgumentError("the API key file $api_key_file is empty"))
    end
    sslconfig = isnothing(ssl_cert) ? nothing : MbedTLS.SSLConfig(ssl_cert, ssl_key)
    return api_key, sslconfig
end

"""
    serve(engine; host = "127.0.0.1", port = 8080, api_key = nothing,
          api_key_file = nothing, ssl_cert = nothing, ssl_key = nothing, ui = nothing, watchdog = WATCHDOG) -> ModelServer

Serve an already loaded model (an [`Engine`](@ref); see the method that loads one), or the
models of a [`Router`](@ref).
"""
function serve(
        engine; host::AbstractString = "127.0.0.1", port::Integer = 8080, api_key = nothing,
        api_key_file = nothing, ssl_cert = nothing, ssl_key = nothing, ui = nothing, watchdog::Real = WATCHDOG,
    )
    api_key, sslconfig = serve_credentials(api_key, api_key_file, ssl_cert, ssl_key)
    root = ui_root(ui)
    worker = Worker(engine; timeout = watchdog)
    http = try
        HTTP.serve!(h -> handle(worker, api_key, root, h), host, port; stream = true, verbose = -1, sslconfig)
    catch
        close(worker.jobs) # stops the worker; the engine stays the caller's
        rethrow()
    end
    return ModelServer(engine, worker, http, String(host), Int(port))
end

# --- command line ---------------------------------------------------------------------------

# glibc's `M_MMAP_THRESHOLD`, and the size from which a host allocation is a mapping of its own.
const M_MMAP_THRESHOLD = Cint(-3)
const MMAP_THRESHOLD = 128 << 10

"""
    fix_mmap_threshold!() -> Bool

Fixes glibc malloc's mmap threshold at `MMAP_THRESHOLD` bytes for the process, and returns whether it did. 128 KiB is
the threshold glibc starts with; setting it stops glibc from raising it, which it otherwise does, to as much as 32 MiB,
as large blocks are freed. An allocation of at least that size that the heap has no free chunk for stays a mapping of
its own, which freeing returns to the system. Under a raised threshold the prompt cache's arrays come from the heap,
which shrinks only at its end: pages freed inside it stay resident, and `malloc_trim` does not release those that took
part in a device copy under ROCm.

Nothing is set, and the result is `false`, where the C library is not glibc, where `MALLOC_MMAP_THRESHOLD_` is in the
environment (the operator's value stands), and where `mallopt` refuses the setting, which is warned about once.
"""
function fix_mmap_threshold!()
    haskey(ENV, "MALLOC_MMAP_THRESHOLD_") && return false
    libc = Base.Libc.Libdl.dlopen("libc.so.6"; throw_error = false)
    isnothing(libc) && return false
    mallopt = Base.Libc.Libdl.dlsym(libc, :mallopt; throw_error = false)
    if isnothing(mallopt) || !isone(ccall(mallopt, Cint, (Cint, Cint), M_MMAP_THRESHOLD, MMAP_THRESHOLD))
        @warn "mallopt(M_MMAP_THRESHOLD, $MMAP_THRESHOLD) is not available or failed; freed prompt cache memory may stay resident" maxlog = 1
        return false
    end
    return true
end

const USAGE = """
usage: anvillm serve MODEL.gguf [options]
       anvillm serve --models-dir DIR [options]

Serve a GGUF model on the GPU with an OpenAI-compatible chat API (/v1/chat/completions,
/v1/models) and an Anthropic-compatible one (/v1/messages). With --models-dir, serve every
model under DIR, one at a time: a request loads the model its "model" field names.

options:
  --models-dir DIR serve the models under DIR (not with MODEL.gguf, --ctx, --alias, --draft,
                   --draft-max, --spec-draft-n-min, --spec-draft-p-min, --spec-draft-p-cum, --spec-draft-sampling, --context-shift, --keep, --expert-cache-mib, --expert-static-mib,
                   --expert-host-mib, --expert-calibration, --loops, --loops-max, --loop-kv, --override-kv; NAME.anvillm.toml beside NAME.gguf
                   sets those per model)
  --host HOST      address to listen on (default 127.0.0.1)
  --port PORT      port to listen on (default 8080)
  --ctx N          context length in tokens (default 32768)
  --chunk N        prompt tokens processed per pass (default 512)
  --alias NAME     model name in the API (default: the file name without extension)
  --api-key KEY    require this key as a bearer token or x-api-key header
  --api-key-file F read the key from file F (not with --api-key)
  --ssl-cert FILE  serve HTTPS with this PEM certificate chain (needs --ssl-key)
  --ssl-key FILE   the certificate's PEM private key (needs --ssl-cert)
  --draft FILE     GGUF file to draft with: the model's next-token-prediction block, or a DFlash drafter
                   (architecture dflash); also -md, --spec-draft-model, --model-draft
  --draft-max N    tokens proposed per step with --draft (default 2, or 1 for a nemochonk model's own head;
                   0 turns speculation off); also
                   --spec-draft-n-max. A DFlash
                   drafter proposes at most its block size less one; more is clamped with a warning
  --spec-draft-n-min N      a DFlash block's drafts are dropped below N (default 0)
  --spec-draft-p-min P      a DFlash block's drafts stop before a token less likely than P (default 0; also --draft-p-min)
  --spec-draft-p-cum P      a DFlash block's drafts stop before the token that takes the product of their
                            probabilities below P (default 0.2 without --spec-draft-p-min, 0 with it)
  --spec-draft-sampling S   greedy or probabilistic: how a DFlash block is proposed under sampling (default greedy)
  --spec-type T    comma-separated speculative types as llama.cpp: draft-mtp (the --draft head), draft-dflash or
                   draft-dflash2 (the --draft DFlash drafter; only the DFLASH2 variant is supported), ngram-simple,
                   ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache (drafts copied from the token history;
                   tried before the drafter, which is optional), draft-loop (a dory2 model's own tokens at one
                   loop, --draft-max per step, default 2; no --draft file; needs --loop-kv per_loop). Without it
                   --draft runs as its file's type
  --spec-ngram-simple-size-n N, --spec-ngram-simple-size-m N, --spec-ngram-simple-min-hits N,
  --spec-ngram-map-k-size-n/-size-m/-min-hits N, --spec-ngram-map-k4v-size-n/-size-m/-min-hits N
                   lookup n-gram, draft m-gram and minimum hits (defaults 12, 48, 1)
  --spec-ngram-mod-n-match N, --spec-ngram-mod-n-min N, --spec-ngram-mod-n-max N  (defaults 24, 48, 64)
  -lcs, --lookup-cache-static FILE   llama.cpp lookup cache of a text corpus for ngram-cache (read only)
  -lcd, --lookup-cache-dynamic FILE  lookup cache ngram-cache loads and saves when the server stops
  --cache-type-k T key cache type: any of llama.cpp's but bf16, such as f16, q8_0, f8_e4m3 or q4_0
                   (default f16; with --models-dir, for every model whose .anvillm.toml does
                   not set cache_type_k)
  --cache-type-v T value cache type, as --cache-type-k; it may differ from the key cache's
  --context-shift  when a reply fills the context, discard old tokens and go on instead of stopping
                   (default off; refused for models whose caches cannot shift: qwen35, qwen35moe,
                   and gemma4 and muse-glimmer unless the context fits their sliding window)
  --no-context-shift  stop with finish_reason length when the context is full (the default)
  --prefill-assistant, --no-prefill-assistant
                   whether a request whose last message is the assistant's continues that message (the default;
                   Qwen, Gemma 4 and Muse Glimmer chat templates) or keeps it as a whole message
  --expert-cache-mib N   keep a mixture-of-experts model's experts in host memory and give them N MiB of
                   device slots, filled as tokens choose experts (default: all experts on the device).
                   Replies are unchanged; needs Julia with 2 or more threads (JULIA_NUM_THREADS=2). Not
                   llama.cpp's --n-cpu-moe, which counts layers; with --models-dir, set
                   expert_cache_mib in the model's .anvillm.toml file
  --expert-static-mib N, --expert-host-mib N   with --expert-cache-mib, hold experts in tiers: N MiB of
                   device slots for the experts --expert-calibration ranks highest (default 0), and N MiB of
                   pinned host memory for the next ones (default 0); the rest are read from the file.
                   Linux only; needs 2 or more Julia threads; --expert-static-mib needs one of the others.
                   With the model's own draft head, its tensors, its state, the speculator's buffers and trail
                   come out of --expert-static-mib: a value above 0 must cover them, and with 0 they are on top
                   of the tiers; --expert-calibration must then count the head with --draft-max drafts per cycle
  --expert-disk-cache-mib N   with the tiers, the MiB of experts read from the file whose pages stay in the page
                   cache, the most recently read (default 2048; 0 drops every read's pages)
  --expert-calibration PATH   a file AnviLLM.write_calibration wrote for this model: the experts' use counts that rank
                   them for the tiers (with --models-dir, set it in the model's .anvillm.toml file)
  --loops N        times a dory2 model runs its loop for a request without num_loops (default: the file's
                   dory2.num_loops)
  --loops-max N    the most loops a dory2 model is sized and loaded for, and the largest num_loops a request may
                   give (default: --loops; at most the file's dory2.loop_conditioning.max_loops)
  --loop-kv M      per_loop or last_loop: whether a dory2 model's recurrent attention keeps a cache per loop or one
                   for every loop (default: the file's dory2.recurrent_kv_cache_mode). The three are refused for
                   other architectures
  --override-kv KEY=TYPE:VALUE,...
                   replace or add metadata entries of the model file before anything reads them; TYPE is int,
                   float, bool or str, and the option may be given more than once (the first override of a key
                   applies). An override of another type than the file's value is refused
                   (e.g. --override-kv tokenizer.ggml.pre=str:inkling2)
  --host-budget-mib N   host memory the expert host tier, --cache-ram and the disk tier's page cache (--expert-disk-cache-mib, at most the disk tier) may take together (default 16384);
                   a model whose three exceed it is refused
  --rope-scaling T  RoPE frequency scaling method: none, linear or yarn (default: the model's, linear when it gives none)
  --rope-scale N   RoPE context scaling factor: frequencies are divided by N (--rope-freq-scale 1/N)
  --rope-freq-base N   RoPE base frequency (default: the model's); not for sliding-window layers
  --rope-freq-scale N  RoPE frequency scaling factor (default: the model's; 0: the model's)
  --yarn-orig-ctx N    YaRN: the model's original context length (default: its `rope.scaling.original_context_length`, else its context length)
  --yarn-ext-factor N  YaRN: extrapolation mix factor (default 1 with --rope-scaling yarn, else 0; negative: the default)
  --yarn-attn-factor N YaRN: attention magnitude factor (the default 1 applies; with a nonzero extrapolation mix the scale sets it, as in llama.cpp)
  --yarn-beta-slow N   YaRN: high correction dimension (default 1)
  --yarn-beta-fast N   YaRN: low correction dimension (default 32)
  --ctx-checkpoints N, -ctxcp N, --swa-checkpoints N
                   context checkpoints kept per model while prompts run (default 32, 0: none), for models whose
                   state cannot roll back by position (recurrent layers, sliding windows): a prompt that
                   changes an early part of a long one continues from the checkpoint before the change
  --checkpoint-min-step N, -cms N
                   tokens between context checkpoints taken during a prompt (default 8192, 0: no minimum)
  --reasoning-budget N
                   tokens a reasoning block may hold (default -1: no limit, 0: end it at once); when the
                   budget is spent the server forces the end of the reasoning. A request's
                   reasoning_budget_tokens (or thinking_budget_tokens) overrides it, -1 meaning this setting
  --reasoning-budget-message MESSAGE
                   text forced before the end of the reasoning when the budget is spent (default none); a
                   request's reasoning_budget_message overrides it
  --cache-ram N, -cram N
                   MiB of host memory for prompts the model is not holding, which a request that shares
                   little with the held prompt saves and later requests restore (default 8192, -1: no limit, 0: none)
  --keep N         tokens kept from the start of the prompt by a context shift (default 0, -1: all of
                   it, the BOS token not counted; a request's n_keep and n_discard override)
  --chat-template-kwargs J  JSON object whose entries are variables of the chat template for every request
                   (a request's own chat_template_kwargs override them); e.g. '{"enable_thinking":false}'
  --grammar G      GBNF grammar that constrains replies to requests that give no grammar, json_schema or
                   response_format (llama.cpp's grammars/ directory has examples)
  --grammar-file F read the grammar from file F
  -j, --json-schema S   JSON schema that constrains replies in the same way
  -jf, --json-schema-file F   read the JSON schema from file F
                   (the last of --grammar, --grammar-file, -j and -jf wins)
  --ui DIR         serve the llama.cpp web UI build in DIR (its dist directory) at /, without an API key
  --watchdog S     exit with status 1 when a request makes no progress for S seconds (default $WATCHDOG)
  --help           show this text
"""

# The entries of a `--chat-template-kwargs` option: the members of a JSON object, as llama.cpp reads
# the value (a JSON array gives its elements under their indices, any other value itself under "").
function cli_template_kwargs(value::AbstractString)
    parsed = try
        JSON.parse(value)
    catch err
        throw(ArgumentError("error while handling argument \"--chat-template-kwargs\": the value is not valid JSON: " * sprint(showerror, err)))
    end
    parsed isa AbstractDict && return JSON.Object{String, Any}(String(k) => v for (k, v) in parsed)
    parsed isa AbstractVector && return JSON.Object{String, Any}(string(i - 1) => v for (i, v) in enumerate(parsed))
    return JSON.Object{String, Any}("" => parsed)
end

# llama.cpp's RoPE scaling options and the `RopeScaling` field each sets (`--rope-scale N` sets the
# frequency scale to 1/N, as `--rope-freq-scale` does, so the last of them wins).
const ROPE_FLAGS = Dict(
    "--rope-scaling" => :rope_scaling, "--rope-scale" => :rope_scale, "--rope-freq-base" => :rope_freq_base,
    "--rope-freq-scale" => :rope_freq_scale, "--yarn-orig-ctx" => :yarn_orig_ctx, "--yarn-ext-factor" => :yarn_ext_factor,
    "--yarn-attn-factor" => :yarn_attn_factor, "--yarn-beta-slow" => :yarn_beta_slow, "--yarn-beta-fast" => :yarn_beta_fast,
)

# Sets the `RopeScaling` field of the option `name` in `args` to `value`, or throws `ArgumentError`. Unlike
# llama.cpp's `std::stof`, a number must be all of the text and finite.
function rope_option!(args::Dict{Symbol, Any}, name::AbstractString, value::AbstractString)
    if name == "--rope-scaling"
        value in ("none", "linear", "yarn") || throw(ArgumentError("$name needs none, linear or yarn, got \"$value\""))
        args[:type] = Symbol(value)
    elseif name == "--yarn-orig-ctx"
        n = tryparse(Int, value)
        (isnothing(n) || n < 0) && throw(ArgumentError("$name needs a non-negative integer, got \"$value\""))
        args[:orig_ctx] = n
    else
        x = tryparse(Float32, value)
        (isnothing(x) || !isfinite(x)) && throw(ArgumentError("$name needs a number, got \"$value\""))
        if name == "--rope-scale"
            x > 0 || throw(ArgumentError("$name needs a positive number, got \"$value\""))
            args[:freq_scale] = 1.0f0 / x
        elseif name in ("--rope-freq-base", "--rope-freq-scale")
            x >= 0 || throw(ArgumentError("$name needs a non-negative number, got \"$value\""))
            args[name == "--rope-freq-base" ? :freq_base : :freq_scale] = x
        else
            args[Symbol(replace(name, "--yarn-" => "", "-" => "_"))] = x
        end
    end
    return args
end

# The constraint of a `--grammar`, `--grammar-file`, `--json-schema` or `--json-schema-file`
# option with `value`, checked now so that a bad one stops the command before the model loads.
# A grammar that names tokens by text (`<token>`) is checked for its syntax only, since the
# vocabulary is not loaded yet.
function cli_constraint(key::Symbol, value::AbstractString)
    if key in (:grammar_file, :json_schema_file)
        isfile(value) || throw(ArgumentError("no such file: $value"))
        value = read(value, String)
    end
    try
        if key in (:grammar, :grammar_file)
            parse_gbnf(value; token_id = _ -> 0)
            return Constraint(value)
        end
        schema = try
            JSON.parse(value)
        catch err
            throw(GrammarError("the JSON schema is not valid JSON: $(sprint(showerror, err))"))
        end
        json_schema_to_gbnf(schema)
        return Constraint(Val(:json_schema), schema)
    catch err
        err isa GrammarError && throw(ArgumentError(err.message))
        rethrow()
    end
end

"""
    parse_serve_args(args) -> (path, options)

Parse the arguments after `serve`; `path` is `nothing` with `--models-dir`. Throws
`ArgumentError` for unknown options, missing values, values that are not numbers, unknown
cache types, `--api-key`
with `--api-key-file`, only one of `--ssl-cert` and `--ssl-key`, a model file with
`--models-dir` or neither, and `--models-dir` with an option for a single model.
"""
function parse_serve_args(args)
    options = Dict{Symbol, Any}()
    path = nothing
    rope_args = Dict{Symbol, Any}()
    flags = Dict("--host" => :host, "--port" => :port, "--ctx" => :ctx, "--chunk" => :chunk, "--alias" => :alias, "--api-key" => :api_key, "--api-key-file" => :api_key_file, "--ssl-cert" => :ssl_cert, "--ssl-key" => :ssl_key, "--draft" => :draft, "--spec-draft-model" => :draft, "-md" => :draft, "--model-draft" => :draft, "--draft-max" => :draft_max, "--spec-draft-n-max" => :draft_max, "--spec-draft-n-min" => :draft_min, "--spec-draft-p-min" => :draft_p_min, "--draft-p-min" => :draft_p_min, "--spec-draft-p-cum" => :draft_p_cum, "--spec-draft-sampling" => :draft_sampling, "--ui" => :ui, "--models-dir" => :models_dir, "--watchdog" => :watchdog, "--cache-type-k" => :cache_type_k, "--cache-type-v" => :cache_type_v, "--grammar" => :grammar, "--grammar-file" => :grammar_file, "--json-schema" => :json_schema, "-j" => :json_schema, "--json-schema-file" => :json_schema_file, "-jf" => :json_schema_file, "--keep" => :keep, "--expert-cache-mib" => :expert_cache_mib, "--expert-static-mib" => :expert_static_mib, "--expert-host-mib" => :expert_host_mib, "--expert-disk-cache-mib" => :expert_disk_cache_mib, "--expert-calibration" => :expert_calibration, "--host-budget-mib" => :host_budget_mib, "--ctx-checkpoints" => :ctx_checkpoints, "--swa-checkpoints" => :ctx_checkpoints, "-ctxcp" => :ctx_checkpoints, "--checkpoint-min-step" => :checkpoint_min_step, "-cms" => :checkpoint_min_step, "--cache-ram" => :cache_ram_mib, "-cram" => :cache_ram_mib, "--reasoning-budget" => :reasoning_budget, "--reasoning-budget-message" => :reasoning_budget_message, "--chat-template-kwargs" => :chat_template_kwargs, "--loops" => :loops, "--loops-max" => :loops_max, "--loop-kv" => :loop_kv, "--override-kv" => :override_kv, ROPE_FLAGS...)
    numeric = (:port, :ctx, :chunk, :draft_max, :watchdog, :expert_cache_mib, :host_budget_mib, :loops, :loops_max)
    lookup_args = Dict{Symbol, Any}()
    # llama.cpp's n-gram flags: the keyword of `AnviLLM.Lookup` is the flag's name with underscores; the sizes are checked there.
    for n in LOOKUP_INT_FLAGS
        flags[n] = Symbol(replace(n[3:end], '-' => '_'))
    end
    flags["--spec-type"] = :spec_type
    for (short, long) in (("-lcs", "--lookup-cache-static"), ("-lcd", "--lookup-cache-dynamic"))
        flags[short] = flags[long] = Symbol(replace(long[3:end], '-' => '_'))
    end
    i = firstindex(args)
    while i <= lastindex(args)
        arg = args[i]
        first(split(arg, '=')) in ("-cmoe", "-ncmoe", "--cpu-moe", "--n-cpu-moe") &&
            throw(ArgumentError("$arg is not supported: it places whole layers' experts on the CPU, while the server offloads every layer's experts behind a device cache of a given size; use --expert-cache-mib N"))
        if startswith(arg, "--") || first(split(arg, '=')) in ("-j", "-jf", "-lcs", "-lcd", "-ctxcp", "-cms", "-cram", "-md")
            parts = split(arg, '='; limit = 2)
            name = parts[1]
            if name in ("--prefill-assistant", "--no-prefill-assistant")
                length(parts) == 1 || throw(ArgumentError("$name takes no value"))
                options[:prefill_assistant] = name == "--prefill-assistant"
                i += 1
                continue
            end
            if name in ("--context-shift", "--no-context-shift")
                length(parts) == 1 || throw(ArgumentError("$name takes no value"))
                options[:context_shift] = name == "--context-shift"
                i += 1
                continue
            end
            haskey(flags, name) || throw(ArgumentError("unknown option $name"))
            if length(parts) == 2
                value = parts[2]
            else
                i < lastindex(args) || throw(ArgumentError("$name needs a value"))
                i += 1
                value = args[i]
            end
            key = flags[name]
            if name in keys(ROPE_FLAGS)
                rope_option!(rope_args, name, value)
            elseif key === :reasoning_budget
                n = tryparse(Int, value)
                (isnothing(n) || !(-1 <= n <= typemax(Int32))) && throw(ArgumentError("$name needs an integer from -1 to $(typemax(Int32)), got \"$value\""))
                options[key] = n
            elseif key === :keep || key === :cache_ram_mib
                n = tryparse(Int, value)
                (isnothing(n) || n < -1) && throw(ArgumentError("$name needs an integer of at least -1, got \"$value\""))
                options[key] = n
            elseif name in LOOKUP_INT_FLAGS
                n = tryparse(Int, value)
                isnothing(n) && throw(ArgumentError("$name needs an integer, got \"$value\""))
                lookup_args[key] = n
            elseif key in (:lookup_cache_static, :lookup_cache_dynamic)
                lookup_args[key] = String(value)
            elseif key in (:expert_static_mib, :expert_host_mib, :expert_disk_cache_mib)
                n = tryparse(Int, value)
                (isnothing(n) || n < 0) && throw(ArgumentError("$name needs a non-negative integer, got \"$value\""))
                options[key] = n
            elseif key === :draft_max # as in llama.cpp, 0 turns speculation off
                n = tryparse(Int, value)
                (isnothing(n) || n < 0) && throw(ArgumentError("$name needs an integer of at least 0, got \"$value\""))
                options[key] = n
            elseif key === :draft_min
                n = tryparse(Int, value)
                (isnothing(n) || n < 0) && throw(ArgumentError("$name needs an integer of at least 0, got \"$value\""))
                options[key] = n
            elseif key in (:draft_p_min, :draft_p_cum)
                x = tryparse(Float64, value)
                (isnothing(x) || !(0 <= x <= 1)) && throw(ArgumentError("$name needs a number from 0 to 1, got \"$value\""))
                options[key] = x
            elseif key === :draft_sampling
                value in ("greedy", "probabilistic") || throw(ArgumentError("$name needs greedy or probabilistic, got \"$value\""))
                options[key] = Symbol(value)
            elseif key in (:ctx_checkpoints, :checkpoint_min_step)
                n = tryparse(Int, value)
                (isnothing(n) || n < 0) && throw(ArgumentError("$name needs a non-negative integer, got \"$value\""))
                options[key] = n
            elseif key in numeric
                n = tryparse(Int, value)
                (isnothing(n) || n < 1) && throw(ArgumentError("$name needs a positive integer, got \"$value\""))
                options[key] = n
            elseif key in (:grammar, :grammar_file, :json_schema, :json_schema_file)
                options[:constraint] = cli_constraint(key, value) # the last of them wins, as in llama.cpp
            elseif key === :loop_kv
                value in ("per_loop", "last_loop") || throw(ArgumentError("$name needs per_loop or last_loop, got \"$value\""))
                options[key] = Symbol(value)
            elseif key === :chat_template_kwargs
                options[key] = cli_template_kwargs(value)
            elseif key === :override_kv
                append!(get!(() -> Pair{String, Any}[], options, key), AnviLLM.parse_override_kv(value))
            elseif key in (:cache_type_k, :cache_type_v)
                cache_format(value)
                options[key] = String(value)
            else
                options[key] = String(value)
            end
        elseif isnothing(path)
            path = arg
        else
            throw(ArgumentError("unexpected argument $arg"))
        end
        i += 1
    end
    if haskey(options, :models_dir)
        isnothing(path) || throw(ArgumentError("give a model file or --models-dir, not both"))
        # The default, as llama.cpp accepts it for any server.
        get(options, :context_shift, true) || delete!(options, :context_shift)
        for (key, flag) in ((:ctx, "--ctx"), (:alias, "--alias"), (:draft, "--draft"), (:draft_max, "--draft-max"), (:draft_min, "--spec-draft-n-min"), (:draft_p_min, "--spec-draft-p-min"), (:draft_p_cum, "--spec-draft-p-cum"), (:draft_sampling, "--spec-draft-sampling"), (:spec_type, "--spec-type"), (:context_shift, "--context-shift"), (:keep, "--keep"), (:expert_cache_mib, "--expert-cache-mib"), (:expert_disk_cache_mib, "--expert-disk-cache-mib"), (:expert_static_mib, "--expert-static-mib"), (:expert_host_mib, "--expert-host-mib"), (:expert_calibration, "--expert-calibration"), (:loops, "--loops"), (:loops_max, "--loops-max"), (:loop_kv, "--loop-kv"), (:override_kv, "--override-kv"))
            haskey(options, key) && throw(ArgumentError("$flag applies to one model; with --models-dir, set it in the model's .anvillm.toml file"))
        end
    else
        isnothing(path) && throw(ArgumentError("serve needs a model file or --models-dir"))
    end
    isempty(rope_args) || (options[:rope] = AnviLLM.RopeScaling(; rope_args...))
    if !isempty(lookup_args)
        haskey(options, :models_dir) && throw(ArgumentError("the n-gram options and lookup caches apply to one model; with --models-dir, set them in the model's .anvillm.toml file"))
        haskey(options, :spec_type) || throw(ArgumentError("the n-gram options and lookup caches need --spec-type"))
        options[:lookup_options] = (; lookup_args...)
    end
    haskey(options, :api_key) && haskey(options, :api_key_file) && throw(ArgumentError("--api-key and --api-key-file exclude each other"))
    haskey(options, :ssl_cert) == haskey(options, :ssl_key) || throw(ArgumentError("--ssl-cert and --ssl-key go together"))
    return path, options
end

"""
    run_cli(args) -> Int

The `anvillm` command: `anvillm serve MODEL.gguf [options]` or `anvillm serve --models-dir DIR
[options]`. Returns the exit status.
"""
function run_cli(args::Vector{String})
    fix_mmap_threshold!()
    if isempty(args) || args[1] in ("--help", "-h", "help")
        print(isempty(args) ? stderr : stdout, USAGE)
        return isempty(args) ? 2 : 0
    end
    args[1] == "serve" || (println(stderr, "anvillm: unknown command $(args[1])\n\n", USAGE); return 2)
    ("--help" in args || "-h" in args) && (print(USAGE); return 0)
    path, options = try
        parse_serve_args(args[2:end])
    catch e
        e isa ArgumentError || rethrow()
        println(stderr, "anvillm: ", e.msg, "\nrun `anvillm --help` for usage")
        return 2
    end
    dir = pop!(options, :models_dir, nothing)
    if isnothing(dir)
        isfile(path) || (println(stderr, "anvillm: no such file: $path"); return 1)
        draft = get(options, :draft, nothing)
        isnothing(draft) || isfile(draft) || (println(stderr, "anvillm: no such file: $draft"); return 1)
        for (key, flag) in ((:draft_max, "--draft-max"), (:draft_min, "--spec-draft-n-min"), (:draft_p_min, "--spec-draft-p-min"), (:draft_p_cum, "--spec-draft-p-cum"), (:draft_sampling, "--spec-draft-sampling"))
            # --draft-max also sets the drafts of --spec-type draft-loop, which has no draft file.
            loop_max = key === :draft_max && AnviLLM.spec_loop_draft(get(options, :spec_type, ""))
            haskey(options, key) && !(key === :draft_max && iszero(options[key])) && !loop_max && isnothing(draft) && (println(stderr, "anvillm: $flag needs --draft"); return 2)
        end
        println(stderr, "loading $path")
    else
        isdir(dir) || (println(stderr, "anvillm: no such directory: $dir"); return 1)
    end
    server = try
        isnothing(dir) ? serve(path; options...) : serve_models(dir; options...)
    catch e
        e isa ArgumentError || rethrow()
        println(stderr, "anvillm: ", e.msg)
        return 2
    end
    scheme = haskey(options, :ssl_cert) ? "https" : "http"
    what = isnothing(dir) ? "\"$(server.engine.alias)\"" : "$(length(server.engine.entries)) models from $dir"
    println(stderr, "serving ", what, " on ", scheme, "://", server.host, ":", server.port, "/v1")
    # SIGTERM exits through the atexit hooks alone, and the exit waits for pending writes.
    atexit(() -> drop_clients!(server.http))
    try
        wait(server)
    catch e
        e isa InterruptException || rethrow()
    finally
        close(server)
    end
    return 0
end
