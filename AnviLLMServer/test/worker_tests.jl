@testmodule SlowServer begin
    using AnviLLMServer, HTTP, JSON, Sockets
    const S = AnviLLMServer

    # A stand-in engine that runs a prompt of `chunks` chunks and then generates `piece` per
    # token, `delay` seconds apiece, reporting progress as `Engine` does. With `stuck`, it
    # stops after the prompt without progress. `cancelled` is where a cancellation ended it.
    mutable struct SlowEngine
        const alias::String
        const defaults::Dict{String, Any}
        const lock::ReentrantLock
        chunks::Int
        delay::Float64
        piece::String
        stuck::Bool
        @atomic tokens::Int
        @atomic cancelled::Union{Nothing, Symbol}
        @atomic closed::Bool
    end
    SlowEngine(id; chunks = 0, delay = 0.002, piece = "word ", stuck = false) =
        SlowEngine(id, Dict{String, Any}(), ReentrantLock(), chunks, delay, piece, stuck, 0, nothing, false)

    S.model_info(e::SlowEngine) = (; keep = 0, alias = e.alias, path = "/m/$(e.alias).gguf", nctx = 4096, template = "", bos = "", eos = "", cache_types = ("f16", "f16"), speculative = false, sampling = S.SamplingParams())
    Base.close(e::SlowEngine) = (@atomic e.closed = true; nothing)

    function S.complete(e::SlowEngine, body, spec; on_start = identity, on_prefill = identity, on_reply = identity, on_chunk = identity)
        return lock(e.lock) do
            phase = :prompt
            try
                on_start(3)
                for c in 1:e.chunks
                    sleep(e.delay)
                    S.progress!()
                    on_chunk(c)
                end
                phase = :reply
                n = spec.max_tokens > 0 ? spec.max_tokens : typemax(Int)
                buf = IOBuffer()
                generated = 0
                while generated < n
                    e.stuck ? sleep(3600) : sleep(e.delay)
                    S.progress!()
                    generated += 1
                    @atomic e.tokens += 1
                    print(buf, e.piece)
                    on_reply(S.parse_reply(S.PlainReply(), "", String(buf.data[1:buf.size]), spec.tools, true))
                end
                text = String(take!(buf))
                S.Completion(S.parse_reply(S.PlainReply(), "", text, spec.tools, false), :length, nothing, 3, generated, 3)
            catch err
                err isa S.Cancelled && @atomic e.cancelled = phase
                rethrow()
            end
        end
    end

    entry(id) = S.ModelEntry(id, String[], "/m/$id.gguf", "qwen35", nothing, 0, nothing, 65536, S.MemoryLayout(2^30, 1024, 2^20), Dict{String, Any}(), nothing, S.AnviLLM.F16Format(), S.AnviLLM.F16Format(), nothing, false, 0, nothing)

    function free_port()
        l = Sockets.listen(IPv4("127.0.0.1"), 0)
        p = Int(getsockname(l)[2])
        close(l)
        return p
    end

    const CERT = let dir = mktempdir()
        crt, key = joinpath(dir, "s.crt"), joinpath(dir, "s.key")
        run(pipeline(`openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj /CN=localhost -addext subjectAltName=DNS:localhost,IP:127.0.0.1 -keyout $key -out $crt`; stderr = devnull))
        (; crt, key)
    end

    """
        start(; tls, router = true, watchdog = 300, engine...) -> (server, url, engines, loads)

    Serves `SlowEngine`s: in router mode models `a` and `b` (`loads` lists the loads, `engines`
    holds each model's engine), else one engine `a`.
    """
    function start(; tls::Bool, router::Bool = true, watchdog = 300, kw...)
        engines, loads = Dict{String, SlowEngine}(), String[]
        backend = if router
            S.Router([entry("a"), entry("b")], e -> (push!(loads, e.id); engines[e.id] = SlowEngine(e.id; kw...)); log = devnull)
        else
            engines["a"] = SlowEngine("a"; kw...)
        end
        port = free_port()
        ssl = tls ? (; ssl_cert = CERT.crt, ssl_key = CERT.key) : (;)
        server = S.serve(backend; port, api_key = "k", watchdog, ssl...)
        return server, "$(tls ? "https" : "http")://127.0.0.1:$port", engines, loads
    end

    const AUTH = ["Authorization" => "Bearer k", "Content-Type" => "application/json"]
    chat(model; stream = false, max_tokens = nothing) = Dict{String, Any}(
        "model" => model, "stream" => stream, "messages" => [Dict("role" => "user", "content" => "hi")],
        (isnothing(max_tokens) ? () : ("max_tokens" => max_tokens,))...,
    )
    post(url, body) = HTTP.post(url * "/v1/chat/completions", AUTH, JSON.json(body); require_ssl_verification = false, retry = false, status_exception = false)

    # A curl process that sends `body` and reads the reply as it comes.
    client(url, body) = run(
        pipeline(`curl -sk -N -H "Authorization: Bearer k" -H "Content-Type: application/json" -d $(JSON.json(body)) $url/v1/chat/completions`; stdout = devnull, stderr = devnull);
        wait = false,
    )
    const SIGSTOP = 19 # Linux: the client stops reading but keeps its connection open

    function until(f; timeout = 30)
        t = time()
        while time() - t < timeout
            f() && return true
            sleep(0.05)
        end
        return false
    end
end

@testitem "worker: a client that leaves ends its request, and the next one runs" setup = [SlowServer] begin
    using .SlowServer: start, chat, post, client, until
    import JSON

    for tls in (false, true), router in (true, false)
        server, url, engines, loads = start(; tls, router)
        try
            # Streaming, killed while the reply streams.
            p = client(url, chat("a"; stream = true))
            @test until(() -> haskey(engines, "a") && (@atomic engines["a"].tokens) > 20)
            kill(p, Base.SIGKILL)
            e = engines["a"]
            @test until(() -> (@atomic e.cancelled) === :reply)
            n = @atomic e.tokens
            sleep(0.3)
            @test (@atomic e.tokens) == n # it ended there
            # Not streaming, killed while the reply is generated: seen by watching the connection.
            @atomic e.cancelled = nothing
            p = client(url, chat("a"))
            @test until(() -> (@atomic e.tokens) > n + 20)
            kill(p, Base.SIGKILL)
            @test until(() -> (@atomic e.cancelled) === :reply)
            # The next request, for another model in router mode, is answered.
            x = post(url, chat(router ? "b" : "a"; max_tokens = 3))
            @test x.status == 200
            @test JSON.parse(String(x.body))["choices"][1]["message"]["content"] == "word word word "
            router && @test loads == ["a", "b"] && (@atomic e.closed)
            # Again on the same connection, which the first request's watch reads from too.
            @test post(url, chat(router ? "b" : "a"; max_tokens = 2)).status == 200
        finally
            close(server)
        end
    end
end

@testitem "worker: a client that leaves during the prompt ends it after the chunk" setup = [SlowServer] begin
    using .SlowServer: start, chat, client, until

    for tls in (false, true)
        server, url, engines, _ = start(; tls, chunks = 10_000, delay = 0.01)
        try
            p = client(url, chat("a"; stream = true))
            @test until(() -> haskey(engines, "a"))
            sleep(1)
            kill(p, Base.SIGKILL)
            @test until(() -> (@atomic engines["a"].cancelled) === :prompt; timeout = 5)
            @test iszero(@atomic engines["a"].tokens)
        finally
            close(server)
        end
    end
end

@testitem "worker: a queued request whose client left never loads its model" setup = [SlowServer] begin
    using .SlowServer: start, chat, client, until

    server, url, engines, loads = start(; tls = false)
    try
        first = client(url, chat("a"; stream = true))
        @test until(() -> haskey(engines, "a") && (@atomic engines["a"].tokens) > 5)
        queued = client(url, chat("b"))
        @test until(() -> Base.n_avail(server.worker.jobs) == 1)
        kill(queued, Base.SIGKILL)
        sleep(0.5) # the queued job's cancellation lands before the running one ends
        kill(first, Base.SIGKILL)
        @test until(() -> iszero(Base.n_avail(server.worker.jobs)) && isnothing(@atomic server.worker.job))
        @test loads == ["a"]
    finally
        close(server)
    end
end

@testitem "worker: a client that stops reading is dropped, and shutdown does not wait for it" setup = [SlowServer] begin
    using .SlowServer: start, chat, post, client, until, SIGSTOP

    for tls in (false, true)
        # Large pieces fill the connection's buffers in about a second.
        kw = (; piece = "x"^16384, delay = 0.001)
        # The same requests under the default watchdog first: compiling them in a fresh process
        # takes longer than 2 s without progress, which would end the process.
        server, url, engines, _ = start(; tls, kw...)
        try
            @test post(url, chat("a"; max_tokens = 1)).status == 200
            p = client(url, chat("a"; stream = true))
            @test until(() -> (@atomic engines["a"].tokens) > 5)
            kill(p, Base.SIGKILL)
            @test until(() -> (@atomic engines["a"].cancelled) === :reply)
        finally
            close(server)
        end
        server, url, engines, _ = start(; tls, watchdog = 2, kw...)
        try
            p = client(url, chat("a"; stream = true))
            @test until(() -> haskey(engines, "a") && (@atomic engines["a"].tokens) > 5)
            kill(p, SIGSTOP)
            # Dropped once a write has waited for the watchdog's 2 s; the job ends.
            @test until(() -> (@atomic engines["a"].cancelled) === :reply)
            @test post(url, chat("a"; max_tokens = 1)).status == 200
            # A second stopped client, then shutdown while its write waits.
            @atomic engines["a"].cancelled = nothing
            q = client(url, chat("a"; stream = true))
            @test until(() -> (@atomic engines["a"].tokens) > 50)
            kill(q, SIGSTOP)
            sleep(1)
            t = @async close(server)
            @test until(() -> istaskdone(t); timeout = 10)
            @test (@atomic engines["a"].closed)
            kill(p, Base.SIGKILL)
            kill(q, Base.SIGKILL)
        finally
            istaskdone(server.worker.task) || close(server)
        end
    end
end

@testitem "worker: the watchdog reports a job that makes no progress" setup = [SlowServer] begin
    using AnviLLMServer
    const S = AnviLLMServer

    stalls = Channel{Any}(Inf)
    w = S.Worker(nothing; timeout = 1, on_stall = (w, job, idle) -> put!(stalls, (job.what, idle)))
    S.submit!(_ -> foreach(_ -> (sleep(0.2); S.progress!()), 1:10), w, "steady")
    S.submit!(_ -> sleep(3), w, "stuck")
    what, idle = take!(stalls)
    @test what == "stuck" && 1 < idle < 3
    close(w.jobs)
    wait(w.task)

    # The default stops the process with status 1, after printing the job and the worker's stack.
    script = """
    using AnviLLMServer
    w = AnviLLMServer.Worker(nothing; timeout = 1)
    stuck_in_this_function() = sleep(60)
    AnviLLMServer.submit!(_ -> stuck_in_this_function(), w, "stuck job")
    sleep(60)
    """
    err = Pipe()
    p = run(pipeline(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`; stderr = err); wait = false)
    close(err.in)
    log = read(err, String)
    wait(p)
    @test p.exitcode == 1
    @test occursin("watchdog: no progress for", log) && occursin("\"stuck job\"", log)
    @test occursin("stuck_in_this_function", log)
end

@testitem "worker: the kernel fails a write that the client leaves unacknowledged" begin
    using AnviLLMServer, HTTP, Sockets
    const S = AnviLLMServer

    if !Sys.islinux()
        @info "skipping: TCP_USER_TIMEOUT is Linux's"
    else
        # Writes to a client that never reads, with and without the bound: the time from the
        # last write that completed to the one that failed, or `nothing` if none failed.
        function stalled_write(bound)
            l = listen(IPv4("127.0.0.1"), 0)
            client = connect(IPv4("127.0.0.1"), Int(getsockname(l)[2]))
            server = accept(l)
            isnothing(bound) || S.bound_unacked!(HTTP.Connection(server), bound)
            last = Ref(time())
            writer = @async try
                while true
                    write(server, zeros(UInt8, 1 << 16))
                    last[] = time()
                end
            catch err
                err
            end
            for _ in 1:150
                istaskdone(writer) && break
                sleep(0.1)
            end
            result = istaskdone(writer) ? (fetch(writer), time() - last[]) : nothing
            close(client)
            close(l)
            # Unblocks the write that is still waiting, so that `close` does not wait for it.
            ccall(:shutdown, Cint, (Cint, Cint), Base._fd(server), 2)
            wait(writer)
            close(server)
            return result
        end
        err, stalled = stalled_write(1)
        @test err isa Base.IOError && err.code == Base.UV_ETIMEDOUT
        @test 1 <= stalled < 15
        @test isnothing(stalled_write(nothing)) # still waiting after 15 s without the bound
    end
end
