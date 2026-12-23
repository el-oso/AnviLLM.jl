# Device time per kernel of the target's verify step against plain decoding, on Muse Glimmer 1.5 with a DFlash drafter:
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/verify_kernels.jl TARGET DRAFTER
#
# Three calls, each at depths 300 and 1024 (the positions the calls run at, after a prefill of that many tokens) and
# for T = 1, 4, 8 and 16 chunk positions:
#
#   forward  one `forward!` of a state made without capture
#   prefill  `prefill!` of T tokens with every position's logits, on the same state
#   capture  the same `prefill!` on a state made with `capture = head.target_layers`
#
# Both states are made with `graphs = false`, so every kernel passes through the launch hook of cycle_breakdown.jl.
# Output, from 3 warm calls and then 20 profiled calls with an event pair around every launch:
#
#   DEPTH n                                        before the VERIFY lines of that depth; each profile prints when taken
#   VERIFY T state label launches device_µs        per call, one line per kernel label
#   TOTAL T state launches device_µs               the sum over the labels
#   DIFF depth T state - forward label launches device_µs   `prefill` and `capture` minus `forward`, per label (launches
#                                                  and µs of the call minus those of `forward`), largest |µs| first
#   WALL depth T state graphs_µs                   median wall µs of 20 calls on a state made with graphs (3 warm
#                                                  calls first); only on a backend with graphs
include(joinpath(@__DIR__, "drafter_products.jl"))

# DEPTHS and VERIFY_T are comma lists in the environment.
const DEPTHS = Tuple(parse.(Int, split(get(ENV, "DEPTHS", "300,1024"), ',')))
const VERIFY_T = Tuple(parse.(Int, split(get(ENV, "VERIFY_T", "1,4,8,16"), ',')))
const VERIFY_WARM = 3
const VERIFY_PROFILED = 20

# Launches and device µs per call of each kernel label of `n` calls of `f` with timed launches, as a Dict.
function profile_calls(f, backend, n)
    for _ in 1:VERIFY_WARM
        f()
    end
    KA.synchronize(backend)
    take_events!(backend)
    COUNT[] = true
    PROF[] = true
    try
        for _ in 1:n
            f()
        end
        KA.synchronize(backend)
        d, c = take_events!(backend)
        return Dict(l => (c[l] / n, d[l] / n) for l in keys(d))
    finally
        COUNT[] = false
        PROF[] = false
        empty!(EVENTS)
    end
end

# The call of `state` at position `pos` with `T` chunk positions.
function verify_call(state, st, m, tokens, logits, pos, T)
    state == "forward" && return () -> forward!(st, m, pos)
    return () -> prefill!(st, m, view(tokens, 1:T), pos; logits)
end

function make_state(m, DevArray, head, capture; nctx, graphs)
    chunk = AnviLLM.has_chunk_matmul(KA.get_backend(m.ids0)) ? 512 : AnviLLM.COLS_MAX
    kwargs = capture ? (; capture = head.target_layers) : (;)  # `capture` only where the state is to capture
    return ModelState(m, DevArray; nctx, chunk, graphs, kwargs...)
end

# Whether `ModelState` takes a `capture` keyword.
has_capture() = hasmethod(AnviLLM.build_state, Tuple{AnviLLM.Model, Any}, (:capture,))

# Fixed token ids below `vocab`: the same on every run.
fixed_tokens(vocab, n) = Int32.(mod.(7919 .* (1:n), vocab))

# Runs `states` ("forward" and "prefill" on a state without capture, "capture" on one with) at every depth and T, calling
# `each(depth, T, state, call)` for each. The states are made one at a time and released after use.
function each_call(each, m, head, DevArray, graphs, states, depths, Ts)
    vocab = m.embed.M
    tokens = fixed_tokens(vocab, maximum(Ts))  # host ids: prefill! checks them on the host
    logits = DevArray(zeros(Float32, m.output.w.M * maximum(Ts)))
    fill_tokens = fixed_tokens(vocab, maximum(depths))
    for capture in unique(s == "capture" for s in states)
        st = make_state(m, DevArray, head, capture; nctx = maximum(depths) + maximum(Ts) + 16, graphs)
        try
            for depth in depths
                prefill!(st, m, fill_tokens[1:depth], 0)
                for T in Ts, state in states
                    (state == "capture") == capture || continue
                    each(depth, T, state, verify_call(state, st, m, tokens, logits, depth, T))
                end
            end
        finally
            release!(st)
        end
    end
    return nothing
end

# `a`'s labels against `b`'s: (label, launches, µs) of a minus b, largest |µs| first.
function label_diff(a, b)
    rows = [(l, get(a, l, (0.0, 0.0)) .- get(b, l, (0.0, 0.0))...) for l in union(keys(a), keys(b))]
    return sort!(rows; by = r -> -abs(r[3]))
end

function print_profile(T, state, p)
    for (l, (n, us)) in sort!(collect(p); by = x -> -x[2][2])
        @printf("VERIFY %d %s %s %.1f %.1f\n", T, state, replace(l, ' ' => '@'), n, us)
    end
    @printf("TOTAL %d %s %.1f %.1f\n", T, state, sum(first, values(p); init = 0.0), sum(x -> x[2], values(p); init = 0.0))
    return flush(stdout)
end

function run_verify(m, head, DevArray; depths = DEPTHS, Ts = VERIFY_T)
    backend = KA.get_backend(m.ids0)
    states = has_capture() ? ("forward", "prefill", "capture") : ("forward", "prefill")
    has_capture() || println("SKIP capture: ModelState has no capture keyword")
    profiles = Dict{Tuple{Int, Int, String}, Dict{String, Tuple{Float64, Float64}}}()
    shown = Ref(0)
    each_call(m, head, DevArray, false, states, depths, Ts) do depth, T, state, call
        shown[] == depth || (println("DEPTH ", depth); shown[] = depth)
        p = profiles[(depth, T, state)] = profile_calls(call, backend, VERIFY_PROFILED)
        print_profile(T, state, p)
    end
    for depth in depths, T in Ts, state in filter(!=("forward"), states)
        for (l, n, us) in label_diff(profiles[(depth, T, state)], profiles[(depth, T, "forward")])
            @printf("DIFF %d %d %s - forward %s %.1f %.1f\n", depth, T, state, replace(l, ' ' => '@'), n, us)
        end
    end
    flush(stdout)
    AnviLLM.has_graphs(backend) || return nothing
    each_call(m, head, DevArray, true, states, depths, Ts) do depth, T, state, call
        @printf("WALL %d %d %s %.1f\n", depth, T, state, time_us(call, backend; warm = VERIFY_WARM, reps = VERIFY_PROFILED))
        flush(stdout)
    end
    return nothing
end

function main(target, drafter)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    f, m = load_target(target, 64)
    head = load_dflash(read_gguf(drafter), ROCArray, m)
    AMDGPU.synchronize()
    report("after loading the drafter")
    run_verify(m, head, ROCArray)
    release!(head)
    release!(m)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
