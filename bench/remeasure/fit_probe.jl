# Device memory of a served model at a given context, against the router's layout, with a
# needle-in-a-haystack request at each length (the protocol of needle.sh, through an Engine in
# this process, greedy, thinking off).
#
#   julia --project=AnviLLMServer bench/remeasure/fit_probe.jl <model.gguf> <draft.gguf|self|none> <draft_max> <ctx|auto> <text> <tokens>...
#
# Prints the free device memory before loading and after, the layout's weights and its states
# at the context, the most device memory in use while the requests ran (sampled every 0.2 s),
# the process's eviction time from `amd-smi process` (time its buffers spent evicted to host
# memory), and one line per request. The engine is closed and the device synchronized before
# the process exits. CACHE (environment) is the key and value cache type, llama.cpp's names,
# one for both or `k,v` (default `f16`).
using AnviLLMServer, AnviLLM, AMDGPU, GGUFForge, Printf
const S = AnviLLMServer

path, draftarg, ndraft, ctxarg, textfile = ARGS[1:5]
lengths = parse.(Int, ARGS[6:end])
draft = draftarg == "none" ? nothing : draftarg == "self" ? path : draftarg
draft_max = isnothing(draft) ? 0 : parse(Int, ndraft)
f = read_gguf(path)
cache_names = split(get(ENV, "CACHE", "f16"), ",")
cache_k, cache_v = S.cache_format(first(cache_names)), S.cache_format(last(cache_names))
# The loop settings the engine resolves (a dory2 model; `nothing` for any other).
_, loops_max, loop_kv = S.loop_settings(f.metadata, nothing, nothing, nothing)
layout = S.memory_layout(f; draft = isnothing(draft) || draft == path ? nothing : read_gguf(draft), draft_max, cache_k, cache_v, loops_max, loop_kv)
trained = Int(S.arch_key(f.metadata, "context_length", 4096))
free0 = S.device_free()
ctx = ctxarg == "auto" ? S.fit_context(free0, layout; margin = S.MARGIN, trained) : parse(Int, ctxarg)
@printf("free before loading %.2f GiB; layout: weights %.2f GiB, states at ctx %d %.2f GiB, margin %.2f GiB\n", free0 / 2^30, layout.weights / 2^30, ctx, S.state_bytes(layout, ctx) / 2^30, S.MARGIN / 2^30)

vram() = parse(Int, readchomp("/sys/class/drm/card1/device/mem_info_vram_used"))
const PEAK = Ref(vram())
const RUN = Ref(true)
sampler = Threads.@spawn while RUN[]
    PEAK[] = max(PEAK[], vram())
    sleep(0.2)
end
function evicted()
    out = readchomp(`amd-smi process`)
    m = match(Regex("PID: $(getpid())\\b[\\s\\S]*?EVICTED_TIME: (\\d+) ms"), out)
    return isnothing(m) ? -1 : parse(Int, m[1])
end

e = S.Engine(path; ctx, draft, draft_max = max(draft_max, 1), cache_k, cache_v)
@printf("loaded: device memory in use %.2f GiB, free %.2f GiB; eviction %d ms\n", vram() / 2^30, S.device_free() / 2^30, evicted())
text = read(textfile, String)
words = ["amber", "basalt", "cedar", "delta", "ember", "falcon", "granite", "harbor", "indigo", "juniper", "kestrel", "lantern", "meadow"]
try
    for (k, T) in enumerate(lengths), depth in (10, 50, 90)
        pass = join(words[mod1.(k * 7 .+ depth .+ (0:2) .* 5, length(words))], " ")
        lines = split(first(text, round(Int, 3.1 * T)), '\n')[1:(end - 1)]
        at = length(lines) * depth ÷ 100
        doc = join([lines[1:at]; "The secret passphrase is $pass."; lines[(at + 1):end]], '\n')
        body = Dict{String, Any}(
            "temperature" => 0, "max_tokens" => 64, "chat_template_kwargs" => Dict("enable_thinking" => false),
            "messages" => [Dict("role" => "user", "content" => doc * "\n\nThe text above contains one sentence of the form \"The secret passphrase is ...\". What is the secret passphrase? Answer with the three words only.")],
        )
        t = @elapsed c = S.complete(e, body, S.gen_spec(body))
        ok = occursin(pass, lowercase(c.reply.content))
        @printf("%d tokens, depth %d%%: %s in %.0f s, peak %.2f GiB, eviction %d ms: %s\n", c.prompt_tokens, depth, ok ? "PASS" : "FAIL", t, PEAK[] / 2^30, evicted(), repr(first(c.reply.content, 60)))
        flush(stdout)
    end
finally
    RUN[] = false
    wait(sampler)
    close(e)
    AMDGPU.synchronize()
end
@printf("peak device memory in use %.2f GiB of %.2f\n", PEAK[] / 2^30, parse(Int, readchomp("/sys/class/drm/card1/device/mem_info_vram_total")) / 2^30)
