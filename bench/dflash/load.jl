# Loads a model, prints 64 greedy tokens of one prompt, and measures prefill and decode speed at 1K context.
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/load.jl MODEL.gguf [OUTDIR]
#
# The text prompt is rendered through the model's chat template and tokenized with the engine's own tokenizer.
# The speed prompt is the first 1024 tokens of src/model.jl, prefilled as one sequence; decode is timed per step
# (each step reads the chosen token back, so it includes the synchronization) after one untimed pass over the
# preceding positions. With OUTDIR, the text prompt's ids and generated ids are written there, one id per line.
using AnviLLM, AnviLLMServer, GGUFForge, AMDGPU, Printf, Statistics

const PROMPT = joinpath(@__DIR__, "..", "nano", "prompts", "dispatch_types_03.txt")
const CORPUS = joinpath(@__DIR__, "..", "..", "src", "model.jl")

function rendered_prompt(f, text)
    md = f.metadata
    tokens = md["tokenizer.ggml.tokens"]
    bos = String(tokens[Int(md["tokenizer.ggml.bos_token_id"]) + 1])
    eos = String(tokens[Int(md["tokenizer.ggml.eos_token_id"]) + 1])
    template = AnviLLMServer.ChatTemplate(String(md["tokenizer.chat_template"]))
    request = Dict{String, Any}("messages" => Any[Dict{String, Any}("role" => "user", "content" => text)])
    ctx = AnviLLMServer.template_context(request; bos_token = bos, eos_token = eos, content_format = AnviLLMServer.content_format(template))
    r = AnviLLMServer.render(template, ctx)
    return startswith(r, bos) ? chop(r; head = ncodeunits(bos), tail = 0) : r
end

vram_used_mb() = parse(Int, match(r"USED_VRAM:\s*(\d+)", read(`amd-smi metric -m`, String))[1])

# The first `n` greedy tokens (0-based ids) after `ids`.
function greedy(m, ids, n)
    st = ModelState(m, ROCArray; nctx = length(ids) + n + 16, chunk = 512)
    prefill!(st, m, ids, 0)
    greedy!(st)
    gen = Int32[]
    for i in 0:(n - 1)
        push!(gen, only(Array(st.row)))
        forward!(st, m, length(ids) + i)
        greedy!(st)
    end
    release!(st)
    return gen
end

function main(path, outdir)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    f = read_gguf(path)
    t0 = time()
    m = load_model(f, ROCArray; nctx = 2048)
    AMDGPU.synchronize()
    @printf("LOAD OK: %.1f s\n", time() - t0)
    @printf("VRAM used after load: %d MB (amd-smi)\n", vram_used_mb())
    flush(stdout)
    tok = GGUFTokenizer(f)

    ids = Int32.(tokenize(tok, rendered_prompt(f, read(PROMPT, String)); parse_special = true, add_special = true))
    gen = greedy(m, ids, 64)
    println("PROMPT tokens: ", length(ids))
    println("TEXT BEGIN\n", detokenize(tok, Int.(gen); special = true), "\nTEXT END")
    println("GEN IDS: ", join(gen, " "))
    if !isnothing(outdir)
        mkpath(outdir)
        write(joinpath(outdir, "prompt_ids.txt"), join(ids, "\n"), "\n")
        write(joinpath(outdir, "gen_ids.txt"), join(gen, "\n"), "\n")
    end
    flush(stdout)

    corpus = Int32.(tokenize(tok, read(CORPUS, String); add_special = false))
    ctx = 1024
    length(corpus) >= ctx || error("corpus has $(length(corpus)) tokens, need $ctx")
    n = 64
    st = ModelState(m, ROCArray; nctx = ctx + 3n + 16, chunk = 512)
    prefill!(st, m, corpus[1:ctx], 0)  # untimed: compiles the prefill kernels
    AMDGPU.synchronize()
    t0 = time()
    prefill!(st, m, corpus[1:ctx], 0)
    AMDGPU.synchronize()
    tp = time() - t0
    @printf("PROMPT SPEED: %d tokens in %.3f s = %.1f tok/s (warm)\n", ctx, tp, ctx / tp)
    greedy!(st)
    for pass in 1:2
        dts = Float64[]
        for i in 0:(n - 1)
            t0 = time_ns()
            forward!(st, m, ctx + (pass - 1) * n + i)
            greedy!(st)
            Array(st.row)
            push!(dts, (time_ns() - t0) / 1.0e9)
        end
        pass == 1 && continue  # pass 1 compiles and records the graphs
        @printf("DECODE SPEED at 1K context (positions %d-%d): median %.2f tok/s (%.3f ms/step), mean %.2f tok/s, min step %.3f ms, max step %.3f ms\n", ctx + n, ctx + 2n - 1, 1 / median(dts), 1000 * median(dts), n / sum(dts), 1000 * minimum(dts), 1000 * maximum(dts))
    end
    @printf("VRAM used after decode: %d MB\n", vram_used_mb())
    release!(st)
    return release!(m)
end

main(ARGS[1], length(ARGS) >= 2 ? ARGS[2] : nothing)
