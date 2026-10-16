# Regenerates test/chat_templates/expected/<template>/<request>.txt from llama.cpp's
# own rendering: for each template, start llama-server with that template, POST every
# body in requests/ to /apply-template, and stop the server again.
#
#   julia --project=AnviLLMServer/test AnviLLMServer/test/chat_templates/generate.jl [template ...]
#
# The template text is read from the GGUF file that carries it and handed to llama-server
# with --chat-template-file, so the model that hosts the server only has to share the
# template's tokenizer (BOS/EOS tokens). Hosting a template on a smaller model of the same
# family avoids loading a 15 GB model just to render text. One server runs at a time.

using Downloads, JSON, GGUFForge

const LLAMA_SERVER = "/home/el_oso/Documents/claude/llama.cpp/build/bin/llama-server"
const MODELS = "/home/el_oso/Documents/claude/ornith15/models"
const PORT = 8099
const CPUS = "0-9"

# template name => (GGUF file carrying the template, GGUF file hosting the server)
const TEMPLATES = [
    "ornith" => ("Ornith-1.5-9B-Q4_K_M.gguf", "Ornith-1.5-9B-Q4_K_M.gguf"),
    "qwen35" => ("Qwen3.8-27B-pi-Q4_K_M.gguf", "Ornith-1.5-9B-Q4_K_M.gguf"),
    "gemma4" => ("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "gemma4-v2-Q6_K.gguf"),
    "gemma4_v2" => ("gemma4-v2-Q6_K.gguf", "gemma4-v2-Q6_K.gguf"),
]

const HERE = @__DIR__

function wait_healthy(proc, log; timeout = 600)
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

function apply_template(body::String)
    out = IOBuffer()
    resp = Downloads.request(
        "http://127.0.0.1:$PORT/apply-template"; method = "POST",
        headers = ["Content-Type" => "application/json"],
        input = IOBuffer(body), output = out,
    )
    text = String(take!(out))
    resp.status == 200 || error("apply-template returned $(resp.status): $text")
    return JSON.parse(text)["prompt"]::String
end

function generate(name, template_gguf, host_gguf; work_dir = mktempdir())
    template = read_gguf(joinpath(MODELS, template_gguf)).metadata["tokenizer.chat_template"]
    template_file = joinpath(work_dir, "$name.jinja")
    write(template_file, template)
    host = joinpath(MODELS, host_gguf)
    log = joinpath(work_dir, "llama-server-$name.log")
    cmd = `taskset -c $CPUS $LLAMA_SERVER -m $host -ngl 99 -c 4096 --port $PORT --jinja --chat-template-file $template_file`
    proc = run(pipeline(cmd; stdout = log, stderr = log); wait = false)
    try
        wait_healthy(proc, log)
        outdir = joinpath(HERE, "expected", name)
        mkpath(outdir)
        for file in sort(readdir(joinpath(HERE, "requests")))
            endswith(file, ".json") || continue
            prompt = apply_template(read(joinpath(HERE, "requests", file), String))
            write(joinpath(outdir, replace(file, ".json" => ".txt")), prompt)
            println(name, "/", file, ": ", ncodeunits(prompt), " bytes")
        end
    finally
        kill(proc)
        wait(proc)
    end
    return
end

function main(args)
    wanted = isempty(args) ? first.(TEMPLATES) : args
    for (name, (template_gguf, host_gguf)) in TEMPLATES
        name in wanted && generate(name, template_gguf, host_gguf)
    end
    return
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
