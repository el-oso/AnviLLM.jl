# Regenerates test/chat_templates/expected/<template>/<request>.txt from llama.cpp's
# own rendering: for each template, start llama-server with that template, POST every
# body in requests/ to /apply-template, and stop the server again.
#
#   julia --project=AnviLLMServer/test AnviLLMServer/test/chat_templates/generate.jl [template ...]
#
# Templates in FILE_TEMPLATES are rendered by a program linked against llama.cpp instead (see
# generate_offline), with no server and no model.
#
# The template text is read from the GGUF file that carries it (or from content_templates/ for
# the synthetic templates named in CONTENT_TEMPLATES) and handed to llama-server
# with --chat-template-file, so the model that hosts the server only has to share the
# template's tokenizer (BOS/EOS tokens). Hosting a template on a smaller model of the same
# family avoids loading a 15 GB model just to render text. One server runs at a time.

using Downloads, JSON, GGUFForge

# LLAMA_SERVER may be a command with arguments (`llama-cli serve`).
const LLAMA_SERVER = get(ENV, "LLAMA_SERVER", "/home/el_oso/Documents/claude/llama.cpp-v1/build/bin/llama-server")
const MODELS = "/home/el_oso/Documents/claude/ornith15/models"
const PORT = 8099
const CPUS = get(ENV, "LLAMA_CPUS", "0-9")
const NGL = get(ENV, "LLAMA_NGL", "99") # "0" hosts the template on the CPU

# template name => (GGUF file carrying the template, GGUF file hosting the server)
const TEMPLATES = [
    "ornith" => ("Ornith-1.5-9B-Q4_K_M.gguf", "Ornith-1.5-9B-Q4_K_M.gguf"),
    "qwen35" => ("Qwen3.8-27B-pi-Q4_K_M.gguf", "Ornith-1.5-9B-Q4_K_M.gguf"),
    "gemma4" => ("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "gemma4-v2-Q6_K.gguf"),
    "gemma4_v2" => ("gemma4-v2-Q6_K.gguf", "gemma4-v2-Q6_K.gguf"),
    "qwen4" => ("qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", "Ornith-1.5-9B-Q4_K_M.gguf"),
    "muse" => ("muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf", "muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"),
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

function generate(name, template, host_gguf; prefix = "", work_dir = mktempdir())
    template_file = joinpath(work_dir, "$name.jinja")
    write(template_file, template)
    host = joinpath(MODELS, host_gguf)
    log = joinpath(work_dir, "llama-server-$name.log")
    device = NGL == "0" ? `--device none` : ``
    cmd = `taskset -c $CPUS $(split(LLAMA_SERVER)) -m $host -ngl $NGL $device --no-warmup --no-repack -c 4096 --port $PORT --jinja --chat-template-file $template_file`
    proc = run(pipeline(cmd; stdout = log, stderr = log); wait = false)
    try
        wait_healthy(proc, log)
        outdir = joinpath(HERE, "expected", name)
        mkpath(outdir)
        # muse_requests/ holds requests written for the Muse Glimmer template alone.
        dirs = name == "muse" ? ["requests", "muse_requests"] : name == "qwen4" ? ["requests", "qwen4_requests"] : ["requests"]
        for dir in dirs, file in sort(readdir(joinpath(HERE, dir)))
            endswith(file, ".json") && startswith(file, prefix) || continue
            # A request the server refuses is recorded as `ERROR: <message>`.
            prompt = try
                apply_template(read(joinpath(HERE, dir, file), String))
            catch e
                e isa ErrorException && occursin(r"^apply-template returned (400|500)", e.msg) || rethrow()
                "ERROR: " * e.msg
            end
            write(joinpath(outdir, replace(file, ".json" => ".txt")), prompt)
            println(name, "/", file, ": ", ncodeunits(prompt), " bytes")
        end
    finally
        kill(proc)
        wait(proc)
    end
    return
end

# Synthetic templates (content_templates/NAME.jinja) that take message content in each way the
# probe distinguishes; they render the content_* requests only, hosted on the Ornith model.
const CONTENT_TEMPLATES = ["typed_only", "string_only", "string_or_parts", "string_and_typed"]

# Templates kept as files next to this script and rendered without a server or a model: the
# program built from render_oracle.cpp (path in RENDER_ORACLE) applies each request as
# /apply-template does, with an empty BOS. template name => (template file, request directories)
const FILE_TEMPLATES = [
    "glimmer15" => ("muse-glimmer-1.5.jinja", ["requests", "muse_requests", "glimmer15_requests"]),
    "dory2" => ("dory2.jinja", ["requests", "qwen4_requests", "dory2_requests"]),
]

# Writes the chat template carried by a GGUF file to test/chat_templates/<name>.jinja:
#   julia --project=AnviLLMServer/test AnviLLMServer/test/chat_templates/generate.jl extract GGUF NAME
function extract_template(gguf, name)
    write(joinpath(HERE, name * ".jinja"), read_gguf(gguf).metadata["tokenizer.chat_template"])
    return
end

function generate_offline(name, template_file, dirs)
    oracle = get(ENV, "RENDER_ORACLE", "")
    isempty(oracle) && error("set RENDER_ORACLE to the program built from render_oracle.cpp")
    files = [(dir, file) for dir in dirs for file in sort(readdir(joinpath(HERE, dir))) if endswith(file, ".json")]
    input = join((JSON.json(JSON.parsefile(joinpath(HERE, dir, file))) for (dir, file) in files), "\n") * "\n"
    lines = split(chomp(read(pipeline(IOBuffer(input), `$oracle $(joinpath(HERE, template_file))`), String)), '\n')
    length(lines) == length(files) || error("the oracle answered $(length(lines)) of $(length(files)) requests")
    outdir = joinpath(HERE, "expected", name)
    mkpath(outdir)
    for ((dir, file), line) in zip(files, lines)
        r = JSON.parse(line)
        # A request llama.cpp refuses is recorded as `ERROR: <message>`.
        prompt = haskey(r, "error") ? "ERROR: " * r["error"] : r["prompt"]
        write(joinpath(outdir, replace(file, ".json" => ".txt")), prompt)
        println(name, "/", file, ": ", ncodeunits(prompt), " bytes")
    end
    return
end

function main(args)
    if first(args, 1) == ["extract"]
        length(args) == 3 || error("usage: extract GGUF NAME")
        return extract_template(args[2], args[3])
    end
    wanted = isempty(args) ? vcat(first.(TEMPLATES), CONTENT_TEMPLATES, first.(FILE_TEMPLATES)) : args
    for (name, (file, dirs)) in FILE_TEMPLATES
        name in wanted && generate_offline(name, file, dirs)
    end
    for (name, (template_gguf, host_gguf)) in TEMPLATES
        name in wanted || continue
        template = read_gguf(joinpath(MODELS, template_gguf)).metadata["tokenizer.chat_template"]
        generate(name, template, host_gguf)
    end
    for name in CONTENT_TEMPLATES
        name in wanted || continue
        generate(name, read(joinpath(HERE, "..", "content_templates", name * ".jinja"), String), "Ornith-1.5-9B-Q4_K_M.gguf"; prefix = "content_")
    end
    return
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
