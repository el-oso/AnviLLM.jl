# Regenerates cases.json: the grammar, triggers, preserved tokens and thinking tags llama.cpp
# (common_chat_templates_apply, as the server calls it) makes for each tool set, tool choice and
# parallel setting, for four chat templates of its models/templates directory, and the
# `supports_parallel_tool_calls` capability it finds in every template of that directory.
#
#   julia --project=AnviLLMServer/test AnviLLMServer/test/tool_grammars/generate.jl ORACLE TEMPLATES_DIR
#
# ORACLE is the program built from oracle.cpp (see the build line there); TEMPLATES_DIR is
# llama.cpp's models/templates.
#
# The entries of cases.json come from two llama.cpp versions. The "muse" entries are from
# 1e7cca68, whose Muse grammar is not lazy; the others are older, and 1e7cca68 makes other
# grammars for them, which the server does not follow.
# To refresh the "muse" entries alone, run this with 1e7cca68 and keep the other entries.

using JSON

# Tool sets, as JSON text, named for what they exercise.
const TOOL_SETS = [
    "weather" => """[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"location":{"type":"string"},"days":{"type":"integer"}},"required":["location"]}}}]""",
    "no_parameters" => """[{"type":"function","function":{"name":"ping"}},{"type":"function","function":{"name":"pong","parameters":{}}},{"type":"function","function":{"name":"pang","parameters":{"type":"object","properties":{}}}}]""",
    "all_types" => """[{"type":"function","function":{"name":"search","description":"Search","parameters":{"type":"object","properties":{
        "query":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":50},"ratio":{"type":"number"},"strict":{"type":"boolean"},
        "tags":{"type":"array","items":{"type":"string"}},"filter":{"type":"object","properties":{"since":{"type":"string"},"n":{"type":"integer"}},"required":["since"]},
        "mode":{"type":"string","enum":["fast","exact"]},"note":{"type":["string","null"]},"anything":{},"pair":{"type":"array","prefixItems":[{"type":"integer"},{"type":"string"}]}},
        "required":["query","limit","tags","mode"]}}}]""",
    "two_tools" => """[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
        {"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"append":{"type":"boolean"}},"required":["path","content"]}}}]""",
    "many_required" => """[{"type":"function","function":{"name":"wide","parameters":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"},"c":{"type":"string"},"d":{"type":"number"},"e":{"type":"string"},"f":{"type":"boolean"},"g":{"type":"string"}},"required":["a","b","c","d","e","f","g"]}}},
        {"type":"function","function":{"name":"mid","parameters":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"},"c":{"type":"string"}},"required":["a","b","c"]}}}]""",
    "refs_and_unions" => """[{"type":"function","function":{"name":"plan","parameters":{"type":"object","\$defs":{"step":{"type":"object","properties":{"action":{"type":"string"},"args":{"type":"array","items":{"type":"string"}}},"required":["action"]}},
        "properties":{"steps":{"type":"array","items":{"\$ref":"#/\$defs/step"}},"first":{"\$ref":"#/\$defs/step"},"choice":{"anyOf":[{"type":"integer"},{"type":"string"},{"type":"object","properties":{"k":{"type":"string"}}}]},"strict":{"type":"object","properties":{"x":{"type":"integer"}},"additionalProperties":false},"free":{"type":"object","additionalProperties":{"type":"integer"}}},"required":["steps"]}}}]""",
    "odd_keys" => """[{"type":"function","function":{"name":"odd","parameters":{"type":"object","properties":{"my-key":{"type":"string"},"1st":{"type":"integer"},"quote'd":{"type":"string"},"x y":{"type":"string"},"Zed":{"type":"string"},"alpha":{"type":"string"},"a:b":{"type":"string"}},"required":["my-key","1st","Zed"]}}}]""",
    "string_forms" => """[{"type":"function","function":{"name":"fmt","parameters":{"type":"object","properties":{"id":{"type":"string","format":"uuid"},"when":{"type":"string","format":"date-time"},"code":{"type":"string","pattern":"^[A-Z]{3}[0-9]+\$"},"short":{"type":"string","minLength":2,"maxLength":5},"either":{"type":["string","integer"]},"blob":{"type":["object","string"]},"maybe":{"type":["boolean","null"]},"c":{"const":"fixed"}},"required":["id","code"]}}}]""",
    "unicode_name" => """[{"type":"function","function":{"name":"café.look-up","parameters":{"type":"object","properties":{"città":{"type":"string"},"数":{"type":"integer"}},"required":["città"]}}}]""",
    "bad_type" => """[{"type":"function","function":{"name":"broken","parameters":{"type":"nope"}}}]""",
    "not_an_object" => """[{"type":"function","function":{"name":"scalar","parameters":{"type":"string"}}}]""",
    "bad_ref" => """[{"type":"function","function":{"name":"dangling","parameters":{"type":"object","properties":{"a":{"\$ref":"http://example.com/x"}}}}}]""",
]

const TEMPLATES = [
    "qwen35" => "Qwen3.5-4B.jinja",
    "qwen_coder" => "Qwen3-Coder.jinja",
    "gemma4" => "google-gemma-4-31B-it.jinja",
    "muse" => "muse-glimmer.jinja",
]

function run_oracle(oracle, template, requests)
    input = join((JSON.json(r) for r in requests), "\n") * "\n"
    out = read(pipeline(IOBuffer(input), `$oracle $template`), String)
    return [JSON.parse(l) for l in split(chomp(out), '\n')]
end

function main(oracle, dir)
    cases = []
    for (key, file) in TEMPLATES
        requests, meta = [], []
        for (set, text) in TOOL_SETS, choice in ("auto", "required", "none"), parallel in (true, false)
            choice == "none" && !parallel && continue
            push!(requests, Dict("tools" => JSON.parse(text), "tool_choice" => choice, "parallel_tool_calls" => parallel))
            push!(meta, (set, choice, parallel, text))
        end
        results = run_oracle(oracle, joinpath(dir, file), requests)
        for ((set, choice, parallel, text), result) in zip(meta, results)
            push!(
                cases, Dict(
                    "template" => key, "set" => set, "tools" => JSON.parse(text), "tool_choice" => choice,
                    "parallel_tool_calls" => parallel, "expected" => result,
                )
            )
        end
        println(key, ": ", length(results), " cases")
    end
    open(joinpath(@__DIR__, "cases.json"), "w") do io
        JSON.json(io, cases; pretty = 1)
    end
    # The parallel-call capability of every template of the directory.
    names = sort!(filter(f -> endswith(f, ".jinja"), readdir(dir)))
    open(joinpath(@__DIR__, "parallel_caps.tsv"), "w") do io
        for name in names
            r = only(run_oracle(oracle, joinpath(dir, name), [Dict("tool_choice" => "auto")]))
            haskey(r, "error") && continue
            println(io, name, '\t', r["supports_parallel_tool_calls"])
        end
    end
    return
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS...)
