# Regenerates cases.json: raw Muse Glimmer reply texts with the message llama.cpp's parser
# (common_chat_peg_parse for the template in models/templates/muse-glimmer-1.5.jinja) makes of each.
#
#   julia --project=AnviLLMServer/test AnviLLMServer/test/muse_replies/generate.jl ORACLE TEMPLATE
#
# ORACLE is the program built from oracle.cpp, linked against a llama.cpp checkout's
# libllama-common (see the build line in oracle.cpp); TEMPLATE is the template file. A case with
# `prefixes` is parsed at every prefix of its text (a streamed reply) and `expected` is the list
# of those messages; otherwise `expected` is the message for the whole text. An `expected`
# entry `{"error": ...}` means llama.cpp rejects the text.

using JSON

const CALL_WEATHER = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"location\">Paris, FR</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
const CALL_RUN = "<atem:function_calls>\n<atem:invoke name=\"run\">\n<atem:parameter name=\"cmd\">echo \"hi\"\nls -la</atem:parameter>\n<atem:parameter name=\"opts\">{\"a\": [1, 2.5e3, -3], \"b\": {\"c\": null, \"d\": \"x\\u00e9\\n\"}, \"e\": true}</atem:parameter>\n<atem:parameter name=\"flags\">[\"-x\", \"-y\"]</atem:parameter>\n<atem:parameter name=\"dry\">false</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
const CALL_NOARGS = "<atem:function_calls>\n<atem:invoke name=\"ping\">\n</atem:invoke>\n</atem:function_calls>"

tool(name, props) = Dict("type" => "function", "function" => Dict("name" => name, "description" => "", "parameters" => Dict("type" => "object", "properties" => props)))

const TOOLS = [
    tool("get_weather", Dict("location" => Dict("type" => "string"), "days" => Dict("type" => "integer"))),
    tool(
        "run", Dict(
            "cmd" => Dict("type" => "string"), "opts" => Dict("type" => "object"), "flags" => Dict("type" => "array"),
            "dry" => Dict("type" => "boolean"),
        )
    ),
    tool("ping", Dict()),
]

# The tools of llama.cpp's tests/test-chat.cpp.
const ARG = Dict("type" => "integer", "description" => "The arg.")
const SPECIAL_TOOLS = [
    tool("special_function", Dict("arg1" => ARG)),
    tool("special_function_with_opt", Dict("arg1" => ARG, "arg2" => Dict("type" => "integer", "description" => "The optional arg."))),
]
const CALL_SPECIAL = "<atem:function_calls>\n<atem:invoke name=\"special_function\">\n<atem:parameter name=\"arg1\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
const CALL_SPECIAL_OPT = "<atem:function_calls>\n<atem:invoke name=\"special_function_with_opt\">\n<atem:parameter name=\"arg1\">1</atem:parameter>\n<atem:parameter name=\"arg2\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"

const THINK = " to=self<|message|>The user wants the weather.<|eom|><|start|>assistant"

# name, text, tools given, tool_choice, every prefix
const CASES = [
    ("reasoning only", " to=self<|message|>Let me think about it.", TOOLS, "auto", false),
    ("reasoning then answer", THINK * " to=user<|message|>It is sunny.\nEnjoy!", TOOLS, "auto", false),
    ("answer without recipient", "<|message|>Hello, world!", TOOLS, "auto", false),
    ("answer closed by eot", " to=user<|message|>Hello<|eot|>", TOOLS, "auto", false),
    ("answer without tools", THINK * " to=user<|message|>It is sunny.", [], "auto", false),
    ("one call", THINK * " to=get_weather<|message|>" * CALL_WEATHER, TOOLS, "auto", true),
    ("two calls", THINK * " to=get_weather<|message|>" * CALL_WEATHER * "<|eom|><|start|>assistant to=run<|message|>" * CALL_RUN, TOOLS, "auto", true),
    ("call without arguments", " to=ping<|message|>" * CALL_NOARGS, TOOLS, "auto", true),
    ("answer then call", " to=user<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|>" * CALL_WEATHER, TOOLS, "auto", true),
    ("markup quoted in an answer", " to=user<|message|>Write it like\n" * CALL_WEATHER * "\nthat.", TOOLS, "auto", false),
    ("markup in reasoning", " to=self<|message|>Maybe " * CALL_WEATHER * " here<|eom|><|start|>assistant to=user<|message|>Hi", TOOLS, "auto", false),
    ("several reasoning messages", " to=self<|message|>One.<|eom|><|start|>assistant to=self<|message|>Two.<|eom|><|start|>assistant to=user<|message|>Done.", TOOLS, "auto", false),
    ("blank reasoning", " to=self<|message|>\n<|eom|><|start|>assistant to=user<|message|>Hi", TOOLS, "auto", false),
    ("text after the call", " to=ping<|message|>" * CALL_NOARGS * "\nignored text", TOOLS, "auto", false),
    ("second answer ignored", " to=user<|message|>First.<|eom|><|start|>assistant to=user<|message|>Second.", TOOLS, "auto", false),
    ("unterminated answer", " to=user<|message|>It is sun<|e", TOOLS, "auto", false),
    ("call cut in a string value", " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"location\">Par", TOOLS, "auto", false),
    ("call cut in a number", " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"days\">12", TOOLS, "auto", false),
    ("string parameter that looks like JSON", " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"location\">123</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", TOOLS, "auto", false),
    ("unicode and escapes in a string", " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"location\">Zürich \"x\" \\ \t 日本</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", TOOLS, "auto", true),
    ("tool_choice none", " to=get_weather<|message|>" * CALL_WEATHER, TOOLS, "none", false),
    ("unknown tool", " to=nope<|message|><atem:function_calls>\n<atem:invoke name=\"nope\">\n</atem:invoke>\n</atem:function_calls>", TOOLS, "auto", false),
    ("unknown parameter", " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">x</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", TOOLS, "auto", false),
    ("invalid JSON value", " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"days\">three</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", TOOLS, "auto", false),
    ("text before any message", "Hello there", TOOLS, "auto", false),
    ("recipient other than user", " to=somebody<|message|>Hi", [], "auto", false),
    ("call to a recipient other than the tool", " to=run<|message|>" * CALL_WEATHER, TOOLS, "auto", false),
    # Commentary is content the user sees; it may come before or among reasoning messages.
    ("commentary then answer", " to=commentary<|message|>Hello, world!\nWhat's up?<|eom|><|start|>assistant to=user<|message|>Done!", [], "auto", false),
    ("commentary then call", " to=commentary<|message|>Let me look that up.<|eom|><|start|>assistant to=get_weather<|message|>" * CALL_WEATHER, TOOLS, "auto", true),
    ("reasoning, commentary, answer", " to=self<|message|>Thinking.<|eom|><|start|>assistant to=commentary<|message|>Working on it.<|eom|><|start|>assistant to=user<|message|>Hello!", TOOLS, "auto", true),
    ("commentary between reasoning", " to=self<|message|>One.<|eom|><|start|>assistant to=commentary<|message|>Still here.<|eom|><|start|>assistant to=self<|message|>Two.<|eom|><|start|>assistant to=ping<|message|>" * CALL_NOARGS, TOOLS, "auto", false),
    ("commentary after a call", " to=ping<|message|>" * CALL_NOARGS * "<|eom|><|start|>assistant to=commentary<|message|>Done.", TOOLS, "auto", false),
    ("unterminated commentary", " to=commentary<|message|>Let me", TOOLS, "auto", false),
    # The Muse Glimmer 1.5 cases of llama.cpp's tests/test-chat.cpp.
    ("test-chat: reasoning then answer", " to=self<|message|>I'm\nthinking<|eom|><|start|>assistant to=user<|message|>Hello, world!\nWhat's up?", [], "auto", false),
    ("test-chat: reasoning, commentary, call", " to=self<|message|>I'm\nthinking<|eom|><|start|>assistant to=commentary<|message|>Let me look that up.<|eom|><|start|>assistant to=special_function<|message|>" * CALL_SPECIAL, SPECIAL_TOOLS[1:1], "auto", false),
    ("test-chat: required call after reasoning", " to=self<|message|>I'm\nthinking<|eom|><|start|>assistant to=special_function<|message|>" * CALL_SPECIAL, SPECIAL_TOOLS[1:1], "required", false),
    ("test-chat: parallel calls, one name a prefix of the other", " to=special_function<|message|>" * CALL_SPECIAL * "<|eom|><|start|>assistant to=special_function_with_opt<|message|>" * CALL_SPECIAL_OPT, SPECIAL_TOOLS, "auto", true),
    ("test-chat: call with an optional argument", " to=special_function_with_opt<|message|>" * CALL_SPECIAL_OPT, SPECIAL_TOOLS, "auto", false),
]

function run_oracle(oracle, template, lines)
    input = join((JSON.json(l) for l in lines), "\n") * "\n"
    out = read(pipeline(IOBuffer(input), `$oracle $template`), String)
    return [JSON.parse(l) for l in split(chomp(out), '\n')]
end

# Keeps what the comparison needs: the texts and the calls without their ids.
function normalize(msg)
    haskey(msg, "error") && return Dict("error" => msg["error"])
    calls = [Dict("name" => c["function"]["name"], "arguments" => c["function"]["arguments"]) for c in get(msg, "tool_calls", [])]
    return Dict(
        "content" => something(get(msg, "content", nothing), ""),
        "reasoning_content" => something(get(msg, "reasoning_content", nothing), ""), "tool_calls" => calls,
    )
end

function main(oracle, template)
    cases = []
    for (name, text, tools, choice, prefixes) in CASES
        ends = prefixes ? [k for k in 1:ncodeunits(text) if isvalid(text, k) && (k == ncodeunits(text) || isvalid(text, k + 1))] : [ncodeunits(text)]
        lines = [Dict("text" => text[1:k], "partial" => k < ncodeunits(text), "tools" => tools, "tool_choice" => choice) for k in ends]
        results = normalize.(run_oracle(oracle, template, lines))
        push!(
            cases, Dict(
                "name" => name, "text" => text, "tools" => tools, "tool_choice" => choice, "prefixes" => prefixes,
                "expected" => prefixes ? results : results[1],
            )
        )
        println(name, ": ", length(results), " parses")
    end
    open(joinpath(@__DIR__, "cases.json"), "w") do io
        JSON.json(io, cases; pretty = 1)
    end
    return
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS...)
