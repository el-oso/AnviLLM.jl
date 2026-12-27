@testitem "chat templates render byte for byte as llama.cpp (real GGUF)" tags = [:real_model] begin
    using AnviLLMServer, GGUFForge, JSON

    models = "/home/el_oso/Documents/claude/ornith15/models"
    dir = joinpath(@__DIR__, "chat_templates")
    # template name => GGUF file that carries the template (see chat_templates/generate.jl)
    templates = [
        "ornith" => "Ornith-1.5-9B-Q4_K_M.gguf",
        "qwen35" => "Qwen3.8-27B-pi-Q4_K_M.gguf",
        "gemma4" => "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
        "gemma4_v2" => "gemma4-v2-Q6_K.gguf",
        "qwen4" => "qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    ]
    requests = sort([splitext(f)[1] for f in readdir(joinpath(dir, "requests")) if endswith(f, ".json")])
    qwen4_requests = sort([splitext(f)[1] for f in readdir(joinpath(dir, "qwen4_requests")) if endswith(f, ".json")])

    for (name, gguf) in templates
        path = joinpath(models, gguf)
        if !isfile(path)
            @info "skipping chat template $name: $path not found"
            continue
        end
        meta = read_gguf(path).metadata
        tokens = meta["tokenizer.ggml.tokens"]
        token_text(key) = haskey(meta, key) ? String(tokens[Int(meta[key]) + 1]) : ""
        bos = token_text("tokenizer.ggml.bos_token_id")
        eos = token_text("tokenizer.ggml.eos_token_id")
        template = ChatTemplate(meta["tokenizer.chat_template"])
        # llama.cpp's probe finds these templates take both string and typed content (/props chat_template_caps).
        name == "qwen4" || @test (template.supports_string_content, template.supports_typed_content) == (true, true)
        for req in (name == "qwen4" ? [requests; qwen4_requests] : requests)
            request = JSON.parsefile(joinpath(dir, req in requests ? "requests" : "qwen4_requests", req * ".json"))
            expected = read(joinpath(dir, "expected", name, req * ".txt"), String)
            context() = template_context(request; bos_token = bos, eos_token = eos, content_format = AnviLLMServer.content_format(template), preserve_reasoning = true)
            # llama.cpp refuses the request (an unsupported effort level, a template exception).
            if startswith(expected, "ERROR: ")
                @test_throws Exception render(template, context())
                continue
            end
            prompt = render(template, context())
            # The tokenizer adds BOS itself, so llama.cpp's prompt text does not start with it.
            !isempty(bos) && startswith(prompt, bos) && (prompt = prompt[(ncodeunits(bos) + 1):end])
            @test prompt == expected
        end
    end
end

@testitem "whitespace control: trim_blocks, lstrip_blocks and - markers" begin
    using AnviLLMServer
    r(src, ctx = Dict{String, Any}()) = render(ChatTemplate(src), ctx)

    @test r("{{ '' }}a {%- if true -%} b {%- endif %} c") == "ab c"
    @test r("{% if true %}\nx\n{% endif %}\ny") == "x\ny"
    @test r("  {% if true %}x{% endif %}") == "x"
    @test r("{{ '' }}p\n    {% if true %}x{% endif %}\nend") == "p\nxend"     # trim_blocks drops the newline after a block tag
    @test r("{{ '' }}a {% if true %}b{% endif %} c") == "a b c"             # indentation is only stripped after a newline
    @test r("a {% if true %}b{% endif %} c") == "b c"                      # llama.cpp drops text that opens the template and shares a line with a block tag
    @test r("{{ 1 }}\n{{ 2 }}") == "1\n2"           # trim_blocks leaves expression tags alone
    @test r("a  {{- 'b' -}}  c") == "abc"
    @test r("{{ '' }}a {# note #} b") == "a  b"
    @test r("a\n{#- note -#}\nb") == "ab"
    @test r("trailing newline\n") == "trailing newline"
    @test r("two\n\n") == "two\n"
    @test r("crlf\r\nline") == "crlf\nline"
    @test r("") == ""
end

@testitem "expressions, operators, slices" begin
    using AnviLLMServer
    r(src, ctx = Dict{String, Any}()) = render(ChatTemplate(src), ctx)

    @test r("{{ 1 + 2 * 3 }}") == "7"
    @test r("{{ 7 / 2 }}") == "3.5"
    @test r("{{ 7 % 4 }}") == "3"
    @test r("{{ 2 - 5 }}") == "-3"
    @test r("{{ -1 }}") == "-1"
    @test r("{{ 1.5 + 1 }}") == "2.5"
    @test r("{{ 'a' ~ 1 ~ 'b' }}") == "a1b"
    @test r("{{ 'a' + 'b' }}") == "ab"
    @test r("{{ 'ab' * 2 }}") == "abab"
    @test r("{{ [1, 2] + [3] }}") == "123"
    @test r("{{ 1 < 2 and 2 <= 2 and 3 > 2 and 3 >= 3 and 1 != 2 and 1 == 1 }}") == "True"
    @test r("{{ not (1 == 2) }}") == "True"
    @test r("{{ 0 or 'x' }}") == "x"
    @test r("{{ '' and 'x' }}") == ""
    @test r("{{ 'b' in 'abc' }},{{ 'z' not in 'abc' }}") == "True,True"
    @test r("{{ 2 in [1, 2] }},{{ 3 in [1, 2] }},{{ 3 not in [1, 2] }}") == "True,False,True"
    @test r("{{ 'k' in {'k': 1} }}") == "True"
    @test r("{{ 'yes' if 1 == 1 else 'no' }}{{ 'yes' if 1 == 2 else 'no' }}") == "yesno"
    @test r("[{{ 'x' if false }}]") == "[]"
    @test r("{{ ('a', 'b')[1] }}") == "b"
    @test r("{{ {'a': 1, 'b': 2}['b'] }}") == "2"
    @test r("{{ 'abc'[1] }}{{ 'abc'[5] }}") == "b"
    @test r("{{ xs[0] }}{{ xs[-1] }}{{ xs[9] }}", Dict("xs" => [1, 2, 3])) == "13"
    @test r("{{ xs[::-1] }}", Dict("xs" => [1, 2, 3])) == "321"
    @test r("{{ xs[1:] }}|{{ xs[:2] }}|{{ xs[-2:] }}|{{ xs[0:3:2] }}", Dict("xs" => [1, 2, 3])) == "23|12|23|13"
    @test r("{{ s[::-1] }}|{{ s[1:-1] }}|{{ s[:1] }}|{{ s[-1:] }}", Dict("s" => "hello")) == "olleh|ell|h|o"
    @test r("{{ x.a.b }}", Dict("x" => Dict("a" => Dict("b" => "deep")))) == "deep"
    @test r("{{ x['a'] }}", Dict("x" => Dict("a" => "item"))) == "item"
    @test r("{{ 'a' 'b' }}") == "ab"
    @test r("{{ 'tab\\there\\n' }}") == "tab\there\n"
    @test r("{{ range(3) }}|{{ range(1, 4) }}|{{ range(5, 0, -2) }}") == "012|123|531"
end

@testitem "values printed by {{ }}" begin
    using AnviLLMServer, JSON
    r(src, ctx = Dict{String, Any}()) = render(ChatTemplate(src), ctx)

    @test r("{{ none }}|{{ missing }}|{{ true }}|{{ false }}") == "||True|False"
    @test r("{{ 1.5 }}|{{ 2.0 }}|{{ 10 }}") == "1.5|2.0|10"
    @test r("{{ ['a', 1, true] }}") == "a1True"          # a list prints its items, concatenated
    @test r("{{ d }}", Dict("d" => Dict("a" => 1))) == ""    # a mapping prints nothing
    @test r("{{ x | string }}", Dict("x" => JSON.Object{String, Any}("a" => "q'q", "b" => [1, "z"]))) == "{'a': \"q'q\", 'b': [1, 'z']}"
    @test r("{{ true | string }}|{{ none | string }}|{{ 3 | string }}|{{ 1.5 | string }}") == "True|None|3|1.5"
end

@testitem "undefined and none" begin
    using AnviLLMServer
    r(src, ctx = Dict{String, Any}()) = render(ChatTemplate(src), ctx)

    @test r("{{ a.b.c }}") == ""
    @test r("{{ a['b'] }}") == ""
    @test r("{{ 'x' + a }}|{{ a ~ 'x' }}") == "x|x"
    @test r("{{ a == 1 }}|{{ a != 1 }}") == "False|True"
    @test r("{{ 1 in a }}|{{ 1 not in a }}") == "False|True"
    @test r("{% for x in a %}never{% else %}empty{% endfor %}") == "empty"
    @test r("{{ a | length }}|{{ a | default('d') }}|{{ a | list }}|{{ a | items }}") == "0|d||"
    @test r("{{ x | default('d') }}", Dict("x" => nothing)) == "d"
    @test r("{{ x | default('d') }}", Dict("x" => "")) == ""
    @test r("{{ x | default('d', true) }}", Dict("x" => "")) == "d"
    @test_throws ChatTemplateError r("{{ a < 1 }}")
    @test_throws ChatTemplateError r("{{ 1 + a }}")
    @test_throws ChatTemplateError r("{{ none + 1 }}")
    @test_throws ChatTemplateError r("{{ a() }}")
end

@testitem "tests" begin
    using AnviLLMServer
    r(src, ctx = Dict{String, Any}()) = render(ChatTemplate(src), ctx)
    ctx = Dict{String, Any}(
        "s" => "text", "n" => nothing, "i" => 3, "f" => 1.5, "b" => true, "l" => [1], "d" => Dict("k" => 1),
    )
    t(test, name) = r("{{ $name is $test }}", ctx)
    @test t("defined", "s") == "True"
    @test t("defined", "zz") == "False"
    @test t("undefined", "zz") == "True"
    @test t("none", "n") == "True"
    @test t("none", "s") == "False"
    @test t("string", "s") == "True"
    @test t("string", "i") == "False"
    @test t("mapping", "d") == "True"
    @test t("mapping", "l") == "False"
    @test t("iterable", "l") == "True"
    @test t("iterable", "s") == "True"
    @test t("iterable", "i") == "False"
    @test t("sequence", "l") == "True"
    @test t("sequence", "d") == "False"
    @test t("boolean", "b") == "True"
    @test t("boolean", "i") == "False"
    @test t("true", "b") == "True"
    @test t("false", "b") == "False"
    @test t("number", "i") == "True"
    @test t("number", "f") == "True"
    @test t("number", "b") == "False"
    @test t("integer", "f") == "False"
    @test t("float", "f") == "True"
    @test r("{{ s is not none }}|{{ n is not none }}|{{ s is not string }}", ctx) == "True|False|False"
    @test r("{% if s is string and s is not none %}ok{% endif %}", ctx) == "ok"
    @test_throws ChatTemplateError r("{{ s is nosuchtest }}", ctx)
end

@testitem "filters" begin
    using AnviLLMServer, JSON
    r(src, ctx = Dict{String, Any}()) = render(ChatTemplate(src), ctx)

    @test r("[{{ '  a b \n' | trim }}]") == "[a b]"
    @test r("{{ 'abc' | upper }}{{ 'ABC' | lower }}") == "ABCabc"
    @test r("{{ 'héllo' | upper }}") == "HéLLO"        # ASCII-only case mapping, as in llama.cpp
    @test r("{{ 'héllo' | length }}") == "6"          # bytes
    @test r("{{ xs | length }}|{{ xs | count }}|{{ d | length }}", Dict("xs" => [1, 2], "d" => Dict("a" => 1))) == "2|2|1"
    @test r("{{ xs | first }}{{ xs | last }}", Dict("xs" => [1, 2, 3])) == "13"
    @test r("{{ xs | join(', ') }}", Dict("xs" => ["a", "b", 3])) == "a, b, 3"
    @test r("{{ xs | reverse | list }}", Dict("xs" => [1, 2, 3])) == "321"
    @test r("{{ xs | map('upper') | list }}", Dict("xs" => ["a", "b"])) == "AB"
    @test r("{{ xs | map(attribute='n') | join('-') }}", Dict("xs" => [Dict("n" => 1), Dict("n" => 2)])) == "1-2"
    @test r("{% for k, v in d | dictsort %}{{ k }}{{ v }}{% endfor %}", Dict("d" => Dict("b" => 2, "a" => 1, "C" => 3))) == "C3a1b2"
    @test r("{% for kv in d | items %}{{ kv[0] }}={{ kv[1] }};{% endfor %}", Dict("d" => Dict("a" => 1))) == "a=1;"
    @test r("{{ s | replace('a', 'o') }}", Dict("s" => "banana")) == "bonono"

    obj = JSON.Object{String, Any}("z" => 1, "a" => Any[1, 2.5, nothing, true], "s" => "q\"\\\n\té")
    @test r("{{ o | tojson }}", Dict("o" => obj)) == "{\"z\": 1, \"a\": [1, 2.5, null, true], \"s\": \"q\\\"\\\\\\n\\té\"}"
    @test r("{{ 0.1 | tojson }}|{{ 1.0 | tojson }}|{{ 3 | tojson }}") == "0.1|1|3"
    @test r("{{ {} | tojson }}|{{ [] | tojson }}|{{ none | tojson }}|{{ 'x' | tojson }}") == "{}|[]|null|\"x\""
    @test_throws ChatTemplateError r("{{ 1 | nosuchfilter }}")
    @test_throws ChatTemplateError r("{{ 'x' | tojson(indent=2) }}")
end

@testitem "methods" begin
    using AnviLLMServer, JSON
    r(src, ctx = Dict{String, Any}()) = render(ChatTemplate(src), ctx)

    @test r("{{ 'abc'.startswith('ab') }}{{ 'abc'.endswith('bc') }}{{ 'abc'.startswith('x') }}") == "TrueTrueFalse"
    @test r("[{{ '  x '.lstrip() }}][{{ '  x '.rstrip() }}][{{ '--x--'.strip('-') }}]") == "[x ][  x][x]"
    @test r("{{ 'a,b,c'.split(',') }}|{{ 'a,b,c'.split(',')[1] }}|{{ 'a,b,c'.split(',', 1) | length }}") == "abc|b|2"
    @test r("{{ 'abc'.split('x') | length }}|{{ ''.split('x') | length }}") == "1|1"
    @test r("{{ d.get('a') }}|{{ d.get('zz') is none }}|{{ d.get('zz', 'dflt') }}", Dict("d" => Dict("a" => 1))) == "1|True|dflt"
    @test r("{% for kv in d.items() %}{{ kv[0] }}{{ kv[1] }}{% endfor %}", Dict("d" => JSON.Object{String, Any}("a" => 1, "b" => 2))) == "a1b2"
    @test r("{{ d.keys() }}|{{ d.values() }}", Dict("d" => JSON.Object{String, Any}("a" => 1, "b" => 2))) == "ab|12"
    @test r("{{ d.items }}", Dict("d" => Dict("items" => 5))) == ""   # a built-in method wins over a key for d.name
    @test r("{{ d['items'] }}", Dict("d" => Dict("items" => 5))) == "5"
    @test_throws ChatTemplateError r("{{ 'abc'.nosuchmethod() }}")
end

@testitem "statements: for, if, set, macro" begin
    using AnviLLMServer, JSON
    r(src, ctx = Dict{String, Any}()) = render(ChatTemplate(src), ctx)

    xs = Dict("xs" => [10, 20, 30])
    @test r("{% for x in xs %}{{ loop.index }}:{{ x }}{{ ',' if not loop.last }}{% endfor %}", xs) == "1:10,2:20,3:30"
    @test r("{% for x in xs %}{{ loop.index0 }}{{ loop.revindex }}{{ loop.revindex0 }}{{ loop.length }}{{ loop.first }} {% endfor %}", xs) ==
        "0323True 1213False 2103False "
    @test r("{% for x in xs %}{{ loop.previtem }}|{{ loop.nextitem }};{% endfor %}", xs) == "|20;10|30;20|;"
    @test r("{% for x in xs %}{% if loop.first %}[{% endif %}{{ x }}{% if loop.last %}]{% endif %}{% endfor %}", xs) == "[102030]"
    @test r("{% for x in [] %}a{% else %}none{% endfor %}") == "none"
    @test r("{% for k, v in d.items() %}{{ k }}{{ v }}{% endfor %}", Dict("d" => JSON.Object{String, Any}("a" => 1, "b" => 2))) == "a1b2"
    @test r("{% for k, v in d %}{{ k }}{{ v }}{% endfor %}", Dict("d" => Dict("a" => 1))) == "a1"
    @test r("{% for k in d %}{{ k }}{% endfor %}", Dict("d" => JSON.Object{String, Any}("a" => 1, "b" => 2))) == "ab"
    @test r("{% for a, b in pairs %}{{ a }}{{ b }}{% endfor %}", Dict("pairs" => [[1, 2], [3, 4]])) == "1234"
    @test r("{% for x in xs %}{% set y = x %}{% endfor %}[{{ y }}]", xs) == "[]"    # loop scope
    @test r("{% if 0 %}a{% elif '' %}b{% elif [1] %}c{% else %}d{% endif %}") == "c"
    @test r("{% if false %}a{% else %}b{% endif %}") == "b"

    @test r("{% set a = 1 %}{% set b, c = [2, 3] %}{{ a }}{{ b }}{{ c }}") == "123"
    @test r("{% set ns = namespace(n=0, s='') %}{% for x in xs %}{% set ns.n = ns.n + x %}{% set ns.s = ns.s ~ x %}{% endfor %}{{ ns.n }}/{{ ns.s }}", xs) == "60/102030"
    @test r("{% set x %}a{{ 1 + 1 }}b{% endset %}[{{ x }}]") == "[a2b]"
    @test r("{% set x = 1 %}{% if true %}{% set x = 2 %}{% endif %}{{ x }}") == "2"          # if has no scope

    @test r("{% macro m(a, b='B') %}[{{ a }}{{ b }}]{% endmacro %}{{ m(1) }}{{ m(1, 2) }}{{ m(1, b=3) }}{{ m(b=4, a=5) }}") == "[1B][12][13][54]"
    @test r("{% macro down(n) %}{{ n }}{% if n > 0 %}{{ down(n - 1) }}{% endif %}{% endmacro %}{{ down(3) }}") == "3210"
    @test r("{% macro m() %}{{ outer }}{% endmacro %}{% set outer = 'seen' %}{{ m() }}") == "seen"   # sees the caller's variables
    @test r("{% macro m(x) %}{% set x = 'changed' %}{{ x }}{% endmacro %}{% set x = 'orig' %}{{ m(1) }}{{ x }}") == "changedorig"
    @test r("{% macro m() %}x{% endmacro %}{{ m() | upper }}{{ m() ~ m() }}") == "Xxx"
    @test_throws ChatTemplateError r("{% macro m(a) %}{% endmacro %}{{ m() }}")
    @test_throws ChatTemplateError r("{% macro m(a) %}{% endmacro %}{{ m(1, 2) }}")
    @test_throws ChatTemplateError r("{% macro m(a) %}{% endmacro %}{{ m(b=2) }}")
    @test_throws ChatTemplateError r("{% for a, b in [1] %}{% endfor %}")
    @test_throws ChatTemplateError r("{% for x in 5 %}{% endfor %}")
end

@testitem "raise_exception and malformed templates" begin
    using AnviLLMServer
    r(src, ctx = Dict{String, Any}()) = render(ChatTemplate(src), ctx)

    err = try
        r("{% if true %}{{ raise_exception('bad input') }}{% endif %}")
        nothing
    catch e
        e
    end
    @test err isa ChatTemplateError
    @test occursin("bad input", sprint(showerror, err))

    for bad in (
            "{% if true %}no end",
            "{% for x in [1] %}",
            "{% macro m() %}",
            "{% unknown %}",
            "{{ 1 + }}",
            "{{ 1",
            "{{ ( 1 }}",
            "{% if %}x{% endif %}",
            "{% set 1 = 2 %}",
            "{{ 'unterminated }}",
            "{{ x | }}",
            "{{ x.1 }}",
            "{# no end",
            "{% endif %}",
            "{{ @ }}",
        )
        @test_throws ChatTemplateError ChatTemplate(bad)
    end
    @test_throws "template syntax error" ChatTemplate("{% if true %}no end")
    @test_throws "unknown statement" ChatTemplate("{% frobnicate %}")
end

@testitem "template_context mirrors llama.cpp's server" begin
    using AnviLLMServer, JSON

    request = JSON.parse(
        """
        {"messages": [
           {"role": "developer", "content": "dev"},
           {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
           {"role": "assistant", "content": null, "reasoning_content": "think", "tool_calls": [
             {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\\"x\\": 1}"}},
             {"type": "function", "function": {"name": "g", "arguments": {"y": [1]}}}]},
           {"role": "tool", "tool_call_id": "c1", "name": "f", "content": "r", "reasoning_content": ""}],
         "tools": [{"type": "function", "function": {"name": "f", "strict": true}}],
         "chat_template_kwargs": {"enable_thinking": false, "extra": 5}}
        """
    )
    ctx = template_context(request; bos_token = "<s>", eos_token = "</s>")
    @test collect(keys(ctx)) == ["messages", "bos_token", "eos_token", "enable_thinking", "tools", "extra", "add_generation_prompt"]
    @test ctx["bos_token"] == "<s>" && ctx["eos_token"] == "</s>"
    @test ctx["enable_thinking"] === false
    @test ctx["extra"] == 5
    @test ctx["add_generation_prompt"] === true
    m = ctx["messages"]
    @test m[1]["role"] == "system"
    @test m[2]["content"] == "a\nb"
    @test m[3]["content"] == "" && m[3]["reasoning_content"] == "think"
    @test m[3]["tool_calls"][1]["function"]["arguments"] == JSON.Object{String, Any}("x" => 1)
    @test m[3]["tool_calls"][1]["id"] == "c1"
    @test !haskey(m[3]["tool_calls"][2], "id")
    @test m[3]["tool_calls"][2]["function"]["arguments"]["y"] == [1]
    @test m[4]["tool_call_id"] == "c1" && m[4]["name"] == "f" && !haskey(m[4], "reasoning_content")
    @test ctx["tools"][1]["function"] == JSON.Object{String, Any}("name" => "f", "description" => "", "parameters" => JSON.Object{String, Any}())

    typed = template_context(request; content_format = :typed, object_arguments = false)
    @test typed["messages"][2]["content"] == [
        JSON.Object{String, Any}("type" => "text", "text" => "a"), JSON.Object{String, Any}("type" => "text", "text" => "b"),
    ]
    @test typed["messages"][1]["content"] == [JSON.Object{String, Any}("type" => "text", "text" => "dev")]
    @test typed["messages"][3]["tool_calls"][1]["function"]["arguments"] == "{\"x\": 1}"
    @test typed["messages"][3]["tool_calls"][2]["function"]["arguments"] == "{\"y\": [1]}"

    plain = template_context(JSON.parse("""{"messages": [{"role": "user", "content": "hi"}], "add_generation_prompt": false, "reasoning_effort": "high"}"""))
    @test !haskey(plain, "add_generation_prompt") && !haskey(plain, "tools")
    @test plain["enable_thinking"] === true && plain["reasoning_effort"] == "high"
    none = template_context(JSON.parse("""{"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"}"""))
    @test none["enable_thinking"] === false && !haskey(none, "reasoning_effort")

    @test_throws ChatTemplateError template_context(JSON.parse("""{"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}"""))
    @test_throws ChatTemplateError template_context(JSON.parse("""{"messages": [{"content": "x"}]}"""))
    @test_throws ChatTemplateError template_context(JSON.parse("""{}"""))
    @test_throws "not valid JSON" template_context(JSON.parse("""{"messages": [{"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{"}}]}]}"""))
end

@testitem "render accepts generic Julia containers" begin
    using AnviLLMServer
    ctx = Dict(
        "messages" => view(["a", "b", "c"], 2:3),
        "d" => Dict{Symbol, Int}(),
        "s" => SubString("xhello", 2),
        "n" => Int32(5),
        "f" => Float32(0.5),
    )
    out = render(ChatTemplate("{% for m in messages %}{{ m }}{% endfor %}|{{ s.upper() }}|{{ n + 1 }}|{{ f | tojson }}"), ctx)
    @test out == "bc|HELLO|6|0.5"
end

@testitem "content probe decides as llama.cpp's caps_get" begin
    using AnviLLMServer
    probe(src) = (t = ChatTemplate(src); (t.supports_string_content, t.supports_typed_content, AnviLLMServer.content_format(t)))

    # Templates in content_templates/ with the answers of llama-server's /props chat_template_caps.
    dir = joinpath(@__DIR__, "content_templates")
    @test probe(read(joinpath(dir, "string_only.jinja"), String)) == (true, false, :joined)
    @test probe(read(joinpath(dir, "string_or_parts.jinja"), String)) == (true, true, :as_sent)
    @test probe(read(joinpath(dir, "typed_only.jinja"), String)) == (false, true, :typed)
    @test probe(read(joinpath(dir, "string_and_typed.jinja"), String)) == (true, true, :as_sent)
    @test probe(read(joinpath(dir, "selectattr_typed.jinja"), String)) == (false, true, :typed)

    # The rules of common/jinja/caps.cpp on small templates.
    @test probe("{{ messages[0].content }}") == (true, false, :joined)
    @test probe("{{ messages[0].content | length }}{{ messages[0].content | trim }}") == (true, false, :joined)
    @test probe("{% if messages[0].content is string %}{{ messages[0].content }}{% else %}{% for p in messages[0].content %}{{ p.text }}{% endfor %}{% endif %}") == (true, true, :as_sent)
    # A template that tests `is string` is probed again with an array of text parts.
    @test probe("{% if messages[0].content is string %}{{ messages[0].content }}{% else %}{{ raise_exception('parts') }}{% endif %}") == (true, false, :joined)
    @test probe("{% if messages[0].content is string %}{{ messages[0].content }}{% else %}{{ messages[0].content | length }}{% endif %}") == (true, false, :joined)
    @test probe("{% if messages[0].content is not string %}{% for p in messages[0].content %}{{ p.text }}{% endfor %}{% else %}{{ messages[0].content }}{% endif %}") == (true, true, :as_sent)
    @test probe("{{ messages[0].content[0] }}{% if messages[0].content is string %}x{% endif %}") == (false, true, :typed)
    @test probe("{% if messages[0].content is defined %}{{ messages[0].content }}{% endif %}") == (true, false, :joined)
    # Subscript, loop and selectattr count as array use, however the content is reached.
    @test probe("{{ messages[0].content[0] }}") == (false, true, :typed)
    @test probe("{% for m in messages %}{% set c = m['content'] %}{{ c[0] }}{% endfor %}") == (false, true, :typed)
    @test probe("{{ messages[0].content }}{{ messages[0].content[0] }}") == (true, true, :as_sent)
    @test probe("{% for p in messages[0].content %}{{ p.text }}{% endfor %}") == (false, true, :typed)
    @test probe("{{ messages[0].content }}{% for p in messages[0].content %}{% endfor %}") == (false, true, :typed)
    @test probe("{{ messages[0].content | selectattr('type') }}") == (false, true, :typed)
    # A slice is no array use; a rendering error leaves string content unsupported.
    @test probe("{{ messages[0].content[1:] }}") == (true, false, :joined)
    @test probe("{{ raise_exception('no') }}") == (false, false, :as_sent)
    @test probe("{{ messages[0].content.nothing.deeper.still }}{{ undefined_name.x.y }}") == (true, false, :joined)
    # The context is llama.cpp's: no system turn, empty token strings, an empty tools array.
    @test probe("{% if tools is defined and tools | length == 0 and bos_token == '' and eos_token == '' and add_generation_prompt and messages | length == 1 %}{{ messages[0].content }}{% else %}{{ raise_exception('context') }}{% endif %}") == (true, false, :joined)
end

@testitem "content format of a request: joined, typed, as sent" begin
    using AnviLLMServer, JSON
    request = JSON.parse(read(joinpath(@__DIR__, "chat_templates", "requests", "content_empty_parts.json"), String))
    contents(format) = [m["content"] for m in template_context(request; content_format = format)["messages"]]
    part(text) = JSON.Object{String, Any}("type" => "text", "text" => text)

    # No newline before the first non-empty text, one between every other pair of parts.
    @test contents(:joined) == ["Be brief.", "A\n\nB", "", ""]
    @test contents(:typed) == [[part(""), part("Be brief.")], [part("A"), part(""), part("B")], [part("")], [part("")]]
    @test contents(:as_sent) == [[part(""), part("Be brief.")], [part("A"), part(""), part("B")], "", ""]
end

@testitem "content templates render byte for byte as llama.cpp (synthetic templates)" begin
    using AnviLLMServer, JSON
    dir = joinpath(@__DIR__, "chat_templates")
    # template => how the probe has the request's content handed over
    formats = ["typed_only" => :typed, "string_only" => :joined, "string_or_parts" => :as_sent, "string_and_typed" => :as_sent]
    requests = sort([splitext(f)[1] for f in readdir(joinpath(dir, "requests")) if startswith(f, "content_")])
    @test length(requests) == 3
    for (name, format) in formats
        template = ChatTemplate(read(joinpath(@__DIR__, "content_templates", name * ".jinja"), String))
        @test AnviLLMServer.content_format(template) == format
        for req in requests
            request = JSON.parsefile(joinpath(dir, "requests", req * ".json"))
            expected = read(joinpath(dir, "expected", name, req * ".txt"), String)
            @test render(template, template_context(request; content_format = AnviLLMServer.content_format(template))) == expected
        end
    end
end

@testitem "content probe matches llama.cpp on its bundled templates" begin
    using AnviLLMServer
    # llama-server /props chat_template_caps (string, typed) of llama.cpp b1b770d for each template of its
    # models/templates directory (content_templates/llama_caps.tsv).
    dir = "/home/el_oso/Documents/claude/llama.cpp-v1/models/templates"
    # Templates the Jinja subset cannot complete the probe render for (`selectattr` on arrays, an
    # integer mapping key, calling an undefined name); the probe finds neither content format.
    unrunnable = [
        "ByteDance-Seed-OSS.jinja", "meetkai-functionary-medium-v3.1.jinja", "mistralai-Mistral-Nemo-Instruct-2407.jinja",
        "Mistral-Small-3.2-24B-Instruct-2506.jinja", "muse-spark.jinja", "tencent-Hy3.jinja", "unsloth-Apriel-1.5.jinja",
    ]
    recorded = [split(l, '\t') for l in eachline(joinpath(@__DIR__, "content_templates", "llama_caps.tsv"))]
    @test length(recorded) > 70
    n_checked = Ref(0)
    if !isdir(dir)
        @info "skipping bundled templates: $dir not found"
    else
        for (name, string_content, typed_content) in recorded
            path = joinpath(dir, name)
            isfile(path) || continue
            template = try
                ChatTemplate(read(path, String))
            catch e
                e isa ChatTemplateError || rethrow()
                continue # a construct the Jinja subset does not parse
            end
            got = (template.supports_string_content, template.supports_typed_content)
            if name in unrunnable
                @test got == (false, false)
            else
                @test (name, got) == (name, (string_content == "true", typed_content == "true"))
                n_checked[] += 1
            end
        end
        @test n_checked[] > 50
    end
end

@testitem "the sameas test is identity: none, true and false are singletons" begin
    using AnviLLMServer, JSON
    r(src, ctx = Dict{String, Any}()) = render(ChatTemplate(src), ctx)

    @test r("{{ false is sameas false }}|{{ true is sameas true }}|{{ none is sameas none }}") == "True|True|True"
    @test r("{{ false is sameas true }}|{{ true is sameas false }}|{{ none is sameas false }}") == "False|False|False"
    # 0 and "" are not false.
    @test r("{{ 0 is sameas false }}|{{ '' is sameas false }}|{{ 0 is not sameas false }}|{{ '' is not sameas false }}") == "False|False|True|True"
    @test r("{{ false is not sameas false }}|{{ (x is sameas false) }}", Dict("x" => false)) == "False|True"
    @test r("{{ x is sameas(false) }}|{{ x is sameas y and true }}", Dict("x" => 0, "y" => 0)) == "False|True"
    # A bare argument does not swallow the rest of the expression.
    @test r("{{ 'a' if x is defined else 'b' }}|{{ x is string or x is none }}", Dict("x" => "s")) == "a|True"
    @test_throws "takes one argument" r("{{ x is sameas }}", Dict("x" => 1))

    # The lines of Muse Glimmer's template that compute the defer-loading flags.
    glimmer = """{%- set flags = namespace(t=false, f=false) -%}
    {%- for m in members -%}
    {%- set d = (m.function if m.function is defined else m).defer_loading -%}
    {%- set flags.t = flags.t or d is not sameas false -%}
    {%- set flags.f = flags.f or d is sameas false -%}
    {%- endfor -%}
    {{ flags.t }}|{{ flags.f }}"""
    ctx(members) = Dict{String, Any}("members" => members)
    @test r(glimmer, ctx(Any[JSON.Object{String, Any}("defer_loading" => false)])) == "False|True"
    @test r(glimmer, ctx(Any[JSON.Object{String, Any}("defer_loading" => true)])) == "True|False"
    @test r(glimmer, ctx(Any[JSON.Object{String, Any}("name" => "x")])) == "True|False"          # undefined is not false
    @test r(glimmer, ctx(Any[JSON.Object{String, Any}("function" => JSON.Object{String, Any}("defer_loading" => 0))])) == "True|False"    # 0 is not false
end

@testitem "the dory2 chat template renders as llama.cpp's renderer does" begin
    using AnviLLMServer, JSON

    # expected/dory2: llama.cpp's rendering of each request with an empty BOS
    # (see chat_templates/generate.jl and render_oracle.cpp).
    dir = joinpath(@__DIR__, "chat_templates")
    template = ChatTemplate(read(joinpath(dir, "dory2.jinja"), String))
    files = [(requests, file) for requests in ("requests", "qwen4_requests", "dory2_requests") for file in sort(readdir(joinpath(dir, requests))) if endswith(file, ".json")]
    @test length(files) >= 35
    for (requests, file) in files
        request = JSON.parsefile(joinpath(dir, requests, file))
        expected = read(joinpath(dir, "expected", "dory2", replace(file, ".json" => ".txt")), String)
        context() = template_context(request; content_format = AnviLLMServer.content_format(template), preserve_reasoning = true)
        # llama.cpp refuses the request (image input without a projector); the renderer refuses its image part.
        if startswith(expected, "ERROR: ")
            @test_throws "unsupported content part" render(template, context())
        else
            @test (file, render(template, context())) == (file, expected)
        end
    end
end

@testitem "for loops filter their items with a trailing if" begin
    using AnviLLMServer
    r(s, vars = Dict{String, Any}()) = render(ChatTemplate(s), vars)
    @test r("{% for x in [1, 2, 3, 4] if x > 2 %}{{ x }};{% endfor %}") == "3;4;"
    # The loop counters and `loop.last` see only the items that pass.
    @test r("{% for x in [1, 2, 3, 4] if x in [1, 3] %}{{ loop.index }}/{{ loop.length }}{{ x }}{% if loop.last %}.{% endif %} {% endfor %}") == "1/21 2/23. "
    # A filter can read variables of the enclosing scope, including macro arguments.
    @test r("{% macro m(d, skip) %}{% for k in d if k not in skip %}{{ k }};{% endfor %}{% endmacro %}{{ m({'a': 1, 'b': 2, 'c': 3}, ['b']) }}") == "a;c;"
    @test r("{% for k, v in {'a': 1, 'b': 2}|items if v > 1 %}{{ k }}{% endfor %}") == "b"
    @test r("{% for x in [1, 2] if x > 5 %}{{ x }}{% else %}none{% endfor %}") == "none"
end

@testitem "template_context preserves earlier reasoning as llama-server does by default" begin
    using AnviLLMServer, JSON
    request(kwargs) = JSON.parse("""{"chat_template_kwargs": $kwargs, "messages": [{"role": "user", "content": "Hi"}]}""")
    names = ("preserve_thinking", "clear_thinking", "truncate_history_thinking", "drop_thinking")
    read_flags(kwargs) = [template_context(request(kwargs); preserve_reasoning = true)[n] for n in names]
    @test !haskey(template_context(request("{}")), "preserve_thinking")
    @test read_flags("{}") == [true, false, false, false]
    @test read_flags("""{"preserve_reasoning": false}""") == [false, true, true, true]
    @test read_flags("""{"preserve_reasoning": true}""") == [true, false, false, false]
    # A kwarg of the variable's own name wins.
    @test read_flags("""{"truncate_history_thinking": true}""") == [true, false, true, false]
    # The variable `preserve_reasoning` itself is set too.
    @test template_context(request("{}"); preserve_reasoning = true)["preserve_reasoning"] === true
    @test template_context(request("""{"preserve_reasoning": false}"""); preserve_reasoning = true)["preserve_reasoning"] === false
    # A non-boolean `preserve_reasoning` kwarg leaves the variables to the template.
    @test !haskey(template_context(request("""{"preserve_reasoning": "yes"}"""); preserve_reasoning = true), "preserve_thinking")
    # Without the keyword, a boolean kwarg still applies and no kwarg sets nothing.
    @test template_context(request("""{"preserve_reasoning": false}"""))["truncate_history_thinking"] === true
    @test !haskey(template_context(request("{}")), "preserve_reasoning")
end

@testitem "the engine's prompt context preserves earlier reasoning" begin
    using AnviLLMServer, JSON
    # prompt_context reads the template, the special tokens and the server defaults of an engine.
    engine = (; template = ChatTemplate("x"), bos = "", eos = "", defaults = Dict{String, Any}())
    names = ("preserve_thinking", "clear_thinking", "truncate_history_thinking", "drop_thinking")
    body = JSON.parse("""{"messages": [{"role": "user", "content": "Hi"}]}""")
    ctx = AnviLLMServer.prompt_context(engine, body)
    @test [ctx[n] for n in names] == [true, false, false, false]
    off = JSON.parse("""{"chat_template_kwargs": {"preserve_reasoning": false}, "messages": [{"role": "user", "content": "Hi"}]}""")
    ctx = AnviLLMServer.prompt_context(engine, off)
    @test [ctx[n] for n in names] == [false, true, true, true]
end
