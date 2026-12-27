# Compiles the host side of a chat request at precompile time: parsing an OpenAI or Anthropic
# request (with `num_loops`), rendering the chat template and parsing the reply, and building
# the response and the stream's chunks. It needs no device and no model file; the engine's
# fields the prompt rendering reads are stood in for by a named tuple.
@setup_workload begin
    template_source = """
    {%- for m in messages -%}<|im_start|>{{ m['role'] }}
    {{ m['content'] }}<|im_end|>
    {% endfor -%}
    {%- if add_generation_prompt %}<|im_start|>assistant
    <think>
    {% endif -%}"""
    request = """{"model": "m", "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
    "max_tokens": 8, "temperature": 0.7, "top_p": 0.9, "num_loops": 2, "stream": true}"""
    anthropic = """{"model": "m", "max_tokens": 8, "system": "Be brief.", "messages": [{"role": "user", "content": "Hi"}],
    "vllm_xargs": {"num_loops": 3}}"""
    @compile_workload begin
        template = ChatTemplate(template_source)
        e = (; template, format = reply_format(template_source, template), defaults = Dict{String, Any}(), bos = "", eos = "<|im_end|>")
        for body in (JSON.parse(request), anthropic_to_openai(JSON.parse(anthropic)))
            loops_field(body, 2, 4)
            spec = gen_spec(body)
            prompt, genprompt = render_prompt(e, body)
            differ = ReplyDiffer()
            stream = AnthropicStream("msg_0", "m")
            text = ""
            for piece in ("Thinking.", "</think>\n\n", "Hello", " there.")
                text *= piece
                reply = parse_reply(e.format, genprompt, text, spec.tools, true)
                delta = advance!(differ, reply)
                sse(chunk_json("chatcmpl-0", "m", delta))
                block_events!(stream, delta)
            end
            reply = parse_reply(e.format, genprompt, text, spec.tools, false)
            sse(chunk_json("chatcmpl-0", "m", obj(), openai_finish(:stop, reply)))
            sse(usage_chunk_json("chatcmpl-0", "m", 10, 4, 2))
            JSON.json(chat_response("chatcmpl-0", "m", reply, differ.ids, :stop, 10, 4; loops = 2))
            JSON.json(message_response("msg_0", "m", reply, differ.ids, :stop, nothing, 10, 4; loops = 2))
            message_start(stream, 10)
            message_stop(stream, "end_turn", nothing, 4; loops = 2)
        end
    end
end
