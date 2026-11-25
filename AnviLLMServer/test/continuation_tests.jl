@testitem "a request continues the assistant's last message as llama-server does" begin
    using AnviLLMServer, JSON
    const S = AnviLLMServer

    obj(pairs...) = JSON.Object{String, Any}(pairs...)
    user(text) = obj("role" => "user", "content" => text)
    assistant(text; kw...) = merge(obj("role" => "assistant", "content" => text), obj((string(k) => v for (k, v) in kw)...))
    body(messages; extra...) = merge(obj("messages" => messages), obj((string(k) => v for (k, v) in extra)...))
    request(messages, prefill = true; extra...) = S.request_continuation(body(messages; extra...), prefill)

    # By default the last assistant message is continued, with its content.
    c = request(Any[user("Name a capital."), assistant("The capital of France is")])
    @test c.mode === :content && S.content_text(c.message) == "The capital of France is"
    # Only with `--prefill-assistant`, and only for an assistant message.
    @test isnothing(request(Any[user("Name a capital."), assistant("The capital of France is")], false))
    @test isnothing(request(Any[user("Name a capital.")]))
    @test isnothing(request(Any[]))
    # A message with reasoning and no content continues the reasoning.
    c = request(Any[user("hi"), assistant(""; reasoning_content = "Let me think")])
    @test c.mode === :reasoning && S.reasoning_text(c.message) == "Let me think"
    c = request(Any[user("hi"), assistant("Done"; reasoning_content = "Let me think")])
    @test c.mode === :content
    c = request(Any[user("hi"), assistant(Any[obj("type" => "text", "text" => "a"), obj("type" => "text", "text" => "b")])])
    @test S.content_text(c.message) == "a\nb"
    # `continue_final_message` names the mode and needs no assistant message or prefill option.
    @test request(Any[user("hi"), assistant("x")], false; continue_final_message = "reasoning_content", add_generation_prompt = false).mode === :reasoning
    @test request(Any[user("hi"), assistant("x")], false; continue_final_message = "content", add_generation_prompt = false).mode === :content
    @test request(Any[user("hi"), assistant("x")], false; continue_final_message = true, add_generation_prompt = false).mode === :content
    # `false` and null are no mode: the prefill option decides, and it turns the generation prompt off.
    @test !isnothing(request(Any[user("hi"), assistant("x")], true; continue_final_message = false, add_generation_prompt = true))
    @test !isnothing(request(Any[user("hi"), assistant("x")], true; continue_final_message = nothing, add_generation_prompt = true))
    @test isnothing(request(Any[user("hi"), assistant("x")], false; continue_final_message = false))

    # Refusals.
    @test_throws "Cannot have 2 or more assistant messages at the end of the list." request(Any[user("a"), assistant("b"), assistant("c")])
    @test_throws "Cannot set both add_generation_prompt and continue_final_message to true." request(Any[user("hi"), assistant("x")], false; continue_final_message = true)
    @test_throws "Cannot continue an assistant message that contains tool calls." request(Any[user("a"), obj("role" => "assistant", "content" => "", "tool_calls" => Any[obj("id" => "1")])])
    @test_throws "Invalid continue_final_message: expected a boolean" request(Any[user("hi")]; continue_final_message = "yes")
    @test_throws "Invalid continue_final_message" request(Any[user("hi")]; continue_final_message = 3)

    # The model's turn so far, as the formats write it.
    message(text; reasoning = "") = obj("role" => "assistant", "content" => text, "reasoning_content" => reasoning)
    turn(format, c, rendered = "") = S.continuation_prompt(format, rendered, c)
    content = S.Continuation(:content, message("Paris."; reasoning = "Easy."))
    reasoning = S.Continuation(:reasoning, message(""; reasoning = "Easy"))
    @test turn(S.QwenReply(true), content) == "<|im_start|>assistant\n<think>\nEasy.\n</think>\n\nParis."
    @test turn(S.QwenReply(true), reasoning) == "<|im_start|>assistant\n<think>\nEasy"
    @test turn(S.QwenReply(false), content) == "<|im_start|>assistant\nParis."
    @test turn(S.QwenReply(false), reasoning) == "<|im_start|>assistant\n"
    @test turn(S.GemmaReply(), content, "<|turn>user\nhi<turn|>\n") == "<|turn>model\n<|channel>thought\nEasy.<channel|>Paris."
    @test turn(S.GemmaReply(), reasoning, "<|turn>user\nhi<turn|>\n") == "<|turn>model\n<|channel>thought\nEasy"
    @test turn(S.GemmaReply(), reasoning, "no closed turn") == "<|channel>thought\nEasy"
    @test turn(S.MuseReply(), content) == "<|start|>assistant to=self<|message|>Easy.<|eom|><|start|>assistant to=user<|message|>Paris."
    @test turn(S.MuseReply(), reasoning) == "<|start|>assistant to=self<|message|>Easy"
    @test isnothing(turn(S.PlainReply(), content))
end
