# julia server_smoke_model.jl PATH
# Writes a synthetic qwen35 GGUF file with a byte-level tokenizer and a chat template that
# the server can load: the model of `wm_bench.sh server-smoke`. Its weights are zero, so every
# logit is equal and greedy decoding emits token 0 until the token limit.
using AnviLLM

length(ARGS) == 1 || error("usage: server_smoke_model.jl PATH")
f = first(AnviLLM.synthetic_ggufs(Val(:qwen35)))
md = copy(f.metadata)
md["tokenizer.ggml.model"] = "gpt2"
md["tokenizer.ggml.pre"] = "qwen35"
md["tokenizer.ggml.tokens"] = [string.(AnviLLM.BYTE_CHARS); ["<|f$i|>" for i in 256:511]]
md["tokenizer.ggml.token_type"] = Int32[fill(1, 256); fill(3, 256)]
md["tokenizer.ggml.merges"] = ["<|f256|> <|f257|>"]
md["tokenizer.ggml.eos_token_id"] = UInt32(510)
md["tokenizer.chat_template"] = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
tensors = [(i.name, AnviLLM.GGUFForge.tensor_meta(f, i.name).dtype, collect(Int, i.dims)) for i in f.tensor_infos]
AnviLLM.write_synthetic_gguf(ARGS[1], AnviLLM.synthetic_gguf(md, tensors))
println("wrote ", ARGS[1])
