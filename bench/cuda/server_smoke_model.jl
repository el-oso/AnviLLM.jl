# julia server_smoke_model.jl PATH
# Writes a synthetic qwen35 GGUF file with a byte-level tokenizer and a chat template that
# the server can load: the model of `wm_bench.sh server-smoke`. Its layers' matrices are zero,
# so the stream is the normalized embedding row; the letters a to o have the embeddings e_1
# to e_15 and the output rows make each letter's successor (o wraps to a) the largest logit.
# Greedy decoding after the prompt "abc" therefore gives "defghijk".
using AnviLLM
using AnviLLM: GGUFForge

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
big = ("token_embd.weight", "output.weight")
tensors = [(i.name, i.name in big ? :Float32 : GGUFForge.tensor_meta(f, i.name).dtype, collect(Int, i.dims)) for i in f.tensor_infos]
t = AnviLLM.synthetic_gguf(md, tensors)
E = reshape(reinterpret(Float32, GGUFForge.raw_tensor_bytes(t, "token_embd.weight")), 256, :)
O = reshape(reinterpret(Float32, GGUFForge.raw_tensor_bytes(t, "output.weight")), 256, :)
fill!(E, 0)
fill!(O, 0)
letters = Int.(collect('a':'o'))
for (d, c) in enumerate(letters)
    E[d, c + 1] = 1
    O[d, letters[mod1(d + 1, length(letters))] + 1] = 1
end
AnviLLM.write_synthetic_gguf(ARGS[1], t)
println("wrote ", ARGS[1])
