# A draft head vocabulary: the `K` tokens most frequent in a text corpus under a model's
# tokenizer, most frequent first (ties by id), one 0-based id per line, for
# `load_draft_head(...; vocab = read_draft_vocab(OUT))` or an override file's `draft_vocab`.
#
#   julia --project=bench bench/remeasure/draft_vocab.jl MODEL.gguf CORPUS.txt K OUT
#
# The corpus is tokenized as one text without special tokens. Tokens the corpus never holds
# are ranked after every token it does, by id, when `K` exceeds their number.
using AnviLLM, GGUFForge, Printf

length(ARGS) == 4 || error("usage: draft_vocab.jl MODEL.gguf CORPUS.txt K OUT")
model, corpus, K, out = ARGS[1], ARGS[2], parse(Int, ARGS[3]), ARGS[4]
f = read_gguf(model)
ids = tokenize(GGUFTokenizer(f), read(corpus, String))
V = length(f.metadata["tokenizer.ggml.tokens"])
counts = zeros(Int, V)
for t in ids
    counts[t + 1] += 1
end
1 <= K <= V || error("K = $K outside 1:$V")
rank = sortperm(counts; rev = true)   # stable: equal counts stay in id order
open(out, "w") do io
    foreach(r -> println(io, r - 1), rank[1:K])
end
covered = sum(counts[rank[1:K]])
@printf("%d tokens of the corpus, %d distinct; the %d kept cover %.4f%% of them; wrote %s\n", length(ids), count(>(0), counts), K, 100 * covered / length(ids), out)
