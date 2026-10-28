// Greedy continuation of a prompt by llama.cpp with the key and value caches in given types,
// flash attention on (llama.cpp needs it for a quantized value cache). Prints three lines:
// the prompt's token ids (BOS first when the vocabulary adds one), the `n_gen` greedy ids,
// and at each generated position the gap between the largest and second-largest logit.
//
//   g++ -O2 -std=c++17 -I$LLAMA/include -I$LLAMA/ggml/include greedy_llamacpp.cpp \
//       -L$LLAMA/build-vulkan/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build-vulkan/bin -o greedy_llamacpp
//   ./greedy_llamacpp model.gguf prompt.txt n_gen type_k type_v     (types: f16, q8_0, q4_0, ...)
#include "llama.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static ggml_type cache_type(const std::string & name) {
    static const std::map<std::string, ggml_type> types = {
        {"f32", GGML_TYPE_F32}, {"f16", GGML_TYPE_F16}, {"bf16", GGML_TYPE_BF16},
        {"q8_0", GGML_TYPE_Q8_0}, {"q4_0", GGML_TYPE_Q4_0}, {"q4_1", GGML_TYPE_Q4_1},
        {"iq4_nl", GGML_TYPE_IQ4_NL}, {"q5_0", GGML_TYPE_Q5_0}, {"q5_1", GGML_TYPE_Q5_1},
    };
    auto it = types.find(name);
    if (it == types.end()) { fprintf(stderr, "unknown cache type %s\n", name.c_str()); exit(1); }
    return it->second;
}

int main(int argc, char ** argv) {
    if (argc != 6) { fprintf(stderr, "usage: %s model.gguf prompt.txt n_gen type_k type_v\n", argv[0]); return 1; }
    std::ifstream pf(argv[2]);
    std::stringstream ss; ss << pf.rdbuf();
    std::string prompt = ss.str();
    if (prompt.empty()) { fprintf(stderr, "empty prompt\n"); return 1; }
    const int n_gen = atoi(argv[3]);

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> toks(prompt.size() + 16);
    int n = llama_tokenize(vocab, prompt.c_str(), prompt.size(), toks.data(), toks.size(), true, false);
    if (n < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    toks.resize(n);

    auto cp = llama_context_default_params();
    cp.n_ctx = n + n_gen + 16;
    cp.n_batch = n;
    cp.n_ubatch = n;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cache_type(argv[4]);
    cp.type_v = cache_type(argv[5]);
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    if (llama_decode(ctx, llama_batch_get_one(toks.data(), n))) { fprintf(stderr, "decode failed\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> gen;
    std::vector<float> gap;
    for (int g = 0; g < n_gen; g++) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        llama_token best = 0, second = 1;
        if (logits[second] > logits[best]) std::swap(best, second);
        for (int v = 2; v < n_vocab; v++) {
            if (logits[v] > logits[best]) { second = best; best = v; }
            else if (logits[v] > logits[second]) second = v;
        }
        gen.push_back(best);
        gap.push_back(logits[best] - logits[second]);
        if (llama_decode(ctx, llama_batch_get_one(&best, 1))) { fprintf(stderr, "decode failed\n"); return 1; }
    }
    for (int i = 0; i < n; i++) printf(i ? ",%d" : "%d", toks[i]);
    printf("\n");
    for (int i = 0; i < n_gen; i++) printf(i ? ",%d" : "%d", gen[i]);
    printf("\n");
    for (int i = 0; i < n_gen; i++) printf(i ? ",%.4f" : "%.4f", gap[i]);
    printf("\n");
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
