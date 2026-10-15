// Tokenizes a text file with llama.cpp's vocabulary for a GGUF (vocab only, no weights)
// and prints the token ids, one per line, to stdout. With a repeat count, it instead
// tokenizes the file that many times and prints the median time per call in
// microseconds, so the Julia tokenizer can be timed on the same input.
//
//   g++ -O2 -std=c++17 -I$LLAMA/include -I$LLAMA/ggml/include tokenize_ref.cpp \
//       -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o tokenize_ref
//   ./tokenize_ref model.gguf text.txt parse_special(0|1) [repeats]
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void quiet(ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf text.txt parse_special [repeats]\n", argv[0]);
        return 1;
    }
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ifstream in(argv[2], std::ios::binary);
    std::stringstream ss; ss << in.rdbuf();
    const std::string text = ss.str();
    const bool parse_special = atoi(argv[3]) != 0;
    const int repeats = argc > 4 ? atoi(argv[4]) : 0;

    std::vector<llama_token> toks(text.size() + 16);
    auto run = [&]() {
        int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, parse_special);
        if (n < 0) { fprintf(stderr, "token buffer too small\n"); exit(1); }
        return n;
    };
    if (repeats > 0) {
        run();
        std::vector<double> ts;
        for (int i = 0; i < repeats; i++) {
            auto t0 = std::chrono::steady_clock::now();
            run();
            ts.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ts.begin(), ts.end());
        printf("%d tokens, %zu bytes, median %.1f us\n", run(), text.size(), ts[ts.size() / 2]);
    } else {
        const int n = run();
        for (int i = 0; i < n; i++) printf("%d\n", toks[i]);
    }
    llama_model_free(model);
    return 0;
}
