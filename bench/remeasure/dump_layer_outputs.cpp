// Runs one prompt through llama.cpp and saves the reference for a layer-by-layer check of
// a forward pass:
//   <outdir>/tokens.txt     the prompt's token ids (BOS first), one per line
//   <outdir>/<name>.bin     every graph tensor whose name (without its "-<layer>" suffix)
//                           is in `NAMES`, for all prompt positions: four little-endian
//                           int64 dims (ne0..ne3), then the float32 values, ne0 fastest
//   <outdir>/generated.txt  the next `n_gen` tokens by greedy decoding, one per line
// Logits are computed for every prompt position, so `result_output` covers all of them.
//
//   g++ -O2 -std=c++17 -I$LLAMA/include -I$LLAMA/ggml/include dump_layer_outputs.cpp \
//       -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o dump_layer_outputs
//   ./dump_layer_outputs model.gguf prompt.txt outdir n_gen
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static const std::set<std::string> NAMES = {
    "inp_scaled", "attn_norm", "Qcur", "Qcur_normed", "Qcur_pos", "Kcur", "Kcur_normed", "Kcur_pos",
    "Vcur", "Vcur_normed", "kqv_out", "attn_post_norm", "attn_out", "ffn_norm", "ffn_out",
    "ffn_post_norm", "l_out", "result_norm", "result_output",
    // gated attention and delta-net mixers (qwen35)
    "attn_pregate", "attn_gated", "attn_output", "attn_residual", "post_ffn", "conv_output_silu",
    "q_conv_predelta", "k_conv_predelta", "v_conv_predelta", "final_output", "linear_attn_out",
    // experts beside a gated shared expert (qwen35moe)
    "ffn_moe_out", "ffn_shexp", "ffn_shexp_gated", "post_moe",
};

struct state {
    std::string outdir;
    bool active = true;
    int saved = 0;
};

static std::string base_name(const char * name) {
    std::string s = name;
    size_t d = s.rfind('-');
    if (d != std::string::npos && d + 1 < s.size() && s.find_first_not_of("0123456789", d + 1) == std::string::npos) s.resize(d);
    return s;
}

// Writes the elements densely, ne0 fastest, following the tensor's strides.
static void save(const std::string & path, const ggml_tensor * t) {
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    std::vector<float> dense;
    dense.reserve(ggml_nelements(t));
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    float v;
                    std::memcpy(&v, buf.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], sizeof v);
                    dense.push_back(v);
                }
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    int64_t ne[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    fwrite(ne, sizeof(int64_t), 4, f);
    fwrite(dense.data(), sizeof(float), dense.size(), f);
    fclose(f);
}

static bool cb(ggml_tensor * t, bool ask, void * ud) {
    auto * s = (state *) ud;
    if (!s->active || t->type != GGML_TYPE_F32 || !NAMES.count(base_name(t->name))) return false;
    if (ask) return true;
    save(s->outdir + "/" + t->name + ".bin", t);
    s->saved++;
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 5) { fprintf(stderr, "usage: %s model.gguf prompt.txt outdir n_gen\n", argv[0]); return 1; }
    std::ifstream pf(argv[2]);
    std::stringstream ss; ss << pf.rdbuf();
    std::string prompt = ss.str();
    if (prompt.empty()) { fprintf(stderr, "empty prompt\n"); return 1; }
    const int n_gen = atoi(argv[4]);

    state s; s.outdir = argv[3];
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
    {
        std::ofstream tf(s.outdir + "/tokens.txt");
        for (auto t : toks) tf << t << "\n";
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = n + n_gen + 16;
    cp.n_batch = n;
    cp.n_ubatch = n;
    cp.cb_eval = cb;
    cp.cb_eval_user_data = &s;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = true;
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
    llama_batch_free(batch);
    fprintf(stderr, "prompt tokens %d, saved %d tensors\n", n, s.saved);

    // Greedy continuation, one token at a time, without saving tensors.
    s.active = false;
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::ofstream gf(s.outdir + "/generated.txt");
    llama_token next = 0;
    for (int g = 0; g < n_gen; g++) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        next = 0;
        for (int v = 1; v < n_vocab; v++) if (logits[v] > logits[next]) next = v;
        gf << next << "\n";
        if (llama_decode(ctx, llama_batch_get_one(&next, 1))) { fprintf(stderr, "decode failed\n"); return 1; }
    }
    fprintf(stderr, "generated %d tokens\n", n_gen);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
