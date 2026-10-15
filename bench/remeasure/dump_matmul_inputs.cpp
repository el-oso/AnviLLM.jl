// Runs one prompt through llama.cpp and saves, for every weight that a MUL_MAT or
// MUL_MAT_ID node reads, that node's F32 input activations (src1), the first time the
// weight is used. One file per weight, `<outdir>/<weight name>.bin`: four little-endian
// int64 dims (ne0..ne3, ne0 = K), then ne0*ne1*ne2*ne3 float32 values, ne0 fastest.
// For MUL_MAT_ID it also saves the expert ids (src2) as `<weight name>.ids.bin`: four
// int64 dims, then int32 values.
//
//   g++ -O2 -std=c++17 -I$LLAMA/include -I$LLAMA/ggml/include dump_matmul_inputs.cpp \
//       -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o dump_matmul_inputs
//   ./dump_matmul_inputs model.gguf prompt.txt outdir
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdint>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct state {
    std::string outdir;
    std::set<std::string> seen;
    int saved = 0;
};

// Writes the elements densely, ne0 fastest, following the tensor's strides: the expert ids
// of MUL_MAT_ID are a view with a row stride larger than the row.
static void save(const std::string & path, const ggml_tensor * t) {
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    const size_t es = ggml_type_size(t->type);
    if (ggml_blck_size(t->type) != 1) { fprintf(stderr, "%s: block-quantized type\n", t->name); exit(1); }
    std::vector<uint8_t> dense;
    dense.reserve(ggml_nelements(t) * es);
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    const uint8_t * p = buf.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                    dense.insert(dense.end(), p, p + es);
                }
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    int64_t ne[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    fwrite(ne, sizeof(int64_t), 4, f);
    fwrite(dense.data(), 1, dense.size(), f);
    fclose(f);
}

static bool cb(ggml_tensor * t, bool ask, void * ud) {
    auto * s = (state *) ud;
    if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) return false;
    const ggml_tensor * w = t->src[0];
    const ggml_tensor * x = t->src[1];
    std::string name = w->name;
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || name.empty() || s->seen.count(name)) return false;
    if (ask) return true;
    s->seen.insert(name);
    save(s->outdir + "/" + name + ".bin", x);
    if (t->op == GGML_OP_MUL_MAT_ID) save(s->outdir + "/" + name + ".ids.bin", t->src[2]);
    s->saved++;
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s model.gguf prompt.txt outdir\n", argv[0]); return 1; }
    std::ifstream pf(argv[2]);
    std::stringstream ss; ss << pf.rdbuf();
    std::string prompt = ss.str();
    if (prompt.empty()) { fprintf(stderr, "empty prompt\n"); return 1; }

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

    auto cp = llama_context_default_params();
    cp.n_ctx = n + 16;
    cp.n_batch = n;
    cp.n_ubatch = n;
    cp.cb_eval = cb;
    cp.cb_eval_user_data = &s;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    if (llama_decode(ctx, llama_batch_get_one(toks.data(), n))) { fprintf(stderr, "decode failed\n"); return 1; }
    fprintf(stderr, "tokens %d, saved inputs for %d weights\n", n, s.saved);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
