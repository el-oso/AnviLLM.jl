// Runs token ids through llama.cpp's dory2 graph in one batch, in ubatches of UBATCH, and saves through the eval
// callback the output of the named virtual layers and the final norm for every position:
//   <outdir>/l_out-<il>.bin    the output of virtual layer il (0-based) after its residual, `cb(cur, "l_out", il)`
//   <outdir>/result_norm.bin   the output of the final norm
// Each file holds four little-endian int64 dims (ne0, n_tokens, 1, 1), then the float32 values, ne0 fastest; the
// columns of successive ubatches follow one another in position order.
//
//   g++ -O2 -std=c++17 -I$LLAMA/include -I$LLAMA/ggml/include dump_llamacpp.cpp
//       -L$LLAMA/build-cpu/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build-cpu/bin -o dump_llamacpp
// (one command line; f64_vs_llamacpp.jl builds it this way).
//   ./dump_llamacpp model.gguf ids.txt outdir LAYERS UBATCH THREADS [--override-kv KEY=int:N|str:S]...
// ids.txt holds one token id per line; LAYERS is a comma-separated list of virtual layer indices.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct column_store {
    int64_t ne0 = 0;
    std::vector<float> values;
};

struct state {
    std::set<std::string> wanted;
    std::map<std::string, column_store> saved;
};

// Appends the elements of a 2-D tensor densely, ne0 fastest, following its strides.
static void append(column_store & dst, const ggml_tensor * t) {
    if (t->ne[2] != 1 || t->ne[3] != 1 || (dst.ne0 && dst.ne0 != t->ne[0])) {
        fprintf(stderr, "%s has an unexpected shape\n", t->name);
        exit(1);
    }
    dst.ne0 = t->ne[0];
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    std::vector<float> & dense = dst.values;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    float v;
                    std::memcpy(&v, buf.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], sizeof v);
                    dense.push_back(v);
                }
}

static void write(const std::string & path, const column_store & c) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    int64_t ne[4] = {c.ne0, int64_t(c.values.size()) / c.ne0, 1, 1};
    fwrite(ne, sizeof(int64_t), 4, f);
    fwrite(c.values.data(), sizeof(float), c.values.size(), f);
    fclose(f);
}

static bool cb(ggml_tensor * t, bool ask, void * ud) {
    auto * s = (state *) ud;
    if (!s->wanted.count(t->name)) return false;
    if (t->type != GGML_TYPE_F32) { fprintf(stderr, "%s is not F32\n", t->name); exit(1); }
    if (ask) return true;
    append(s->saved[t->name], t);
    return true;
}

// KEY=int:N or KEY=str:S, as llama.cpp's --override-kv.
static llama_model_kv_override parse_override(const std::string & arg) {
    llama_model_kv_override o{};
    size_t eq = arg.find('=');
    if (eq == std::string::npos || eq >= sizeof o.key) { fprintf(stderr, "bad --override-kv %s\n", arg.c_str()); exit(1); }
    std::strncpy(o.key, arg.substr(0, eq).c_str(), sizeof o.key - 1);
    std::string v = arg.substr(eq + 1);
    if (v.rfind("int:", 0) == 0) {
        o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        o.val_i64 = std::stoll(v.substr(4));
    } else if (v.rfind("str:", 0) == 0 && v.size() - 4 < sizeof o.val_str) {
        o.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::strncpy(o.val_str, v.substr(4).c_str(), sizeof o.val_str - 1);
    } else {
        fprintf(stderr, "bad --override-kv %s: expected int:N or str:S\n", arg.c_str());
        exit(1);
    }
    return o;
}

int main(int argc, char ** argv) {
    if (argc < 7 || (argc - 7) % 2) {
        fprintf(stderr, "usage: %s model.gguf ids.txt outdir LAYERS UBATCH THREADS [--override-kv KEY=TYPE:VALUE]...\n", argv[0]);
        return 1;
    }
    std::vector<llama_token> toks;
    {
        std::ifstream f(argv[2]);
        for (long v; f >> v;) toks.push_back((llama_token) v);
    }
    const int n = toks.size();
    if (n == 0) { fprintf(stderr, "no token ids in %s\n", argv[2]); return 1; }

    state s;
    const std::string outdir = argv[3];
    s.wanted.insert("result_norm");
    {
        std::stringstream ls(argv[4]);
        for (std::string il; std::getline(ls, il, ',');) s.wanted.insert("l_out-" + std::to_string(std::stoi(il)));
    }
    const int ubatch = atoi(argv[5]);
    const int threads = atoi(argv[6]);
    if (ubatch < 1 || threads < 1) { fprintf(stderr, "UBATCH and THREADS must be positive\n"); return 1; }

    std::vector<llama_model_kv_override> overrides;
    for (int i = 7; i < argc; i += 2) {
        if (std::strcmp(argv[i], "--override-kv")) { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
        overrides.push_back(parse_override(argv[i + 1]));
    }
    overrides.push_back(llama_model_kv_override{});

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.kv_overrides = overrides.data();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }

    auto cp = llama_context_default_params();
    cp.n_ctx = n;
    cp.n_batch = n;
    cp.n_ubatch = ubatch;
    cp.n_threads = cp.n_threads_batch = threads;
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
    for (const auto & w : s.wanted)
        if (!s.saved.count(w)) { fprintf(stderr, "the graph has no tensor %s\n", w.c_str()); return 1; }
    for (const auto & [name, c] : s.saved) {
        if (int64_t(c.values.size()) != c.ne0 * n) { fprintf(stderr, "%s has %zu values, not %d columns\n", name.c_str(), c.values.size(), n); return 1; }
        write(outdir + "/" + name + ".bin", c);
    }
    fprintf(stderr, "dump_llamacpp: %d tokens, saved %zu tensors\n", n, s.saved.size());
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
