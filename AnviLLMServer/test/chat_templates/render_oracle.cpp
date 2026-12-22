// Reads one JSON request body per line on stdin and prints, per line, the prompt llama-server's
// /apply-template returns for it ({"prompt": ...}) or the error it raises ({"error": ...}), for the
// chat template in argv[1], rendered with an empty BOS and no model. Build against a llama.cpp
// checkout L and its build directory B (CPU build of the targets llama-common and server-context,
// configured with LLAMA_BUILD_TOOLS and LLAMA_BUILD_SERVER on):
//
//   g++ -std=c++17 render_oracle.cpp -o render_oracle -I$L/common -I$L/include -I$L/ggml/include \
//       -I$L/vendor -I$L/tools/server -I$L/tools/mtmd -L$B/bin -L$B/tools/server -L$B/common \
//       -L$B/vendor/hash -lserver-context -lvendor-hash -lmtmd -lllama-common -lllama-common-base \
//       -lllama -lggml -lggml-base -Wl,-rpath,$B/bin
#include "server-common.h"
#include <fstream>
#include <iostream>
#include <sstream>

int main(int argc, char ** argv) {
    std::ifstream f(argv[1]);
    std::stringstream ss;
    ss << f.rdbuf();
    server_chat_params opt;
    opt.use_jinja         = true;
    opt.prefill_assistant = true;
    opt.reasoning_format  = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.chat_template_kwargs["preserve_reasoning"] = "true";
    opt.tmpls             = common_chat_templates_init(nullptr, ss.str());
    opt.allow_image = opt.allow_audio = opt.allow_video = false;
    opt.enable_thinking   = common_chat_templates_support_enable_thinking(opt.tmpls.get());
    std::string line;
    while (std::getline(std::cin, line)) {
        json out;
        try {
            json body = json::parse(line);
            std::vector<raw_buffer> files;
            common_chat_session session;
            json data = oaicompat_chat_params_parse(nullptr, body, opt, files, session);
            out = { { "prompt", data.at("prompt") } };
            for (const char * key : { "reasoning_budget_tokens", "reasoning_budget_start_tag", "reasoning_budget_end_tags" }) {
                if (data.contains(key)) out[key] = data.at(key);
            }
        } catch (const std::exception & e) {
            out = { { "error", e.what() } };
        }
        std::cout << out.dump() << std::endl;
    }
}
