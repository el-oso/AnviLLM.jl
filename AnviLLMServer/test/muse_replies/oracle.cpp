// Reads JSON lines {"text","partial","tools","tool_choice"} on stdin and prints llama.cpp's parse
// of each for the Muse Glimmer template (path in argv[1]), as generate.jl needs. Build against a
// llama.cpp checkout L and its build directory B (CPU build suffices):
//
//   g++ -std=c++17 oracle.cpp -o oracle -I$L/common -I$L/include -I$L/ggml/include -I$L/vendor \
//       -I$L/src -L$B/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$B/bin
#include "chat.h"
#include "chat-peg-parser.h"
#include "peg-parser.h"
#include <iostream>
#include <fstream>
#include <sstream>

int main(int argc, char ** argv) {
    std::ifstream f(argv[1]);
    std::stringstream ss; ss << f.rdbuf();
    auto tmpls = common_chat_templates_ptr(common_chat_templates_init(nullptr, ss.str()));
    std::string line;
    while (std::getline(std::cin, line)) {
        common_json c = common_json::parse(line);
        common_chat_templates_inputs in;
        common_chat_msg user; user.role = "user"; user.content = "hi";
        in.messages = { user };
        if (c.contains("tools") && !c["tools"].empty()) in.tools = common_chat_tools_parse_oaicompat(c["tools"]);
        in.parallel_tool_calls = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
        const std::string choice = c.value("tool_choice", "auto");
        if (choice == "none") in.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;
        if (choice == "required") in.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        auto params = common_chat_templates_apply(tmpls.get(), in);
        common_chat_parser_params pp(params);
        common_json out;
        try {
            auto msg = common_chat_peg_parse(params.parser, common_chat_input(c["text"].get<std::string>()), c.value("partial", false), pp);
            out = common_chat_msgs_to_json_oaicompat(std::vector<common_chat_msg>{ msg }).at(0);
            out.erase("role");
        } catch (const std::exception & e) {
            out = { {"error", e.what()} };
        }
        std::cout << out.dump() << std::endl;
    }
}
