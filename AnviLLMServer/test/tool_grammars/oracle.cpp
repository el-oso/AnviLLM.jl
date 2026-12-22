// Reads JSON lines on stdin and prints, for each, what llama.cpp makes of a chat request for the
// chat template whose path is argv[1]: the grammar, whether it is lazy, its triggers, the
// preserved tokens, the generation prompt, the thinking tags and the template's capability to
// call several tools at once. A request line has `tools`, `tool_choice` ("auto", "none" or
// "required"), and optionally `parallel_tool_calls` (default: the template's capability),
// `reasoning_format` ("none" or "auto"), `enable_thinking`. Build against a llama.cpp checkout L
// and its build directory B (a CPU build suffices):
//
//   g++ -std=c++17 oracle.cpp -o oracle -I$L/common -I$L/include -I$L/ggml/include -I$L/vendor \
//       -I$L/src -L$B/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$B/bin
#include "chat.h"
#include <iostream>
#include <fstream>
#include <sstream>

int main(int argc, char ** argv) {
    std::ifstream f(argv[1]);
    std::stringstream ss; ss << f.rdbuf();
    auto tmpls = common_chat_templates_ptr(common_chat_templates_init(nullptr, ss.str()));
    auto caps = common_chat_templates_get_caps(tmpls.get());
    std::string line;
    while (std::getline(std::cin, line)) {
        common_json c = common_json::parse(line);
        common_json out;
        try {
            common_chat_templates_inputs in;
            common_chat_msg user; user.role = "user"; user.content = "hi";
            in.messages = { user };
            if (c.contains("tools") && !c["tools"].empty()) in.tools = common_chat_tools_parse_oaicompat(c["tools"]);
            in.tool_choice = common_chat_tool_choice_parse_oaicompat(common_json(c.value("tool_choice", std::string("auto"))), in.tools);
            in.parallel_tool_calls = c.value("parallel_tool_calls", caps.at("supports_parallel_tool_calls").get<bool>());
            in.reasoning_format = c.value("reasoning_format", std::string("auto")) == "none" ? COMMON_REASONING_FORMAT_NONE : COMMON_REASONING_FORMAT_AUTO;
            in.enable_thinking = c.value("enable_thinking", true);
            if (c.contains("json_schema")) in.json_schema = c["json_schema"].dump();
            auto p = common_chat_templates_apply(tmpls.get(), in);
            common_json trig = common_json::array();
            for (const auto & t : p.grammar_triggers) {
                trig.push_back({ {"type", (int) t.type}, {"value", t.value} });
            }
            out = {
                {"grammar", p.grammar}, {"grammar_lazy", p.grammar_lazy}, {"grammar_triggers", trig},
                {"preserved_tokens", p.preserved_tokens}, {"generation_prompt", p.generation_prompt},
                {"thinking_start_tag", p.thinking_start_tag}, {"thinking_end_tags", p.thinking_end_tags},
                {"supports_thinking", p.supports_thinking}, {"additional_stops", p.additional_stops},
                {"supports_parallel_tool_calls", caps.at("supports_parallel_tool_calls")},
                {"parallel_tool_calls", in.parallel_tool_calls},
            };
        } catch (const std::exception & e) {
            out = { {"error", e.what()} };
        }
        std::cout << out.dump() << std::endl;
    }
}
