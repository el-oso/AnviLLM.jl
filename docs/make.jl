using Documenter
using DocumenterVitepress
using AnviLLM

makedocs(;
    sitename = "AnviLLM.jl",
    modules = [AnviLLM],
    authors = "el_oso",
    format = DocumenterVitepress.MarkdownVitepress(;
        repo = "github.com/el-oso/AnviLLM.jl",
        devbranch = "master",
        devurl = "dev",
    ),
    pages = [
        "Home" => "index.md",
        "Models" => "models.md",
        "Architecture" => "architecture.md",
        "Quantization" => "quantization.md",
        "Prompt chunks" => "prompts.md",
        "Speculative decoding" => "speculative.md",
        "Server" => "server.md",
        "API" => "api.md",
    ],
    checkdocs = :none,
    warnonly = true,
    remotes = nothing,
)
