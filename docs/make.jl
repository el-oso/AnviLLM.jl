using Documenter
using DocumenterVitepress
using AnviLLM

# VitePress rejects a build with dead links, and Documenter leaves an unresolved `@ref` as
# one. Docstrings in src/ link to bindings outside this site (`@strict_contract`), so the
# build uses DocumenterVitepress's default VitePress config with `ignoreDeadLinks` added.
# Documenter still reports each unresolved reference as a warning.
let dir = joinpath(@__DIR__, "src", ".vitepress")
    mkpath(dir)
    template = joinpath(pkgdir(DocumenterVitepress), "template", "src", ".vitepress", "config.mts")
    config = read(template, String)
    anchor = "  cleanUrls: true,"
    occursin(anchor, config) || error("DocumenterVitepress's config.mts changed; update docs/make.jl")
    write(joinpath(dir, "config.mts"), replace(config, anchor => anchor * "\n  ignoreDeadLinks: true,"; count = 1))
end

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
        "Architecture" => "architecture.md",
        "Quantization" => "quantization.md",
        "Prompt chunks" => "prompts.md",
        "API" => "api.md",
    ],
    checkdocs = :none,
    warnonly = true,
    remotes = nothing,
)
