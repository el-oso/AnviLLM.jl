#!/usr/bin/env bash
# Creates the CUDA test environment on wintermute (once; run it as an xcjob job without the GPU
# lock). The environment lives outside the repository so that no tracked Project.toml changes:
# AnviLLM and GGUFForge are developed from their checkouts, CUDA and the dependencies of
# test/Project.toml are added.
set -euo pipefail
root="$HOME/Documents/claude"
env_dir="$root/anvillm-cuda-env"
mkdir -p "$env_dir"
julia +1.13 --project="$env_dir" -e '
    using Pkg, TOML
    root = ARGS[1]
    Pkg.develop([PackageSpec(path = joinpath(root, "GGUFForge.jl")), PackageSpec(path = joinpath(root, "AnviLLM.jl"))])
    tdeps = TOML.parsefile(joinpath(root, "AnviLLM.jl", "test", "Project.toml"))["deps"]
    names = sort!(collect(setdiff(keys(tdeps), ("GGUFForge",))))
    Pkg.add([PackageSpec(name = n, uuid = tdeps[n]) for n in names])
    Pkg.add("CUDA")
    Pkg.precompile()
    Pkg.status()
' "$root"
