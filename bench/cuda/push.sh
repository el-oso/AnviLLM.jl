#!/usr/bin/env bash
# Copies this checkout and GGUFForge.jl to wintermute, at the same paths relative to
# ~/Documents/claude that they have here, so that the [sources] paths resolve. The copies are
# never edited on wintermute.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
forge="$(cd "$here/../../../../GGUFForge.jl" 2>/dev/null && pwd || echo "$HOME/Documents/claude/GGUFForge.jl")"
host="${WM_HOST:-wintermute}"
ssh -o BatchMode=yes "$host" 'mkdir -p ~/Documents/claude/AnviLLM.jl ~/Documents/claude/GGUFForge.jl'
rsync -a --delete --exclude .git --exclude .claude --exclude Manifest.toml -e 'ssh -o BatchMode=yes' \
    "$here/" "$host:Documents/claude/AnviLLM.jl/"
rsync -a --delete --exclude .git --exclude Manifest.toml -e 'ssh -o BatchMode=yes' \
    "$forge/" "$host:Documents/claude/GGUFForge.jl/"
