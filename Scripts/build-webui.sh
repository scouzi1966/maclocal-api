#!/usr/bin/env bash
# Build the pinned UI with AFM fixes without changing the llama.cpp worktree.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
ui="$root/vendor/llama.cpp/tools/ui"
stage="$(mktemp -d "$root/.webui-build.XXXXXXXX")"
trap 'rm -rf "$stage"' EXIT
rsync -a --exclude node_modules --exclude .svelte-kit --exclude dist "$ui/" "$stage/"
(
    cd "$stage"
    git apply --no-index "$root/Scripts/patches/webui-chat.patch"
    npm ci --no-audit --no-fund
    npm run build
)
"$root/Scripts/verify-webui.sh" "$stage/dist"
mkdir -p "$root/Resources/webui"
rsync -a --delete "$stage/dist/" "$root/Resources/webui/"
