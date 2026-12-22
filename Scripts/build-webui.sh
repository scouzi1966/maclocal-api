#!/usr/bin/env bash
# Build the pinned UI with AFM fixes without changing the llama.cpp worktree.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
ui="$root/vendor/llama.cpp/ui"
revision="$(git -C "$root/vendor/llama.cpp" rev-parse --short=12 HEAD)"
stage="$(mktemp -d "$root/.webui-build.XXXXXXXX")"
cleanup_stage() {
    # Finder can recreate .DS_Store while node_modules is being removed
    # on an external volume. Limit retries to our temporary directory
    # and let a persistent failure surface on the final attempt.
    local attempt
    local -r max_attempts=3
    for ((attempt = 1; attempt < max_attempts; attempt++)); do
        rm -rf "$stage" 2>/dev/null && return 0
    done
    rm -rf "$stage"
}
trap cleanup_stage EXIT
# Llama Chat imports its sibling libraries by relative path. Stage both so
# npm and the AFM overlay never write into the pinned submodule.
rsync -a --exclude node_modules --exclude .svelte-kit --exclude dist "$ui/" "$stage/"
(
    cd "$stage/apps/chat"
    git apply --no-index "$root/Scripts/patches/webui-chat.patch"
    # Older npm 11 releases otherwise try to add SvelteKit 2 for an optional
    # peer despite the upstream lock selecting SvelteKit 3.
    npm ci --legacy-peer-deps --no-audit --no-fund
    LLAMA_UI_OUT_DIR=./dist LLAMA_BUILD_NUMBER="$revision" npm run build
)
dist="$stage/apps/chat/dist"
"$root/Scripts/verify-webui.sh" "$dist"
mkdir -p "$root/Resources"
# Atomically exchange complete directories on macOS. A failed swap leaves
# the previous UI intact and the existing trap cleans up the staged copy.
python3 - "$dist" "$root/Resources/webui" <<'SWAP'
import ctypes, os, sys
src, dst = sys.argv[1:]
if not os.path.lexists(dst):
    os.rename(src, dst)
elif os.path.islink(dst) or not os.path.isdir(dst):
    raise SystemExit("Refusing to replace a non-directory WebUI path")
else:
    swap = ctypes.CDLL(None, use_errno=True).renamex_np
    swap.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    swap.restype = ctypes.c_int
    if swap(os.fsencode(src), os.fsencode(dst), 0x00000002):  # RENAME_SWAP
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
SWAP
