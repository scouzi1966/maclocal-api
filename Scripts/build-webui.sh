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
mkdir -p "$root/Resources"
# Atomically exchange complete directories on macOS. A failed swap leaves
# the previous UI intact and the existing trap cleans up the staged copy.
python3 - "$stage/dist" "$root/Resources/webui" <<'SWAP'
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
