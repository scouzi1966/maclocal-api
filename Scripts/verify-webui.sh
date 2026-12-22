#!/usr/bin/env bash

# Validate the generated llama.cpp WebUI directory used by -w/--webui.

set -euo pipefail

WEBUI_DIR="${1:-Resources/webui}"

if [[ ! -d "$WEBUI_DIR" ]]; then
    echo "[ERROR] Required WebUI directory is missing: $WEBUI_DIR" >&2
    exit 1
fi

required=(
    "index.html"
    "manifest.webmanifest"
    "sw.js"
    "service-worker.js"
    "config.json"
    "build.json"
    "_app/version.json"
)

for relative in "${required[@]}"; do
    if [[ ! -s "$WEBUI_DIR/$relative" ]]; then
        echo "[ERROR] Required WebUI payload is missing or empty: $relative" >&2
        exit 1
    fi
done

if [[ -n "$(find "$WEBUI_DIR" -type l -print -quit)" ]]; then
    echo "[ERROR] WebUI payload must not contain symbolic links" >&2
    exit 1
fi

# Llama Chat now splits its application across entry points and lazy chunks.
# Its service worker lists the entire immutable asset set, including fonts.
python3 - "$WEBUI_DIR" <<'PY'
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
index = (root / "index.html").read_text()
worker = (root / "service-worker.js").read_text()
if not re.search(r"<html\b", index, re.I):
    sys.exit("[ERROR] WebUI index.html is not an HTML document")

def assets(text):
    return set(re.findall(r"_app/immutable/[\w./-]+", text))

precache = assets(worker)
files = {p.relative_to(root).as_posix() for p in (root / "_app/immutable").rglob("*")
         if p.is_file() and p.stat().st_size and not p.name.startswith(".")}
missing = (precache | assets(index)) - files
if missing:
    sys.exit(f"[ERROR] Missing or empty WebUI asset: {min(missing)}")
if files - precache:
    sys.exit(f"[ERROR] Unexpected WebUI asset: {min(files - precache)}")
for name in ("start", "app", "payload"):
    entries = list((root / "_app/immutable/entry").glob(f"{name}.*.js"))
    if len(entries) != 1 or entries[0].relative_to(root).as_posix() not in assets(index):
        sys.exit(f"[ERROR] Expected one WebUI {name} entry referenced by index.html")
if not any(path.endswith(".css") for path in precache):
    sys.exit("[ERROR] Missing WebUI stylesheet")
PY

echo "[webui] verified: $WEBUI_DIR"
