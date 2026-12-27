#!/usr/bin/env python3
"""Rebuild or check the AFM interface index. Python 3.9+, standard library, offline."""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLI = ROOT / "Sources/AFMCLI"
SERVER = ROOT / "Sources/AFMServer"
MAIN = (CLI / "main.swift").read_text()
VERSION = re.search(r'version: String\? = "(v[^"]+)"', (ROOT / "Sources/AFMKit/BuildInfo.swift").read_text())[1]
PIN = re.search(r'AFMKit\.git",\s*exact: "([^"]+)"', (ROOT / "Package.swift").read_text())[1]

# Frozen values from the pinned SDK, CLI and MusicBackend. Review on upgrades.
DEFAULTS = {
    "EmbeddingModelRegistry.defaultModelID": "apple-nl-contextual-en",
    "EmbeddingsCommand.defaultPort": 9998,
    "EmbeddingsCommand.defaultHostname": "127.0.0.1",
    "MLXModelService.defaultMaximumResponseTokens": 8192,
    "MusicBackend.defaultDuration": 30.0,
    "MusicBackend.defaultRadioTempo": 96,
    "MusicBackend.defaultRadioBars": 24,
    "MusicRadio.defaultPrompt": "Late-night jazz club, warm acoustic sound, medium swing",
    "ACEMusic.modelID": "ACE-Music/ACE-Music-V1-Flash",
    "dwarfStarCanonicalPrompt": "Count upward from 1, separated only by commas. Continue until stopped.",
    ".mlx": "mlx",
}

COMMANDS = {
    "RootCommand": ("afm", "Foundation Models, gateway, server, prompt or TUI"),
    "MlxCommand": ("afm mlx", "Open checkpoints, evaluations and compatible GGUF runtime"),
    "MLXConvertCommand": ("afm mlx-convert", "Convert a local checkpoint into a separate directory"),
    "MLXAlignExecutorCommand": ("afm mlx-align-executor", "Rewrite executor weights in place"),
    "DwarfStarBenchmarkCommand": ("afm dwarfstar-bench", "Measure the in-process GGUF runtime"),
    "EmbeddingsCommand": ("afm embed", "Dedicated Apple NaturalLanguage server"),
    "VisionCommand": ("afm vision", "Apple Vision file analysis"),
    "MusicCommand": ("afm music", "Render a song to disk"),
    "RadioCommand": ("afm radio", "Continuous playback or finite recording"),
    "SpeechCommand": ("afm speech", "Apple speech subcommands"),
    "SpeechVoicesCommand": ("afm speech voices", "List available voices"),
    "SpeechTranscribeCommand": ("afm speech transcribe", "Audio to text"),
    "SpeechSynthesizeCommand": ("afm speech synthesize", "Text to audio"),
}

RULES = {
    "afm": ["No subcommand selects Foundation Models. A prompt or piped text selects one shot.",
            "Use gateway only on the root server.", "TUI requires interactive stdin and stdout. Exclude webui, single-prompt, Telegram and gateway.",
            "Telegram requires interactive server mode and a numeric user allowlist.",
            "Rate limit requests >= 0 and window > 0."],
    "afm mlx": ["Use -m in automation. Bare IDs default to mlx-community. Use an absolute path to pin local assets.",
                "TUI requires interactive stdin and stdout. Exclude webui, single-prompt, Telegram, raw, json and openclaw-config. Gateway is invalid.",
                "Rate limit requests >= 0 and window > 0. Telegram requires interactive server mode.",
                "Prefix caching defaults on. Explicit disable wins. MTP defaults off. Explicit --profile overrides a saved model preference. Otherwise use manual CLI defaults. Speed can approximate DeepSeek prefill.",
                "no-think overrides reasoning effort and template kwargs. Media requires a compatible model.",
                "Evaluation requires native MLX and excludes single-prompt, media, webui, openclaw-config, Telegram, tools-json, raw, json, concurrent, tui, no-alt-screen and max-kv-size.",
                "DwarfStar accepts text only. Exclude vlm, media, kv-bits, mtp, eagle3, repetition-penalty, presence-penalty and guided-json.",
                "DwarfStar DSpark draft count 1..16 and confidence 0..1. GPU capture deletes an existing target."],
    "afm mlx-convert": ["Local input only. Overwrite deletes output directory. Only dwarfstar-executor requires and accepts template-gguf."],
    "afm mlx-align-executor": ["Destructive in-place migration. Require authorization and a verified backup."],
    "afm dwarfstar-bench": ["Existing local compatible GGUF. Positive tokens, runs and context. Nonnegative warmup."],
    "afm embed": ["Use --list-models to discover shipped IDs. Check returned dimensions at runtime."],
    "afm music": ["Existing writable parent. New output only. Choose one native model directory or loopback service port."],
    "afm radio": ["Bound with --sections for automation. Select one ACE backend. Recording may also play unless muted."],
    "afm vision": ["Required file is parsed before execution. Use explicit mode and format in automation."],
    "afm speech": ["Prefer explicit subcommands. Legacy positional file and -f route to transcribe. --list-voices maps to voices."],
    "afm speech voices": ["Voice availability depends on installed system voices."],
    "afm speech synthesize": ["Text is positional. Supply --output to write audio."],
    "afm speech transcribe": ["Local file required. Check language assets and permissions."],
}

NOTES = {
    "port": "Main server prefers 9999 and can fall back to an ephemeral port if unspecified.",
    "model": "With no model and interactive stdin the CLI can display a local picker.",
    "concurrent": "Default serial. Greater than 1 requests batching on eligible MLX paths.",
    "gateway": "Rejected by afm mlx. Use afm --gateway.",
    "maxLogprobs": "Runtime default 20.",
    "toolCallParser": "none, afm_adaptive_xml, deepseek_dsml, hermes, llama3_json, gemma, mistral, qwen3_xml",
    "kvEviction": "none or streaming. Streaming eviction is inactive.",
    "gpuCapture": "An existing target is removed. Use a unique path.",
    "gpuTrace": "Duration must be >= 1 second.",
    "defaultChatTemplateKwargs": "JSON object required.",
    "qwenMTPProfile": "CLI overrides AFM_QWEN_MTP_PROFILE. off, throughput-v1, throughput-v2. Set depth separately.",
    "chatTemplate": "Ignored", "trustRemoteCode": "Ignored", "dtype": "Ignored", "maxKVSize": "Ignored",
}


def reference(file, text, offset):
    return f"{file.relative_to(ROOT)}:{text.count(chr(10), 0, offset) + 1}"


def option_names(prop, spec):
    if "@" in spec:
        raise ValueError(spec)
    key = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1-\2', prop)
    key = re.sub(r'([a-z0-9])([A-Z])', r'\1-\2', key).lower()
    names = ["-" + x for x in re.findall(r'\.customShort\("(.)"\)', spec)]
    names += ["--" + x for x in re.findall(r'\.customLong\("([^"]+)"\)', spec)]
    if ".short" in spec:
        names.append("-" + prop[0])
    if "name:" not in spec or ".long" in spec or ".shortAndLong" in spec:
        names.append("--" + key)
    if not names:
        raise ValueError(spec)
    return names


DECL = re.compile(r'^    @(?:ArgumentParser\.)?(Option|Flag|Argument)\((.*?)\)\s*var (\w+)(?:: ([\w\[\]?]+))?(?: = ([^\n]+))?$', re.M | re.S)


def cli_entries():
    structs = {}
    for file in [CLI / "main.swift", *sorted(CLI.glob("*Command.swift"))]:
        text = file.read_text()
        for match in re.finditer(r'^struct (\w+): (?:Async)?ParsableCommand \{.*?^\}', text, re.M | re.S):
            name = match[1]
            if name in {"ServeCommand", "MacLocalAPI"}:  # internal implementations
                continue
            cmd, task = COMMANDS[name]
            source = match[0]
            if re.search(r'commandName: "([^"]+)"', source)[1] != cmd.split()[-1]:
                raise ValueError(cmd)
            options = []
            for decl in DECL.finditer(source):
                kind, body, prop, swift_type, default = decl.groups()
                help_text = body.split("help:", 1)[1].strip().rstrip(",").strip()
                hidden = help_text == ".hidden"
                help_text = "" if hidden else json.loads(help_text.replace(r"\(MusicBackend.defaultServicePort)", "23765"))
                value = DEFAULTS.get(default)
                if default and value is None:
                    value = json.loads(default if '"' in default else default.replace("_", ""))
                inferred = {str: "String", int: "Int", float: "Double", bool: "Bool"}.get(type(value))
                row = {
                    "names": [prop] if kind == "Argument" else option_names(prop, body.split("help:")[0]),
                    "kind": kind.lower(), "type": (swift_type or inferred).rstrip("?"),
                    "required": default is None and not swift_type.endswith("?"), "default": value,
                    "help": help_text, "source": reference(file, text, match.start() + decl.start()),
                }
                if hidden:
                    row["hidden"] = True
                if ".upToNextOption" in body:
                    row["parsing"] = "upToNextOption"
                if prop in NOTES and (cmd == "afm mlx" or (cmd == "afm" and prop == "port")):
                    row["note"] = NOTES[prop]
                options.append(row)
            if len(options) != len(re.findall(r'^    @', source, re.M)):
                raise ValueError(f"Review new declarations in {cmd}")
            structs[name] = {"command": cmd, "task": task, "constraints": RULES[cmd], "parameters": options}
    if set(COMMANDS) != set(structs):
        raise ValueError(set(COMMANDS) ^ set(structs))
    registered = set()
    for struct in ("RootCommand", "SpeechCommand"):
        text = MAIN if struct == "RootCommand" else (CLI / "SpeechCommand.swift").read_text()
        commands = text.split("struct " + struct + ":")[1].split("subcommands: [", 1)[1].split("]", 1)[0]
        registered.update(re.findall(r'(\w+Command)\.self', commands))
    if registered != set(COMMANDS) - {"RootCommand"}:
        raise ValueError("Update COMMANDS for the registered subcommands")
    return [structs[k] for k in COMMANDS]

# Human-reviewed semantics. Each path must have a Swift registration and vice versa.
ROUTES = """
GET /health main+embed Liveness JSON. Use afm --version for binary identity.
GET /v1/models main+embed Discover model IDs. Main includes auxiliary services.
GET /props main Model and server properties for clients.
GET /metrics main Prometheus text.
GET /openapi.json main API schema. Cross-check conditional routes.
GET /docs main Interactive schema viewer.
POST /v1/chat/completions main JSON messages, model, stream. Chat response or SSE.
POST /v1/chat/completions/{id}/cancel main In-flight request ID. 404 if no longer registered.
POST /v1/completions raw JSON prompt. Requires raw text generation capability.
POST /v1/responses main JSON input. Optional previous_response_id. JSON or SSE.
GET /v1/responses/{response_id} main Retrieve stored response by ID in this process.
POST /v1/messages main Messages compatibility adapter via chat.
POST /v1/tokenize tokenizer Flat text or prompt to token IDs and count.
POST /v1/count_tokens tokenizer Flat text or prompt to input_tokens.
POST /v1/messages/count_tokens tokenizer Conversation transcript estimate. Excludes exact template overhead.
POST /v1/embeddings main+embed Apple NaturalLanguage model and input text. Returns vectors.
POST /v1/vision/ocr main Apple Vision image or PDF. Use multipart file.
POST /v1/audio/transcriptions main Apple Speech transcription. Server-local file path or encoded audio in JSON.
POST /v1/audio/speech main JSON input text and voice to audio.
GET /v1/audio/voices main Discover installed voices.
POST /v1/audio/music ace JSON prompt and optional lyrics, duration and seed to music.
POST /v1/images/generations main JSON prompt to FLUX.2 Klein base64 PNG.
POST /v1/images/edits main Multipart reference image and prompt.
POST /v1/batch/completions mlx JSON requests array of 1–64 unique custom_id entries. Multiplex SSE.
POST /v1/files mlx Multipart file plus purpose=batch. Upload UTF-8 JSONL for batch processing.
GET /v1/files/{file_id} mlx File metadata.
GET /v1/files/{file_id}/content mlx File bytes.
DELETE /v1/files/{file_id} mlx Delete an uploaded or generated file.
POST /v1/batches mlx Submit input_file_id targeting /v1/chat/completions. Up to 64 lines.
GET /v1/batches mlx List batches.
GET /v1/batches/{batch_id} mlx Job status and output file ID.
POST /v1/batches/{batch_id}/cancel mlx Cancel an in-progress job.
POST /models/load main Compatibility acknowledgement for already loaded model only.
POST /models/unload main Fixed server model. Unloading is rejected.
GET /afm/runtime local-web Local runtime details including paths. Sensitive.
GET /afm/inference-profile local-web Active settings and next-launch preference for native MLX.
POST /afm/inference-profile local-web Save a choice or copy for next launch. Requires same origin and X-AFM-Profile header.
GET /afm/launcher/profile local-web Local process launch description.
POST /afm/launcher/start local-web Start a managed AFM child. Requires user authorization.
GET /afm/launcher/status local-web Managed process status.
GET /afm/launcher/log local-web Sensitive process logs.
POST /afm/launcher/stop local-web Stop managed child only with authorization.
GET /tools web Empty WebUI catalog. No shell tools.
POST /v1/streams/lookup web Empty catalog. No replay buffer.
DELETE /v1/stream web Cancel conversation using conv_id and X-AFM-Stream-Key.
GET / web-assets WebUI entry page.
GET /** web-assets Static assets and SPA fallback with API exclusions.
"""

GATES = {
    "main": "Unified AFM server. Check loaded provider capabilities and any required system assets.",
    "main+embed": "Unified AFM server and standalone afm embed.",
    "raw": "Unified server with rawTextGenerator, MLX or DwarfStar where supported.",
    "tokenizer": "Unified server. Requires exposed MLX tokenizer. Unavailable tokenizer returns 422.",
    "mlx": "Unified server with native MLX model. Registered independently of --concurrent.",
    "ace": "Unified loopback server with AFM_ACE_MUSIC_MODELS or AFM_ACE_MUSIC_PORT.",
    "local-web": "WebUI enabled. Loopback request, trusted host and origin checks.",
    "web": "WebUI enabled.",
    "web-assets": "WebUI enabled with staged assets.",
    "embed": "Dedicated afm embed only.",
}


def route_entries():
    paths = {}
    for line in ROUTES.strip().splitlines():
        method, path, gate, summary = line.split(" ", 3)
        if gate not in GATES or (method, path) in paths:
            raise ValueError(line)
        paths[method, path] = dict(method=method, path=path, gate=gate, purpose=summary, source=[])
    groups = {"app": "", "routes": "", "v1": "/v1", "speech": "/v1/audio", "images": "/v1/images"}
    sources = [SERVER / "Server.swift", CLI / "EmbeddingsCommand.swift", *sorted((SERVER / "Controllers").glob("*.swift"))]
    for file in sources:
        text = file.read_text()
        for match in re.finditer(r'^\s*((?:app|routes|v1|speech|images)(?:\.grouped\("v1"\))?)\.(on|get|post|delete|put|patch)\b(.*)', text, re.M):
            receiver, verb, args = match.groups()
            if args.startswith("(method,"):
                methods = re.search(r'for method in \[(.*?)\]', text)[1]
                for rejected in re.findall(r'\.([A-Z]+)', methods):
                    path = prefix + "/" + args.split('"')[1]
                    paths[rejected, path] = dict(method=rejected, path=path, gate="main", rejected=True,
                                                 purpose="Explicit unsupported-method response.",
                                                 source=[reference(file, text, match.start(1))])
                continue
            if verb == "on":
                verb = re.match(r'\(\.(\w+)', args)[1]
            prefix = groups.get(receiver, "/v1")
            if file.name == "VisionAPIController.swift" and receiver == "v1":
                prefix = "/v1/vision"
            fields = re.findall(r'"([^"]+)"', re.split(r', (?:body|use):|\{', args)[0])
            suffix = "/".join("{" + s[1:] + "}" if s.startswith(":") else s for s in fields)
            candidates = [prefix + "/" + suffix]
            if ".constant(operation)" in args:
                ops = re.search(r'for operation in (\[.*?\])', text)[1]
                candidates = [candidates[0] + "/" + op for op in json.loads(ops)]
            for path in candidates:
                key = (verb.upper(), path)
                if key[0] == "OPTIONS":
                    if key not in paths:
                        gate = "embed" if path == "/v1/models" else paths["POST", path]["gate"] if ("POST", path) in paths else paths["GET", path]["gate"]
                        paths[key] = dict(method="OPTIONS", path=path, gate=gate, purpose="Explicit preflight handler.", source=[])
                row = paths[key]
                row["source"].append(reference(file, text, match.start(1)))
                size = re.search(r'maxSize: ("\w+"|Self\.\w+)', args)
                if size:
                    value = size[1]
                    if value.startswith("Self."):
                        value = re.search(r'let ' + value[5:] + r': ByteCount = ("\w+")', text)[1]
                    row["collectLimit"] = json.loads(value)
    for row in paths.values():
        if not row["source"]:
            raise ValueError(row)
    return list(paths.values())


def build():
    policy = json.loads((HERE / "support.json").read_text())
    if (policy["afm"], policy["afmkit"]) != (VERSION, PIN):
        raise ValueError("Review support.json and SDK defaults for the new versions")
    tui = (ROOT / "Sources/AFMTerminalUI/TerminalChatUI.swift").read_text()
    commands = [item for group in re.findall(r'case ("/[^:]+):', tui) for item in re.findall(r'"(/[^"]+)"', group)]
    cli = cli_entries()
    routes = route_entries()
    operations = {row["method"] + " " + row["path"] for row in routes if not row.get("rejected")}
    available = {command["command"] for command in cli}
    for entry in policy["auxiliary"]:
        if entry.get("cli", "afm") not in available or not set(entry["routes"]) <= operations:
            raise ValueError(entry)
    mlx = next(command for command in cli if command["command"] == "afm mlx")
    flags = {name for param in mlx["parameters"] for name in param["names"]}
    for model in policy["checkpoints"]:
        for arg in model["args"] + model.get("optionalGreedyTextArgs", []):
            if arg.startswith("-") and arg not in flags:
                raise ValueError(arg)
    for entry in policy["chat"] + policy["checkpoints"]:
        source = entry["source"]
        if not source.startswith("https://") and not (ROOT / source).is_file():
            raise ValueError(source)
    return {
        "format": 1, "afm": VERSION, "afmkit": PIN,
        "scope": "Public command declarations, explicit HTTP registrations and terminal switches. See support.json for capabilities.",
        "conventions": {"default": "Parser value. Null means required or omitted. Check required, note, constraints and runtime.",
                        "implicit": ["afm --version", "-h or --help at each command"],
                        "source": "Repository-relative path and line number. Multiple entries indicate alternate handlers."},
        "cli": cli, "terminalCommands": commands, "gates": GATES, "http": routes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Detect drift without modifying the index")
    args = parser.parse_args()
    index = build()
    data = json.dumps(index, indent=2, ensure_ascii=False) + "\n"
    target = HERE / "matrix.json"
    if args.check:
        if not target.exists() or target.read_text() != data:
            raise SystemExit("matrix.json differs. Review Swift changes and rerun build_matrix.py.")
    else:
        target.write_text(data)
    print(len(index["cli"]), "commands,", sum(len(c["parameters"]) for c in index["cli"]),
          "parameters,", len(index["http"]), "HTTP method/path pairs,", len(index["terminalCommands"]), "TUI commands")
