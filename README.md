![AFM — Your Mac is the cloud](assets/afm-social-preview.jpg)

# AFM — local AI infrastructure for Apple Silicon

[![Swift 6.2+](https://img.shields.io/badge/Swift-6.2+-f05138.svg)](https://swift.org)
[![macOS 26+](https://img.shields.io/badge/macOS-26+-111111.svg)](https://developer.apple.com/macos/)
[![OpenAI compatible](https://img.shields.io/badge/API-OpenAI%20compatible-74e6df.svg)](#api-surface)
[![MIT](https://img.shields.io/badge/license-MIT-8cc665.svg)](LICENSE)

[Website](https://maclocal.ai) · [Documentation](https://maclocal.ai/docs) · [GitHub releases](https://github.com/scouzi1966/maclocal-api/releases)

> [!IMPORTANT]
> **AFM is moving to a two-layer architecture built on AFMKit.**
>
> [AFMKit](https://github.com/scouzi1966/AFMKit) is the reusable Swift foundation
> for building native AI apps and agents on Apple platforms. It owns the shared
> model contracts and provider runtimes for Apple Foundation Models, MLX, and
> DwarfStar, including generation, streaming, tool calling, structured output,
> and multimodal services.
>
> **maclocal-api remains the complete AFM product**: the `afm` CLI, local
> OpenAI-compatible server, WebUI, packaging, and operational tooling. It now
> consumes one pinned AFMKit dependency for all providers. Apps and agents can
> embed AFMKit directly while server users continue to run AFM as before.
>
> The migration is being delivered incrementally. Existing AFM commands and API
> compatibility remain the product contract while provider ownership moves into
> AFMKit and maclocal-api becomes a focused application layer on top of it.

## What's new

### [AFM v0.9.23](https://github.com/scouzi1966/maclocal-api/releases/tag/v0.9.23)

- Choose **Quality**, **Balanced** or **Speed** for each MLX model. Inspect settings before loading weights, save a custom profile, or override it for one launch. See [inference profiles](docs/inference-profiles.md).
- Use `/profile` in terminal chat or **AFM controls → Inference profile** in the WebUI. Saved changes take effect on the next launch. Without a saved or explicit profile, AFM preserves your existing settings.
- [AFMKit 0.1.26](https://github.com/scouzi1966/AFMKit/releases/tag/v0.1.26) adds model-specific execution settings. On eligible M3 Ultra systems, DeepSeek V4.1 Flash 1214 Speed uses approximate prefill. Choose Quality or Balanced for full prefill. Muse can use a separate local assistant for speculative decoding.

AFM turns an Apple Silicon Mac into a private, OpenAI-compatible AI server. Run Hugging Face MLX models or Apple’s on-device Foundation Model, then connect the clients and SDKs you already use.

- Native Swift executable—no Python runtime for serving
- Local inference—no cloud account or API key
- Chat, streaming, tools, structured output, reasoning, and logprobs
- Vision OCR, speech, embeddings, and a built-in WebUI
- Prefix caching, concurrent decode, speculative decoding, and metrics
- Importable Swift packages for apps that need in-process inference

> AFM is for Apple Silicon Macs running current macOS/Xcode toolchains. MLX model weights download from Hugging Face the first time you use them.

## Install

> [!NOTE]
> **Stable v0.9.23 is the recommended release.** Use `afm-next` only to
> try a change that a later nightly adds. Check the release dates before switching.

|  | Stable (v0.9.23) | Nightly (afm-next) |
|---|---|---|
| **Homebrew** | `brew install scouzi1966/afm/afm` | `brew install scouzi1966/afm/afm-next` |
| **pip** | [Download the 0.9.23 wheel](https://github.com/scouzi1966/maclocal-api/releases/download/v0.9.23/macafm-0.9.23-py3-none-macosx_26_0_arm64.whl) and run `python3 -m pip install ./macafm-0.9.23-py3-none-macosx_26_0_arm64.whl` | `pip install --extra-index-url https://maclocal-ai.pages.dev/afm/wheels/simple/ macafm-next` |
| **Release notes** | [v0.9.23](https://github.com/scouzi1966/maclocal-api/releases/tag/v0.9.23) | [Latest nightly](https://github.com/scouzi1966/maclocal-api/releases) |

### Install a previous version

Older stable releases are kept as pinned formulae in the Homebrew tap and as version-pinned wheels on PyPI. This is useful for reproducing an issue against a specific build or rolling back without waiting for a new release.

**Homebrew** keeps older stable builds in versioned formulae such as `afm@0.9.22`.
The [0.9.22 formula](https://github.com/scouzi1966/homebrew-afm/blob/main/afm%400.9.22.rb) can coexist with stable AFM.
Skip linking it and run its binary by the full path to keep your current `afm` command unchanged.

```bash
brew install --skip-link scouzi1966/afm/afm@0.9.22
"$(brew --prefix scouzi1966/afm/afm@0.9.22)/bin/afm" --version
```

The [Homebrew tap](https://github.com/scouzi1966/homebrew-afm) also lists pinned nightlies.
The October 25 formula conflicts with `afm`, `afm-next` and `afm-staging`. Use the Python
example below to keep your current Homebrew installation.

**Python** packages for stable and nightly builds both install the `afm` command.
These examples create separate virtual environments and call each binary directly.
To test the previous stable version, run

```bash
python3 -m venv .venv-afm-0922
.venv-afm-0922/bin/python -m pip install macafm==0.9.22
.venv-afm-0922/bin/afm --version
```

For the October 25 nightly, use a second environment.

```bash
python3 -m venv .venv-afm-oct25
.venv-afm-oct25/bin/python -m pip install --extra-index-url https://maclocal-ai.pages.dev/afm/wheels/simple/ \
  macafm-next==0.9.20.dev20261025+54a1548
.venv-afm-oct25/bin/afm --version
```

## Start in two minutes

```bash
brew install scouzi1966/afm/afm

# Start a small MLX model and open the WebUI
afm mlx -m Qwen3-0.6B-4bit -w
```

AFM is now listening at `http://127.0.0.1:9999/v1`.

In the WebUI, the line under the message box shows the active backend, supported features and context size. **AFM controls** opens a compact view of server activity, memory, first-token latency and decode speed. **Live stats** opens the detailed counters and histograms. You can pause updates and refresh once without interrupting generation. Press **Esc** or click **Close** to stop polling.

```bash
curl http://127.0.0.1:9999/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3-0.6B-4bit",
    "messages": [{"role": "user", "content": "Explain unified memory in one paragraph."}],
    "stream": false
  }'
```

Or use Apple’s on-device model:

```bash
afm -w
```

### Native terminal chat

Use `--tui` when you want a private, full-screen chat without running an HTTP server:

```bash
# Apple Foundation Models
afm --tui

# Any supported MLX model (all normal sampling/runtime flags still apply)
afm mlx -m Qwen3-0.6B-4bit --tui
```

TUI changes have a model-free regression harness. `make test-tui` runs stable
Markdown/math/code snapshots and exercises keyboard input, terminal sizing,
alternate-screen cleanup, and raw-mode restoration through a real macOS
pseudo-terminal. If an intentional visual change updates the expected output,
run `Scripts/test-tui.sh --record`, inspect the snapshot diff, then rerun
`make test-tui` normally. The same focused suite runs automatically on relevant
pull requests.

The terminal UI streams responses, separates optional reasoning, and renders both answers
and visible reasoning through a native CommonMark/GFM renderer. Headings, nested/task lists,
quotes, tables, links, inline formatting, fenced code, and raw HTML are presented as inert
terminal output. Code uses source-compiled Tree-sitter grammars for semantic highlighting
and line numbers ([details](docs/tui-syntax-highlighting.md)); unified diffs
have distinct file, hunk, addition, and deletion styling. Inline and display LaTeX are rendered
as readable Unicode math, including fractions, roots, super/subscripts, operators, Greek
symbols, matrices, and cases. The UI also reports token and throughput statistics.

Reasoning is collapsed by default into a live activity row with its phase, animated cursor,
elapsed time, and generated character count. Press `Tab` during generation to expand or
collapse the reasoning panel without interrupting the model. Use `/reasoning expanded`,
`/reasoning collapsed`, `/reasoning off`, or `/reasoning last` to control it explicitly.

It supports multiline editing, prompt history, cancellation, persisted/searchable sessions
under `~/.afm/sessions`, transcript export, attachments, terminal-width-aware tables, themes,
and safe actions for response artifacts. Use `/help` for the command palette.

The navigation follows Codex CLI conventions. Normal chat output remains in Terminal
scrollback. Press `Ctrl+T` to open the full transcript overlay, then scroll with a Mac
trackpad or mouse wheel, arrows, Page Up/Down, Ctrl-U/Ctrl-D, or Home/End; press `Ctrl+T`
again to close it. Add `--no-alt-screen` to keep overlays inline too. `/blocks` opens a
session-wide code-block list: navigate with arrows or paging keys, press Enter for
Copy/Save/Preview actions, and Escape to return. Numbered `/save`, `/copy`, and `/open`
commands remain available for direct use.

Code is never executed automatically. `/save` refuses overwrites unless `/save!` is used,
and only an explicit `/open` previews HTML or JavaScript in the browser. iTerm2 and Kitty
can display local images inline; Terminal.app uses an explicit `/image` Quick Look fallback.

## Choose your runtime

| Runtime | Best for | Start it |
|---|---|---|
| **MLX** (default for `afm mlx`) | Open models, VLMs, agent controls, performance tuning | `afm mlx -m <model>` |
| **Apple Foundation Models** | Zero-download system model and `.fmadapter` LoRA adapters | `afm` |
| **DwarfStar** | Compatible fixed-schedule Metal checkpoints | `afm mlx -m <owner/repo> --mlx-runtime dwarfstar` or `afm mlx -m <checkpoint.gguf> --mlx-runtime dwarfstar` |
| **Gateway** | One model list for Ollama, LM Studio, Jan, and other local servers | `afm --gateway` |

Model IDs without an organization default to `mlx-community`, so `Qwen3-0.6B-4bit` and `mlx-community/Qwen3-0.6B-4bit` both work. For stable, general-purpose MLX models, use `mlx-community`; experimental [`scouzi1966`](https://huggingface.co/scouzi1966) MLX artifacts require an unreleased maclocal-api version and are described in [Experimental `scouzi1966` MLX models](docs/experimental-mlx-models.md).

## Evaluate a local model

AFM ships all 91 labeled variants from the repository's comprehensive MLX test as a
deterministic, no-judge suite. The model loads once, every output and timing measurement is
retained locally, and a self-contained HTML report opens when the run finishes.

```bash
afm mlx -m mlx-community/Qwen3-0.6B-4bit --eval

# Headless run, suite discovery, and custom-suite scaffolding
afm mlx -m <model> --eval --no-open
afm mlx --eval-list
afm mlx --eval-init my-suite
afm mlx --eval-validate ~/.afm/evals/my-suite.json
afm mlx -m <model> --eval-suite comprehensive --eval-suite my-suite
```

Run artifacts are stored in collision-safe
`~/.afm/evals/<date-time>-<model>-<suite>/` directories. See
[Local model evaluations](docs/model-evaluations.md) for the suite schema, deterministic
checks, report contents, and security limits.

## Why AFM works well for agents

AFM is built for multi-turn, tool-using clients—not only chat demos.

| Capability | What it gives you |
|---|---|
| Native tool formats | Auto-detection for JSON, Qwen XML, Gemma, GLM, Kimi, MiniMax, LFM2, and related formats |
| Tool choice | `auto`, `none`, `required`, and named-function forcing |
| Streaming tool deltas | OpenAI-style tool-call chunks while ordinary content continues to stream |
| Structured output | `json_object`, `json_schema`, and token-level xgrammar enforcement when enabled |
| Reasoning extraction | `<think>` and harmony analysis channels mapped to `reasoning_content` |
| Determinism and inspection | `seed`, `logprobs`, `top_logprobs`, request IDs, tracing, and raw-parser mode |
| Long-running reliability | Cancellation, `Retry-After`, token counting, fair concurrent queues, and Prometheus metrics |
| Prefix reuse | Radix-tree KV caching for stable system prompts and multi-turn agent loops |

### Pick a tool-calling mode

- **Native (default):** AFM detects the model’s own format and uses the narrowest parser. Use this for parity checks and benchmarks.
- **Repair:** add `--tool-call-parser afm_adaptive_xml` for JSON-in-XML fallback, type coercion, nullable-schema handling, and fuzzy tool-name matching. Add `--fix-tool-args` when a model renames arguments.
- **Raw:** add `--tool-call-parser none` to return the model’s tool markup as ordinary assistant content.

See [MLX tool-calling modes](docs/mlx-tool-calling.md) for examples and benchmark guidance.

## Connect an existing client

Most OpenAI-compatible clients need only a base URL and a placeholder API key:

```text
Base URL: http://127.0.0.1:9999/v1
API key:  x
```

Copy-ready guides:

[OpenCode](docs/clients/opencode.md) · [OpenClaw](docs/clients/openclaw.md) · [Cline](docs/clients/cline.md) · [Continue](docs/clients/continue.md) · [Aider](docs/clients/aider.md) · [Cursor](docs/clients/cursor.md) · [Hermes](docs/clients/hermes.md)

OpenClaw users can also generate a provider block directly:

```bash
afm mlx -m Qwen3-Coder-Next-4bit --openclaw-config
```

## API surface

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/v1/chat/completions` | Chat, SSE streaming, tools, reasoning, structured output, logprobs |
| `POST` | `/v1/completions` | Capability-gated raw-prompt completions for MLX and DwarfStar, including SSE and exact usage |
| `GET` | `/v1/models` | Active model and gateway model discovery |
| `POST` | `/v1/embeddings` | Apple NaturalLanguage embeddings for RAG and semantic search |
| `POST` | `/v1/vision/ocr` | OCR, tables, barcodes, classification, saliency, and PDFs |
| `POST` | `/v1/audio/transcriptions` | On-device speech-to-text |
| `POST` | `/v1/audio/music` | Opt-in ACE Music V1 Flash generation with native Swift MLX or a local service |
| `POST` | `/v1/audio/speech` | Text-to-speech using installed Apple voices |
| `POST` | `/v1/images/generations` | FLUX.2 Klein text-to-image with base64 PNG output |
| `POST` | `/v1/images/edits` | Multipart FLUX.2 Klein reference-image editing |
| `POST` | `/v1/tokenize` | vLLM-compatible tokens and counts for the loaded MLX model |
| `POST` | `/v1/count_tokens` | Anthropic-style input token count |
| `POST` | `/v1/batch/completions` | Multiplex up to 64 completions over SSE |
| `POST` | `/v1/chat/completions/{id}/cancel` | Cancel an in-flight generation |
| `GET` | `/metrics` | Prometheus `afm:*` and vLLM-compatible queue, token, throughput, and timing metrics |
| `GET` | `/openapi.json` | OpenAPI description |
| `GET` | `/docs` | Interactive API reference served by AFM |

AFM also implements OpenAI-style file and batch-job endpoints under `/v1/files` and `/v1/batches` when the MLX batch service is active.

## Continuous jazz radio (experimental)

For in-process generation, point AFM at the directory on your external disk that contains
`lm-mlx-4bit`, `dit` and `decoder`. AFMKit loads these files once and reuses the models.
The native engine is experimental. It runs entirely in Swift and MLX.
For the 8-bit language model, install `lm-mlx-8bit` and set `AFMKIT_MUSIC_BITS=8`.
The model configuration must match the selected precision.

~~~sh
export AFM_ACE_MUSIC_MODELS="/Volumes/YourDisk/ACE-Music-V1-Flash"
afm music -s "Jazz piano with brushed drums" --duration 30 --seed 7 -o piano.wav
afm radio -s "Late night in Montreal, mellow swing, warm club acoustics" --bpm 96
~~~

You can also pass `--ace-models` directly to either command. For an app that uses only
AFMKit, see [MusicDemo](https://github.com/scouzi1966/AFMKit/tree/v0.1.26/Examples/MusicDemo).

To use the service instead, unset `AFM_ACE_MUSIC_MODELS` and start the official
[ACE Music V1 Flash service](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md)
with both MLX workers resident. Point `--models` at your installed weights on a mounted disk.
The example requires enough unified memory to keep both workers loaded. Automatic staging
can leave the language backend unset, which AFM will reject.

~~~sh
ACEMUSIC_AUTO_CONFIG=0 acemusic service start --backend mlx --lm-backend mlx --bits 4 --models "/Volumes/YourDisk/ACE-Music-V1-Flash"
afm radio -s "Late night in Montreal, mellow swing, warm club acoustics" --bpm 96
~~~

After two sections buffer, playback starts on the Mac's selected output. Press Ctrl-C to
stop. AFM leaves the shared service running. An interrupted render may leave a partial
take in the ACE library. For a short set with a new stereo WAV recording, try

~~~sh
afm radio --seed 1966 --bars 16 --bpm 120 --sections 3 -o set.wav
~~~

Add `--muted` for real-time recording without speaker output. Specify `--ace-port` or
`AFM_ACE_MUSIC_PORT` for a different local port. A seed controls the score and initial
model sampling. Playback timing and the model may vary between runs.

AFM writes an evolving 4/4 jazz lead sheet over 32 bars of harmony, varying a recurring
motif and changing solo roles. Each ACE request receives the last four measures of the
preceding score and fresh measures. AFM matches rhythmic attacks in that overlap and
blends the two performances. This preserves score context across independent renders.
ACE can vary its interpretation, so timbre, tempo or room sound can shift at a join.
The default 24 bars at 96 BPM add about 50 seconds per section after the first. Slow
renders can trigger a four-bar repeat to keep sound flowing. The console reports repeats
and audio underruns. For frequent repeats try longer sections, up to 48 bars.

Only a few sections stay queued in memory. In service mode, AFM discards its newly created temporary ACE
radio takes from the service library after download. Save a finite set with `--sections`
and `--output` to keep the joined music. The recording is finalized on successful
completion. Existing files are preserved.

## Local music generation

Native mode accepts WAV with a target of 0.08–180 seconds. The local API reads the
model directory at startup. A request cannot change that directory. Configure either
`AFM_ACE_MUSIC_MODELS` or `AFM_ACE_MUSIC_PORT`. Setting both is an error.

~~~sh
AFM_ACE_MUSIC_MODELS="/Volumes/YourDisk/ACE-Music-V1-Flash" afm --hostname 127.0.0.1 --port 9999
~~~

For additional export formats or longer songs, start the [official ACE Music V1 Flash service](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md) on Apple silicon. Its MLX runtime and [model weights](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) are separate downloads under their respective licenses. AFM does not install them. The service stores sessions in its own library.

~~~sh
acemusic service start --backend mlx
acemusic ps
afm music -m ACE-Music/ACE-Music-V1-Flash -s "Jazz piano with brushed drums" --duration 30 --seed 7 -o piano.flac
~~~

Use `--lyrics` for vocals. The CLI chooses WAV, FLAC or MP3 from the filename and refuses to overwrite files. If the service uses a different port, supply `--ace-port` or set `AFM_ACE_MUSIC_PORT`. The default CLI port is 23765.

To enable music discovery and generation on a loopback AFM server, set the service port explicitly. The server rejects browser-originated requests. It accepts one generation at a time and returns audio when the song completes.

~~~sh
AFM_ACE_MUSIC_PORT=23765 afm --hostname 127.0.0.1 --port 9999
~~~

From another terminal, send a JSON request.

~~~sh
curl --fail http://127.0.0.1:9999/v1/audio/music -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: piano-take-001' \
  -d '{"model":"ACE-Music/ACE-Music-V1-Flash","prompt":"Gentle piano","lyrics":"","duration":15,"seed":42,"response_format":"wav"}' \
  -o piano.wav
~~~

Only `prompt` is required. The duration defaults to 30 seconds. Service mode supports 0.08 to 600 seconds. The default output is WAV. Allow time for generation. In service mode, if a client disconnects or polling times out, check the ACE Music library before retrying because the song may still be running.

Send a unique `Idempotency-Key` for each new take. Use up to 128 ASCII letters,
digits, dots, underscores, colons or hyphens. If a connection drops or saving the
response fails, retry with the same key and options. AFM shares the active render
and can replay its audio in memory for ten minutes. This applies only to the
running server process. Requests without a key always request a new render.

A changed request, an uncertain outcome or evicted audio returns HTTP 409.
Check the service library before starting another take. The server retains up
to 64 keys and 256 MiB of audio. HTTP 429 means to retry later with the same
key. The CLI does not share this cache.

For an offline native generation check with installed weights, run
`python3 Scripts/test-ace-music.py --models /path/to/ACE-Music-V1-Flash`.

## Apple-native tools

The CLI and HTTP server expose useful system frameworks without another service.

```bash
# OCR text or a table from an image/PDF
afm vision --file invoice.pdf --table

# Other Vision modes: text, table, barcode, classify, saliency, auto
afm vision --file photo.heic --mode classify --format json

# Speech recognition
afm speech transcribe --file meeting.wav --format srt

# Text to speech
afm speech synthesize "Hello from AFM" --voice nova --output hello.aac

# Dedicated OpenAI-compatible embeddings server (default port 9998)
afm embed
```

For vision-language models, add `--vlm` and pass one or more files with `--media`.

### Muse Glimmer 1.5 30B

The [4-bit MLX conversion](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit)
uses the vision loader for both text and images. Pass a local model folder
in place of the repository ID to reuse an existing download. The first run
downloads about 19.5 GB of weights. The terminal shows progress on stderr
and prints the answer on stdout.

```bash
model=mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit
afm mlx -m "$model" --vlm --reasoning-effort low -s "What is the capital of Canada?"
afm mlx -m "$model" --vlm --reasoning-effort medium --media photo.jpg -s "Describe this image."
```

Choose `low`, `medium`, `high` or `xhigh`. The template defaults to `xhigh`.
`--max-tokens` counts reasoning and answer tokens together. Use `low` for a
short reply. `--no-think` also selects `low` on Muse. Video is unsupported.

Optional speculative decoding requires an AFM build with
[AFMKit 0.1.23](https://github.com/scouzi1966/AFMKit/releases/tag/v0.1.23)
or later. Download `config.json` and `model.safetensors` from the
[official Muse 1.5 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
to a separate folder (5.54 GB extra). Set `assistant` to that local folder.
This M3 Ultra example uses greedy decoding and verifies seven proposals
per round. Images, tool calls and sampling use ordinary decoding.

```bash
model=mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit
assistant=/path/to/Muse-Glimmer-1.5-30B-assistant
afm mlx -m "$model" --vlm --reasoning-effort low --temperature 0 \
    --mtp --mtp-model "$assistant" --mtp-depth 7 \
    -s "Reply with only the name of the capital of Canada."
```

After building AFM, run the offline CLI, four reasoning levels, streaming,
image and tool checks with a local copy of this checkpoint. Add
`--assistant "$assistant"` to check speculative decoding and the fallback
for images and tools.

```bash
python3 Scripts/test-muse-glimmer.py --model /path/to/Muse-Glimmer-1.5-30B-MLX-4bit
```

## Performance controls

[Inference profiles](docs/inference-profiles.md) cover Quality, Balanced, Speed and editable model-specific settings in the CLI, terminal chat and local WebUI.

Defaults are a good starting point. Use these when the workload calls for them:

```bash
# Reuse prompt KV across requests
afm mlx -m <model>                         # prefix caching is enabled by default
afm mlx -m <model> --disable-prefix-caching # explicit opt-out

# Save memory on long context
afm mlx -m <model> --kv-bits 8

# Fair-queue concurrent requests through one model
afm mlx -m <model> --concurrent 4

# Strict tool/JSON schemas with xgrammar
afm mlx -m <model> --enable-grammar-constraints

# Per-request device, memory, timing, and bandwidth estimates
afm mlx -m <model> --gpu-profile -s "Explain Metal kernels"
```

Supported checkpoints can also use speculative decoding:

- `--mtp` for compatible Qwen models. Qwen3.8 automatically prefetches the
  separately published MTP head matching the base checkpoint's quantization;
  use `--mtp-model <repo-or-path>` to override it.
- For Qwen Next, the qualified opt-in throughput recipe is
  `--mtp --mtp-depth 3 --qwen-mtp-profile throughput-v2`.
  The earlier `throughput-v1` profile remains available. Choose draft depth
  separately with `--mtp-depth`.
  The CLI selection overrides `AFM_QWEN_MTP_PROFILE`. `--qwen-mtp-profile off`
  disables the profile defaults while preserving individual tuning overrides.
  Omitting the option preserves the environment/provider defaults. The profile
  remains opt-in. Performance depends on the checkpoint and workload; see the
  [matched-context qualification](docs/qwen-matched-context-20261004.md) for
  exact checkpoints, settings, results, and remaining gaps. No tuning
  environment variables are required for the qualified recipe.
- `--eagle3 <drafter-directory>` for supported dense Gemma4 models
- `--dspark-support <support.gguf>` for compatible DwarfStar DSpark workflows

Read [decode optimizations](docs/decode-optimizations.md) before choosing a checkpoint or interpreting benchmark results.

## Sampling and response controls

The MLX backend supports `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `seed`, `stop`, `logprobs`, and `top_logprobs`.

Useful server defaults:

```bash
# Apply one JSON schema when requests omit response_format
afm mlx -m <model> \
  --guided-json '{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}' \
  --enable-grammar-constraints

# Disable model reasoning/thinking
afm mlx -m <model> --no-thinking

# Pin chat-template keyword arguments
afm mlx -m <model> --chat-template-kwargs '{"enable_thinking":false}'
```

## Use AFMKit and AFM as Swift packages

The independent `scouzi1966/AFMKit` package defines the provider products:

- `AFMKitCore` — provider contracts and core types
- `AFMOpenAICompat` — OpenAI-compatible request/response types
- `AFMKitMLX` — MLX model loading and inference
- `AFMKitApple` — Apple Foundation Models backend
- `AFMKitFoundationModelsMLX` — macOS 27 MLX executor bridge
- `AFMKitDwarfStar` — DwarfStar runtime integration

This maclocal-api consumer package separately defines its application adapters:

- `AFMKitFoundationModels` — compatibility re-export of `AFMKitApple`
- `AFMKitFoundationModels27` — macOS 27 application adapters
- `AFMKitFoundationModels27DwarfStar` — opt-in DwarfStar macOS 27 adapter
- `AFMKitServices` — vision, speech, and embedding services
- `AFMKit` — high-level headless inference facade
- `AFMServer` — Vapor HTTP layer
- `afm` — CLI executable

AFM pins [AFMKit v0.1.26](https://github.com/scouzi1966/AFMKit/releases/tag/v0.1.26) by exact SwiftPM version. See
[AFMKit URL consumption](docs/afmkit-url-consumption.md) for the dependency and
publication policy. Release tooling fails closed unless the manifest, lock,
public tag, and anonymously fetchable revision all agree.

`AFMKitFoundationModels27DwarfStar` remains as a source-compatible re-export;
the implementation and runtime lifetime management now live in AFMKit's
`AFMKitFoundationModelsDwarfStar` product. This keeps AFM and independent
AFMKit consumers on the same bridge while preserving a one-commit rollback.

Start with the [AFMKit public API guide](docs/afmkit-public-api.md) and the
[independent AFMKitCore consumer](Examples/AFMKitCoreOnlyConsumer/).

## Build from source

### Build main with Xcode 27

SwiftPM resolves AFMKit directly from the commit in `Package.resolved`.
For `afm -w`, run `make webui` in the checkout or use `./build.sh` to build
both the executable and the UI. The WebUI build uses npm and Node.js 24
(Node.js 22.18 or later in the 22.x series also works). Homebrew, pip and
standalone installations include the built UI.

```bash
git clone --recurse-submodules https://github.com/scouzi1966/maclocal-api.git
cd maclocal-api
Scripts/resolve-release-dependencies.sh
Scripts/swiftpm-reliable.sh build -c release --product afm
.build/release/afm music --help
.build/release/afm radio --help
```

### Tagged releases

Set `AFM_TAG` to the published AFM version you want to build.

```bash
git clone --branch "$AFM_TAG" https://github.com/scouzi1966/maclocal-api.git
cd maclocal-api
./build.sh
```

The build resolves only the revisions in the tracked `Package.resolved`,
initializes pinned submodules, builds the locked WebUI, and packages AFMKit-owned
runtime resources without mutating dependency sources. AFMKit is public, so the
normal build needs no repository token. Add `--install` to install under
`INSTALL_PREFIX` (default `/usr/local`).

## Requirements

- Apple Silicon Mac
- macOS 26 or newer for the complete feature set
- Xcode 27 for development builds
- Disk and unified memory appropriate for the model you choose

Small 0.6B–4B quantized models are the easiest way to confirm a setup. Large 30B-class models need substantially more unified memory.

## Documentation map

- [Client setup guides](docs/clients/README.md)
- [MLX tool calling](docs/mlx-tool-calling.md)
- [Vision OCR API](docs/vision-ocr-api.md)
- [Embeddings API](docs/embeddings-api.md)
- [Images API](docs/images-api.md)
- [Apple-native endpoints](docs/apple-native-endpoints.md)
- [Model path resolution](docs/model-path-resolution.md)
- [Decode optimizations](docs/decode-optimizations.md)
- [vLLM observability and GuideLLM](docs/guidellm.md)
- [AFMKit public API](docs/afmkit-public-api.md)
- [Parameter combinations and use cases](https://maclocal.ai/docs/configuration-recipes)
- [Supported model architecture catalog](https://maclocal.ai/docs/model-architectures)
- [Roadmap](docs/ROADMAP.md)

## Contributing

Issues, reproducible test cases, documentation improvements, and model-compatibility reports are welcome. Read [AGENTS.md](AGENTS.md) and [CLAUDE.md](CLAUDE.md) before changing build, test, or vendored integration code.

If AFM is useful to you, [star the repository](https://github.com/scouzi1966/maclocal-api). You may also like [Vesta AI Explorer](https://kruks.ai/), a full-featured native macOS AI app.

## License

[MIT](LICENSE)
