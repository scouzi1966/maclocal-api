# Run AFM

## Establish the environment

Use an existing install when suitable. For an authorized new install with Homebrew, run `brew install scouzi1966/afm/afm`. For alternate distribution channels and older releases see [Install](../README.md#install). Avoid installing multiple copies into one PATH.

```sh
type -a afm
afm --version
afm --help
afm mlx --help
afm mlx --help-json
afm mlx --eval-list
afm embed --list-models
```

When auditing parser coverage, check `afm mlx --help-hidden` and `afm vision --help-hidden` for the two hidden switches in this release. Prefer the public controls for ordinary use.

`--help-json` is a curated capability card on root, mlx, speech and vision. It can omit flags or constraints. Vision declares a required file, so use `afm vision --help` for a file-free inspection. Place the subcommand first. Internal Swift command types do not imply an `afm serve` subcommand. In particular `-s` means a single prompt on chat paths, a music prompt on music paths. `-t` means temperature on chat paths and table mode on vision.

## Select one interaction

| Desired outcome | Command | Completion test |
|---|---|---|
| One system-model answer | `afm -s 'Name one moon of Mars.'` | Read the final reply and exit code |
| One MLX answer | `afm mlx -m "$MODEL" --json -s 'Name one moon of Mars.'` | Parse choices, content and finish reason |
| Interactive chat | `afm mlx -m "$MODEL" --tui` | Send a prompt, check `/status`, quit with `/quit` |
| Local browser | `afm mlx -m "$MODEL" -w` | Confirm model, generate and inspect live stats |
| Client endpoint | `afm mlx -m "$MODEL" -H 127.0.0.1 -p 9999` | Complete the [HTTP smoke test](HTTP.md) |
| Upstream gateway | `afm --gateway -H 127.0.0.1 -p 9999` | Use a discovered upstream ID and verify routing |

Set `MODEL` to an absolute MLX directory or approved repository ID. Bare `afm` and `afm -w` use the system model. Root supports a compatible `--adapter` file and Apple-specific `--randomness` such as `greedy`. Leave guardrails at their defaults. Do not pass MLX flags to root.

`-s` or piped text selects one-shot mode. Keep stdin free of prompt text for a server. In automation always supply `-m`. An interactive MLX launch without it can enter a local model picker. Prefer an explicit available port. The default of 9999 can fall back to an ephemeral port if busy. Read startup output and confirm the process identity before sending private text. Stop only a process you own, with Ctrl+C or SIGTERM, and allow model cleanup.

### Terminal chat

Use a real terminal for stdin and stdout. Exclude `-s`, `-w`, Telegram and gateway. MLX also rejects `--raw`, `--json` and `--openclaw-config` with `--tui`. `--no-alt-screen` keeps overlays inline. Press Ctrl and T together for the transcript and Tab during generation for reasoning. Check `/help` in the current build.

| Operation | Commands |
|---|---|
| Start fresh, clear display, inspect | `/new`, `/clear`, `/status`, `/theme` |
| Navigate | `/history`, `/search`, `/resume`, `/scroll`, `/retry`, `/edit` |
| Inspect reasoning | `/reasoning collapsed`, `expanded`, `off` or `last` |
| Media and blocks | `/attach`, `/images`, `/image`, `/blocks`, `/copy`, `/save`, `/open` |
| Leave with evidence | `/export`, then `/quit` |

Session data persists in `~/.afm/sessions`. Clearing the display does not erase history. Avoid `/save!` and `/export!` without overwrite permission. Previewing HTML or JavaScript with `/open` is a separate trust decision.

### Browser and clients

`-w` serves AFM's packaged WebUI and opens the browser. AFM supplies inference. No separate llama-server is required. **AFM controls** shows the overview, **Live stats** shows details. Check Pause, Refresh and Escape after confirming a real answer. An HTML response on a mistyped path can be the WebUI fallback. Inspect Content-Type.

Use base URL `http://127.0.0.1:9999/v1` for an OpenAI client. Set a placeholder such as `local` only if required by that client. Use the chat ID returned by this instance. `afm mlx -m "$MODEL" --openclaw-config` prints client configuration. Inspect generated settings before applying them.

Gateway mode belongs to root. Known discovery ports include Ollama 11434, LM Studio 1234, Jan 1337, mlx-lm 8080 and llama.cpp 8081. Check the actual [definitions](../Sources/AFMKit/Models/BackendConfiguration.swift) and discovered model IDs. Upstream features can differ. Keep Telegram off unless explicitly requested. It requires server mode with a terminal, a bot token and an allowlist of authorized numeric user IDs. Consider a required prefix and test with harmless content. Never include real credentials in examples, logs or public reports. Command-line secrets may appear in process listings.
