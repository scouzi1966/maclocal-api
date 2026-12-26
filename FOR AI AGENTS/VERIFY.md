# Verify behavior and recover safely

## Match the check to the claim

| Claim | Minimum evidence |
|---|---|
| Installed version works | Resolved executable path, `--version`, help, known-answer one-shot and actual HTTP round trip using that binary |
| Streaming works | Monotonic timestamps, valid ordered events, final visible text, finish reason and stream termination |
| Tool support | Correct name, JSON arguments and schema, matched tool result, final reply, plus a negative case |
| Structured output | Parse returned content, validate the full schema and check values with a known-answer case |
| Model is cached | Complete local assets, resolved paths, repeat launch and evidence of reuse without another transfer |
| TUI and browser work | Real terminal interaction and cleanup, browser load, controls, stats and a generated reply |
| Modality works | Inspect actual media, vectors or recognized text against a known input. See [media checks](MEDIA.md) |
| Performance improved | Controlled paired runs, identical workload, complete answers, per-run data and quality comparison |

## Source builds and tests

Use [repository instructions](../AGENTS.md) and Xcode 27. Check the active toolchain and free space first. Keep build output separate from the installed executable. A source build does not update Homebrew. Use the reliability wrapper for all SwiftPM builds and tests. It stages Metal resources and handles stale module state.

```sh
make build
"$(Scripts/find-afm-binary.sh release)" --version
make test
make test-tui
Scripts/swiftpm-reliable.sh test -c release
```

Run focused tests first when investigating a single layer. `make test-tui` exercises a real pseudo-terminal without a model. For the server harness, start the chosen AFM binary separately with the desired model and port, then run `Scripts/test-assertions.sh --tier smoke --model "$MODEL" --port 9999`. Inspect the script before broader tiers. For Muse see `python3 Scripts/test-muse-glimmer.py --help` and for music see `python3 Scripts/test-ace-music.py --help`. Match the command's target binary to the claim.

Provider changes belong in [AFMKit](https://github.com/scouzi1966/AFMKit/blob/main/FOR%20AI%20AGENTS/AGENTS.md). Never patch SwiftPM caches or shadow an SDK provider in this app. Paired development can use `MACLOCAL_AFMKIT_PATH` with the wrapper. Remove the override and validate the exact remote pin for a public build.

## Native evaluation

```sh
afm mlx --eval-list
afm mlx --eval-validate comprehensive
afm mlx -m "$MODEL" --eval-suite comprehensive --no-open
```

The last command loads weights and can take significant time. `--bench` aliases `--eval`. Repeated `--eval-suite` selects multiple suites. Use `--eval-init` with a new name for an authorized custom suite. Evaluation is native MLX only, serial, and excludes single-prompt, media, web, Telegram, TUI, concurrency and several output flags. See [constraint rows](matrix.json).

Review the run under `~/.afm/evals`. Inspect `run.json`, `results.jsonl`, `suites.json`, `report.html` and `eval.log`. Separate infrastructure errors, missed content checks, incomplete cases and simple nonempty-output checks. The bundled 91 variants include 52 content-specific checks and 39 health checks. A passing health check does not certify answer quality. Reports include prompts, answers and reasoning. Keep evidence private and untracked. [Evaluation semantics](../docs/model-evaluations.md).

## Reproducible comparison

1. Record hardware and OS, exact binary and SDK revision, checkpoint revision and hash manifest, quantization, template, tokenizer, environment overrides and memory pressure. Use the same machine and weights for engine comparisons. Keep cross-machine comparisons separate.
2. Freeze prompts, actual prompt token count, reasoning effort, sampling, max output, stop conditions, warmups, cache state and concurrency. Change one control at a time. Avoid competing GPU tasks. Separate cold launch, warmed uncached and prefix-hit trials.
3. Time with a monotonic clock from dispatch. Track first event, first generated token, first nonempty visible content and completion separately. Label any timing unavailable from the server. Use prompt tokens divided by measured prefill seconds for prefill throughput. Use matching generation counters and timing for decode. If measuring from first token to last, divide subsequent token count by that interval. Record usage and wall time separately.
4. Repeat trials and preserve raw observations. Report medians, all-trial means, historical peaks and failures separately. Never splice phase maxima into a single trial. Flag truncated answers, early stops, cache hits and changed reasoning lengths. Inspect output correctness before promoting speed results.
5. Compare all four Muse levels on ordinary decode and separately on eligible assisted text. Include images and tools for fallback. For Qwen4 use the [plain protocol](../Scripts/benchmarks/QWEN4_PLAIN.md). For DeepSeek separate full from approximate prefill. Confirm actual kernel or draft activation. Recheck the final build. For nightly work use the [repository gates](../AGENTS.md) including `Scripts/check-context-regression.py`.

## Troubleshooting

| Symptom | Next check |
|---|---|
| Wrong version or unknown switch | Compare `type -a afm`, absolute path, subcommand help, shell PATH and source build. |
| Connection refused or unexpected model | Read bound port, inspect listener ownership with `lsof -nP -iTCP:9999 -sTCP:LISTEN`, then check models. Avoid killing unknown processes. |
| 200 with HTML | Check Content-Type and URL. A WebUI fallback can mask an incorrect path. |
| 400, 404, 413 or 422 | Check JSON shape, route gate, advertised ID, collection limit, context size and tokenizer availability. Reduce to a minimal text request. |
| 429 or capacity errors | Honor retry timing, reduce concurrent clients and inspect metrics. Defaults are 600 chat-shaped requests per client per 60 seconds. |
| Startup appears stuck | Inspect stderr, free space, mounted cache, partial transfer and shard sizes. Separate download, load, compile and first inference. Do not wipe the cache. |
| Metal library missing | Verify the toolchain and wrapper staging next to the exact executable. Check any `MACAFM_MLX_METALLIB` override. |
| Memory pressure | Stop authorized test processes, reduce concurrency or context, avoid simultaneous image and chat loads. Check model-specific limits before choosing different weights. |
| No visible answer | Inspect reasoning, stop settings, length and tool calls. Increase budget or use a supported lower reasoning level. |
| Slow browser | Compare health, first HTML, static assets and first generated token separately. Verify staged assets and AFM controls. |

Inspect `/metrics` for counters and histograms. `--gpu-profile` adds per-request estimates. `--cache-profile-path` writes timing records. `--gpu-capture` can delete the existing target, so use a unique approved path. Very verbose logs can include full prompts and secrets. Redact before sharing.

## Maintain this reference

Run from the repository root with Python 3.9 or newer.

```sh
python3 -B 'FOR AI AGENTS/build_matrix.py' --check
```

The script reads Swift argument declarations, command registration, TUI command switches, explicit Vapor routes and selected literal limits. It compares the generated index byte for byte with `matrix.json`. Review parser naming, implicit help, runtime defaults, compatibility flags, routes created in loops, controller gates and SDK behavior manually. For intentional updates edit the annotations in `build_matrix.py`, update `support.json` and playbooks, then run without `--check` to regenerate and inspect the diff. Confirm changed behavior against an appropriate built binary. This is a static inventory check. It does not execute Swift, qualify a checkpoint or validate hardware performance.
