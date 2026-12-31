# MLX inference profiles

Profiles choose how AFM runs a checkpoint. They leave reasoning effort, sampling, output length and context size under the caller's control. The current implementation supports the native MLX backend. A new selection takes effect when you restart AFM. It never unloads a model during a conversation.

## Try profiles

AFM 0.9.23 includes inference profiles and pins AFMKit 0.1.26. Check `afm mlx --profile-list` before using a different binary.

```bash
MODEL=mlx-community/Qwen4-35B-A3B-4bit
afm mlx --profile-list
afm mlx -m "$MODEL" --profile balanced --profile-show
afm mlx -m "$MODEL" --profile balanced -w
```

In **AFM controls → Inference profile**, the active line describes this process. Choose a profile under **Next launch** and click **Save**. Restart without an explicit `--profile`. The controls are available locally on the Mac serving the model. They cannot change a running server.

In terminal chat, use `--profile pick --tui` to select before loading. Type `/profile` to inspect the active settings and available names. Type `/profile quality` to save Quality for the next launch.

## Choose a policy

| Preset | Qwen4 35B | Muse Glimmer 1.5 30B MLX 4-bit | DeepSeek V4.1 Flash 1214 |
|---|---|---|---|
| quality | Ordinary decode | Ordinary decode | Full prefill |
| balanced | Ordinary decode | Ordinary, or assisted on M3 Ultra with a local assistant (see below) | Full prefill |
| speed | Ordinary decode | Ordinary, or experimental depth 7 with the local assistant on M3 Ultra | Experimental bounded prefill on eligible M3 Ultra systems |

With no saved preference or explicit selection, AFM preserves CLI defaults and manual tuning. The UI labels this baseline Balanced. Check `managed: false` in `--profile-show` JSON. Explicit Balanced is a managed preset and can set additional model-specific controls. For example, a local Muse assistant alone never activates speculation in an unmanaged launch. An explicit `--profile` wins over a saved preference. Explicit execution flags override inherited values, subject to validation. All profiles retain automatic architecture-specific kernel optimizations.

**DeepSeek Speed can change answers.** It needs the original checkpoint layout and a Metal recommended working set of at least 336 GiB. The preset enables depth-5 DSpark, batched decode for up to eight clients, and prefill steps up to 8,192 tokens. Later decoder layers process only the tail of a fresh prompt. The default full path uses steps up to 512 tokens and one client. Both paths disable prefix caching. Remove manual AFM_V41 overrides before using a named profile. Speed does not turn thinking off. The benchmark also used `--no-think` explicitly.

For Muse, use an existing local assistant directory. The assistant requires a separate download of approximately 5.54 GB. AFM never downloads it as a side effect of choosing a preset. Assistance applies to eligible greedy text requests, with ordinary decoding for other requests. Check long answers for completion, especially at depth 7.

```bash
afm mlx -m "$MUSE" --vlm --profile balanced --mtp-model "$ASSISTANT" \
    --temperature 0 --reasoning-effort high
```

On M3 Ultra, **Balanced with a Muse assistant** uses depth 3 with the pinned AFMKit 0.1.26. In testing, one XHigh request repeated until it hit the 8,192-token limit. With automatic prefill, add `--mtp-depth 5` to the command above to use the tested alternative. Development builds linked to the matching AFMKit `codex/qwen4-exact-m3` update select 5 for automatic prefill and keep 3 for custom prefill steps. Verify the resolved depth with `--profile-show`. Changing the depth can change the generated text even at temperature 0.

When using `--prefill-step-size 512` with Muse, prefer Balanced. In an M3 Ultra test, Speed at depth 7 exhausted the token budget on XHigh with that step. Setting `--mtp-depth 3` restored the answer. The standard Speed preset with automatic prefill completed the same test.

The community Qwen4 4-bit checkpoint has no embedded MTP head. In the M3 trials ordinary decode was also faster than depth-4 MTP on oQ4e. Use `--mtp` only with compatible assets.

For a new or unrecognized checkpoint, AFM uses standard execution. The resolver reads local metadata before loading the model. If the initial launch needs a download, rerun `--profile-show` after the checkpoint is cached. Preview does not load weights or verify every shard.

## Save and edit your own policy

```bash
afm mlx -m "$MODEL" --profile balanced --prefill-step-size 1024 --concurrent 2 --profile-save my-chat
afm mlx -m "$MODEL" --profile my-chat --profile-show
afm mlx -m "$MODEL" --profile my-chat --profile-default
afm mlx -m "$MODEL" --profile balanced --profile-default
```

The last command restores the Balanced preference. Use the same model ID or path that you used to save the profile. The CLI prints the file location. Each new name creates a new JSON file under `~/.afm/profiles` or the absolute directory in `AFM_PROFILE_DIR`. Existing names and built-ins are protected. Edit your JSON file locally, or choose **Duplicate and edit** to save another copy from the selected preset in the WebUI. Blank fields inherit from the selected policy. A WebUI copy uses the saved policy, excluding transient CLI overrides.

Custom names start with a lowercase letter or digit and may contain lowercase letters, digits, hyphens and underscores, up to 48 characters. The built-in names and `pick` are reserved.

```json
{
  "version": 1,
  "model": "mlx-community/Qwen4-35B-A3B-4bit",
  "base": "balanced",
  "prefillStepSize": 1024,
  "prefixCaching": true,
  "concurrent": 2
}
```

Optional fields also include `kvBits` (4 or 8), `mtp`, `mtpDepth` and `assistant`. Omit `kvBits` for native precision. Supported settings depend on the model. Use only trusted local assistant paths. Invalid profiles fail closed. If a preference points to an invalid file, explicitly select Balanced and save it as the default.

## Validate

Run `python3 Scripts/test-inference-profiles.py --binary .build/release/afm` for offline CLI checks. Pass `--deepseek-config /path/to/config.json` to check hardware selection with a real 1214 configuration. Use `--smoke-model /path/to/small-text-checkpoint` for real generation across three launches with isolated preferences. For a DeepSeek execution check, set `AFM_V41_STATS=1` before launching DeepSeek and inspect prefill chunk size, skipped decoder rows and draft depth. Assistant activation on Muse is reported at load, and `AFM_MUSE_STATS=1` enables draft acceptance counters.
