# Choose weights and tune inference

## Resolve the exact checkpoint

1. Record model owner, repository, revision, quantization, tokenizer and template. Match the user's weights before changing engines. A model family name alone cannot establish compatible vision, MTP, tools or context limits.
2. Look for complete cached assets on the approved volume. Inspect `config.json`, tokenizer files and every shard listed by the index. Resolve symlinks and verify that the mounted volume exists. Check free disk space and available unified memory separately.
3. Prefer `-m "$MODEL_DIR"` with an absolute directory to bind a specific snapshot. For repository lookup set `MACAFM_MLX_MODEL_CACHE` to an existing cache root before launch. Common layouts include `owner/model`, `models/owner/model` and Hugging Face `models--owner--model/snapshots/revision`. [Path resolution](../docs/model-path-resolution.md) explains additional roots. Check the actual download destination printed by this build.
4. A first repository launch can download many gigabytes. If strictly offline, verify every dependency, including optional heads and system assets, and enforce the network policy outside the model process. Never replace a missing checkpoint with an unrelated quant to get a passing result.

For a local text baseline set `MODEL` and run the following. Capture stderr separately when parsing JSON and avoid verbose or compatibility switches in machine output.

```sh
afm mlx -m "$MODEL" --temperature 0 --no-think --max-tokens 128 --json \
  -s 'What is 17 times 19? Reply with only the number.'
```

Check for 323 in the final answer. Increase the token budget if a reasoning model never reached visible text. Some templates interpret `--no-think` as reduced reasoning.

## Inference profiles

Verify `afm mlx --profile-list` on the installed binary. Use `afm mlx -m "$MODEL" --profile-show` before loading. A saved choice applies to this model unless overridden. With no choice, `managed: false` preserves manual options. Do not save a preference unless requested. The [profile guide](../docs/inference-profiles.md) covers editable copies, the TUI and WebUI.

Use full prefill for fidelity. DeepSeek Speed uses approximate bounded prefill on eligible M3 Ultra hardware and can change answers. For Muse, the optional local assistant is separate. Ordinary Qwen4 decoding stays the default. Record the resolved plan, checkpoint and options when benchmarking.

## Control dimensions independently

| Question | Controls | How to verify |
|---|---|---|
| Which backend? | `--mlx-runtime mlx` is default. `dwarfstar` explicitly selects compatible GGUF. `auto` inspects compatibility. | Inspect startup identity and exact assets. A directory and a GGUF are distinct inputs. |
| What sampling? | `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--seed`, repetition and presence penalties | Record request overrides. Greedy output can still diverge across numerical implementations. |
| How much output? | `--max-tokens` defaults to 8192 on the MLX CLI. `--stop` accepts comma-separated sequences. | Check the loaded context limit, prompt overhead, reasoning tokens, visible content and finish reason. |
| How much reasoning? | `--reasoning-effort` accepts low, medium, high, xhigh or max. `--no-think` and `--no-thinking` override effort and template settings. | Test the model's own supported levels. `--raw` changes reasoning extraction. |
| Reuse or memory? | Prefix caching defaults on for supported paths. `--disable-prefix-caching` opts out. `--kv-bits 4` or `8` requests quantized KV. | Compare identical-prefix and unrelated prompts. Check output quality, memory pressure and cache-hit telemetry. |
| Prompt throughput? | Leave `--prefill-step-size` architecture-tuned first. Larger steps can increase memory. | Measure prefill separately from generation. Log warmed and cold trials. |
| Parallel clients? | Default serial. `--concurrent 4` requests up to four on eligible models. | Compare isolated latency, queue time and aggregate throughput at fixed concurrency. |
| Speculation? | MTP defaults off. `--mtp-depth` defaults to 1. Use matching model-specific assets. | Verify the drafter actually ran, acceptance and completed answers. Maintain a no-draft control. |

The CLI currently ignores `--max-kv-size`, `--trust-remote-code`, `--chat-template` and `--dtype`. Streaming KV eviction is inactive. `--default-chat-template-kwargs` expects a JSON object. `--cache-profile-path` writes timing records. `--profile` belongs to checkpoint conversion. Consult the [full parser index](matrix.json) for exact spellings.

## Model playbooks

### Qwen

Use `mlx-community/Qwen4-35B-A3B-4bit` for the [matched plain benchmark](../Scripts/benchmarks/QWEN4_PLAIN.md). Start with ordinary decode. Treat oQ checkpoints, different bits per weight and embedded-head variants as separate rows. Validate the tokenizer, prompt token counts and output before measuring speed. Do not pick a vendor implicitly.

Qwen3.6 MTP needs compatible weights with the head. Qwen3.8 can prefetch an extra quantization-matched head. `--mtp-model` overrides its location. For supported Qwen Next assets, compare the baseline with `--mtp --mtp-depth 3 --qwen-mtp-profile throughput-v2`. The CLI setting overrides `AFM_QWEN_MTP_PROFILE`. `off` disables profile defaults while individual overrides can remain. `--qwen-ngram-residency` defaults to mapped. Test prewarm separately. See [decode notes](../docs/decode-optimizations.md). For a compatible dense Gemma4 text verifier, test `--eagle3 "$DRAFTER"` with the correct local model.

### Muse Glimmer 1.5

The community 30B MLX 4-bit weights take about 19.5 GB. Use `--vlm` for text and images. Video is unsupported. Template default is xhigh. Max maps to xhigh and no-think maps to low.

```sh
MUSE=mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit
afm mlx -m "$MUSE" --vlm --reasoning-effort low -s 'What is the capital of Canada?'
afm mlx -m "$MUSE" --vlm --reasoning-effort medium --media "$PHOTO" -s 'Describe the image.'
```

Set `PHOTO` to an approved readable image. For assisted greedy text, set `ASSISTANT` to the separate 5.54 GB local [Muse assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) directory with `config.json` and `model.safetensors`. Depth 7 below is an experiment. Images, sampling and tool calls use ordinary decoding.

```sh
afm mlx -m "$MUSE" --vlm --reasoning-effort low --temperature 0 \
  --mtp --mtp-model "$ASSISTANT" --mtp-depth 7 -s 'What is the capital of Canada?'
```

### DeepSeek

The [original V4.1 Flash 1214](https://github.com/scouzi1966/AFMKit/blob/v0.1.26/docs/DEEPSEEK_V41_FLASH.md) uses native MLX. Keep all 48 original shards available. Budget about 475 GiB disk, at least 290 GiB Metal recommended working set and additional memory for macOS and inference. Check Metal's reported limit independently of physical RAM. Use one text sequence, at most 32,768 total tokens and full prompt processing. No DSML tool calls, image input, DSpark, converted quants or prefix snapshots on this path.

```sh
AFM_V41_CED_PREFILL=0 afm mlx -m "$MODEL_DIR" --no-think \
  --disable-prefix-caching --concurrent 1 --prefill-step-size 512 -p 19998
```

The SDK documents opt-in `AFM_V41_CED_PREFILL=1` with step 1024 for approximate fresh-prompt processing. Later layers process a restricted tail. Label these results separately and compare long-context correctness.

A compatible **V4 GGUF** follows the [DwarfStar path](../docs/dwarfstar-runtime.md). Use `afm mlx -m "$GGUF" --mlx-runtime dwarfstar` for a local file. For an approved remote repository, select an exact asset using `--gguf-file`. Verify architecture metadata. DwarfStar rejects media, VLM, KV quantization, MTP, EAGLE3, repetition or presence penalties and guided JSON. DSpark uses a separate compatible support file. Compare `--dspark-strict` with assisted decode. For isolated runtime tests use `afm dwarfstar-bench -m "$GGUF" --tokens 256 --runs 3`.

## Conversion and migration

`afm mlx-convert --source "$SOURCE" --output "$NEW_DIR"` inspects an existing local source without automatic download. Defaults depend on layout, including native for DeepSeek V4, mlx-affine-4 for GLM-5.3 Flash and afm-mapped-4 for Qwen3.8 Flash Next. GLM and Qwen require an inferable or explicit 40-character `--source-revision`. Only DeepSeek dwarfstar-executor takes and requires `--template-gguf`. Verify resulting files and a known answer before use. Keep the original. `--overwrite` deletes an existing conversion directory. `afm mlx-align-executor --checkpoint` rewrites existing executor files in place. Require explicit authorization, verified backup and adequate free space before either destructive action.
