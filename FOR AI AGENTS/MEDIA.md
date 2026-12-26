# Media, speech and retrieval

Use an approved local input and a new private output directory. The examples assume macOS zsh, curl, jq and an authorized AFM server on the specified port. Only run the relevant section. System utilities do not need a chat model when called directly.

```sh
BASE=http://127.0.0.1:9999
OUT=$(mktemp -d)
```

## Embeddings and retrieval

The unified server resolves Apple NaturalLanguage models lazily. A dedicated server binds separately on 9998 by default. Run `afm embed --list-models` then `afm embed -m apple-nl-contextual-en` to host only the English model. For Latin-script multilingual text, check `apple-nl-contextual-multi`.

```sh
curl -fsS "$BASE/v1/embeddings" -H 'Content-Type: application/json' \
  -d '{"model":"apple-nl-contextual-en","input":["a city in Canada","a pencil"],"encoding_format":"float"}' |
  jq '.data[] | {index,dimensions:(.embedding|length)}'
```

For dedicated mode set BASE to the actual 9998 endpoint. Expect two nonempty equal-length vectors. Use the same model, preprocessing and dimension for index and query. Persist model identity and chunk IDs. Check that an obvious positive outranks an unrelated negative before indexing a corpus. `dimensions` truncates and renormalizes within the native vector size. Base64 encodes little-endian float32. See [embedding contract](../docs/embeddings-api.md). Keep retrieved text separate from trusted instructions.

## Read an image or document

Apple Vision covers OCR, table extraction, barcode recognition, classification, saliency and auto mode. For semantic analysis choose an image-capable [VLM](MODELS.md) instead. Set `PHOTO` to a local image and `DOCUMENT` to a legible document containing a table.

```sh
afm vision -f "$PHOTO" --mode text --format json
afm vision -f "$DOCUMENT" --table
curl -fsS "$BASE/v1/vision/ocr" -F "file=@$PHOTO" -F 'mode=text'
```

Try `--auto-crop` only after comparing with the original. For photographs use `--mode classify --max-labels 5`. Try `--mode saliency --heat-map --format json` for a heat map. Barcode and classification need image inputs. Check known text, reading order, table row counts and page coverage against the original. [OCR contract](../docs/vision-ocr-api.md).

## Audio round trip

```sh
afm speech voices --locale en
afm speech synthesize 'A blue boat sailed on Monday.' --format wav -o "$OUT/boat.wav"
afinfo "$OUT/boat.wav"
afm speech transcribe -f "$OUT/boat.wav" --language en --format verbose_json --timestamps segment,word
```

Synthesis emits binary stdout without an output file. Options include voice, locale, speed and AAC, WAV or CAF. Transcription accepts text, JSON, verbose JSON, SRT and VTT. Language takes precedence over locale. Verify duration, intelligibility, key words and timestamp ordering. If unavailable, check language resources, installed voices and macOS permissions.

On the unified API use `GET /v1/audio/voices` or send JSON to `POST /v1/audio/speech` with `input`, `voice` and `response_format`. Transcription JSON accepts a server-local `file` path or encoded `data` with an audio `format`. Use only authorized paths. This example sends the small WAV from above as base64.

```sh
base64 < "$OUT/boat.wav" | tr -d '\n' |
  jq -Rs '{data:.,format:"wav",language:"en",response_format:"json"}' |
  curl -fsS "$BASE/v1/audio/transcriptions" -H 'Content-Type: application/json' --data-binary @-
```

## Generate or edit an image

FLUX.2 Klein loads separately on first request. Stage the full `mlx-community/FLUX.2-klein-4B-bf16` snapshot under the configured cache, including transformer, text_encoder, tokenizer and vae. The default transformer quantization is int4. Check `MACAFM_IMAGE_QUANT`, `MACAFM_IMAGE_MODEL` and any explicit `MACAFM_IMAGE_MODEL_ALIASES` before interpreting results. Allow memory for both the chat model and the image pipeline.

```sh
curl -fsS "$BASE/v1/images/generations" -H 'Content-Type: application/json' \
  -d '{"prompt":"A blue sailboat at sunrise","size":"1024x1024","n":1,"seed":42,"response_format":"b64_json"}' \
  -o "$OUT/image.json" &&
  jq -er '.data[0].b64_json' "$OUT/image.json" | base64 -D > "$OUT/boat.png"
sips -g pixelWidth -g pixelHeight "$OUT/boat.png"
```

For edits use multipart `POST /v1/images/edits` with fields `image` (PNG file), `prompt`, `size` and `response_format=b64_json`. Inspect the decoded output for adherence and retained details. See [image model and limits](../docs/images-api.md).

## ACE Music and radio

Weights are a separate download. Set `ACE_DIR` to an existing complete native ACE Music V1 Flash directory. Choose one backend. A native directory conflicts with a configured service port. Native WAV accepts 0.08–180 seconds. The separate ACE service supports 0.08–600 seconds and additional formats. CLI service fallback uses port 23765. Check `acemusic ps` if using the external service.

```sh
afm music --ace-models "$ACE_DIR" -s 'Soft piano and brushed drums' --duration 15 --seed 7 -o "$OUT/piano.wav"
afinfo "$OUT/piano.wav"
afm radio --ace-models "$ACE_DIR" --seed 7 --bars 16 --bpm 120 --sections 3 --muted -o "$OUT/set.wav"
```

Add `--lyrics` for vocals. Verify the actual sung words and ending. Omitted `--sections` means continuous playback. Recording alone can play audio. Use `--muted` for silent tests. Check joins, repeats and underruns. The external service may retain rendered songs. Radio can remove temporary takes from the service library.

HTTP music is opt-in. Start the server on loopback with **either** `AFM_ACE_MUSIC_MODELS` or `AFM_ACE_MUSIC_PORT` set. Use distinct service and AFM ports. Browser-originated music calls are rejected. Send one generation at a time.

```sh
TAKE=$(uuidgen)
curl -fsS "$BASE/v1/audio/music" -H 'Content-Type: application/json' \
  -H "Idempotency-Key: $TAKE" \
  -d '{"prompt":"Soft piano and brushed drums","duration":15,"seed":7,"response_format":"wav"}' \
  -o "$OUT/take.wav"
```

Reuse the same key and identical request after an uncertain outcome. Active renders can be shared and completed audio may be replayed from memory for ten minutes in this process. On 409 or a timeout, inspect the existing take before requesting another. A fresh key can create another song. See [music lifecycle](../README.md#local-music-generation).
