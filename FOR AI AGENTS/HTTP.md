# HTTP client recipes

Use an approved server started with the [run guide](RUN.md). The examples use a loopback instance on port 9999, curl and optional jq. Run them in one shell. Confirm the binary on the server host separately. The main `/health` payload includes a static service version.

## Establish the contract

```sh
BASE=http://127.0.0.1:9999
curl -fsS "$BASE/health" | jq .
curl -fsS "$BASE/v1/models" | jq '.data[] | {id, owned_by}'
curl -fsS "$BASE/props" | jq .
curl -fsS "$BASE/openapi.json" | jq '.paths | keys'
```

Set `CHAT` to the exact advertised **chat** ID. The unified server also lists auxiliary models. Never assume the first entry is appropriate. The standalone embedding server has a smaller API. Read [matrix.json](matrix.json) for method, path, handler, collection limit and gate. A registered route may still reject unsupported inputs. `/docs` serves an interactive reference. For this example, choose the following ID only if advertised.

```sh
CHAT=mlx-community/Qwen3-0.6B-4bit
payload=$(jq -nc --arg id "$CHAT" '{model:$id,messages:[{role:"user",content:"Reply with the capital of Canada."}],stream:false,max_tokens:512}')
curl -fsS "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "$payload" |
  jq '{answer:.choices[0].message.content,finish:.choices[0].finish_reason,usage}'
```

For this prompt, expect Ottawa and a complete answer. A length finish, empty content, refusal or reasoning-only return needs inspection. Keep the original response for private debugging when permitted. To inspect HTTP failures use `curl -i -sS` without `-f` on a safe reproduction. Never log private request data by default.

## Streaming, accounting and cancellation

```sh
RID=$(uuidgen)
curl -fsSN "$BASE/v1/chat/completions" -H "X-Request-ID: $RID" \
  -H 'Content-Type: application/json' \
  -d "$(jq -c '.stream=true | .stream_options={include_usage:true}' <<< "$payload")"
```

Use a proper SSE parser. Accumulate complete events across transport fragments. For chat, concatenate visible `choices[].delta.content` per choice, keep `reasoning_content` separate, and merge tool fragments by index. A role, empty delta or usage-only event is not a visible token. Require a terminal finish and stream completion, checking for errors before accepting results. Responses and Messages adapters have their own event shapes.

To cancel a live registered chat stream from a second client, pass its **request ID** to `POST /v1/chat/completions/{id}/cancel`. Use the accepted request header ID and URL-encode path components. Check `cancelled`. A 404 can mean completion won the race. A generated chat completion ID can differ. Closing an HTTP connection does not prove all background work stopped.

## Choose the correct API dialect

| Operation | Request | Validation |
|---|---|---|
| Standard chat | `POST /v1/chat/completions` with `model` and `messages` | Inspect role, content, tool calls, finish, usage |
| Raw prompt | `POST /v1/completions` with `model` and `prompt` | Requires raw generation capability. Read `choices[].text` |
| Responses | `POST /v1/responses` with `input` and optional `instructions` | Inspect status and output items. Storage defaults on. Use `store:false` for a disposable request |
| Continue or poll | Send `previous_response_id` or `GET /v1/responses/{response_id}` | Reuse a stored ID on the same process. Background requires storage |
| Messages | `POST /v1/messages` with `max_tokens`, user/assistant messages and optional separate `system` | Inspect typed content blocks and stop reason |
| Token budget | `POST /v1/tokenize` or `/v1/count_tokens` with `text` or `prompt` | MLX tokenizer required. Read `tokens` and `count` or `input_tokens` |
| Conversation budget | `POST /v1/messages/count_tokens` with a conversation | Transcript estimate. Leave room for template, tools, media and output |

```sh
curl -fsS "$BASE/v1/responses" -H 'Content-Type: application/json' \
  -d "$(jq -nc --arg id "$CHAT" '{model:$id,input:"Name a planet.",store:false}')" | jq '.output'
curl -fsS "$BASE/v1/messages" -H 'Content-Type: application/json' \
  -d "$(jq -c 'del(.stream)' <<< "$payload")" | jq '.content'
curl -fsS "$BASE/v1/tokenize" -H 'Content-Type: application/json' -d '{"text":"Hello world"}'
```

## Tool loop and strict output

1. Describe tools using OpenAI function schemas. Start with a harmless read-only stub and native parser detection. Send a relevant prompt. Choose auto, none, required or a named function where supported.
2. Wait for the complete call. Parse `function.arguments` once as JSON. Check the allowlist, exact schema, user authorization and resource limits. Reject unexpected keys or malformed output. AFM produces requests for client tools.
3. Preserve the assistant message and its tool call IDs. Append one `role:"tool"` result per call with the matching `tool_call_id` and a bounded string result. Request a final answer. Limit retries, elapsed time and total tool steps.
4. For strict schema work start an eligible MLX server with `--enable-grammar-constraints` and request `strict:true`. Validate returned JSON independently. Without the engine, strict can degrade to best effort. Use `response_format.type=json_object` for JSON without a schema or use the schema form below.

```sh
schema='{"type":"json_schema","json_schema":{"name":"capital","strict":true,"schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}'
curl -fsS "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "$(jq -c --argjson fmt "$schema" '.response_format=$fmt' <<< "$payload")" |
  jq -e '.choices[0].message.content | fromjson | keys==["city"] and .city=="Ottawa"'
```

For diagnostics, compare `--tool-call-parser none` (plain markup), the automatic parser and `afm_adaptive_xml` with optional `--fix-tool-args`. Keep repaired calls separate in evaluation. [Parser guide](../docs/mlx-tool-calling.md). Do not turn argument repair into permission to run a tool.

## Batch flows

Native MLX exposes two paths. Checkpoint restrictions can still serialize generation. Keep each batch at 1–64 items with distinct nonempty IDs.

- **Multiplex SSE** · `POST /v1/batch/completions` with `requests` containing `custom_id` and a chat `body`. Demultiplex by ID and inspect each member for errors and finish state.
- **Jobs** · Upload UTF-8 JSONL as multipart `file` with `purpose=batch` to `POST /v1/files`. Each line includes `custom_id`, `method:"POST"`, `url:"/v1/chat/completions"` and a chat `body`. Submit `input_file_id` and `endpoint:"/v1/chat/completions"` to `POST /v1/batches`. Poll `GET /v1/batches/{batch_id}` with bounded backoff. Retrieve the output via `GET /v1/files/{file_id}/content`. Store needed results securely before shutdown. The batch store is in memory. Cancel only authorized jobs and delete only approved files.

```sh
curl -fsSN "$BASE/v1/batch/completions" -H 'Content-Type: application/json' \
  -d "$(jq -c '{requests:[{custom_id:"check-1",body:.}]}' <<< "$payload")"
```

## Process controls

The fixed provider owns its model. `/models/load` acknowledges a model already live without extra arguments. `/models/unload` cannot perform a hot swap. WebUI runtime and launcher endpoints are local controls with host and origin checks. Treat logs and paths as sensitive. Use a new server process for a different model. The WebUI's empty tool and stream catalogs do not provide shell execution or stream replay.
