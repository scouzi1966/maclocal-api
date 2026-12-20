import Vapor
import AFMKit
import Foundation

/// Serves a hand-curated OpenAPI 3.1 spec describing the AFM HTTP surface
/// at `GET /openapi.json` and a Scalar-rendered HTML browser at `GET /docs`.
/// (T1.7)
///
/// The spec covers the agent-relevant endpoints: chat completions (incl.
/// cancellation, request-id headers, stream_options, parallel_tool_calls),
/// embeddings, audio transcribe/synthesize, vision OCR, batch completions,
/// files, tokenize / count_tokens, models, health, and metrics. It is
/// hand-maintained — keep it in sync when adding new endpoints.
///
/// `/docs` returns a minimal HTML shell that loads Scalar's API reference
/// renderer from a CDN. The page works offline only if the CDN is reachable;
/// agents that need a fully offline UI should consume `/openapi.json` directly.
struct OpenAPIController: RouteCollection {
    let musicEnabled: Bool

    init(musicEnabled: Bool = false) {
        self.musicEnabled = musicEnabled
    }

    func boot(routes: RoutesBuilder) throws {
        routes.get("openapi.json", use: openAPI)
        routes.get("docs", use: docs)
    }

    func openAPI(req: Request) async throws -> Response {
        let response = Response(status: .ok)
        response.headers.add(name: .contentType, value: "application/json")
        response.headers.add(name: .accessControlAllowOrigin, value: "*")
        response.body = .init(string: musicEnabled ? Self.musicSpecJSON : Self.specJSON)
        return response
    }

    func docs(req: Request) async throws -> Response {
        let response = Response(status: .ok)
        response.headers.add(name: .contentType, value: "text/html; charset=utf-8")
        response.body = .init(string: Self.docsHTML)
        return response
    }

    /// Minimal Scalar-loader page. Points at `/openapi.json` on the same origin.
    static let docsHTML: String = """
    <!doctype html>
    <html>
      <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>afm — API reference</title>
        <style>body { margin: 0 }</style>
      </head>
      <body>
        <script id="api-reference" data-url="/openapi.json"></script>
        <script src="https://cdn.jsdelivr.net/npm/@scalar/api-reference"></script>
      </body>
    </html>
    """

    /// Hand-curated OpenAPI 3.1 spec. Intentionally kept compact — describes
/// the surface agents actually call rather than every property of every
    /// payload. JSON-encoded inline so we don't fight SPM resource bundling.
    static let specJSON = schema(musicEnabled: false)
    static let musicSpecJSON = schema(musicEnabled: true)

    private static let musicPath = #"""
        "/v1/audio/music": {
          "post": {
            "tags": ["audio"],
            "summary": "Generate a song on a loopback server using ACE Music V1 Flash",
            "description": "Requires a local non-browser client. Native mode supports WAV up to 180 seconds. Service mode also supports FLAC and MP3 up to 600 seconds.",
            "parameters": [{
              "name": "Idempotency-Key", "in": "header", "required": false,
              "description": "Use the same key and music options to replay a render in this server process for up to ten minutes.",
              "schema": { "type": "string", "pattern": "^[A-Za-z0-9._:-]+$", "maxLength": \#(MusicRequestStore.maximumKeyBytes) }
            }],
            "requestBody": { "required": true, "content": { "application/json": { "schema": {
              "type": "object", "required": ["prompt"],
              "properties": {
                "model": { "type": "string", "const": "ACE-Music/ACE-Music-V1-Flash" },
                "prompt": { "type": "string", "minLength": 1 },
                "lyrics": { "type": "string" },
                "duration": { "type": "number", "minimum": 0.08, "maximum": 600, "default": \#(MusicBackend.defaultDuration) },
                "seed": { "type": "integer", "minimum": 0, "maximum": 4294967295 },
                "response_format": { "type": "string", "enum": ["wav", "flac", "mp3"], "default": "wav" }
              }
            } } } },
            "responses": {
              "200": { "description": "Generated audio", "content": { "audio/wav": {}, "audio/flac": {}, "audio/mpeg": {} } },
              "400": { "description": "Invalid request or unsupported format" },
              "403": { "description": "Only local non-browser requests are allowed" },
              "409": { "description": "Key reused for a different request, or the original render cannot be replayed" },
              "415": { "description": "Expected JSON" },
              "429": { "description": "Generation is busy" },
              "502": { "description": "Generation or export failed" },
              "503": { "description": "Model or service unavailable" },
              "504": { "description": "Timed out waiting for ACE Music" }
            }
          }
        },
    """#

    private static func schema(musicEnabled: Bool) -> String {
    #"""
    {
      "openapi": "3.1.0",
      "info": {
        "title": "afm — local OpenAI-compatible API",
        "version": "0.9.14",
        "description": "OpenAI-compatible local LLM server for Apple Silicon. Backs both Apple Foundation Models and HuggingFace MLX models. See docs/clients/ for per-agent recipes.",
        "license": { "name": "MIT" }
      },
      "servers": [
        { "url": "http://localhost:9999", "description": "Default local instance" }
      ],
      "tags": [
        { "name": "chat", "description": "Chat completions" },
        { "name": "responses", "description": "OpenAI Responses API" },
        { "name": "embeddings", "description": "Text embeddings" },
        { "name": "audio", "description": "Speech transcription and synthesis" },
        { "name": "vision", "description": "Apple Vision OCR" },
        { "name": "images", "description": "FLUX.2 Klein image generation and editing" },
        { "name": "batch", "description": "Batch completions API" },
        { "name": "tokenize", "description": "Tokenizer access for context-budgeting" },
        { "name": "models", "description": "Model discovery" },
        { "name": "health", "description": "Liveness and observability" }
      ],
      "components": {
        "parameters": {
          "RequestIdHeader": {
            "name": "X-Request-ID",
            "in": "header",
            "required": false,
            "description": "Optional inbound correlation id; if absent the server mints `req_<uuid12>`. Echoed on every response and surfaced in `error.request_id`.",
            "schema": { "type": "string" }
          }
        },
        "headers": {
          "XRequestID": {
            "description": "Server-assigned or echoed request correlation id.",
            "schema": { "type": "string" }
          },
          "XAFMCompatibility": {
            "description": "Present as `emulated` only when an explicitly configured image-model alias was routed to the local image model.",
            "schema": { "type": "string", "const": "emulated" }
          },
          "XAFMEmulatedParameters": {
            "description": "Comma-separated request parameters whose behavior was emulated.",
            "schema": { "type": "string" }
          }
        },
        "schemas": {
          "ChatCompletionRequest": {
            "type": "object",
            "required": ["messages"],
            "properties": {
              "model": { "type": "string" },
              "messages": { "type": "array", "items": { "$ref": "#/components/schemas/Message" } },
              "temperature": { "type": "number" },
              "top_p": { "type": "number" },
              "top_k": { "type": "integer" },
              "min_p": { "type": "number" },
              "max_tokens": { "type": "integer" },
              "max_completion_tokens": { "type": "integer" },
              "presence_penalty": { "type": "number" },
              "repetition_penalty": { "type": "number" },
              "seed": { "type": "integer" },
              "logprobs": { "type": "boolean" },
              "top_logprobs": { "type": "integer", "minimum": 0, "maximum": 20 },
              "stop": { "type": "array", "items": { "type": "string" } },
              "stream": { "type": "boolean" },
              "stream_options": {
                "type": "object",
                "properties": {
                  "include_usage": { "type": "boolean", "description": "When false, the final SSE chunk does not carry a usage block. Default true." }
                }
              },
              "tools": { "type": "array", "items": { "$ref": "#/components/schemas/Tool" } },
              "tool_choice": { "description": "auto | none | required | { type: 'function', function: { name } }" },
              "parallel_tool_calls": { "type": "boolean", "description": "When false, the server emits at most one tool call per assistant turn." },
              "response_format": { "$ref": "#/components/schemas/ResponseFormat" }
            }
          },
          "Message": {
            "type": "object",
            "required": ["role"],
            "properties": {
              "role": { "type": "string", "enum": ["system", "developer", "user", "assistant", "tool"] },
              "content": { "description": "string or array of content parts (text | image_url | input_audio)" },
              "name": { "type": "string" },
              "tool_calls": { "type": "array" },
              "tool_call_id": { "type": "string" }
            }
          },
          "Tool": {
            "type": "object",
            "required": ["type", "function"],
            "properties": {
              "type": { "type": "string", "const": "function" },
              "function": {
                "type": "object",
                "required": ["name"],
                "properties": {
                  "name": { "type": "string" },
                  "description": { "type": "string" },
                  "parameters": { "type": "object" },
                  "strict": { "type": "boolean" }
                }
              }
            }
          },
          "ResponseFormat": {
            "type": "object",
            "required": ["type"],
            "properties": {
              "type": { "type": "string", "enum": ["text", "json_object", "json_schema"] },
              "json_schema": {
                "type": "object",
                "properties": {
                  "name": { "type": "string" },
                  "description": { "type": "string" },
                  "schema": { "type": "object" },
                  "strict": { "type": "boolean" }
                }
              }
            }
          },
          "ChatCompletionResponse": {
            "type": "object",
            "properties": {
              "id": { "type": "string" },
              "object": { "type": "string", "const": "chat.completion" },
              "model": { "type": "string" },
              "choices": { "type": "array" },
              "usage": { "type": "object" }
            }
          },
          "ResponsesRequest": {
            "type": "object",
            "required": ["input"],
            "properties": {
              "model": { "type": "string" },
              "input": { "description": "A string or array of Responses input items, including input_text, input_image, function_call, and function_call_output." },
              "instructions": { "type": "string" },
              "previous_response_id": { "type": "string" },
              "background": { "type": "boolean" },
              "stream": { "type": "boolean" },
              "max_output_tokens": { "type": "integer" },
              "tools": { "type": "array", "items": { "type": "object" } },
              "text": { "type": "object", "description": "Structured output configuration in text.format." }
            }
          },
          "ResponsesResponse": {
            "type": "object",
            "required": ["id", "object", "status", "output"],
            "properties": {
              "id": { "type": "string" },
              "object": { "type": "string", "const": "response" },
              "status": { "type": "string", "enum": ["in_progress", "completed", "failed", "incomplete"] },
              "output": { "type": "array", "items": { "type": "object" } },
              "usage": { "type": ["object", "null"] }
            }
          },
          "CompletionRequest": {
            "type": "object",
            "required": ["prompt"],
            "properties": {
              "model": { "type": "string" },
              "prompt": { "type": "string" },
              "max_tokens": { "type": "integer", "minimum": 0 },
              "temperature": { "type": "number" },
              "top_p": { "type": "number" },
              "top_k": { "type": "integer" },
              "min_p": { "type": "number" },
              "repetition_penalty": { "type": "number" },
              "presence_penalty": { "type": "number" },
              "seed": { "type": "integer" },
              "stop": { "oneOf": [{ "type": "string" }, { "type": "array", "items": { "type": "string" } }] },
              "stream": { "type": "boolean" },
              "ignore_eos": { "type": "boolean" },
              "stream_options": {
                "type": "object",
                "properties": {
                  "include_usage": { "type": "boolean", "description": "Emit one exact final usage chunk." },
                  "continuous_usage_stats": { "type": "boolean", "const": false, "description": "Continuous usage is not supported." }
                }
              }
            }
          },
          "CompletionResponse": {
            "type": "object",
            "properties": {
              "id": { "type": "string" },
              "object": { "type": "string", "const": "text_completion" },
              "model": { "type": "string" },
              "choices": { "type": "array" },
              "usage": { "type": "object" }
            }
          },
          "ImageGenerationRequest": {
            "type": "object",
            "additionalProperties": false,
            "required": ["prompt"],
            "properties": {
              "model": { "type": "string", "description": "Must match MACAFM_IMAGE_MODEL or an alias explicitly listed in MACAFM_IMAGE_MODEL_ALIASES." },
              "prompt": { "type": "string", "minLength": 1, "maxLength": 32000 },
              "background": { "type": "string", "enum": ["transparent", "opaque", "auto"], "x-afm-support": "unsupported" },
              "moderation": { "type": "string", "enum": ["low", "auto"], "x-afm-support": "unsupported" },
              "n": { "type": "integer", "minimum": 1, "maximum": 4, "default": 1 },
              "output_compression": { "type": "integer", "minimum": 0, "maximum": 100, "x-afm-support": "unsupported" },
              "output_format": { "type": "string", "const": "png", "x-afm-support": "exact" },
              "partial_images": { "type": "integer", "minimum": 0, "maximum": 3, "x-afm-support": "unsupported" },
              "quality": { "type": "string", "enum": ["auto", "low", "medium", "high", "standard", "hd"], "x-afm-support": "unsupported" },
              "size": { "type": "string", "description": "auto or WIDTHxHEIGHT from 64 through 2048. Both dimensions must be divisible by 16 and the aspect ratio must be between 1:3 and 3:1." },
              "response_format": { "type": "string", "const": "b64_json" },
              "seed": { "type": "integer", "minimum": 0, "description": "AFM extension for deterministic generation." },
              "stream": { "type": "boolean", "const": false, "x-afm-support": "unsupported-when-true" },
              "style": { "type": "string", "enum": ["vivid", "natural"], "x-afm-support": "unsupported" },
              "user": { "type": "string", "description": "Accepted as non-behavioral client metadata." }
            }
          },
          "ImagesResponse": {
            "type": "object",
            "additionalProperties": false,
            "required": ["created", "data"],
            "properties": {
              "created": { "type": "integer" },
              "data": {
                "type": "array",
                "items": {
                  "type": "object",
                  "additionalProperties": false,
                  "required": ["b64_json"],
                  "properties": { "b64_json": { "type": "string", "contentEncoding": "base64" } }
                }
              }
            }
          },
          "OpenAIError": {
            "type": "object",
            "properties": {
              "error": {
                "type": "object",
                "properties": {
                  "message": { "type": "string" },
                  "type": { "type": "string" },
                  "code": { "type": "string", "nullable": true },
                  "param": { "type": "string", "nullable": true },
                  "request_id": { "type": "string", "nullable": true }
                }
              }
            }
          },
          "TokenizeRequest": {
            "type": "object",
            "properties": {
              "model": { "type": "string" },
              "text": { "type": "string", "description": "OpenAI/Anthropic style." },
              "prompt": { "type": "string", "description": "vLLM style alias for text." }
            }
          },
          "TokenizeResponse": {
            "type": "object",
            "required": ["tokens", "count", "model"],
            "properties": {
              "tokens": { "type": "array", "items": { "type": "integer" } },
              "count": { "type": "integer" },
              "model": { "type": "string" },
              "max_model_len": { "type": "integer", "nullable": true }
            }
          },
          "CountTokensResponse": {
            "type": "object",
            "required": ["input_tokens", "model"],
            "properties": {
              "input_tokens": { "type": "integer" },
              "model": { "type": "string" }
            }
          },
          "CancellationResponse": {
            "type": "object",
            "required": ["id", "object", "cancelled"],
            "properties": {
              "id": { "type": "string" },
              "object": { "type": "string", "const": "chat.completion.cancellation" },
              "cancelled": { "type": "boolean" }
            }
          }
        }
      },
      "paths": {
        "/v1/chat/completions": {
          "post": {
            "tags": ["chat"],
            "summary": "Create a chat completion",
            "parameters": [{ "$ref": "#/components/parameters/RequestIdHeader" }],
            "requestBody": {
              "required": true,
              "content": {
                "application/json": { "schema": { "$ref": "#/components/schemas/ChatCompletionRequest" } }
              }
            },
            "responses": {
              "200": {
                "description": "Chat completion (or SSE stream when `stream:true`).",
                "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } },
                "content": {
                  "application/json": { "schema": { "$ref": "#/components/schemas/ChatCompletionResponse" } },
                  "text/event-stream": { "schema": { "type": "string", "description": "SSE: data: <ChatCompletionStreamResponse>\\n\\n ... data: [DONE]" } }
                }
              },
              "400": { "description": "Bad request", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "503": { "description": "Server full / queue saturated; carries Retry-After: 2", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } }
            }
          }
        },
        "/v1/completions": {
          "post": {
            "tags": ["chat"],
            "summary": "Create a raw-prompt text completion",
            "parameters": [{ "$ref": "#/components/parameters/RequestIdHeader" }],
            "requestBody": {
              "required": true,
              "content": {
                "application/json": { "schema": { "$ref": "#/components/schemas/CompletionRequest" } }
              }
            },
            "responses": {
              "200": {
                "description": "Text completion (or SSE stream when `stream:true`).",
                "content": {
                  "application/json": { "schema": { "$ref": "#/components/schemas/CompletionResponse" } },
                  "text/event-stream": { "schema": { "type": "string" } }
                }
              },
              "400": { "description": "Bad request", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "503": { "description": "Server full / queue saturated", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } }
            }
          }
        },
        "/v1/responses": {
          "post": {
            "tags": ["responses"],
            "summary": "Create a response",
            "description": "Supports text, Qwen VLM image input, tools, structured output, streaming lifecycle events, previous_response_id chaining, and background execution.",
            "requestBody": { "required": true, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/ResponsesRequest" } } } },
            "responses": {
              "200": { "description": "Completed response or Responses SSE stream.", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/ResponsesResponse" } }, "text/event-stream": { "schema": { "type": "string" } } } },
              "202": { "description": "Background response accepted.", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/ResponsesResponse" } } } }
            }
          }
        },
        "/v1/responses/{response_id}": {
          "get": {
            "tags": ["responses"],
            "summary": "Retrieve a stored or background response",
            "parameters": [{ "name": "response_id", "in": "path", "required": true, "schema": { "type": "string" } }],
            "responses": { "200": { "description": "Stored response", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/ResponsesResponse" } } } } }
          }
        },
        "/v1/chat/completions/{id}/cancel": {
          "post": {
            "tags": ["chat"],
            "summary": "Cancel an inflight chat completion (T1.5)",
            "parameters": [
              { "name": "id", "in": "path", "required": true, "schema": { "type": "string" } }
            ],
            "responses": {
              "200": { "description": "Cancellation triggered", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/CancellationResponse" } } } },
              "404": { "description": "Unknown id (already completed or never registered)", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/CancellationResponse" } } } }
            }
          }
        },
        "/v1/tokenize": {
          "post": {
            "tags": ["tokenize"],
            "summary": "Tokenize text (vLLM-compatible)",
            "requestBody": { "required": true, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/TokenizeRequest" } } } },
            "responses": {
              "200": { "description": "Tokens + count", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/TokenizeResponse" } } } },
              "422": { "description": "No MLX model loaded (Foundation backend has no public tokenizer)", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } }
            }
          }
        },
        "/v1/count_tokens": {
          "post": {
            "tags": ["tokenize"],
            "summary": "Count tokens (Anthropic-compatible)",
            "requestBody": { "required": true, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/TokenizeRequest" } } } },
            "responses": {
              "200": { "description": "Token count", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/CountTokensResponse" } } } },
              "422": { "description": "No MLX model loaded", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } }
            }
          }
        },
        "/v1/messages/count_tokens": {
          "post": {
            "tags": ["tokenize"],
            "summary": "Count tokens for an Anthropic Messages conversation",
            "requestBody": { "required": true, "content": { "application/json": { "schema": { "type": "object", "required": ["messages"], "properties": { "model": { "type": "string" }, "system": {}, "messages": { "type": "array" } } } } } },
            "responses": {
              "200": { "description": "Token count", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/CountTokensResponse" } } } },
              "422": { "description": "No MLX model loaded", "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } }
            }
          }
        },
        "/v1/messages": {
          "post": {
            "tags": ["chat"],
            "summary": "Create an Anthropic-compatible message",
            "requestBody": { "required": true, "content": { "application/json": { "schema": { "type": "object", "required": ["messages", "max_tokens"], "properties": { "model": { "type": "string" }, "system": {}, "messages": { "type": "array" }, "max_tokens": { "type": "integer" }, "stream": { "type": "boolean" } } } } } },
            "responses": {
              "200": { "description": "Message or Anthropic SSE event stream" },
              "400": { "description": "Invalid Anthropic Messages request" }
            }
          }
        },
        "/v1/embeddings": {
          "post": {
            "tags": ["embeddings"],
            "summary": "Create embeddings",
            "requestBody": { "required": true, "content": { "application/json": { "schema": { "type": "object" } } } },
            "responses": { "200": { "description": "Embeddings vector(s)" } }
          }
        },
        \#(musicEnabled ? musicPath : "")
        "/v1/audio/transcriptions": {
          "post": {
            "tags": ["audio"],
            "summary": "Transcribe audio (Apple Speech)",
            "requestBody": { "required": true, "content": { "multipart/form-data": { "schema": { "type": "object" } } } },
            "responses": { "200": { "description": "Transcription result" } }
          }
        },
        "/v1/images/generations": {
          "post": {
            "tags": ["images"],
            "summary": "Generate images with FLUX.2 Klein",
            "parameters": [{ "$ref": "#/components/parameters/RequestIdHeader" }],
            "requestBody": { "required": true, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/ImageGenerationRequest" } } } },
            "responses": {
              "200": {
                "description": "Base64-encoded PNG images",
                "headers": {
                  "X-Request-ID": { "$ref": "#/components/headers/XRequestID" },
                  "X-AFM-Compatibility": { "$ref": "#/components/headers/XAFMCompatibility" },
                  "X-AFM-Emulated-Parameters": { "$ref": "#/components/headers/XAFMEmulatedParameters" }
                },
                "content": { "application/json": { "schema": { "$ref": "#/components/schemas/ImagesResponse" } } }
              },
              "400": { "description": "Invalid or unsupported request parameter", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "405": { "description": "Method not allowed", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "413": { "description": "Request body exceeds 1 MB", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "415": { "description": "Request must use application/json", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "500": { "description": "Image generation failed", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "503": { "description": "Configured image model unavailable", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } }
            }
          }
        },
        "/v1/images/edits": {
          "post": {
            "tags": ["images"],
            "summary": "Edit an image with FLUX.2 Klein",
            "parameters": [{ "$ref": "#/components/parameters/RequestIdHeader" }],
            "requestBody": {
              "required": true,
              "content": {
                "multipart/form-data": {
                  "schema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["prompt", "image"],
                    "properties": {
                      "model": { "type": "string", "description": "Must match MACAFM_IMAGE_MODEL or an explicitly configured alias." },
                      "prompt": { "type": "string", "minLength": 1, "maxLength": 32000 },
                      "image": { "type": "string", "format": "binary", "maxLength": 20971520, "description": "One PNG, JPEG, or WebP image, at most 20 MB." },
                      "background": { "type": "string", "enum": ["transparent", "opaque", "auto"], "x-afm-support": "unsupported" },
                      "input_fidelity": { "type": "string", "enum": ["high", "low"], "x-afm-support": "unsupported" },
                      "mask": { "type": "string", "format": "binary", "x-afm-support": "unsupported" },
                      "moderation": { "type": "string", "enum": ["low", "auto"], "x-afm-support": "unsupported" },
                      "n": { "type": "integer", "minimum": 1, "maximum": 4 },
                      "output_compression": { "type": "integer", "minimum": 0, "maximum": 100, "x-afm-support": "unsupported" },
                      "output_format": { "type": "string", "const": "png", "x-afm-support": "exact" },
                      "partial_images": { "type": "integer", "minimum": 0, "maximum": 3, "x-afm-support": "unsupported" },
                      "quality": { "type": "string", "enum": ["auto", "low", "medium", "high"], "x-afm-support": "unsupported" },
                      "size": { "type": "string", "description": "auto or WIDTHxHEIGHT from 64 through 2048; dimensions divisible by 16; aspect ratio 1:3 through 3:1." },
                      "response_format": { "type": "string", "const": "b64_json" },
                      "seed": { "type": "integer", "minimum": 0, "description": "AFM extension for deterministic generation." },
                      "stream": { "type": "boolean", "const": false, "x-afm-support": "unsupported-when-true" },
                      "user": { "type": "string", "description": "Accepted as non-behavioral client metadata." }
                    }
                  }
                }
              }
            },
            "responses": {
              "200": {
                "description": "Base64-encoded edited PNG images",
                "headers": {
                  "X-Request-ID": { "$ref": "#/components/headers/XRequestID" },
                  "X-AFM-Compatibility": { "$ref": "#/components/headers/XAFMCompatibility" },
                  "X-AFM-Emulated-Parameters": { "$ref": "#/components/headers/XAFMEmulatedParameters" }
                },
                "content": { "application/json": { "schema": { "$ref": "#/components/schemas/ImagesResponse" } } }
              },
              "400": { "description": "Invalid or unsupported request parameter", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "405": { "description": "Method not allowed", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "413": { "description": "Multipart request exceeds 25 MB", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "415": { "description": "Request must use multipart/form-data", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "500": { "description": "Image edit failed", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } },
              "503": { "description": "Configured image model unavailable", "headers": { "X-Request-ID": { "$ref": "#/components/headers/XRequestID" } }, "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpenAIError" } } } }
            }
          }
        },
        "/v1/audio/speech": {
          "post": {
            "tags": ["audio"],
            "summary": "Synthesize speech (Apple AVSpeechSynthesizer)",
            "requestBody": { "required": true, "content": { "application/json": { "schema": { "type": "object" } } } },
            "responses": { "200": { "description": "Audio bytes" } }
          }
        },
        "/v1/ocr": {
          "post": {
            "tags": ["vision"],
            "summary": "Apple Vision OCR over image input",
            "requestBody": { "required": true, "content": { "application/json": { "schema": { "type": "object" } } } },
            "responses": { "200": { "description": "Extracted text" } }
          }
        },
        "/v1/batch/completions": {
          "post": {
            "tags": ["batch"],
            "summary": "SSE-multiplexed batch completions",
            "requestBody": { "required": true, "content": { "application/json": { "schema": { "type": "object" } } } },
            "responses": { "200": { "description": "Batch SSE stream" } }
          }
        },
        "/v1/files": {
          "post": {
            "tags": ["batch"],
            "summary": "Upload a file (used by batch API)",
            "responses": { "200": { "description": "File object" } }
          }
        },
        "/v1/models": {
          "get": {
            "tags": ["models"],
            "summary": "List available models",
            "responses": { "200": { "description": "Model list" } }
          }
        },
        "/health": {
          "get": {
            "tags": ["health"],
            "summary": "Liveness probe",
            "responses": { "200": { "description": "OK" } }
          }
        },
        "/metrics": {
          "get": {
            "tags": ["health"],
            "summary": "Prometheus metrics (vLLM-namespaced)",
            "responses": { "200": { "description": "text/plain Prometheus exposition format" } }
          }
        }
      }
    }
    """#
    }
}
