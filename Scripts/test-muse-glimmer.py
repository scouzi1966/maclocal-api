#!/usr/bin/env python3
"""Exercise the AFM CLI and a disposable HTTP server with a local Muse Glimmer 1.5 model."""

import argparse
import base64
import json
import os
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path


def answer(text, expected):
    assert expected.lower() in text.lower(), "Missing expected answer"
    assert not any(
        marker in text
        for marker in ("<|", "to=self", "to=user", "to=commentary", "<atem:", "<think>")
    ), "Channel controls leaked"
    assert len(text) < 120, "Unexpected extra content"


def pngpart(key, data):
    return (
        struct.pack(">I", len(data))
        + key
        + data
        + struct.pack(">I", zlib.crc32(key + data))
    )


def sample_image():
    # Rectangular test tensor, blue left half and yellow right half.
    row = bytes([0]) + bytes([0, 0, 255]) * 224 + bytes([255, 255, 0]) * 224
    png = (
        b"\x89PNG\r\n\x1a\n"
        + pngpart(b"IHDR", struct.pack(">IIBBBBB", 448, 224, 8, 2, 0, 0, 0))
        + pngpart(b"IDAT", zlib.compress(row * 224))
        + pngpart(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def check_server(url, model):
    def chat(messages, **opts):
        payload = dict(model=model, messages=messages, temperature=0, max_tokens=4096)
        payload.update(opts)
        request = urllib.request.Request(
            url + "/chat/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=300)

    def complete(messages, **opts):
        with chat(messages, **opts) as response:
            choice = json.load(response)["choices"][0]
        assert choice["finish_reason"] != "length", "Truncated completion"
        return choice["message"]

    for effort in ("low", "medium", "high", "xhigh"):
        msg = complete(
            [dict(role="user", content="Answer with just the capital of Japan.")],
            reasoning_effort=effort,
        )
        answer(msg.get("content") or "", "Tokyo")
        print("PASS HTTP", effort, flush=True)

    with chat(
        [
            dict(
                role="user", content="Reply with just the name of the capital of Italy."
            )
        ],
        stream=True,
        stream_options={"include_usage": True},
    ) as response:
        visible = ""
        done = False
        stops = 0
        reasoning = False
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            for choice in json.loads(data).get("choices", []):
                delta = choice.get("delta", {})
                reasoning |= bool(delta.get("reasoning_content"))
                visible += delta.get("content") or ""
                if choice.get("finish_reason") == "stop":
                    stops += 1
        assert done and stops == 1, "Expected one stop and DONE"
        assert reasoning, "Missing reasoning channel"
        answer(visible, "Rome")
        print("PASS SSE", flush=True)

    parts = [
        {"type": "image_url", "image_url": {"url": sample_image()}},
        {
            "type": "text",
            "text": "Name the two colors in this image in order from left to right. Two words only.",
        },
    ]
    msg = complete([dict(role="user", content=parts)])
    result = msg.get("content") or ""
    answer(result, "blue")
    assert result.lower().index("blue") < result.lower().index("yellow"), (
        "Wrong color order"
    )
    print("PASS image", flush=True)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_code",
                "description": "Return the live verification code for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    messages = [
        dict(
            role="user",
            content="Call get_code once for Toronto. Then reply only with the code returned by the tool.",
        )
    ]
    message = complete(messages, tools=tools)
    calls = message.get("tool_calls") or []
    assert len(calls) == 1, "Expected one tool call"
    call = calls[0]
    assert (
        call["function"]["name"] == "get_code"
        and json.loads(call["function"]["arguments"])["city"] == "Toronto"
    )
    messages.extend(
        [
            dict(role="assistant", content=None, tool_calls=calls),
            dict(role="tool", tool_call_id=call["id"], content="T846"),
        ]
    )
    answer(complete(messages, tools=tools).get("content") or "", "T846")
    print("PASS tool round trip", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path(__file__).resolve().parents[1] / ".build/release/afm",
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="Local checkpoint folder"
    )
    parser.add_argument(
        "--assistant", type=Path, help="Optional local Muse 1.5 DFlash2 checkpoint folder"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("This test requires Python assertions")
    if not (args.model / "config.json").is_file():
        parser.error("Local model config.json not found")
    os.environ["HF_HUB_OFFLINE"] = "1"
    base = [
        str(args.binary.resolve()),
        "mlx",
        "-m",
        str(args.model.resolve()),
        "--vlm",
        "--reasoning-effort",
        "low",
        "--disable-prefix-caching",
    ]
    if args.assistant:
        for name in ("config.json", "model.safetensors"):
            if not (args.assistant / name).is_file():
                parser.error(f"Missing assistant file {name}")
        base.extend(["--mtp", "--mtp-model", str(args.assistant.resolve()), "--mtp-depth", "7"])
    run = subprocess.run(
        base
        + [
            "--temperature",
            "0",
            "--max-tokens",
            "1024",
            "-s",
            "Reply with only the name of the capital of Canada.",
            "--json",
        ],
        text=True,
        capture_output=True,
        timeout=180,
        check=True,
    )
    answer(json.loads(run.stdout)["choices"][0]["message"]["content"], "Ottawa")
    print("PASS CLI", flush=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    with tempfile.TemporaryFile() as log:
        env = os.environ.copy()
        if args.assistant:
            env["AFM_MUSE_STATS"] = "1"
        server = subprocess.Popen(
            base + ["--hostname", "127.0.0.1", "--port", str(port)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(150):
                if server.poll() is not None:
                    raise RuntimeError("Server exited during startup")
                try:
                    with urllib.request.urlopen(url + "/models", timeout=3) as response:
                        served = json.load(response)["data"][0]["id"]
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Server startup")
            check_server(url, served)
        finally:
            server.terminate()
            try:
                server.wait(20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        if args.assistant:
            log.seek(0)
            # Require actual draft rounds across the four efforts and SSE.
            # A startup probe may only run one round.
            requests = [
                int(line.split(b"rounds=")[1].split()[0])
                for line in log if b"[Muse DFlash] rounds=" in line
            ]
            assert sum(n > 1 for n in requests) >= 5, "Muse silently fell back to ordinary decoding"
            print("PASS Muse DFlash verification", flush=True)


if __name__ == "__main__":
    main()
