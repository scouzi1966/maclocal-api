#!/usr/bin/env python3
"""Exercise MLX unload in a real CLI process with an existing local model."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
from urllib import error, request


def interrupt_stream(client, url, name, proc):
    # Keep the client connected. Disconnecting it would cancel the stream
    # independently and hide a server shutdown that failed to cancel work.
    body = {"model": name, "temperature": 0, "max_tokens": 4096, "stream": True,
            "messages": [{"role": "user", "content": "List the integers from 1 to 3000, one per line."}]}
    req = request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
    with client.open(req, timeout=60) as resp:
        for line in resp:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            choices = json.loads(line[5:]).get("choices", [])
            if choices and choices[0].get("delta", {}).get("content"):
                proc.send_signal(signal.SIGTERM)
                return proc.wait(timeout=10)
    raise RuntimeError("No visible token before stream ended")


def interrupt_load(proc, log):
    # Read without moving the shared log offset. Use a checkpoint large
    # enough for the MLX loading stage to be observable.
    deadline = time.monotonic() + 60
    while proc.poll() is None and time.monotonic() < deadline:
        data = os.pread(log.fileno(), 65536, 0)
        if b"[done]" in data:
            raise RuntimeError("Model finished loading before cancellation")
        if b"loading model |" in data:
            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=10)
            log.seek(0)
            output = log.read()
            if rc != 0 or b"[done] cancelled" not in output or b"[done] ready" in output:
                raise RuntimeError(f"Loading did not cancel cleanly, exit={rc}")
            print(f"PASS SIGTERM during model load, exit={rc}", flush=True)
            return
        time.sleep(0.01)
    raise RuntimeError("MLX did not enter the loading stage")


def check(binary, model, signo, repeat=False, *, streaming=False, loading=False):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    client = request.build_opener(request.ProxyHandler({}))
    args = [str(binary), "mlx", "-m", str(model), "--hostname", "127.0.0.1",
            "--port", str(port), "--no-think", "--concurrent", "1"]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, HF_HUB_OFFLINE="1"),
                                start_new_session=True)
        try:
            if loading:
                return interrupt_load(proc, log)
            deadline = time.monotonic() + 600
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with client.open(url + "/models", timeout=2) as resp:
                        models = json.load(resp)["data"]
                    break
                except (error.URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                raise RuntimeError("MLX server did not become ready")
            name = next(m["id"] for m in models if m["owned_by"] == "mlx")
            body = {"model": name, "temperature": 0, "max_tokens": 10,
                    "messages": [{"role": "user", "content": "What is 2+2? Answer in digits."}]}
            req = request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json"})
            with client.open(req, timeout=60) as resp:
                if not json.load(resp)["choices"][0]["message"]["content"]:
                    raise RuntimeError("Empty MLX response")
            if streaming:
                rc = interrupt_stream(client, url, name, proc)
            else:
                proc.send_signal(signo)
                if repeat:
                    time.sleep(0.01)
                    if proc.poll() is None:
                        proc.send_signal(signo)
                rc = proc.wait(timeout=30)
            log.seek(0)
            if rc != 0 or log.read().count(b"Server shutdown complete") != 1:
                raise RuntimeError(f"Incomplete shutdown or unexpected exit {rc}")
            print(f"PASS {signo.name}, repeated={repeat}, streaming={streaming}, exit={rc}", flush=True)
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.seek(0)
            print(log.read().decode(errors="replace")[-2500:])
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to a small local MLX checkpoint")
    parser.add_argument("--binary", type=Path, default=Path(".build/release/afm"))
    parser.add_argument("--during-load", action="store_true",
                        help="Only test interrupting a large model before the server binds")
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("The model directory must already exist")
    if args.during_load:
        check(args.binary.resolve(), args.model.resolve(), signal.SIGTERM, loading=True)
    else:
        for repeated in (False, True):
            for sig in (signal.SIGTERM, signal.SIGINT):
                check(args.binary.resolve(), args.model.resolve(), sig, repeated)
        check(args.binary.resolve(), args.model.resolve(), signal.SIGTERM, streaming=True)
