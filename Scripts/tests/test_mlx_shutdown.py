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


def check(binary, model, signo, repeat):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    client = request.build_opener(request.ProxyHandler({}))
    args = [str(binary), "mlx", "-m", str(model), "--hostname", "127.0.0.1",
            "--port", str(port), "--no-think", "--concurrent", "1"]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, HF_HUB_OFFLINE="1"),
                                start_new_session=True)
        try:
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
            proc.send_signal(signo)
            if repeat:
                time.sleep(0.01)
                if proc.poll() is None:
                    proc.send_signal(signo)
            rc = proc.wait(timeout=30)
            log.seek(0)
            if rc != 0 or log.read().count(b"Server shutdown complete") != 1:
                raise RuntimeError(f"Incomplete shutdown or unexpected exit {rc}")
            print(f"PASS {signo.name}, repeated={repeat}, exit={rc}", flush=True)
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
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("The model directory must already exist")
    for repeated in (False, True):
        for sig in (signal.SIGTERM, signal.SIGINT):
            check(args.binary.resolve(), args.model.resolve(), sig, repeated)
