#!/usr/bin/env python3
"""Measure one local AFM or oMLX server. Start a fresh server for each run.

Use the same Qwen4-35B-A3B-4bit snapshot for both engines. Disable thinking
and speculative decoding at launch. Use a fresh cache directory for each server.
Run with --repetitions 150, 400 or 800 for the three reference lengths.
"""
import argparse
import hashlib
import json
import math
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen


PROMPT = ("Write a detailed Swift tutorial on sorting algorithms with five complete code "
          "examples. Include a discussion of complexity after every example.")
LINE = "The quick brown fox jumps over the lazy dog.\n"
WORDS = ("Warm", "Alpha", "Bravo", "Charlie")
MAX_CHOICES_PER_EVENT = 1
SINGLE_CHOICE_INDEX = 0
MIN_TEXT_CHUNKS = 2
REQUIRED_CACHED_TOKENS = 0
MIN_PROMPT_TOKENS = 1
MIN_RATE_EXCLUSIVE = 0.0


def measure(url, model, word, repetitions, tokens=256):
    prompt = word + "\n" + LINE * repetitions + PROMPT
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=0, max_tokens=tokens, stream=True,
                stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False))
    request = Request(url + "chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    times, text, usage = [], [], {}
    finished = False
    start = perf_counter()
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"Server error: {event['error']!r}")
            choices = event.get("choices", [])
            if len(choices) > MAX_CHOICES_PER_EVENT:
                raise ValueError("Expected a single completion")
            for choice in choices:
                if choice.get("index", SINGLE_CHOICE_INDEX) != SINGLE_CHOICE_INDEX:
                    raise ValueError("Unexpected completion index")
                if finished:
                    raise ValueError("Unexpected choice after completion")
                d = choice.get("delta", {})
                if d.get("reasoning_content") or d.get("reasoning"):
                    raise ValueError("Unexpected reasoning tokens. Check thinking settings.")
                if d.get("content"):
                    times.append(perf_counter())
                    text.append(d["content"])
                reason = choice.get("finish_reason")
                if reason is not None:
                    if reason not in ("length", "stop"):
                        raise ValueError(f"Unexpected finish reason: {reason!r}")
                    finished = True
            # Servers may attach usage to the final choice or send it separately.
            if finished and event.get("usage") is not None:
                usage = event["usage"]
        else:
            raise ValueError("Stream ended before [DONE]")
    if not finished:
        raise ValueError("Missing completion finish reason")
    elapsed = perf_counter() - start
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    completed = usage.get("completion_tokens")
    if (type(cached) is not int or cached != REQUIRED_CACHED_TOKENS
            or type(completed) is not int or completed != tokens or len(times) < MIN_TEXT_CHUNKS):
        raise ValueError(f"Expected uncached streaming output of {tokens} tokens, got {usage!r}")
    rate = usage.get("completion_tokens_per_second")
    if rate is None:
        rate = usage.get("generation_tokens_per_second")
    prefill = usage.get("prompt_tokens_per_second")
    prompt_tokens = usage.get("prompt_tokens")
    if (type(prompt_tokens) is not int or prompt_tokens < MIN_PROMPT_TOKENS
            or not all(type(v) in (int, float) and math.isfinite(v) and v > MIN_RATE_EXCLUSIVE
                       for v in (rate, prefill))):
        raise ValueError(f"Invalid server timing or token count in {usage!r}")
    return dict(prefix=word, prompt_tokens=prompt_tokens, cached_tokens=cached,
                completion_tokens=tokens, chunks=len(times), prefill_tps=prefill, decode_tps=rate,
                first_text_s=times[0] - start, elapsed_s=elapsed,
                text_sha256=hashlib.sha256("".join(text).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", help="Exact served model ID when the server lists aliases")
    parser.add_argument("--repetitions", choices=(150, 400, 800), type=int, default=400)
    parser.add_argument("--tokens", type=int, choices=(256, 512, 1024), default=256,
                        help="Generated tokens per measured request. Warm-up stays at 256.")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/v1/"
    with urlopen(url + "models", timeout=30) as response:
        models = json.load(response)["data"]
    ids = [entry["id"] for entry in models]
    if args.model is None and len(ids) != 1:
        parser.error(f"Specify --model from {ids}")
    if args.model is not None and args.model not in ids:
        parser.error(f"Unknown --model. Choose from {ids}")
    model = args.model or ids[0]
    rows = [measure(url, model, word, args.repetitions if i else 0, args.tokens if i else 256)
            for i, word in enumerate(WORDS)]
    metrics = ("prefill_tps", "decode_tps", "first_text_s", "elapsed_s")
    medians = {k: median(row[k] for row in rows[1:]) for k in metrics}
    print(json.dumps(dict(model=model, repetitions=args.repetitions, tokens=args.tokens,
                          warmup=rows[0], requests=rows[1:], medians=medians), indent=2))


if __name__ == "__main__":
    main()
