#!/usr/bin/env python3
"""Compare warmed local Qwen4 chat servers one at a time using the same requests.

Start the server with prefix caching, thinking and speculative decoding off.
Set server concurrency to --clients. For example, with AFM on port 9999,

    python3 Scripts/benchmarks/benchmark_qwen4_matrix.py --url http://127.0.0.1:9999/v1 \
        --model /Volumes/models/Qwen4-35B-A3B-4bit --clients 4 > baseline.jsonl

Restart on the same weights and repeat with --compare baseline.jsonl to
require identical visible answers. Use --quality on both runs for short
exact-answer tasks and retrieval in varied text. JSONL goes to stdout.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import random
import statistics
import threading
import time
import urllib.request

from benchmark_qwen4_plain import LINE, PROMPT

LENGTHS = (4096, 16384, 65536, 131072)
LABELS = ("Alpha", "Bravo", "Charlie", "Delta", "Echo", "Golf", "Hotel", "India")


def prompt(length, slot):
    return LABELS[slot] + "\n" + LINE * ((length - 48) // 11) + PROMPT


def quality_tasks():
    yield "arithmetic", "Return only the integer result of 203 multiplied by 17.", "3451"
    yield "swift", "In Swift, what does [3, 9, 1].sorted().last! evaluate to? Return just the digit.", "9"
    yield "translation", "Translate 'Canada' into Spanish. Return only the country name.", "Canadá"
    for position, code in zip((0.05, 0.5, 0.95), ("QUARTZ", "VIOLET", "MINT")):
        rng = random.Random(code)
        lines = [f"Parcel {i} was sent from {rng.choice(('Lima', 'Paris', 'Oslo', 'Perth'))} to depot {rng.randrange(500)}."
                 for i in range(1024)]
        lines.insert(int(position * len(lines)), f"The verification word for package Atlas is {code}.")
        yield f"retrieve-{position}", "\n".join(lines) + (
            "\nWhat is the verification word for package Atlas? Reply only with that uppercase word."), code


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def ask(args, text, limit, barrier):
    body = dict(model=args.model, temperature=0, stream=True, max_tokens=limit,
                messages=[dict(role="user", content=text)], stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False))
    request = urllib.request.Request(args.url.rstrip("/") + "/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    chunks = []
    first = finish = usage = None
    barrier.wait(timeout=30)
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise ValueError(event["error"])
            usage = event.get("usage") or usage
            choices = event.get("choices", [])
            if len(choices) > 1 or (choices and finish is not None):
                raise ValueError("Unexpected choice after completion or multiple completions")
            for choice in choices:
                if choice.get("index", 0) != 0:
                    raise ValueError("Unexpected completion index")
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    raise ValueError("Thinking must be disabled")
                piece = delta.get("content") or ""
                if first is None and piece.strip():
                    first = time.perf_counter()
                chunks.append(piece)
                finish = choice.get("finish_reason") or finish
        else:
            raise ValueError("Truncated SSE stream")
    end = time.perf_counter()
    if not usage or first is None or finish not in ("length", "stop"):
        raise ValueError("Missing usage, visible answer or finish reason")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", usage.get("cached_tokens"))
    if type(cached) is not int or cached != 0:
        raise ValueError(f"Expected zero cached tokens, got {cached}")
    if any(type(usage.get(key)) is not int or usage[key] < 1 for key in ("prompt_tokens", "completion_tokens")):
        raise ValueError("Invalid token counts")
    answer = "".join(chunks)
    n = usage["completion_tokens"]
    return dict(start=start, end=end, ttft=first-start, elapsed=end-start,
                prompt_tokens=usage["prompt_tokens"], output_tokens=n, cached_tokens=cached,
                stream_tps=(n-1)/(end-first) if n > 1 else None,
                end_to_end_tps=n/(end-start), prompt_hash=digest(text),
                response_hash=digest(answer), answer=answer, finish=finish)


def run(args, name, texts, limit, expected=None):
    barrier = threading.Barrier(len(texts))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(texts)) as pool:
        results = list(pool.map(lambda text: ask(args, text, limit, barrier), texts))
    wall = max(r["end"] for r in results) - min(r["start"] for r in results)
    passed = True
    for row in results:
        answer = row.pop("answer")
        if expected is None:
            passed &= row["output_tokens"] == limit and row["finish"] == "length"
        else:
            row["answer"] = answer
            row["correct"] = answer.strip() == expected and row["finish"] == "stop"
            passed &= row["correct"]
    latencies = sorted(r["elapsed"] for r in results)
    return dict(prompt_tokens_per_second_to_last_first=sum(r["prompt_tokens"] for r in results) /
                (max(r["start"] + r["ttft"] for r in results) - min(r["start"] for r in results)),
                case=name, rows=results, passed=passed, clients=len(results),
                median_ttft=statistics.median(r["ttft"] for r in results),
                last_ttft=max(r["ttft"] for r in results), wall=wall,
                cohort_p95_s=latencies[math.ceil(.95*len(results))-1],
                aggregate_tps=sum(r["output_tokens"] for r in results)/wall)


def signature(result):
    return [(r["prompt_hash"], r["prompt_tokens"], r["response_hash"], r["output_tokens"], r["finish"])
            for r in result["rows"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="API base including /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--clients", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS, choices=LENGTHS)
    parser.add_argument("--quality", action="store_true", help="Single-client exact-answer probes instead of speed tests")
    parser.add_argument("--compare", type=argparse.FileType("r"))
    args = parser.parse_args()
    if len(set(args.lengths)) != len(args.lengths) or (args.quality and args.clients != 1):
        parser.error("Use unique lengths and one client for quality probes")
    reference = {}
    if args.compare:
        for line in args.compare:
            entry = json.loads(line)
            if (not args.quality and not entry["passed"]) or entry["case"] in reference:
                parser.error("Invalid reference result")
            reference[entry["case"]] = signature(entry)
    if args.quality:
        tests = ((name, [text], 32, expected) for name, text, expected in quality_tasks())
    else:
        for n, b in ((512, 1), (4096, args.clients)):
            warm = run(args, "warmup", [prompt(n, i) for i in range(b)], 64)
            if not warm["passed"]:
                raise ValueError("Warmup ended early")
        tests = ((f"{n}x{args.clients}", [prompt(n, i) for i in range(args.clients)], 256, None)
                 for n in args.lengths)
    success = True
    for name, texts, limit, expected in tests:
        result = run(args, name, texts, limit, expected)
        if args.compare:
            result["matches"] = reference.pop(name, None) == signature(result)
            result["passed"] &= result["matches"]
        success &= result["passed"]
        print(json.dumps(result), flush=True)
    if reference:
        parser.error("Unmatched reference cases")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
