"""Exercise the Qwen4 streaming benchmark without a model or network."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_qwen4_plain.py"
spec = importlib.util.spec_from_file_location("benchmark_qwen4_plain", SCRIPT)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def chunk(text="", finish=None):
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}]}


def measure(*events, done=True):
    stream = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    if done:
        stream += b"data: [DONE]\n\n"
    with patch.object(benchmark, "urlopen", return_value=io.BytesIO(stream)):
        return benchmark.measure("http://localhost/v1/", "qwen4", "Alpha", 400)


class Qwen4PlainTests(unittest.TestCase):
    def setUp(self):
        self.usage = dict(prompt_tokens=4448, completion_tokens=256,
                          prompt_tokens_details={"cached_tokens": 0},
                          prompt_tokens_per_second=3000, completion_tokens_per_second=140.5)
        self.text = [chunk("hello"), chunk(" world")]
        self.complete = [*self.text, chunk(finish="length"), {"choices": [], "usage": self.usage}]

    def test_separate_usage_frame(self):
        result = measure(*self.complete)
        self.assertEqual(result["text_sha256"], hashlib.sha256(b"hello world").hexdigest())
        self.assertEqual(result["decode_tps"], 140.5)
        self.assertEqual(result["chunks"], 2)

    def test_inline_usage_with_alternate_rate(self):
        self.usage["generation_tokens_per_second"] = self.usage.pop("completion_tokens_per_second")
        result = measure(self.text[0], dict(chunk(" world", "stop"), usage=self.usage))
        self.assertEqual(result["decode_tps"], 140.5)

    def test_disconnect_after_usage(self):
        with self.assertRaisesRegex(ValueError, "DONE"):
            measure(*self.complete, done=False)

    def test_missing_or_unsuccessful_finish(self):
        for finish in (None, "cancelled", "tool_calls", "error"):
            with self.subTest(finish=finish), self.assertRaises(ValueError):
                measure(*self.text, chunk(finish=finish), self.complete[-1])

    def test_server_errors_escape_terminal_controls(self):
        value = "invalid\x1b[2J\nreason"
        for event, error in ((chunk(finish=value), ValueError), ({"error": value}, RuntimeError)):
            with self.subTest(event=event), self.assertRaises(error) as caught:
                measure(*self.text, event)
            self.assertIn(repr(value), str(caught.exception))

    def test_usage_before_finish_cannot_qualify_a_run(self):
        with self.assertRaises(ValueError):
            measure(*self.text, self.complete[-1], chunk(finish="length"))

    def test_rejects_multiple_or_late_choices(self):
        extra = chunk("extra")
        for events in ([{"choices": extra["choices"] * 2}, *self.complete],
                       [{"choices": [dict(extra["choices"][0], index=1)]}, *self.complete],
                       [*self.complete, extra]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                measure(*events)

    def test_invalid_usage(self):
        for key, value in (("prompt_tokens", True), ("prompt_tokens", 0), ("completion_tokens", 255),
                           ("prompt_tokens_details", {"cached_tokens": False}),
                           ("prompt_tokens_details", {"cached_tokens": 1}),
                           ("prompt_tokens_per_second", None),
                           ("completion_tokens_per_second", 0),
                           ("completion_tokens_per_second", float("inf"))):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                measure(*self.complete[:-1], {"usage": dict(self.usage, **{key: value})})


if __name__ == "__main__":
    unittest.main()
