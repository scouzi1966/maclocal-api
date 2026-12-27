"""Validate concurrent accounting and stream checks without an inference server."""
import io
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]):
    import benchmark_qwen4_matrix as matrix


def stream(*chunks, cached=0, done=True):
    usage = dict(prompt_tokens=4096, completion_tokens=2, prompt_tokens_details=dict(cached_tokens=cached))
    rows = [dict(choices=[dict(delta=dict(content=text))]) for text in chunks]
    rows.append(dict(choices=[dict(delta={}, finish_reason="stop")], usage=usage))
    return io.BytesIO(b"".join(b"data: " + json.dumps(row).encode() + b"\n" for row in rows)
                      + (b"data: [DONE]\n" if done else b""))


class MatrixTests(unittest.TestCase):
    args = SimpleNamespace(url="http://127.0.0.1:9999/v1", model="qwen4")

    @unittest.skipUnless(sys.platform == "darwin", "macOS process accounting")
    def test_live_footprint(self):
        read = matrix.footprint_reader(os.getpid())
        self.assertGreater(read(), 0)
        self.assertGreater(read(), 0)

    def test_reject_bad_pid(self):
        for pid in (0, -1, 2**32 + 1):
            with self.assertRaises(ValueError):
                matrix.footprint_reader(pid)

    def test_footprint_peak_and_missing_samples(self):
        stop = Mock()
        stop.wait.side_effect = [False, False, True]
        result = matrix.monitor(Mock(side_effect=[1, 18, 2, 3]), stop)
        self.assertEqual(result, dict(peak_footprint_bytes=18, footprint_samples=4))
        args = SimpleNamespace(**vars(self.args), read_footprint=Mock(side_effect=OSError("exited")))
        with patch.object(matrix.urllib.request, "urlopen", return_value=stream("ok")), self.assertRaises(OSError):
            matrix.run(args, "test", ["one"], 2)

    def test_footprint_does_not_change_answer_check(self):
        args = SimpleNamespace(**vars(self.args), read_footprint=lambda: 123)
        with patch.object(matrix.urllib.request, "urlopen", return_value=stream("ok")):
            result = matrix.run(args, "test", ["one"], 2, "ok")
        self.assertEqual(result["peak_footprint_bytes"], 123)
        self.assertGreaterEqual(result["footprint_samples"], 2)
        self.assertTrue(result["passed"])

    def test_first_visible_text_and_validation(self):
        with patch.object(matrix.urllib.request, "urlopen", return_value=stream(" ", "ok")), \
                patch.object(matrix.time, "perf_counter", side_effect=[2., 5., 6.]):
            result = matrix.ask(self.args, "hello", 8, threading.Barrier(1))
        self.assertEqual(result["ttft"], 3.)
        self.assertEqual(result["stream_tps"], 1.)
        for data in [stream("ok", done=False), stream("ok", cached=None), stream("ok", cached=1), stream(" ")]:
            with patch.object(matrix.urllib.request, "urlopen", return_value=data), self.assertRaises(ValueError):
                matrix.ask(self.args, "hello", 8, threading.Barrier(1))

    def test_aggregate_uses_wall_time_and_preserves_slot_order(self):
        def ask(args, text, limit, barrier):
            barrier.wait(timeout=5)
            start, elapsed = ((2., 6.) if text == "a" else (1., 4.))
            return dict(start=start, end=start+elapsed, elapsed=elapsed, output_tokens=8, ttft=1.,
                        answer=text, prompt_tokens=10, prompt_hash=text, finish="length", response_hash=text)
        with patch.object(matrix, "ask", side_effect=ask):
            result = matrix.run(self.args, "two", ["a", "b"], 8)
        self.assertEqual(result["aggregate_tps"], 16 / 7)
        self.assertEqual(result["cohort_p95_s"], 6.)
        self.assertEqual([s[0] for s in matrix.signature(result)], ["a", "b"])

    def test_quality_and_parity_are_distinct(self):
        with patch.object(matrix.urllib.request, "urlopen", return_value=stream("**42**")):
            result = matrix.run(self.args, "answer", ["test"], 8, "42")
        self.assertFalse(result["passed"])
        self.assertEqual(result["rows"][0]["answer"], "**42**")
        signature = matrix.signature(result)
        result["rows"][0]["ttft"] += 4
        self.assertEqual(matrix.signature(result), signature)
        result["rows"][0]["prompt_tokens"] += 1
        self.assertNotEqual(matrix.signature(result), signature)

    def test_concurrent_prompts_are_distinct(self):
        for n in matrix.LENGTHS:
            inputs = [matrix.prompt(n, slot) for slot in range(8)]
            self.assertEqual(len(set(inputs)), 8)
            self.assertTrue(all(matrix.PROMPT in text for text in inputs))

    def test_quality_checks_exact_answer(self):
        for answer, ok in [("42", True), ("42 words", False)]:
            with patch.object(matrix.urllib.request, "urlopen", return_value=stream(answer)):
                result = matrix.run(self.args, "answer", ["test"], 8, "42")
            self.assertEqual(result["passed"], ok)


if __name__ == "__main__":
    unittest.main()
