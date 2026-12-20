"""Exercise the model harness argument parser and run loop without starting AFM."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
SOURCE = (SCRIPTS / "mlx-model-test.sh").read_text()
BASH = "/opt/homebrew/bin/bash" if Path("/opt/homebrew/bin/bash").exists() else shutil.which("bash")
QWEN4 = "mlx-community/Qwen4-35B-A3B-4bit"

# Exercise the real selection and metadata writes in a private directory.
SETUP = "\n".join([
    "set -uo pipefail",
    "AFM=/usr/bin/true",
    "PORT=9877",
    SOURCE[SOURCE.index("DEFAULT_PROMPT="):SOURCE.index("# Generation needs the OpenAI SDK")],
    "models() { printf '%s\\n' 'local/first' 'local/second'; }",
    SOURCE[SOURCE.index('mkdir -p "$(dirname "$RESULTS_FILE")"'):SOURCE.index("# ── Server management")],
])
LOOP = SOURCE[SOURCE.index("# ── Main test loop"):SOURCE.index('echo "=== All tests complete.')]
HARNESS = "\n".join([
    SETUP,
    """run_test() { printf 'RUN %s\\n' "$1"; }""",
    LOOP,
])


class ModelSelectionTests(unittest.TestCase):
    def select(self, *flags, prompts=None, fail=False):
        with tempfile.TemporaryDirectory() as work:
            command = [BASH, "-c", HARNESS, "fixture", *flags]
            report = Path(work) / "report.jsonl"
            snapshot = report.with_suffix(".prompts.txt")
            report.write_text("prior report")
            snapshot.write_text("prior prompts")
            if prompts is not None:
                path = Path(work) / "test prompts.txt"
                path.write_text(prompts)
                command.extend(["--prompts", str(path)])
            result = subprocess.run(
                command, cwd=work, text=True, capture_output=True, timeout=30,
                env=dict(os.environ, SCRIPT_DIR=str(SCRIPTS), MACAFM_MLX_MODEL_CACHE=work,
                         AFM_RESULTS_FILE=str(report), AFM_SERVER_LOG_DIR=work),
            )
            if fail:
                self.assertEqual(report.read_text(), "prior report")
                self.assertEqual(snapshot.read_text(), "prior prompts")
            elif prompts is not None:
                self.assertEqual(snapshot.read_text(), prompts)
            self.assertFalse(list(Path(work).glob(".prompt-input.*")))
        if fail:
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("RUN ", result.stdout)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        runs = [json.loads(line[4:]) for line in result.stdout.splitlines() if line.startswith("RUN ")]
        self.assertTrue(runs, result.stderr)
        return runs

    def test_nightly_is_opt_in_and_preserves_default_matrix(self):
        self.assertEqual([r["model"] for r in self.select("--nightly")], [QWEN4])
        matrix = {r["model"] for r in self.select()}
        self.assertIn("mlx-community/SmolLM3-3B-4bit", matrix)
        self.assertIn("mlx-community/Qwen3-Coder-Next-4bit", matrix)
        self.assertGreaterEqual(len(matrix), 28)

    def test_comma_list_is_split_once_for_plain_and_global_prompts(self):
        for prompts in (None, "[all]\nAnswer briefly.\n"):
            runs = self.select("--nightly", "--model", "team/one, team/two,team/one", prompts=prompts)
            self.assertEqual([r["model"] for r in runs], ["team/one", "team/two"])
            if prompts:
                self.assertTrue(all(r["prompts"] == ["Answer briefly."] for r in runs))

    def test_template_expansion_does_not_add_a_combined_model(self):
        prompts = "[all]\nShared.\n[@ precise]\ntemperature: 0\nOne word.\n"
        runs = self.select("--model", "org/a,org/b", "--nightly", prompts=prompts)
        self.assertEqual([(r["model"], r["label"]) for r in runs],
                         [("org/a", "precise"), ("org/b", "precise")])
        self.assertEqual(runs[0]["prompts"], ["Shared.", "One word."])

    def test_prompt_file_can_override_or_inherit_nightly_model(self):
        for prompts in ("[all]\nHello\n", "[@ variant]\nHello\n"):
            runs = self.select("--nightly", prompts=prompts)
            self.assertEqual([r["model"] for r in runs], [QWEN4])
        runs = self.select("--nightly", prompts="[all]\nHi\n[other/model]\nQuestion\n")
        self.assertEqual([r["model"] for r in runs], ["other/model"])

    def test_cache_discovery_with_global_prompts(self):
        runs = self.select("--models", "--nightly", prompts="[all]\nShared.\n")
        self.assertEqual([r["model"] for r in runs], ["local/first", "local/second"])

    def test_explicit_selection_overrides_discovery_and_respects_named_sections(self):
        prompts = "temperature: 0.1\n[all]\nShared.\n[org/a]\nSpecific.\n"
        runs = self.select("--models", "--nightly", "--model", "org/a,org/b", prompts=prompts)
        self.assertEqual([r["model"] for r in runs], ["org/a", "org/b"])
        self.assertEqual([r["prompts"] for r in runs], [["Shared.", "Specific."], ["Shared."]])
        self.assertTrue(all(r["temperature"] == 0.1 for r in runs))

    def test_missing_named_model_uses_fallback_when_no_global_prompts(self):
        runs = self.select("--model", "org/a,org/b", prompts="[org/a]\nSpecific.\n")
        self.assertEqual([(r["model"], r["prompts"]) for r in runs],
                         [("org/a", ["Specific."]), ("org/b", [])])

    def test_single_run_larger_than_argument_limit_reaches_client(self):
        # Run the real per-request path against a local stub that echoes the prompt size.
        harness = "\n".join([
            SETUP,
            SOURCE[SOURCE.index("capability_cache_file()"):SOURCE.index("# ── Main test loop")],
            "lsof() { return 1; }",
            "wait_for_server() { return 0; }",
            "capture_server_capabilities() { return 1; }",
            "kill_server() { wait \"$1\"; }",
            "sleep() { :; }",
            LOOP,
        ])
        with tempfile.TemporaryDirectory() as work:
            report = Path(work) / "report.jsonl"
            prompt = "a" * (os.sysconf("SC_ARG_MAX") + 1)
            path = Path(work) / "long.txt"
            path.write_text(f"[all]\n{prompt}\n")
            (Path(work) / "openai.py").write_text("""
class OpenAI:
    def __init__(self, **kwargs):
        self.chat = self.completions = self
    def create(self, **kwargs):
        raise RuntimeError("fixture received " + str(len(kwargs["messages"][-1]["content"])))
""")
            result = subprocess.run(
                [BASH, "-c", harness, "fixture", "--model", "org/a", "--prompts", str(path)],
                cwd=work, text=True, capture_output=True, timeout=60,
                env=dict(os.environ, PYTHONPATH=work, SCRIPT_DIR=str(SCRIPTS),
                         MACAFM_MLX_MODEL_CACHE=work, AFM_RESULTS_FILE=str(report), AFM_SERVER_LOG_DIR=work),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            records = [json.loads(line) for line in report.read_text().splitlines()]
            self.assertEqual(len(records), 2, result.stderr)
            self.assertEqual(records[1]["error"], f"fixture received {len(prompt)}")
            self.assertEqual(len(records[1]["prompt"]), len(prompt))

    def test_large_comprehensive_plan_preserves_model_order_and_indices(self):
        prompts = (SCRIPTS / "test-llm-comprehensive.txt").read_text()
        models = [f"local/model-{i}" for i in range(10)]
        runs = self.select("--model", ",".join(models), "--tests", "1,10", prompts=prompts)
        self.assertEqual([r["model"] for r in runs], [models[0], models[-1]])
        self.assertEqual(runs[0]["label"], runs[1]["label"])

    def test_empty_and_missing_model_ids_fail_before_execution(self):
        self.select("--model", fail=True)
        for value in ("", "one,,two", "one,", "--nightly"):
            self.select("--model", value, fail=True)
        self.select(prompts="[all]\nShared.\n", fail=True)

    def test_invalid_test_selection_fails_before_any_run(self):
        self.select("--nightly", "--tests", fail=True)
        self.select("--model", "org/a,org/b", "--tests", "3", fail=True)
        for value in ("", " ", "bad", "1,x", "1,", "1,,2", "0", "3", "2-1", "-1", "1-", "1-90000"):
            with self.subTest(value=value):
                self.select("--model", "org/a,org/b", "--tests", value,
                            prompts="[all]\nShared.\n", fail=True)

    def test_test_ranges_are_deduplicated_in_run_order(self):
        for prompts in (None, "[all]\nShared.\n", "[@ example]\nQuestion.\n"):
            with self.subTest(prompts=prompts):
                runs = self.select("--model", "org/a,org/b,org/c,org/d", "--tests", "4, 2-3,2",
                                   prompts=prompts)
                self.assertEqual([r["model"] for r in runs], ["org/b", "org/c", "org/d"])


if __name__ == "__main__":
    unittest.main()
