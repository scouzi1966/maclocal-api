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

# Use the same shell sections that construct real server requests. Replace
# discovery and execution with fixtures and omit SDK, port and reporting work.
HARNESS = "\n".join([
    "set -uo pipefail",
    SOURCE[SOURCE.index("DEFAULT_PROMPT="):SOURCE.index("# Generation needs the OpenAI SDK")],
    "models() { printf '%s\\n' 'local/first' 'local/second'; }",
    SOURCE[SOURCE.index("# ── Select models"):SOURCE.index("# ── Server management")],
    """run_test() { printf 'RUN %s\\n' "$1"; }""",
    SOURCE[SOURCE.index("# ── Main test loop"):SOURCE.index('echo "=== All tests complete.')],
])


class ModelSelectionTests(unittest.TestCase):
    def select(self, *flags, prompts=None, fail=False):
        with tempfile.TemporaryDirectory() as work:
            command = [BASH, "-c", HARNESS, "fixture", *flags]
            if prompts is not None:
                path = Path(work) / "test prompts.txt"
                path.write_text(prompts)
                command.extend(["--prompts", str(path)])
            result = subprocess.run(
                command, cwd=work, text=True, capture_output=True, timeout=30,
                env=dict(os.environ, SCRIPT_DIR=str(SCRIPTS), MACAFM_MLX_MODEL_CACHE=work),
            )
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


if __name__ == "__main__":
    unittest.main()
