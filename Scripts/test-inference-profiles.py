#!/usr/bin/env python3
"""Exercise paired AFM CLI profile management offline, with isolated preferences."""
import argparse
import json
import os
import shlex
from pathlib import Path
import subprocess
import tempfile


def verify(binary, root, deepseek_config, smoke_model):
    prefs = root / "profiles"
    env = dict(os.environ, AFM_PROFILE_DIR=str(prefs), HF_HUB_OFFLINE="1")
    env = {k: v for k, v in env.items() if not k.startswith("AFM_V41_")}

    def run(*args, ok=True, extra=None, cwd=None):
        result = subprocess.run([binary, "mlx", *args], env={**env, **(extra or {})},
                                cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        assert (result.returncode == 0) == ok, (args, result.stderr, result.stdout)
        return result.stdout

    def preview(model, *args):
        return json.loads(run("-m", str(model), "--profile-show", *args))

    def model(name, kind, layers, width, vocab):
        folder = root / name
        folder.mkdir()
        text = dict(num_hidden_layers=layers, hidden_size=width, vocab_size=vocab,
                    num_nextn_predict_layers=3, dspark_target_layer_ids=[37, 38, 39])
        (folder / "config.json").write_text(json.dumps(dict(model_type=kind, text_config=text, quantization={"bits": 4})))
        return folder

    qwen = model("q", "qwen4_moe", 40, 2048, 248320)
    muse = model("m", "muse_glimmer", 52, 6656, 202048)
    ds = model("d", "deepseek_v41", 40, 5120, 129280)
    fake = model("DeepSeek-V4.1-Flash-1214", "unknown", 40, 5120, 129280)
    assert run("--profile-list").splitlines() == ["quality", "balanced", "speed"]
    run("--profile-list", "--profile-save", "discarded", ok=False)
    baseline = preview(qwen, "-v", "--dtype", "float16", "--trust-remote-code",
                       "--chat-template", "ignored", "--max-kv-size", "2048")
    assert baseline["profile"] == "balanced" and not baseline["managed"]
    assert preview(qwen, "--profile", "balanced")["managed"]
    assert json.loads(run("-m", "q", "--profile-show", cwd=root))["model"] == "mlx-community/q"
    assistant = root / "draft"
    assistant.mkdir()
    (assistant / "config.json").write_text('{"architectures":["DFlash2DraftModel"]}')
    draft = ["--mtp-model", str(assistant)]
    assert not preview(muse, *draft)["settings"]["mtp"]
    assert preview(muse, "--mtp", *draft)["settings"]["mtpDepth"] == 1
    run("-m", str(fake), "--profile-show", "--profile", "quality",
        extra={"AFM_V41_CED_PREFILL": "1"}, ok=False)
    # Local identifiers and saved assistant paths must survive a cwd change.
    for parent in [root / "a", root / "b"]:
        (parent / "models").mkdir(parents=True)
        (parent / "models" / "m").symlink_to(muse if parent.name == "a" else qwen)
    run("-m", "models/m", "--profile", "balanced", "--mtp", "--mtp-model",
        "../draft", "--profile-save", "relative", cwd=root / "a")
    saved = Path(json.loads((prefs / "relative.json").read_text())["assistant"])
    # Foundation and Python may spell the same macOS temp directory with
    # /var or /private/var. Compare the referenced directory.
    assert saved.is_absolute() and saved.samefile(assistant)
    run("-m", "./models/m", "--profile", "quality", "--profile-default", cwd=root / "a")
    assert preview(muse)["profile"] == "quality"
    alias = root / "a" / "models" / "m"
    alias_preview = preview(alias)
    assert alias_preview["profile"] == "quality"
    assert Path(alias_preview["model"]).name == "m"
    assert Path(alias_preview["model"]).parent.name == "models"
    other = json.loads(run("-m", "./models/m", "--profile-show", cwd=root / "b"))
    assert other["settings"]["family"] == "qwen4" and not other["managed"]
    run("-m", str(muse), "--profile", "balanced", "--profile-default")
    assert not preview(qwen, "--profile", "speed")["settings"]["mtp"]
    assert not preview(muse, "--profile", "speed")["settings"]["mtp"]
    assert not preview(fake, "--profile", "speed")["approximate"]
    assert not preview(ds, "--profile", "speed")["approximate"]  # incomplete layout
    if deepseek_config:
        (ds / "config.json").write_bytes(deepseek_config.read_bytes())
        assert not preview(ds, "--profile", "quality")["approximate"]
        plan = preview(ds, "--profile", "speed")
        assert plan["settings"]["family"] == "deepseek1214"
        if plan["approximate"]:
            assert plan["settings"]["device"] == "Apple M3 Ultra"
            assert plan["settings"]["environment"]["AFM_V41_DSPARK"] == "5"
            assert plan["settings"]["prefillStepSize"] == 8192
        else:
            assert plan["settings"]["notes"]
        run("-m", str(ds), "--profile-show", "--profile", "quality",
            extra={"AFM_V41_CED_PREFILL": "1"}, ok=False)
    run("-m", str(qwen), "--profile", "balanced", "--concurrent", "4",
        "--prefill-step-size", "1024", "--disable-prefix-caching", "--profile-save", "chat")
    original = (prefs / "chat.json").read_bytes()
    for name in ["chat", "quality", "../outside"]:
        run("-m", str(qwen), "--profile-save", name, ok=False)
    assert not (root / "outside.json").exists()
    assert (prefs / "chat.json").read_bytes() == original
    run("-m", str(muse), "--profile", "chat", "--profile-show", ok=False)
    run("-m", str(qwen), "--profile", "chat", "--profile-default")
    assert preview(muse)["profile"] == "balanced"
    settings = preview(qwen)["settings"]
    assert settings["concurrent"] == 4 and not settings["prefixCaching"]
    assert settings["prefillStepSize"] == 1024
    assert preview(qwen, "--concurrent", "2")["settings"]["concurrent"] == 2
    assert preview(qwen, "--profile", "quality")["profile"] == "quality"
    assert preview(qwen)["profile"] == "chat"
    trace = root / "existing.gputrace"
    trace.write_text("untouched")
    run("-m", str(qwen), "--profile-show", "--gpu-capture", str(trace))
    assert trace.read_text() == "untouched"
    if smoke_model:
        live = str(smoke_model.resolve(strict=True))
        run("-m", live, "--profile", "quality", "--profile-save", "local", "--prefill-step-size",
            "128", "--concurrent", "1", "--disable-prefix-caching")
        run("-m", live, "--profile", "local", "--profile-default")
        # Every launch is a fresh process. An explicit override must not change the saved preference.
        for override in [[], ["--profile", "balanced"], []]:
            result = subprocess.run(
                [binary, "mlx", "-m", live, *override, "--temperature", "0", "--max-tokens", "12",
                 "-s", "The capital of Canada is what city? Give only the name."],
                env=env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
            assert result.returncode == 0 and "Ottawa" in result.stdout, (result.stderr, result.stdout)
            if override:
                assert "prefix on" in result.stderr
            else:
                assert "prefill 128" in result.stderr and "prefix off" in result.stderr
        print("PASS live custom profile and one-launch override")
        # Exercise the saved concurrency option with a serial evaluation engine.
        isolated = {"HOME": str(root), "CFFIXED_USER_HOME": str(root)}
        suites = root / ".afm" / "evals"
        listing = run("--eval-list", extra=isolated)
        assert str(suites) in listing or str(suites.resolve()) in listing, listing
        run("--eval-init", "probe", extra=isolated)
        probe = suites / "probe.json"
        suite = json.loads(probe.read_text())
        suite["cases"][0].update(prompt="The capital of Canada is what city? Give only the name.",
                                 expectations={"contains": ["Ottawa"]})
        suite["defaults"]["maxTokens"] = 32
        probe.write_text(json.dumps(suite))
        args = ["-m", live, "--bench", "--eval-suite", "probe", "--no-open"]
        run(*args, "--concurrent", "2", ok=False, extra=isolated)
        run(*args, extra=isolated)
        reports = list(suites.rglob("run.json"))
        assert len(reports) == 1, reports
        replay = shlex.split(json.loads(reports[0].read_text())["reproducibilityCommand"])
        assert replay[replay.index("--profile") + 1] == "local"
        print("PASS serial evaluation and saved profile replay")
    print("PASS", settings["device"], "DeepSeek bounded prefill", plan["approximate"] if deepseek_config else "no real checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--deepseek-config", type=Path, help="Official 1214 config.json to verify hardware selection")
    parser.add_argument("--smoke-model", type=Path, help="Optional local small text model for three live launches")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        verify(args.binary.resolve(), Path(tmp), args.deepseek_config, args.smoke_model)
