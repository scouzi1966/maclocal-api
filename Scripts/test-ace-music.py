#!/usr/bin/env python3
"""Smoke-test native ACE Music with installed weights and a local AFM binary."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave


SAMPLE_RATE = 48_000
STEREO_CHANNELS = 2
RENDER_SECONDS = 2
RENDER_TIMEOUT = 300


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path(__file__).resolve().parents[1] / ".build/release/afm",
    )
    parser.add_argument(
        "--models",
        type=Path,
        required=True,
        help="ACE Music V1 Flash directory with native MLX weights",
    )
    args = parser.parse_args()
    if not args.models.is_dir():
        parser.error("Pass the installed ACE Music V1 Flash model directory")
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    for key in ("AFM_ACE_MUSIC_PORT", "AFM_ACE_MUSIC_MODELS"):
        env.pop(key, None)

    def run(*arguments, check=True):
        return subprocess.run(
            [str(args.binary.resolve()), *arguments],
            check=check,
            env=env,
            capture_output=True,
            text=True,
            timeout=RENDER_TIMEOUT,
        )

    card = json.loads(run("--help-json").stdout)
    if "/v1/audio/music" not in card.get("optional_api_endpoints", []):
        raise RuntimeError("Missing opt-in music endpoint in AFM help")
    for mode in ("music", "radio"):
        if "--ace-models" not in run(mode, "--help").stdout:
            raise RuntimeError(f"Missing native model option in {mode} help")
    print("PASS music and radio help", flush=True)

    with tempfile.TemporaryDirectory() as root:
        output = Path(root) / "test.wav"
        command = [
            "music",
            "--ace-models",
            str(args.models.resolve()),
            "-s",
            "Solo jazz piano",
            "--seed",
            "7",
            "--duration",
            str(RENDER_SECONDS),
            "-o",
            str(output),
        ]
        run(*command)
        with wave.open(str(output), "rb") as audio:
            if (
                audio.getnchannels() != STEREO_CHANNELS
                or audio.getframerate() != SAMPLE_RATE
            ):
                raise RuntimeError("Expected 48 kHz stereo output")
            frames = audio.getnframes()
            if frames != RENDER_SECONDS * SAMPLE_RATE:
                raise RuntimeError(f"Unexpected WAV duration ({frames} frames)")
            samples = audio.readframes(frames)
            expected = frames * STEREO_CHANNELS * audio.getsampwidth()
            if len(samples) != expected or not any(samples):
                raise RuntimeError("Incomplete or silent audio")
        print("PASS native ACE Music WAV", frames, "frames", flush=True)
        original = output.read_bytes()
        if (
            run(*command, check=False).returncode == 0
            or output.read_bytes() != original
        ):
            raise RuntimeError("Existing recording was not preserved")
        print("PASS existing file protection")


if __name__ == "__main__":
    main()
