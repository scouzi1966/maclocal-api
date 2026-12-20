#!/usr/bin/env python3
"""Fail closed on missing/mismatched paired Context evidence or throughput loss.

Uses every raw trial, never the independently selected CSV phase peaks.
This is a performance/exact-output gate, not a semantic quality qualification.
"""
import argparse
import hashlib
import json
import math
import re
from decimal import Decimal
from pathlib import Path
from statistics import mean

DEFAULT_TOLERANCE_PERCENT = 3.0
NIGHTLY_TOLERANCE_PERCENT = 10.0
FULL_PERCENT = 100
FULL_FRACTION = 1
METRICS = ("prompt_tps_e2e", "generation_tps")
HASH_CHUNK_BYTES = 1024 * 1024


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify_runtime_provenance(directory, metadata, server):
    proof_paths = [directory / f"provenance-{stage}.json" for stage in ("before", "after")]
    keys = ("pinned_binary", "runtime_manifest")
    if not any(key in metadata for key in keys) and not any(path.exists() for path in proof_paths):
        return "legacy-unverified"
    pinned = metadata.get("pinned_binary")
    manifest = metadata.get("runtime_manifest")
    if (not isinstance(pinned, str) or not pinned or not Path(pinned).is_absolute()
            or server[0] != pinned or not isinstance(manifest, dict) or not manifest):
        raise ValueError("Incomplete or mismatched pinned runtime provenance")
    for name, digest in manifest.items():
        if (not isinstance(name, str) or not name or Path(name).is_absolute()
                or ".." in Path(name).parts or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("Invalid pinned runtime manifest")
    binary_digest = metadata.get("binary_sha256")
    if manifest.get(Path(pinned).name) != binary_digest:
        raise ValueError("Pinned executable disagrees with recorded binary hash")
    for path in proof_paths:
        proof = json.loads(path.read_text())
        if (not isinstance(proof, dict) or proof.get("binary_sha256") != binary_digest
                or proof.get("runtime_manifest") != manifest):
            raise ValueError("Pinned runtime before/after proof disagrees with metadata")
    # Archives may be relocated. Prefer their retained layout; otherwise verify
    # the original pinned path. Never substitute the mutable source executable.
    roots = (directory / "runtime", directory.parent / "runtime", Path(pinned).parent)
    root = next((candidate for candidate in roots if candidate.is_dir()), None)
    if root is None:
        raise ValueError("Pinned runtime payload is unavailable for verification")
    observed = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(HASH_CHUNK_BYTES), b""):
                digest.update(chunk)
        observed[str(path.relative_to(root))] = digest.hexdigest()
    if observed != manifest:
        raise ValueError("Retained pinned executable or resource bytes changed")
    return "pinned-runtime-sha256-verified"


def load_run(directory):
    metadata = json.loads((directory / "metadata.json").read_text())
    if json.loads((directory / "result.json").read_text())["status"] != "completed":
        raise ValueError("Run did not complete")
    command = json.loads((directory / "executed-test-command.json").read_text())
    metadata["benchmark_arguments"] = command[3:]
    server = json.loads((directory / "server-command.json").read_text())
    if not isinstance(server, list) or len(server) < 2 or not all(isinstance(x, str) for x in server):
        raise ValueError("Missing server startup arguments")
    metadata["runtime_provenance"] = verify_runtime_provenance(directory, metadata, server)
    metadata["server_arguments"] = server[1:]  # Binary identity is tracked separately.
    trials = records(directory / "raw-trial-results.jsonl")
    transcripts = records(directory / "paired-transcripts.jsonl")
    usage = records(directory / "stream-usage.jsonl")
    if not trials or len(trials) != len(transcripts) or len(trials) != len(usage):
        raise ValueError("Missing trials or transcript count mismatch")
    expected = metadata["experiment"]["trials_per_context"]
    if expected < 2:
        raise ValueError("At least two trials per context required")
    contexts = command[command.index("--contexts") + 1].split(",")
    observed = {float(row["context_size"].removesuffix("k")) for row in trials}
    if observed != {float(value) for value in contexts}:
        raise ValueError("Missing or unexpected contexts")
    for trial, transcript, response in zip(trials, transcripts, usage):
        if hashlib.sha256(transcript["prompt"].encode()).hexdigest() != transcript["prompt_sha256"]:
            raise ValueError("Prompt digest mismatch")
        if trial["generated_text"] != transcript["generated_text"]:
            raise ValueError("Trial and transcript output mismatch")
        if response["prompt_sha256"] != transcript["prompt_sha256"]:
            raise ValueError("Usage belongs to a different prompt")
        if response["usage"]["prompt_tokens_details"]["cached_tokens"] != 0:
            raise ValueError("Cold comparison contains cached prompt tokens")
        if response["usage"]["prompt_tokens"] != trial["prompt_tokens"]:
            raise ValueError("Prompt accounting mismatch")
        if trial["generation_tokens"] != int(command[command.index("--max-tokens") + 1]):
            raise ValueError("Incomplete generation")
        for metric in METRICS:
            if not math.isfinite(trial[metric]) or trial[metric] <= 0:
                raise ValueError("Invalid throughput")
    for context in {row["context_size"] for row in trials}:
        if sum(row["context_size"] == context for row in trials) != expected:
            raise ValueError("Incomplete context trial count")
    return metadata, trials, transcripts


def compare(baseline, candidate, tolerance):
    if not math.isfinite(tolerance) or not 0 <= tolerance <= FULL_PERCENT:
        raise ValueError("Invalid tolerance")
    old_meta, old, old_text = load_run(baseline)
    new_meta, new, new_text = load_run(candidate)
    for metadata in (old_meta, new_meta):
        for key in ("config_sha256", "binary_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", metadata.get(key, "")):
                raise ValueError("Missing or invalid identity digest: " + key)
        if not metadata.get("server_arguments"):
            raise ValueError("Missing server startup arguments")
        if not isinstance(metadata.get("tuning_overrides"), dict):
            raise ValueError("Missing explicit tuning provenance; legacy evidence needs verification")
        revision = metadata.get("community_revision", "")
        manifest = metadata.get("checkpoint_manifest_sha256", "")
        if not (re.fullmatch(r"[0-9a-f]{40}", revision)
                or re.fullmatch(r"[0-9a-f]{64}", manifest)):
            raise ValueError("Missing checkpoint revision or manifest; config alone does not identify weights")
        for key in ("trials_per_context", "in_process_warm_context_pass", "warm_marker_epoch"):
            if key not in metadata["experiment"]:
                raise ValueError("Missing explicit workload schedule: " + key)
        if metadata.get("diagnostic_only") or metadata["experiment"].get("diagnostic_only"):
            raise ValueError("Diagnostic runs cannot qualify clean performance")
        if any(value is not None for value in metadata.get("tuning_overrides", {}).values()):
            raise ValueError("Tuning overrides cannot qualify a transparent release configuration")
    if old_meta.get("server_arguments") != new_meta.get("server_arguments"):
        raise ValueError("Server startup configuration differs")
    if old_meta["checkpoint"] != new_meta["checkpoint"]:
        raise ValueError("Checkpoint paths differ")
    if old_meta.get("config_sha256") != new_meta.get("config_sha256"):
        raise ValueError("Checkpoint configuration digests differ")
    if old_meta.get("community_revision") != new_meta.get("community_revision"):
        raise ValueError("Checkpoint revisions differ")
    if old_meta.get("checkpoint_manifest_sha256") != new_meta.get("checkpoint_manifest_sha256"):
        raise ValueError("Checkpoint manifests differ")
    if old_meta.get("benchmark_arguments") != new_meta.get("benchmark_arguments"):
        raise ValueError("Client workload or sampling arguments differ")
    for key in ("trials_per_context", "in_process_warm_context_pass", "warm_marker_epoch"):
        if old_meta["experiment"].get(key) != new_meta["experiment"].get(key):
            raise ValueError("Workload schedule differs: " + key)
    def workload(rows, texts):
        return [(r["context_size"], r["prompt_tokens"], r["generation_tokens"], t["prompt_sha256"])
                for r, t in zip(rows, texts)]
    if workload(old, old_text) != workload(new, new_text):
        raise ValueError("Prompts, tokens, trial order or context grid differ")
    # Use the recorded decimal rates for inclusive limits (e.g. 13 to 11.7 is exactly 10%).
    min_fraction = FULL_FRACTION - Decimal(str(tolerance)) / FULL_PERCENT
    cells = []
    for context in dict.fromkeys(row["context_size"] for row in old):
        for metric in METRICS:
            before = [r[metric] for r in old if r["context_size"] == context]
            after = [r[metric] for r in new if r["context_size"] == context]
            baseline_mean = mean(Decimal(str(rate)) for rate in before)
            candidate_mean = mean(Decimal(str(rate)) for rate in after)
            delta = FULL_PERCENT * (candidate_mean / baseline_mean - FULL_FRACTION)
            cells.append(dict(context=context, metric=metric, baseline_mean=float(baseline_mean),
                              candidate_mean=float(candidate_mean), delta_percent=float(delta),
                              baseline_peak=max(before), candidate_peak=max(after),
                              passed=candidate_mean >= baseline_mean * min_fraction))
    exact = all(a["generated_text"] == b["generated_text"] for a, b in zip(old, new))
    performance = all(cell["passed"] for cell in cells)
    return dict(passed=performance and exact, performance_passed=performance,
                exact_outputs=exact, semantic_quality_qualified=False,
                tolerance_percent=tolerance, cells=cells,
                baseline_binary_sha256=old_meta["binary_sha256"],
                candidate_binary_sha256=new_meta["binary_sha256"],
                baseline_runtime_provenance=old_meta.get("runtime_provenance", "legacy-unverified"),
                candidate_runtime_provenance=new_meta.get("runtime_provenance", "legacy-unverified"),
                note="Failing output equivalence needs separate quality review; never a release approval.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--nightly", dest="tolerance_percent", action="store_const",
                        const=NIGHTLY_TOLERANCE_PERCENT, help="Allow up to 10%% loss per nightly metric")
    policy.add_argument("--tolerance-percent", type=float, help="Override the default 3%% limit")
    parser.set_defaults(tolerance_percent=DEFAULT_TOLERANCE_PERCENT)
    args = parser.parse_args()
    try:
        result = compare(args.baseline, args.candidate, args.tolerance_percent)
    except (ValueError, KeyError, OSError, TypeError) as error:
        result = dict(passed=False, error=str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
