"""Collect or audit the offline V2 ARC fitting stage."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoTokenizer

from data import digest
from run import write


LAYERS = (24, 48)
VARIANTS = ("bf16", "loop", "rtn", "gptq")
REPEATS = 2


def _write(path, value):
    """Create a JSON file exclusively, with stable and finite JSON values."""
    write(path, value)


def _fingerprint():
    files = (
        "v2_fit.py",
        "v2_protocol.md",
        "v2_study.py",
        "v2_gptq.py",
        "v2_runtime.py",
        "v2_calibrate.py",
        "data.py",
        "arc_data.py",
        "arc2_data.py",
        "arc2_study.py",
        "arc_study.py",
        "arc2_policy.py",
        "arc2_selection.py",
        "arc2_replay.py",
        "arc2_checks.py",
        "results/arc2/fit/decision.json",
        "arc_policy.py",
        "arc.sha256",
        "data/arc.json",
        "data/arc2_audit.json",
        "data/extended.json",
        "data/manifest.json",
        "sources.sha256",
        "v2.sha256",
        "arc2_protocol.md",
        "engine.py",
        "checks.py",
        "quant.py",
        "run.py",
        "pyproject.toml",
        "uv.lock",
    )
    return {name: digest(name) for name in files}


def _validate_dir(path, mode):
    if not path.is_dir():
        raise ValueError("DIR must already exist and be a directory")
    if mode == "collect" and any(path.iterdir()):
        raise ValueError("collect requires an empty DIR")


def _problems(tok, arc_data, arc2_data):
    meta, records = arc_data.build(tok)
    frozen = json.loads(arc_data.MANIFEST.read_text())
    if meta != frozen:
        raise ValueError("Verified ARC manifest differs from data/arc.json")
    dev = {row["id"]: row for row in records if row["split"] == "dev"}
    if len(dev) != 150:
        raise ValueError("Expected 150 development ARC records")
    fit, val = arc2_data.load("fit"), arc2_data.load("val")
    if len(fit) != 1800 or len(val) != 600:
        raise ValueError("Expected 1800 fit and 600 validation ARC rows")
    return dev, fit, val


def _arm_dir(root, layers, variant):
    path = root / f"{layers}-{variant}"
    path.mkdir()
    return path


def _collect_arm(
    root,
    layers,
    variant,
    v2_runtime,
    v2_calibrate,
    arc_study,
    tok,
    tokens,
    samples,
    dev,
    fit,
    val,
    preflight,
):
    out = _arm_dir(root, layers, variant)
    source = None
    if variant != "bf16":
        source = preflight.get(f"{layers}-bf16", {}).get("transfer")
        if source is None:
            decision = {
                "go": False,
                "reason": "same-size BF16 transfer unavailable",
                "transfer": None,
            }
            _write(out / "decision.json", decision)
            _write(out / "runtime.json", {"skipped": True, "reason": decision["reason"]})
            (out / f"{variant}-traces.jsonl").write_text("")
            (out / f"{variant}-times.jsonl").write_text("")
            return decision, {"skipped": True}

    setup_start = monotonic()
    trace_s = 0.0
    warmup_s = 0.0
    times_s = 0.0
    with v2_runtime.resident(layers, variant, tok, samples) as (model, info):
        setup_s = monotonic() - setup_start
        expected = json.loads(
            (Path("results/v2/preflight-01") / f"{layers}-{variant}" / "weights.json").read_text()
        )
        weights = info.get("weights") if isinstance(info, dict) else None
        if not isinstance(weights, dict):
            raise ValueError("Resident preflight did not report weight identities")
        if weights != expected:
            raise ValueError("Resident weights differ from preflight")

        def trace(name, problems):
            nonlocal trace_s
            started = monotonic()
            result = arc_study.trace_panel(out, {variant: model}, tok, tokens, problems, name)
            trace_s += monotonic() - started
            return v2_runtime.trace_map(list(result.values()), problems, variant)

        def measure(name, problems, plans, traces, repeats):
            nonlocal warmup_s, times_s
            started = monotonic()
            v2_runtime.warm(model, tok, tokens, variant, plans)
            warmup_s += monotonic() - started
            started = monotonic()
            rows, _metrics = arc_study.measure(
                out,
                {variant: model},
                tok,
                tokens,
                problems,
                plans,
                traces,
                name,
                repeats,
            )
            times_s += monotonic() - started
            v2_runtime.replay_times(rows, problems, plans, traces, name, repeats)
            return rows

        decision = v2_calibrate.run_arm(out, layers, variant, source, dev, fit, val, trace, measure)
        runtime = dict(
            info=info,
            setup_s=setup_s,
            trace_s=trace_s,
            warmup_s=warmup_s,
            times_s=times_s,
            weights=weights,
        )
        _write(out / "decision.json", decision)
        _write(out / "runtime.json", runtime)
        return decision, runtime


@torch.inference_mode()
def collect(root):
    import arc_data
    import arc2_data
    import arc_study
    import v2_calibrate
    import v2_runtime

    tok, tokens, samples = v2_runtime.resources()
    dev, fit, val = _problems(tok, arc_data, arc2_data)
    hashes = _fingerprint()
    _write(root / "inputs.json", {"hashes": hashes})
    decisions, runtime = {}, {}
    for layers in LAYERS:
        for variant in VARIANTS:
            print(f"Collecting {layers}-{variant}", flush=True)
            key = f"{layers}-{variant}"
            decision, details = _collect_arm(
                root,
                layers,
                variant,
                v2_runtime,
                v2_calibrate,
                arc_study,
                tok,
                tokens,
                samples,
                dev,
                fit,
                val,
                decisions,
            )
            decisions[key] = decision
            runtime[key] = details
    expected = {f"{n}-{v}" for n in LAYERS for v in VARIANTS}
    if set(decisions) != expected:
        raise ValueError("Incomplete arm decision coverage")
    if hashes != _fingerprint():
        raise ValueError("Inputs changed during collection")
    _write(root / "decisions.json", decisions)
    return decisions


def audit(root):
    import arc_data
    import arc2_data
    import v2_calibrate
    import v2_runtime

    manifest = json.loads((root / "inputs.json").read_text())
    if manifest != {"hashes": _fingerprint()}:
        raise ValueError("Input fingerprint differs from collection")
    saved = json.loads((root / "decisions.json").read_text())
    expected = {f"{n}-{v}" for n in LAYERS for v in VARIANTS}
    if set(saved) != expected:
        raise ValueError("Incomplete saved decision coverage")
    tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    dev, fit, val = _problems(tok, arc_data, arc2_data)
    for layers in LAYERS:
        for variant in VARIANTS:
            key = f"{layers}-{variant}"
            folder = root / key
            runtime = json.loads((folder / "runtime.json").read_text())
            arm_decision = json.loads((folder / "decision.json").read_text())
            if arm_decision != saved[key]:
                raise ValueError(f"Aggregate decision differs from arm receipt: {key}")
            if runtime.get("skipped"):
                source = None if variant == "bf16" else saved[f"{layers}-bf16"].get("transfer")
                reason = "same-size BF16 transfer unavailable"
                if (
                    variant == "bf16"
                    or source is not None
                    or arm_decision != {"go": False, "reason": reason, "transfer": None}
                    or runtime != {"skipped": True, "reason": reason}
                    or (folder / f"{variant}-traces.jsonl").read_text() != ""
                    or (folder / f"{variant}-times.jsonl").read_text() != ""
                ):
                    raise ValueError(f"Inconsistent skipped arm: {key}")
                continue
            if runtime.get("weights") != runtime.get("info", {}).get("weights"):
                raise ValueError("Runtime weight receipt differs from resident preflight")
            expected_weights = json.loads(
                (
                    Path("results/v2/preflight-01") / f"{layers}-{variant}" / "weights.json"
                ).read_text()
            )
            if runtime.get("weights") != expected_weights:
                raise ValueError(f"Resident weights differ from preflight: {key}")

            def trace(name, problems):
                rows = _jsonl(folder / f"{name}-traces.jsonl")
                return v2_runtime.trace_map(rows, problems, variant)

            def measure(name, problems, plans, traces, repeats):
                rows = _jsonl(folder / f"{name}-times.jsonl")
                v2_runtime.replay_times(rows, problems, plans, traces, name, repeats)
                return rows

            replayed = v2_calibrate.run_arm(
                folder,
                layers,
                variant,
                None if variant == "bf16" else saved.get(f"{layers}-bf16", {}).get("transfer"),
                dev,
                fit,
                val,
                trace,
                measure,
            )
            if replayed != saved[key]:
                raise ValueError(f"Decision replay mismatch: {key}")
    return saved


def _jsonl(path):
    rows = []
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                raise ValueError(f"Blank JSONL row in {path}")
            rows.append(json.loads(line))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("collect", "audit"))
    parser.add_argument("DIR", type=Path)
    args = parser.parse_args(argv)
    _validate_dir(args.DIR, args.mode)
    if args.mode == "collect":
        collect(args.DIR)
    else:
        audit(args.DIR)


if __name__ == "__main__":
    main()
