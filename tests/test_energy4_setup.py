"""Compact offline tests for energy4_inference.verify_setup."""

import copy
import json
from pathlib import Path

import pytest

import energy4_inference as mod

FIXTURE = Path(__file__).resolve().parent.parent / "results/energy3/B"


def _setup_fixture():
    report = {
        stem: json.loads((FIXTURE / f"{stem}.json").read_text())
        for stem in (
            "device",
            "weights",
            "kernels",
            "oracle",
            "early",
            "parity-bf16",
            "parity-loop",
        )
    }
    report["device"]["gpu"] = "NVIDIA A100"
    report["traces"] = [
        json.loads(line)
        for line in (FIXTURE / "debug-traces.jsonl").read_text().splitlines()
        if line.strip()
    ]
    data = {"debug": {row["id"]: {"id": row["id"]} for row in report["parity-bf16"]}}
    report["inputs"] = mod.fingerprint(data)
    return report, data


def test_verify_setup_passes_with_historical_fixture():
    report, data = _setup_fixture()
    traces = mod.verify_setup(report, data)
    assert len(traces) == 24
    assert all(key[1] in data["debug"] for key in traces)


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda r, _d: r.__setitem__("inputs", "0" * 64), "Validation inputs changed"),
        (
            lambda r, _d: r["weights"]["loop"].__setitem__("packed_hash", "0" * 64),
            "Packing, residency or runtime drift",
        ),
        (
            lambda r, _d: r["device"].__setitem__("gpu", "NVIDIA GeForce RTX 3070"),
            "Packing, residency or runtime drift",
        ),
        (
            lambda r, _d: r["kernels"][0].__setitem__("relative_l2", 0.05),
            "Kernel oracle",
        ),
        (
            lambda r, _d: r["oracle"].pop(next(iter(r["oracle"]))),
            "Real activation oracle",
        ),
        (
            lambda r, _d: r["early"][0].__setitem__("error", 0.01),
            "Early parity",
        ),
        (
            lambda r, _d: r["parity-loop"][0].__setitem__("max_error", 0.01),
            "Reference parity",
        ),
        (
            lambda r, _d: r["parity-bf16"].pop(),
            "Parity coverage",
        ),
        (
            lambda r, _d: r["traces"].pop(),
            "Incomplete trace panel",
        ),
    ],
)
def test_verify_setup_rejects_drift(mutator, message):
    report, data = _setup_fixture()
    report = copy.deepcopy(report)
    mutator(report, data)
    with pytest.raises(ValueError, match=message):
        mod.verify_setup(report, data)
