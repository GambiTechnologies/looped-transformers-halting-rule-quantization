"""CPU-only validation of the committed panel and host-collected V2 receipts."""

from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re

import pytest
import torch

import v2_study
from v2_gptq import gptq_codes

ROOT = Path(__file__).resolve().parents[1]
DEBUG_IDS = {
    "Mercury_7008435",
    "Mercury_SC_415396",
    "Mercury_182420",
    "Mercury_7027318",
    "Mercury_SC_401599",
    "Mercury_SC_407391",
    "Mercury_7182980",
    "MDSA_2011_8_43",
    "Mercury_185255",
    "Mercury_7042805",
    "MCAS_2002_8_15",
    "Mercury_7112753",
}


def read(path):
    return json.loads((ROOT / path).read_text())


@pytest.mark.parametrize("defect", [None, "count", "duplicate", "blank", "non-dict"])
def test_debug_rows_validation(tmp_path, monkeypatch, defect):
    rows = [dict(id=str(i), prompt=f"prompt {i}", label=i) for i in range(12)]
    if defect == "count":
        rows.pop()
    elif defect == "duplicate":
        rows[-1]["id"] = rows[0]["id"]
    elif defect == "blank":
        rows[-1]["prompt"] = ""
    elif defect == "non-dict":
        rows[-1] = "invalid"
    raw = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    path = tmp_path / "debug.jsonl"
    path.write_bytes(raw)
    monkeypatch.setattr(v2_study, "DEBUG_SHA256", sha256(raw).hexdigest())
    if defect:
        with pytest.raises(ValueError):
            v2_study.debug_rows(path)
    else:
        assert v2_study.debug_rows(path) == [dict(id=r["id"], prompt=r["prompt"]) for r in rows]


def test_gptq_codes_rejects_invalid_inputs():
    weight = torch.ones((1, 128))
    gram = torch.eye(128)
    with pytest.raises(ValueError, match="floating point"):
        gptq_codes(weight.to(torch.int32), gram)
    with pytest.raises(ValueError, match="FP32"):
        gptq_codes(weight, gram.double())
    with pytest.raises(ValueError, match="same device"):
        gptq_codes(weight, torch.empty((128, 128), device="meta"))
    with pytest.raises(ValueError, match="positive definite"):
        gptq_codes(weight, -gram)


def test_v2_panel_manifest():
    panel = read("data/v2_panel.json")
    items = panel["items"]
    ids = [item["id"] for item in items]
    old = read("data/transfer_panel.json")["manifest"]["items"]
    assert len(ids) == len(set(ids)) == 900
    assert all(re.fullmatch(r"train-\d+", ident) for ident in ids)
    assert set(ids).isdisjoint(item["id"] for item in old)
    assert sum(item["nested"] is True for item in items) == 400
    assert all(type(item["nested"]) is bool for item in items)
    assert items == sorted(items, key=lambda item: (item["tokens"], item["id"]))
    for i, item in enumerate(items):
        assert item["block"] == f"v2-{i // 10}"
        assert set(item) == {"id", "nested", "block", "tokens", "sha256"}


@pytest.mark.parametrize("layers,variant", product((24, 48), ("bf16", "rtn", "loop", "gptq")))
def test_v2_preflight_receipts(layers, variant):
    assert {x["id"] for x in read("data/arc.json")["items"] if x["split"] == "debug"} == DEBUG_IDS
    thresholds = (2.0, 0.0008544921875, 0.0020599365234375)
    assert tuple(v2_study.NATIVE) == thresholds
    base = Path("results/v2/preflight-01") / f"{layers}-{variant}"
    runtime, trace, weights, parity, early, timings = (
        read(base / f"{name}.json")
        for name in ("runtime", "trace", "weights", "parity", "early", "timings")
    )
    assert (runtime["layers"], runtime["variant"]) == (layers, variant)
    assert weights["bytes"] > 0
    assert weights["packed"] == (0 if variant == "bf16" else 7 * layers)
    assert (
        weights["packed_hash"] is None
        if variant == "bf16"
        else bool(re.fullmatch(r"[0-9a-f]{64}", weights["packed_hash"]))
    )
    if variant != "bf16":
        conversion = runtime["conversion"]
        assert conversion["variant"] == variant
        assert conversion["projections"] == 7 * layers
        assert conversion["activation_visits"] == conversion["oracle_count"] == 32 * 7 * layers
        assert 0 <= conversion["oracle_max_relative_l2"] < 0.02
        assert math.isfinite(conversion["oracle_max_error"]) and conversion["oracle_max_error"] >= 0
    assert len(parity) == 12 and {row["id"] for row in parity} == DEBUG_IDS
    for row in parity:
        assert 0 <= row["max_error"] <= 0.001
        assert 1 <= len(row["greedy"]) <= 3
        assert all(row["checked"].get(f"fixed_{d}", 0) >= 1 for d in range(1, 5))
    assert len(early) == 2 and {row["depth"] for row in early} == {2, 3}
    for row in early:
        assert row["variant"] == variant and row["calls"] == layers * row["depth"]
        assert 0 <= row["error"] <= 0.001
    assert set(trace) == DEBUG_IDS
    for ident, row in trace.items():
        assert row["id"] == ident and row["variant"] == variant
        assert all(len(row[key]) == 4 for key in ("native", "choices", "top"))
        assert all(math.isfinite(x) for x in row["native"])
    expected = set(product(DEBUG_IDS, ("fixed3", "fixed4", "native"), range(3)))
    assert len(timings) == 108
    assert {(r["id"], r["arm"], r["repeat"]) for r in timings} == expected
    for row in timings:
        assert math.isfinite(row["ms"]) and row["ms"] > 0
        t = trace[row["id"]]
        if row["arm"] == "native":
            depth = next(
                (i + 1 for i, threshold in enumerate(thresholds) if t["native"][i] >= threshold),
                4,
            )
        else:
            depth = {"fixed3": 3, "fixed4": 4}[row["arm"]]
        assert (row["depth"], row["choice"], row["top"]) == (
            depth,
            t["choices"][depth - 1],
            t["top"][depth - 1],
        )
