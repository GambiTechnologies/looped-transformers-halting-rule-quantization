"""Compact CPU tests for the planned energy4_inference public API."""

import copy
import json
import math
from pathlib import Path

import pytest

import arc_policy
import energy4_inference as mod

DESIGN_PATH = Path(__file__).resolve().parent.parent / "results/arc2/fit/design.json"
IDS = [f"dbg-{i:02d}" for i in range(12)]
REAL_MODES = {"off1", "off2", "hz5", "hz10"}
CONTROL_ARMS = ("idle-before", "soak", "idle-after")


def _design():
    return json.loads(DESIGN_PATH.read_text())


def _traces():
    """Minimal label-free trace fixtures covering bf16 and loop for 12 sorted ids."""
    traces = {}
    for i, item_id in enumerate(IDS):
        # Spread native scores so transfer/refit/bf16_native hit depths 1..4 across the 12 items.
        scores = [
            2.5 if i % 4 == 0 else 0.1,
            0.001 if i % 4 == 1 else 0.00001,
            0.006 if i % 4 == 2 else 0.001,
            0.9,
        ]
        for v in ("bf16", "loop"):
            prefix = "B" if v == "bf16" else "L"
            traces[v, item_id] = {
                "variant": v,
                "native": list(scores),
                "choices": ["A", "B", "C", "D"],
                "top": [f"{prefix}{i}_{d}" for d in range(1, 5)],
            }
    return traces


def _row(arm, traces, policies, passes=2, mode="hz5", block=0):
    obs = []
    plan = policies[arm]
    variant = plan[0]
    for p in range(passes):
        for i, item_id in enumerate(IDS):
            depth, choice, top = arc_policy.replay(traces[variant, item_id], plan)
            obs.append([item_id, depth, choice, top, 10.0 + p + 0.1 * i])
    return {
        "task": {"arm": arm, "mode": mode, "block": block},
        "obs": obs,
        "count": len(obs),
        "lead_s": 0.25,
    }


def test_plans_maps_design_keys_and_matching_thresholds():
    design = _design()
    got = mod.plans(design)
    assert set(got) == {"A", "B", "F", "T", "H"}
    assert got["A"] == design["controls"]["bf16_full"]
    assert got["B"] == design["controls"]["d4"]
    assert got["F"] == design["controls"]["bf16_native"]
    assert got["T"] == design["primary"]["transfer"]
    assert got["H"] == design["primary"]["refit"]
    assert got["A"][0] == "bf16" and got["A"][1:] == ["fixed", 4]
    assert got["B"][0] == "loop" and got["B"][1:] == ["fixed", 4]
    assert got["F"][0] == "bf16" and got["T"][0] == "loop" and got["H"][0] == "loop"
    assert got["F"][1] == got["T"][1] == got["H"][1] == "native"
    assert got["F"][2] == got["T"][2]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["controls"]["bf16_native"][2].__setitem__(0, 9.9),
        lambda d: d["controls"]["bf16_full"].__setitem__(0, "loop"),
        lambda d: d["controls"]["d4"].__setitem__(2, 3),
        lambda d: d["primary"]["transfer"].__setitem__(0, "bf16"),
        lambda d: d["primary"]["refit"].__setitem__(1, "fixed"),
    ],
)
def test_plans_rejects_invalid_design(mutator):
    design = copy.deepcopy(_design())
    mutator(design)
    with pytest.raises(ValueError):
        mod.plans(design)


def test_tasks_layout_arms_and_modes():
    rows = mod.tasks()
    assert len(rows) == 83
    controls = [rows[0], rows[1], rows[-1]]
    assert tuple(r["arm"] for r in controls) == CONTROL_ARMS
    assert all(r["mode"] == "hz5" for r in controls)

    scheduled = rows[2:-1]
    assert len(scheduled) == 80
    assert {r["arm"] for r in scheduled}.issubset({"A", "B", "F", "T", "H"})
    modes = {r["mode"] for r in scheduled}
    assert modes.issubset(REAL_MODES)
    assert modes == REAL_MODES


@pytest.mark.parametrize("arm", ["A", "B", "F", "T", "H"])
def test_validate_stream_accepts_exact_replay_passes(arm):
    policies = mod.plans(_design())
    traces = _traces()
    row = _row(arm, traces, policies, passes=2)
    assert all("label" not in t for t in traces.values())
    mod.validate_stream(row, traces, policies, IDS)


@pytest.mark.parametrize(
    "kind",
    [
        "missing_obs",
        "empty",
        "incomplete_pass",
        "wrong_depth",
        "wrong_choice",
        "wrong_top",
        "wrong_order",
        "corrupt_count",
        "zero_ms",
        "neg_ms",
        "nan_ms",
        "inf_ms",
        "missing_trace",
    ],
)
def test_validate_stream_rejects_invalid_streams(kind):
    policies = mod.plans(_design())
    traces = _traces()
    row = _row("T", traces, policies, passes=2)
    if kind == "missing_obs":
        del row["obs"]
    elif kind == "empty":
        row["obs"] = []
        row["count"] = 0
    elif kind == "incomplete_pass":
        row["obs"] = row["obs"][:-1]
        row["count"] = len(row["obs"])
    elif kind == "wrong_depth":
        row["obs"][0][1] = 1 if row["obs"][0][1] != 1 else 4
    elif kind == "wrong_choice":
        row["obs"][0][2] = "Z"
    elif kind == "wrong_top":
        row["obs"][0][3] = "BAD"
    elif kind == "wrong_order":
        row["obs"][0], row["obs"][1] = row["obs"][1], row["obs"][0]
    elif kind == "corrupt_count":
        row["count"] += 1
    elif kind == "zero_ms":
        row["obs"][0][4] = 0.0
    elif kind == "neg_ms":
        row["obs"][0][4] = -1.5
    elif kind == "nan_ms":
        row["obs"][0][4] = math.nan
    elif kind == "inf_ms":
        row["obs"][0][4] = math.inf
    elif kind == "missing_trace":
        del traces["loop", IDS[0]]

    with pytest.raises(ValueError):
        mod.validate_stream(row, traces, policies, IDS)
