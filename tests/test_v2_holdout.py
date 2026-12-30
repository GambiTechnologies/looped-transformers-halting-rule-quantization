"""CPU-only acceptance tests for the frozen V2 holdout design."""

import copy
import json
from pathlib import Path

import pytest


def test_view_id_boundaries():
    import v2_design

    assert v2_design.view_id("q", 0, 0) == "q"
    assert v2_design.view_id("q", 0, 3) == "q/0/3"
    assert v2_design.view_id("q", 3, 0) == "q/3/0"
    assert v2_design.view_id("q", 3, 3) == "q/3/3"
    for c, s in [(-1, 0), (0, 4), (4, 4), (1.5, 0), (0, "1")]:
        with pytest.raises(ValueError):
            v2_design.view_id("q", c, s)


def test_arm_plan_controls_and_mixture():
    import v2_calibrate
    import v2_design

    manifest = json.loads(Path("data/v2_panel.json").read_text())
    items = manifest["items"]
    assert len(items) == 900
    assert all({"id", "tokens", "nested", "sha256", "block"} <= set(i) for i in items)
    ids = [i["id"] for i in items]
    mix = {"low": 2, "high": 3, "fraction": 0.25}
    decision = {
        "transfer": [1, 0.4, 0.8],
        "refit": [1, 0.5, 0.9],
        "controls": {"fixed": 2, "mix": mix},
    }
    arm = v2_design.arm_plan("24-rtn", decision, ids)
    assert arm == {
        "plans": {
            "full": ["rtn", "fixed", 4],
            "transfer": ["rtn", "native", decision["transfer"]],
            "fixed": ["rtn", "fixed", 2],
            "refit": ["rtn", "native", decision["refit"]],
        },
        "mix": v2_calibrate.mixture(ids, mix),
    }
    decision["refit"] = None
    decision["controls"]["mix"] = None
    arm = v2_design.arm_plan("24-rtn", decision, ids)
    assert "refit" not in arm["plans"] and arm["mix"] == {}
    decision["transfer"] = None
    decision["controls"] = None
    assert v2_design.arm_plan("24-rtn", decision, ids) == {
        "plans": {"full": ["rtn", "fixed", 4]},
        "mix": {},
    }


def test_requests_match_arc_schedule():
    import arc_study
    import v2_design

    items = [{"id": f"q{i}", "block": i // 3} for i in range(7)]
    arm = {
        "plans": {"full": ["rtn", "fixed", 4], "transfer": ["rtn", "native", [1, 0.5, 0.8]]},
        "mix": {i["id"]: 2 + n % 2 for n, i in enumerate(items)},
    }
    expected = list(
        arc_study.schedule(
            {i["id"]: i for i in items}, ["full", "transfer", "mix"], 3, "v2-held-24-rtn"
        )
    )
    for rep in range(3):
        got = list(v2_design.requests("24-rtn", arm, items, rep))
        assert [(i, name) for i, name, _ in got] == [
            (i, name) for r, i, name in expected if r == rep
        ]
        for ident, name, plan in got:
            assert plan == (
                ["rtn", "fixed", arm["mix"][ident]] if name == "mix" else arm["plans"][name]
            )
    arm["mix"] = {}
    assert all(name != "mix" for _, name, _ in v2_design.requests("24-rtn", arm, items, 0))


def test_sessions_rotate_sorted_available_keys():
    import v2_design

    keys = ["48-rtn", "24-rtn", "48-bf16", "24-bf16", "48-loop"]
    ordered = sorted(keys)
    assert v2_design.sessions(keys) == [
        ordered,
        ordered[3:] + ordered[:3],
        ordered[1:] + ordered[:1],
    ]
    assert v2_design.sessions([]) == [[], [], []]


def test_check_times_schedule_replay_and_invalid_rows():
    import arc_policy
    import v2_design
    import v2_holdout

    key = "24-rtn"
    items = [{"id": f"q{i}", "block": i // 2} for i in range(4)]
    arm = {
        "plans": {"full": ["rtn", "fixed", 4], "transfer": ["rtn", "native", [1, 0.5, 0.8]]},
        "mix": {i["id"]: 2 for i in items},
    }
    traces = {
        ("rtn", i["id"]): {
            "id": i["id"],
            "variant": "rtn",
            "native": [0, 0.6, 0.9, 1],
            "choices": [0, 1, 2, 3],
            "top": [10, 11, 12, 13],
            "options": [],
            "margin": [],
            "kl": [],
        }
        for i in items
    }
    rep = 1
    rows = []
    for ident, name, plan in v2_design.requests(key, arm, items, rep):
        depth, choice, top = arc_policy.replay(traces["rtn", ident], plan)
        rows.append(
            dict(repeat=rep, id=ident, arm=name, depth=depth, choice=choice, top=top, ms=1.25)
        )
    v2_holdout.check_times(rows, key, arm, items, rep, traces)
    bad_cases = [rows[:-1], rows + rows[:1], list(reversed(rows))]
    for field, value in [
        ("repeat", 0),
        ("id", "unknown"),
        ("arm", "unknown"),
        ("depth", 1),
        ("choice", 99),
        ("top", 99),
        ("ms", 0),
        ("ms", -1),
        ("ms", float("nan")),
        ("ms", float("inf")),
    ]:
        bad = copy.deepcopy(rows)
        bad[0][field] = value
        if bad[0] != rows[0]:
            bad_cases.append(bad)
    for bad in bad_cases:
        with pytest.raises(ValueError):
            v2_holdout.check_times(bad, key, arm, items, rep, traces)
