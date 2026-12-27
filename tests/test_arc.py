from collections import Counter, defaultdict
import json

import pytest

from arc_budget import allowance, projected
from arc_data import MANIFEST, SIZES, prepare, rotated
import arc_policy as policy
from arc_study import schedule, forced


def test_eligibility_and_label_identity():
    row = dict(id="x", choices=dict(label=list("1234"), text=list("abcd")), answerKey="1")
    assert prepare(row) == (list("abcd"), 0)
    r = rotated(dict(choices=list("abcd"), label=0, question="?"))
    assert r["choices"][r["label"]] == "a"
    assert prepare(dict(row, choices=dict(label=list("AB"), text=list("ab")))) is None
    with pytest.raises(ValueError):
        prepare(dict(row, answerKey="A"))
    items = json.loads(MANIFEST.read_text())["items"]
    assert len(items) == len({r["id"] for r in items}) == len({r["sha256"] for r in items})
    assert Counter(r["split"] for r in items) == SIZES
    assert all(
        (r["split"] == "test") == (r["source"] == "test") and 0 < r["tokens"] <= 224 for r in items
    )
    assert Counter((r["stratum"] for r in items if r["split"] == "test")) == dict(
        Easy=2000, Challenge=1000
    )


def test_replay_ties_and_forced_depths():
    row = dict(
        variant="loop",
        native=[0.1, 0.25, 0.6, 1],
        margin=[0, 1, 2, 3],
        choices=[3, 2, 1, 0],
        top=[10, 20, 30, 40],
    )
    for d in range(1, 5):
        assert policy.replay(row, forced()[f"loop_gate{d}"]) == (d, 4 - d, d * 10)
    assert policy.replay(row, ["loop", "native", [0.2, 0.25, 0.5]])[0] == 2
    assert policy.replay(row, ["loop", "native", policy.gate(0, 0)])[0] == 3
    assert policy.replay(row, ["loop", "margin", 1])[0] == 2


def test_cost_matched_rules_and_controls():
    metrics = {
        k: dict(correct=c, ms=t)
        for k, c, t in [("a", 91, 96), ("b", 81, 97), ("t", 81, 100), ("c", 92, 101)]
    }
    assert policy.pick(metrics, metrics, 97, 100, 100, prefer="t") == "t"
    metrics["b"]["correct"] += 1
    assert policy.pick(metrics, metrics, 97, 100, 100, prefer="t") == "b"
    assert policy.pick(metrics, metrics, 0, 95, 90) is None
    problems = {
        r["id"]: r for r in json.loads(MANIFEST.read_text())["items"] if r["split"] == "test"
    }
    spec = dict(
        target_ms=240, transfer=["loop", "native", [0.5] * 3], refit=["loop", "native", [0.4] * 3]
    )
    selected = {k: spec for k in ("native", "scalar", "margin")}
    costs = {f"d{d}": dict(ms=d * 100, correct=100) for d in range(1, 5)}
    design = policy.test_design(problems, selected, costs)
    assert len(design["secondary_blocks"]) == 60
    assert Counter(design["mix"].values()) == dict(d2=1800, d3=1200)
    assert design["closest"] == "d2" and not design["fixed_in_band"]


def test_schedules_and_validation_guard():
    p = {str(i): dict(label=i % 4, block="b") for i in range(10)}
    by_id = defaultdict(list)
    arms = ["a", "b", "c"]
    for rep, k, a in schedule(p, arms, 2, "val"):
        by_id[rep, k].append(a)
    assert len(by_id) == 20
    orders = list(by_id.values())
    for first, second in zip(orders[::2], orders[1::2]):
        assert first == second[::-1] and sorted(first) == arms
    with pytest.raises(ValueError):
        policy.summarize([], p, arms, 2)


def test_budget_reserves_and_rate_projection(tmp_path):
    assert allowance(0, 0) == (31500, 24000)
    assert allowance(31000, 24100) == (500, -100)
    (tmp_path / "runtime.json").write_text(json.dumps(dict(phase_wall_s=600, phase_cpu_s=900)))
    f = projected("fit", tmp_path)
    assert f["phase_cpu_s"] > 24000 > f["phase_wall_s"]
