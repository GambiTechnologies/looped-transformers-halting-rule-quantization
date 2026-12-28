"""CPU-only validation and scheduling tests for energy4_validation."""

from collections import Counter
import math
from random import Random

import pytest

from energy4_validation import evaluate, schedule

_ARMS = ("A", "B", "F", "T", "H")
_MODES = ("off1", "off2", "hz5", "hz10")


def _panel(seconds=32.0, j=3200.0, count=1000):
    return [
        dict(
            block=b,
            arm=a,
            mode=m,
            seconds=seconds,
            j=j,
            integral=None if m.startswith("off") else j,
            count=count,
        )
        for b in range(4)
        for a in _ARMS
        for m in _MODES
    ]


def test_schedule_balance_and_structure():
    plan = schedule()
    assert plan == schedule()
    assert len(plan) == 80
    assert all(set(r) == {"block", "arm", "mode"} for r in plan)
    assert [r["block"] for r in plan] == [b for b in range(4) for _ in range(20)]

    for b in range(4):
        part = [r for r in plan if r["block"] == b]
        assert {r["arm"] for r in part} == set(_ARMS)
        for a in _ARMS:
            idx = [i for i, r in enumerate(part) if r["arm"] == a]
            assert len(idx) == 4 and idx == list(range(idx[0], idx[0] + 4))
            assert {part[i]["mode"] for i in idx} == set(_MODES)

    for a in _ARMS:
        orders = [[r["mode"] for r in plan if r["block"] == b and r["arm"] == a] for b in range(4)]
        for pos in range(4):
            assert Counter(o[pos] for o in orders) == {m: 1 for m in _MODES}


def test_evaluate_valid_shuffled_and_schema():
    rows = _panel()
    Random(0).shuffle(rows)
    res = evaluate(rows)

    assert res["passed"] is True
    assert res["failures"] == []
    assert set(res["arms"]) == set(_ARMS)
    assert set(res["pairs"]) == {"B/A", "H/F"}
    assert set(res["sensitivity"]) == set(_ARMS)

    for a in _ARMS:
        arm = res["arms"][a]
        assert set(arm["modes"]) == {"off", "hz5", "hz10"}
        assert arm["modes"]["off"]["integrated_j_per_request"] is None
        assert arm["worst_disagreement"] == 0.0
        for m in ("off", "hz5", "hz10"):
            assert set(arm["modes"][m]) >= {
                "integrated_j_per_request",
                "counter_j_per_request",
                "throughput",
            }
        assert res["sensitivity"][a]["off_change"] == 0.0


def test_evaluate_pooled_off_vs_naive_average():
    rows = []
    for b in range(4):
        for a in _ARMS:
            rows.extend(
                [
                    dict(
                        block=b,
                        arm=a,
                        mode="off1",
                        seconds=10.0,
                        j=1000.0,
                        integral=None,
                        count=100,
                    ),
                    dict(
                        block=b,
                        arm=a,
                        mode="off2",
                        seconds=50.0,
                        j=5000.0,
                        integral=None,
                        count=1000,
                    ),
                    dict(
                        block=b,
                        arm=a,
                        mode="hz5",
                        seconds=60.0,
                        j=6000.0,
                        integral=6000.0,
                        count=1100,
                    ),
                    dict(
                        block=b,
                        arm=a,
                        mode="hz10",
                        seconds=60.0,
                        j=6000.0,
                        integral=6000.0,
                        count=1100,
                    ),
                ]
            )
    res = evaluate(rows)
    assert res["passed"] is True
    pooled_tp = 1100.0 / 60.0
    pooled_j = 6000.0 / 1100.0
    for a in _ARMS:
        off = res["arms"][a]["modes"]["off"]
        assert math.isclose(off["throughput"], pooled_tp, rel_tol=1e-12)
        assert math.isclose(off["counter_j_per_request"], pooled_j, rel_tol=1e-12)
        assert not math.isclose(off["throughput"], 15.0, rel_tol=1e-3)
        assert not math.isclose(off["counter_j_per_request"], 7.5, rel_tol=1e-3)

        sens = res["sensitivity"][a]
        assert math.isclose(sens["off_change"], 20.0 / 10.0 - 1.0, rel_tol=1e-12)
        others = [v for k, v in sens.items() if k != "off_change"]
        assert len(others) >= 4
        for expected in (pooled_tp / 10.0 - 1.0, pooled_tp / 20.0 - 1.0):
            assert any(math.isclose(v, expected, rel_tol=1e-12, abs_tol=1e-15) for v in others)


def test_evaluate_t_arm_gates_and_no_ratio_gate():
    # 5% disagreement is inclusive.
    rows = _panel()
    for r in rows:
        if r["arm"] == "T" and r["mode"] in ("hz5", "hz10"):
            r["integral"] = 3200.0 * 1.05
    assert evaluate(rows)["passed"] is True

    # Above 5% disagreement fails and names arm T.
    rows = _panel()
    for r in rows:
        if r["arm"] == "T" and r["mode"] in ("hz5", "hz10"):
            r["integral"] = 3200.0 * 1.051
    res = evaluate(rows)
    assert res["passed"] is False
    assert any("T" in msg for msg in res["failures"])

    # Exactly 2% hz10 vs hz5 energy change fails (strict).
    rows = _panel()
    for r in rows:
        if r["arm"] == "T" and r["mode"] == "hz10":
            r["integral"] = 3200.0 * 1.02
    res = evaluate(rows)
    assert res["passed"] is False
    assert any("T" in msg for msg in res["failures"])

    # Exactly 3% throughput change vs pooled off fails (strict).
    rows = _panel(count=1000)
    for r in rows:
        if r["arm"] == "T" and r["mode"] == "hz5":
            r["count"] = 970
    res = evaluate(rows)
    assert res["passed"] is False
    assert any("T" in msg for msg in res["failures"])

    # No T/F ratio gate: varying T's energy scale relative to F across blocks still passes.
    rows = _panel()
    for r in rows:
        if r["arm"] == "T":
            scale = 2.0 + r["block"]
            r["j"] *= scale
            if r["integral"] is not None:
                r["integral"] *= scale
    res = evaluate(rows)
    assert res["passed"] is True
    assert "T/F" not in res["pairs"]


@pytest.mark.parametrize("arm", _ARMS)
def test_evaluate_disagreement_identifies_arm(arm):
    rows = _panel()
    for r in rows:
        if r["arm"] == arm and r["mode"] == "hz10" and r["block"] == 0:
            r["integral"] = 3200.0 * 1.1
    res = evaluate(rows)
    assert res["passed"] is False
    assert any(arm in msg for msg in res["failures"])


def test_evaluate_malformed_inputs_raise():
    base = _panel()
    for bad in (base[:-1], base + [base[0]], base[:-1] + [base[0]]):
        with pytest.raises(ValueError):
            evaluate(bad)

    for mode, field, value in [
        ("hz5", "seconds", float("nan")),
        ("hz5", "j", float("inf")),
        ("hz5", "integral", float("-inf")),
        ("hz5", "seconds", 0.0),
        ("hz5", "j", -1.0),
        ("hz5", "integral", 0.0),
        ("hz5", "count", 0),
        ("hz5", "count", -5),
        ("hz5", "count", 100.0),
        ("hz5", "seconds", True),
        ("hz5", "j", False),
        ("hz5", "integral", True),
        ("hz5", "count", True),
        ("hz5", "block", False),
        ("off1", "integral", 1.0),
        ("off2", "integral", 0.0),
        ("hz5", "integral", None),
        ("hz10", "arm", "X"),
        ("hz10", "mode", "off"),
    ]:
        rows = _panel()
        rows[next(i for i, r in enumerate(rows) if r["mode"] == mode)][field] = value
        with pytest.raises(ValueError):
            evaluate(rows)
