"""Paired timing and accuracy comparisons for the confirmation report."""

import pytest
from paired import compare


def test_reversals_are_paired_and_time_match_is_directional():
    baseline = {"a": (True, 99.0), "b": (False, 101.0)}
    result = compare({"b": (True, 105), "a": (False, 105)}, baseline, 23123)
    assert result["n"] == 2
    assert result["gain"] == 0
    assert result["wins"] == result["losses"] == 1
    assert result["matched"] is True
    assert result["delta_ms"] == 5
    assert result["gain_ci"] == [-1, 1]
    assert compare({"b": (True, 115), "a": (False, 101)}, baseline, 42)["matched"] is False
    with pytest.raises(ValueError):
        compare({"b": (True, 105)}, baseline, 23123)


def test_decomposition_holds_depth_then_changes_it():
    from paired import decompose

    rows = []
    for variant, exit_depth, cost in [("bf16", 2, 10), ("loop", 3, 12)]:
        for i in range(3):
            for rule, d in [("fixed", j) for j in range(1, 5)] + [("native", exit_depth)]:
                rows.append(
                    dict(
                        id="a",
                        variant=variant,
                        depth=d,
                        rule=rule,
                        repeat=i,
                        ms=cost * d + (2 if variant == "loop" and rule == "native" else 0),
                    )
                )
    stats = decompose(rows)
    assert (stats["execution_ms"], stats["decision_ms"], stats["residual_ms"]) == (4, 12, 2)
    assert stats["delta_ms"] == 18 and stats["changed"] == 1
    with pytest.raises(ValueError):
        decompose(rows[:-1])
