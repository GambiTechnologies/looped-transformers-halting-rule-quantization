"""CPU-only integration checks for the V2 calibration decision pipeline."""

import json
from pathlib import Path

import pytest

import arc_policy
import v2_calibrate


ARCHIVE = Path(__file__).resolve().parents[1] / "results/arc2/fit/design.json"


@pytest.fixture
def panel():
    return {
        str(i): dict(id=str(i), tokens=i + 1, label=int(i >= 4), stratum="s", block=i // 2)
        for i in range(8)
    }


def callbacks(variant):
    calls = []

    def trace(name, problems):
        calls.append(("trace", name))
        return {
            (variant, k): dict(
                variant=variant,
                choices=[2, 1, 3, 0],
                top=[10, 11, 12, 13],
                native=[0.01, 0.1 * int(k) + 0.1, 0.8, 1.0],
            )
            for k in problems
        }

    def measure(name, problems, plans, traces, repeats):
        calls.append(("measure", name, set(plans), repeats))
        rows = []
        for arm, plan in plans.items():
            for k in problems:
                depth, choice, top = arc_policy.replay(traces[variant, k], plan)
                for repeat in range(repeats):
                    rows.append(
                        dict(
                            id=k,
                            arm=arm,
                            repeat=repeat,
                            depth=depth,
                            choice=choice,
                            top=top,
                            ms=[1, 4, 6, 10][depth - 1],
                        )
                    )
        return rows

    return calls, trace, measure


@pytest.mark.parametrize("variant", ["bf16", "loop"])
def test_archived_arm_uses_frozen_decisions(tmp_path, panel, variant):
    frozen = json.loads(ARCHIVE.read_text())["primary"]
    source = None if variant == "bf16" else frozen["transfer"][2]
    calls, trace, measure = callbacks(variant)
    result = v2_calibrate.run_arm(
        tmp_path, 24, variant, source, panel, panel, panel, trace, measure
    )

    assert result["transfer"] == frozen["transfer"][2]
    assert result["refit"] == (frozen["refit"][2] if variant == "loop" else None)
    assert [c[:2] for c in calls] == [("trace", "val"), ("measure", "val")]
    names, repeats = calls[1][2:]
    assert {"transfer_native", "d1", "d2", "d3", "d4"} <= names
    assert ("refit" in names) == (variant == "loop")
    assert repeats == 2
    assert result["controls"] is not None
    assert result["metrics"]


@pytest.mark.parametrize("layers,variant", [(48, "bf16"), (24, "rtn")])
def test_new_arm_measures_and_selects(tmp_path, panel, layers, variant):
    source = None if variant == "bf16" else [2.0, 0.45, 2.0]
    calls, trace, measure = callbacks(variant)
    result = v2_calibrate.run_arm(
        tmp_path, layers, variant, source, panel, panel, panel, trace, measure
    )

    assert [c[:2] for c in calls] == [
        ("trace", "dev"),
        ("measure", "dev"),
        ("trace", "fit"),
        ("trace", "val"),
        ("measure", "val"),
    ]
    assert calls[1][2] == {f"{kind}{d}" for kind in ("gate", "fixed") for d in range(1, 5)}
    assert calls[1][3] == 1 and calls[-1][3] == 2
    plans = result["plans"]
    assert set(plans) == calls[-1][2]
    assert {"d1", "d2", "d3"} <= set(plans)
    assert ("full" if variant == "bf16" else "transfer_native") in plans
    assert {"winner", "metrics", "validation_resamples"} <= result["selection"].keys()
    assert sum(result["selection"]["validation_resamples"].values()) == 2000
    assert result["metrics"] and result["costs"] is not None
    if variant == "bf16":
        assert result["refit"] is None
        assert set(result["eligible_sources"]) == set(result["selection"]["eligible"])
        if result["selection"]["winner"] is None:
            assert result["transfer"] is None and result["controls"] is None
        else:
            assert len(result["transfer"]) == 3
    else:
        assert result["transfer"] == source
        assert result["eligible_sources"] == {}
        assert result["refit"] is None or len(result["refit"]) == 3
