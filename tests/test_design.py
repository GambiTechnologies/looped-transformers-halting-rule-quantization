import json

import pytest

from analysis import summarize
from data import PILOT_MANIFEST, column_sum
from pilot import test_policies as plans


def test_design_is_disjoint_and_balanced():
    manifest = json.loads(PILOT_MANIFEST.read_text())
    rows = manifest["problems"]
    assert len(set(r["id"] for r in rows)) == len({tuple(r["ids"]) for r in rows}) == 28
    assert len({r["sha256"] for r in manifest["wiki"]}) == 16
    operands = set()
    for task in ("gsm", "add"):
        for split, n in (("debug", 2), ("cal", 4), ("test", 8)):
            group = [r for r in rows if r["task"] == task and r["split"] == split]
            assert len(group) == n
            if task == "add":
                for r in group:
                    left, _, right, _ = r["prompt"].splitlines()[-1].split()
                    a, b = int(left), int(right)
                    key = tuple(sorted((a, b)))
                    assert key not in operands
                    operands.add(key)
                    assert (a + b, r["carry"]) == column_sum(a, b) == (r["answer"], r["carry"])
                if n >= 4:
                    assert len({(r["digits"], r["carry"]) for r in group}) == 4


def test_refit_pairs_reuse_identical_runs_and_reject_missing_repeats():
    policy = dict(native=0.8, margin=1, scaled=0.7, fixed=4, budget=10)
    frozen = {"add": {"bf16": policy, "rtn": dict(policy, native=0.2), "loop": policy}}
    rows = []
    for variant, settings in plans(frozen)["add"].items():
        for rule, value in set(settings):
            for repeat in range(3):
                rows.append(
                    dict(
                        task="add",
                        id="a",
                        variant=variant,
                        rule=rule,
                        value=value,
                        correct=value != 0.8,
                        text="1" if value != 0.8 else "2",
                        ended=True,
                        depths=[4],
                        ms=8 + repeat,
                        repeat=repeat,
                    )
                )
    with pytest.raises(ValueError, match="expected repeats"):
        summarize(rows[1:], frozen)
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + rows[:1], frozen)
    with pytest.raises(ValueError, match="nondeterministic"):
        summarize([dict(rows[0], text="x")] + rows[1:], frozen)
    stats = summarize(rows, frozen)
    refit = next(r for r in stats if r["arm"] == "native_refit" and r["variant"] == "rtn")
    assert refit["n"] == 1 and refit["refit_gain"] == 1 and refit["ms"] == 9
