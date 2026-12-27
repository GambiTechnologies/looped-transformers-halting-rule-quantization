import json
from pathlib import Path
import pytest

import arc2_budget as budget
import arc2_data as data
from arc2_replay import timing_panel, validate_traces, lines
from arc2_selection import evaluate
from arc_policy import replay


def test_no_test_labels_or_prompt_metadata():
    p = dict(
        id="i",
        stratum="Easy",
        block="s",
        tokens=2,
        sha256="x",
        prompt="?",
        split="test",
        label=3,
        answerKey="D",
    )
    assert set(data.prompt_row(p)) == set(data.FIELDS) | {"prompt"}
    assert set(data.prompt_row(p, False)) == set(data.FIELDS)
    other = dict(p, id="j", split="fit", question="A word and another.")
    assert data.near_duplicates([dict(p, question="a word and another."), other]) == [
        [["test", "i"], ["fit", "j"], 1.0]
    ]


def test_floors_reserves_and_no_waiver(tmp_path, monkeypatch):
    rate = budget.read(budget.DEV / "runtime.json")
    cost = budget.forecast("fit", [(rate, 3000)])
    assert cost == pytest.approx(dict(wall_s=18552, cpu_s=10392))
    assert budget.forecast(
        "test", [(rate, 3000), (dict(phase_wall_s=30, phase_cpu_s=20), 100)]
    ) == pytest.approx(dict(wall_s=16680, cpu_s=11220))
    monkeypatch.setattr(budget, "ROOT", tmp_path)
    monkeypatch.setattr(budget, "FIT", tmp_path / "fit")
    assert budget.accounting("fit") == pytest.approx((31249.80329, 23750.292577))
    budget.FIT.mkdir()
    ledger = budget.FIT / "budget.json"
    ledger.write_text(json.dumps(dict(reserved=True)))
    with pytest.raises(RuntimeError, match="reservation"):
        budget.accounting("fit")
    ledger.write_text(json.dumps(dict(status=0, wall_s=3, cpu_s=2)))
    decision = budget.FIT / "decision.json"
    decision.write_text('{"go":false}')
    (budget.FIT / "freeze.json").write_text(json.dumps(budget.prior.artifacts(budget.FIT)))
    with pytest.raises(RuntimeError, match="Validation stopped"):
        budget.accounting("test")
    decision.write_text('{"go":true}')
    with pytest.raises(ValueError, match="changed"):
        budget.accounting("test")


def test_frozen_real_trace_and_repeated_timing():
    first, second = lines(Path("results/arc/dev/dev-traces.jsonl"))[:2]
    k = first["id"]
    items = {k: dict(block="one")}
    traces = validate_traces([first, second], items)
    with pytest.raises(ValueError):
        validate_traces([first, first], items)
    plan = ["loop", "native", [2.0, second["native"][1], 2.0]]
    depth, choice, top = replay(second, plan)
    assert depth == 2
    rows = [
        dict(repeat=r, id=k, arm="a", depth=depth, choice=choice, top=top, ms=5.0 + r)
        for r in range(2)
    ]
    args = (items, {"a": plan}, traces, "primary", 2)
    assert timing_panel(rows, *args) == {"a": {k: 5.5}}
    with pytest.raises(ValueError):
        timing_panel(rows[:1], *args)
    rows[1]["top"] += 1
    with pytest.raises(ValueError):
        timing_panel(rows, *args)


def test_distinct_even_if_worse():
    val = {"item": dict(label=1, stratum="Easy", block="b")}
    plans = {"transfer_native": None, "g0": None, "g1": None}
    rows = [
        dict(
            repeat=r,
            id="item",
            arm=a,
            depth=2,
            choice=int(a != "g1"),
            top=9,
            ms=100 if a == "transfer_native" else 97,
        )
        for a in plans
        for r in range(2)
    ]
    result = evaluate(val, ["g0", "g1"], plans, rows, True, draws=5)
    assert result["eligible"] == ["g1"]
    assert result["winner"] == "g1"
    assert result["validation_resamples"] == {"g1": 5}
