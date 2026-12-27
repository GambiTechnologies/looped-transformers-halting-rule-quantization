from copy import deepcopy
from itertools import pairwise
import json

import pytest

from energy_audit import Invalid
from energy3_audit import Audit, cadence, tasks
from energy3_budget import SECOND
import energy3_budget as budget
from energy3_plan import schedule
from energy3_stats import evaluate


def test_sensor_modes_and_archived_polling_pattern():
    idle, load = [
        json.loads(x)["raw"] for x in (SECOND / "probe/windows.jsonl").read_text().splitlines()
    ]
    assert cadence(idle, "hz5")["counter_reads"] == 0
    info = cadence(load, "fast")
    assert (info["changes"], info["counter_reads"]) == (210, 1400)
    assert info["counter_hz"] == pytest.approx(66.64, abs=0.01)
    with pytest.raises(Invalid, match="Unexpected interior"):
        cadence(load, "hz5")
    with pytest.raises(Invalid, match="Power sampling"):
        cadence(idle, "off")
    bad = deepcopy(load)
    bad["ticks"][25][1] = 0
    with pytest.raises(Invalid, match="Counter reset"):
        cadence(bad, "fast")


def test_slow_mode_and_reordered_data():
    raw = dict(
        start=[10, 2, 10],
        end=[40.1, 6, 40.1],
        ticks=[[10 + i, 2 + i // 10, 10 + i] for i in range(1, 31)],
        samples=[dict(t=10 + i / 5) for i in range(151)] + [dict(t=40.2)],
    )
    assert cadence(raw, "slow")["counter_reads"] == 30
    with pytest.raises(Invalid, match="Counter sampling rate"):
        cadence(raw, "fast")


def test_phase_a_can_measure_the_counter_deficit():
    raw = json.loads((SECOND / "probe/windows.jsonl").read_text().splitlines()[0])["raw"]
    audit = Audit("A", raw["samples"][0])
    for i, task in enumerate(audit.tasks):
        sample = deepcopy(raw)
        t0 = raw["start"][0]
        energy = 10000000 * i
        for s in sample["samples"]:
            s["t"] += i * 100.0
        if task["mode"] == "off":
            sample["samples"] = [sample["samples"][0], sample["samples"][-1]]
        sample["start"] = [t0 + i * 100.0, energy, t0 + i * 100.0]
        sample["end"] = [t0 + i * 100.0 + 30.1, energy + 500000, t0 + i * 100.0 + 30.1]
        if task["mode"] in ("slow", "fast"):
            n = 30 if task["mode"] == "slow" else 2000
            sample["ticks"] = [
                [t0 + 100 * i + 30 * j / n, energy + j, t0 + 100 * i + 30 * j / n]
                for j in range(1, n + 1)
            ]
        audit.accept(
            dict(
                task=task,
                raw=sample,
                lead_s=0 if i % 4 else 45,
                count=0 if task["arm"] == "idle" else 80,
                obs=None,
            )
        )
    assert audit.decision()["polling"]["load"]["fast"]["relative_deficit"] > 0.4


def test_validation_requires_ordered_complete_log():
    raw = json.loads((SECOND / "probe/windows.jsonl").read_text().splitlines()[0])["raw"]
    audit = Audit("B", raw["samples"][0])
    assert len(audit.tasks) == 51
    with pytest.raises(Invalid, match="Window sequence"):
        audit.accept(dict(task=audit.tasks[1], raw=raw))
    with pytest.raises(Invalid, match="Incomplete phase"):
        audit.decision()


def test_phase_caps_and_receipt(monkeypatch, tmp_path):
    monkeypatch.setattr(budget, "ROOT", tmp_path)
    assert budget.CAPS == {"A": (1800, 1800), "B": (3000, 3300)}
    assert budget.accounting("A")["prior_wall_s"] == pytest.approx(264.35148)
    with pytest.raises(FileNotFoundError):
        budget.accounting("B")
    (tmp_path / "A").mkdir()
    (tmp_path / "A/budget.json").write_text('{"reserved":true}')
    with pytest.raises(RuntimeError):
        budget.accounting("A")
    with pytest.raises(KeyError):
        budget.accounting("C")


def test_pairwise_comparisons_are_balanced():
    for state in ("idle", "load"):
        modes = [r["mode"] for r in schedule("A") if r["arm"] == state]
        assert len({p for i in range(0, 16, 4) for p in pairwise(modes[i : i + 4])}) == 12
    for arm in "ABFH":
        rows = [r["mode"] for r in tasks("B") if r["arm"] == arm]
        for i in (0, 6):
            assert rows[i : i + 3] == rows[i + 3 : i + 6][::-1]


def test_instability_rejects_even_when_counter_matches():
    rows = [
        dict(
            block=i,
            arm=a,
            mode=m,
            seconds=34.0,
            j=3400.0,
            integral=None if m == "off" else 3400.0,
            count=360,
        )
        for i in range(4)
        for a in ("A", "B", "F", "H")
        for m in ("off", "hz5", "hz10")
    ]
    for r in rows:
        if r["arm"] == "B" and r["mode"] != "off":
            r["integral"] = r["j"] = 3000 if r["block"] % 2 else 3800
    assert "B/A: block ratio CV" in evaluate(rows)["failures"]
