"""CPU-only measurement fixtures. No CUDA initialization or model downloads."""

from copy import deepcopy
import json

import pytest

from energy_audit import Invalid, measure, idle, transition, compare_monitor, schedule
from energy_budget import forecast, require_receipt, historical
from arc_budget import artifacts
from data import digest
from energy_design import audit, worklist
from energy_report import summarize
from energy_stats import contrast


def sample(t, watts=100):
    return dict(
        t=t, mw=watts * 1000, util=0, temp=52, limit=250000, reasons=0, compute=[12], graphics=[]
    )


def raw(start, watts):
    return dict(
        start=[start, int(start * 10**6), start],
        end=[start + 40, int(start * 10**6 + 40 * watts * 1000), start + 40],
        samples=[sample(start + i / 2, watts) for i in range(81)],
        ticks=[
            [start + i / 5, int(start * 10**6 + watts * 200 * i), start + i / 5]
            for i in range(1, 200)
        ],
    )


def test_counter_checks():
    trace = raw(1, 100)
    report = measure(trace, sample(0))
    assert report["j"] == report["integral"] == 4000
    transition(trace, report, 30)
    assert report["tick_s"] == pytest.approx(0.2)
    for bad in [
        dict(end=[41, 0, 41]),
        dict(samples=[sample(1), sample(41)]),
        dict(samples=[dict(sample(1), temp=85), *trace["samples"][1:]]),
        dict(samples=[dict(sample(1), compute=[13]), *trace["samples"][1:]]),
    ]:
        with pytest.raises(Invalid):
            measure(trace | bad, sample(0))
    with pytest.raises(Invalid):
        transition(dict(trace, ticks=[]), report, 30)
    with pytest.raises(Invalid):
        compare_monitor(report, dict(report, j=4800))
    with pytest.raises(Invalid):
        idle(dict(trace, samples=[dict(sample(1), util=40)]), report)


def test_complete_probe_and_order_check(monkeypatch):
    def loader(name):
        assert name == "debug"
        return {str(i): {} for i in range(12)}

    monkeypatch.setattr("energy_design.data.load", loader)
    tasks = worklist("probe", loader("debug"))
    entries = []
    ref = {a: {k: (4, 3, 422) for k in loader("debug")} for a in "AB"}
    for i, (name, arm, ids, watch) in enumerate(tasks):
        trace = raw(1 + 50 * i, 30 if name.startswith("idle") else 100)
        if not watch:
            trace["samples"] = trace["samples"][::80]
        entries.append(
            dict(name=name, obs=[[k, 4, 3, 422, 64.0] for k in ids], lead_s=3, raw=trace)
        )
    assert audit("probe", entries, ref)["go"]
    assert not audit("probe", entries[:-1], ref)["go"]
    entries[4]["obs"][0][1] = 3
    result = audit("probe", entries, ref)
    assert not result["go"] and "mismatch" in result["reason"]


def test_paired_summary_and_schedule():
    panel = {
        str(i): dict(block=i // 10, stratum="Easy" if i < 400 else "Challenge") for i in range(600)
    }
    draws = list(schedule(panel))
    assert draws == list(schedule(panel))
    assert len(draws) == 8
    windows = {"idle-before": {"w": 30}, "idle-after": {"w": 30}}
    tasks = []
    for i, order, ids in draws:
        assert sorted(ids) == sorted(panel)
        for arm in order:
            name = f"{i}-{arm}"
            tasks.append((name, arm, ids, True))
            j = 5000 if arm == "A" else 4000
            windows[name] = dict(j=j, integral=j, seconds=40, ms=65)
    result = summarize(dict(windows=windows), tasks)
    assert result["measures"]["loop"]["j_per_correct"] == pytest.approx(4000 / 515)
    assert result["request_result"] == "saves at least 5%"
    sensitive = deepcopy(windows)
    for name, arm, _, _ in tasks:
        if arm == "B":
            sensitive[name]["integral"] = 5100
    assert summarize(dict(windows=sensitive), tasks)["request_result"] == "unresolved"


def test_real_charges_and_frozen_receipt(tmp_path):
    assert historical() == pytest.approx((6561.45122, 6570.416159))
    assert forecast("probe", [(0.08, 0.08)])[0] < 1060
    p = tmp_path / "probe"
    p.mkdir()
    (p / "budget.json").write_text('{"status":0}')
    (p / "decision.json").write_text('{"go":true}')
    (p / "freeze.json").write_text(json.dumps(artifacts(p)))
    (tmp_path / "admission.json").write_text(
        json.dumps(dict(verified=True, probe=digest(p / "freeze.json")))
    )
    require_receipt(tmp_path)
    (p / "decision.json").write_text('{"go":false}')
    with pytest.raises(ValueError):
        require_receipt(tmp_path)


def test_fieller_intervals_and_unbounded():
    rows = [
        dict(order=o, bf16=100, loop=110 + i % 4)
        for i, o in enumerate(["AB", "BA", "BA", "AB"] * 2)
    ]
    ci = contrast(rows)["ci"]
    # Each order has mean 111.5. Total within-order squared deviation is 10.
    half = 2.447 * (10 / 48) ** 0.5 / 100
    assert ci == pytest.approx([1.115 - half, 1.115 + half])
    rows[0]["bf16"] = 10000
    assert contrast(rows)["ci"] is None
