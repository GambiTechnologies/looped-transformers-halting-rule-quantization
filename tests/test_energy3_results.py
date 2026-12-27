import json
from xml.etree import ElementTree

from energy3_figure import ROOT, render
from energy3_verify import reconstruct


def test_archived_energy3_intervention():
    a = reconstruct("A")
    assert a["complete"] and len(a["windows"]) == 32
    load = a["polling"]["load"]
    assert max(abs(g) for g in load["hz5"]["gaps"]) < 0.003
    assert min(load["fast"]["gaps"]) > 0.56
    assert min(a["polling"]["idle"]["fast"]["gaps"]) > 0.86
    assert (ROOT / "A/inputs.json").read_bytes() == (ROOT / "B/inputs.json").read_bytes()


def test_archived_energy3_validation_rejected():
    b = reconstruct("B")
    assert b["complete"] and not b["passed"]
    assert b["failures"] == ["A: hz10 throughput", "F: hz5 throughput"]
    assert sum(r["count"] for r in b["windows"] if r["block"] >= 0) == 21168
    assert len(b["windows"]) == 51
    assert all(r["worst_disagreement"] < 0.0257 for r in b["arms"].values())


def test_energy3_summary_figure():
    svg = render()
    assert svg == (ROOT / "polling.svg").read_text()
    labels = set(ElementTree.fromstring(svg).itertext())
    for value in ("+3.09%", "-3.86%", "42.42%", "11.91%"):
        assert value in labels
    assert json.loads((ROOT / "B/decision.json").read_text())["passed"] is False
