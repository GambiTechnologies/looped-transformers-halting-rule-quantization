from pathlib import Path
import pytest

from arc2_report import compare, conclusion, sparse_interval, summarize, upper
from arc2_replay import lines
from arc2_selection import select
from arc2_budget import DEV, read
from arc_policy import replay
from arc_study import schedule


def test_zero_and_sparse_bounds():
    assert upper(0, 100) == pytest.approx(1 - 0.0125**0.01)
    assert upper(1, 2) == pytest.approx(0.9875**0.5)
    assert upper(2, 2) == 1
    rows = [dict(a=True, b=True, stratum=s) for s in ("Easy", "Challenge") for _ in range(100)]
    lo, hi = sparse_interval(rows)
    assert lo == pytest.approx(-hi)
    assert hi > 0.02
    eq = dict(gain_ci=[0.0, 0.0], matched=True, ratio=1.0)
    assert conclusion(eq, [lo, hi]) == "uncertain"
    assert conclusion(eq, None) == "within two points"
    assert conclusion(dict(eq, matched=False), None) == "unmatched"
    assert conclusion(dict(eq, gain_ci=[0.021, 0.04]), None) == "useful improvement"
    assert conclusion(dict(eq, gain_ci=[0.021, 0.04], ratio=1.01), None) == "uncertain"


def test_direction_harm_and_pairing():
    items = {str(i): dict(block=str(i), stratum="Easy", label=0) for i in range(4)}
    f = {k: (4, c, 330) for k, c in zip(items, [0, 0, 0, 1])}
    g = {k: (3, c, 389) for k, c in zip(items, [1, 1, 0, 0])}
    t = {k: 1.0 for k in items}
    s = summarize(items, g, f, t)
    assert (s["correct"], s["harmful"], s["beneficial"], s["regret"]) == (2, 2, 1, 0.25)
    c = compare(items, dict(a=g, b=f), dict(a=t, b=t), "a", "b")
    assert c["losses"] == 2 and c["wins"] == 1 and c["gain"] == -0.25
    assert c["ratio_ci"] == [1.0, 1.0]


def test_rehearse_selection_only_with_v1_development():
    # Synthetic latency here tests both branches, not the feasibility of a measured pair.
    tr = {(x["variant"], x["id"]): x for x in lines(DEV / "dev-traces.jsonl")}
    dev = {r["id"]: r for r in read(Path("data/arc.json"))["items"] if r["split"] == "dev"}

    def measure(v, arms):
        rows = []
        for rep, k, key in schedule(dev, arms, 2, v):
            depth, c, top = replay(tr[v, k], arms[key])
            rows.append(dict(arm=key, repeat=rep, id=k, choice=c, top=top, depth=depth, ms=depth))
        return rows

    costs = read(DEV / "costs.json")
    decision = select(dev, dev, tr, costs, measure)
    assert decision["go"]
    b = decision["stages"]["bf16"]
    assert decision["selected"]["native"]["transfer"] == ["loop", *b["plans"][b["winner"]][1:]]

    def flat(v, arms):
        return [dict(r, ms=4) for r in measure(v, arms)]

    assert select(dev, dev, tr, costs, flat)["reason"] == "bf16 validation failed"
