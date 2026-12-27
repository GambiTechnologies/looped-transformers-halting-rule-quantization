from collections import Counter
from pathlib import Path
import json

import pytest

from arc2_budget import read
from energy_audit import Invalid
from energy2_audit import Audit, policies, calibrate, planned, SCHEDULES, fingerprint, workload
from energy2_budget import OLD_ROOT, CALLS
from energy2_data import MANIFEST, QUOTAS


def test_energy2_exclusions_and_masking():
    previous = read(Path("data/arc.json"))["items"]
    panel = read(MANIFEST)["panel"]
    assert len(panel) == len({r["sha256"] for r in panel.values()}) == 480
    assert not set(panel).intersection(r["id"] for r in previous)
    assert not {r["sha256"] for r in panel.values()}.intersection(r["sha256"] for r in previous)
    for k, p in panel.items():
        assert k == p["id"] and not {"prompt", "label", "answerKey"} & p.keys()
        assert p["tokens"] <= 49 if p["band"] == "short" else 80 <= p["tokens"] <= 224
    assert Counter(
        (r["session"], r["band"], r["source"], r["stratum"]) for r in panel.values()
    ) == {
        (i, b, s, t): n
        for i in (1, 2)
        for b in ("short", "long")
        for s, levels in QUOTAS.items()
        for t, n in levels.items()
    }


@pytest.mark.parametrize("slow", [False, True])
def test_energy2_sealed_schedules(slow):
    for stage, counts in CALLS.items():
        rows = planned(stage, slow)
        assert fingerprint(rows) == read(SCHEDULES)[f"{stage}-{int(slow)}"]
        assert (
            624 + 480 * (stage in ("cal", "session2")) + sum(120 + len(r["ids"]) for r in rows)
            == counts[slow]
        )
        if stage == "cal":
            assert [(r["arm"], r["band"]) for r in rows[:8]] == [
                (r["arm"], r["band"]) for r in rows[:7:-1]
            ]
        if stage == "probe":
            assert [(r["arm"], r["watch"]) for r in rows[::2]] == [
                ("A", True),
                ("H", True),
                ("F", False),
                ("B", False),
            ]
            assert all(
                a["arm"] == b["arm"] and a["watch"] != b["watch"]
                for a, b in zip(rows[::2], rows[1::2])
            )
        if stage.startswith("session"):
            assert sum(r["band"] == "short" for r in rows[::12]) == 2
            for band in ("short", "long"):
                order = []
                for block in range(4):
                    arms = [r["arm"] for r in rows if (r["band"], r["block"]) == (band, block)]
                    order.append(arms.index("B") < arms.index("H"))
                assert sum(order) == 2


def test_energy2_calibration_uses_per_request_and_stops_unmatched():
    rows = planned("cal", True)
    windows = {
        r["name"]: dict(
            j=len(r["ids"])
            * {"D2": 2, "D3": 3, "B": 4, "H": 2.5 if r["band"] == "short" else 5}[r["arm"]]
        )
        for r in rows
    }
    d = calibrate(rows, windows)
    assert d["lotteries"] == dict(short=[2, 3, 0.5], long=None)
    assert Counter(d["assignments"].values()) == {2: 120, 3: 120}


def test_energy2_reconstruct_known_failure_and_forbid_continuation():
    tasks, draws, limits = workload("probe")
    folder = OLD_ROOT / "probe"
    audit = Audit("probe", tasks, draws, limits, {}, read(folder / "identity.json"))
    row = json.loads((folder / "windows.jsonl").read_text())
    assert not audit.accept(row)
    assert audit.result == read(folder / "decision.json")
    assert audit.calls == 24
    with pytest.raises(Invalid):
        audit.accept(row)


def test_energy2_native_policies():
    plans = policies()
    assert plans["F"] == ["bf16", "native", [2.0, 0.0008544921875, 0.0020599365234375]]
    assert plans["H"] == ["loop", "native", [2.0, 2.8014183044433594e-05, 0.00506591796875]]
