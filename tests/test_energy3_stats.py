import pytest

from energy3_stats import evaluate


def panel():
    return [
        dict(
            block=i,
            arm=a,
            mode=m,
            seconds=32.0,
            j=3200.0,
            integral=None if m == "off" else 3200.0,
            count=360,
        )
        for i in range(4)
        for a in ("A", "B", "F", "H")
        for m in ("off", "hz5", "hz10")
    ]


def test_energy3_stats_controls():
    rows = panel()
    assert evaluate(rows)["passed"] is True
    for name in ("j", "integral", "count"):
        rows = panel()
        for r in rows:
            if r["mode"] == "hz10" and r["arm"] == "H":
                r[name] *= 2
        assert evaluate(rows)["passed"] is False


def test_energy3_stats_boundaries():
    rows = panel()
    for r in rows:
        if r["mode"] == "hz10":
            r["integral"] = 3264.0
    assert evaluate(rows)["passed"] is False
    for r in rows:
        r["integral"] = None if r["mode"] == "off" else 3200.0
        if r["mode"] == "hz5":
            r["count"] = 348
    assert evaluate(rows)["passed"] is False


def test_energy3_stats_missing():
    rows = panel()
    for bad in (rows[:-1], rows + [rows[0]], rows[:-1] + [rows[0]]):
        with pytest.raises(ValueError):
            evaluate(bad)
