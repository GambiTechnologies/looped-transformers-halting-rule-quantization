from collections import Counter

import pytest

import energy2_design as d


def panel():
    return {
        str((i, b, k)): dict(
            session=i,
            band=b,
            source="test" if k >= 90 else "development",
            stratum="Easy" if k % 3 else "Challenge",
        )
        for i in (1, 2)
        for b in ("short", "long")
        for k in range(120)
    }


def test_energy2_design_blocks():
    for slow, counts in [(False, [9648, 15504, 35184, 35664]), (True, [9648, 17424, 45744, 46224])]:
        for stage, n, extra in zip(
            ("probe", "cal", "session1", "session2"), counts, [0, 480, 0, 480], strict=True
        ):
            rows = d.schedule(stage, panel(), [str(i) for i in range(12)], slow)
            assert rows == d.schedule(stage, panel(), [str(i) for i in range(12)], slow)
            assert 624 + extra + sum(120 + len(r["ids"]) for r in rows) == n
            if stage.startswith("session"):
                for b in ("short", "long"):
                    orders = []
                    for i in range(4):
                        group = [r for r in rows if (r["band"], r["block"]) == (b, i)]
                        orders.append([r["arm"] for r in group])
                        assert set(orders[-1]) == {"A", "B", "H", "M", "F", "D3"}
                        assert len({tuple(r["ids"][:120]) for r in group}) == 1
                        assert all(len(Counter(r["ids"])) == 120 for r in group)
                    for a, c in [("A", "B"), ("H", "M")]:
                        assert sorted(o.index(a) - o.index(c) for o in orders) == [-1, -1, 1, 1]


def test_energy2_design_lottery():
    assert d.lottery({"D2": 1, "D3": 2, "B": 3, "H": 2.01}) == (3, 3, 0)
    lo, hi, p = d.lottery({"D2": 1, "D3": 2, "B": 3, "H": 1.4})
    assert (lo, hi) == (2, 3) and p == pytest.approx(0.4)
    assert d.lottery({"D2": 2, "D3": 2, "B": 3, "H": 2}) is None
    assert d.lottery({"D2": 1, "D3": 2, "B": 3, "H": 4}) is None
    draws = d.assign(panel(), {"short": (2, 3, 0.5), "long": None})
    assert Counter(draws.values()) == {2: 120, 3: 120}
    assert draws == d.assign(
        dict(reversed(list(panel().items()))), {"short": (2, 3, 0.5), "long": None}
    )
