from collections import Counter
import pytest

from energy3_plan import schedule


@pytest.mark.parametrize(
    "phase,groups,modes",
    [
        ("A", ["idle", "load"], {"off", "hz5", "slow", "fast"}),
        ("B", ["A", "B", "F", "H"], {"off", "hz5", "hz10"}),
    ],
)
def test_energy3_plan_balance(phase, groups, modes):
    tasks = schedule(phase)
    assert tasks == schedule(phase)
    assert len(tasks) == 4 * len(groups) * len(modes)
    for i in range(4):
        part = [r for r in tasks if r["block"] == i]
        assert len(part) == len(groups) * len(modes)
        for g in groups:
            indices = [j for j, r in enumerate(part) if r["arm"] == g]
            assert len(indices) == len(modes) and max(indices) - min(indices) + 1 == len(modes)
    for g in groups:
        rows = [[r["mode"] for r in tasks if r["arm"] == g and r["block"] == i] for i in range(4)]
        assert all(set(o) == modes for o in rows)
        for j in range(len(modes)):
            assert max(Counter(o[j] for o in rows).values()) <= (1 if phase == "A" else 2)
        assert sum(r.index("off") < r.index("hz5") for r in rows) == 2
        if phase == "B":
            assert sum(r.index("hz5") < r.index("hz10") for r in rows) == 2


def test_energy3_plan_no_panel():
    with pytest.raises(ValueError):
        schedule("C")
