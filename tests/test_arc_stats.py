import pytest
from arc_stats import estimate


def test_estimates():
    rows = [
        dict(
            id=str(i),
            stratum="A" if i < 4 else "B",
            block=str(i // 2),
            a=True,
            b=False,
            ms_a=103.0,
            ms_b=100.0,
        )
        for i in range(6)
    ]
    x = estimate(rows, 6)
    assert x["gain"] == 1 and x["wins"] == 6 and x["losses"] == 0 and x["p"] == 0.03125
    assert x["gain_ci"] == [1, 1] and x["ratio_ci"] == pytest.approx([1.03, 1.03])
    assert x["matched"]
    rows[0].update(ms_a=180.0, a=False, b=True)
    x = estimate(rows, 6)
    assert x["gain"] == pytest.approx(2 / 3)
    assert x["ratio"] == pytest.approx(695 / 600)
    assert not x["matched"] and estimate(rows[::-1], 6) == x
    with pytest.raises(ValueError):
        estimate(rows + [rows[0]], 6)
    with pytest.raises(ValueError):
        estimate([dict(rows[0], ms_b=0)], 6)
