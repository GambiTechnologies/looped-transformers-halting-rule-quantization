import pytest
from energy_stats import contrast


def test_energy_stats_proportional():
    rows = [
        dict(order=o, bf16=x, loop=x * 0.8)
        for o, x in zip(["AB", "BA", "BA", "AB"] * 2, range(100, 108))
    ]
    r = contrast(rows)
    assert r["ratio"] == pytest.approx(0.8)
    assert r["ci"] == pytest.approx([0.8, 0.8], abs=1e-7)
    assert r["halves"] == pytest.approx([0.8, 0.8])
    assert r["orders"] == pytest.approx({"AB": 0.8, "BA": 0.8})
    assert r["loo"] == pytest.approx([0.8] * 8)
    assert r["per_correct"] == pytest.approx(0.8 * 534 / 515)
    assert r["per_correct_ci"] == pytest.approx([0.8 * 534 / 515] * 2, abs=1e-7)


def test_energy_stats_invalid():
    base = [dict(order=o, bf16=1.0, loop=1.0) for o in ["AB", "AB", "BA", "BA"] * 2]
    for broken in (
        base[:7],
        base + base,
        base[:7] + [base[0]],
        base[:7] + [dict(base[-1], loop=float("nan"))],
    ):
        with pytest.raises(ValueError):
            contrast(broken)
