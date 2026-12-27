import pytest

from energy2_stats import ratio, accuracy


def test_energy2_stats_uncertainty():
    rows = [
        dict(
            session=i // 4 + 1,
            block=i % 4,
            order=i % 2,
            a=10.0,
            b=8.0 + i * 0.01,
            integrated_a=10.0,
            integrated_b=8.0,
            net_a=9.0,
            net_b=7.0,
        )
        for i in range(8)
    ]
    result = ratio(rows)
    assert result["ratio"] == pytest.approx(0.8035)
    assert result["ci"][0] < 0.8035 < result["ci"][1] < 0.95
    assert result["conclusion"] == "material"
    for r in rows:
        r["integrated_b"] = 11
    assert ratio(rows)["conclusion"] == "unresolved"
    with pytest.raises(ValueError):
        ratio(rows[:-1])


def test_energy2_stats_sparse_accuracy():
    rows = [
        dict(id=str(i), session=i // 120 + 1, source="development", stratum="Easy", a=True, b=True)
        for i in range(240)
    ]
    result = accuracy(rows, 23123)
    assert result["lower"] < 0 and result["delta"] == 0 and result["mcnemar"] == 1
    for r in rows[::2]:
        r["a"] = False
    assert accuracy(rows, 23123)["lower"] > 0


def test_primary_needs_two_sided_interval():
    rows = [
        dict(
            session=i // 4 + 1,
            block=i % 4,
            order=i % 2,
            a=1.0,
            b=0.96 + (1 if i % 4 > 1 else -1) * 0.021,
            integrated_a=1.0,
            integrated_b=0.96,
            net_a=0.9,
            net_b=0.86,
        )
        for i in range(8)
    ]
    result = ratio(rows)
    assert result["one"][1] < 1 < result["ci"][1]
    assert result["conclusion"] == "unresolved"
