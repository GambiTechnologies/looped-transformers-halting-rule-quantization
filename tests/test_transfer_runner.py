import math
import pytest
import torch


def _rates(wall=0.1, cpu=0.0):
    return {k: {"wall": wall, "cpu": cpu} for k in ("trace", "span", "timed")}


def test_span_scores_shifted_and_start_one():
    from transfer_measure import span_scores

    val = span_scores(torch.zeros((5, 3), dtype=torch.float64), torch.tensor([0, 1, 2, 0, 1]), 2)
    assert isinstance(val, float) and val == pytest.approx(3 * math.log(1 / 3))
    shifted = torch.tensor(
        [[0.0, 0.0], [math.log(2), 0.0], [0.0, math.log(3)], [0.0, 0.0]], dtype=torch.float64
    )
    assert span_scores(shifted, torch.tensor([0, 1, 1, 0]), 2) == pytest.approx(
        math.log(1 / 3) + math.log(1 / 4)
    )
    two = torch.tensor([[0.0, 0.0], [math.log(3), 0.0]], dtype=torch.float64)
    assert span_scores(two, torch.tensor([1, 0]), 1) == pytest.approx(math.log(0.5))


def test_span_scores_tolerates_nonfinite_unselected_row():
    from transfer_measure import span_scores

    logits = torch.tensor([[0.0, 0.0], [0.0, 0.0], [math.nan, 0.0]], dtype=torch.float64)
    assert span_scores(logits, torch.tensor([0, 1, 0]), 2) == pytest.approx(math.log(0.5))


@pytest.mark.parametrize(
    "logits,ids,start",
    [
        (torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.long), 1),
        (torch.zeros((4, 3)), torch.tensor([0, 1, 2, 0]), 0),
        (torch.zeros((4, 3)), torch.tensor([0, 1, 2, 0]), -1),
        (torch.zeros((4, 3)), torch.tensor([0, 1, 2, 0]), 4),
        (torch.zeros((4, 3)), torch.tensor([0, 1, 2, 0]), 5),
        (torch.tensor([[0.0, 0.0], [math.nan, 0.0], [0.0, 0.0]]), torch.tensor([0, 1, 0]), 2),
        (torch.tensor([[0.0, 0.0], [math.inf, 0.0], [0.0, 0.0]]), torch.tensor([0, 1, 0]), 2),
    ],
)
def test_span_scores_rejects_invalid(logits, ids, start):
    from transfer_measure import span_scores

    with pytest.raises(ValueError):
        span_scores(logits, ids, start)


def test_plan_counts_and_floors():
    from transfer_study import plan

    for n in (750, 900):
        out = plan(n, _rates())
        calls = 18000 + 14 * n
        assert set(out) == {"wall", "cpu", "calls"}
        assert isinstance(out["calls"], int) and out["calls"] == calls
        assert isinstance(out["wall"], float) and out["wall"] == pytest.approx(
            600.0 + calls * 0.220
        )
        assert isinstance(out["cpu"], float) and out["cpu"] == pytest.approx(600.0 + calls * 0.120)


def test_plan_mixed_rates():
    from transfer_study import plan

    n = 800
    rates = {
        "trace": {"wall": 0.5, "cpu": 0.01},
        "span": {"wall": 0.1, "cpu": 0.2},
        "timed": {"wall": 0.3, "cpu": 0.05},
    }
    trace_c, span_c, timed_c = 14400 + 2 * n, 3600, 12 * n
    out = plan(n, rates)
    assert out["calls"] == trace_c + span_c + timed_c
    assert out["wall"] == pytest.approx(600.0 + trace_c * 0.65 + span_c * 0.220 + timed_c * 0.39)
    assert out["cpu"] == pytest.approx(600.0 + trace_c * 0.120 + span_c * 0.26 + timed_c * 0.120)


@pytest.mark.parametrize("bad_n", [740, 910, 755, 0, -10])
def test_plan_rejects_invalid_n(bad_n):
    from transfer_study import plan

    with pytest.raises(ValueError):
        plan(bad_n, _rates())


@pytest.mark.parametrize(
    "rates",
    [
        {k: {"wall": 0.1, "cpu": 0.1} for k in ("trace", "timed")},
        {**_rates(0.1, 0.1), "trace": {"wall": 0.1}},
        {**_rates(0.1, 0.1), "span": {"wall": math.nan, "cpu": 0.1}},
        {**_rates(0.1, 0.1), "timed": {"wall": 0.1, "cpu": math.inf}},
        {**_rates(0.1, 0.1), "trace": {"wall": -0.1, "cpu": 0.1}},
    ],
)
def test_plan_rejects_invalid_rates(rates):
    from transfer_study import plan

    with pytest.raises(ValueError):
        plan(800, rates)


def test_contrasts_gaps_and_zero():
    from transfer_report import contrasts

    out = contrasts(
        {
            "bf16": [1.0, 0.75, 0.5, 0.5],
            "loop": [0.5, 0.25, 0.5, 0.75],
            "rtn": [0.25, 0.5, 0.25, 0.25],
        },
        {"bf16": [0.1, 0.2, 0.3, 0.4], "loop": [0.5, 0.2, 0.1, 0.0], "rtn": [0.1, 0.1, 0.1, 0.1]},
        {
            "bf16": [0.25, 0.25, 0.25, 0.25],
            "loop": [0.0, 0.5, 0.0, 0.5],
            "rtn": [0.75, 0.5, 0.25, 0.0],
        },
        {"bf16": [1.0, 1.0, 0.0, 0.0], "loop": [0.0, 1.0, 0.0, 1.0], "rtn": [1.0, 0.0, 1.0, 0.0]},
    )
    assert set(out) == {"loop", "rtn"}
    assert set(out["loop"]) == set(out["rtn"]) == {"accuracy", "B", "second", "cloze"}
    expected = {
        "loop": {"accuracy": 0.75, "B": 0.4, "second": 0.0, "cloze": 1.0},
        "rtn": {"accuracy": 0.0, "B": 0.2, "second": 0.5, "cloze": 1.0},
    }
    for v, vals in expected.items():
        for k, exp in vals.items():
            assert out[v][k] == pytest.approx(exp)
    same = {v: [0.5, 0.625, 0.5, 0.375] for v in ("bf16", "loop", "rtn")}
    zero = contrasts(same, same, same, same)
    assert all(
        zero[v][k] == pytest.approx(0.0)
        for v in ("loop", "rtn")
        for k in ("accuracy", "B", "second", "cloze")
    )
