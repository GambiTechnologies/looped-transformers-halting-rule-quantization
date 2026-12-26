"""Black-box checks for the small protocol APIs."""

import pytest

from analysis import pairs
from pilot import score, select
from quant import codes


def test_score_requires_a_complete_exact_signed_integer():
    assert score(" -27", True, -27)
    assert not score("-27", False, -27)
    assert not score("-27 and 3", True, -27)
    assert not score("27", True, -27)
    assert not score("answer: -27", True, -27)
    assert score("+1,200", True, 1200)
    assert not score("1,2", True, 12)


def test_select_uses_budget_tolerance_accuracy_speed_then_stable_order():
    rows = [
        {"value": "first", "accuracy": 0.80, "ms": 9.0},
        {"value": "faster", "accuracy": 0.80, "ms": 7.0},
        {"value": "over-budget", "accuracy": 0.90, "ms": 10.1},
        {"value": "outside-tolerance", "accuracy": 0.74, "ms": 5.0},
    ]
    assert select(rows, budget=10.0, full_acc=0.80) == (rows[1], True)
    tied = [dict(value="stable", accuracy=0.8, ms=7), dict(value="later", accuracy=0.8, ms=7)]
    assert select(tied, budget=10, full_acc=0.8) == (tied[0], True)


def test_select_marks_infeasible_and_keeps_best_in_budget_candidate():
    rows = [
        {"value": "low", "accuracy": 0.70, "ms": 4.0},
        {"value": "best", "accuracy": 0.74, "ms": 8.0},
        {"value": "too-slow", "accuracy": 0.90, "ms": 12.0},
    ]
    assert select(rows, budget=10, full_acc=0.80) == (rows[1], False)


def test_select_when_no_candidate_fits_budget_uses_fastest_for_diagnosis():
    rows = [
        {"value": "slow", "accuracy": 0.8, "ms": 12.0},
        {"value": "fast", "accuracy": 0.6, "ms": 11.0},
    ]
    assert select(rows, budget=10, full_acc=0.8) == (rows[1], False)


def test_pairs_counts_all_outcomes_and_regret_identity():
    got = pairs([True, True, False, False, True], [True, False, True, False, False])
    assert got == {
        "n": 5,
        "both_correct": 1,
        "both_wrong": 1,
        "harmful": 2,
        "beneficial": 1,
        "regret": pytest.approx(0.2),
    }
    assert got["regret"] == pytest.approx((got["harmful"] - got["beneficial"]) / got["n"])


@pytest.mark.parametrize("full,early", [([True], []), ([], [False])])
def test_pairs_rejects_unequal_denominators(full, early):
    with pytest.raises(ValueError):
        pairs(full, early)


def test_pairs_rejects_empty_inputs():
    with pytest.raises(ValueError):
        pairs([], [])


def test_codes_shape_dtype_metadata_and_constant_group():
    torch = pytest.importorskip("torch")
    weight = torch.full((2, 128), 3.25, dtype=torch.float32)
    q, meta = codes(weight)
    assert q.shape == weight.shape
    assert q.dtype == torch.uint8
    assert int(q.min()) >= 0 and int(q.max()) <= 15
    assert meta.shape == (1, 2, 2)
    assert meta.dtype == torch.bfloat16
    assert torch.isfinite(meta).all()
    # Constant groups should reconstruct their constant value under scale/midpoint metadata.
    scale, midpoint = meta[0, :, 0].float(), meta[0, :, 1].float()
    reconstructed = (q.float() - 8) * scale[:, None] + midpoint[:, None]
    assert torch.allclose(reconstructed, weight, atol=0.04, rtol=0)


def test_codes_moment_changes_weighted_fit_for_outlier_channel():
    torch = pytest.importorskip("torch")
    weight = torch.linspace(-1.0, 1.0, 256, dtype=torch.float32).reshape(2, 128)
    weight[0, 0] = 7.3
    moment = torch.ones(128, dtype=torch.float32)
    moment[0] = 100.0
    plain, plain_meta = codes(weight)
    weighted, weighted_meta = codes(weight, moment=moment)

    def weighted_error(q, meta):
        scale = meta[:, :, 0].float().repeat_interleave(128, dim=0).T
        midpoint = meta[:, :, 1].float().repeat_interleave(128, dim=0).T
        error = ((q.float() - 8) * scale + midpoint - weight).square()
        return (error * moment[None, :]).sum()

    assert weighted_error(weighted, weighted_meta) <= weighted_error(plain, plain_meta) + 1e-5
