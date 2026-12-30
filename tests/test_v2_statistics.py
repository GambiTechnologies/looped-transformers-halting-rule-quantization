import numpy as np
import pytest


def views(ids):
    return {(q, c, s): 0.0 for q in ids for c in range(4) for s in range(4)}


def test_exit_deltas_threshold_and_content_average():
    from v2_statistics import exit_deltas

    ref = views(["b", "a"])
    quant = ref.copy()
    for c in range(4):
        quant["a", c, 0] = 0.5 if c < 3 else 0.49
        ref["a", c, 1] = 0.5
        quant["b", c, 2] = 0.5
        ref["b", c, 2] = 0.5 if c < 2 else 0.0
    assert exit_deltas(ref, quant, 0.5) == {"a": [0.75, -1.0, 0.0, 0.0], "b": [0.0, 0.0, 0.5, 0.0]}


@pytest.mark.parametrize("case", ["mismatch", "missing_both", "extra_view", "nan", "inf"])
def test_exit_deltas_rejects_invalid_views(case):
    from v2_statistics import exit_deltas

    ref = views(["a"])
    quant = ref.copy()
    if case == "mismatch":
        del quant["a", 0, 0]
    elif case == "missing_both":
        del ref["a", 0, 0]
        del quant["a", 0, 0]
    elif case == "extra_view":
        ref["a", 4, 0] = quant["a", 4, 0] = 0.0
    elif case == "nan":
        ref["a", 0, 0] = float("nan")
    else:
        quant["a", 0, 0] = float("inf")
    with pytest.raises(ValueError):
        exit_deltas(ref, quant, 0.5)


def test_interaction_paired_bootstrap_and_sorted_ids():
    from v2_statistics import interaction

    deltas = {"z": [1, -1, 0, 0], "a": [0, 0, 1, -1], "m": [0.5, -0.5, -1, 0]}
    rows = np.array([deltas[k] for k in sorted(deltas)])
    quantities = np.column_stack(
        (rows[:, 0], rows[:, 1:].mean(axis=1), rows[:, 0] - rows[:, 1:].mean(axis=1), rows)
    )
    draws = np.random.default_rng(23123).integers(0, len(rows), (10000, len(rows)))
    ci = np.quantile(quantities[draws].mean(axis=1), [0.025, 0.975], axis=0)
    result = interaction(deltas)
    cells = [result["A"], result["R"], result["D"], *result["by_shift"]]
    for i, cell in enumerate(cells):
        assert cell["mean"] == pytest.approx(quantities[:, i].mean())
        assert cell["ci"] == pytest.approx(ci[:, i])
    assert result["replicated"] == (ci[0, 2] > 0)
    assert result["reversal"] == (ci[0, 2] > 0 and ci[0, 0] > 0 and ci[1, 1] < 0)


@pytest.mark.parametrize(
    ("row", "replicated", "reversal"),
    [
        ([1, -1, -1, -1], True, True),
        ([0, -1, -1, -1], True, False),
        ([1, 0, 0, 0], True, False),
        ([0, 0, 0, 0], False, False),
    ],
)
def test_interaction_decision_boundaries(row, replicated, reversal):
    from v2_statistics import interaction

    result = interaction({"id": row})
    assert result["replicated"] is replicated
    assert result["reversal"] is reversal


def test_interaction_rejects_empty():
    from v2_statistics import interaction

    with pytest.raises(ValueError):
        interaction({})


def test_transitions_counts_and_matrix():
    from v2_statistics import transitions

    ref = {"a": (1, 0, "x"), "b": (2, 1, "y"), "c": (4, 2, "z")}
    obs = {"a": (4, 0, "other"), "b": (2, 3, "y"), "c": (1, 1, "z")}
    result = transitions(obs, ref)
    assert result["depth_changes"] == 2
    assert result["answer_changes"] == 2
    assert result["matrix"] == [[0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]]
    with pytest.raises(ValueError):
        transitions({"a": obs["a"]}, ref)


@pytest.mark.parametrize(
    ("matched", "ci", "exact", "expected"),
    [
        (True, [0.021, 0.03], None, (True, True, True, False)),
        (True, [0.02, 0.03], None, (True, True, False, False)),
        (True, [0.0, 0.01], None, (True, False, False, True)),
        (True, [-0.02, 0.01], None, (True, False, False, False)),
        (True, [-0.01, 0.02], None, (True, False, False, False)),
        (True, [0.021, 0.03], [-0.01, 0.04], (True, False, False, False)),
        (False, [0.021, 0.03], None, (False, False, False, False)),
    ],
)
def test_verdict_strict_bounds_and_exact_envelope(matched, ci, exact, expected):
    from v2_statistics import verdict

    effect = {
        "n": 100,
        "wins": 10,
        "losses": 5,
        "gain": 0.05,
        "gain_ci": ci,
        "p": 0.1,
        "ratio": 1.0,
        "ratio_ci": [0.97, 1.03],
        "matched": matched,
    }
    result = verdict(effect, exact)
    assert (
        tuple(result[k] for k in ("matched", "advantage", "large_gain", "within_two")) == expected
    )
