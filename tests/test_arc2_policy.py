import pytest
import arc2_policy as p


def test_arc2_fit_ties_and_sentinel():
    fit = {str(i): dict(tokens=3, label=int(i >= 2)) for i in range(4)}
    traces = {
        ("bf16", k): dict(
            variant="bf16", choices=[2, 1, 3, 0], native=[0.01, 0.1 * int(k) + 0.1, 0.8, 1]
        )
        for k in fit
    }
    costs = dict(cuts=[], costs=dict(bf16_fixed=[[1, 2, 3, 10]], bf16_gate=[[1, 4, 6, 10]]))
    plans, audit = p.finalists(fit, traces, costs, "bf16")
    assert len(plans) == 1
    v, rule, (disabled, two, three) = next(iter(plans.values()))
    assert v == "bf16" and rule == "native" and disabled == three == 2
    assert two == pytest.approx(0.202)
    assert audit["unique"] < 2601
    costs["costs"]["bf16_gate"] = [[1] * 4]
    assert p.finalists(fit, traces, costs, "bf16")[0] == {}


def test_arc2_select_bounds():
    m = {
        a: dict(ms=t, correct=n)
        for a, t, n in [("full", 100, 3), ("g1", 65, 3), ("g2", 75, 3), ("g3", 75.01, 4)]
    }
    assert p.winner(m, ["g1", "g2", "g3"]) == "g1"
    m["transfer_native"] = dict(ms=75, correct=4)
    assert p.winner(m, ["g1", "g2", "g3"], {"g1": 4, "g2": 0, "g3": 1}) is None
    assert p.winner(m, ["g1", "g2", "g3"], {"g1": 4, "g2": 1, "g3": 1}) == "g2"
