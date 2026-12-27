import pytest

import energy2_budget as b


def test_energy2_budget_ceiling():
    assert sum(b.forecast(stage, [(0.08, 0.08)], True)[0] for stage in b.CAPS) == pytest.approx(
        27658.8
    )
    assert b.forecast("session1", [(0.08, 0.08)], False)[0] == pytest.approx(35184 * 0.22 + 350)
    assert b.forecast("cal", [(0.08, 0.08), (0.3, 0.11)], True)[0] > b.CAPS["cal"][0]
    for rates in ([], [(0.2, float("nan"))], [(0, 1)]):
        with pytest.raises(ValueError):
            b.forecast("cal", rates, True)


def test_energy2_budget_admission(monkeypatch, tmp_path):
    monkeypatch.setattr(b, "ROOT", tmp_path)
    with pytest.raises((RuntimeError, ValueError, FileNotFoundError)):
        b.accounting("cal")
    assert b.CAPS == {
        "probe": (2600, 2800),
        "cal": (4400, 4650),
        "session1": (10700, 11200),
        "session2": (10700, 11200),
    }


def test_counter_drives_forecast(monkeypatch, tmp_path):
    monkeypatch.setattr(b, "ROOT", tmp_path)
    (tmp_path / "probe").mkdir()
    (tmp_path / "probe/decision.json").write_text('{"tick_s":0.4}')
    monkeypatch.setattr(b, "_active_rate", lambda path: (0.08, 0.08))
    monkeypatch.setattr(b, "_rate", lambda *args: (0.08, 0.08))
    assert b.estimate("cal") == b.forecast("cal", [(0.08, 0.08)], True)
