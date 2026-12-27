import pytest

from energy2_diagnostic import ROOT, diagnostic, integrate


def test_clipped_energy_in_joules():
    # Linear ramp from 0 W at 0 s to 10 W at 10 s, with uneven sampling.
    samples = [{"t": t, "mw": t * 1000} for t in (0, 2, 3, 10)]
    assert integrate(samples, 1, 5) == [(0.0, 0.0), (1, 1.5), (2, 4.0), (4, 12.0)]
    with pytest.raises(ValueError):
        integrate(samples, 1, 11)


def test_preserved_load_disagreement():
    result, figure = diagnostic()
    assert result["idle-before"]["relative_gap"] < 0.001
    assert result["transition-1"]["counter_j"] == pytest.approx(1104.443)
    assert result["transition-1"]["power_j"] == pytest.approx(2587.812)
    assert result["last_15s"]["power_w"] == pytest.approx(125.53, abs=0.005)
    assert result["last_15s"]["counter_w"] == pytest.approx(52.52, abs=0.005)
    assert (ROOT / "probe.svg").read_text() == figure
