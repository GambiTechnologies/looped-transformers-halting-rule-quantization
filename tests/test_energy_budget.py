import pytest
from energy_budget import forecast, require_receipt


def test_energy_budget_forecast():
    with pytest.raises(ValueError):
        forecast("panel", [])
    wall, cpu = forecast("panel", [(0.01, 0.01)])
    assert (wall, cpu) == pytest.approx((11168 * 0.22 + 300, (11168 * 0.22 + 300) * 1.05))
    assert forecast("panel", [(0.4, 0.1)])[0] == pytest.approx(11168 * 0.52 + 300)
    assert forecast("probe", [(0.01, 0.01)])[0] == pytest.approx(2560 * 0.22 + 396)
    with pytest.raises(ValueError):
        forecast("panel", [(float("nan"), 0.1)])


def test_energy_budget_no_receipt(tmp_path):
    with pytest.raises((RuntimeError, ValueError, FileNotFoundError)):
        require_receipt(tmp_path)
