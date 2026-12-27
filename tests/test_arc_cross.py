import pytest
from arc_cross import crossed


def test_swap():
    rows = [
        dict(id="a", label=0, bf16=[0, 2, 2, 2], loop=[0, 2, 0, 0], b=1, t=2, r=3),
        dict(id="b", label=1, bf16=[0, 2, 2, 1], loop=[1, 2, 2, 2], b=2, t=1, r=1),
    ]
    x = crossed(rows)
    assert x["n"] == 2 and x["depth_changed"] == 2
    assert x["gate_on_loop"]["wins"] == x["gate_on_loop"]["losses"] == 1
    assert x["gate_on_bf16"]["losses"] == 1 and x["gate_on_bf16"]["wins"] == 0
    assert x["weight_at_b"]["gain"] == x["overall"]["gain"] == 0
    assert x["weight_at_t"]["gain"] == x["interaction"] == 0.5
    assert x["refit"]["wins"] == x["recoverable"] == 1
    with pytest.raises(ValueError):
        crossed(rows + rows)
    with pytest.raises(ValueError):
        crossed([dict(rows[0], b=0)])
