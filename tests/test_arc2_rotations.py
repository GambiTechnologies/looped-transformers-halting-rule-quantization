import pytest
import arc2_diagnostics as d


def test_arc2_rotated_replicates():
    val = {str(i): dict(stratum="Easy" if i % 2 else "Challenge", label=i % 4) for i in range(8)}
    panels = []
    for j in range(4):
        panels.append(
            {
                (v, k): dict(id=k, variant=v, choices=[(p["label"] - j) % 4] * 4, top=[10] * 4)
                for v in ("loop", "bf16")
                for k, p in val.items()
            }
        )
        for k in val:
            panels[-1]["loop", k]["choices"][1] = 1
    r = d.diagnostics(val, panels, [10, 11, 12, 13])
    assert r["replicated"]
    for name in ("accuracy", "b_excess"):
        assert r["effects"][name]["estimate"] == pytest.approx(0.75)
        assert r["effects"][name]["lower"] == pytest.approx(0.75)
    panels[-1].pop(("loop", "1"))
    with pytest.raises(ValueError):
        d.diagnostics(val, panels, [10, 11, 12, 13])
