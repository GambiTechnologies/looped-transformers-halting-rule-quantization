"""CPU-only contract tests for the pending V2 reporting modules."""

from copy import deepcopy

import pytest


def canonical_fixture():
    items = {str(i): dict(block=str(i), label=0, stratum="SciQ") for i in range(4)}
    choices = {
        "24-bf16": {"full": [0, 0, 0, 0], "transfer": [0, 0, 0, 1]},
        "24-rtn": {
            "full": [0, 0, 0, 1],
            "transfer": [1, 0, 0, 1],
            "refit": [0, 0, 1, 1],
            "fixed": [1, 1, 0, 1],
            "mix": [0, 1, 0, 1],
        },
        "48-rtn": {"full": [0, 0, 1, 1], "transfer": [0, 1, 1, 1]},
    }
    timings = {}
    for key, arms in choices.items():
        timings[key] = [
            dict(
                repeat=rep,
                id=ident,
                arm=arm,
                depth=4 if arm == "full" else 2,
                choice=values[int(ident)],
                top=330,
                ms=base + offset,
            )
            for arm, values in arms.items()
            for ident in items
            for rep, offset in enumerate((9, 0, 2))
            for base in [10 + int(ident)]
        ]
    return items, timings


def test_canonical_directions_medians_and_sparse(monkeypatch):
    import arc2_report
    import v2_report
    import v2_statistics

    monkeypatch.setattr(arc2_report, "read", lambda _: {"choice_ids": [330, 331, 332, 333]})
    items, timings = canonical_fixture()
    result = v2_report.canonical(items, timings)
    assert result["summary"]["24-rtn"]["transfer"]["ms"] == pytest.approx(13.5)
    obs, times = {}, {}
    for key, rows in timings.items():
        for row in rows:
            name = key + "/" + row["arm"]
            obs.setdefault(name, {})[row["id"]] = (row["depth"], row["choice"], row["top"])
            times.setdefault(name, {})[row["id"]] = 12 + int(row["id"])
    comparisons = result["comparisons"]
    pairs = [
        ("24-rtn/transfer", "24-rtn/full"),
        ("24-rtn/refit", "24-rtn/transfer"),
        ("24-rtn/transfer", "24-rtn/fixed"),
        ("24-rtn/refit", "24-rtn/mix"),
        ("24-bf16/full", "24-rtn/full"),
        ("24-rtn/transfer", "24-bf16/transfer"),
    ]
    for a, b in pairs:
        actual = comparisons[f"{a} - {b}"]
        expected = arc2_report.compare(items, obs, times, a, b)
        expected.pop("interpretation")
        for field, value in expected.items():
            assert actual[field] == value
        assert actual["sparse_interval"] is not None
        assert actual["verdict"] == v2_statistics.verdict(expected, expected["sparse_interval"])
        assert actual["transitions"] == v2_statistics.transitions(obs[a], obs[b])
    assert comparisons["24-bf16/full - 24-rtn/full"]["gain"] == 0.25
    assert comparisons["24-rtn/transfer - 24-rtn/full"]["gain"] == -0.25
    assert not any("48-bf16" in name for name in comparisons)
    assert not any("48-rtn/fixed" in name or "48-rtn/mix" in name for name in comparisons)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong_id", "unstable"])
def test_canonical_rejects_bad_measurements(fault):
    import v2_report

    items, timings = canonical_fixture()
    rows = timings["24-rtn"]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows.append(deepcopy(rows[0]))
    elif fault == "wrong_id":
        rows[0]["id"] = "unknown"
    else:
        rows[0]["choice"] = 3
    with pytest.raises(ValueError):
        v2_report.canonical(items, timings)


def test_analyze_audits_before_any_key_access(monkeypatch, tmp_path):
    import v2_holdout
    import v2_report

    class AuditFailed(Exception):
        pass

    def fail(root):
        assert root == tmp_path
        raise AuditFailed

    monkeypatch.setattr(v2_holdout, "audit", fail)
    # No data or key files exist: audit must be the first operation.
    with pytest.raises(AuditFailed):
        v2_report.analyze(tmp_path)


def test_original_option_mapping():
    import v2_effects

    for j in range(4):
        for c in range(4):
            for s in range(4):
                assert v2_effects.original(j, c, s) == (j - s + c) % 4


def shift_fixture():
    ids = ["q0", "q1"]
    traces, decisions = {}, {}
    for key in ("24-bf16", "24-rtn", "24-loop", "48-bf16", "48-rtn"):
        variant = key.split("-", 1)[1]
        traces[key] = {}
        decisions[key] = dict(transfer=[1.1, 0.5, 1.1], eligible_sources={"same": [1.1, 0.5, 1.1]})
        for ident in ids:
            for c in range(4):
                for s in range(4):
                    view = ident if c == s == 0 else f"{ident}/{c}/{s}"
                    # BF16 never exits at 2; rtn exits only at shift 0;
                    # loop exits at every shift. 48-rtn never exits at 2.
                    exit_two = (key == "24-rtn" and s == 0) or key == "24-loop"
                    traces[key][variant, view] = dict(
                        variant=variant,
                        choices=[0] * 4,
                        top=[330] * 4,
                        native=[0, float(exit_two), 0, 0],
                    )
    return ids, traces, decisions


def test_label_effects_shifts_paired_and_sensitivity():
    import v2_effects

    ids, traces, decisions = shift_fixture()
    result = v2_effects.label_effects(ids, traces, decisions)
    primary = result["primary"]
    assert primary == result["effects"]["24-rtn"]
    assert primary["A"]["mean"] == pytest.approx(1)
    assert primary["R"]["mean"] == pytest.approx(0)
    assert primary["D"]["mean"] == pytest.approx(1)
    assert [x["mean"] for x in primary["by_shift"]] == pytest.approx([1, 0, 0, 0])
    assert primary["D"]["ci"] == pytest.approx([1, 1])
    assert primary["replicated"] and not primary["reversal"]
    assert result["paired"]["24-rtn - 24-loop"]["D"]["mean"] == pytest.approx(1)
    assert result["paired"]["24-rtn - 48-rtn"]["D"]["mean"] == pytest.approx(1)
    assert result["sensitivity"]["24-rtn"]["same"] == primary
    assert "24-loop - 48-loop" not in result["paired"]


def test_label_effects_rejects_incomplete_views():
    import v2_effects

    ids, traces, decisions = shift_fixture()
    del traces["24-rtn"]["rtn", "q0/1/2"]
    with pytest.raises(ValueError):
        v2_effects.label_effects(ids, traces, decisions)
