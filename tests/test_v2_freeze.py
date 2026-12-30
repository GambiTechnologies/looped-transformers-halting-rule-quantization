"""CPU-only pre-publication safeguards for the V2 freeze and report."""

from copy import deepcopy
import json

import pytest

import arc2_report
import v2_design
import v2_report
import v2_study


@pytest.fixture
def decisions(tmp_path, monkeypatch):
    monkeypatch.setattr(v2_design, "FIT", tmp_path)
    monkeypatch.setattr(v2_design, "_hash_inputs", lambda: {})
    admitted = {
        "transfer": list(v2_study.NATIVE),
        "refit": [2.0, 0.2, 0.3],
        "controls": {"fixed": 2, "mix": None},
        "eligible_sources": {"native": list(v2_study.NATIVE)},
    }
    result = {f"24-{v}": deepcopy(admitted) for v in ("bf16", "loop", "rtn", "gptq")}
    result["48-bf16"] = {"transfer": None, "refit": None, "controls": None, "eligible_sources": {}}
    for variant in ("loop", "rtn", "gptq"):
        result[f"48-{variant}"] = {
            "go": False,
            "reason": "same-size BF16 transfer unavailable",
            "transfer": None,
        }

    def write():
        (tmp_path / "decisions.json").write_text(json.dumps(result))

    return result, write


def test_build_measures_unavailable_bf16_full_only(decisions):
    _, write = decisions
    write()
    design = v2_design.build()
    assert set(design["arms"]) == {"24-bf16", "24-loop", "24-rtn", "24-gptq", "48-bf16"}
    assert design["arms"]["48-bf16"]["plans"] == {"full": ["bf16", "fixed", 4]}
    assert design["arms"]["48-bf16"]["mix"] == {}


def test_build_rejects_consistent_drift_from_native(decisions):
    values, write = decisions
    for variant in ("bf16", "loop", "rtn", "gptq"):
        values[f"24-{variant}"]["transfer"] = [2.0, 0.4, 0.6]
    write()
    with pytest.raises(ValueError):
        v2_design.build()


@pytest.mark.parametrize("field", ["transfer", "refit", "eligible_sources"])
def test_build_rejects_enabled_first_exit(decisions, field, monkeypatch):
    values, write = decisions
    if field == "transfer":
        # Match the source so rejection isolates the enabled first cutoff.
        monkeypatch.setattr(v2_study, "NATIVE", [0.5, *v2_study.NATIVE[1:]])
        for variant in ("bf16", "loop", "rtn", "gptq"):
            values[f"24-{variant}"][field][0] = 0.5
    elif field == "eligible_sources":
        values["24-bf16"][field]["native"][0] = 0.5
    else:
        values["24-rtn"][field][0] = 0.5
    write()
    with pytest.raises(ValueError):
        v2_design.build()


def test_canonical_reports_sorted_switch_ids_without_correctness(monkeypatch):
    monkeypatch.setattr(arc2_report, "read", lambda _: {"choice_ids": [330, 331, 332, 333]})
    items = {ident: {"block": ident, "label": 0, "stratum": "SciQ"} for ident in ("z", "a", "m")}
    observations = {
        "full": {ident: (4, 0) for ident in items},
        "transfer": {"z": (2, 1), "a": (3, 0), "m": (4, 1)},
    }
    rows = [
        {
            "repeat": rep,
            "id": ident,
            "arm": arm,
            "depth": depth,
            "choice": choice,
            "top": 330,
            "ms": 10.0,
        }
        for arm, values in observations.items()
        for ident, (depth, choice) in values.items()
        for rep in range(3)
    ]
    comparison = v2_report.canonical(items, {"24-bf16": rows})["comparisons"][
        "24-bf16/transfer - 24-bf16/full"
    ]
    assert comparison["depth_change_ids"] == ["a", "z"]
    assert comparison["answer_change_ids"] == ["m", "z"]
    assert all("correct" not in key.lower() for key in comparison)
    assert all(
        not isinstance(value, dict) or not (set(value) & set(items))
        for value in comparison.values()
    )


@pytest.fixture
def switch_panel(monkeypatch):
    monkeypatch.setattr(arc2_report, "read", lambda _: {"choice_ids": [330, 331, 332, 333]})
    items = {
        ident: {"block": ident, "label": 0, "stratum": "SciQ"} for ident in ("z", "a", "m", "b")
    }
    choices = {
        "24-bf16": {
            "full": [0, 1, 0, 1],
            "transfer": [1, 0, 0, 1],
            "refit": [0, 1, 1, 0],
            "fixed": [1, 1, 0, 0],
            "mix": [0, 0, 1, 1],
        },
        "24-rtn": {"full": [1, 0, 0, 1], "transfer": [0, 1, 1, 0]},
    }
    timings = {
        key: [
            {
                "repeat": rep,
                "id": ident,
                "arm": arm,
                "depth": 4,
                "choice": choice,
                "top": 330,
                "ms": 10.0,
            }
            for arm, values in arms.items()
            for ident, choice in zip(items, values, strict=True)
            for rep in range(3)
        ]
        for key, arms in choices.items()
    }
    return items, timings


def test_private_switches_cover_canonical_comparisons_using_repeat_zero(switch_panel):
    items, timings = switch_panel
    comparisons = v2_report.canonical(items, timings)["comparisons"]
    expected = {}
    for name, comparison in comparisons.items():
        left, right = name.split(" - ")

        def choices(side):
            key, arm = side.split("/")
            return {
                row["id"]: row["choice"]
                for row in timings[key]
                if row["arm"] == arm and row["repeat"] == 0
            }

        a, b = choices(left), choices(right)
        expected[name] = {
            "harmful_ids": sorted(
                i for i in items if b[i] == items[i]["label"] and a[i] != items[i]["label"]
            ),
            "beneficial_ids": sorted(
                i for i in items if a[i] == items[i]["label"] and b[i] != items[i]["label"]
            ),
        }
        assert comparison["wins"] == len(expected[name]["beneficial_ids"])
        assert comparison["losses"] == len(expected[name]["harmful_ids"])
        assert "harmful_ids" not in comparison and "beneficial_ids" not in comparison
    # Only repeat zero is authoritative, even if later repeats differ.
    for rows in timings.values():
        for row in rows:
            if row["repeat"] != 0:
                row["choice"] = (row["choice"] + 1) % 4
    assert v2_report.private_switches(items, timings, comparisons) == expected


@pytest.mark.parametrize("count", ["wins", "losses"])
def test_private_switches_rejects_mismatched_counts(switch_panel, count):
    items, timings = switch_panel
    comparisons = v2_report.canonical(items, timings)["comparisons"]
    comparisons[next(iter(comparisons))][count] += 1
    with pytest.raises(ValueError):
        v2_report.private_switches(items, timings, comparisons)


def test_main_writes_private_switches_separately_and_immutably(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    private = {"key/arm - key/full": {"harmful_ids": ["a"], "beneficial_ids": ["z"]}}
    result = {
        "comparisons": {"key/arm - key/full": {"wins": 1, "losses": 1}},
        "label_effects": {"effects": {}, "paired": {}, "sensitivity": {}},
        "private_switches": private,
    }
    seen = []

    def analyze(root):
        seen.append(root)
        return deepcopy(result)

    monkeypatch.setattr(v2_report, "analyze", analyze)
    output = tmp_path / "report.json"
    switches = tmp_path / ".cache/v2/switches.json"
    args = ["input-dir", str(output)]
    v2_report.main(args)
    assert seen == [Path("input-dir")]
    assert json.loads(switches.read_text()) == private
    public = json.loads(output.read_text())
    assert "private_switches" not in public
    assert public["comparisons"] == result["comparisons"]
    original_public, original_private = output.read_bytes(), switches.read_bytes()
    v2_report.main(args)
    assert output.read_bytes() == original_public
    assert switches.read_bytes() == original_private
    result["comparisons"]["key/arm - key/full"]["wins"] = 2
    with pytest.raises(ValueError):
        v2_report.main(args)
    assert output.read_bytes() == original_public
    assert switches.read_bytes() == original_private
    result["comparisons"]["key/arm - key/full"]["wins"] = 1
    result["private_switches"]["key/arm - key/full"]["harmful_ids"] = ["b"]
    with pytest.raises(ValueError):
        v2_report.main(args)
    assert output.read_bytes() == original_public
    assert switches.read_bytes() == original_private
