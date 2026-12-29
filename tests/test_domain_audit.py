"""Independent units are questions/documents, never repeats or text windows."""

import pytest

from domains import item, windows
from domain_report import compare, eligible, validate_pass


def test_official_integer_answers_are_checked_before_inference():
    row = dict(
        type="add",
        prompt="Question: What is 12 + 38?\nAnswer:",
        choices=["49", "50", "60", "40"],
        answer="50",
        level=1,
    )
    assert item("math", row)["gold"] == 1
    for change in (dict(answer="49"), dict(choices=["50"] * 4)):
        with pytest.raises(ValueError):
            item("math", row | change)
    swapped = row | dict(prompt="Question: What is 38 + 12?\nAnswer:")
    assert item("math", row)["group"] == item("math", swapped)["group"]


@pytest.mark.parametrize("length", [1, 255, 256, 257, 480, 481, 1024])
def test_documents_covered_once(length):
    ids = list(range(length))
    seen = []
    for context, target in windows(ids):
        assert target and context == seen[-32:] and len(context) + len(target) <= 256
        seen.extend(target)
    assert seen == ids


def test_real_bytes_for_multibyte_text():
    assert item("text", dict(text="π", n_bytes=2))["prompt"] == "π"
    with pytest.raises(ValueError):
        item("text", dict(text="π", n_bytes=1))


def test_repeat_order_and_outcomes_are_enforced():
    a = dict(id=1, ms=11, outcome=2, tokens=5)
    b = dict(a, id=5)
    validate_pass([a, b], [dict(b, ms=2), a], [1, 5], [5, 1])
    for bad in ([a, b], [b], [b, dict(a, outcome=0)], [b, dict(a, ms=float("nan"))]):
        with pytest.raises(ValueError):
            validate_pass([a, b], bad, [1, 5], [5, 1])


def test_eligibility_uses_only_full_models_and_never_rounds_up():
    assert eligible("math", [0.36, 0.36, 0.36, 0.10], 0.25)
    assert not eligible("math", [0.36, 0.36, 0.34, 0.34], 0.25)
    assert not eligible("commonsense", [0.96, 0.6, 0.6, 0.7], 0.25)
    assert not eligible("reading", [0.61, 0.62, 0.62, 0.62], 0.64)
    assert eligible("code", [0.16, 0.26, 0.2, 0.1], 0)


def test_paired_rates_and_micro_bpb():
    result = compare([1, 0, 0], [0, 1, 1], [1, 1, 1])
    assert result["delta"] == pytest.approx(1 / 3)
    assert result["gained"] == 2 and result["lost"] == 1
    result = compare([4, 15], [3, 12], [2, 3], text=True)
    assert result["delta"] == pytest.approx(-4 / 5)


def test_deadline_covers_startup_and_whole_child(monkeypatch):
    import domain_study as runner
    from unittest.mock import Mock

    run = Mock()
    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner, "monotonic", lambda: 24)
    with pytest.raises(TimeoutError):
        runner.launch(["arm"], 24)
    run.assert_not_called()
    runner.launch(["arm"], 29)
    assert run.call_args.kwargs == {"timeout": 5, "check": True}


def test_crux_literal_never_evaluates_the_snippet():
    from domain_report import value, output_hash

    row = dict(code="def f(): raise AssertionError()", input="", output="['a']")
    q = item("code", row)
    assert q["prompt"].endswith("assert f() ==")
    r = dict(
        output=[55, 71, 23],
        outcome=output_hash(" ['a'] "),
        stop="newline",
        calls=3,
        tokens=3,
        positions=30,
    )
    assert value("code", q, r) == 1
    assert value("code", q, r | dict(outcome=output_hash("['a'] + []"))) == 0
    assert value("code", q, r | dict(output=[0] * 16, stop="limit", calls=16, tokens=16)) == 0


def test_development_gate_cannot_see_test_outcomes(monkeypatch):
    import domain_report as report

    def only_development(root, split):
        assert split == "dev"
        return dict(
            wall={"model": dict(overhead_s=1000.0)},
            tasks={
                "code": dict(eligible=False, arms={}),
                "math": dict(eligible=True, arms={"model": dict(mean_s=20.0)}),
            },
        )

    monkeypatch.setattr(report, "aggregate", only_development)
    plan = report.decide(None)
    assert plan["counts"]["code"] == 0 and plan["counts"]["math"] == 228
    assert plan["overhead_s"] == 1250


def test_other_tasks_and_reused_passage():
    r = dict(passage="Same", question="Is it?", answer=True)
    assert item("reading", r)["group"] == item("reading", r | dict(question="Is there?"))["group"]
    assert item("reading", r)["gold"] == 1
    assert item("logic", dict(input="One", answer=[6]))["gold"] == 5
    q = dict(ctx="Start", endings=["A", "B", "C", "D"], label="0", source_id="group")
    assert item("commonsense", q)["gold"] == 0
    with pytest.raises(ValueError):
        item("commonsense", q | dict(label="-1"))


def test_multitoken_scores_start_after_the_prompt(monkeypatch):
    from types import SimpleNamespace
    import torch
    from domain_measure import infer

    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda values, device: tensor(values))

    def predict(x, use_cache, logits_to_keep):
        assert not use_cache
        # At each position this toy model predicts the next larger token.
        scores = torch.nn.functional.one_hot((x + 1) % 7, num_classes=7).float() * 10
        return SimpleNamespace(logits=scores[:, -logits_to_keep:], past_key_values=None)

    encodings = {"what": [0, 1], " a": [2, 3], " b": [1, 4]}
    tok = SimpleNamespace(bos_token_id=None, encode=lambda s, add_special_tokens: encodings[s])
    result = infer(predict, tok, "math", dict(prompt="what", choices=["a", "b"]), {})
    assert result["outcome"] == 0 and result["scores"][0] > -0.01
    assert result["scores"][1] < -19 and result["positions"] == 6


def test_exploratory_text_subgroup_weights_bytes_and_ignores_repeats(monkeypatch, tmp_path):
    import json
    import domain_diagnostics as study

    monkeypatch.setattr(study, "OUT", tmp_path)
    monkeypatch.setattr(study, "ARMS", ["ouro3", "ouro4"])
    monkeypatch.setattr(study, "verify_admission", lambda root: {})
    monkeypatch.setattr(study, "aggregate", lambda *args: {})
    monkeypatch.setattr(study, "rows", lambda *args: [dict(source="wiki")] * 2)
    docs = {0: dict(prompt="π"), 1: dict(prompt="ABC")}
    monkeypatch.setattr(study, "panel", lambda *args: dict(text=docs))
    (tmp_path / "test").mkdir()
    (tmp_path / "test_summary.json").write_text("{}")
    for arm, loss in [("ouro3", 6), ("ouro4", 5)]:
        first = [
            dict(id=1, positions=1, calls=1, outcome=loss),
            dict(id=0, positions=1, calls=1, outcome=1),
        ]
        data = dict(tasks=dict(text=dict(passes=[first, first[:1]])))
        (tmp_path / "test" / (arm + ".json")).write_text(json.dumps(data))
    got = study.diagnostics(tmp_path)["text"]
    assert got["four_minus_three"]["delta"] == pytest.approx(-0.2)
    assert got["subgroups"]["wiki"] == dict(n=2, denominator=5, score=dict(ouro3=1.4, ouro4=1.2))
