"""CPU integration coverage for fit collection and offline replay."""

from contextlib import contextmanager
import json
from pathlib import Path

import pytest

import arc_policy
import arc_study
import v2_fit
import v2_runtime
from transformers import AutoTokenizer


def _panel(name):
    return {
        f"{name}-{i}": {
            "id": f"{name}-{i}",
            "block": f"{name}-{i // 2}",
            "stratum": "Easy" if i < 4 else "Challenge",
            "tokens": 10 + i,
            "label": i % 4,
        }
        for i in range(8)
    }


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_collect_audit_and_reject_corrupt_receipt(tmp_path, monkeypatch):
    tokenizer = object()
    model = object()
    panels = tuple(_panel(name) for name in ("dev", "fit", "val"))
    loaded = []
    monkeypatch.setattr(v2_runtime, "resources", lambda: (tokenizer, None, None))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(v2_fit, "_problems", lambda *args: panels)

    @contextmanager
    def resident(layers, variant, tok, samples):
        weights = json.loads(
            Path(f"results/v2/preflight-01/{layers}-{variant}/weights.json").read_text()
        )
        loaded.append((layers, variant))
        yield model, {"weights": weights}

    monkeypatch.setattr(v2_runtime, "resident", resident)
    monkeypatch.setattr(v2_runtime, "warm", lambda *args: {})

    def trace_panel(out, models, tok, tokens, problems, name):
        variant = next(iter(models))
        rows = []
        for problem in problems.values():
            choice = problem["label"]
            rows.append(
                dict(
                    id=problem["id"],
                    variant=variant,
                    native=[0.5] * 4,
                    margin=[0.5] * 4,
                    kl=[None, 0.0, 0.0, 0.0],
                    top=[choice] * 4,
                    choices=[choice] * 4,
                    options=[[int(i == choice) for i in range(4)] for _ in range(4)],
                )
            )
        _write_rows(out / f"{name}-traces.jsonl", rows)
        return {(variant, row["id"]): row for row in rows}

    def measure(out, models, tok, tokens, problems, plans, traces, name, repeats):
        rows = []
        for repeat, key, arm in arc_study.schedule(problems, plans, repeats, name):
            plan = plans[arm]
            depth, choice, top = arc_policy.replay(traces[plan[0], key], plan)
            rows.append(
                dict(
                    repeat=repeat,
                    id=key,
                    arm=arm,
                    depth=depth,
                    choice=choice,
                    top=top,
                    ms=[1.0, 2.0, 2.8, 4.0][depth - 1],
                )
            )
        _write_rows(out / f"{name}-times.jsonl", rows)
        return rows, arc_policy.summarize(rows, problems, plans, repeats)

    monkeypatch.setattr(arc_study, "trace_panel", trace_panel)
    monkeypatch.setattr(arc_study, "measure", measure)
    decisions = v2_fit.collect(tmp_path)
    expected = {
        (layers, variant) for layers in (24, 48) for variant in ("bf16", "loop", "rtn", "gptq")
    }
    assert set(decisions) == {f"{layers}-{variant}" for layers, variant in expected}
    assert set(loaded) == expected
    assert v2_fit.audit(tmp_path) == decisions

    receipt = tmp_path / "24-bf16" / "val-times.jsonl"
    rows = [json.loads(line) for line in receipt.read_text().splitlines()]
    rows[0]["depth"] = 5
    _write_rows(receipt, rows)
    with pytest.raises(ValueError):
        v2_fit.audit(tmp_path)
