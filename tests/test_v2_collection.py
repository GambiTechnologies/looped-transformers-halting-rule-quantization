"""CPU-only integration checks for the key-free V2 holdout collector."""

from contextlib import contextmanager
from hashlib import sha256
import gc
import json
from pathlib import Path
import weakref

import pytest
import torch

import arc_policy
import arc_study
import v2_design
import v2_holdout
import v2_runtime


def _bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode()


def _panel(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    export = Path(".cache/v2")
    export.mkdir(parents=True)
    Path("data").mkdir()
    items, canonical, views = [], [], []
    for i in range(900):
        ident, block = f"train-{i}", f"v2-{i // 10}"
        prompt = f"Question {i}\nA. one\nB. two\nC. three\nD. four\nAnswer:"
        digest = sha256(prompt.encode()).hexdigest()
        items.append(dict(id=ident, nested=i < 400, block=block, tokens=10, sha256=digest))
        canonical.append(dict(id=ident, block=block, tokens=10, sha256=digest, prompt=prompt))
        if i < 400:
            for content_shift in range(4):
                for label_shift in range(4):
                    text = (
                        prompt
                        if (content_shift, label_shift) == (0, 0)
                        else (f"{prompt} view {content_shift} {label_shift}")
                    )
                    views.append(
                        dict(
                            id=ident,
                            content_shift=content_shift,
                            label_shift=label_shift,
                            block=block,
                            tokens=10,
                            sha256=sha256(text.encode()).hexdigest(),
                            prompt=text,
                        )
                    )
    hashes = {}
    for name, rows in [("canonical", canonical), ("views", views)]:
        data = _bytes(rows)
        (export / f"{name}.json").write_bytes(data)
        hashes[name] = sha256(data).hexdigest()
    Path(v2_design.PANEL).write_bytes(_bytes(dict(items=items, exports={"sha256": hashes})))
    return items


def test_export_hash_authenticates_whole_file(tmp_path, monkeypatch):
    items = _panel(tmp_path, monkeypatch)
    v2_holdout._view_problems(items)
    path = Path(".cache/v2/views.json")
    rows = json.loads(path.read_text())
    rows[1]["prompt"] += " changed"
    rows[1]["sha256"] = sha256(rows[1]["prompt"].encode()).hexdigest()
    path.write_bytes(_bytes(rows))
    with pytest.raises(ValueError):
        v2_holdout._view_problems(items)


def test_collect_and_audit_reject_tampered_timing(tmp_path, monkeypatch):
    items = _panel(tmp_path, monkeypatch)
    keys_path = tmp_path / ".cache/v2/keys.json"
    keys_path.write_text('{"dummy": "private"}')
    raw_path = tmp_path / ".cache/v2/raw/train.parquet"
    raw_path.parent.mkdir(parents=True)
    raw_path.write_bytes(b"synthetic private data")
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        resolved = path.resolve()
        if resolved == keys_path or (resolved.suffix == ".parquet" and "raw" in resolved.parts):
            raise AssertionError(f"private data accessed: {path}")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    key = "24-bf16"
    mix = {item["id"]: 1 + (i % 2) for i, item in enumerate(items)}
    design = {
        "items": items,
        "arms": {key: {"plans": {"fixed": ["bf16", "fixed", 4]}, "mix": mix}},
        "sessions": [[key], [key], [key]],
    }
    calls = []
    monkeypatch.setattr(v2_design, "verify", lambda: calls.append(True) or design)
    tok, tokens, samples = object(), object(), object()
    monkeypatch.setattr(v2_runtime, "resources", lambda: (tok, tokens, samples))
    weights_path = Path("results/v2/preflight-01/24-bf16/weights.json")
    weights_path.parent.mkdir(parents=True)
    weights = {"dummy": "pinned"}
    weights_path.write_bytes(_bytes(weights))
    previous = []

    class Model:
        pass

    @contextmanager
    def resident(layers, variant, tokenizer, sample_data):
        gc.collect()
        assert not previous or previous[-1]() is None
        assert (layers, variant, tokenizer, sample_data) == (24, "bf16", tok, samples)
        model = Model()
        previous.append(weakref.ref(model))
        yield (
            model,
            dict(weights=weights, load_s=0.1, conversion_s=0.0, conversion={}, parity={}, early={}),
        )
        del model

    monkeypatch.setattr(v2_runtime, "resident", resident)
    warmed = []

    def warm(model, tokenizer, choice_tokens, variant, plans):
        warmed.append({tuple(plan) for plan in plans.values()})
        return 0.01

    monkeypatch.setattr(v2_runtime, "warm", warm)

    def trace(model, tokenizer, choice_tokens, problem, variant):
        assert torch.is_inference_mode_enabled()
        return dict(
            id=problem["id"],
            variant=variant,
            native=[0.5] * 4,
            margin=[0.5] * 4,
            kl=[None, 0.0, 0.0, 0.0],
            top=[0] * 4,
            choices=[0] * 4,
            options=[[1.0, 0.0, 0.0, 0.0] for _ in range(4)],
        )

    def request(models, tokenizer, choice_tokens, problem, plan):
        assert torch.is_inference_mode_enabled()
        row = trace(None, tokenizer, choice_tokens, problem, plan[0])
        return arc_policy.replay(row, plan), 1.0

    monkeypatch.setattr(arc_study, "trace", trace)
    monkeypatch.setattr(arc_study, "request", request)
    root = Path("output")
    root.mkdir()
    v2_holdout._collect(root)
    assert calls and len(previous) == 3
    assert all({("bf16", "fixed", 1), ("bf16", "fixed", 2)} <= plans for plans in warmed)
    audited, traces, timings = v2_holdout.audit(root)
    assert audited == design
    assert key in traces and key in timings
    assert len(timings[key]) == 3 * len(items) * 2
    assert all((key.split("-", 1)[1], item["id"]) in traces[key] for item in items)
    files = list(root.rglob("*times.jsonl"))
    assert files
    path = files[0]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["depth"] = 5
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        v2_holdout.audit(root)
