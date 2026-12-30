"""CPU regression coverage for the V2 panel export contract."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import pytest

import transfer_data
import transfer_study
import v2_data
from arc_data import LETTERS, render


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode())


def test_v2_panel_exports_and_rejects_drift(tmp_path, monkeypatch):
    pin = json.loads(Path("data/transfer_panel.json").read_text())
    old_ids = {item["id"] for item in pin["manifest"]["items"]}
    debug_ids = {item["id"] for item in pin["manifest"]["items"] if item["stage"] == "debug"}
    ids = [f"train-{i}" for i in range(11679) if f"train-{i}" not in old_ids][:920]
    ids += sorted(debug_ids)
    tok = FakeTokenizer()
    rows = {}
    for i, ident in enumerate(ids):
        question = f"Question {ident}?"
        choices = [f"Choice {ident} {j}" for j in range(4)]
        prompt = render(question, choices)
        rows[ident] = dict(
            id=ident,
            question=question,
            choices=choices,
            gold=i % 4,
            prompt=prompt,
            tokens=len(tok.encode(prompt, add_special_tokens=False)),
        )
    monkeypatch.setattr(
        v2_data,
        "verified_train",
        lambda root, tokenizer: (list(rows.values()), pin["manifest"]["source"]),
        raising=False,
    )
    export_dir = tmp_path / "exports"
    monkeypatch.setattr(v2_data, "EXPORT_DIR", export_dir)
    monkeypatch.setattr(v2_data, "MANIFEST", tmp_path / "manifest.json")
    v2_data.build(tmp_path, tok)

    canonical = json.loads((export_dir / "canonical.json").read_text())
    views = json.loads((export_dir / "views.json").read_text())
    keys = json.loads((export_dir / "keys.json").read_text())
    assert isinstance(canonical, list) and len(canonical) == 900
    assert isinstance(views, list) and len(views) == 6400
    assert isinstance(keys, dict)
    canonical_ids = {row["id"] for row in canonical}
    assert len(canonical_ids) == 900
    assert canonical_ids.isdisjoint(old_ids)
    assert set(keys) == canonical_ids
    for row in canonical:
        assert set(row) == {"id", "block", "prompt", "tokens", "sha256"}
        source = rows[row["id"]]
        assert row["prompt"] == source["prompt"]
        assert row["tokens"] == len(tok.encode(row["prompt"], add_special_tokens=False))
        assert row["sha256"] == sha256(row["prompt"].encode()).hexdigest()
        assert keys[row["id"]] == source["gold"]
    counts = Counter(row["id"] for row in views)
    assert len(counts) == 400 and set(counts) <= canonical_ids
    assert set(counts.values()) == {16}
    shifts = set()
    canonical_by_id = {row["id"]: row for row in canonical}
    for row in views:
        assert set(row) == {
            "id",
            "content_shift",
            "label_shift",
            "prompt",
            "tokens",
            "block",
            "sha256",
        }
        ident, c, label = row["id"], row["content_shift"], row["label_shift"]
        assert (ident, c, label) not in shifts
        shifts.add((ident, c, label))
        assert c in range(4) and label in range(4)
        source = rows[ident]
        expected = dict(
            ((a, b), prompt)
            for a, b, prompt in transfer_data.views(source["question"], source["choices"])
        )
        assert row["prompt"] == expected[c, label]
        assert row["block"] == canonical_by_id[ident]["block"]
        assert row["tokens"] == len(tok.encode(row["prompt"], add_special_tokens=False))
        assert row["sha256"] == sha256(row["prompt"].encode()).hexdigest()
        answer = source["choices"][source["gold"]]
        assert (
            f"{LETTERS[(source['gold'] - c + label) % 4]}. {answer}" in row["prompt"].splitlines()
        )

    (export_dir / "canonical.json").write_text("[]\n")
    with pytest.raises((ValueError, RuntimeError)):
        v2_data.build(tmp_path, tok)


def test_v1_input_fingerprint():
    inputs = json.loads(Path("results/transfer/debug/inputs.json").read_text())
    assert transfer_study.fingerprint() == inputs["hashes"]
