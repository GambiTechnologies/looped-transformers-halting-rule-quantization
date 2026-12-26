"""Expanded pilot keeps the old sample isolated and enforces the new denominators."""

from collections import Counter
import json
from pathlib import Path

import pytest

import data
from pilot import summarize_candidate
from run import ROOT


def test_extended_design():
    original = json.loads(Path("data/manifest.json").read_text())
    assert ROOT == Path("results/extended")
    assert data.MANIFEST == Path("data/extended.json")
    new = json.loads(data.MANIFEST.read_text())
    assert new["wiki"] == original["wiki"]
    rows = new["problems"]
    assert len(rows) == len({r["id"] for r in rows}) == len({tuple(r["ids"]) for r in rows}) == 454
    assert all(0 < len(r["ids"]) <= 160 for r in rows)
    seen = set()
    for r in original["problems"] + rows:
        if r["task"] == "add":
            left, _, right, _ = r["prompt"].splitlines()[-1].split()
            a, b = map(int, (left, right))
            key = tuple(sorted((a, b)))
            assert (a + b, r["carry"]) == data.column_sum(a, b) == (r["answer"], r["carry"])
        else:
            key = r["prompt"].split("Q: ")[-1].casefold()
        assert key not in seen
        seen.add(key)
    for split, n in (("debug", 2), ("cal", 75), ("test", 150)):
        items = [r for r in rows if r["split"] == split]
        assert Counter(x["task"] for x in items) == {"add": n, "gsm": n}
        if split != "debug":
            counts = Counter((r["digits"], r["carry"]) for r in items if r["task"] == "add")
            assert set(counts) == {(d, c) for d in (3, 4) for c in (False, True)}
            assert max(counts.values()) - min(counts.values()) <= 1
        for r in items:
            if r["task"] == "gsm":
                assert r["id"].startswith("gsm-test-" if split == "test" else "gsm-train-")
                assert r["prompt"].startswith("Give only the integer answer.\n")


def test_calibration_requires_all_distinct_problems_and_both_repeats():
    rows = [
        dict(id=str(i), repeat=j, ms=1 + j, depths=[3], text="7", ended=True, correct=i < 50)
        for i in range(75)
        for j in range(2)
    ]
    s = summarize_candidate(rows, 3)
    assert s["accuracy"] == pytest.approx(2 / 3) and s["ms"] == 1.5
    with pytest.raises(ValueError):
        summarize_candidate(rows[:-2], 3)
    with pytest.raises(ValueError):
        summarize_candidate(rows[:-1] + [rows[-2]], 3)
