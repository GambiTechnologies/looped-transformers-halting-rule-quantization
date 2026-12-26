import json
import random


from confirm import blend, match, pick_prompt
from confirm_data import DATA
from data import MANIFEST, PILOT_MANIFEST, column_sum


def row(x, ms, acc):
    return dict(value=x, ms=ms, accuracy=acc)


def test_match_rejects_fast_winners_and_keeps_unchanged_ties():
    transfer = row(0.2, 400, 0.25)
    fast = row(0.1, 380, 0.7)
    same = row(0.21, 410, 0.25)
    best = row(0.22, 412, 0.3)
    assert match([fast, same, transfer], transfer) == transfer
    assert match([fast, same, transfer, best], transfer) == best


def test_bracket_fixed_allocations_are_seeded_without_answers():
    fixed = [row(i, i * 100, 0.6) for i in range(1, 5)]
    ids = list(map(str, range(100)))
    alloc = blend(fixed, 260, ids, "native")
    assert set(alloc) == set(ids)
    assert list(alloc.values()).count(3) == 60
    assert list(alloc.values()).count(2) == 40
    random.Random(44).shuffle(ids)
    assert blend(fixed, 260, ids, "native") == alloc
    assert blend(fixed, 40, ids, "native") is None
    assert set(blend(fixed, 400, ids, "native").values()) == {4}


def test_prompt_selection_uses_correctness_then_completion():
    examples = {"a": [(False, False), (True, True)], "b": [(True, True), (False, True)]}
    assert pick_prompt(examples) == "b"
    examples["c"] = examples["b"]
    assert pick_prompt(examples) == "b"
    examples["a"][0] = (True, True)
    assert pick_prompt(examples) == "a"


def test_fresh_splits_and_checks():
    manifest = json.loads(DATA.read_text())
    assert len(manifest["problems"]) == 768
    assert len({p["id"] for p in manifest["problems"]}) == 768
    for task, counts in (("gsm", [4, 40, 100, 400]), ("add", [4, 0, 60, 160])):
        for split, n in zip(("debug", "prompt", "cal", "test"), counts):
            assert sum(r["task"] == task and r["split"] == split for r in manifest["problems"]) == n
    seen = set()
    for path in (PILOT_MANIFEST, MANIFEST, DATA):
        for item in json.loads(path.read_text())["problems"]:
            if item["task"] == "gsm":
                q = (
                    item["question"]
                    if "question" in item
                    else item["prompt"].split("Q: ")[-1].removesuffix("\nA:")
                )
                key = q.casefold()
            else:
                a, _, b, _ = item["prompt"].splitlines()[-1].split()
                key = tuple(sorted((int(a), int(b))))
                assert column_sum(*key) == (item["answer"], item["carry"])
            assert key not in seen
            seen.add(key)
