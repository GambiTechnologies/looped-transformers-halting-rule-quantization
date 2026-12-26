"""Confirmatory data are pinned separately from the exploratory pilots."""

import json
from pathlib import Path
from random import Random

from data import MANIFEST, PILOT_MANIFEST, RAW, SEED, additions, verify_sources

FOLDER = Path("data/confirm")
DATA = FOLDER / "manifest.json"
PROMPTS = json.loads((FOLDER / "prompts.json").read_text())
CAL = {"gsm": 100, "add": 60}
TEST = {"gsm": 400, "add": 160}


def gsm(tokenizer):
    raw = {
        part: [json.loads(line) for line in (RAW / f"{part}.jsonl").read_text().splitlines()]
        for part in ("train", "test")
    }
    seen = {
        json.loads(line)["question"].casefold()
        for line in Path("data/gsm-blind.jsonl").read_text().splitlines()
    }
    seen.update(
        " ".join(r["question"].split()).casefold()
        for part, n in [("train", 7), ("test", 8)]
        for r in raw[part][:n]
    )
    blind = [json.loads(line) for line in (FOLDER / "questions.jsonl").read_text().splitlines()]
    checked = [
        line.split("\t", 2)
        for i in range(1, 9)
        for line in (FOLDER / f"check-{i}.tsv").read_text().splitlines()
    ]
    decisions = {}
    for line in (FOLDER / "adjudication.tsv").read_text().splitlines():
        key, published, solved, resolved, reason = line.split("\t")
        if not reason or key in decisions:
            raise ValueError(key)
        decisions[key] = (int(published), int(solved), int(resolved))
    chosen = []
    for part, n in (("train", 44 + CAL["gsm"]), ("test", TEST["gsm"])):
        order = list(range(len(raw[part])))
        Random(f"q123-confirm-{part}-{SEED}").shuffle(order)
        count = 0
        for i in order:
            q = " ".join(raw[part][i]["question"].split())
            if q.casefold() in seen:
                continue
            seen.add(q.casefold())
            if (
                max(
                    len(tokenizer.encode(t.format(question=q), add_special_tokens=False))
                    for t in PROMPTS.values()
                )
                > 224
            ):
                continue
            split = (
                "test"
                if part == "test"
                else "debug"
                if count < 4
                else "prompt"
                if count < 44
                else "cal"
            )
            chosen.append((f"gsm-{part}-{i}", q, split, raw[part][i]))
            count += 1
            if count == n:
                break
        if count != n:
            raise ValueError(part)
    for (key, q, split, row), b, (ident, answer, work) in zip(chosen, blind, checked, strict=True):
        if b != {"id": key, "question": q} or ident != key or not work.strip():
            raise ValueError(f"Blinded sample mismatch at {key}")
        official = int(row["answer"].rsplit("#### ", 1)[1].replace(",", ""))
        verified = int(answer)
        if verified != official:
            published, solved, verified_answer = decisions.pop(key)
            if (published, solved) != (official, verified):
                raise ValueError(key)
            verified = verified_answer
        yield dict(id=key, task="gsm", split=split, question=q, answer=verified, official=official)
    if decisions:
        raise ValueError("Stale adjudication")


def build(tokenizer):
    seen = {(12, 23)}
    for path in (PILOT_MANIFEST, MANIFEST):
        previous = json.loads(path.read_text())
        for r in previous["problems"]:
            if r["task"] == "add":
                a, _, b, _ = r["prompt"].splitlines()[-1].split()
                seen.add(tuple(sorted((int(a), int(b)))))
    problems = list(gsm(tokenizer))
    for i, (split, n) in enumerate([("debug", 4), ("cal", CAL["add"]), ("test", TEST["add"])]):
        for r in additions(split, n, SEED + 300 + i, seen):
            r["id"] = r["id"].replace("add-ext-", "add-confirm-")
            problems.append(r)
    return dict(seed=SEED, problems=problems, wiki=previous["wiki"])


def render(problem, name):
    if problem["task"] == "gsm":
        return dict(problem, prompt=PROMPTS[name].format(question=problem["question"]))
    return problem


if __name__ == "__main__":
    from transformers import AutoTokenizer

    verify_sources()
    manifest = build(AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True))
    DATA.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print(len(manifest["problems"]), "checked problems")
