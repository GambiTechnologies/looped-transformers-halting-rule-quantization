"""Build disjoint, checkable inputs before any inference. See sources.sha256."""

from hashlib import sha256
import json
from pathlib import Path
from random import Random

import pyarrow.parquet as pq

SEED = 23123
RAW = Path(".cache/raw")
PILOT_MANIFEST = Path("data/manifest.json")
MANIFEST = Path("data/extended.json")
CAL_PER_TASK = 75
TEST_PER_TASK = 150
LABELS = [Path("data/gsm-" + name + ".tsv") for name in ("train", "a", "b")]
BLIND = Path("data/gsm-blind.jsonl")
ADJUDICATION = Path("data/adjudication.tsv")


def digest(path):
    with open(path, "rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_sources():
    for line in Path("sources.sha256").read_text().splitlines():
        expected, filename = line.split()
        if digest(filename) != expected:
            raise ValueError(f"Source mismatch: {filename}")


def column_sum(a, b):
    carry = answer = 0
    multiplier = 1
    carries = False
    while a or b or carry:
        carry, digit = divmod(a % 10 + b % 10 + carry, 10)
        carries |= bool(carry)
        answer += digit * multiplier
        multiplier *= 10
        a, b = a // 10, b // 10
    return answer, carries


def additions(split, n, seed, seen):
    rng = Random(seed)
    for i in range(n):
        digits, want_carry = 3 + (i // 2) % 2, bool(i % 2)
        while True:
            a, b = rng.sample(range(10 ** (digits - 1), 10**digits), 2)
            answer, carry = column_sum(a, b)
            if answer != a + b:
                raise ValueError("Addition oracle disagreement")
            key = tuple(sorted((a, b)))
            if key not in seen and carry == want_carry:
                seen.add(key)
                break
        yield dict(
            task="add",
            id=f"add-ext-{split}-{i}",
            split=split,
            digits=digits,
            carry=carry,
            seed=seed,
            answer=answer,
            prompt=f"12 + 23 = 35\n{a} + {b} =",
        )


def gsm(tokenizer):
    """Reproduce blinded selection without looking at labels, then require agreement."""
    demo = (
        "Give only the integer answer.\n"
        "Q: Natalia sold 48 clips in April and half as many in May. How many in total?\nA: 72\n"
    )
    raw = {
        part: [json.loads(line) for line in (RAW / f"{part}.jsonl").read_text().splitlines()]
        for part in ("train", "test")
    }
    excluded = {"train": 7, "test": 8}
    seen = {
        " ".join(r["question"].split()).casefold()
        for part, n in excluded.items()
        for r in raw[part][:n]
    }
    chosen = []
    for part, count in (("train", CAL_PER_TASK + 2), ("test", TEST_PER_TASK)):
        indices = list(range(excluded[part], len(raw[part])))
        Random(f"q123-expanded-{part}-{SEED}").shuffle(indices)
        taken = 0
        for i in indices:
            row = raw[part][i]
            question = " ".join(row["question"].split())
            if question.casefold() in seen:
                continue
            seen.add(question.casefold())
            prompt = f"{demo}Q: {question}\nA:"
            if len(tokenizer.encode(prompt, add_special_tokens=False)) > 160:
                continue
            split = "test" if part == "test" else ("debug" if taken < 2 else "cal")
            chosen.append((f"gsm-{part}-{i}", question, split, prompt, row))
            taken += 1
            if taken == count:
                break
        if taken != count:
            raise ValueError("Insufficient eligible questions")
    if [dict(id=k, question=q) for k, q, *_ in chosen] != [
        json.loads(line) for line in BLIND.read_text().splitlines()
    ]:
        raise ValueError("Blinded question drift")
    labels = [s.split("\t", 2) for path in LABELS for s in path.read_text().splitlines()]
    decisions = {}
    for line in ADJUDICATION.read_text().splitlines():
        ident, published, blind, resolved, note = line.split("\t")
        if ident in decisions or not note:
            raise ValueError(ident)
        decisions[ident] = int(published), int(blind), int(resolved)
    for (key, _, split, prompt, row), (label_id, answer, rationale) in zip(
        chosen, labels, strict=True
    ):
        official = int(row["answer"].rsplit("#### ", 1)[1].replace(",", ""))
        if key != label_id or not rationale.strip():
            raise ValueError(f"Independent check failed for {key}")
        resolved = int(answer)
        if resolved != official:
            old, independent, resolved = decisions.pop(key)
            if (old, independent) != (official, int(answer)):
                raise ValueError(f"Unexpected disagreement for {key}")
        yield dict(
            task="gsm", id=key, split=split, answer=resolved, official=official, prompt=prompt
        )
    if decisions:
        raise ValueError("Stale decisions")


def build(tokenizer):
    pilot = json.loads(PILOT_MANIFEST.read_text())
    seen = {(12, 23)}
    for p in pilot["problems"]:
        if p["task"] == "add":
            a, _, b, _ = p["prompt"].splitlines()[-1].split()
            seen.add(tuple(sorted((int(a), int(b)))))
    problems = list(gsm(tokenizer))
    for i, (split, n) in enumerate([("debug", 2), ("cal", CAL_PER_TASK), ("test", TEST_PER_TASK)]):
        problems.extend(additions(split, n, SEED + 100 + i, seen))
    for row in problems:
        row["ids"] = tokenizer.encode(row["prompt"], add_special_tokens=False)
        if not 0 < len(row["ids"]) <= 160:
            raise ValueError(row["id"])
    return dict(seed=SEED, problems=problems, wiki=pilot["wiki"])


def windows(tokenizer, manifest, part):
    text = pq.read_table(RAW / f"{part}.parquet", columns=["text"])["text"]
    for w in manifest["wiki"]:
        if w["part"] == part:
            line = text[w["row"]].as_py()
            if sha256(line.encode()).hexdigest() != w["sha256"]:
                raise ValueError(w)
            yield tokenizer.encode(line, add_special_tokens=False)[: w["length"]]


if __name__ == "__main__":
    from transformers import AutoTokenizer

    verify_sources()
    tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    manifest = build(tok)
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print(len(manifest["problems"]), "problems", len(manifest["wiki"]), "WikiText windows")
