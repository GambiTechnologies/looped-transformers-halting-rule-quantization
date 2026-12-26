"""Build disjoint, checkable inputs before any inference. See sources.sha256."""

from hashlib import sha256
import json
from pathlib import Path
from random import Random

import pyarrow.parquet as pq

SEED = 23123
RAW = Path(".cache/raw")
MANIFEST = Path("data/manifest.json")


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
        digits, want_carry = 2 + (i // 2) % 2, bool(i % 2)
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
            id=f"add-{split}-{i}",
            split=split,
            digits=digits,
            carry=carry,
            seed=seed,
            answer=answer,
            prompt=f"12 + 23 = 35\n{a} + {b} =",
        )


def gsm():
    # Independently solved from the questions in file order. Confirm with official labels.
    answers = {
        "train": [
            48 + 24,
            12 * 50 // 60,
            100 - 50 - 15 - 30,
            (120 - 12 - 24) // 2,
            3 * 2 * 2 * 52,
            10 + 18 + 7,
            2 * (16 + 8),
        ],
        "test": [
            (16 - 3 - 4) * 2,
            2 + 1,
            80000 * 3 // 2 - 50000,
            3 * 3 * 60,
            20 * 3 - 15 - 25,
            8 * (5 + 3),
            20 * (8 + 4 + 1),
            80 // 2 + 20 + 200 // 2,
        ],
    }
    demo = "Q: Natalia sold 48 clips in April and half as many in May. How many in total?\nA: 72\n"
    seen = set()
    for part, independent in answers.items():
        with (RAW / f"{part}.jsonl").open() as f:
            for i, expected in enumerate(independent):
                row = json.loads(next(f))
                answer = int(row["answer"].rsplit("#### ", 1)[1].replace(",", ""))
                q = " ".join(row["question"].split())
                if answer != expected or q.casefold() in seen:
                    raise ValueError(f"Duplicate or wrong answer in {part} {i}")
                seen.add(q.casefold())
                if part == "train" and i == 0:
                    continue
                split = "test" if part == "test" else ("debug" if i < 3 else "cal")
                yield dict(
                    task="gsm",
                    id=f"gsm-{part}-{i}",
                    split=split,
                    answer=answer,
                    prompt=f"{demo}Q: {q}\nA:",
                )


def build(tokenizer):
    seen = {(12, 23)}
    problems = list(gsm())
    for i, (split, n) in enumerate([("debug", 2), ("cal", 4), ("test", 8)]):
        problems.extend(additions(split, n, SEED + i, seen))
    for row in problems:
        row["ids"] = tokenizer.encode(row["prompt"], add_special_tokens=False)
        if not 0 < len(row["ids"]) <= 160:
            raise ValueError(row["id"])
    windows = []
    # Only store row IDs and hashes for WikiText. Preserve the source attribution.
    for part, length in [("train", 128), ("validation", 65)]:
        texts = pq.read_table(RAW / f"{part}.parquet", columns=["text"])["text"]
        order = list(range(len(texts)))
        Random(f"{SEED}-{part}").shuffle(order)
        used = 0
        for i in order:
            line = texts[i].as_py()
            if not line or len(line) < length:
                continue
            ids = tokenizer.encode(line, add_special_tokens=False)[:length]
            if len(ids) < length or tuple(ids[:64]) in seen:
                continue
            seen.add(tuple(ids[:64]))
            windows.append(
                dict(part=part, row=i, length=length, sha256=sha256(line.encode()).hexdigest())
            )
            used += 1
            if used == 8:
                break
        if used != 8:
            raise ValueError(part)
    return dict(seed=SEED, problems=problems, wiki=windows)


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
