"""Deterministic ARC partitions, pinned sources and verified choice mappings."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import pyarrow.parquet as pq

from data import SEED, digest

REVISION = "210d026faf9955653af8916fad021475a3f00453"
ROOT = Path(".cache/arc")
MANIFEST = Path("data/arc.json")
SIZES = {"debug": 12, "dev": 150, "fit": 1800, "val": 600, "test": 3000}
LETTERS = "ABCD"
LIMIT = 224


def render(question, choices):
    options = "\n".join(f"{k}. {v}" for k, v in zip(LETTERS, choices, strict=True))
    return f"The following is a multiple choice science question.\n\n{question}\n{options}\nAnswer:"


def normalize(text):
    return " ".join(text.split())


def choice_ids(tok):
    ids = []
    for letter in LETTERS:
        tokens = tok.encode(" " + letter, add_special_tokens=False)
        if len(tokens) != 1 or tok.decode(tokens) != " " + letter:
            raise ValueError("Expected a single answer token")
        ids.extend(tokens)
    if len(set(ids)) != 4:
        raise ValueError("Overlapping answer tokens")
    return ids


def prepare(row):
    labels, answers = row["choices"]["label"], row["choices"]["text"]
    if len(labels) != 4 or len(answers) != 4:
        return None
    texts = [normalize(text) for text in answers]
    if not all(texts) or len({x.casefold() for x in texts}) != 4:
        return None
    if len(set(labels)) != 4 or row["answerKey"] not in labels:
        raise ValueError(f"Invalid ARC key {row['id']}")
    label = labels.index(row["answerKey"])
    if dict(zip(labels, texts, strict=True))[row["answerKey"]] != texts[label]:
        raise ValueError("Option identity changed")
    return texts, label


def build(tok):
    ids = choice_ids(tok)
    used, seen, skipped = set(), set(), Counter()
    sources = {
        Path(f): h
        for h, f in (line.split() for line in Path("arc.sha256").read_text().splitlines())
    }
    pools = {}
    for group in ("train", "validation", "test"):
        for level in ("Easy", "Challenge"):
            path = ROOT / f"{level}-{group}.parquet"
            if digest(path) != sources[path]:
                raise ValueError(f"Source drift {path}")
            stage = "test" if group == "test" else "development"
            pool = pools.setdefault((stage, level), [])
            for row in pq.read_table(path, use_threads=False).to_pylist():
                question = normalize(row["question"])
                key = question.casefold()
                opt = prepare(row)
                if not question or opt is None:
                    skipped[f"{group}-{level}-options"] += 1
                    continue
                texts, label = opt
                prompt = render(question, texts)
                tokens = tok.encode(prompt, add_special_tokens=False)
                if len(tokens) > LIMIT:
                    skipped[f"{group}-{level}-length"] += 1
                    continue
                if key in seen or row["id"] in used:
                    skipped[f"{group}-{level}-duplicate"] += 1
                    continue
                used.add(row["id"])
                seen.add(key)
                pool.append(
                    dict(
                        id=row["id"],
                        source=group,
                        stratum=level,
                        question=question,
                        choices=texts,
                        label=label,
                        tokens=len(tokens),
                        prompt=prompt,
                    )
                )
    sizes = {f"{s}-{t}": len(rows) for (s, t), rows in pools.items()}
    for (stage, level), pool in pools.items():
        Random(f"{SEED}-ARC-{stage}-{level}").shuffle(pool)
    records = []
    for split, n in SIZES.items():
        for level, count in (("Easy", 2 * n // 3), ("Challenge", n // 3)):
            pool = pools["test" if split == "test" else "development", level]
            if len(pool) < count:
                raise ValueError(f"Insufficient {split} {level} in {sizes}")
            sample = [pool.pop() for _ in range(count)]
            # Group similar lengths for balanced timing blocks. No sorting on answers.
            sample.sort(key=lambda r: (r["tokens"], r["id"]))
            for i, r in enumerate(sample):
                prefix = tok.encode(r["prompt"], add_special_tokens=False)
                for letter, token in zip(LETTERS, ids):
                    if tok.encode(
                        r["prompt"] + " " + letter, add_special_tokens=False
                    ) != prefix + [token]:
                        raise ValueError("Choice changes prompt tokenization")
                r.update(
                    split=split,
                    block=f"{split}-{level}-{i // 10}",
                    sha256=sha256(r["prompt"].encode()).hexdigest(),
                )
                records.append(r)
    meta = dict(
        seed=SEED,
        revision=REVISION,
        max_tokens=LIMIT,
        choice_ids=ids,
        eligible=sizes,
        exclusions=dict(skipped),
        sizes=SIZES,
        items=[
            {k: v for k, v in r.items() if k not in ("question", "choices", "prompt")}
            for r in records
        ],
    )
    return meta, records


def rotated(row):
    texts = row["choices"][1:] + row["choices"][:1]
    return dict(
        row, choices=texts, prompt=render(row["question"], texts), label=(row["label"] - 1) % 4
    )


if __name__ == "__main__":
    from transformers import AutoTokenizer
    from data import verify_sources

    verify_sources()
    manifest, _ = build(AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True))
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    print(manifest["eligible"], manifest["sizes"], manifest["choice_ids"])
