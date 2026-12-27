"""CPU-only source audit. Export only allowlisted features to each inference stage."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

import arc_data as arc
from data import digest
from run import write

CACHE = Path(".cache/arc2")
AUDIT = Path("data/arc2_audit.json")
FIELDS = ("id", "stratum", "block", "tokens", "sha256")


def near_duplicates(records):
    """Exact set Jaccard on lowercased question word trigrams, retaining cross-split pairs."""
    index = defaultdict(list)
    sizes = {}
    pairs = []
    for row in records:
        words = row["question"].casefold().split()
        grams = {tuple(words[i : i + 3]) for i in range(max(1, len(words) - 2))}
        common = Counter(k for g in grams for k in index[g])
        current = row["split"], row["id"]
        for previous, n in sorted(common.items()):
            union = sizes[previous] + len(grams) - n
            if previous[0] != current[0] and n * 10 >= 9 * union:
                pairs.append([list(previous), list(current), n / union])
        sizes[current] = len(grams)
        for g in grams:
            index[g].append(current)
    return pairs


def prompt_row(p, include_prompt=True):
    out = {k: p[k] for k in FIELDS}
    if include_prompt:
        out["prompt"] = p["prompt"]
    if p["split"] != "test":
        out["label"] = p["label"]
    return out


def verify_position(p, raw, j, tok, ids):
    """Independently check rendered position against original label and source text."""
    labels = raw["choices"]["label"]
    text = [" ".join(x.split()) for x in raw["choices"]["text"]]
    order = [(i + j) % 4 for i in range(4)]
    lines = [f"{'ABCD'[i]}. {text[src]}" for i, src in enumerate(order)]
    question = " ".join(raw["question"].split())
    expected = "\n".join(
        ["The following is a multiple choice science question.", "", question, *lines, "Answer:"]
    )
    if (
        p["prompt"] != expected
        or labels[order[p["label"]]] != raw["answerKey"]
        or p["choices"] != [text[i] for i in order]
    ):
        raise ValueError("Question, key or rotation drift")
    prefix = tok.encode(expected, add_special_tokens=False)
    for letter, token in zip("ABCD", ids, strict=True):
        if tok.encode(expected + " " + letter, add_special_tokens=False) != prefix + [token]:
            raise ValueError("Choice boundary")
    return dict(p, tokens=len(prefix), sha256=sha256(expected.encode()).hexdigest())


def export(tok):
    meta, records = arc.build(tok)
    if meta != json.loads(arc.MANIFEST.read_text()):
        raise ValueError("Frozen ARC manifest mismatch")
    sources = {}
    for line in Path("arc.sha256").read_text().splitlines():
        checksum, path = line.split()
        if digest(path) != checksum:
            raise ValueError("Source checksum")
        s, g = Path(path).stem.split("-")
        for row in pq.read_table(path, use_threads=False).to_pylist():
            key = (s, g, row["id"])
            if key in sources:
                raise ValueError("Ambiguous ARC ID")
            sources[key] = row
    buckets = defaultdict(list)
    positional = []
    for p in records:
        split = p["split"]
        raw = sources[p["stratum"], p["source"], p["id"]]
        if verify_position(p, raw, 0, tok, meta["choice_ids"]) != p:
            raise ValueError("Prompt metadata drift")
        if split == "dev":
            continue
        buckets[split].append(prompt_row(p))
        if split == "test":
            buckets["schedule"].append(prompt_row(p, False))
        if split == "val":
            if re.search(
                r"\b(?:both|either|choices?|options?|answers?) [A-D]\b|\b(?:all|none) of the above\b",
                " ".join(p["choices"]),
                re.I,
            ):
                positional.append(p["id"])
            for j in range(1, 4):
                p = verify_position(arc.rotated(p), raw, j, tok, meta["choice_ids"])
                buckets[f"order{j}"].append(prompt_row(p))
    CACHE.mkdir(exist_ok=True)
    hashes = {}
    for name, rows in buckets.items():
        path = CACHE / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        hashes[name] = digest(path)
    audit = dict(
        manifest=digest(arc.MANIFEST),
        choice_ids=meta["choice_ids"],
        hashes=hashes,
        counts={k: len(v) for k, v in buckets.items()},
        checked=len(records),
        max_tokens={k: max(r["tokens"] for r in v) for k, v in buckets.items()},
        near_duplicates=near_duplicates(records),
        possible_order_references=positional,
    )
    if AUDIT.exists():
        if json.loads(AUDIT.read_text()) != audit:
            raise ValueError("Audit drift")
    else:
        write(AUDIT, audit)
    print("Verified", audit["checked"], "questions and 1800 rotations")


def load(name):
    audit = json.loads(AUDIT.read_text())
    path = CACHE / f"{name}.jsonl"
    if digest(path) != audit["hashes"][name]:
        raise ValueError("Prompt file changed")
    rows = {}
    expected = set(FIELDS)
    if name != "schedule":
        expected.add("prompt")
    if name not in ("schedule", "test"):
        expected.add("label")
    for line in path.read_text().splitlines():
        p = json.loads(line)
        if set(p) != expected or p["id"] in rows:
            raise ValueError("Unexpected fields or duplicate")
        rows[p["id"]] = p
    if len(rows) != audit["counts"][name]:
        raise ValueError("Incomplete panel")
    return rows


if __name__ == "__main__":
    from transformers import AutoTokenizer
    from data import verify_sources

    verify_sources()
    export(AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True))
