"""Deterministic CPU-only V2 SciQ panel and private prompt exports."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from random import Random

import pyarrow.parquet as pq

import transfer_data
from arc2_data import near_duplicates
from arc_data import LETTERS, LIMIT, choice_ids, normalize, render
from data import SEED as V1_SEED, digest

SEED = "23123-v2-sciq"
V1_MANIFEST = Path("data/transfer_panel.json")
V1_SHA256 = "585c6db432c53a7cc40fdeb2df7d0688ed89bd9d2f910ca43381fb216a24fd28"
MANIFEST = Path("data/v2_panel.json")
EXPORT_DIR = Path(".cache/v2")
ID_PATTERN = re.compile(r"train-\d+\Z")
ORDER_REFERENCE = transfer_data.ORDER_REFERENCE


def verified_train(root, tok):
    """Verify only the eligible SciQ train pool, screening duplicates across all sources."""
    root = Path(root)
    pin = json.loads(Path("data/transfer_sources.json").read_text())
    if not pin.get("revision") or pin.get("rows") != {
        "train": 11679,
        "validation": 1000,
        "test": 1000,
    }:
        raise ValueError("Invalid SciQ source pin")
    raw = {}
    questions = []
    for split in ("train", "validation", "test"):
        path = root / "raw" / f"{split}.parquet"
        if digest(path) != pin["sha256"][split]:
            raise ValueError(f"Source drift {path}")
        rows = pq.read_table(path, use_threads=False).to_pylist()
        if len(rows) != pin["rows"][split]:
            raise ValueError(f"Source row count drift {path}")
        if split == "train":
            raw = rows
        for i, row in enumerate(rows):
            question = row.get("question")
            if isinstance(question, str) and normalize(question):
                questions.append((f"{split}-{i}", question))
    for line in Path("arc.sha256").read_text().splitlines():
        checksum, filename = line.split()
        path = Path(filename)
        if digest(path) != checksum:
            raise ValueError(f"Source drift {path}")
        rows = pq.read_table(path, columns=["question"], use_threads=False).to_pylist()
        for i, row in enumerate(rows):
            question = row.get("question")
            if isinstance(question, str) and normalize(question):
                questions.append((f"ARC:{filename}:{i}", question))
    pairs = near_duplicates(
        [dict(id=ident, split=ident, question=normalize(question)) for ident, question in questions]
    )
    duplicates = {ident for pair in pairs for _, ident in pair[:2]}

    letter_ids = choice_ids(tok)
    skipped = Counter()
    pool = []
    for i, row in enumerate(raw):
        ident = f"train-{i}"
        fields = [
            row.get(key)
            for key in ("question", "correct_answer", "distractor1", "distractor2", "distractor3")
        ]
        if not all(isinstance(value, str) and normalize(value) for value in fields):
            skipped["train:malformed"] += 1
            continue
        question, *choices = map(normalize, fields)
        if len({choice.casefold() for choice in choices}) != 4:
            skipped["train:choices"] += 1
            continue
        if any(ORDER_REFERENCE.search(value) for value in [question, *choices]) or any(
            re.fullmatch(r"\(?[a-d]\)?\s+(?:and|or)\s+\(?[a-d]\)?", value, re.I)
            for value in choices
        ):
            skipped["train:order"] += 1
            continue
        if ident in duplicates:
            skipped["train:duplicate"] += 1
            continue
        original_answer = choices[0]
        Random(f"{V1_SEED}-option-{ident}").shuffle(choices)
        gold = choices.index(original_answer)
        if choices[gold] != normalize(row["correct_answer"]):
            raise ValueError("Answer identity changed")
        prompts = list(transfer_data.views(question, choices))
        if prompts[0][2] != render(question, choices):
            raise ValueError("Template drift")
        for content_shift, label_shift, prompt in prompts:
            lines = prompt.splitlines()[-5:-1]
            expected = (
                LETTERS[transfer_data.answer_index(gold, content_shift, label_shift)]
                + ". "
                + original_answer
            )
            if expected not in lines:
                raise ValueError("Displayed key changed")
        tokenized = [tok.encode(prompt, add_special_tokens=False) for _, _, prompt in prompts]
        if any(len(tokens) > LIMIT for tokens in tokenized):
            skipped["train:length"] += 1
            continue
        valid = all(
            tok.encode(prompt + " " + letter, add_special_tokens=False) == tokens + [token]
            for (_, _, prompt), tokens in zip(prompts, tokenized, strict=True)
            for letter, token in zip(LETTERS, letter_ids, strict=True)
        )
        prefix_ids = tok.encode(transfer_data.cloze(question), add_special_tokens=False)
        for choice in choices:
            suffix_ids = tok.encode(" " + choice, add_special_tokens=False)
            if (
                not suffix_ids
                or tok.encode(
                    transfer_data.cloze(question) + " " + choice, add_special_tokens=False
                )
                != prefix_ids + suffix_ids
                or len(prefix_ids) + len(suffix_ids) > LIMIT
            ):
                valid = False
        if not valid:
            skipped["train:token_join_or_cloze_length"] += 1
            continue
        pool.append(
            dict(
                id=ident,
                question=question,
                choices=choices,
                gold=gold,
                prompt=prompts[0][2],
                tokens=len(tokenized[0]),
            )
        )

    v1 = json.loads(V1_MANIFEST.read_text())["manifest"]
    expected_counts = {
        key: value for key, value in v1["exclusions"].items() if key.startswith("train:")
    }
    if dict(skipped) != expected_counts or len(pool) != 11480:
        raise ValueError("V1 train eligibility drift")
    return pool, pin


def select(pool, excluded):
    """Select the canonical 900 and the nested 400 from eligible train rows."""
    if not isinstance(excluded, set) or any(not isinstance(x, str) for x in excluded):
        raise ValueError("excluded must be a set of string IDs")
    seen = set()
    eligible = []
    for row in pool:
        if not isinstance(row, dict):
            raise ValueError("Pool rows must be dictionaries")
        ident, tokens = row.get("id"), row.get("tokens")
        if not isinstance(ident, str) or not ID_PATTERN.fullmatch(ident):
            raise ValueError("Pool contains a non-train ID")
        if ident in seen:
            raise ValueError(f"Duplicate pool ID: {ident}")
        seen.add(ident)
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise ValueError(f"Invalid canonical token count for {ident}")
        if ident not in excluded:
            eligible.append(row)
    if len(eligible) < 900:
        raise ValueError("Fewer than 900 eligible train rows")
    eligible.sort(key=lambda row: row["id"])
    Random(SEED).shuffle(eligible)
    nested = {row["id"] for row in eligible[:400]}
    chosen = sorted(eligible[:900], key=lambda row: (row["tokens"], row["id"]))
    return chosen, nested


def _json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode()


def _write_stable(path, data):
    """Create an export from pre-serialized bytes after checking for drift."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing export drift: {path}")
        return sha256(data).hexdigest()
    with path.open("xb") as stream:
        stream.write(data)
    return sha256(data).hexdigest()


def build(root, tok):
    if digest(V1_MANIFEST) != V1_SHA256:
        raise ValueError("Pinned V1 manifest drift")
    v1 = json.loads(V1_MANIFEST.read_text())
    v1_manifest = v1["manifest"]
    v1_items = v1_manifest["items"]
    debug_ids = [item["id"] for item in v1_items if item.get("stage") == "debug"]
    if len(debug_ids) != 10 or any(not ID_PATTERN.fullmatch(ident) for ident in debug_ids):
        raise ValueError("Expected exactly 10 V1 debug train IDs")
    excluded = {
        item["id"]
        for item in v1_items
        if item.get("stage") in ("debug", "diagnostic", "test")
        and isinstance(item.get("id"), str)
        and ID_PATTERN.fullmatch(item["id"])
    }
    train, pin = verified_train(root, tok)
    if pin != v1_manifest["source"]:
        raise ValueError("V1 and current source pins differ")
    chosen, nested = select(train, excluded)

    canonical = []
    views = []
    keys = {}
    items = []
    for i, row in enumerate(chosen):
        ident = row["id"]
        block = f"v2-{i // 10}"
        prompt = row["prompt"]
        canonical_tokens = len(tok.encode(prompt, add_special_tokens=False))
        if canonical_tokens != row["tokens"]:
            raise ValueError(f"Canonical token drift: {ident}")
        canonical_sha = sha256(prompt.encode()).hexdigest()
        canonical.append(
            dict(
                id=ident, block=block, tokens=canonical_tokens, sha256=canonical_sha, prompt=prompt
            )
        )
        keys[ident] = row["gold"]
        items.append(
            dict(
                id=ident,
                nested=ident in nested,
                block=block,
                tokens=canonical_tokens,
                sha256=canonical_sha,
            )
        )
        if ident in nested:
            for content_shift, label_shift, view_prompt in transfer_data.views(
                row["question"], row["choices"]
            ):
                view_tokens = len(tok.encode(view_prompt, add_special_tokens=False))
                if view_tokens > transfer_data.LIMIT:
                    raise ValueError(f"View length drift: {ident}")
                lines = view_prompt.splitlines()[-5:-1]
                correct = transfer_data.answer_index(row["gold"], content_shift, label_shift)
                expected = transfer_data.LETTERS[correct] + ". " + row["choices"][row["gold"]]
                if expected not in lines:
                    raise ValueError(f"View answer identity drift: {ident}")
                views.append(
                    dict(
                        id=ident,
                        content_shift=content_shift,
                        label_shift=label_shift,
                        block=block,
                        tokens=view_tokens,
                        sha256=sha256(view_prompt.encode()).hexdigest(),
                        prompt=view_prompt,
                    )
                )
    if len(chosen) != 900 or len(nested) != 400 or len(views) != 6400:
        raise ValueError("Unexpected V2 selection size")
    if len({item["id"] for item in items}) != 900 or set(keys) != {item["id"] for item in items}:
        raise ValueError("V2 identity leakage or duplicate IDs")
    if any(
        "gold" in record or "choices" in record or "question" in record
        for record in canonical + views
    ):
        raise ValueError("Answer material leaked into prompt exports")

    canonical_path = EXPORT_DIR / "canonical.json"
    views_path = EXPORT_DIR / "views.json"
    keys_path = EXPORT_DIR / "keys.json"
    export_objs = {"canonical": canonical, "views": views, "keys": keys}
    export_paths = {"canonical": canonical_path, "views": views_path, "keys": keys_path}
    export_bytes = {name: _json_bytes(obj) for name, obj in export_objs.items()}
    export_hashes = {name: sha256(data).hexdigest() for name, data in export_bytes.items()}
    manifest = dict(
        seed=SEED,
        provenance={
            "dataset": pin,
            "v1_manifest_sha256": V1_SHA256,
            "tokenizer": ".cache/ouro",
            "selection": "verified_train from v2_data",
            "view_generator": "transfer_data.views",
        },
        exclusions={
            "v1_train_ids": sorted(excluded),
            "v1_filter_counts": v1_manifest["exclusions"],
        },
        exports={"sha256": export_hashes},
        items=items,
    )
    manifest_bytes = _json_bytes(manifest)
    stable_files = {**export_paths, "manifest": MANIFEST}
    stable_bytes = {**export_bytes, "manifest": manifest_bytes}
    for name, path in stable_files.items():
        if path.exists() and path.read_bytes() != stable_bytes[name]:
            raise ValueError(f"Existing export drift: {path}")
    for name, path in stable_files.items():
        _write_stable(path, stable_bytes[name])
    return manifest


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    result = build(EXPORT_DIR, tokenizer)
    print(
        len(result["items"]),
        "canonical rows",
        sum(item["nested"] for item in result["items"]),
        "nested",
    )
