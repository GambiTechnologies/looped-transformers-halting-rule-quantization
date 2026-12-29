"""Deterministic, source-verified SciQ transfer panels."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

from arc_data import LETTERS, LIMIT, normalize, choice_ids, render
from arc2_data import near_duplicates
from data import SEED, digest

SPLITS = ("train", "validation", "test")
ORDER_REFERENCE = re.compile(
    r"\b(?:all|none|both|either|neither|any|one|two|three) of the (?:above|below)\b"
    r"|\b(?:the )?(?:above|below) (?:answers?|choices?|options?|statements?)\b"
    r"|\b(?:answers?|choices?|options?|statements?)\s*(?:\([a-d]\)|[a-d]\b)"
    r"|\b(?:both|either|neither)\s+\(?[a-d]\)?\s+(?:and|or)\s+\(?[a-d]\)?\b",
    re.I,
)


def views(question, choices):
    """Yield the independent left rotations of content and displayed labels."""
    if len(choices) != 4:
        raise ValueError("Expected four choices")
    for content_shift in range(4):
        for label_shift in range(4):
            lines = [
                f"{LETTERS[(i + label_shift) % 4]}. {choices[(i + content_shift) % 4]}"
                for i in range(4)
            ]
            prompt = (
                "The following is a multiple choice science question.\n\n"
                + question
                + "\n"
                + "\n".join(lines)
                + "\nAnswer:"
            )
            yield content_shift, label_shift, prompt


def answer_index(gold, content_shift, label_shift):
    if gold not in range(4) or content_shift not in range(4) or label_shift not in range(4):
        raise ValueError("Expected indices and shifts from 0 to 3")
    return (gold - content_shift + label_shift) % 4


def test_size(eligible_count):
    size = min(900, eligible_count // 10 * 10)
    if size < 750:
        raise ValueError("Fewer than 750 eligible test questions")
    return size


def cloze(question):
    return f"The following is a science question.\n\n{question}\nAnswer:"


def build(root, tok):
    import pyarrow.parquet as pq

    root = Path(root)
    pin_path = Path("data/transfer_sources.json")
    pin = json.loads(pin_path.read_text())
    if not pin.get("revision") or pin.get("rows") != {
        "train": 11679,
        "validation": 1000,
        "test": 1000,
    }:
        raise ValueError("Invalid SciQ source pin")
    raw = {}
    questions = []
    for split in SPLITS:
        path = root / "raw" / f"{split}.parquet"
        if digest(path) != pin["sha256"][split]:
            raise ValueError(f"Source drift {path}")
        raw[split] = pq.read_table(path, use_threads=False).to_pylist()
        if len(raw[split]) != pin["rows"][split]:
            raise ValueError(f"Source row count drift {path}")
        for i, row in enumerate(raw[split]):
            q = row.get("question")
            if isinstance(q, str) and normalize(q):
                questions.append((f"{split}-{i}", q))
    for line in Path("arc.sha256").read_text().splitlines():
        checksum, filename = line.split()
        path = Path(filename)
        if digest(path) != checksum:
            raise ValueError(f"Source drift {path}")
        for i, row in enumerate(
            pq.read_table(path, columns=["question"], use_threads=False).to_pylist()
        ):
            q = row.get("question")
            if isinstance(q, str) and normalize(q):
                questions.append((f"ARC:{filename}:{i}", q))
    # A unique group per row makes the ARC cross-split check include within-split pairs too.
    pairs = near_duplicates([dict(id=i, split=i, question=normalize(q)) for i, q in questions])
    duplicates = {i for pair in pairs for _, i in pair[:2]}
    letter_ids = choice_ids(tok)
    skipped = Counter()
    pools = {split: [] for split in SPLITS}
    for split in SPLITS:
        for i, row in enumerate(raw[split]):
            ident = f"{split}-{i}"
            fields = [
                row.get(k)
                for k in ("question", "correct_answer", "distractor1", "distractor2", "distractor3")
            ]
            if not all(isinstance(x, str) and normalize(x) for x in fields):
                skipped[f"{split}:malformed"] += 1
                continue
            question, *choices = map(normalize, fields)
            if len({x.casefold() for x in choices}) != 4:
                skipped[f"{split}:choices"] += 1
                continue
            if any(ORDER_REFERENCE.search(x) for x in [question, *choices]) or any(
                re.fullmatch(r"\(?[a-d]\)?\s+(?:and|or)\s+\(?[a-d]\)?", x, re.I) for x in choices
            ):
                skipped[f"{split}:order"] += 1
                continue
            if ident in duplicates:
                skipped[f"{split}:duplicate"] += 1
                continue
            original_answer = choices[0]
            Random(f"{SEED}-option-{ident}").shuffle(choices)
            gold = choices.index(original_answer)
            if choices[gold] != normalize(row["correct_answer"]):
                raise ValueError("Answer identity changed")
            prompts = list(views(question, choices))
            if prompts[0][2] != render(question, choices):
                raise ValueError("Template drift")
            for c, shift, prompt in prompts:
                lines = prompt.splitlines()[-5:-1]
                expected = LETTERS[answer_index(gold, c, shift)] + ". " + original_answer
                if expected not in lines:
                    raise ValueError("Displayed key changed")
            tokenized = [tok.encode(p, add_special_tokens=False) for _, _, p in prompts]
            if any(len(tokens) > LIMIT for tokens in tokenized):
                skipped[f"{split}:length"] += 1
                continue
            valid = all(
                tok.encode(prompt + " " + letter, add_special_tokens=False) == tokens + [token]
                for (_, _, prompt), tokens in zip(prompts, tokenized, strict=True)
                for letter, token in zip(LETTERS, letter_ids, strict=True)
            )
            prefix = cloze(question)
            prefix_ids = tok.encode(prefix, add_special_tokens=False)
            for choice in choices:
                suffix = " " + choice
                suffix_ids = tok.encode(suffix, add_special_tokens=False)
                if (
                    not suffix_ids
                    or tok.encode(prefix + suffix, add_special_tokens=False)
                    != prefix_ids + suffix_ids
                ):
                    valid = False
                if len(prefix_ids) + len(suffix_ids) > LIMIT:
                    valid = False
            if not valid:
                skipped[f"{split}:token_join_or_cloze_length"] += 1
                continue
            pools[split].append(
                dict(
                    id=ident,
                    question=question,
                    choices=choices,
                    gold=gold,
                    prompt=prompts[0][2],
                    tokens=len(tokenized[0]),
                )
            )
    sizes = {split: len(pool) for split, pool in pools.items()}
    targets = {
        "debug": ("train", 10),
        "diagnostic": ("validation", 300),
        "test": ("test", test_size(sizes["test"])),
    }
    inputs, keys, items = {}, {}, []
    for stage, (split, count) in targets.items():
        pool = pools[split][:]
        if len(pool) < count:
            raise ValueError(f"Insufficient eligible {split} questions")
        Random(f"{SEED}-sample-{split}").shuffle(pool)
        selected = sorted(pool[:count], key=lambda r: (r["tokens"], r["id"]))
        inputs[stage], keys[stage] = {}, {}
        for i, row in enumerate(selected):
            ident = row["id"]
            entry = {
                "id": ident,
                "prompt": row["prompt"],
                "block": f"{stage}-{i // 10}",
                "tokens": row["tokens"],
                "stratum": "SciQ",
            }
            if stage != "test":
                entry.update(question=row["question"], choices=row["choices"][:])
            inputs[stage][ident] = entry
            keys[stage][ident] = row["gold"]
            items.append(
                {
                    "id": ident,
                    "stage": stage,
                    "block": entry["block"],
                    "tokens": row["tokens"],
                    "sha256": sha256(row["prompt"].encode()).hexdigest(),
                }
            )
    manifest = {
        "seed": SEED,
        "source": pin,
        "exclusions": dict(skipped),
        "remaining_pools": sizes,
        "items": items,
    }
    return manifest, inputs, keys
