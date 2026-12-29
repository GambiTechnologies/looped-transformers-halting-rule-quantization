"""Pinned six-domain inputs. Selection uses group identity and length, never model scores."""

import argparse
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

from data import SEED, digest
from residency import MANIFEST, fetch, model_dir
from run import write

SOURCES = Path("data/six_sources.json")
PANEL = Path("data/six_panel.json")
TASKS = ("math", "logic", "reading", "commonsense", "code", "text")
MODELS = ("ouro", "qwen", "granite", "falcon")
ARMS = ("ouro1", "ouro2", "ouro3", "ouro4", *MODELS[1:])
LIMIT = 256
CODE_LIMIT = 16
DEV = 50
TEST = 300


def windows(tokens):
    """Return overlapping context and disjoint targets, with no repeated losses."""
    start = 0
    while start < len(tokens):
        left = max(0, start - 32)
        end = min(left + LIMIT, len(tokens))
        yield tokens[left:start], tokens[start:end]
        start = end


def sources(root):
    for task, spec in json.loads(SOURCES.read_bytes()).items():
        fetch(root / "domains" / task, spec["url"], spec["sha256"])


def rows(root, task):
    spec = json.loads(SOURCES.read_bytes())[task]
    path = root / "domains" / task
    if digest(path) != spec["sha256"]:
        raise ValueError(f"{task} source changed")
    if spec["url"].endswith(".jsonl"):
        records = [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]
    else:
        records = pq.ParquetFile(path).read().to_pylist()
    if len(records) != spec["rows"]:
        raise ValueError("Unexpected row count")
    return records


def arithmetic(row):
    """Recompute the three allowed Udgam types without running the generator."""
    prompt = row["prompt"]
    numbers = [int(x) for x in re.findall(r"[0-9]+", prompt.replace(",", ""))]
    if row["type"] == "add" or "apples" in prompt:
        a, b = numbers
        answer = a + b
        group = ("sum", min(a, b), max(a, b))
    elif row["type"] == "mul":
        a, b = numbers
        answer = a * b
        group = ("product", min(a, b), max(a, b))
    elif "stickers" in prompt:
        a, b, c = numbers
        answer = a - b + c
        group = ("stickers", a, b, c)
    elif "Pens cost" in prompt:
        a, b, c = numbers
        answer = c - a * b
        group = ("pens", min(a, b), max(a, b), c)
    else:
        raise ValueError("Unknown arithmetic schema")
    choices = row["choices"]
    if len(choices) != 4 or len(set(choices)) != 4 or int(row["answer"].replace(",", "")) != answer:
        raise ValueError("Invalid Udgam choices or answer")
    return choices.index(row["answer"]), group


def item(task, row):
    choices = []
    if task == "math":
        prompt = row["prompt"]
        choices = row["choices"]
        gold, group = arithmetic(row)
    elif task == "logic":
        prompt = row["input"].rstrip() + "\nAnswer: "
        choices = list("123456")
        (answer,) = row["answer"]
        gold = choices.index(str(answer))
        group = row["input"]
    elif task == "reading":
        group = row["passage"]
        prompt = group + "\nQuestion: " + row["question"].rstrip("?") + "?\nAnswer:"
        choices = ["no", "yes"]
        if type(row["answer"]) is not bool:
            raise ValueError("Expected boolean")
        gold = int(row["answer"])
    elif task == "commonsense":
        prompt = row["ctx"]
        group = row["source_id"]
        choices = row["endings"]
        if len(choices) != 4 or len(set(choices)) != 4:
            raise ValueError("Expected four endings")
        gold = int(row["label"])
    elif task == "code":
        group = row["code"]
        prompt = group.rstrip() + "\nassert f(" + row["input"] + ") =="
        gold = row["output"]
    elif task == "text":
        prompt = group = row["text"]
        if len(prompt.encode()) != row["n_bytes"]:
            raise ValueError("Inconsistent UTF-8 byte count")
        gold = ""
    else:
        raise ValueError("Unknown task")
    if not prompt.strip() or not group or (choices and not 0 <= gold < len(choices)):
        raise ValueError(f"Invalid {task} row")
    return dict(prompt=prompt, choices=choices, gold=gold, group=group)


def encode(tokenizer, task, question):
    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False)

    prefix = ids(question["prompt"])
    if tokenizer.bos_token_id is not None and task != "text":
        prefix.insert(0, tokenizer.bos_token_id)
    sep = "" if task == "logic" else " "
    answers = [ids(sep + c) for c in question["choices"]]
    if (
        not prefix
        or any(not a for a in answers)
        or len({tuple(a) for a in answers}) != len(answers)
    ):
        raise ValueError("Empty input or indistinguishable candidates")
    return prefix, answers


def fits(tokenizer, task, question):
    if task == "text":
        return True
    prefix, answers = encode(tokenizer, task, question)
    return len(prefix) + max(map(len, answers), default=CODE_LIMIT) <= LIMIT


def select(root, task, tokenizers):
    data = rows(root, task)
    order = list(range(len(data)))
    random.Random(f"{SEED}:{task}").shuffle(order)
    selected = []
    groups = set()
    prompts = set()
    for i in order:
        row = data[i]
        if task == "math" and row["type"] not in ("add", "mul", "word_problem"):
            continue
        if task == "logic" and row["language"] != "english":
            continue
        q = item(task, row)
        if q["group"] in groups or q["prompt"] in prompts:
            continue
        if all(fits(t, task, q) for t in tokenizers):
            selected.append(i)
            groups.add(q["group"])
            prompts.add(q["prompt"])
        if len(selected) == DEV + TEST:
            break
    if len(selected) <= DEV:
        raise ValueError("Insufficient eligible questions")
    return dict(dev=selected[:DEV], test=selected[DEV:])


def freeze(root):
    from transformers import AutoTokenizer

    tokenizers = []
    for name in MODELS:
        path = model_dir(root, name)
        pins = json.loads(MANIFEST.read_bytes())["models"][name]["files"]
        for file, sha in pins.items():
            if not file.endswith(".safetensors") and digest(path / file) != sha:
                raise ValueError(f"Unverified file {file}")
        tokenizers.append(
            AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        )
    return dict(
        seed=SEED,
        sources=digest(SOURCES),
        models=digest(MANIFEST),
        tasks={k: select(root, k, tokenizers) for k in TASKS},
    )


def panel(root, split, counts=None):
    plan = json.loads(PANEL.read_bytes())
    if (
        plan["sources"] != digest(SOURCES)
        or plan["models"] != digest(MANIFEST)
        or plan["seed"] != SEED
    ):
        raise ValueError("Panel fingerprint changed")
    result = {}
    for task in TASKS:
        per = plan["tasks"][task]
        both = per["dev"] + per["test"]
        if (
            len(set(both)) != len(both)
            or len(per["dev"]) != DEV
            or not 0 < len(per["test"]) <= TEST
        ):
            raise ValueError("Overlapping or incomplete split")
        n = counts[task] if counts is not None else len(per[split])
        if not 0 <= n <= len(per[split]):
            raise ValueError("Invalid count")
        if n:
            data = rows(root, task)
            result[task] = {i: item(task, data[i]) for i in per[split][:n]}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["fetch", "freeze", "verify"])
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    if args.action == "fetch":
        sources(args.root)
    elif args.action == "freeze":
        write(PANEL, freeze(args.root))
    elif freeze(args.root) != json.loads(PANEL.read_bytes()):
        raise ValueError("Panel not reproducible")
