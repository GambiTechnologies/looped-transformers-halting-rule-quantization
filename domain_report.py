"""Validate raw measurements, decide task eligibility on development only, replay on CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np

from data import SEED, digest
from domains import ARMS, TASKS, PANEL, SOURCES, MODELS, CODE_LIMIT, panel
from residency import MANIFEST
from run import write

OUT = Path("results/domains")
ADMISSION = OUT / "admission.json"


def fingerprint(split):
    files = [
        MANIFEST,
        SOURCES,
        PANEL,
        Path("uv.lock"),
        Path("residency.py"),
        Path("data.py"),
        Path("run.py"),
        Path("domains.py"),
        Path("domain_measure.py"),
        Path("domain_report.py"),
        Path("domain_study.py"),
        Path("domains_protocol.md"),
    ]
    if split == "test":
        files.append(ADMISSION)
    return {str(p): digest(p) for p in files}


def output_hash(s):
    return hashlib.sha256(s.strip().encode()).hexdigest()


def schedule(items):
    order = list(items)
    random.Random(SEED).shuffle(order)
    return order, list(reversed(order[:10]))


def validate_pass(first, again, order, reverse):
    original = {}
    for records, expected in ((first, order), (again, reverse)):
        if [r["id"] for r in records] != expected:
            raise ValueError("Incorrect question order or coverage")
        for row in records:
            if not math.isfinite(row["ms"]) or row["ms"] <= 0 or row["tokens"] <= 0:
                raise ValueError("Invalid timing")
            identity = {k: v for k, v in row.items() if k != "ms"}
            if original.setdefault(row["id"], identity) != identity:
                raise ValueError("Non-repeatable inference")


def value(task, q, r):
    if r["calls"] <= 0 or not r["calls"] <= r["positions"] <= r["calls"] * 256:
        raise ValueError("Invalid forward counts")
    if task == "text":
        if not math.isfinite(r["outcome"]) or r["outcome"] < 0:
            raise ValueError("Invalid loss")
        return r["outcome"]
    if task == "code":
        n = len(r["output"])
        if (
            not 0 < n <= CODE_LIMIT
            or r["tokens"] != n
            or n != r["calls"]
            or r["stop"] not in ("eos", "newline", "limit")
            or (r["stop"] == "limit" and n != CODE_LIMIT)
        ):
            raise ValueError("Invalid code generation")
        return int(r["stop"] != "limit" and r["outcome"] == output_hash(q["gold"]))
    scores = r["scores"]
    if (
        len(scores) != len(q["choices"])
        or not all(math.isfinite(x) for x in scores)
        or int(np.argmax(scores)) != r["outcome"]
    ):
        raise ValueError("Invalid prediction")
    return int(r["outcome"] == q["gold"])


def compare(ref, other, weights, text=False):
    """Other minus reference. A negative change is better on bits per byte."""
    delta = np.asarray(other, dtype=float) - ref
    weights = np.asarray(weights, dtype=float)
    draws = np.random.default_rng(SEED).integers(0, len(ref), size=(10000, len(ref)))
    sample = delta[draws].sum(1) / weights[draws].sum(1)
    result = dict(
        delta=float(delta.sum() / weights.sum()),
        interval=np.quantile(sample, [0.025, 0.975]).tolist(),
    )
    if not text:
        result.update(gained=int((delta > 0).sum()), lost=int((delta < 0).sum()))
    return result


def eligible(task, values, baseline):
    if task == "text":
        return all(0 < x < math.inf for x in values)
    if task == "code":
        floor = 0.15
    elif task == "reading":
        floor = max(0.60, baseline)
    else:
        floor = baseline + 0.10
    return sum(x > floor for x in values) >= 3 and max(values) <= 0.90


def check_arm(arm, receipt, inputs, tasks):
    key = "ouro" if arm.startswith("ouro") else arm
    revision = json.loads(MANIFEST.read_bytes())["models"][key]["revision"]
    if not (
        key in MODELS
        and receipt["model"] == key
        and receipt["arm"] == arm
        and receipt["revision"] == revision
        and receipt["inputs"] == inputs
        and receipt["deterministic"] is True
        and receipt["cublas"] == ":4096:8"
        and set(receipt["tasks"]) == set(tasks)
        and 0 < 2 * receipt["parameters"] <= receipt["resident"] <= receipt["reserved"]
        and len(receipt["states"]) == len(tasks) + 1
        and all(s["process_mib"] > 0 for s in receipt["states"])
    ):
        raise ValueError(f"Protocol mismatch for {arm}")
    if key == "ouro":
        checks = receipt["checks"]
        if [r["positions"] for r in checks] != [1, 4] or any(
            r["calls"] != 24 * int(arm[-1]) or not 0 <= r["max_error"] <= 0.001 for r in checks
        ):
            raise ValueError("Unverified depth")


def aggregate(root, split, counts=None):
    tasks = panel(root, split, counts)
    inputs = fingerprint(split)
    arms = {}
    for arm in ARMS:
        rec = json.loads((OUT / split / f"{arm}.json").read_bytes())
        check_arm(arm, rec, inputs, tasks)
        arms[arm] = rec
    if len({(r["gpu"], r["torch"], r["transformers"], r["cuda"]) for r in arms.values()}) != 1:
        raise ValueError("Mixed runtimes")
    result = {}
    for task, items in tasks.items():
        text = task == "text"
        weights = [len(q["prompt"].encode()) if text else 1 for q in items.values()]
        values = {}
        summary = {}
        for arm, r in arms.items():
            record = r["tasks"][task]
            if not r["resident"] <= record["peak"] <= record["peak_reserved"]:
                raise ValueError("Memory discrepancy")
            first, again = record["passes"]
            validate_pass(first, again, *schedule(items))
            indexed = {row["id"]: row for row in first}
            values[arm] = [value(task, q, indexed[i]) for i, q in items.items()]
            times = {row["id"]: row["ms"] for row in first}
            for row in again:
                times[row["id"]] = (times[row["id"]] + row["ms"]) / 2
            wall = sum(times.values()) / 1000
            timing = list(times.values())
            summary[arm] = dict(
                score=sum(values[arm]) / sum(weights),
                ms=float(np.median(timing)),
                p95_ms=float(np.quantile(timing, 0.95)),
                requests_s=len(items) / wall,
                positions_s=sum(x["positions"] for x in first) / wall,
                mean_s=wall / len(items),
                peak_mib=record["peak"] / 2**20,
            )
            if text:
                summary[arm]["bytes_s"] = sum(weights) / wall
            else:
                summary[arm]["correct"] = sum(values[arm])
            if task == "code":
                summary[arm]["limits"] = sum(x["stop"] == "limit" for x in first)
        baseline = dict(math=0.25, logic=1 / 6, reading=0.5, commonsense=0.25, code=0.0, text=0.0)[
            task
        ]
        if task == "reading":
            yes = sum(q["gold"] for q in items.values()) / len(items)
            baseline = max(yes, 1 - yes)
        result[task] = dict(
            n=len(items),
            baseline=None if text else baseline,
            arms=summary,
            vs_ouro1={k: compare(values["ouro1"], values[k], weights, text) for k in ARMS[1:4]},
            vs_ouro4={k: compare(values["ouro4"], values[k], weights, text) for k in ARMS[4:]},
        )
        if split == "dev":
            result[task]["eligible"] = eligible(
                task, [summary[k]["score"] for k in ARMS[3:]], baseline
            )
    memory = {
        k: dict(
            process_mib=r["states"][0]["process_mib"],
            largest_snapshot_mib=max(s["process_mib"] for s in r["states"]),
            live_mib=r["resident"] / 2**20,
            peak_mib=max(t["peak"] for t in r["tasks"].values()) / 2**20,
            reserved_peak_mib=max(t["peak_reserved"] for t in r["tasks"].values()) / 2**20,
        )
        for k, r in arms.items()
    }
    clock = json.loads((OUT / split / "wall.json").read_bytes())
    elapsed = clock["arms_s"]
    if (
        set(elapsed) != set(ARMS)
        or sum(elapsed.values()) > clock["cap_s"]
        or clock["cap_s"] != {"dev": 3600, "test": 7200}[split]
    ):
        raise ValueError("Phase clock mismatch")
    timing = {}
    for arm, rec in arms.items():
        requests = [x for t in rec["tasks"].values() for part in t["passes"] for x in part]
        calls = sum(x["ms"] / 1000 for x in requests)
        if not calls + rec["load_s"] <= elapsed[arm] < math.inf:
            raise ValueError("Incomplete wall time")
        timing[arm] = dict(
            process_s=elapsed[arm],
            requests_s=calls,
            overhead_s=elapsed[arm] - calls,
            wall_requests_per_s=len(requests) / elapsed[arm],
        )
    return dict(
        split=split,
        wall=timing,
        memory=memory,
        tasks=result,
        receipts={a: digest(OUT / split / f"{a}.json") for a in ARMS},
    )


def decide(root):
    report = aggregate(root, "dev")
    available = json.loads(PANEL.read_bytes())["tasks"]
    # Use measured overhead with a 15-minute minimum and allow 25% for variation.
    overhead = max(900.0, 1.25 * sum(r["overhead_s"] for r in report["wall"].values()))
    speeds = {
        k: sum(m["mean_s"] for m in task["arms"].values())
        for k, task in report["tasks"].items()
        if task["eligible"]
    }
    for limit in range(300, 49, -1):
        counts = {k: min(limit, len(available[k]["test"])) if k in speeds else 0 for k in TASKS}
        estimate = sum((counts[k] + 10) * speed for k, speed in speeds.items())
        if overhead + estimate * 1.25 <= 7200:
            return dict(
                counts=counts, estimated_request_s=estimate, overhead_s=overhead, development=report
            )
    raise ValueError("Insufficient headroom for 50 held-out examples")


def verify_admission(root):
    plan = json.loads(ADMISSION.read_bytes())
    if decide(root) != plan:
        raise ValueError("Development evidence changed")
    return plan["counts"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["admit", "report", "verify"])
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    if args.action == "admit":
        write(ADMISSION, decide(args.root))
    else:
        sizes = verify_admission(args.root)
        dest = OUT / "test_summary.json"
        if args.action == "report":
            write(dest, aggregate(args.root, "test", sizes))
        elif dest.exists() and aggregate(args.root, "test", sizes) != json.loads(dest.read_bytes()):
            raise ValueError("Test summary changed")
