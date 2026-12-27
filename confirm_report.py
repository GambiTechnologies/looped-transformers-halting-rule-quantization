"""Reconstruct calibration and validate the held-out confirmation without a GPU."""

import csv
from hashlib import sha256
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

import numpy as np

from analysis import pairs
from confirm import RULES, choose, make_grid, pick_prompt, schedule, test_plans
from confirm_data import CAL, DATA, FOLDER, PROMPTS, TEST
from data import SEED, digest
from paired import compare, decompose
from pilot import score
from run import ROOT


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate(row, problem):
    depths = row["depths"]
    if (
        row["task"] != problem["task"]
        or type(row["ended"]) is not bool
        or not 0 < len(depths) <= 8
        or (not row["ended"] and len(depths) != 8)
        or any(type(d) is not int or not 1 <= d <= 4 for d in depths)
        or (row["rule"] == "fixed" and set(depths) != {row["value"]})
        or row["correct"] is not score(row["text"], row["ended"], problem["answer"])
        or isinstance(row["ms"], bool)
        or not isfinite(row["ms"])
        or row["ms"] <= 0
    ):
        raise ValueError(f"Invalid generation for {row['id']}")


def panel(rows, problems, plans, repeats):
    """Verify the complete design, including all repeated outputs and exit paths."""
    expected = {
        (key, variant, rule, x, repeat)
        for key, p in problems.items()
        for variant, specs in plans[p["task"]].items()
        for rule, x in specs
        for repeat in range(repeats)
    }
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key, variant, rule, x = row["id"], row["variant"], row["rule"], row["value"]
        cell = (key, variant, rule, x, row["repeat"])
        if cell not in expected:
            raise ValueError(f"Unexpected or duplicate cell {cell}")
        expected.remove(cell)
        validate(row, problems[key])
        group = groups[row["task"], variant, rule, x][key]
        if group and any(row[k] != group[0][k] for k in ("text", "ended", "depths")):
            raise ValueError(f"Unstable cell {cell}")
        group.append(row)
    if expected:
        raise ValueError(f"Missing {len(expected)} observations")
    return dict(groups)


def outcomes(groups):
    return {key: (g[0]["correct"], median(r["ms"] for r in g)) for key, g in groups.items()}


def summarize_arm(groups, full, problems, disputes):
    obs = outcomes(groups)
    diff = compare(full, obs, SEED)
    joint = pairs([full[k][0] for k in groups], [obs[k][0] for k in groups])
    if joint["regret"] != diff["gain"]:
        raise ValueError("Regret identity failed")
    n = len(groups)
    p50, p95 = np.percentile([r["ms"] for g in groups.values() for r in g], [50, 95])
    published = sum(
        score(g[0]["text"], g[0]["ended"], problems[k]["official"])
        if "official" in problems[k]
        else g[0]["correct"]
        for k, g in groups.items()
    )
    undisputed = [c for k, (c, _) in obs.items() if k not in disputes]
    correct = sum(c for c, _ in obs.values())
    return dict(
        correct=correct,
        accuracy=correct / n,
        ended=sum(g[0]["ended"] for g in groups.values()),
        ms=mean(t for _, t in obs.values()),
        p50_ms=p50,
        p95_ms=p95,
        mean_loops=mean(d for g in groups.values() for d in g[0]["depths"]),
        tokens=mean(len(g[0]["depths"]) for g in groups.values()),
        **joint,
        harmful_rate=joint["harmful"] / n,
        beneficial_rate=joint["beneficial"] / n,
        regret_ci_lo=diff["gain_ci"][0],
        regret_ci_hi=diff["gain_ci"][1],
        published_correct=published,
        undisputed_n=len(undisputed),
        undisputed_correct=sum(undisputed),
    )


def reconstruct(out, by_split):
    freeze = read(out / "freeze.json")
    for base, hashes in [(out, freeze["hashes"]), (Path("."), read(out / "inputs.json")["hashes"])]:
        for path, h in hashes.items():
            if digest(base / path) == h:
                continue
            # Only inference used the pre-ARC engine. Validate its exact original
            # Git blob when replaying the completed study from a newer checkout.
            if base == Path(".") and path == "engine.py":
                original = subprocess.check_output(
                    ["git", "show", "1d95bd76d65ad4d9875446b4890e032052b95506:engine.py"]
                )
                if sha256(original).hexdigest() == h:
                    continue
            raise ValueError(f"Input drift in {path}")
    screen = {k: [] for k in PROMPTS}
    expected = {(key, k) for key in by_split["prompt"] for k in PROMPTS}
    for r in lines(out / "prompts.jsonl"):
        expected.remove((r["id"], r["prompt"]))
        validate(r, by_split["prompt"][r["id"]])
        if (r["rule"], r["value"]) != ("fixed", 4):
            raise ValueError("Invalid prompt screen")
        screen[r["prompt"]].append((r["correct"], r["ended"]))
    if expected or pick_prompt(screen) != freeze["prompt"]:
        raise ValueError("Prompt selection mismatch")
    chosen = {}
    counts = {}
    for v in ("bf16", "loop"):
        source = chosen.get("bf16")
        grid = make_grid(read(out / f"scores-{v}.json"), v, source)
        rows = lines(out / f"cal-{v}.jsonl")
        counts[v] = len(rows)
        panel(rows, by_split["cal"], grid, 2)
        chosen[v] = choose(rows, grid, v, source)
    ids = {t: [k for k, p in by_split["test"].items() if p["task"] == t] for t in TEST}
    policies = schedule(chosen["bf16"], chosen["loop"], ids)
    if (
        chosen != read(out / "selection.json")
        or policies != freeze["policies"]
        or freeze["seed"] != SEED
        or freeze["repeats"] != 3
        or freeze["n"] != TEST
        or {t: len(keys) for t, keys in ids.items()} != TEST
    ):
        raise ValueError("Selection or test design mismatch")
    prompt_results = {
        k: dict(n=len(g), correct=sum(c for c, _ in g), ended=sum(e for _, e in g))
        for k, g in screen.items()
    }
    return chosen, policies, prompt_results, counts


def diagnostic(out, by_split):
    probes = lines(out / "probe.jsonl")
    expected = {k for k, p in by_split["cal"].items() if p["task"] == "gsm"}
    tau = read(ROOT / "attempt-01/freeze.json")["policies"]["gsm"]["bf16"]["native"]
    if {r["id"] for r in probes} != expected or any(
        r["value"] != (tau if r["rule"] == "native" else r["depth"]) for r in probes
    ):
        raise ValueError("Unmatched prefix probe")
    result = decompose(probes)
    values = defaultdict(list)
    for r in probes:
        values[r["variant"], r["rule"], r["value"], r["id"]].append(r["ms"])
    arms = [("fixed", 4), ("native", 2.0), ("margin", 1e9), ("scaled", 1e9)]
    plans = {t: {v: arms for v in ("bf16", "loop")} for t in CAL}
    overhead = panel(lines(out / "overhead.jsonl"), by_split["debug"], plans, 3)
    for v in ("bf16", "loop"):
        result[v + "_fixed_ms"] = [
            mean(median(values[v, "fixed", d, k]) for k in expected) for d in range(1, 5)
        ]
        costs = defaultdict(list)
        for key, p in by_split["debug"].items():
            base = overhead[p["task"], v, "fixed", 4][key]
            for rule, x in arms[1:]:
                rows = overhead[p["task"], v, rule, x][key]
                if any(rows[0][attr] != base[0][attr] for attr in ("depths", "text", "ended")):
                    raise ValueError("Forced-four controller divergence")
                costs[rule].append(median(r["ms"] for r in rows) - median(r["ms"] for r in base))
        result[v + "_forced_overhead_ms"] = {k: mean(c) for k, c in costs.items()}
    return result


def matched(a, b, target):
    """Both costs must meet the transfer target and be within 5% of each other."""
    return (
        max(abs(a - target), abs(b - target)) <= 0.05 * target + 1e-12
        and abs(a - b) <= 0.05 * min(a, b) + 1e-12
    )


def task_results(task, groups, chosen, policies, problems, disputes):
    summary, contrasts, results = [], {}, {}
    budget = chosen["bf16"][task]["budget"]
    for v in ("bf16", "loop"):
        ref = outcomes(groups[task, v, "fixed", 4])
        best = chosen[v][task]["chosen"]

        def add(name, rule, value):
            if rule == "mix":
                obs = {k: groups[task, v, "fixed", depth][k] for k, depth in value.items()}
                value = "assigned"
            else:
                obs = groups[task, v, rule, value]
            stats = summarize_arm(obs, ref, problems, disputes)
            results[f"{v}/{name}"] = outcomes(obs)
            summary.append(
                dict(
                    task=task,
                    variant=v,
                    arm=name,
                    value=value,
                    budget_ms=budget,
                    within_budget=stats["ms"] <= budget,
                    **stats,
                )
            )

        add("full", "fixed", 4)
        add("selected", "fixed", best["fixed"])
        if v == "loop":
            for d in range(1, 4):
                add(f"d{d}", "fixed", d)
        for rule in RULES:
            if v == "bf16":
                add(rule, rule, best[rule])
                continue
            spec = policies[task][rule]
            for kind in ("transfer", "refit", "common"):
                add(f"{rule}_{kind}", rule, spec[kind])
            add(f"{rule}_nearest", "fixed", spec["nearest"])
            if spec["mix"]:
                add(f"{rule}_mix", "mix", spec["mix"])

    costs = {f"{s['variant']}/{s['arm']}": s["ms"] for s in summary}

    def contrast(a, b, target=None):
        stats = compare(results[a], results[b], SEED)
        stats["within_5pct_of_reference"] = stats.pop("matched")
        stats["target_ms"] = costs[target or b]
        stats["matched"] = matched(costs[a], costs[b], stats["target_ms"])
        contrasts[f"{a} minus {b}"] = stats

    contrast("bf16/full", "loop/full")
    for rule in RULES:
        prefix = f"loop/{rule}_"
        transfer = prefix + "transfer"
        contrast(prefix + "refit", transfer)
        contrast(prefix + "common", transfer)
        contrast(transfer, f"bf16/{rule}")
        for comparator in ("loop/selected", prefix + "nearest", prefix + "mix"):
            if comparator in results:
                for name in (transfer, prefix + "refit"):
                    contrast(name, comparator, transfer)
        contrast(f"bf16/{rule}", "bf16/selected")
    return summary, contrasts


def report(out):
    budget = read(out / "budget.json")
    if budget.get("status") != 0 or budget["cumulative"] > 36_000:
        raise ValueError("Incomplete or over-budget run")
    by_split = defaultdict(dict)
    for p in read(DATA)["problems"]:
        by_split[p["split"]][p["id"]] = p
    disputes = {
        line.split("\t")[0] for line in (FOLDER / "adjudication.tsv").read_text().splitlines()
    }
    chosen, policies, prompts, counts = reconstruct(out, by_split)
    details = diagnostic(out, by_split)
    problems = by_split["test"]
    rows = lines(out / "test.jsonl")
    groups = panel(rows, problems, test_plans(chosen["bf16"], policies), 3)
    if len(rows) != read(out / "runtime.json")["rows"]:
        raise ValueError("Runtime row count mismatch")
    summary, contrasts = [], {}
    for task in TEST:
        stats, contrasts[task] = task_results(task, groups, chosen, policies, problems, disputes)
        summary.extend(stats)
    with (out / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    diagnostics = dict(
        prompts=prompts,
        calibration_counts=counts,
        probe=details,
        test_hash=digest(out / "test.jsonl"),
        freeze_hash=digest(out / "freeze.json"),
    )
    for name, obj in (("diagnostics", diagnostics), ("contrasts", contrasts)):
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    print(
        sum(counts.values()),
        "calibration requests,",
        len(rows),
        "test requests,",
        len(summary),
        "arms",
    )
    print("GSM8K primary", contrasts["gsm"]["loop/native_refit minus loop/native_transfer"])


if __name__ == "__main__":
    report(Path(sys.argv[1]))
