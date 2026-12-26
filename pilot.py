"""Actual generation, synchronized timing and selection on calibration only."""

import json
import re
from random import Random
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from data import CAL_PER_TASK, SEED
from engine import predict

RULES = ("native", "margin", "scaled")
TASKS = ("add", "gsm")


def score(text, ended, answer):
    token = text.strip()
    return bool(
        ended
        and re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", token)
        and int(token.replace(",", "")) == answer
    )


def select(rows, budget, full_acc):
    eligible = [r for r in rows if r["ms"] <= budget]
    if not eligible:
        return min(rows, key=lambda r: r["ms"]), False
    chosen = min(eligible, key=lambda r: (-r["accuracy"], r["ms"]))
    return chosen, full_acc - chosen["accuracy"] <= 0.05 + 1e-12


def generate(model, tokenizer, prompt, rule, value, trace=None):
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    ids = torch.tensor([tokens], device="cuda")
    depths, generated = [], []
    ended = False
    text = ""
    for _ in range(8):
        logits, depth = predict(model, ids, rule, value, trace=trace)
        next_token = logits.argmax()
        idx = next_token.item()
        depths.append(depth)
        if idx == tokenizer.eos_token_id:
            ended = True
            break
        generated.append(idx)
        text = tokenizer.decode(generated, clean_up_tokenization_spaces=False)
        if "\n" in text:
            text = text.split("\n", 1)[0]
            ended = True
            break
        ids = torch.cat((ids, next_token.reshape(1, 1)), dim=1)
    return text, ended, depths


def timed(model, tok, problem, rule, value):
    torch.cuda.synchronize()
    start = perf_counter()
    text, ended, depths = generate(model, tok, problem["prompt"], rule, value)
    torch.cuda.synchronize()
    elapsed = (perf_counter() - start) * 1000
    return dict(
        id=problem["id"],
        task=problem["task"],
        rule=rule,
        value=value,
        correct=score(text, ended, problem["answer"]),
        ended=ended,
        text=text,
        depths=depths,
        ms=elapsed,
    )


def measure(models, tok, problems, policies, repeats, file, deadline):
    rows = []
    rng = Random(f"{SEED}-{file.name}")
    with file.open("x") as stream:
        for repeat in range(repeats):
            # Pair policies within a problem and shuffle both levels independently.
            for p in rng.sample(problems, len(problems)):
                arms = [
                    (variant, rule, value)
                    for variant, plans in policies[p["task"]].items()
                    for rule, value in dict.fromkeys(plans)
                ]
                rng.shuffle(arms)
                for variant, rule, value in arms:
                    if perf_counter() > deadline:
                        raise TimeoutError("Budget exhausted, incomplete block")
                    row = timed(models[variant], tok, p, rule, value)
                    row.update(variant=variant, repeat=repeat)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    rows.append(row)
                stream.flush()
    return rows


def candidates(models, tok, problems):
    result = {}
    for task in TASKS:
        signals = {rule: [] for rule in RULES}
        for p in problems:
            if p["task"] == task:
                trace = []
                generate(models["bf16"], tok, p["prompt"], "fixed", 4, trace)
                for i, step in enumerate(trace):
                    if i % 4 != 3:
                        for rule in RULES:
                            signals[rule].append(step[rule])
        plans = [("fixed", d) for d in range(1, 5)]
        for rule, scores in signals.items():
            if not np.isfinite(scores).all():
                raise ValueError(rule)
            for v in np.unique(np.quantile(scores, [0.2, 0.5, 0.8])):
                plans.append((rule, float(v)))
        result[task] = {variant: plans for variant in models}
    return result


def summarize_candidate(rows, value, n=CAL_PER_TASK):
    groups = {}
    for r in rows:
        groups.setdefault(r["id"], []).append(r)
    if len(groups) != n or any(
        len(group) != 2
        or {r["repeat"] for r in group} != {0, 1}
        or len({(r["text"], tuple(r["depths"]), r["ended"], r["correct"]) for r in group}) != 1
        for group in groups.values()
    ):
        raise ValueError("Incomplete or unstable calibration")
    return dict(
        value=value,
        accuracy=mean(g[0]["correct"] for g in groups.values()),
        ms=mean(median(r["ms"] for r in g) for g in groups.values()),
    )


def calibrate(rows, policies, n=CAL_PER_TASK):
    frozen, report = {}, {}
    for task, variants in policies.items():
        measurements = {}
        for variant, plans in variants.items():
            metrics = {rule: [] for rule in ("fixed", *RULES)}
            for rule, value in plans:
                subset = [
                    r
                    for r in rows
                    if (r["task"], r["variant"], r["rule"], r["value"])
                    == (task, variant, rule, value)
                ]
                metrics[rule].append(summarize_candidate(subset, value, n))
            measurements[variant] = metrics
        budget = measurements["bf16"]["fixed"][2]["ms"] * 1.05
        frozen[task], report[task] = {}, {}
        for variant, metrics in measurements.items():
            chosen = {"budget": budget}
            info = {
                "candidates": metrics,
                "feasible": {},
                "own_budget": metrics["fixed"][2]["ms"] * 1.05,
            }
            for rule, options in metrics.items():
                best, feasible = select(options, budget, metrics["fixed"][3]["accuracy"])
                chosen[rule] = best["value"]
                info["feasible"][rule] = feasible
            frozen[task][variant], report[task][variant] = chosen, info
    return frozen, report


def test_policies(frozen):
    return {
        task: {
            v: [("fixed", 4), ("fixed", p["fixed"])]
            + [(rule, source[rule]) for rule in RULES for source in (variants["bf16"], p)]
            for v, p in variants.items()
        }
        for task, variants in frozen.items()
    }
