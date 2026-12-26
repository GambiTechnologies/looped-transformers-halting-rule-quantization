"""Cost-matched comparison using the existing supervised, cache-free runner."""

from collections import defaultdict
import json
from random import Random
from time import perf_counter

import numpy as np
import torch

import pilot
from confirm_data import CAL, TEST, PROMPTS, render
from data import SEED, digest
from engine import predict
from run import ROOT, supervise, write

RULES = ("native", "margin")
QUANTILES = (0.20, 0.35, 0.50, 0.65, 0.80)


def debug_prompt(problem, tok):
    p = render(problem, "baseline")
    return dict(p, ids=tok.encode(p["prompt"], add_special_tokens=False))


def pick_prompt(examples):
    return max(
        examples, key=lambda k: (sum(c for c, _ in examples[k]), sum(e for _, e in examples[k]))
    )


def match(options, transfer):
    target = transfer["ms"]
    eligible = [r for r in options if abs(r["ms"] - target) <= 0.03 * target]
    return min(eligible, key=lambda r: (-r["accuracy"], r != transfer, abs(r["ms"] - target)))


def blend(fixed, target, ids, seed):
    """A prompt-independent fixed-depth lottery, assigned before test access."""
    ids = sorted(ids)
    Random(seed).shuffle(ids)
    for left, right in zip(fixed, fixed[1:]):
        lo, hi = sorted((left, right), key=lambda r: r["ms"])
        if lo["ms"] <= target <= hi["ms"]:
            count = (
                round(len(ids) * (target - lo["ms"]) / (hi["ms"] - lo["ms"]))
                if hi["ms"] > lo["ms"]
                else 0
            )
            return {k: (hi if i < count else lo)["value"] for i, k in enumerate(ids)}
    return None


def prefix_probe(models, tok, problems, out, deadline):
    # No label, generation, tokenization, or CPU transfer of prompt IDs in timed probes.
    previous = json.loads((ROOT / "attempt-01/freeze.json").read_text())
    threshold = previous["policies"]["gsm"]["bf16"]["native"]
    items = [debug_prompt(p, tok) for p in problems if p["task"] == "gsm"]
    rng = Random(SEED + 1)
    with (out / "probe.jsonl").open("x") as stream:
        for repeat in range(3):
            for p in rng.sample(items, len(items)):
                ids = torch.tensor([p["ids"]], device="cuda")
                jobs = [
                    (v, rule, x)
                    for v in models
                    for rule, x in [("fixed", i) for i in range(1, 5)] + [("native", threshold)]
                ]
                rng.shuffle(jobs)
                for variant, rule, x in jobs:
                    if perf_counter() > deadline:
                        raise TimeoutError("Prefix diagnostic over budget")
                    torch.cuda.synchronize()
                    start = perf_counter()
                    logits, depth = predict(models[variant], ids, rule, x)
                    token = logits.argmax().item()
                    torch.cuda.synchronize()
                    elapsed = (perf_counter() - start) * 1000
                    stream.write(
                        json.dumps(
                            dict(
                                id=p["id"],
                                variant=variant,
                                rule=rule,
                                value=x,
                                depth=depth,
                                token=token,
                                ms=elapsed,
                                repeat=repeat,
                            )
                        )
                        + "\n"
                    )


def grid(models, tok, cal, variant, out, source=None):
    scores = {}
    for task in CAL:
        values = {rule: [] for rule in RULES}
        for p in cal:
            if p["task"] != task:
                continue
            trace = []
            pilot.generate(models[variant], tok, p["prompt"], "fixed", 4, trace)
            for rule in RULES:
                values[rule].extend(step[rule] for i, step in enumerate(trace) if i % 4 != 3)
        scores[task] = values
    write(out / f"scores-{variant}.json", scores)
    return make_grid(scores, variant, source)


def make_grid(scores, variant, source=None):
    result = {}
    for task, signals in scores.items():
        plans = [("fixed", d) for d in range(1, 5)]
        for rule in RULES:
            if source is None:
                choices = np.quantile(signals[rule], QUANTILES).tolist()
            else:
                # BF16 grid always includes the transfer. Center additional candidates
                # on the transfer's percentile under the deployed score distribution.
                choices = [x["value"] for x in source[task]["metrics"][rule]]
                target = source[task]["chosen"][rule]
                local = np.array(signals[rule])
                rank = np.mean(local <= target)
                positions = np.clip(rank + np.array([-0.04, -0.02, 0.02, 0.04]), 0, 1)
                choices += np.quantile(local, positions).tolist()
            if not np.isfinite(choices).all():
                raise ValueError("Nonfinite scores")
            plans.extend((rule, v) for v in dict.fromkeys(choices))
        result[task] = {variant: plans}
    return result


def choose(rows, plans, variant, source=None):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["task"], r["rule"], r["value"]].append(r)
    output = {}
    for task in CAL:
        metrics = defaultdict(list)
        for rule, v in plans[task][variant]:
            metrics[rule].append(pilot.summarize_candidate(grouped[task, rule, v], v, CAL[task]))
        full = metrics["fixed"][-1]["accuracy"]
        budget = source[task]["budget"] if source else metrics["fixed"][2]["ms"] * 1.05
        chosen, feasible = {}, {}
        for rule, opts in metrics.items():
            pick, feasible[rule] = pilot.select(opts, budget, full)
            chosen[rule] = pick["value"]
        output[task] = dict(chosen=chosen, feasible=feasible, budget=budget, metrics=metrics)
    return output


def schedule(source, deployed, test_ids):
    selections = {}
    for task in CAL:
        metrics = deployed[task]["metrics"]
        selections[task] = {}
        for rule in RULES:
            tau = source[task]["chosen"][rule]
            transfer = next(x for x in metrics[rule] if x["value"] == tau)
            target = transfer["ms"]
            refit = match(metrics[rule], transfer)
            fixed = metrics["fixed"]
            near = [x for x in fixed if abs(x["ms"] - target) <= 0.03 * target]
            best = (
                min(near, key=lambda x: (-x["accuracy"], abs(x["ms"] - target)))
                if near
                else min(fixed, key=lambda x: abs(x["ms"] - target))
            )
            selections[task][rule] = dict(
                transfer=tau,
                refit=refit["value"],
                refit_eligible=metrics["fixed"][-1]["accuracy"] - refit["accuracy"] <= 0.05 + 1e-12,
                common=deployed[task]["chosen"][rule],
                target_ms=target,
                nearest=best["value"],
                fixed_in_band=bool(near),
                mix=blend(fixed, target, test_ids[task], f"{SEED}-{task}-{rule}"),
            )
    return selections


def test_plans(source, selections):
    plans = {}
    for task in CAL:
        bf = source[task]["chosen"]
        bf_plans = [("fixed", d) for d in (4, bf["fixed"])] + [(r, bf[r]) for r in RULES]
        loop = [("fixed", d) for d in range(1, 5)] + [
            (r, selections[task][r][a]) for r in RULES for a in ("transfer", "refit", "common")
        ]
        plans[task] = {"bf16": list(dict.fromkeys(bf_plans)), "loop": list(dict.fromkeys(loop))}
    return plans


def evaluate(models, tok, problems, out, inputs, deadline, stamp, times):
    raw_cal = [p for p in problems if p["split"] == "cal"]
    prefix_probe(models, tok, raw_cal, out, deadline)
    stamp("prefix_probe")
    examples = {k: [] for k in PROMPTS}
    with (out / "prompts.jsonl").open("x") as f:
        for problem in problems:
            if problem["split"] != "prompt":
                continue
            for k in PROMPTS:
                r = pilot.timed(models["bf16"], tok, render(problem, k), "fixed", 4)
                examples[k].append((r["correct"], r["ended"]))
                f.write(json.dumps(dict(r, prompt=k)) + "\n")
    name = pick_prompt(examples)
    stamp("prompt_screen")
    print("Prompt:", name)
    cal = [render(p, name) for p in raw_cal]
    selection = {}
    for v in ("bf16", "loop"):
        plans = grid(models, tok, cal, v, out, selection.get("bf16"))
        rows = pilot.measure(models, tok, cal, plans, 2, out / f"cal-{v}.jsonl", deadline)
        selection[v] = choose(rows, plans, v, selection.get("bf16"))
        stamp("calibration_" + v)
    write(out / "selection.json", selection)
    test_ids = {
        t: [p["id"] for p in problems if p["task"] == t and p["split"] == "test"] for t in TEST
    }
    if {t: len(set(ids)) for t, ids in test_ids.items()} != TEST:
        raise ValueError("Test sample mismatch")
    policies = schedule(selection["bf16"], selection["loop"], test_ids)
    plans = test_plans(selection["bf16"], policies)
    # Estimate from actual calibration trajectories of exactly the chosen policies.
    estimate = 0
    for t, arms in plans.items():
        for v, specs in arms.items():
            metrics = selection[v][t]["metrics"]
            estimate += (
                sum(next(x["ms"] for x in metrics[r] if x["value"] == a) for r, a in specs)
                * TEST[t]
                * 3
                / 1000
            )
    if estimate * 1.15 > deadline - perf_counter():
        raise TimeoutError(f"Predicted {estimate:.0f}s plus 15% reserve exceeds budget")
    if any(digest(f) != expected for f, expected in inputs["hashes"].items()):
        raise ValueError("Input drift")
    files = [
        "inputs.json",
        "weights.json",
        "selection.json",
        "prompts.jsonl",
        "probe.jsonl",
        "cal-bf16.jsonl",
        "cal-loop.jsonl",
        "scores-bf16.json",
        "scores-loop.json",
    ]
    write(
        out / "freeze.json",
        dict(
            prompt=name,
            policies=policies,
            seed=SEED,
            repeats=3,
            estimate_s=estimate,
            n=TEST,
            hashes={f: digest(out / f) for f in files},
        ),
    )
    test = [render(p, name) for p in problems if p["split"] == "test"]
    torch.cuda.synchronize()
    setup_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    print(f"Frozen. Expected test time {estimate:.0f}s.")
    rows = pilot.measure(models, tok, test, plans, 3, out / "test.jsonl", deadline)
    stamp("test")
    write(
        out / "runtime.json",
        dict(
            seconds=times,
            setup_peak=setup_peak,
            test_peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            resident=torch.cuda.memory_allocated(),
            rows=len(rows),
        ),
    )


if __name__ == "__main__":
    supervise(confirmation=True)
