"""Paired held-out analysis for the frozen pilot policies."""

from collections import defaultdict
from random import Random
from statistics import mean, median


TASKS = ("gsm", "add")
VARIANTS = ("bf16", "rtn", "loop")
RULES = ("native", "margin", "scaled")
REPEATS = {0, 1, 2}
BOOTSTRAP_DRAWS = 10_000
SEED = 23123


def pairs(full, early):
    """Count paired outcomes and return the signed accuracy drop from full."""
    n = len(full)
    if not n or n != len(early):
        raise ValueError("paired samples must have equal, nonzero lengths")

    both_correct = sum(a and b for a, b in zip(full, early))
    harmful = sum(a and not b for a, b in zip(full, early))
    beneficial = sum(not a and b for a, b in zip(full, early))
    return {
        "n": n,
        "both_correct": both_correct,
        "both_wrong": n - both_correct - harmful - beneficial,
        "harmful": harmful,
        "beneficial": beneficial,
        "regret": (harmful - beneficial) / n,
    }


def _percentile(ordered, q):
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _bootstrap_interval(differences, draws):
    n = len(differences)
    estimates = sorted(sum(differences[index] for index in draw) / n for draw in draws)
    return [_percentile(estimates, 0.025), _percentile(estimates, 0.975)]


def _differences(left, right):
    return [a - b for a, b in zip(left, right)]


def _arms(selected, bf16):
    yield "full", "fixed", 4
    yield "fixed", "fixed", selected["fixed"]
    for rule in RULES:
        yield f"{rule}_transfer", rule, bf16[rule]
        yield f"{rule}_refit", rule, selected[rule]


def _read_arm(requests, task, ids, variant, rule, value):
    correct, problem_ms, request_ms = [], [], []
    ended = depth_sum = token_count = 0
    for problem_id in ids:
        key = (task, problem_id, variant, rule, value)
        repeats = requests.get(key, {})
        if repeats.keys() != REPEATS:
            raise ValueError(f"expected repeats 0, 1, and 2 for {key!r}")
        first = repeats[0]
        for row in repeats.values():
            if any(row[field] != first[field] for field in ("correct", "ended", "text", "depths")):
                raise ValueError(f"nondeterministic repeats for {key!r}")
        timings = [row["ms"] for row in repeats.values()]
        correct.append(first["correct"])
        problem_ms.append(median(timings))
        request_ms.extend(timings)
        ended += first["ended"]
        depth_sum += sum(first["depths"])
        token_count += len(first["depths"])

    request_ms.sort()
    return (
        correct,
        problem_ms,
        {
            "accuracy": mean(correct),
            "ended": ended / len(ids),
            "depth": depth_sum / token_count if token_count else None,
            "ms": mean(problem_ms),
            "p50": _percentile(request_ms, 0.50),
            "p95": _percentile(request_ms, 0.95),
        },
    )


def _matched(ms, reference_ms):
    # Add a small tolerance for rounding at the inclusive 5% boundary.
    return abs(ms - reference_ms) <= 0.05 * reference_ms + 1e-12


def summarize(rows, frozen):
    """Summarize complete task panels, with one observation per held-out problem."""
    requests = defaultdict(dict)
    problems = defaultdict(set)
    for row in rows:
        task = row["task"]
        if task not in TASKS or row["variant"] not in VARIANTS:
            raise ValueError(f"unknown task or variant: {task!r}, {row['variant']!r}")
        problem_id = row["id"]
        key = (task, problem_id, row["variant"], row["rule"], row["value"])
        repeat = row["repeat"]
        if type(repeat) is not int or repeat not in REPEATS:
            raise ValueError(f"invalid held-out repeat {repeat!r} for {key!r}")
        if repeat in requests[key]:
            raise ValueError(f"duplicate repeat {repeat} for {key}")
        requests[key][repeat] = row
        problems[task].add(problem_id)
    if not problems:
        raise ValueError("no held-out requests")

    output = []
    rng = Random(SEED)
    for task in TASKS:
        if task not in problems:
            continue
        ids = sorted(problems[task])
        if task not in frozen or any(variant not in frozen[task] for variant in VARIANTS):
            raise ValueError(f"missing frozen settings for {task!r}")
        panel = {
            variant: {
                arm: _read_arm(requests, task, ids, variant, rule, value)
                for arm, rule, value in _arms(frozen[task][variant], frozen[task]["bf16"])
            }
            for variant in VARIANTS
        }
        n = len(ids)
        draws = [rng.choices(range(n), k=n) for _ in range(BOOTSTRAP_DRAWS)]
        bf16_full = panel["bf16"]["full"][0]
        for variant, arms in panel.items():
            full = arms["full"][0]
            _, fixed_ms, fixed_stats = arms["fixed"]
            quant_loss = _differences(bf16_full, full)
            quant_loss_ci = _bootstrap_interval(quant_loss, draws)
            for arm, (correct, problem_ms, stats) in arms.items():
                paired = pairs(full, correct)
                latency_delta = _differences(problem_ms, fixed_ms)
                summary = {
                    "task": task,
                    "variant": variant,
                    "arm": arm,
                    **stats,
                    **paired,
                    "fixed_gap": stats["accuracy"] - fixed_stats["accuracy"],
                    "quant_loss": mean(quant_loss),
                    "quant_loss_ci": list(quant_loss_ci),
                    "regret_ci": _bootstrap_interval(_differences(full, correct), draws),
                    "latency_delta_ms": mean(latency_delta),
                    "latency_delta_ms_ci": _bootstrap_interval(latency_delta, draws),
                    "matched_vs_fixed": _matched(stats["ms"], fixed_stats["ms"]),
                    "matched_transfer_refit": None,
                    "refit_gain": None,
                    "refit_gain_ci": None,
                }
                if arm.endswith(("_transfer", "_refit")):
                    rule = arm.rsplit("_", 1)[0]
                    transfer, _, transfer_stats = arms[f"{rule}_transfer"]
                    _, _, refit_stats = arms[f"{rule}_refit"]
                    summary["matched_transfer_refit"] = _matched(
                        refit_stats["ms"], transfer_stats["ms"]
                    )
                    if arm.endswith("_refit"):
                        gain = _differences(correct, transfer)
                        summary["refit_gain"] = mean(gain)
                        summary["refit_gain_ci"] = _bootstrap_interval(gain, draws)
                output.append(summary)
    return output
