"""Deterministic one-token replay and calibration. No model or test labels needed to schedule."""

from collections import defaultdict
from random import Random
from statistics import mean, median

import numpy as np

from data import SEED

SLOPES = (0, -0.5, 0.5, -1, 1, -2, 2)
VARIANTS = ("bf16", "loop")


def gate(intercept, slope):
    z = intercept + slope * np.arange(-1, 2)
    return (1 / (1 + np.exp(-z))).tolist()


def replay(row, plan):
    """Return depth, constrained option and unconstrained vocabulary token."""
    v, rule, value = plan
    if v != row["variant"]:
        raise ValueError("Wrong trace variant")
    if rule == "fixed":
        d = value
    elif rule in ("native", "margin"):
        thresholds = value if isinstance(value, list) else [value] * 3
        if len(thresholds) != 3:
            raise ValueError("Three thresholds required")
        d = next((i + 1 for i in range(3) if row[rule][i] >= thresholds[i]), 4)
    else:
        raise ValueError(rule)
    return d, row["choices"][d - 1], row["top"][d - 1]


def summarize(timings, problems, arms, repeats):
    """One latency and correctness estimate per arm, with complete coverage."""
    groups = defaultdict(list)
    for r in timings:
        if r["arm"] not in arms or r["id"] not in problems or not 0 < r["ms"] < float("inf"):
            raise ValueError("Unexpected measurement")
        groups[r["arm"], r["id"]].append(r)
    result = {}
    for arm in arms:
        hits, timings_ms = [], []
        for k, p in problems.items():
            g = groups[arm, k]
            if (
                sorted(x["repeat"] for x in g) != list(range(repeats))
                or len({(x["depth"], x["choice"], x["top"]) for x in g}) != 1
            ):
                raise ValueError(f"Incomplete or unstable {arm} on {k}")
            hits.append(g[0]["choice"] == p["label"])
            timings_ms.append(median(x["ms"] for x in g))
        result[arm] = dict(ms=mean(timings_ms), correct=sum(hits), n=len(hits))
    return result


def pick(metrics, names, lo, hi, target, prefer=None):
    eligible = [a for a in names if lo <= metrics[a]["ms"] <= hi]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda a: (-metrics[a]["correct"], a != prefer, abs(metrics[a]["ms"] - target)),
    )


def dev_costs(dev, times):
    """Depth costs in prompt length quartiles. Empty bins would invalidate forecasts."""
    lengths = [x["tokens"] for x in dev.values()]
    cuts = np.quantile(lengths, [0.25, 0.5, 0.75]).tolist()
    groups = defaultdict(list)
    for r in times:
        i = int(np.searchsorted(cuts, dev[r["id"]]["tokens"]))
        groups[r["arm"], i].append(r["ms"])
    return dict(
        cuts=cuts,
        costs={
            name: [[mean(groups[f"{name}{d}", i]) for d in range(1, 5)] for i in range(4)]
            for name in ("bf16_gate", "loop_gate", "bf16_fixed", "loop_fixed")
        },
    )


def shortlist(fit, traces, costs, v, targets=None):
    """Keep one fit winner per slope, and one separate vocabulary margin control."""
    keys = sorted(fit)
    labels = np.array([fit[k]["label"] for k in keys])
    rows = [traces[v, k] for k in keys]
    options = np.array([r["choices"] for r in rows])
    bins = np.searchsorted(costs["cuts"], [fit[k]["tokens"] for k in keys])
    table = np.array(costs["costs"][v + "_gate"])[bins]
    idx = np.arange(len(keys))
    baseline = np.mean(np.array(costs["costs"][v + "_fixed"])[bins, 3])
    candidates = {}
    details = {}
    controls = ("margin", "scalar") if targets else ("margin",)
    for slope in (*SLOPES, *controls):
        margin = slope == "margin"
        rule = "margin" if margin else "native"
        scores = np.array([row[rule][:3] for row in rows])
        name = slope if isinstance(slope, str) else f"s{slope}"
        if margin:
            grid = np.unique(np.quantile(scores, np.linspace(0, 1, 301))).tolist()
        else:
            grid = [gate(a / 20, 0 if slope == "scalar" else slope) for a in range(-240, 121)]
        if targets is None:
            target = 0.70 * baseline
        else:
            original = targets[name if name in controls else "native"]
            depths = np.array([replay(r, original)[0] - 1 for r in rows])
            target = 0.985 * float(np.mean(table[idx, depths]))
        metrics = []
        for value in grid:
            crossed = scores >= value
            d = np.where(crossed.any(axis=1), crossed.argmax(axis=1), 3)
            ms = float(table[idx, d].mean())
            metrics.append((int((options[idx, d] == labels).sum()), ms, value))
        band = 0.04 if targets is None else 0.012
        possible = [r for r in metrics if abs(r[1] / target - 1) <= band]
        winner = (
            min(possible, key=lambda r: (-r[0], abs(r[1] - target)))
            if possible
            else min(metrics, key=lambda r: abs(r[1] - target))
        )
        candidates[name] = [v, rule, winner[2]]
        details[name] = dict(
            hits=winner[0], predicted_ms=winner[1], target_ms=target, within_fit_band=bool(possible)
        )
    return candidates, details


def source(plans, metrics):
    base = metrics["full"]["ms"]
    name = pick(
        metrics, [k for k in plans if k.startswith("s")], 0.65 * base, 0.75 * base, 0.70 * base
    )
    if name is None:
        return None
    return dict(
        native=["loop", *plans[name][1:]],
        scalar=["loop", *plans["s0"][1:]],
        margin=["loop", *plans["margin"][1:]],
        winner=name,
    )


def select(plans, metrics):
    result = {}
    for rule, choices in (
        ("native", [f"s{s}" for s in SLOPES]),
        ("scalar", ["scalar"]),
        ("margin", ["margin"]),
    ):
        t = "transfer_" + rule
        target = metrics[t]["ms"]
        winner = pick(metrics, [t, *choices], 0.97 * target, target, target, prefer=t)
        result[rule] = dict(
            transfer=plans[t],
            refit=plans[winner],
            winner=winner,
            identical=plans[t] == plans[winner],
            target_ms=target,
            eligible=[a for a in [t, *choices] if 0.97 * target <= metrics[a]["ms"] <= target],
        )
    return result


def test_design(problems, selected, metrics):
    """Assign the secondary panel and the fixed-depth mixture before test inference."""
    by_level = defaultdict(set)
    for p in problems.values():
        by_level[p["stratum"]].add(p["block"])
    rng = Random(SEED + 508)
    blocks = []
    for level in sorted(by_level):
        pool = sorted(by_level[level])
        blocks.extend(rng.sample(pool, len(pool) // 5))
    primary = dict(transfer=selected["native"]["transfer"], refit=selected["native"]["refit"])
    controls = {f"d{d}": ["loop", "fixed", d] for d in range(1, 5)}
    controls.update(bf16_full=["bf16", "fixed", 4], bf16_native=["bf16", *primary["transfer"][1:]])
    for rule in ("scalar", "margin"):
        for name in ("transfer", "refit"):
            controls[rule + "_" + name] = selected[rule][name]
    t = selected["native"]["target_ms"]
    fixed = [f"d{d}" for d in range(1, 5)]
    near = pick(metrics, fixed, 0.97 * t, 1.03 * t, t)
    closest = near or min(fixed, key=lambda k: abs(metrics[k]["ms"] - t))
    mix = None
    for a, b in zip(fixed, fixed[1:]):
        low, high = metrics[a]["ms"], metrics[b]["ms"]
        if low <= t <= high and low < high:
            mix = {}
            for level in sorted(by_level):
                for panel in (False, True):
                    ids = sorted(
                        k
                        for k, r in problems.items()
                        if r["stratum"] == level and (r["block"] in blocks) == panel
                    )
                    rng.shuffle(ids)
                    n = round(len(ids) * (t - low) / (high - low))
                    mix.update({k: b if i < n else a for i, k in enumerate(ids)})
            break
    return dict(
        primary=primary,
        controls=controls,
        secondary_blocks=blocks,
        closest=closest,
        fixed_in_band=near is not None,
        mix=mix,
    )
