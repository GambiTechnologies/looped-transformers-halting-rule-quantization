"""Pure ARC calibration helpers for the registered V2 stopping policies."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

import arc2_policy
import arc2_selection
import arc_policy


_FROZEN = "6bd942bbaefa91350f3197dba5417fdbf9ead9e8d8e324d6192d84ebbbb643a1"
_DECISION = Path("results/arc2/fit/decision.json")


def fixed_controls(metrics, target_ms):
    """Select a validation fixed depth and the first adjacent latency mixture."""
    target = float(target_ms)
    if not isfinite(target) or target <= 0:
        raise ValueError("Target latency must be finite and positive")
    depths = []
    for d in range(1, 5):
        name = f"d{d}"
        if name not in metrics:
            raise ValueError(f"Missing {name}")
        row = metrics[name]
        ms = float(row["ms"])
        if not isfinite(ms) or ms <= 0:
            raise ValueError("Fixed-depth latencies must be finite and positive")
        depths.append((d, int(row["correct"]), ms))
    eligible = [x for x in depths if 0.97 <= x[2] / target <= 1.03]
    if eligible:
        fixed = min(eligible, key=lambda x: (-x[1], abs(x[2] - target), x[0]))[0]
    else:
        fixed = min(depths, key=lambda x: (abs(x[2] - target), -x[1], x[0]))[0]
    mix = None
    for low, high in zip(depths, depths[1:]):
        lo_ms, hi_ms = low[2], high[2]
        if lo_ms == hi_ms or not min(lo_ms, hi_ms) <= target <= max(lo_ms, hi_ms):
            continue
        mix = {
            "low": low[0],
            "high": high[0],
            "fraction": (target - lo_ms) / (hi_ms - lo_ms),
        }
        break
    return {"fixed": fixed, "mix": mix}


def mixture(ids, mix):
    """Assign exactly the ties-to-even rounded number of deeper requests."""
    ids = list(ids)
    if len(ids) != 900 or any(not isinstance(x, str) for x in ids):
        raise ValueError("Mixture requires 900 string IDs")
    if len(set(ids)) != 900:
        raise ValueError("Mixture IDs must be unique")
    if not isinstance(mix, dict) or set(mix) != {"low", "high", "fraction"}:
        raise ValueError("Invalid mixture")
    low, high = mix["low"], mix["high"]
    fraction = mix["fraction"]
    if type(low) is not int or type(high) is not int or high != low + 1 or low < 1 or high > 4:
        raise ValueError("Mixture depths must be adjacent depths from one through four")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise ValueError("Mixture fraction must be numeric")
    fraction = float(fraction)
    if not isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Mixture fraction must be finite and between zero and one")
    order = sorted(ids)
    Random("23123-v2-mix").shuffle(order)
    deeper = round(900 * fraction)
    result = {key: low for key in ids}
    result.update({key: high for key in order[:deeper]})
    return result


def costs(dev, rows, v):
    """Build measured per-token-quartile costs for ARC2 finalist forecasts."""
    if v not in ("bf16", "loop", "rtn", "gptq") or not dev:
        raise ValueError("Variant and development set are required")
    names = [f"{kind}{d}" for kind in ("gate", "fixed") for d in range(1, 5)]
    expected = {(key, arm) for key in dev for arm in names}
    found = {}
    for row in rows:
        key, arm = row.get("id"), row.get("arm")
        if key not in dev or arm not in names:
            raise ValueError("Unexpected cost measurement")
        pair = key, arm
        if pair in found:
            raise ValueError("Duplicate cost measurement")
        ms = row.get("ms")
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not isfinite(ms) or ms <= 0:
            raise ValueError("Cost measurements must be finite and positive")
        found[pair] = float(ms)
    if set(found) != expected:
        raise ValueError("Missing cost measurement")
    lengths = []
    for problem in dev.values():
        tokens = problem.get("tokens")
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("Prompt token counts must be positive integers")
        lengths.append(tokens)
    cuts = np.quantile(lengths, [0.25, 0.5, 0.75]).tolist()
    bins = [[] for _ in range(4)]
    for key, problem in dev.items():
        bins[int(np.searchsorted(cuts, problem["tokens"]))].append(key)
    if any(not cell for cell in bins):
        raise ValueError("Empty prompt-length quartile")
    values = {}
    for kind in ("gate", "fixed"):
        name = f"{v}_{kind}"
        values[name] = [
            [mean(found[key, f"{kind}{depth}"] for key in cell) for depth in range(1, 5)]
            for cell in bins
        ]
    return {"cuts": cuts, "costs": values}


def _plan_depth(depth):
    """Make a gate plan whose first threshold hit is the requested fixed depth."""
    thresholds = [2.0, 2.0, 2.0]
    if depth < 4:
        thresholds[depth - 1] = 0.0
    return [None, "native", thresholds]


def _frozen_decision():
    raw = _DECISION.read_bytes()
    if sha256(raw).hexdigest() != _FROZEN:
        raise ValueError("Archived ARC2 decision hash mismatch")
    decision = json.loads(raw)
    if not decision.get("go") or set(decision.get("stages", {})) != {"bf16", "loop"}:
        raise ValueError("Archived ARC2 decision is incomplete")
    return decision


def run_arm(folder, layers, v, source, dev, fit, val, trace, measure):
    """Run the pure ARC calibration pipeline using caller-owned trace/measure hooks."""
    if layers not in (24, 48) or v not in ("bf16", "loop", "rtn", "gptq"):
        raise ValueError("Unsupported model arm")
    del folder  # Receipt storage belongs to the caller.
    if not val:
        raise ValueError("Validation set must not be empty")
    if layers == 24 and v in ("bf16", "loop"):
        frozen = _frozen_decision()
        if v == "bf16":
            bf = frozen["stages"]["bf16"]
            transfer = bf["plans"][bf["winner"]][2]
            refit = None
        else:
            bf = frozen["stages"]["bf16"]
            frozen_source = bf["plans"][bf["winner"]][2]
            if source != frozen_source:
                raise ValueError("24-loop source must match the frozen BF16 winner")
            transfer = frozen["selected"]["native"]["transfer"][2]
            refit = frozen["selected"]["native"]["refit"][2]
        plans = {"transfer_native": [v, "native", transfer]}
        plans.update({f"d{d}": [v, "fixed", d] for d in range(1, 5)})
        if refit is not None:
            plans["refit"] = [v, "native", refit]
        traces = trace("val", val)
        rows = measure("val", val, plans, traces, 2)
        metrics = arc_policy.summarize(rows, val, plans, 2)
        controls = fixed_controls(
            {f"d{d}": metrics[f"d{d}"] for d in range(1, 5)}, metrics["transfer_native"]["ms"]
        )
        eligible_sources = {}
        if v == "bf16":
            stage = frozen["stages"]["bf16"]
            eligible_sources = {name: stage["plans"][name][2] for name in stage["eligible"]}
        return dict(
            transfer=transfer,
            refit=refit,
            controls=controls,
            eligible_sources=eligible_sources,
            selection=frozen,
            plans=plans,
            metrics=metrics,
            costs=None,
            fit={"frozen_sha256": _FROZEN},
        )

    if not dev or not fit or not val:
        raise ValueError("Development, fit and validation data must be nonempty")
    if v == "bf16":
        variant = "bf16"
        assigned_source = None
    else:
        variant = v
        if source is None or len(source) != 3:
            raise ValueError("Quantized arms require a three-cutoff BF16 source")
        if source[0] != 2.0 or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not isfinite(x)
            for x in source
        ):
            raise ValueError("Source must contain finite cutoffs with the first disabled")
        assigned_source = [variant, "native", list(source)]
    forced = {f"gate{d}": [variant, "native", _plan_depth(d)[2]] for d in range(1, 5)}
    forced.update({f"fixed{d}": [variant, "fixed", d] for d in range(1, 5)})
    dev_traces = trace("dev", dev)
    dev_rows = measure("dev", dev, forced, dev_traces, 1)
    measured_costs = costs(dev, dev_rows, variant)
    fit_traces = trace("fit", fit)
    grid, fit_audit = arc2_policy.finalists(
        fit, fit_traces, measured_costs, variant, assigned_source
    )
    val_traces = trace("val", val)
    plans = dict(grid)
    if assigned_source:
        plans["transfer_native"] = assigned_source
        plans.update({f"d{d}": [variant, "fixed", d] for d in range(1, 5)})
    else:
        plans["full"] = [variant, "fixed", 4]
        plans.update({f"d{d}": [variant, "fixed", d] for d in range(1, 4)})
    val_rows = measure("val", val, plans, val_traces, 2)
    selection = arc2_selection.evaluate(val, list(grid), plans, val_rows, assigned_source)
    metric_rows = arc_policy.summarize(val_rows, val, plans, 2)
    fixed_metrics = {f"d{d}": metric_rows[f"d{d}"] for d in range(1, 4)}
    fixed_metrics["d4"] = metric_rows["d4"] if assigned_source else metric_rows["full"]
    if assigned_source:
        target = metric_rows["transfer_native"]["ms"]
    elif selection["winner"] is not None:
        target = metric_rows[selection["winner"]]["ms"]
    else:
        target = None
    fixed = fixed_controls(fixed_metrics, target) if target is not None else None
    transfer = (
        assigned_source[2]
        if assigned_source
        else (plans[selection["winner"]][2] if selection["winner"] is not None else None)
    )
    refit = plans[selection["winner"]][2] if assigned_source and selection["winner"] else None
    eligible_sources = (
        {name: grid[name][2] for name in selection["eligible"]} if v == "bf16" else {}
    )
    return dict(
        transfer=transfer,
        refit=refit,
        controls=fixed,
        eligible_sources=eligible_sources,
        selection=selection,
        plans=plans,
        metrics=metric_rows,
        costs=measured_costs,
        fit={"grid": fit_audit},
    )
