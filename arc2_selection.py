"""Select on unrotated validation only. The measurement function also supports log replay."""

from collections import Counter, defaultdict
from statistics import median
import numpy as np

from arc2_policy import finalists, winner
import arc_policy as old
from data import SEED


def controls(cal, fit, costs, v, source):
    coupled, details = old.shortlist(cal, fit, costs, v, source)
    plans = {"margin": coupled["margin"], "scalar": coupled["s0" if source is None else "scalar"]}
    if source is None:
        plans["full"] = [v, "fixed", 4]
    else:
        plans.update({"transfer_" + k: x for k, x in source.items()})
        plans.update({f"d{d}": [v, "fixed", d] for d in range(1, 5)})
    return plans, dict(plans=coupled, fit=details)


def evaluate(val, grid, plans, rows, source, draws=2000):
    """Conditional sensitivity to resampling matched validation blocks, with fixed finalists."""
    metrics = old.summarize(rows, val, plans, 2)
    anchor = "transfer_native" if source else "full"
    options = [anchor, *grid]
    ms = defaultdict(list)
    choices = {}
    for r in rows:
        key = r["arm"], r["id"]
        choices[key] = r["choice"]
        ms[key].append(r["ms"])

    def cell(a, k):
        c = choices[a, k]
        return (int(c == val[k]["label"]), median(ms[a, k]), int(c != choices[anchor, k]))

    keys = sorted(val)
    table = np.array([[cell(a, k) for a in options] for k in keys])
    changed = {a: int(n) for a, n in zip(options, table[:, :, 2].sum(0))}

    def select(m, c):
        return winner(m, grid, c if source else None)

    best = select(metrics, changed)
    eligible = [a for a in grid if winner(metrics, [a], changed if source else None)]
    groups = defaultdict(lambda: defaultdict(list))
    for i, k in enumerate(keys):
        p = val[k]
        groups[p["stratum"]][p["block"]].append(i)
    rng = np.random.default_rng(SEED)
    samples = np.zeros((draws, len(options), 3))
    for level in sorted(groups):
        blocks = groups[level]
        indices = np.array([blocks[b] for b in sorted(blocks)])
        totals = table[indices].sum(axis=1)
        samples += totals[rng.integers(len(indices), size=(draws, len(indices)))].sum(axis=1)
    counts = Counter()
    for sample in samples:
        scores = {
            a: dict(correct=int(h), ms=t / len(keys)) for a, (h, t, _) in zip(options, sample)
        }
        changes = {a: n for a, (_, _, n) in zip(options, sample)}
        counts[select(scores, changes) or "none"] += 1
    return dict(
        metrics=metrics,
        changed_vs_anchor=changed,
        eligible=eligible,
        winner=best,
        validation_resamples=dict(counts),
    )


def select(cal, val, fit, costs, measure):
    result = {}
    source = None
    for v in old.VARIANTS:
        grid, audit = finalists(cal, fit, costs, v, source["native"] if source else None)
        arms, coupled = controls(cal, fit, costs, v, source)
        plans = grid | arms
        rows = measure(v, plans)
        record = evaluate(val, grid, plans, rows, source)
        result[v] = dict(plans=plans, fit=audit, coupled=coupled, **record)
        best = record["winner"]
        if best is None:
            return dict(go=False, reason=f"{v} validation failed", stages=result)
        if v == "bf16":
            source = {
                rule: ["loop", *plans[arm][1:]]
                for rule, arm in (("native", best), ("scalar", "scalar"), ("margin", "margin"))
            }
    metrics = result["loop"]["metrics"]
    deployment = (
        best
        if metrics[best]["correct"] > metrics["transfer_native"]["correct"]
        else "transfer_native"
    )
    selected = {}
    for rule in source:
        transfer = "transfer_" + rule
        t = metrics[transfer]["ms"]
        refit = (
            best
            if rule == "native"
            else old.pick(metrics, [transfer, rule], 0.97 * t, t, t, prefer=transfer)
        )
        selected[rule] = dict(transfer=source[rule], refit=plans[refit], winner=refit, target_ms=t)
    return dict(go=True, stages=result, selected=selected, deployment=deployment)
