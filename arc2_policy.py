"""Deterministic native threshold grid and validation selection."""

import numpy as np

from arc_policy import pick, replay


def finalists(fit, traces, costs, v, transfer=None):
    """Select at most one eligible native grid point per second-exit bin."""
    keys = sorted(fit)
    if not keys:
        raise ValueError("Fit set must not be empty")
    rows = [traces[v, k] for k in keys]
    labels = np.asarray([fit[k]["label"] for k in keys])
    options = np.asarray([r["choices"] for r in rows])
    scores = np.asarray([r["native"][:3] for r in rows], dtype=float)
    bins = np.searchsorted(costs["cuts"], [fit[k]["tokens"] for k in keys])
    table = np.asarray(costs["costs"][v + "_gate"], dtype=float)[bins]
    fixed = np.asarray(costs["costs"][v + "_fixed"], dtype=float)[bins, 3]
    if not (np.isfinite(scores).all() and np.isfinite(table).all() and np.isfinite(fixed).all()):
        raise ValueError("Scores and costs must be finite")
    idx = np.arange(len(keys))
    if transfer is None:
        target = 0.70 * float(fixed.mean())
        band = 0.04
    else:
        depths = np.array([replay(row, transfer)[0] - 1 for row in rows])
        target = 0.985 * float(table[idx, depths].mean())
        band = 0.012
    if not np.isfinite(target) or target <= 0:
        raise ValueError("Target cost must be finite and positive")

    quantiles = np.arange(0, 100, 2) / 100
    q2 = np.append(np.quantile(scores[:, 1], quantiles, method="linear"), 2.0)
    q3 = np.append(np.quantile(scores[:, 2], quantiles, method="linear"), 2.0)
    seen = set()
    eligible = []
    for i, threshold2 in enumerate(q2):
        for j, threshold3 in enumerate(q3):
            depths = np.where(
                scores[:, 0] >= 2.0,
                0,
                np.where(scores[:, 1] >= threshold2, 1, np.where(scores[:, 2] >= threshold3, 2, 3)),
            )
            signature = depths.tobytes()
            if signature in seen:
                continue
            seen.add(signature)
            ms = float(table[idx, depths].mean())
            if not np.isfinite(ms):
                raise ValueError("Predicted cost must be finite")
            if abs(ms / target - 1) <= band:
                fraction = float(np.mean(depths == 1))
                eligible.append(
                    dict(
                        index=i * len(q3) + j,
                        thresholds=[2.0, float(threshold2), float(threshold3)],
                        hits=int(np.sum(options[idx, depths] == labels)),
                        predicted_ms=ms,
                        second_exit_fraction=fraction,
                        bin=min(int(fraction * 10), 6),
                    )
                )
    ranked = sorted(
        eligible, key=lambda x: (-x["hits"], abs(x["predicted_ms"] - target), x["index"])
    )
    best = {}
    for rank, candidate in enumerate(ranked, 1):
        candidate["rank"] = rank
        best.setdefault(candidate["bin"], candidate)
    selected = sorted(best.values(), key=lambda x: x["index"])
    plans = {f"g{x['index']:04d}": [v, "native", x["thresholds"]] for x in selected}
    details = {
        f"g{x['index']:04d}": {
            k: x[k] for k in ("hits", "predicted_ms", "second_exit_fraction", "rank")
        }
        for x in selected
    }
    return plans, dict(
        unique=len(seen), target_ms=target, eligible=len(eligible), finalists=details
    )


def winner(metrics, names, changes=None):
    """Pick an eligible validation winner in the supplied grid order."""
    if changes is None:
        base = metrics["full"]["ms"]
        return pick(metrics, names, 0.65 * base, 0.75 * base, 0.70 * base)
    target = metrics["transfer_native"]["ms"]
    changed = [name for name in names if changes[name] > 0]
    return pick(metrics, changed, 0.97 * target, target, target)
