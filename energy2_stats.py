"""CPU-only paired energy and accuracy inference for the registered design."""

import math
from collections import defaultdict
from numbers import Real

import numpy as np

from arc_stats import _mcnemar


def _number(value, name, positive=True):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be {'positive and ' if positive else ''}finite")
    return value


def _finite(value):
    return float(value) if math.isfinite(value) else None


def _point(rows, a, b):
    if any(r[a] <= 0 or r[b] <= 0 for r in rows):
        return None
    scale = max(max(r[a], r[b]) for r in rows)
    x = math.fsum(r[a] / scale for r in rows)
    y = math.fsum(r[b] / scale for r in rows)
    return _finite(y / x) if x else None


def _fieller(rows, t):
    scale = max(max(r["a"], r["b"]) for r in rows)
    x = [r["a"] / scale for r in rows]
    y = [r["b"] / scale for r in rows]
    mx, my = math.fsum(x) / 8, math.fsum(y) / 8
    dx, dy = [], []
    for session in (1, 2):
        for order in (0, 1):
            ids = [i for i, r in enumerate(rows) if r["session"] == session and r["order"] == order]
            gx = math.fsum(x[i] for i in ids) / 2
            gy = math.fsum(y[i] for i in ids) / 2
            dx.extend(x[i] - gx for i in ids)
            dy.extend(y[i] - gy for i in ids)
    k = t * t / 32  # pooled within-cell covariance / (4 residual df * 8 pairs)
    aa = mx * mx - k * math.fsum(v * v for v in dx)
    bb = -2 * mx * my + 2 * k * math.fsum(u * v for u, v in zip(dx, dy))
    cc = my * my - k * math.fsum(v * v for v in dy)
    if aa <= 0:
        return None
    disc = bb * bb - 4 * aa * cc
    if disc < 0:
        return None
    root = math.sqrt(disc)
    q = -0.5 * (bb + math.copysign(root, bb))
    bounds = [-bb / (2 * aa)] * 2 if q == 0 else sorted([q / aa, cc / q])
    return bounds if all(math.isfinite(v) for v in bounds) else None


def ratio(rows):
    """Analyze eight paired blocks, assuming independent normal cell residuals
    with a common covariance across the four session-by-order cells. Fieller
    intervals use four residual degrees of freedom and grand means. Sensitivity
    ratios are point estimates; nonpositive net energy makes them unresolved.
    """
    if not isinstance(rows, (list, tuple)) or len(rows) != 8:
        raise ValueError("rows must contain exactly eight pairs")
    clean, seen = [], set()
    fields = ("a", "b", "integrated_a", "integrated_b", "net_a", "net_b")
    for row in rows:
        if not isinstance(row, dict) or not all(
            k in row for k in ("session", "block", "order", *fields)
        ):
            raise ValueError("each pair requires session, block, order and energy fields")
        session, block, order = row["session"], row["block"], row["order"]
        if (
            type(session) is not int
            or session not in (1, 2)
            or type(block) is not int
            or block not in range(4)
            or type(order) is not int
            or order not in (0, 1)
        ):
            raise ValueError("invalid session, block, or order")
        if (session, block) in seen:
            raise ValueError("duplicate session and block")
        seen.add((session, block))
        clean.append(
            dict(
                session=session,
                block=block,
                order=order,
                **{k: _number(row[k], k, not k.startswith("net_")) for k in fields},
            )
        )
    clean.sort(key=lambda r: (r["session"], r["block"]))
    if any(sum(r["order"] == 1 for r in clean if r["session"] == s) != 2 for s in (1, 2)):
        raise ValueError("each session requires two pairs in each order")
    sensitivities = {}
    for name, a, b in (
        ("energy", "a", "b"),
        ("integrated", "integrated_a", "integrated_b"),
        ("net", "net_a", "net_b"),
    ):
        sensitivities[name] = {
            "ratio": _point(clean, a, b),
            "session": {
                str(s): _point([r for r in clean if r["session"] == s], a, b) for s in (1, 2)
            },
            "order": {str(o): _point([r for r in clean if r["order"] == o], a, b) for o in (0, 1)},
            "leave_one_out": [
                {
                    "session": r["session"],
                    "block": r["block"],
                    "ratio": _point(clean[:i] + clean[i + 1 :], a, b),
                }
                for i, r in enumerate(clean)
            ],
        }
    ci = _fieller(clean, 4.31465604888675)
    one = _fieller(clean, 3.49540593251646)
    values = []
    for v in sensitivities.values():
        values.extend(
            [
                v["ratio"],
                *v["session"].values(),
                *v["order"].values(),
                *(x["ratio"] for x in v["leave_one_out"]),
            ]
        )
    diagnostics = {
        "all_below_0.95": all(v is not None and v < 0.95 for v in values),
        "all_below_1": all(v is not None and v < 1 for v in values),
        "all_above_1": all(v is not None and v > 1 for v in values),
    }
    diagnostics["equivalent"] = all(v is not None and 0.95 < v < 1.05 for v in values)
    conclusion = "unresolved"
    if ci is not None:
        if ci[1] < 0.95 and diagnostics["all_below_1"]:
            conclusion = "material"
        elif ci[1] < 1 and diagnostics["all_below_1"]:
            conclusion = "lower"
        elif ci[0] > 1 and diagnostics["all_above_1"]:
            conclusion = "higher"
    return {
        "ratio": sensitivities["energy"]["ratio"],
        "ci": ci,
        "one": one,
        "sensitivities": sensitivities,
        "consistency": diagnostics,
        "conclusion": conclusion,
    }


def _upper(count, n):
    """Invert the Chernoff lower-tail bound for an independent Bernoulli sum.

    The binomial moment generating function with the same average probability
    bounds the product for unequal probabilities. Split alpha over wins/losses.
    """
    if count == n:
        return 1.0
    x = count / n
    lo, hi = x, 1.0
    for _ in range(50):
        p = (lo + hi) / 2
        if p == 1:
            break
        kl = (1 - x) * math.log((1 - x) / (1 - p))
        if x:
            kl += x * math.log(x / p)
        if n * kl < math.log(2 / 0.0125):
            lo = p
        else:
            hi = p
    return hi


def accuracy(rows, seed):
    """Analyze 240 paired questions, resampling independently within fixed
    session/source/stratum cells. Questions are independent within and across
    cells; the observed cell proportions define the target population. Sparse
    discordance uses a conservative simultaneous bound for
    the separate win and loss probabilities, in addition to the bootstrap lower bound.
    """
    if not isinstance(rows, (list, tuple)) or len(rows) != 240:
        raise ValueError("rows must contain exactly 240 questions")
    groups, ids = defaultdict(list), set()
    for row in rows:
        if not isinstance(row, dict) or not all(
            k in row for k in ("id", "session", "source", "stratum", "a", "b")
        ):
            raise ValueError("each question requires id, session, source, stratum, a and b")
        ident, session, source, stratum = (row[k] for k in ("id", "session", "source", "stratum"))
        if (
            not isinstance(ident, str)
            or not ident
            or type(session) is not int
            or session not in (1, 2)
            or not all(isinstance(x, str) and x for x in (source, stratum))
        ):
            raise ValueError("invalid question identifiers or session")
        if ident in ids:
            raise ValueError("duplicate question id")
        ids.add(ident)
        if any(type(row[k]) not in (bool, int) or row[k] not in (0, 1) for k in ("a", "b")):
            raise ValueError("correctness must be binary")
        groups[(session, source, stratum)].append((ident, int(row["b"]) - int(row["a"])))
    if {k[0] for k in groups} != {1, 2}:
        raise ValueError("both sessions are required")
    draws = np.zeros(10000, dtype=float)
    rng = np.random.default_rng(seed)
    wins = losses = 0
    session_sums = {1: 0, 2: 0}
    session_n = {1: 0, 2: 0}
    for key in sorted(groups):
        values = np.array([v for _, v in sorted(groups[key])], dtype=np.int8)
        n = len(values)
        wins += int(np.count_nonzero(values == 1))
        losses += int(np.count_nonzero(values == -1))
        session_sums[key[0]] += int(values.sum())
        session_n[key[0]] += n
        for start in range(0, 10000, max(1, min(10000, 1000000 // n))):
            stop = min(10000, start + max(1, min(10000, 1000000 // n)))
            draws[start:stop] += values[rng.integers(n, size=(stop - start, n))].sum(axis=1)
    draws /= 240
    delta = (wins - losses) / 240
    lower = float(np.quantile(draws, 0.0125))
    sparse = wins < 5 or losses < 5
    if sparse:
        lower = min(lower, 1 - _upper(240 - wins, 240) - _upper(losses, 240))
    return {
        "delta": delta,
        "wins": wins,
        "losses": losses,
        "mcnemar": _mcnemar(wins, losses),
        "lower": lower,
        "session": {str(s): session_sums[s] / session_n[s] for s in (1, 2)},
        "ci": np.quantile(draws, [0.025, 0.975]).tolist(),
        "sparse_protection": sparse,
    }
