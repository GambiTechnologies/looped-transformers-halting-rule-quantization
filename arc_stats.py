"""Paired accuracy and timing estimates for one comparison.

Confidence intervals are percentile bootstrap intervals. Accuracy resamples
problems within each stratum; timing resamples whole request blocks within each
stratum, preserving the pairing between candidates. Independent sampling units
(problems for accuracy and blocks for timing) within strata are assumed.
"""

import math
from collections import defaultdict
from numbers import Real

import numpy as np

_DRAWS = 10_000
_MAX_INDICES = 1_000_000


def _mcnemar(wins, losses):
    """Two-sided exact conditional binomial test of discordant pairs."""
    n = wins + losses
    k = min(wins, losses)
    if not n:
        return 1.0
    term = 1
    tail = 1
    for i in range(1, k + 1):
        term = term * (n - i + 1) // i
        tail += term
    return min(1.0, (2 * tail) / (1 << n))


def estimate(rows, seed):
    """Return JSON-ready paired estimates for nonempty, uniquely identified rows.

    Each row must contain string id, stratum and block; boolean a and b; and
    finite positive numeric ms_a and ms_b. Blocks must have equal numbers of
    problems within each stratum. The seed is passed to NumPy's default_rng.
    """
    groups = defaultdict(list)
    ids = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        try:
            ident, stratum, block = row["id"], row["stratum"], row["block"]
            a, b = row["a"], row["b"]
            ms_a, ms_b = row["ms_a"], row["ms_b"]
        except KeyError as exc:
            raise ValueError(f"missing field: {exc.args[0]}") from exc
        if not all(isinstance(value, str) for value in (ident, stratum, block)):
            raise ValueError("id, stratum, and block must be strings")
        if ident in ids:
            raise ValueError(f"duplicate id: {ident}")
        ids.add(ident)
        if not isinstance(a, bool) or not isinstance(b, bool):
            raise ValueError("a and b must be bool")
        for value in (ms_a, ms_b):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError("timings must be finite positive numbers")
            if not math.isfinite(value) or value <= 0:
                raise ValueError("timings must be finite positive numbers")
        groups[stratum].append((ident, block, a, b, float(ms_a), float(ms_b)))
    if not ids:
        raise ValueError("rows must not be empty")

    rng = np.random.default_rng(seed)
    gain_draws = np.zeros(_DRAWS)
    time_a_draws = np.zeros(_DRAWS)
    time_b_draws = np.zeros(_DRAWS)
    wins = losses = 0
    total_a = total_b = 0.0
    for stratum in sorted(groups):
        group = sorted(groups[stratum])
        differences = np.array([int(row[2]) - int(row[3]) for row in group])
        wins += int(np.count_nonzero(differences == 1))
        losses += int(np.count_nonzero(differences == -1))
        blocks = defaultdict(list)
        for _, block, _, _, ms_a, ms_b in group:
            blocks[block].append((ms_a, ms_b))
        if len({len(block) for block in blocks.values()}) != 1:
            raise ValueError(f"blocks must be equally sized within stratum {stratum!r}")
        block_sums = np.array([np.sum(blocks[key], axis=0) for key in sorted(blocks)])
        total_a += float(block_sums[:, 0].sum())
        total_b += float(block_sums[:, 1].sum())
        for values, output_a, output_b in (
            (differences, gain_draws, None),
            (block_sums, time_a_draws, time_b_draws),
        ):
            size = len(values)
            batch = max(1, min(_DRAWS, _MAX_INDICES // size))
            for start in range(0, _DRAWS, batch):
                stop = min(start + batch, _DRAWS)
                sampled = values[rng.integers(size, size=(stop - start, size))]
                sums = sampled.sum(axis=1)
                if output_b is None:
                    output_a[start:stop] += sums
                else:
                    output_a[start:stop] += sums[:, 0]
                    output_b[start:stop] += sums[:, 1]

    gain_ci = np.quantile(gain_draws / len(ids), [0.025, 0.975]).tolist()
    ratio_ci = np.quantile(time_a_draws / time_b_draws, [0.025, 0.975]).tolist()
    return {
        "n": len(ids),
        "wins": wins,
        "losses": losses,
        "gain": (wins - losses) / len(ids),
        "gain_ci": gain_ci,
        "p": _mcnemar(wins, losses),
        "ratio": total_a / total_b,
        "ratio_ci": ratio_ci,
        "matched": bool(ratio_ci[0] >= 0.95 and ratio_ci[1] <= 1.05),
    }
