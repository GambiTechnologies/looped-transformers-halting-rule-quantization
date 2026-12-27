"""Paired problem-level comparisons and fixed-prefix decomposition."""

from math import comb, isfinite
import numpy as np
from analysis import BOOTSTRAP_DRAWS
from statistics import mean, median


def _time(value):
    if isinstance(value, bool):
        raise ValueError("timings must be finite positive numbers")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("timings must be finite positive numbers") from exc
    if not isfinite(value) or value <= 0:
        raise ValueError("timings must be finite positive numbers")
    return value


def compare(candidate, reference, seed):
    """Compare matched correctness and median timings by problem."""
    if not candidate or candidate.keys() != reference.keys():
        raise ValueError("paired samples must have equal, nonempty keys")
    accuracy, latency = [], []
    candidate_times, reference_times = [], []
    wins = losses = 0
    for problem_id in sorted(candidate):
        c, ct = candidate[problem_id]
        r, rt = reference[problem_id]
        if not isinstance(c, bool) or not isinstance(r, bool):
            raise ValueError("correctness values must be bool")
        ct, rt = _time(ct), _time(rt)
        wins += c and not r
        losses += r and not c
        accuracy.append(int(c) - int(r))
        latency.append(ct - rt)
        candidate_times.append(ct)
        reference_times.append(rt)
    n = len(accuracy)
    # Use the same problem indices for latency and score, in bounded batches.
    rng = np.random.default_rng(seed)
    values = np.column_stack((accuracy, latency))
    draws = np.empty((BOOTSTRAP_DRAWS, 2))
    for start in range(0, len(draws), 250):
        batch = draws[start : start + 250]
        indices = rng.integers(0, n, size=(len(batch), n))
        batch[:] = values[indices].mean(axis=1)
    gain_ci, time_ci = np.quantile(draws, [0.025, 0.975], axis=0).T.tolist()
    discordant = wins + losses
    p = min(
        1.0,
        2 * (sum(comb(discordant, k) for k in range(min(wins, losses) + 1)) / (1 << discordant)),
    )
    ref_mean = mean(reference_times)
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "gain": mean(accuracy),
        "gain_ci": gain_ci,
        "delta_ms": mean(latency),
        "delta_ms_ci": time_ci,
        "matched": abs(mean(candidate_times) - ref_mean) <= 0.05 * ref_mean + 1e-12,
        "p": p,
    }


def decompose(rows):
    """Decompose native latency differences using matched fixed-depth probes."""
    panel = {}
    ids = set()
    for row in rows:
        problem_id, variant, rule = row["id"], row["variant"], row["rule"]
        depth, repeat = row["depth"], row["repeat"]
        if variant not in ("bf16", "loop") or rule not in ("fixed", "native"):
            raise ValueError("invalid variant or rule")
        if type(depth) is not int or depth not in range(1, 5):
            raise ValueError("depth must be an integer from 1 to 4")
        if type(repeat) is not int or repeat not in (0, 1, 2):
            raise ValueError("repeat must be 0, 1, or 2")
        key = (problem_id, variant, rule, depth if rule == "fixed" else None, repeat)
        if key in panel:
            raise ValueError("duplicate probe")
        panel[key] = (depth, _time(row["ms"]))
        ids.add(problem_id)
    if not ids:
        raise ValueError("empty panel")
    totals = {
        key: []
        for key in ("bf16_ms", "loop_ms", "execution_ms", "decision_ms", "residual_ms", "delta_ms")
    }
    changed = 0
    for problem_id in sorted(ids):
        native, depths, fixed = {}, {}, {}
        for variant in ("bf16", "loop"):
            try:
                probes = [panel[(problem_id, variant, "native", None, r)] for r in range(3)]
                if len({depth for depth, _ in probes}) != 1:
                    raise ValueError("native depth must be deterministic")
                depths[variant] = probes[0][0]
                native[variant] = median(ms for _, ms in probes)
                for depth in range(1, 5):
                    fixed[variant, depth] = median(
                        panel[(problem_id, variant, "fixed", depth, r)][1] for r in range(3)
                    )
            except KeyError as exc:
                raise ValueError("incomplete probe panel") from exc
        b, q = depths["bf16"], depths["loop"]
        changed += b != q
        delta = native["loop"] - native["bf16"]
        execution = fixed["loop", b] - fixed["bf16", b]
        decision = fixed["loop", q] - fixed["loop", b]
        for key, value in (
            ("bf16_ms", native["bf16"]),
            ("loop_ms", native["loop"]),
            ("execution_ms", execution),
            ("decision_ms", decision),
            ("residual_ms", delta - execution - decision),
            ("delta_ms", delta),
        ):
            totals[key].append(value)
    return {
        "n": len(ids),
        "changed": changed,
        **{key: mean(values) for key, values in totals.items()},
    }
