"""CPU-only validation of the Phase B energy measurement protocol."""

import math
import statistics
from numbers import Real


_ARMS = ("A", "B", "F", "H")
_MODES = ("off", "hz5", "hz10")


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def _within(value, limit, inclusive):
    # Treat rounding at the threshold as equality, preserving strict boundaries.
    equal = math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-15)
    return (value < limit and not equal) or (inclusive and equal)


def evaluate(rows):
    """Validate 48 windows and return aggregate measurement diagnostics.

    Blocks 0-1 and 2-3 are the chronological halves. Pair keys name the
    numerator and denominator; all energy-per-request values are gross.
    Malformed inputs or unrepresentable derived values raise ValueError.
    """
    if not isinstance(rows, (list, tuple)) or len(rows) != 48:
        raise ValueError("rows must contain exactly 48 windows")
    windows = {}
    for row in rows:
        if not isinstance(row, dict) or not all(
            key in row for key in ("block", "arm", "mode", "seconds", "j", "integral", "count")
        ):
            raise ValueError(
                "each window requires block, arm, mode, seconds, j, integral and count"
            )
        block, arm, mode = row["block"], row["arm"], row["mode"]
        if (
            type(block) is not int
            or block not in range(4)
            or not isinstance(arm, str)
            or arm not in _ARMS
            or not isinstance(mode, str)
            or mode not in _MODES
        ):
            raise ValueError("invalid block, arm or mode")
        key = (block, arm, mode)
        if key in windows:
            raise ValueError("duplicate window")
        count = row["count"]
        if type(count) is not int or count <= 0:
            raise ValueError("count must be a positive integer")
        integral = row["integral"]
        if mode == "off":
            if integral is not None:
                raise ValueError("off windows must have integral None")
        else:
            integral = _positive(integral, "integral")
        windows[key] = {
            "seconds": _positive(row["seconds"], "seconds"),
            "j": _positive(row["j"], "j"),
            "integral": integral,
            "count": _positive(count, "count"),
        }

    def aggregate(arm, mode, blocks, field):
        selected = [windows[block, arm, mode] for block in blocks]
        return math.fsum(row[field] for row in selected) / math.fsum(
            row["count"] for row in selected
        )

    def pair_ratio(num, den, mode, blocks, field):
        return aggregate(num, mode, blocks, field) / aggregate(den, mode, blocks, field)

    failures, arms, pairs = [], {}, {}
    try:
        for arm in _ARMS:
            modes = {}
            for mode in _MODES:
                selected = [windows[block, arm, mode] for block in range(4)]
                modes[mode] = {
                    "integrated_j_per_request": None
                    if mode == "off"
                    else aggregate(arm, mode, range(4), "integral"),
                    "counter_j_per_request": aggregate(arm, mode, range(4), "j"),
                    "throughput": math.fsum(row["count"] for row in selected)
                    / math.fsum(row["seconds"] for row in selected),
                }
            disagreement = max(
                abs(windows[block, arm, mode]["integral"] / windows[block, arm, mode]["j"] - 1)
                for block in range(4)
                for mode in ("hz5", "hz10")
            )
            if not _within(disagreement, 0.05, True):
                failures.append(f"{arm}: window disagreement")
            energy_change = abs(
                modes["hz10"]["integrated_j_per_request"] / modes["hz5"]["integrated_j_per_request"]
                - 1
            )
            if not _within(energy_change, 0.02, False):
                failures.append(f"{arm}: hz10 vs hz5 energy")
            for mode in ("hz5", "hz10"):
                change = abs(modes[mode]["throughput"] / modes["off"]["throughput"] - 1)
                if not _within(change, 0.03, False):
                    failures.append(f"{arm}: {mode} throughput")
            arms[arm] = {"modes": modes, "worst_disagreement": disagreement}

        for num, den in (("B", "A"), ("H", "F")):
            name = f"{num}/{den}"
            block_ratios = [pair_ratio(num, den, "hz5", [block], "integral") for block in range(4)]
            full = pair_ratio(num, den, "hz5", range(4), "integral")
            # Scaling before sample standard deviation keeps large ratios finite.
            scale = max(block_ratios)
            scaled = [value / scale for value in block_ratios]
            cv = statistics.stdev(scaled) / statistics.mean(scaled)
            halves = [
                pair_ratio(num, den, "hz5", blocks, "integral")
                for blocks in (range(2), range(2, 4))
            ]
            hz10 = pair_ratio(num, den, "hz10", range(4), "integral")
            off = pair_ratio(num, den, "off", range(4), "j")
            if not _within(cv, 0.05, True):
                failures.append(f"{name}: block ratio CV")
            for label, value in (
                ("first half", halves[0]),
                ("second half", halves[1]),
                ("hz10", hz10),
                ("off counter", off),
            ):
                if not _within(abs(value / full - 1), 0.05, True):
                    failures.append(f"{name}: {label} ratio")
            pairs[name] = {
                "hz5_ratio": full,
                "block_ratios": block_ratios,
                "cv": cv,
                "half_ratios": halves,
                "hz10_ratio": hz10,
                "off_ratio": off,
            }

        # JSON cannot represent infinities or NaNs in derived diagnostics.
        def check_finite(value):
            if isinstance(value, dict):
                for item in value.values():
                    check_finite(item)
            elif isinstance(value, list):
                for item in value:
                    check_finite(item)
            elif isinstance(value, float) and not math.isfinite(value):
                raise ValueError("derived diagnostic is not finite")

        check_finite(arms)
        check_finite(pairs)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("derived diagnostic is not representable") from exc
    return {"passed": not failures, "failures": failures, "arms": arms, "pairs": pairs}
