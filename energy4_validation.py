"""CPU-only validation for the four-mode energy measurement protocol."""

import math
from numbers import Real
from random import Random

import energy3_stats
from energy3_plan import _williams


_ARMS = ("A", "B", "F", "T", "H")
_MODES = ("off1", "off2", "hz5", "hz10")


def schedule():
    """Return 80 seeded, blocked measurement windows."""
    arm_order = Random("23123-energy4-arm-order").sample(_ARMS, len(_ARMS))
    orders = {arm: _williams(_MODES, Random(f"23123-energy4-modes-{arm}")) for arm in _ARMS}
    rows = []
    for block in range(4):
        block_arms = arm_order[block:] + arm_order[:block]
        for arm in block_arms:
            rows.extend(dict(block=block, arm=arm, mode=mode) for mode in orders[arm][block])
    return rows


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


def evaluate(rows):
    """Validate one observation per block-arm-mode cell and return diagnostics."""
    if not isinstance(rows, (list, tuple)) or len(rows) != 80:
        raise ValueError("rows must contain exactly 80 windows")
    windows = {}
    required = ("block", "arm", "mode", "seconds", "j", "integral", "count")
    for row in rows:
        if not isinstance(row, dict) or not all(key in row for key in required):
            raise ValueError(
                "each window requires block, arm, mode, seconds, j, integral and count"
            )
        block, arm, mode = row["block"], row["arm"], row["mode"]
        if (
            type(block) is not int
            or block not in range(4)
            or arm not in _ARMS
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
        if mode in ("off1", "off2"):
            if integral is not None:
                raise ValueError("off windows must have integral None")
        else:
            integral = _positive(integral, "integral")
        windows[key] = {
            "seconds": _positive(row["seconds"], "seconds"),
            "j": _positive(row["j"], "j"),
            "integral": integral,
            "count": count,
        }
    if len(windows) != 80:
        raise ValueError("missing window")

    pooled = []
    for block in range(4):
        for arm in _ARMS:
            off_rows = [windows[block, arm, mode] for mode in ("off1", "off2")]
            off = {
                "seconds": math.fsum(item["seconds"] for item in off_rows),
                "j": math.fsum(item["j"] for item in off_rows),
                "count": sum(item["count"] for item in off_rows),
            }
            pooled.append(dict(block=block, arm=arm, mode="off", **off, integral=None))
            for mode in ("hz5", "hz10"):
                pooled.append(dict(block=block, arm=arm, mode=mode, **windows[block, arm, mode]))

    main_rows = [row for row in pooled if row["arm"] in ("A", "B", "F", "H")]
    result = energy3_stats.evaluate(main_rows)
    failures = list(result["failures"])
    arms = result["arms"]
    modes_t = {}
    try:
        for mode in ("hz5", "hz10"):
            selected = [windows[block, "T", mode] for block in range(4)]
            modes_t[mode] = {
                "integrated_j_per_request": math.fsum(row["integral"] for row in selected)
                / math.fsum(row["count"] for row in selected),
                "counter_j_per_request": math.fsum(row["j"] for row in selected)
                / math.fsum(row["count"] for row in selected),
                "throughput": math.fsum(row["count"] for row in selected)
                / math.fsum(row["seconds"] for row in selected),
            }
        off_total_count = math.fsum(
            windows[b, "T", m]["count"] for b in range(4) for m in ("off1", "off2")
        )
        off_total_seconds = math.fsum(
            windows[b, "T", m]["seconds"] for b in range(4) for m in ("off1", "off2")
        )
        modes_t["off"] = {
            "integrated_j_per_request": None,
            "counter_j_per_request": math.fsum(
                windows[b, "T", m]["j"] for b in range(4) for m in ("off1", "off2")
            )
            / off_total_count,
            "throughput": off_total_count / off_total_seconds,
        }
        disagreement = max(
            abs(windows[b, "T", m]["integral"] / windows[b, "T", m]["j"] - 1)
            for b in range(4)
            for m in ("hz5", "hz10")
        )
        if not energy3_stats._within(disagreement, 0.05, True):
            failures.append("T: window disagreement")
        change = abs(
            modes_t["hz10"]["integrated_j_per_request"] / modes_t["hz5"]["integrated_j_per_request"]
            - 1
        )
        if not energy3_stats._within(change, 0.02, False):
            failures.append("T: hz10 vs hz5 energy")
        for mode in ("hz5", "hz10"):
            if not energy3_stats._within(
                abs(modes_t[mode]["throughput"] / modes_t["off"]["throughput"] - 1), 0.03, False
            ):
                failures.append(f"T: {mode} throughput")
        arms["T"] = {"modes": modes_t, "worst_disagreement": disagreement}
        sensitivity = {}
        for arm in _ARMS:
            off1 = math.fsum(windows[b, arm, "off1"]["count"] for b in range(4)) / math.fsum(
                windows[b, arm, "off1"]["seconds"] for b in range(4)
            )
            off2 = math.fsum(windows[b, arm, "off2"]["count"] for b in range(4)) / math.fsum(
                windows[b, arm, "off2"]["seconds"] for b in range(4)
            )
            values = {"off_change": off2 / off1 - 1}
            for mode in ("hz5", "hz10"):
                throughput = arms[arm]["modes"][mode]["throughput"]
                values[f"{mode}_vs_off1"] = throughput / off1 - 1
                values[f"{mode}_vs_off2"] = throughput / off2 - 1
            sensitivity[arm] = values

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
        check_finite(sensitivity)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("derived diagnostic is not representable") from exc
    return {
        "passed": not failures,
        "failures": failures,
        "arms": arms,
        "pairs": result["pairs"],
        "sensitivity": sensitivity,
    }
