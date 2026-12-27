"""Reconstruct synchronized GPU energy windows, the preregistered gates and schedule."""

from collections import defaultdict
from math import isfinite
from random import Random
from statistics import mean, pstdev

import numpy as np

from data import SEED

ARMS = {"A": "bf16", "B": "loop"}
PROBE = [("A", False), ("A", True), ("B", True), ("B", False)]


class Invalid(ValueError):
    """A failed instrumentation or design gate. Never drop or replace that window."""


def check(test, message):
    if not test:
        raise Invalid(message)


def schedule(panel):
    blocks = defaultdict(list)
    for k, p in panel.items():
        blocks[p["block"]].append(k)
    check(len(blocks) == 60 and all(len(b) == 10 for b in blocks.values()), "Panel blocks")
    check(sum(p["stratum"] == "Easy" for p in panel.values()) == 400, "Stratum count")
    rng = Random(f"{SEED}-energy")
    for half in range(2):
        for i, order in enumerate(rng.sample(["AB", "BA"] * 2, 4)):
            ids = []
            for key in rng.sample(sorted(blocks), 60):
                ids.extend(rng.sample(sorted(blocks[key]), 10))
            yield half * 4 + i, order, ids


def midpoint(reading):
    a, e, b = reading
    check(0 < a <= b and type(e) is int and e >= 0, "Invalid counter reading")
    return (a + b) / 2


def measure(raw, baseline, monitored=True):
    """Interpolate to counter midpoints. Use instantaneous, not one-second mean, power."""
    start, end = raw["start"], raw["end"]
    a, b = midpoint(start), midpoint(end)
    duration = b - a
    joules = (end[1] - start[1]) / 1000
    check(0 < duration < float("inf") and joules > 0, "Invalid energy or time")
    check(max(r[2] - r[0] for r in (start, end)) < duration * 0.001, "Slow boundary read")
    samples = raw["samples"]
    times = [r["t"] for r in samples]
    check(
        times[0] <= a < b <= times[-1] and all(y > x for x, y in zip(times, times[1:])),
        "Invalid sample times",
    )
    for r in samples:
        check(
            r["limit"] == baseline["limit"] and not r["reasons"] & 0x60 and r["temp"] <= 80,
            "Power limit changed, thermal throttle or high temperature",
        )
        check(
            set(r["compute"]) <= set(baseline["compute"])
            and set(r["graphics"]) <= set(baseline["graphics"]),
            "New GPU client",
        )
    result = dict(
        seconds=duration,
        j=joules,
        w=joules / duration,
        temperature=samples[0]["temp"],
        peak_c=max(r["temp"] for r in samples),
    )
    if monitored:
        check(max(np.diff(times)) <= 1, "Missing power observations")
        x = np.array([a, *[t for t in times if a < t < b], b])
        p = np.interp(x, times, [s["mw"] / 1000 for s in samples])
        result["integral"] = float(np.trapezoid(p, x))
        result["gap"] = abs(result["integral"] / joules - 1)
    return result


def idle(raw, info):
    samples = raw["samples"]
    info.update(
        util=mean(r["util"] for r in samples), sigma=pstdev(r["mw"] / 1000 for r in samples)
    )
    check(info["seconds"] >= 30 and info["util"] <= 5, "Idle activity")
    check(info["sigma"] <= 5, "Unstable idle power")


def transition(raw, info, idle_w):
    """Use a sustained load to estimate update cadence, onset and settled power."""
    a, b = midpoint(raw["start"]), midpoint(raw["end"])
    changes = [a]
    energy = raw["start"][1]
    for tick in raw["ticks"]:
        t = midpoint(tick)
        if not a < t < b:
            continue
        check(energy <= tick[1] <= raw["end"][1], "Counter reset")
        if tick[1] != energy:
            changes.append(t)
        energy = tick[1]
    check(len(changes) > 2, "Stale counter")
    info["tick_s"] = max(y - x for x, y in zip(changes, changes[1:] + [b]))
    check(info["tick_s"] <= 0.5, "Slow counter")
    samples = raw["samples"]
    plateau = mean(r["mw"] / 1000 for r in samples if b - 5 <= r["t"] <= b)
    check(plateau > idle_w + 20, "Missing load response")
    reached = [
        r["t"]
        for r in samples
        if a < r["t"] < b and r["mw"] / 1000 >= idle_w + 0.9 * (plateau - idle_w)
    ]
    check(bool(reached), "No sustained load")
    info["lag_s"] = max(reached[0] - a, info["tick_s"])
    check(info["lag_s"] <= 2.5, "Slow response")
    # Compare the last five seconds to the entire settled 15-second region.
    watts = []
    for seconds in (5, 15):
        tick = min(raw["ticks"], key=lambda r: abs(midpoint(r) - (b - seconds)))
        watts.append((raw["end"][1] - tick[1]) / 1000 / (b - midpoint(tick)))
    info["linearity"] = abs(watts[0] / watts[1] - 1)
    check(info["linearity"] <= 0.05 and info["gap"] <= 0.05, "Inconsistent sustained power")


def thermal(raw):
    end = midpoint(raw["end"])
    check(end - midpoint(raw["start"]) >= 30, "Short conditioning")
    temps = [
        mean(r["temp"] for r in raw["samples"] if t - 15 < r["t"] <= t) for t in [end - 15, end]
    ]
    check(abs(temps[0] - temps[1]) <= 2, "Temperature failed to settle")
    return temps


def check_stream(info, observations, ids, expected, lead, lag, tick):
    check(info["seconds"] >= max(30, 100 * tick), "Insufficient counter updates")
    check(lead >= 2 * lag, "Insufficient lead-in")
    check(info.get("gap", 0) <= 0.05, "Power integral disagrees with energy")
    check(len(observations) == len(ids), "Incomplete window")
    for obs, k in zip(observations, ids):
        check(obs[0] == k and tuple(obs[1:4]) == expected[k], "Prediction or order mismatch")
        check(len(obs) == 5 and 0 < obs[-1] and isfinite(obs[-1]), "Invalid request time")
    info["ms"] = mean(r[-1] for r in observations)


def compare_monitor(before, after):
    timing = abs(after["seconds"] / before["seconds"] - 1)
    energy = abs(after["j"] / before["j"] - 1)
    check(timing <= 0.03 and energy <= 0.05, "Monitoring perturbation")
    return dict(time_change=timing, energy_change=energy)
