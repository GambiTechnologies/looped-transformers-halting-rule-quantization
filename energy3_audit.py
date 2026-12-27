"""Reconstruct the polling intervention and the inference validation from raw windows."""

from itertools import pairwise
from math import isfinite
from statistics import mean, median, pstdev

from arc_policy import replay
from data import digest
from energy_audit import check, idle, measure, midpoint, thermal
from energy2_audit import hashes as old_hashes, policies, debug_ids
from energy3_meter import POWER_PERIOD, COUNTER_DELAY
from energy3_plan import schedule
from energy3_stats import evaluate

FILES = (
    "energy3_protocol.md",
    "energy3_meter.py",
    "energy3_budget.py",
    "energy3_plan.py",
    "energy3_stats.py",
    "energy3_audit.py",
    "energy3_study.py",
    "energy3_verify.py",
)


def inputs():
    return dict(
        hashes=old_hashes() | {p: digest(p) for p in FILES},
        phases={p: schedule(p) for p in ("A", "B")},
    )


def tasks(phase):
    if phase == "A":
        return schedule(phase)

    def control(name):
        return dict(arm=name, mode="hz5", block=-1)

    return [control("idle-before"), control("soak"), *schedule(phase), control("idle-after")]


def cadence(raw, mode):
    """Use actual host times. Count stale values among consecutive counter observations."""
    start, end = raw["start"], raw["end"]
    a, b = midpoint(start), midpoint(end)
    samples = raw["samples"]
    times = [s["t"] for s in samples[1:-1] if a < s["t"] < b]
    period = POWER_PERIOD[mode]
    if not period:
        check(len(samples) == 2, "Power sampling in off mode")
    else:
        check(0.9 <= len(times) * period / (b - a) <= 1.1, "Power sampling rate")
    ticks = [t for t in raw["ticks"] if a < midpoint(t) < b]
    if mode in COUNTER_DELAY:
        hz = len(ticks) / (b - a)
        check((0.8 <= hz <= 1.1) if mode == "slow" else (20 <= hz <= 105), "Counter sampling rate")
    else:
        check(not raw["ticks"], "Unexpected interior energy query")
    readings = [start, *ticks, end]
    for left, right in pairwise(readings):
        check(
            midpoint(left) < midpoint(right) and left[1] <= right[1], "Counter reset or reordering"
        )
    changed = [midpoint(right) for left, right in pairwise(readings) if left[1] != right[1]]
    return dict(
        power_samples=len(times),
        power_hz=len(times) / (b - a),
        counter_reads=len(ticks),
        counter_hz=len(ticks) / (b - a),
        changes=len(changed),
        repeats=len(readings) - 1 - len(changed),
        max_gap_s=max(y - x for x, y in pairwise([a, *changed, b])) if ticks else None,
        median_read_ms=median((t[2] - t[0]) * 1000 for t in readings),
    )


def polling(rows):
    result = {}
    for arm in ("idle", "load"):
        modes = {}
        for mode in ("off", "hz5", "slow", "fast"):
            group = [r for r in rows if (r["arm"], r["mode"]) == (arm, mode)]
            sec = sum(r["seconds"] for r in group)
            energy = sum(r["j"] for r in group)
            power = sum(r["integral"] or 0 for r in group)
            modes[mode] = dict(
                counter_w=energy / sec,
                integrated_w=power / sec if power else None,
                relative_deficit=1 - energy / power if power else None,
                counter_hz=sum(r["counter_reads"] for r in group) / sec,
                power_hz=sum(r["power_samples"] for r in group) / sec,
                work_s=sum(r["count"] for r in group) / sec,
                gaps=[1 - r["j"] / r["integral"] for r in group] if power else [],
            )
        result[arm] = modes
    return result


class Audit:
    def __init__(self, phase, baseline, traces=None):
        self.phase = phase
        self.tasks = tasks(phase)
        self.baseline = baseline
        self.rows = []
        self.previous = None
        self.traces = traces
        self.plans = policies()
        self.debug = debug_ids()

    def accept(self, row):
        i = len(self.rows)
        check(i < len(self.tasks) and row["task"] == self.tasks[i], "Window sequence")
        task, raw = row["task"], row["raw"]
        arm, mode = task["arm"], task["mode"]
        if self.previous is not None:
            check(
                raw["start"][0] > self.previous[2] and raw["start"][1] >= self.previous[1],
                "Counter reset or overlap",
            )
        self.previous = raw["end"]
        info = measure(raw, self.baseline, mode != "off")
        info.update(cadence(raw, mode))
        info.setdefault("integral", None)
        samples = raw["samples"]
        info.update(
            task,
            count=row["count"],
            util=mean(s["util"] for s in samples),
            sigma=pstdev(s["mw"] / 1000 for s in samples),
        )
        check(type(row["count"]) is int and row["count"] >= 0, "Work count")
        if self.phase == "A":
            check(info["seconds"] >= 30 and row["obs"] is None, "Diagnostic duration or output")
            check(
                (arm == "idle" and row["count"] == 0)
                or (arm == "load" and row["count"] > 0 and row["count"] % 8 == 0),
                "Load mismatch",
            )
            first = i % 4 == 0
            check(row["lead_s"] >= 45 if first else row["lead_s"] == 0, "Conditioning duration")
        elif arm.startswith("idle"):
            idle(raw, info)
            check(row["lead_s"] >= 45 and row["count"] == 0, "Idle rest")
            if arm == "idle-after":
                check(abs(info["w"] - self.rows[0]["w"]) <= 5, "Idle drift")
        elif arm == "soak":
            check(row["count"] == 600, "Conditioning count")
            info["temps"] = thermal(raw)
        else:
            check(
                info["seconds"] >= 33 and info["w"] > self.rows[0]["w"] + 20,
                "Short or inactive inference",
            )
            check(len(row["obs"]) == row["count"] > 0 and row["count"] % 12 == 0, "Request count")
            position = (i - 2) % 3
            if position == 0:
                check(row["lead_s"] >= 5, "Lead-in duration")
            else:
                check(row["lead_s"] == 0, "Unexpected lead-in")
                temps = [r["temperature"] for r in self.rows[-position:]] + [info["temperature"]]
                check(max(temps) - min(temps) <= 4, "Triplet start temperatures")
            plan = self.plans[arm]
            for n, obs in enumerate(row["obs"]):
                k = self.debug[n % 12]
                expected = replay(self.traces[plan[0], k], plan)
                check(
                    obs[0] == k and tuple(obs[1:4]) == expected, "Prediction, depth or order drift"
                )
                check(len(obs) == 5 and isfinite(obs[-1]) and obs[-1] > 0, "Request duration")
            info["request_ms"] = mean(o[-1] for o in row["obs"])
        self.rows.append(info)

    def decision(self):
        check(len(self.tasks) == len(self.rows), "Incomplete phase")
        if self.phase == "A":
            return dict(complete=True, polling=polling(self.rows), windows=self.rows)
        return dict(complete=True, windows=self.rows, **evaluate(self.rows[2:-1]))
