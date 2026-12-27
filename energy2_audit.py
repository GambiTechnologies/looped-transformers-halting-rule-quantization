"""Shared admission rules. Rebuild each stream from its scheduled requests and raw samples."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from arc2_budget import read
from arc2_replay import lines, validate_traces
from arc_policy import replay
from data import digest
from energy_audit import (
    check,
    check_stream,
    compare_monitor,
    idle,
    Invalid,
    measure,
    thermal,
    transition,
)
from energy_design import hashes as original_hashes
from energy_report import save
from energy2_budget import CAPS, OLD_ROOT, ROOT
from energy2_data import MANIFEST
from energy2_design import assign, lottery, schedule

SCHEDULES = Path("data/energy2_schedules.json")
BANDS = ("short", "long")
SOURCE_FILES = (
    "energy2_protocol.md",
    "energy2_budget.py",
    "energy2_data.py",
    "energy2_design.py",
    "energy2_study.py",
    "energy2_audit.py",
    "energy2_verify.py",
    "energy2_stats.py",
    "energy_report.py",
    "arc_stats.py",
    MANIFEST,
    SCHEDULES,
)


def hashes():
    return original_hashes() | {str(p): digest(p) for p in SOURCE_FILES}


def policies():
    design = read(Path("results/arc2/fit/design.json"))
    return dict(
        A=["bf16", "fixed", 4],
        B=["loop", "fixed", 4],
        D2=["loop", "fixed", 2],
        D3=["loop", "fixed", 3],
        F=design["controls"]["bf16_native"],
        H=design["primary"]["refit"],
    )


def debug_ids():
    """Reconstruct the sealed schedule without needing local question text."""
    return sorted({r["id"] for r in lines(OLD_ROOT / "probe/debug-traces.jsonl")})


def planned(stage, slow):
    return schedule(stage, read(MANIFEST)["panel"], debug_ids(), slow)


def fingerprint(tasks):
    return sha256(json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seal():
    plans = {}
    for slow in (False, True):
        for stage in CAPS:
            tasks = planned(stage, slow)
            plans[f"{stage}-{int(slow)}"] = fingerprint(tasks)
    save(SCHEDULES, plans)


def workload(stage):
    probe = {} if stage == "probe" else read(ROOT / "probe/decision.json")
    slow = probe.get("tick_s", 0) > 0.30
    tasks = planned(stage, slow)
    check(fingerprint(tasks) == read(SCHEDULES)[f"{stage}-{int(slow)}"], "Schedule drift")
    draws = {}
    if stage.startswith("session"):
        cal = read(ROOT / "cal/decision.json")
        draws = cal["assignments"]
        tasks = [r for r in tasks if r["arm"] != "M" or cal["lotteries"][r["band"]] is not None]
    start = ["idle-before"]
    if stage == "probe":
        start += ["transition-1", "transition-2"]
    windows = [dict(name=k) for k in start + ["soak"]] + tasks + [dict(name="idle-after")]
    check(len({r["name"] for r in windows}) == len(windows), "Repeated window")
    return windows, draws, {k: probe[k] for k in ("lag_s", "tick_s") if k in probe}


def calibrate(tasks, windows):
    costs = {}
    for band in BANDS:
        joules = defaultdict(float)
        counts = defaultdict(int)
        for t in tasks:
            if t.get("band") == band:
                arm = t["arm"]
                joules[arm] += windows[t["name"]]["j"]
                counts[arm] += len(t["ids"])
        costs[band] = {k: v / counts[k] for k, v in joules.items()}
    lotteries = {k: lottery(v) for k, v in costs.items()}
    return dict(
        costs=costs,
        lotteries={k: list(v) if v is not None else None for k, v in lotteries.items()},
        assignments=assign(read(MANIFEST)["panel"], lotteries),
    )


def references(stage, debug):
    out = ROOT / stage
    traces = validate_traces(lines(out / "debug-traces.jsonl"), debug)
    if stage != "probe":
        src = "cal" if stage == "session1" else stage
        panel = {
            k: p
            for k, p in read(MANIFEST)["panel"].items()
            if p["session"] == (2 if src == "session2" else 1)
        }
        traces = validate_traces(lines(ROOT / src / "panel-traces.jsonl"), panel)
    return traces


def plans_for(task, arms, draws):
    if task["arm"] == "M":
        return {k: ["loop", "fixed", draws[k]] for k in set(task["ids"])}
    return dict.fromkeys(task["ids"], arms[task["arm"]])


class Audit:
    """Process one logged window at a time, stopping at the first scientific failure."""

    def __init__(self, stage, tasks, draws, limits, traces, identity):
        self.stage, self.tasks, self.draws, self.traces = stage, tasks, draws, traces
        self.identity = identity
        self.arms = policies()
        self.windows = {}
        self.result = dict(go=False, windows=self.windows, overhead={}, **limits)
        self.calls = 24 + (480 if stage in ("cal", "session2") else 0)
        self.index = 0

    def accept(self, row):
        check(
            "reason" not in self.result and self.index < len(self.tasks), "Unexpected extra window"
        )
        task = self.tasks[self.index]
        name = task["name"]
        check(row["name"] == name, "Unexpected window")
        self.index += 1
        if name == "soak":
            self.calls += 600
        if "arm" in task:
            self.calls += 120 + len(task["ids"])
        try:
            self.validate(task, row)
        except Invalid as exc:
            self.result.update(failed=name, reason=str(exc))
            return False
        if self.index == len(self.tasks):
            if self.stage == "cal":
                self.result.update(calibrate(self.tasks, self.windows))
            self.result["go"] = True
        return True

    def validate(self, task, row):
        name = task["name"]
        raw = row["raw"]
        if self.index == 1:
            self.baseline = raw["samples"][0]
            check(self.baseline["limit"] == self.identity["limit_mw"], "Initial power limit")
        else:
            check(
                raw["start"][0] > self.end[2] and raw["start"][1] >= self.end[1],
                "Counter reset or reordered data",
            )
        self.end = raw["end"]
        info = measure(raw, self.baseline, task.get("watch", True))
        self.windows[name] = info
        idle_w = self.windows["idle-before"]["w"]
        if name.startswith("idle"):
            idle(raw, info)
            check(abs(info["w"] - idle_w) <= 5, "Idle drift")
        elif name.startswith("transition"):
            transition(raw, info, idle_w)
            for k in ("tick_s", "lag_s"):
                self.result[k] = max(self.result.get(k, 0), info[k])
        elif name == "soak":
            info["temps"] = thermal(raw)
        else:
            plans = plans_for(task, self.arms, self.draws)
            expected = {k: replay(self.traces[plan[0], k], plan) for k, plan in plans.items()}
            check_stream(
                info,
                row["obs"],
                task["ids"],
                expected,
                row["lead_s"],
                self.result["lag_s"],
                self.result["tick_s"],
            )
            check(info["w"] > idle_w + 20, "Insufficient load response")
            prev = self.tasks[self.index - 2]
            if self.stage == "probe" and prev.get("arm") == task["arm"]:
                pair = {r["watch"]: self.windows[r["name"]] for r in (prev, task)}
                self.result["overhead"][task["arm"]] = compare_monitor(pair[False], pair[True])
            if (
                self.stage.startswith("session")
                and {prev.get("arm"), task["arm"]} in ({"A", "B"}, {"H", "M"})
                and (prev["block"], prev["band"]) == (task["block"], task["band"])
            ):
                check(
                    abs(self.windows[prev["name"]]["temperature"] - info["temperature"]) <= 4,
                    "Paired start temperatures",
                )


if __name__ == "__main__":
    seal()
