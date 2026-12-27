"""Fixed workloads and shared validation of recorded GPU telemetry."""

import arc2_data as data
import arc2_budget as history
from arc2_budget import read
from arc2_replay import lines, validate_traces
from arc2_study import fingerprint
from arc_policy import replay
from data import digest
from energy_audit import ARMS, PROBE, check, check_stream, compare_monitor, idle, measure
from energy_audit import schedule, thermal, transition, Invalid
from energy_budget import ROOT

HISTORICAL = history.ROOT
SOURCES = (
    "energy_protocol.md",
    "energy_meter.py",
    "energy_budget.py",
    "energy_audit.py",
    "energy_design.py",
    "energy_study.py",
    "energy_stats.py",
    "energy_report.py",
)


def hashes():
    old = fingerprint()
    for stage, expected in [
        ("fit", "a92e9368a724180eeeaee5c0d15bdf193ffa10fe24b8d9efbfa82466f1d9dc64"),
        ("test", "6ac67a5a57f9f0acb1af256853d12c7b14f24f542ccffd882f649d4a9eb62cb6"),
    ]:
        folder = HISTORICAL / stage
        check(digest(folder / "freeze.json") == expected, "Historical freeze changed")
        history.verify(folder)
        check(old == read(folder / "inputs.json")["hashes"], "Historical code or data changed")
    check(
        digest(HISTORICAL / "test_summary.json")
        == "fb8de7495508e52ae191a5513843b29c7df7cbd4f389d3fcd93e6c571bb11552",
        "Summary drift",
    )
    return old | {str(p): digest(p) for p in SOURCES}


def worklist(stage, debug):
    """Each stream has one arm and an ordered sequence. Test prompts have no keys."""
    tasks = [("idle-before", None, [], True)]
    if stage == "probe":
        tasks.extend((f"transition-{i}", None, [], True) for i in (1, 2))
    tasks.append(("soak", None, [], True))
    if stage == "probe":
        for arm, watch in PROBE:
            tasks.append((f"{arm}-{'on' if watch else 'off'}", arm, sorted(debug) * 36, watch))
    elif stage == "panel":
        blocks = set(read(HISTORICAL / "fit/design.json")["secondary_blocks"])
        panel = {k: p for k, p in data.load("schedule").items() if p["block"] in blocks}
        for i, order, ids in schedule(panel):
            for arm in order:
                tasks.append((f"{i}-{arm}", arm, ids, True))
    else:
        raise ValueError(stage)
    tasks.append(("idle-after", None, [], True))
    return tasks


def expected(stage):
    if stage == "probe":
        rows = validate_traces(lines(ROOT / "probe/debug-traces.jsonl"), data.load("debug"))
    else:
        rows = validate_traces(lines(HISTORICAL / "test/test-traces.jsonl"), data.load("schedule"))
    return {
        a: {k: replay(row, [v, "fixed", 4]) for (variant, k), row in rows.items() if variant == v}
        for a, v in ARMS.items()
    }


def verify_model(folder):
    check(read(folder / "weights.json") == read(HISTORICAL / "test/weights.json"), "Packed digest")
    for key in ("parity-bf16", "parity-loop", "early"):
        check(read(folder / f"{key}.json") == read(HISTORICAL / f"test/{key}.json"), "Parity drift")
    oracle = read(folder / "oracle.json")
    check(len(oracle) == 168 and all(0 <= e < 0.02 for e in oracle.values()), "Activation checks")


def audit(stage, entries, reference):
    """Fail on first invalid record and preserve the prefix, including the failed measurement."""
    tasks = worklist(stage, data.load("debug"))
    summaries = {}
    results = dict(windows=summaries, overhead={})
    current = None
    try:
        if stage == "panel":
            probe = read(ROOT / "probe/decision.json")
            results.update(tick_s=probe["tick_s"], lag_s=probe["lag_s"])
        for i, row in enumerate(entries):
            current, arm, ids, watch = tasks[i]
            check(current == row["name"], "Unexpected window")
            raw = row["raw"]
            if i == 0:
                baseline = raw["samples"][0]
            else:
                last = entries[i - 1]["raw"]["end"]
                check(
                    raw["start"][0] > last[2] and raw["start"][1] >= last[1],
                    "Counter reset or reordered data",
                )
            info = measure(raw, baseline, watch)
            summaries[current] = info
            if current.startswith("idle"):
                idle(raw, info)
                if current == "idle-after":
                    check(abs(info["w"] - summaries["idle-before"]["w"]) <= 5, "Idle drift")
            elif current.startswith("transition"):
                transition(raw, info, summaries["idle-before"]["w"])
                for k in ("tick_s", "lag_s"):
                    results[k] = max(results.get(k, 0), info[k])
            elif current == "soak":
                info["temps"] = thermal(raw)
            else:
                check_stream(
                    info,
                    row["obs"],
                    ids,
                    reference[arm],
                    row["lead_s"],
                    results["lag_s"],
                    results["tick_s"],
                )
                check(info["w"] > summaries["idle-before"]["w"] + 20, "Insufficient load response")
                if stage == "probe" and all(f"{arm}-{flag}" in summaries for flag in ("on", "off")):
                    results["overhead"][arm] = compare_monitor(
                        summaries[f"{arm}-off"], summaries[f"{arm}-on"]
                    )
                if stage == "panel" and (i - 2) % 2 == 1:
                    first = summaries[tasks[i - 1][0]]
                    check(
                        abs(first["temperature"] - info["temperature"]) <= 4,
                        "Paired start temperatures",
                    )
        results["go"] = len(entries) == len(tasks)
    except Invalid as exc:
        results.update(go=False, failed=current, reason=str(exc))
    return results
