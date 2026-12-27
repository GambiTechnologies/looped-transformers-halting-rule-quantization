"""CPU-only reconstruction of the energy experiment and admission checks."""

from statistics import mean
import sys

import arc2_budget as history
import arc2_data as data
from arc2_budget import read
from arc2_replay import lines
from data import digest
from energy_audit import ARMS, check
from energy_budget import ROOT, require_receipt, forecast, CAPS
from energy_design import audit, expected, hashes, verify_model, worklist, HISTORICAL
from energy_stats import contrast
from run import write


def save(path, obj):
    if path.exists():
        check(read(path) == obj, "Derived artifact drift")
    else:
        write(path, obj)


def classify(primary, sensitivity, correct=False):
    scale = 534 / 515 if correct else 1
    ci = primary["per_correct_ci" if correct else "ci"]
    if ci is None:
        return "unresolved"
    ratios = [
        v * scale
        for r in (primary, *sensitivity)
        for v in [r["ratio"], *r["halves"], *r["orders"].values(), *r["loo"]]
    ]
    if ci[1] < 1 and max(ratios) < 1:
        return "saves at least 5%" if ci[1] < 0.95 else "lower"
    if ci[0] > 1 and min(ratios) > 1:
        return "higher"
    return "unresolved"


def summarize(decision, tasks):
    windows = decision["windows"]
    idle = mean(windows[k]["w"] for k in ("idle-before", "idle-after"))
    streams = [(arm, windows[name]) for name, arm, _, _ in tasks if arm]

    def analysis(quantity):
        pairs = []
        for i in range(0, 16, 2):
            pair = streams[i : i + 2]
            values = {ARMS[a]: quantity(s) for a, s in pair}
            pairs.append(dict(order="".join(a for a, _ in pair), **values))
        return contrast(pairs)

    primary = analysis(lambda r: r["j"])
    integrated = analysis(lambda r: r["integral"])
    net = analysis(lambda r: r["j"] - idle * r["seconds"])
    measures = {}
    for a, v in ARMS.items():
        rows = [s for arm, s in streams if arm == a]
        joules = sum(r["j"] for r in rows)
        seconds = sum(r["seconds"] for r in rows)
        correct = {"A": 534, "B": 515}[a]
        req = joules / 4800
        per_correct = joules / (8 * correct)
        measures[v] = dict(
            correct_per_pass=correct,
            total_j=joules,
            mean_w=joules / seconds,
            j_per_request=req,
            j_per_correct=per_correct,
            requests_s=4800 / seconds,
            elapsed_s=seconds,
            ms=mean(r["ms"] for r in rows),
            kwh_per_million=req / 3.6,
            kwh_per_million_correct=per_correct / 3.6,
        )
    return dict(
        measures=measures,
        gross=primary,
        integrated=integrated,
        idle_adjusted=net,
        request_result=classify(primary, [integrated, net]),
        correct_result=classify(primary, [integrated, net], True),
    )


def reconstruct(stage):
    folder = ROOT / stage
    history.verify(folder)
    check(read(folder / "inputs.json")["hashes"] == hashes(), "Frozen inputs")
    verify_model(folder)
    debug = data.load("debug")
    tasks = worklist(stage, debug)
    check(read(folder / "schedule.json") == [list(t) for t in tasks], "Schedule changed")
    entries = lines(folder / "windows.jsonl")
    result = audit(stage, entries, expected(stage))
    check(result == read(folder / "decision.json"), "Decision drift")
    check(result["go"] or "reason" in result, "Truncated run")
    runtime = read(folder / "runtime.json")
    calls = 24 + sum(
        (48 + len(ids)) if arm else (600 if name == "soak" else 0)
        for name, arm, ids, _ in tasks[: len(entries)]
    )
    check(runtime["calls"] == calls, "Incorrect call count")
    if not result["go"]:
        check(
            not (ROOT / ("admission.json" if stage == "probe" else "summary.json")).exists(),
            "Output after stop",
        )
        print("Stopped", stage, result["failed"], result["reason"])
        return
    if stage == "probe":
        rate = [(runtime["phase_wall_s"] / calls, runtime["phase_cpu_s"] / calls)]
        wall, cpu = forecast("panel", rate)
        check(wall <= CAPS["panel"][0] - 20 and cpu <= CAPS["panel"][1] - 30, "Reforecast failed")
        save(ROOT / "admission.json", dict(verified=True, probe=digest(folder / "freeze.json")))
        print("Admitted. Forecast (seconds)", wall, cpu)
    else:
        require_receipt(ROOT)
        check(read(folder / "identity.json") == read(ROOT / "probe/identity.json"), "Different GPU")
        # Check the denominators independently after all requests and replay checks.
        from arc_data import MANIFEST

        keys = {r["id"]: r["label"] for r in read(MANIFEST)["items"] if r["split"] == "test"}
        names = {"A": "bf16_full", "B": "d4"}
        correct = read(HISTORICAL / "test_summary.json")["secondary"]["all"]["arms"]
        for row, (_, arm, _, _) in zip(entries, tasks, strict=True):
            if arm:
                hits = sum(obs[2] == keys[obs[0]] for obs in row["obs"])
                check(
                    hits == correct[names[arm]]["correct"] == {"A": 534, "B": 515}[arm], "Key drift"
                )
        summary = summarize(result, tasks)
        save(ROOT / "summary.json", summary)
        print(summary["measures"], summary["gross"])


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "panel":
        reconstruct("probe")
    check(stage in ("probe", "panel"), "Invalid stage")
    reconstruct(stage)
