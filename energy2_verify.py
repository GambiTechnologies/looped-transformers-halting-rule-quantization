"""Offline verification and admission. Never score treatment answers in this module."""

from math import isfinite
import sys

import arc2_data as arc
from arc2_budget import read, verify
from arc2_replay import lines
from data import digest
from energy_audit import check
from energy_design import verify_model
from energy_report import save
from energy2_audit import Audit, hashes, references, workload
from energy2_budget import CAPS, ROOT, OLD_ROOT, ORDER, estimate, _verify_original_probe


def reconstruct(stage):
    out = ROOT / stage
    verify(out)
    verify_model(out)
    identity = read(out / "identity.json")
    check(identity == read(OLD_ROOT / "probe/identity.json"), "Identity drift")
    current = read(out / "device.json")
    original = read(OLD_ROOT / "probe/device.json")
    for k in ("python", "torch", "transformers", "cuda", "gpu", "cache", "compile"):
        check(current[k] == original[k], "Execution environment changed")
    check(read(out / "inputs.json")["hashes"] == hashes(), "Input drift")
    tasks, draws, limits = workload(stage)
    check(tasks == read(out / "schedule.json"), "Schedule drift")
    audit = Audit(stage, tasks, draws, limits, references(stage, arc.load("debug")), identity)
    for row in lines(out / "windows.jsonl"):
        audit.accept(row)
    result = audit.result
    check(result == read(out / "decision.json"), "Decision drift")
    check(result["go"] or "reason" in result, "Truncated measurement")
    runtime = read(out / "runtime.json")
    check(runtime["calls"] == audit.calls, "Call count drift")
    charge = read(out / "budget.json")
    forecast = read(out / "forecast.json")
    for metric, cap, cost, margin in zip(
        ("wall_s", "cpu_s"), CAPS[stage], estimate(stage), (20, 30), strict=True
    ):
        active = runtime["active_" + metric]
        check(
            isfinite(active) and 0 < active <= runtime["phase_" + metric] <= charge[metric] <= cap,
            "Charge drift",
        )
        check(forecast["cost"][metric] == cost <= cap - margin, "Forecast drift")
    return result


def verify_through(stage):
    _verify_original_probe()
    for i, s in enumerate(ORDER[: ORDER.index(stage) + 1]):
        result = reconstruct(s)
        receipt = ROOT / f"{s}-admission.json"
        if not result["go"]:
            check(
                not receipt.exists() and not any((ROOT / k).exists() for k in ORDER[i + 1 :]),
                "Collection after stop",
            )
            print("Stopped", s, result["failed"], result["reason"])
            return False
        if s != ORDER[-1]:
            following = ORDER[i + 1]
            wall, cpu = estimate(following)
            check(
                wall <= CAPS[following][0] - 20 and cpu <= CAPS[following][1] - 30,
                "Reforecast exceeds budget",
            )
            print("Forecast", following, wall, cpu)
        save(receipt, dict(verified=True, freeze=digest(ROOT / s / "freeze.json")))
        print("Verified", s)
    return True


if __name__ == "__main__":
    if not verify_through(sys.argv[1]):
        sys.exit(2)
