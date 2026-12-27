"""Offline reconstruction. Confirm the complete diagnostic before running validation."""

from math import isfinite
import sys

from arc2_budget import read, verify
from arc2_replay import lines, validate_traces
from energy_audit import Invalid, check
from energy_design import verify_model
from energy_report import save
from energy2_audit import debug_ids
from energy3_audit import Audit, inputs
from energy3_budget import ROOT, SECOND, CAPS, receipt, check_history


def reconstruct(phase):
    out = ROOT / phase
    verify(out)
    charge = read(out / "budget.json")
    reservation = read(out / "reservation.json")
    for key, cap in zip(("wall_s", "cpu_s"), CAPS[phase], strict=True):
        check(isfinite(charge[key]) and 0 < charge[key] <= reservation[key] == cap, "Phase charge")
    check(read(out / "inputs.json") == inputs(), "Input drift")
    identity = read(out / "identity.json")
    baseline = read(out / "baseline.json")
    check(
        identity == read(SECOND / "probe/identity.json")
        and baseline["limit"] == identity["limit_mw"],
        "Device drift",
    )
    traces = None
    if phase == "B":
        verify_model(out)
        device = read(out / "device.json")
        old = read(SECOND / "probe/device.json")
        check(
            all(
                device[k] == old[k]
                for k in ("python", "torch", "transformers", "cuda", "gpu", "cache", "compile")
            ),
            "Software drift",
        )
        traces = validate_traces(lines(out / "debug-traces.jsonl"), debug_ids())
    audit = Audit(phase, baseline, traces)
    entries = lines(out / "windows.jsonl")
    for i, row in enumerate(entries):
        try:
            audit.accept(row)
        except Invalid as exc:
            check(i == len(entries) - 1, "Collection after rejection")
            result = dict(complete=False, failed=row["task"], reason=str(exc), windows=audit.rows)
            break
    else:
        result = audit.decision()
    check(result == read(out / "decision.json"), "Decision mismatch")
    return result


def verify_through(phase):
    check(phase in CAPS, "Unknown phase")
    check_history()
    a = reconstruct("A")
    path = ROOT / "A-verified.json"
    if not a["complete"]:
        check(not path.exists() and not (ROOT / "B").exists(), "Unverified continuation")
        print("Stopped A", a["reason"])
        return False
    save(path, receipt())
    print("Verified A", len(a["windows"]), "windows")
    if phase == "A":
        return True
    b = reconstruct("B")
    print("Verified B", len(b["windows"]), "windows", b.get("reason", b.get("failures")))
    return b.get("passed") is True


if __name__ == "__main__":
    if not verify_through(sys.argv[1]):
        sys.exit(2)
