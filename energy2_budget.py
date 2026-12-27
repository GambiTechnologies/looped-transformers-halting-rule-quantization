"""Single-use energy study stages with a fresh, capped resource account."""

import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import arc2_budget as arc2
import arc_budget as prior
from data import digest
from energy_budget import _rate, _charges, historical
from run import write

ROOT = Path("results/energy2")
OLD_ROOT = Path("results/energy")
LIMIT = 36_000
CPU_RESERVE = 3_600
CAPS = {
    "probe": (2_600, 2_800),
    "cal": (4_400, 4_650),
    "session1": (10_700, 11_200),
    "session2": (10_700, 11_200),
}
CALLS = {
    "probe": (9648, 9648),
    "cal": (15504, 17424),
    "session1": (35184, 45744),
    "session2": (35664, 46224),
}
ALLOWANCE = {"probe": 420, "cal": 350, "session1": 350, "session2": 350}
ORDER = tuple(CAPS)
FAILED_PROBE_SHA = "46e19f66d14aeb72b4d746fa3ee927107e5d1352003a6b3a3bee34e7c1aa4337"


def forecast(stage, rates, slow=False):
    if stage not in CAPS:
        raise ValueError(stage)
    calls = CALLS[stage][int(slow)]
    allowance = ALLOWANCE[stage]
    rates = list(rates)
    if not rates:
        raise ValueError("Missing observed costs")
    try:
        if any(not math.isfinite(w) or not math.isfinite(c) or w <= 0 or c <= 0 for w, c in rates):
            raise ValueError("Bad observed cost")
        walls, cpus = zip(*rates, strict=True)
        wall = calls * max(0.220, 1.3 * max(walls)) + allowance
        cpu = max(1.05 * wall, calls * max(0.120, 1.3 * max(cpus)) + allowance)
    except (TypeError, OverflowError, ValueError) as exc:
        raise ValueError("Bad observed cost") from exc
    if not math.isfinite(wall) or not math.isfinite(cpu):
        raise ValueError("Bad observed cost")
    return wall, cpu


def _verify_original_probe():
    probe = OLD_ROOT / "probe"
    arc2.verify(probe)
    if digest(probe / "freeze.json") != FAILED_PROBE_SHA:
        raise ValueError("Original energy probe changed")
    if arc2.read(probe / "decision.json").get("go") is not False:
        raise ValueError("Expected original negative energy probe")


def _require_receipt(previous):
    folder = ROOT / previous
    arc2.verify(folder)
    decision = arc2.read(folder / "decision.json")
    if not isinstance(decision, dict) or decision.get("go") is not True:
        raise RuntimeError(f"{previous} stopped. Preserve the next stage.")
    receipt = arc2.read(ROOT / f"{previous}-admission.json")
    if receipt != {"verified": True, "freeze": digest(folder / "freeze.json")}:
        raise ValueError(f"Missing verified {previous} receipt")


def accounting(stage):
    if stage not in CAPS:
        raise ValueError(stage)
    _verify_original_probe()
    index = ORDER.index(stage)
    for previous in ORDER[:index]:
        _require_receipt(previous)
    old_wall, old_cpu = _charges([OLD_ROOT / "probe" / "budget.json"])
    new_wall, new_cpu = _charges(ROOT.glob("*/budget.json"))
    return (
        min(CAPS[stage][0], LIMIT - old_wall - new_wall),
        min(CAPS[stage][1], LIMIT - CPU_RESERVE - old_cpu - new_cpu),
    )


def _active_rate(path):
    runtime = arc2.read(path / "runtime.json")
    try:
        n = runtime["calls"]
        wall = runtime["active_wall_s"] / n
        cpu = runtime["active_cpu_s"] / n
        if (
            isinstance(n, bool)
            or not math.isfinite(n)
            or n <= 0
            or not math.isfinite(wall)
            or not math.isfinite(cpu)
            or wall <= 0
            or cpu <= 0
        ):
            raise ValueError
        return wall, cpu
    except (KeyError, TypeError, ZeroDivisionError, OverflowError, ValueError) as exc:
        raise ValueError("Bad active observed cost") from exc


def estimate(stage):
    slow = stage != "probe" and arc2.read(ROOT / "probe/decision.json")["tick_s"] > 0.30
    rates = [
        _rate(prior.ROOT / "dev", 3000),
        _rate(arc2.ROOT / "fit"),
        _rate(arc2.ROOT / "test"),
    ]
    for previous in ORDER[: ORDER.index(stage)]:
        rates.append(_active_rate(ROOT / previous))
    return forecast(stage, rates, slow)


def supervise(stage):
    wall, cpu = accounting(stage)
    old_wall, old_cpu = historical()
    cost_wall, cost_cpu = estimate(stage)
    if prior.cpu_clock() > 15 or cost_wall > wall - 20 or cost_cpu > cpu - 30:
        raise RuntimeError("Insufficient budget or stale scope")

    ROOT.mkdir(parents=True, exist_ok=True)
    out = ROOT / stage
    out.mkdir()  # Single use, including failed and interrupted attempts.
    write(out / "budget.json", {"reserved": True, "wall_s": wall, "cpu_s": cpu})
    start = time.monotonic()
    status = "interrupted"
    child = None
    try:
        write(
            out / "forecast.json",
            {
                "remaining_wall_s": wall,
                "remaining_cpu_s": cpu,
                "cost": {"wall_s": cost_wall, "cpu_s": cost_cpu},
                "historical_wall_s": old_wall,
                "historical_cpu_s": old_cpu,
            },
        )
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_OFFLINE="1",
            HF_HOME=str(Path(".cache/hf").resolve()),
        )
        child = subprocess.Popen(
            [sys.executable, "-u", "energy2_study.py", stage],
            env=env,
            start_new_session=True,
        )
        while child.poll() is None:
            if time.monotonic() - start > wall - 20 or prior.cpu_clock() > cpu - 30:
                raise TimeoutError("Resource cap reached")
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        status = child.returncode
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        spent = {"wall_s": time.monotonic() - start, "cpu_s": prior.cpu_clock(), "status": status}
        write(out / "spent.json", spent)
        (out / "spent.json").replace(out / "budget.json")
        print(stage, spent, flush=True)
    if status:
        raise RuntimeError(f"{stage} failed")
    write(out / "freeze.json", prior.artifacts(out))


if __name__ == "__main__":
    supervise(sys.argv[1])
