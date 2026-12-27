"""Single-use, offline energy study stages with a fresh resource account."""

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
from run import write

ROOT = Path("results/energy")
LIMIT = 36_000
CPU_RESERVE = 600
CAPS = {"probe": (1080, 1200), "panel": (2880, 3120)}
CALLS = {"probe": (2560, 396), "panel": (11168, 300)}


def forecast(stage, rates):
    calls, allowance = CALLS[stage]
    rates = list(rates)
    if not rates:
        raise ValueError("Missing observed costs")
    try:
        if any(not math.isfinite(v) or v <= 0 for pair in rates for v in pair):
            raise ValueError("Bad observed cost")
        walls, cpus = zip(*rates, strict=True)
        wall = calls * max(0.220, 1.3 * max(walls)) + allowance
        cpu = max(1.05 * wall, calls * max(0.120, 1.3 * max(cpus)) + allowance)
    except (TypeError, OverflowError) as exc:
        raise ValueError("Bad observed cost") from exc
    if not math.isfinite(wall) or not math.isfinite(cpu):
        raise ValueError("Bad observed cost")
    return wall, cpu


def require_receipt(root):
    root = Path(root)
    probe = root / "probe"
    arc2.verify(probe)
    receipt = arc2.read(root / "admission.json")
    if receipt.get("verified") is not True or receipt != {
        "verified": True,
        "probe": digest(probe / "freeze.json"),
    }:
        raise ValueError("Missing verified probe receipt")
    if arc2.read(probe / "decision.json").get("go") is not True:
        raise RuntimeError("Probe stopped. Preserve the panel.")


def _charges(paths):
    wall = cpu = 0.0
    for path in paths:
        charge = arc2.read(path)
        if charge.get("reserved"):
            raise RuntimeError(f"Unresolved reservation: {path}")
        w, c = charge["wall_s"], charge["cpu_s"]
        if not all(math.isfinite(v) and v >= 0 for v in (w, c)):
            raise ValueError(f"Invalid charge: {path}")
        wall += w
        cpu += c
    return wall, cpu


def accounting(stage):
    if stage not in CAPS:
        raise ValueError(stage)
    if stage == "panel":
        require_receipt(ROOT)
    wall, cpu = _charges(ROOT.glob("*/budget.json"))
    return min(CAPS[stage][0], LIMIT - wall), min(CAPS[stage][1], LIMIT - CPU_RESERVE - cpu)


def historical():
    wall, cpu = prior.used()
    other_wall, other_cpu = _charges(arc2.ROOT.glob("*/budget.json"))
    return wall + other_wall, cpu + other_cpu


def _rate(path, calls=None):
    runtime = arc2.read(path / "runtime.json")
    n = calls if calls is not None else runtime["calls"]
    try:
        if not math.isfinite(n) or n <= 0:
            raise ValueError("Bad call count")
        return runtime["phase_wall_s"] / n, runtime["phase_cpu_s"] / n
    except (TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Bad observed cost") from exc


def supervise(stage):
    wall, cpu = accounting(stage)
    old_wall, old_cpu = historical()
    rates = [
        _rate(prior.ROOT / "dev", 3000),
        _rate(arc2.ROOT / "fit"),
        _rate(arc2.ROOT / "test"),
    ]
    if stage == "panel":
        rates.append(_rate(ROOT / "probe"))
    cost_wall, cost_cpu = forecast(stage, rates)
    if prior.cpu_clock() > 15 or cost_wall > wall - 20 or cost_cpu > cpu - 30:
        raise RuntimeError("Insufficient budget or stale scope")

    ROOT.mkdir(parents=True, exist_ok=True)
    out = ROOT / stage
    out.mkdir()  # A stage is single-use, including failed or interrupted attempts.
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
            [sys.executable, "-u", "energy_study.py", stage], env=env, start_new_session=True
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
