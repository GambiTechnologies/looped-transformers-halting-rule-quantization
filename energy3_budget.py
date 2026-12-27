"""Run only the two approved local phases in fresh, single-use cgroups."""

import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic

from arc_budget import artifacts, cpu_clock
from arc2_budget import read, verify
from data import digest
from energy_budget import _charges
from energy2_budget import CPU_RESERVE, LIMIT, OLD_ROOT, ROOT as SECOND, _verify_original_probe
from run import write

ROOT = Path("results/energy3")
CAPS = {"A": (1800, 1800), "B": (3000, 3300)}
PROBE_HASH = "bb65882f359208f566d620088845a6f52978c28b40887bf51797e9af4c71c9bf"


def receipt():
    folder = ROOT / "A"
    verify(folder)
    if read(folder / "decision.json")["complete"] is not True:
        raise ValueError("Incomplete polling study")
    return {"verified": True, "freeze": digest(folder / "freeze.json")}


def check_history():
    _verify_original_probe()
    folder = SECOND / "probe"
    verify(folder)
    if (
        digest(folder / "freeze.json") != PROBE_HASH
        or read(folder / "decision.json")["go"] is not False
    ):
        raise ValueError("Unexpected prior probe")


def accounting(phase):
    wall, cpu = CAPS[phase]
    check_history()
    if phase == "B" and read(ROOT / "A-verified.json") != receipt():
        raise ValueError("Missing offline A verification")
    paths = [p for root in (OLD_ROOT, SECOND, ROOT) for p in root.glob("*/budget.json")]
    used_wall, used_cpu = _charges(paths)
    if used_wall + wall > LIMIT or used_cpu + cpu + CPU_RESERVE > LIMIT:
        raise RuntimeError("Insufficient remaining resources")
    return dict(
        wall_s=wall,
        cpu_s=cpu,
        prior_wall_s=used_wall,
        prior_cpu_s=used_cpu,
        offline_cpu_reserve_s=CPU_RESERVE,
    )


def supervise(phase):
    reservation = accounting(phase)
    if cpu_clock() > 15:
        raise RuntimeError("Stale scope")
    ROOT.mkdir(exist_ok=True)
    out = ROOT / phase
    out.mkdir()
    write(out / "reservation.json", reservation)
    write(out / "budget.json", dict(reservation, reserved=True))
    start = monotonic()
    status = "interrupted"
    child = None
    try:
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
            [sys.executable, "-u", "energy3_study.py", phase], env=env, start_new_session=True
        )
        while child.poll() is None:
            if (
                monotonic() - start > reservation["wall_s"] - 20
                or cpu_clock() > reservation["cpu_s"] - 30
            ):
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
        spent = dict(wall_s=monotonic() - start, cpu_s=cpu_clock(), status=status)
        write(out / "spent.json", spent)
        (out / "spent.json").replace(out / "budget.json")
        print(phase, spent, flush=True)
    if status:
        raise RuntimeError("Phase execution failed")
    write(out / "freeze.json", artifacts(out))


if __name__ == "__main__":
    supervise(sys.argv[1])
