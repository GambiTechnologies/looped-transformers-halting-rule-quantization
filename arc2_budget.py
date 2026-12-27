"""Single-use ARC successor stages sharing the original capped resource account."""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import arc_budget as prior
from data import digest
from run import write

ROOT = Path("results/arc2")
DEV = prior.ROOT / "dev"
FIT = ROOT / "fit"
DEV_SHA = "2afe6816b6a36513166bad0e19190129b6c711bac0341957629ebfdc46052476"


def read(path):
    return json.loads(path.read_text())


def verify(folder):
    if (
        read(folder / "freeze.json") != prior.artifacts(folder)
        or read(folder / "budget.json").get("status") != 0
    ):
        raise ValueError(f"Stage failed or changed: {folder}")


def accounting(stage):
    if stage not in ("fit", "test"):
        raise ValueError(stage)
    if digest(DEV / "freeze.json") != DEV_SHA or read(DEV / "decision.json")["go"] is not False:
        raise ValueError("Expected original negative feasibility screen")
    verify(DEV)
    wall, cpu = prior.used()
    if stage == "test":
        verify(FIT)
        if read(FIT / "decision.json")["go"] is not True:
            raise RuntimeError("Validation stopped. Preserve the test set.")
        if read(ROOT / "admission.json") != {"fit": digest(FIT / "freeze.json"), "verified": True}:
            raise ValueError("Missing verified selection")
    for path in ROOT.glob("*/budget.json"):
        charge = read(path)
        if charge.get("reserved"):
            raise RuntimeError("Unresolved reservation")
        wall += charge["wall_s"]
        cpu += charge["cpu_s"]
    return prior.allowance(wall, cpu)


def forecast(stage, rates):
    remaining, setup = {"fit": (39600 + 42000, 600), "test": (42000, 300)}[stage]

    def bound(key, floor):
        values = [r["phase_" + key + "_s"] / n for r, n in rates]
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("Bad observed cost")
        return setup + remaining * max(floor, 1.3 * max(values))

    return dict(wall_s=bound("wall", 0.220), cpu_s=bound("cpu", 0.120))


def supervise(stage):
    wall, cpu = accounting(stage)
    rates = [(read(DEV / "runtime.json"), 3000)]
    if stage == "test":
        record = read(FIT / "runtime.json")
        rates.append((record, record["calls"]))
    cost = forecast(stage, rates)
    if prior.cpu_clock() > 15 or not (cost["wall_s"] <= wall and cost["cpu_s"] <= cpu):
        raise RuntimeError(f"Insufficient budget or stale scope {wall=} {cpu=} {cost=}")
    print("Admission", cost, "remaining", wall, cpu, flush=True)
    out = ROOT / stage
    out.mkdir(parents=True)
    write(out / "budget.json", dict(reserved=True, wall_s=wall, cpu_s=cpu))
    start = time.monotonic()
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
    status = "interrupted"
    child = None
    try:
        write(out / "forecast.json", dict(remaining_wall_s=wall, remaining_cpu_s=cpu, cost=cost))
        child = subprocess.Popen(
            [sys.executable, "-u", "arc2_study.py", stage], env=env, start_new_session=True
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
        spent = dict(wall_s=time.monotonic() - start, cpu_s=prior.cpu_clock(), status=status)
        write(out / "spent.json", spent)
        (out / "spent.json").replace(out / "budget.json")
        print(stage, spent, flush=True)
    if status:
        raise RuntimeError(f"{stage} failed")
    write(out / "freeze.json", prior.artifacts(out))


if __name__ == "__main__":
    supervise(sys.argv[1])
