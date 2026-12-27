"""One isolated systemd scope per ARC stage. Charge the whole tree, including failures."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run import write
from data import digest

ROOT = Path("results/arc")
LIMIT = 36_000
CPU_RESERVE = 12_000  # 2k data/setup, 4k offline analysis, 6k contingency
GPU_RESERVE = 4500
STAGES = ("dev", "fit", "test")


def used():
    prior = [json.loads(p.read_text()) for p in ROOT.glob("*/budget.json")]
    if any(p.get("reserved") for p in prior):
        raise RuntimeError("Unresolved reservation")
    return sum(p["wall_s"] for p in prior), sum(p["cpu_s"] for p in prior)


def allowance(wall, cpu):
    return LIMIT - GPU_RESERVE - wall, LIMIT - CPU_RESERVE - cpu


def cpu_clock():
    relative = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    base = Path("/sys/fs/cgroup") / relative.lstrip("/")
    if not (base.name.startswith("run-") and base.name.endswith(".scope")):
        raise RuntimeError("Launch using systemd-run --user --scope --quiet")
    fields = dict(line.split() for line in (base / "cpu.stat").read_text().splitlines())
    return int(fields["usage_usec"]) / 1e6


def artifacts(folder):
    return {
        p.name: digest(p)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != "freeze.json"
    }


def projected(stage, previous):
    # Include costs of test traces separately from actual live requests.
    runs = 90_000 if stage == "fit" else 42_000
    calls = 3000 if stage == "fit" else 4800 + 2 * 600 * (9 + 16)
    time = json.loads((previous / "runtime.json").read_text())
    return {
        k: runs * max(floor, 1.3 * time[k] / calls) + 300
        for k, floor in (("phase_wall_s", 0.22), ("phase_cpu_s", 0.12))
    }


def supervise(stage):
    index = STAGES.index(stage)
    ROOT.mkdir(exist_ok=True, parents=True)
    if index:
        previous = ROOT / STAGES[index - 1]
        if json.loads((previous / "budget.json").read_text()).get("status") != 0:
            raise RuntimeError("Previous stage failed")
        if not json.loads((previous / "decision.json").read_text())["go"]:
            raise RuntimeError("Predeclared stop")
    wall, cpu = allowance(*used())
    if min(wall, cpu) < 60 or cpu_clock() > 15:
        raise RuntimeError("Insufficient budget or scope not new")
    if index:
        for name in STAGES[:index]:
            path = ROOT / name
            if json.loads((path / "freeze.json").read_text()) != artifacts(path):
                raise ValueError("Frozen input changed")
        forecast = projected(stage, previous)
        if forecast["phase_wall_s"] > wall or forecast["phase_cpu_s"] > cpu:
            raise TimeoutError(f"Insufficient remaining budget {wall=} {cpu=} {forecast=}")
        print("Admission", forecast, "remaining", wall, cpu, flush=True)
    out = ROOT / stage
    out.mkdir()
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
        ARC_WALL=str(wall),
        ARC_CPU=str(cpu),
    )
    child = subprocess.Popen(
        [sys.executable, "-u", "arc_study.py", stage], env=env, start_new_session=True
    )
    status = "interrupted"
    try:
        while child.poll() is None:
            if time.monotonic() - start > wall - 20 or cpu_clock() > cpu - 30:
                raise TimeoutError("ARC stage budget exhausted")
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        status = child.returncode
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        final = dict(wall_s=time.monotonic() - start, cpu_s=cpu_clock(), status=status)
        write(out / "spent.json", final)
        (out / "spent.json").replace(out / "budget.json")
        print(stage, final, flush=True)
    if status:
        raise RuntimeError(f"Stage {stage} failed")
    write(out / "freeze.json", artifacts(out))


if __name__ == "__main__":
    supervise(sys.argv[1])
