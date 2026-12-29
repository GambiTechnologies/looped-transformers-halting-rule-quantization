"""Freeze masked SciQ inputs and supervise single-use GPU stages."""

import math
import os
from pathlib import Path
import subprocess
import sys
import time

from arc_budget import artifacts
from arc2_budget import read, verify
from arc2_replay import require
from data import digest, verify_sources
from run import write

OUT = Path("results/transfer")
PANEL = Path("data/transfer_panel.json")
DESIGN = Path("results/arc2/fit/design.json")
STAGES = ("debug", "diagnostic", "test")
WALL = 9_000
CPU = 14_400
OFFLINE = 3_600  # one core-hour reserved for CPU-only work, including checks
GUARD = 30


def arms():
    require(
        digest(DESIGN) == "b735d028ea9fcf04f1e526fb0152ba3068f1a96060db3c7a716663744e4ad452",
        "ARC design drift",
    )
    d = read(DESIGN)
    return d["primary"] | {a: d["controls"][a] for a in ("d3", "d4")}


def prepare(root):
    from transformers import AutoTokenizer
    from transfer_data import build

    verify_sources()
    arms()
    tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    manifest, inputs, keys = build(root, tok)
    exports = {}
    for name, rows in {**inputs, "keys": keys}.items():
        dest = root / f"{name}.json"
        if dest.exists():
            require(read(dest) == rows, f"Changed {name}")
        else:
            write(dest, rows)
        exports[name] = digest(dest)
    frozen = dict(manifest=manifest, exports=exports, sizes={s: len(inputs[s]) for s in STAGES})
    if PANEL.exists():
        require(frozen == read(PANEL), "SciQ panel changed")
    else:
        write(PANEL, frozen)
    print(frozen["sizes"])


def load(root, name):
    p = root / f"{name}.json"
    panel = read(PANEL)
    require(digest(p) == panel["exports"][name], "Changed local export")
    rows = read(p)
    if name != "keys":
        expected = {"id", "prompt", "tokens", "block", "stratum"}
        if name != "test":
            expected.update(("question", "choices"))
        require(len(rows) == panel["sizes"][name], "Incomplete input")
        require(all(set(v) == expected and v["id"] == k for k, v in rows.items()), "Input fields")
    return rows


def fingerprint():
    files = sorted(Path(".").glob("transfer_*.py")) + [
        PANEL,
        DESIGN,
        Path("transfer_protocol.md"),
        Path("data/transfer_sources.json"),
        Path("results/extended/attempt-01/weights.json"),
        Path("results/arc2/fit/inputs.json"),
    ]
    original = read(files[-1])["hashes"]
    require(all(digest(p) == h for p, h in original.items()), "Historical source drift")
    return original | {str(p): digest(p) for p in files}


def plan(n, rates, *, test_only=False):
    """Forecast synchronized work from per-call observations in seconds."""
    require(type(n) is int and 750 <= n <= 900 and n % 10 == 0, "Invalid size")
    diagnostic = 0 if test_only else 3 * 300
    counts = {"trace": diagnostic * 16 + 2 * n, "span": diagnostic * 4, "timed": 12 * n}
    estimate = {"calls": sum(counts.values())}
    for key, floor in (("wall", 0.22), ("cpu", 0.12)):
        total = 300.0 if test_only else 600.0
        for kind, count in counts.items():
            rate = rates.get(kind, {}).get(key)
            require(type(rate) in (int, float) and math.isfinite(rate) and rate >= 0, "Bad rate")
            total += count * max(floor, 1.3 * rate)
        estimate[key] = total
    return estimate


def cpu():
    group = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    path = Path("/sys/fs/cgroup") / group.lstrip("/")
    require(
        path.name.startswith("sciq-") and path.suffix == ".service", "Use fresh systemd service"
    )
    return (
        int(
            dict(line.split() for line in (path / "cpu.stat").read_text().splitlines())[
                "usage_usec"
            ]
        )
        / 1e6
    )


def run(root, stage):
    start = time.monotonic()
    wall_left, cpu_left = WALL - GUARD, CPU - OFFLINE - GUARD
    require(cpu() < 15, "Reused cgroup")
    inputs = fingerprint()
    require(
        not subprocess.check_output(["git", "status", "--porcelain", "--", *inputs]),
        "Uncommitted inputs",
    )
    previous_rates = {}
    for earlier in STAGES[: STAGES.index(stage)]:
        folder = OUT / earlier
        verify(folder)
        admission = read(OUT / f"{earlier}.json")
        require(admission["receipt"] == digest(folder / "freeze.json"), "Earlier stage needs audit")
        require(read(folder / "inputs.json")["hashes"] == inputs, "Changed stage inputs")
        charge = read(folder / "budget.json")
        wall_left -= charge["wall_s"]
        cpu_left -= charge["cpu_s"]
        for kind, pair in read(folder / "runtime.json")["rates"].items():
            previous_rates[kind] = {
                k: max(t, previous_rates.get(kind, {}).get(k, 0)) for k, t in pair.items()
            }
    if stage == "debug":
        forecast = dict(wall=600, cpu=600)
    else:
        forecast = plan(read(PANEL)["sizes"]["test"], previous_rates, test_only=stage == "test")
    print(stage, forecast, "remaining", wall_left, cpu_left, flush=True)
    require(forecast["wall"] < wall_left and forecast["cpu"] < cpu_left, "Insufficient budget")
    out = OUT / stage
    out.mkdir(parents=True)
    write(
        out / "inputs.json",
        dict(
            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            hashes=inputs,
            forecast=forecast,
            wall_left=wall_left,
            cpu_left=cpu_left,
        ),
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
    # A killed supervisor leaves a non-reusable directory without a successful freeze.
    status = "interrupted"
    try:
        with subprocess.Popen(
            [sys.executable, "-Bu", "transfer_measure.py", str(root), stage], env=env
        ) as child:
            try:
                while child.poll() is None:
                    if time.monotonic() - start > wall_left or cpu() > cpu_left:
                        raise TimeoutError("Stage budget exhausted")
                    time.sleep(0.5)
            finally:
                if child.poll() is None:
                    child.kill()
                status = child.wait()
        require(time.monotonic() - start < wall_left and cpu() < cpu_left, "Budget exceeded")
        require(status == 0 and fingerprint() == inputs, "Stage failed or sources changed")
    finally:
        write(
            out / "budget.json", dict(status=status, wall_s=time.monotonic() - start, cpu_s=cpu())
        )
    write(out / "freeze.json", artifacts(out))


if __name__ == "__main__":
    _, action, path = sys.argv
    if action == "prepare":
        prepare(Path(path))
    else:
        run(Path(path), action)
