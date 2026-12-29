"""Supervise one sequential local phase, with a shared deadline for all seven processes."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from domains import ARMS
from domain_report import OUT, ADMISSION
from run import write

CAPS = {"dev": 3600, "test": 7200}


def launch(cmd, deadline):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("No budget remaining")
    subprocess.run([sys.executable, "-B", *cmd], check=True, timeout=remaining)


def phase(root, split):
    start = monotonic()
    deadline = start + CAPS[split]
    dest = OUT / split
    dest.mkdir(parents=True, exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(root / "hf")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    clock = dict(start_utc=datetime.now(timezone.utc).isoformat(), cap_s=CAPS[split], arms_s={})
    ok = False
    try:
        order = ARMS if split == "dev" else tuple(reversed(ARMS))
        for arm in order:
            t = monotonic()
            print("Starting", arm, split, flush=True)
            launch(["domain_measure.py", str(root), arm, split], deadline)
            clock["arms_s"][arm] = monotonic() - t
        write(dest / "wall.json", clock)
        launch(["domain_report.py", "admit" if split == "dev" else "report", str(root)], deadline)
        ok = monotonic() <= deadline
        if not ok:
            raise TimeoutError("Phase exceeded wall budget")
    finally:
        write(
            dest / "status.json",
            dict(
                completed=ok,
                seconds=monotonic() - start,
                end_utc=datetime.now(timezone.utc).isoformat(),
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("split", choices=CAPS)
    args = cli.parse_args()
    if args.split == "test":
        if not json.loads((OUT / "dev" / "status.json").read_bytes())["completed"]:
            raise ValueError("Incomplete development")
        if not any(json.loads(ADMISSION.read_bytes())["counts"].values()):
            raise ValueError("No eligible tasks")
    phase(args.root, args.split)
