"""Resident, cache-free ARC successor. Launch via arc2_budget.py."""

import shutil
import subprocess
import sys
from time import monotonic

import torch
from transformers import AutoTokenizer

from arc_budget import cpu_clock
import arc_study as base
import arc_policy as policy
import arc2_data as data
from arc2_budget import ROOT, DEV, FIT, verify, read
from arc2_checks import real_activations, early_checks
from arc2_replay import design_for, test_panels, timing_panel, validate_traces, require
from arc2_selection import select
from data import SEED, digest, verify_sources
from run import write

SOURCES = (
    "arc2_budget.py",
    "arc2_checks.py",
    "arc2_data.py",
    "arc2_diagnostics.py",
    "arc2_policy.py",
    "arc2_replay.py",
    "arc2_selection.py",
    "arc2_study.py",
    "arc2_protocol.md",
    str(data.AUDIT),
)


def fingerprint():
    previous = base.fingerprint()
    require(previous == read(DEV / "inputs.json")["hashes"], "Original implementation changed")
    return previous | {p: digest(p) for p in SOURCES}


def collect(stage, out, models, tok, tokens):
    calls = 0

    def trace(name, items):
        nonlocal calls
        panel = base.trace_panel(out, models, tok, tokens, items, name)
        calls += len(panel)
        return validate_traces(panel.values(), items)

    def measure(name, items, arms, traces, repeats):
        nonlocal calls
        rows = []
        with (out / f"{name}-times.jsonl").open("x") as stream:
            for rep, k, a in base.schedule(items, arms, repeats, name):
                plan = arms[a]
                obs, ms = base.request(models, tok, tokens, items[k], plan)
                require(obs == policy.replay(traces[plan[0], k], plan), "Live mismatch")
                row = dict(repeat=rep, id=k, arm=a, depth=obs[0], choice=obs[1], top=obs[2], ms=ms)
                base.frame(stream, row)
                rows.append(row)
                if len(rows) % 1000 == 0:
                    stream.flush()
                    print(name, len(rows), "verified requests")
        timing_panel(rows, items, arms, traces, name, repeats)
        calls += len(rows)
        return rows

    if stage == "fit":
        cal, val = data.load("fit"), data.load("val")
        fit = trace("fit", cal)
        validation = trace("val", val)
        decision = select(
            cal,
            val,
            fit,
            read(DEV / "costs.json"),
            lambda v, plans: measure(v, val, plans, validation, 2),
        )
        write(out / "decision.json", decision)
        if decision["go"]:
            write(out / "design.json", design_for(data.load("schedule"), decision))
        print("Frozen selection", decision.get("reason", "admit after verification"))
        for j in range(1, 4):
            name = f"order{j}"
            trace(name, data.load(name))
    else:
        problems = data.load("test")
        design = read(FIT / "design.json")
        require(design == design_for(problems, read(FIT / "decision.json")), "Test design drift")
        traces = trace("test", problems)
        for name, subset, plans in test_panels(problems, design):
            measure(name, subset, plans, traces, 3)
        require(calls == 42000, "Incomplete test")
    return calls


@torch.inference_mode()
def main(stage):
    start = monotonic()
    out = ROOT / stage
    require(
        stage in ("fit", "test") and read(out / "budget.json").get("reserved"),
        "Missing reservation",
    )
    require(shutil.disk_usage(".").free > 1 << 30, "Insufficient space")
    verify_sources()
    inputs = fingerprint()
    if stage == "test":
        verify(FIT)
        require(
            read(FIT / "decision.json")["go"] and inputs == read(FIT / "inputs.json")["hashes"],
            "Selection or sources changed",
        )
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write(out / "inputs.json", dict(hashes=inputs, commit=head))
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    debug = data.load("debug")
    tokens = torch.tensor(read(data.AUDIT)["choice_ids"], device="cuda")
    hardware = base.health()
    models = base.prepare(out, tok, debug)
    ids = torch.tensor(
        [tok.encode(next(iter(debug.values()))["prompt"], add_special_tokens=False)], device="cuda"
    )
    write(out / "oracle.json", real_activations(models, ids, tok))
    write(out / "early.json", early_checks(models, ids))
    before = monotonic()
    for p in list(debug.values())[::4]:
        for v in models:
            for rule, value in [
                ("fixed", 4),
                ("native", [2.0, 0.0, 0.0]),
                ("native", [2.0, 2.0, 0.0]),
                ("margin", 1e6),
            ]:
                base.request(models, tok, tokens, p, [v, rule, value])
    torch.cuda.reset_peak_memory_stats()
    now = monotonic()
    cpu = cpu_clock()
    calls = collect(stage, out, models, tok, tokens)
    wall = monotonic() - now
    work = cpu_clock() - cpu
    require(fingerprint() == inputs, "Source drift during study")
    write(
        out / "runtime.json",
        dict(
            calls=calls,
            phase_wall_s=wall,
            phase_cpu_s=work,
            warmup_s=now - before,
            start_gpu=hardware,
            end_gpu=base.health(),
            elapsed_s=monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            cpu_s=cpu_clock(),
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1])
