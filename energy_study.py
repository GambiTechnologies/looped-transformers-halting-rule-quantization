"""Single-use energy study. Run only through energy_budget.py."""

from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

import torch
from transformers import AutoTokenizer

import arc2_data as data
from arc2_budget import read
from arc2_checks import early_checks, real_activations
from arc_budget import cpu_clock
import arc_study as base
from data import SEED, verify_sources
from run import write
from energy_budget import ROOT, require_receipt
from energy_meter import Meter, record
from energy_audit import ARMS, check
from energy_design import worklist, hashes, expected, audit, verify_model


def background(meter):
    """Record only client classes. Do not stop or change other users' processes."""
    desktop = {
        "gnome-shell",
        "Xwayland",
        "xdg-desktop-por",
        "snapd-desktop-i",
        "chrome",
        "nautilus",
    }
    clients = {
        k: [Path(f"/proc/{pid}/comm").read_text().strip() for pid in meter.clients(k)]
        for k in ("Compute", "Graphics")
    }
    check(all(set(names) <= desktop for names in clients.values()), "Unexpected GPU clients")
    return clients


def burst():
    """Sustain load for 21 seconds to check counter cadence and settling before inference."""
    a = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    b = torch.empty_like(a)

    def work():
        start = monotonic()
        while monotonic() - start < 21:
            for _ in range(8):
                torch.mm(a, a, out=b)
            torch.cuda.synchronize()

    return work


def collect(stage, out, meter, models, tok, tokens, debug):
    tasks = worklist(stage, debug)
    write(out / "schedule.json", tasks)
    problems = debug if stage == "probe" else data.load("test")
    # Trace all debug questions once as 24 warmups. Keep panel labels out of collection.
    clock, cpu = monotonic(), cpu_clock()
    base.trace_panel(out, models, tok, tokens, debug, "debug")
    warmup = monotonic() - clock
    reference = expected(stage)
    check_ids = sorted(debug)
    calls = 24

    def request(a, p):
        return base.request(models, tok, tokens, p, [ARMS[a], "fixed", 4])

    def stream(arm, ids):
        observations = []
        for k in ids:
            result, ms = request(arm, problems[k])
            observations.append([k, *result, ms])
        torch.cuda.synchronize()
        return observations

    def soak():
        for i in range(600):
            request("AB"[i % 2], debug[check_ids[(i // 2) % 12]])

    torch.cuda.reset_peak_memory_stats()
    entries = []
    durations = []
    with (out / "windows.jsonl").open("x") as log:
        for name, arm, ids, watch in tasks:
            print("Starting", name, flush=True)
            lead_s = 0
            transition = name.startswith("transition")
            if name.startswith("idle"):
                sleep(8)

                def work():
                    sleep(30.1)
            elif transition:
                sleep(8)
                work = burst()
            elif name == "soak":
                work = soak
                calls += 600
            else:
                lead = monotonic()
                for k in check_ids * 4:
                    request(arm, debug[k])
                lead_s = monotonic() - lead
                calls += 48 + len(ids)

                def work(arm=arm, ids=ids):
                    return stream(arm, ids)

            torch.cuda.synchronize()
            raw, obs = record(meter, work, period=0.2 if watch else 0, ticks=transition)
            row = dict(name=name, raw=raw, lead_s=lead_s, obs=obs)
            base.frame(log, row)
            log.flush()
            entries.append(row)
            result = audit(stage, entries, reference)
            if "reason" in result:
                print("Measurement stop", result["reason"], flush=True)
                break
            if arm:
                durations.append(result["windows"][name]["seconds"])
    write(
        out / "runtime.json",
        dict(
            warmup_s=warmup,
            calls=calls,
            phase_wall_s=monotonic() - clock,
            phase_cpu_s=cpu_clock() - cpu,
            streams=durations,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        ),
    )
    return result


@torch.inference_mode()
def main(stage):
    check(stage in ("probe", "panel"), "Unknown stage")
    out = ROOT / stage
    check(read(out / "budget.json").get("reserved"), "Missing reservation")
    verify_sources()
    inputs = hashes()
    if stage == "panel":
        require_receipt(ROOT)
        check(inputs == read(ROOT / "probe/inputs.json")["hashes"], "Source drift after admission")
    write(
        out / "inputs.json",
        dict(
            hashes=inputs,
            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        ),
    )
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    meter = Meter()
    try:
        identity = meter.identity()
        check(identity["gpu"] == "NVIDIA GeForce RTX 3070", "Different device")
        if stage == "panel":
            check(identity == read(ROOT / "probe/identity.json"), "Device changed")
        write(out / "identity.json", identity)
        tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
        debug = data.load("debug")
        tokens = torch.tensor(read(data.AUDIT)["choice_ids"], device="cuda")
        models = base.prepare(out, tok, debug)
        example = next(iter(debug.values()))["prompt"]
        ids = torch.tensor([tok.encode(example, add_special_tokens=False)], device="cuda")
        write(out / "oracle.json", real_activations(models, ids, tok))
        write(out / "early.json", early_checks(models, ids))
        verify_model(out)
        write(out / "clients.json", background(meter))
        decision = collect(stage, out, meter, models, tok, tokens, debug)
        check(identity == meter.identity() and inputs == hashes(), "Device or input drift")
        write(out / "decision.json", decision)
        print("Passed", decision["go"])
    finally:
        meter.close()


if __name__ == "__main__":
    main(sys.argv[1])
