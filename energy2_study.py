"""One resident, key-free measurement stage. Launch via energy2_budget.py only."""

import subprocess
import sys
from time import monotonic, sleep

import torch
from transformers import AutoTokenizer

import arc_study as base
import arc2_data as arc
from arc2_budget import read
from arc2_checks import early_checks, real_activations
from arc_budget import cpu_clock
from data import SEED, verify_sources
from energy_audit import check
from energy_design import verify_model
from energy_meter import Meter, record
from energy_study import background, burst
from energy2_audit import Audit, hashes, plans_for, references, workload
from energy2_budget import ROOT, ORDER, _require_receipt
from energy2_data import load
from run import write


def collect(stage, out, meter, identity, models, tok, tokens, debug):
    tasks, draws, limits = workload(stage)
    write(out / "schedule.json", tasks)
    items = debug if stage == "probe" else load(2 if stage == "session2" else 1)
    start, cpu = monotonic(), cpu_clock()
    base.trace_panel(out, models, tok, tokens, debug, "debug")
    warmup = monotonic() - start
    if stage in ("cal", "session2"):
        base.trace_panel(out, models, tok, tokens, items, "panel")
    active_wall, active_cpu = monotonic() - start, cpu_clock() - cpu
    audit = Audit(stage, tasks, draws, limits, references(stage, debug), identity)
    keys = sorted(debug)

    def request(p, plan):
        return base.request(models, tok, tokens, p, plan)

    def soak():
        for i in range(600):
            request(debug[keys[i // 2 % 12]], audit.arms["AB"[i % 2]])

    def stream(ids, plans):
        obs = []
        for k in ids:
            result, ms = request(items[k], plans[k])
            obs.append([k, *result, ms])
        torch.cuda.synchronize()
        return obs

    torch.cuda.reset_peak_memory_stats()
    with (out / "windows.jsonl").open("x") as log:
        for task in tasks:
            name = task["name"]
            print("Starting", name, flush=True)
            lead_s = 0
            transition = name.startswith("transition")
            active = "arm" in task or name == "soak"
            if active:
                wall0, cpu0 = monotonic(), cpu_clock()
            if name.startswith("idle"):
                sleep(45)
                background(meter)

                def work():
                    sleep(30.1)
            elif transition:
                sleep(45)
                work = burst()
            elif name == "soak":
                work = soak
            else:
                ids = task["ids"]
                plans = plans_for(task, audit.arms, draws)
                lead = monotonic()
                for k, example in zip(keys * 10, ids[:120], strict=True):
                    request(debug[k], plans[example])
                lead_s = monotonic() - lead

                def work(ids=ids, plans=plans):
                    return stream(ids, plans)

            torch.cuda.synchronize()
            raw, obs = record(
                meter, work, period=0.2 if task.get("watch", True) else 0, ticks=transition
            )
            if active:
                active_wall += monotonic() - wall0
                active_cpu += cpu_clock() - cpu0
            row = dict(name=name, raw=raw, lead_s=lead_s, obs=obs)
            base.frame(log, row)
            log.flush()
            if not audit.accept(row):
                print("Measurement stop", audit.result["reason"], flush=True)
                break

    write(
        out / "runtime.json",
        dict(
            calls=audit.calls,
            warmup_s=warmup,
            active_wall_s=active_wall,
            active_cpu_s=active_cpu,
            phase_wall_s=monotonic() - start,
            phase_cpu_s=cpu_clock() - cpu,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        ),
    )
    return audit.result


@torch.inference_mode()
def main(stage):
    out = ROOT / stage
    check(
        stage in ORDER and read(out / "budget.json").get("reserved") is True, "Missing reservation"
    )
    for prev in ORDER[: ORDER.index(stage)]:
        _require_receipt(prev)
    verify_sources()
    inputs = hashes()
    if stage != "probe":
        check(inputs == read(ROOT / "probe/inputs.json")["hashes"], "Source drift")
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
        check(identity == read(ROOT.parent / "energy/probe/identity.json"), "Different device")
        write(out / "identity.json", identity)
        tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
        debug = arc.load("debug")
        tokens = torch.tensor(read(arc.AUDIT)["choice_ids"], device="cuda")
        models = base.prepare(out, tok, debug)
        example = next(iter(debug.values()))["prompt"]
        ids = torch.tensor([tok.encode(example, add_special_tokens=False)], device="cuda")
        write(out / "oracle.json", real_activations(models, ids, tok))
        write(out / "early.json", early_checks(models, ids))
        verify_model(out)
        write(out / "clients.json", background(meter))
        decision = collect(stage, out, meter, identity, models, tok, tokens, debug)
        check(identity == meter.identity() and inputs == hashes(), "Device or input drift")
        write(out / "decision.json", decision)
        print("Passed", decision["go"])
    finally:
        meter.close()


if __name__ == "__main__":
    main(sys.argv[1])
