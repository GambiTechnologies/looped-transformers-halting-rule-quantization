"""Collect one single-use phase. The only model inputs are historical debug prompts."""

from functools import partial
import subprocess
import sys
from time import monotonic, sleep

import torch
from transformers import AutoTokenizer

import arc_study as base
import arc2_data as arc
from arc2_budget import read
from arc2_checks import early_checks, real_activations
from arc2_replay import validate_traces
from data import SEED, verify_sources
from energy_audit import check, Invalid
from energy_design import verify_model
from energy_study import background
from energy3_audit import Audit, inputs
from energy3_budget import ROOT, SECOND, receipt
from energy3_meter import Meter, record
from run import write


def synthetic():
    a = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    b = torch.empty_like(a)

    def work(arm, seconds):
        if arm == "idle":
            sleep(seconds)
            return 0, None
        start = monotonic()
        count = 0
        while monotonic() - start < seconds:
            for _ in range(8):
                torch.mm(a, a, out=b)
            torch.cuda.synchronize()
            count += 8
        return count, None

    return work


def prepare(out):
    verify_sources()
    tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    debug = arc.load("debug")
    tokens = torch.tensor(read(arc.AUDIT)["choice_ids"], device="cuda")
    models = base.prepare(out, tok, debug)
    example = next(iter(debug.values()))["prompt"]
    ids = torch.tensor([tok.encode(example, add_special_tokens=False)], device="cuda")
    write(out / "oracle.json", real_activations(models, ids, tok))
    write(out / "early.json", early_checks(models, ids))
    verify_model(out)
    traces = base.trace_panel(out, models, tok, tokens, debug, "debug")

    def request(k, plan):
        return base.request(models, tok, tokens, debug[k], plan)

    return request, validate_traces(traces.values(), debug)


def inference(request, audit, arm):
    if arm.startswith("idle"):
        sleep(30.1)
        return 0, None
    if arm == "soak":
        for i in range(600):
            request(audit.debug[i // 2 % 12], audit.plans["AB"[i % 2]])
        return 600, None
    plan = audit.plans[arm]
    obs = []
    start = monotonic()
    while monotonic() - start < 33:
        for k in audit.debug:
            result, ms = request(k, plan)
            obs.append([k, *result, ms])
    torch.cuda.synchronize()
    return len(obs), obs


def collect(out, meter, audit, request):
    workload = synthetic() if audit.phase == "A" else partial(inference, request, audit)
    with (out / "windows.jsonl").open("x") as log:
        for i, task in enumerate(audit.tasks):
            arm = task["arm"]
            print(i, arm, task["mode"], flush=True)
            start = monotonic()
            lead = 0
            if audit.phase == "A":
                if i % 4 == 0:
                    workload(arm, 45)
                    lead = monotonic() - start
                work = partial(workload, arm, 30.1)
            else:
                if arm.startswith("idle"):
                    sleep(45)
                    lead = monotonic() - start
                elif i >= 2 and (i - 2) % 3 == 0:
                    for k in audit.debug * 10:
                        request(k, audit.plans[arm])
                    lead = monotonic() - start
                work = partial(workload, arm)
            torch.cuda.synchronize()
            raw, (count, obs) = record(meter, work, task["mode"])
            row = dict(task=task, raw=raw, count=count, obs=obs, lead_s=lead)
            base.frame(log, row)
            log.flush()
            try:
                audit.accept(row)
            except Invalid as exc:
                return dict(complete=False, failed=task, reason=str(exc), windows=audit.rows)
    return audit.decision()


@torch.inference_mode()
def main(phase):
    out = ROOT / phase
    check(phase in ("A", "B") and read(out / "budget.json")["reserved"] is True, "Reservation")
    sealed = inputs()
    if phase == "B":
        check(read(ROOT / "A-verified.json") == receipt(), "Missing A verification")
        check(read(ROOT / "A/inputs.json") == sealed, "Inputs changed")
    write(out / "inputs.json", sealed)
    write(
        out / "code.json",
        dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()),
    )
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    meter = Meter()
    try:
        identity = meter.identity()
        check(identity == read(SECOND / "probe/identity.json"), "GPU, driver or power limit drift")
        write(out / "identity.json", identity)
        request, traces = prepare(out) if phase == "B" else (None, None)
        write(out / "clients.json", background(meter))
        baseline = meter.sample()
        check(baseline["limit"] == identity["limit_mw"], "Starting power limit drift")
        write(out / "baseline.json", baseline)
        result = collect(out, meter, Audit(phase, baseline, traces), request)
        check(identity == meter.identity() and inputs() == sealed, "Device or source drift")
        write(out / "decision.json", result)
        print({k: v for k, v in result.items() if k not in ("arms", "pairs", "polling", "windows")})
    finally:
        meter.close()


if __name__ == "__main__":
    main(sys.argv[1])
