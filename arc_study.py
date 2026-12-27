"""Supervised ARC evaluation. Run through arc_budget.py, one stage at a time."""

from collections import defaultdict
import json
from pathlib import Path
from random import Random
from time import monotonic
import platform
import shutil
import subprocess
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import arc_data
import arc_policy as policy
from arc_budget import ROOT, cpu_clock, artifacts
import checks
from data import SEED, MANIFEST, digest, verify_sources, windows
from engine import predict
from quant import make_variant
from run import write


def read(file):
    return json.loads(file.read_text())


def fingerprint():
    files = [
        "arc.sha256",
        "arc_data.py",
        "arc_budget.py",
        "arc_policy.py",
        "arc_study.py",
        "arc_stats.py",
        "arc_cross.py",
        "arc_protocol.md",
        "engine.py",
        "checks.py",
        "run.py",
        "quant.py",
        "data.py",
        "sources.sha256",
        "uv.lock",
        "pyproject.toml",
        "results/confirm/attempt-01/weights.json",
        str(arc_data.MANIFEST),
        str(MANIFEST),
    ]
    return {f: digest(f) for f in files}


def frame(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def prepare(out, tok, debug):
    start = monotonic()
    write(out / "kernels.json", checks.kernel_checks())
    before = monotonic()
    model = (
        AutoModelForCausalLM.from_pretrained(
            ".cache/ouro",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="eager",
            use_safetensors=True,
        )
        .eval()
        .to("cuda")
    )
    if model.config.total_ut_steps != 4 or len(model.model.layers) != 24:
        raise ValueError("Unexpected checkpoint")
    torch.cuda.synchronize()
    loaded = monotonic()
    moments, _ = checks.collect(model, windows(tok, read(MANIFEST), "train"))
    torch.cuda.synchronize()
    collected = monotonic()
    models = {"bf16": model, "loop": make_variant(model, moments).eval()}
    torch.cuda.synchronize()
    packed = monotonic()
    weights = checks.audit_weights(models)
    if weights != read(Path("results/confirm/attempt-01/weights.json")):
        raise ValueError("Packing drift")
    write(out / "weights.json", weights)
    prompts = [
        dict(p, ids=tok.encode(p["prompt"], add_special_tokens=False)) for p in debug.values()
    ]
    for v, m in models.items():
        write(out / f"parity-{v}.json", checks.parity(m, prompts))
    info = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        kernel_s=before - start,
        load_s=loaded - before,
        moments_s=collected - loaded,
        pack_s=packed - collected,
        setup_s=monotonic() - start,
        peak=torch.cuda.max_memory_allocated(),
        resident=torch.cuda.memory_allocated(),
        cache=False,
        compile=False,
    )
    write(out / "device.json", info)
    print("Resident models verified", info, flush=True)
    return models


def answer(logits, tokens):
    return logits.index_select(0, tokens).argmax().item(), logits.argmax().item()


def trace(model, tok, tokens, p, variant):
    ids = torch.tensor([tok.encode(p["prompt"], add_special_tokens=False)], device="cuda")
    steps = []
    predict(model, ids, "fixed", 4, trace=steps)
    result = dict(
        id=p["id"], variant=variant, native=[], choices=[], top=[], options=[], margin=[], kl=[]
    )
    old = None
    for step in steps:
        logits = step["logits"]
        choice, top = answer(logits, tokens)
        result["choices"].append(choice)
        result["top"].append(top)
        result["native"].append(step["native"])
        result["margin"].append(step["margin"])
        result["options"].append(logits.index_select(0, tokens).tolist())
        logp = logits.float().log_softmax(0)
        result["kl"].append(None if old is None else (logp.exp() * (logp - old)).sum().item())
        old = logp
    if len(steps) != 4:
        raise ValueError("Incomplete trace")
    return result


def trace_panel(out, models, tok, tokens, problems, name):
    data = {}
    with (out / f"{name}-traces.jsonl").open("x") as stream:
        for p in problems.values():
            for v, m in models.items():
                row = trace(m, tok, tokens, p, v)
                data[v, p["id"]] = row
                frame(stream, row)
    print(name, len(data), "untimed traces", flush=True)
    return data


def request(models, tok, tokens, problem, plan):
    v, rule, value = plan
    torch.cuda.synchronize()
    start = monotonic()
    ids = torch.tensor([tok.encode(problem["prompt"], add_special_tokens=False)], device="cuda")
    logits, d = predict(models[v], ids, rule, value)
    choice, top = answer(logits, tokens)
    decoded = tok.decode([tokens[choice].item()])
    torch.cuda.synchronize()
    ms = 1000 * (monotonic() - start)
    if decoded != " " + arc_data.LETTERS[choice]:
        raise ValueError("Token decode mismatch")
    return (d, choice, top), ms


def schedule(problems, arms, repeats, name):
    rng = Random(f"{SEED}-arc-{name}")
    blocks = defaultdict(list)
    for k, p in problems.items():
        blocks[p["block"]].append(k)
    for rep in range(repeats):
        for block in rng.sample(sorted(blocks), len(blocks)):
            ids = sorted(blocks[block])
            rng.shuffle(ids)
            for i, k in enumerate(ids):
                if i % 2 == 0:
                    order = rng.sample(sorted(arms), len(arms))
                else:
                    order = order[::-1]
                for arm in order:
                    yield rep, k, arm


def measure(out, models, tok, tokens, problems, plans, traces, name, repeats):
    rows = []
    with (out / f"{name}-times.jsonl").open("x") as stream:
        for rep, k, arm in schedule(problems, plans, repeats, name):
            plan = plans[arm]
            obs, ms = request(models, tok, tokens, problems[k], plan)
            if obs != policy.replay(traces[plan[0], k], plan):
                raise ValueError(f"Trace/live mismatch {name} {k} {arm} {obs}")
            r = dict(id=k, arm=arm, repeat=rep, depth=obs[0], choice=obs[1], top=obs[2], ms=ms)
            frame(stream, r)
            rows.append(r)
            if len(rows) % 1000 == 0:
                stream.flush()
                print(name, len(rows), "requests", flush=True)
    print(name, len(rows), "matched observations", flush=True)
    return rows, policy.summarize(rows, problems, plans, repeats)


def forced():
    result = {}
    for v in policy.VARIANTS:
        for d in range(1, 5):
            result[f"{v}_fixed{d}"] = [v, "fixed", d]
            result[f"{v}_gate{d}"] = [v, "native", [2.0 if j < d else 0.0 for j in range(1, 4)]]
    return result


def feasibility(out, models, tok, tokens, splits):
    dev = splits["dev"]
    replay = trace_panel(out, models, tok, tokens, dev, "dev")
    perm = {k: arc_data.rotated(p) for k, p in dev.items()}
    rotated = trace_panel(out, models, tok, tokens, perm, "rotated")
    plans = forced()
    times, metrics = measure(out, models, tok, tokens, dev, plans, replay, "dev", 1)
    write(out / "costs.json", policy.dev_costs(dev, times))
    write(out / "measurements.json", metrics)
    vocab = tokens.tolist()
    scores = {}
    for v in models:
        rows = [replay[v, k] for k in dev]
        scores[v] = dict(
            full=sum(replay[v, k]["choices"][-1] == p["label"] for k, p in dev.items()),
            rotated=sum(rotated[v, k]["choices"][-1] == p["label"] for k, p in perm.items()),
            valid=sum(r["top"][-1] in vocab for r in rows),
            depth_changes=sum(r["choices"][1] != r["choices"][3] for r in rows),
            option_changes=sum(
                replay[v, k]["choices"][-1] != (rotated[v, k]["choices"][-1] + 1) % 4 for k in dev
            ),
        )
    n = len(dev)
    go = (
        all(0.45 <= s["full"] / n <= 0.9 for s in scores.values())
        and scores["loop"]["depth_changes"] / n >= 0.05
    )
    return dict(n=n, scores=scores, go=go)


def fit(out, models, tok, tokens, splits):
    cal, val = splits["fit"], splits["val"]
    costs = read(ROOT / "dev/costs.json")
    traces = trace_panel(out, models, tok, tokens, cal, "fit")
    validation = trace_panel(out, models, tok, tokens, val, "val")
    bf, detail = policy.shortlist(cal, traces, costs, "bf16")
    bf["full"] = ["bf16", "fixed", 4]
    _, bm = measure(out, models, tok, tokens, val, bf, validation, "bf16", 2)
    source = policy.source(bf, bm)
    write(out / "source.json", dict(plans=bf, fit=detail, metrics=bm, source=source))
    if source is None:
        return dict(go=False, reason="BF16 target infeasible")
    loop, detail = policy.shortlist(cal, traces, costs, "loop", source)
    for rule in ("native", "scalar", "margin"):
        loop["transfer_" + rule] = source[rule]
    for d in range(1, 5):
        loop[f"d{d}"] = ["loop", "fixed", d]
    _, lm = measure(out, models, tok, tokens, val, loop, validation, "loop", 2)
    selected = policy.select(loop, lm)
    write(out / "selected.json", dict(plans=loop, fit=detail, metrics=lm, selected=selected))
    design = policy.test_design(splits["test"], selected, lm)
    write(out / "design.json", design)
    return dict(go=True, source=source, selected=selected)


def test(out, models, tok, tokens, splits):
    design = read(ROOT / "fit/design.json")
    test_set = splits["test"]
    panel = {k: p for k, p in test_set.items() if p["block"] in design["secondary_blocks"]}
    if len(panel) != 600 or len(test_set) != 3000:
        raise ValueError("Test split or panel mismatch")
    traces = trace_panel(out, models, tok, tokens, test_set, "test")
    # Both primary policies are included in the same timed blocks as controls on the subset.
    for name, subset, arms in [
        ("primary", {k: p for k, p in test_set.items() if k not in panel}, design["primary"]),
        ("secondary", panel, design["primary"] | design["controls"]),
    ]:
        measure(out, models, tok, tokens, subset, arms, traces, name, 3)
    return dict(go=True, n=len(test_set), secondary=len(panel))


def health():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=driver_version,clocks.sm,clocks.mem,temperature.gpu,memory.free,power.draw",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def main(stage):
    start = monotonic()
    out = ROOT / stage
    if not read(out / "budget.json").get("reserved") or shutil.disk_usage(".").free < 2 * 2**30:
        raise RuntimeError("Missing reservation or insufficient disk")
    verify_sources()
    inputs = fingerprint()
    for prev in ("dev", "fit"):
        if stage == prev:
            break
        if inputs != read(ROOT / prev / "inputs.json")["hashes"]:
            raise ValueError("Source drift")
    if stage == "test":
        if read(ROOT / "fit/freeze.json") != artifacts(ROOT / "fit"):
            raise ValueError("Calibration drift")
    write(
        out / "inputs.json",
        dict(
            hashes=inputs,
            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        ),
    )
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    manifest, records = arc_data.build(tok)
    if manifest != read(arc_data.MANIFEST):
        raise ValueError("ARC input drift")
    splits = {s: {p["id"]: p for p in records if p["split"] == s} for s in arc_data.SIZES}
    tokens = torch.tensor(manifest["choice_ids"], device="cuda")
    hw = health()
    with torch.inference_mode():
        models = prepare(out, tok, splits["debug"])
        warm_start = monotonic()
        for p in list(splits["debug"].values())[::4]:
            for v in models:
                for rule, x in [("fixed", 4), ("native", policy.gate(-1, 0.5)), ("margin", 1e6)]:
                    request(models, tok, tokens, p, [v, rule, x])
        warm = monotonic() - warm_start
        torch.cuda.reset_peak_memory_stats()
        phase = {"dev": feasibility, "fit": fit, "test": test}[stage]
        now = monotonic()
        used_cpu = cpu_clock()
        decision = phase(out, models, tok, tokens, splits)
        wall = monotonic() - now
        compute = cpu_clock() - used_cpu
    if inputs != fingerprint():
        raise ValueError("Inputs changed during execution")
    write(
        out / "runtime.json",
        dict(
            start_gpu=hw,
            end_gpu=health(),
            warmup_s=warm,
            elapsed_s=monotonic() - start,
            phase_wall_s=wall,
            phase_cpu_s=compute,
            peak_bytes=torch.cuda.max_memory_allocated(),
            cpu_s=cpu_clock(),
        ),
    )
    write(out / "decision.json", decision)
    print("Decision", decision, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
