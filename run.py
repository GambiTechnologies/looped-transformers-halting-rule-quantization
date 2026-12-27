"""Offline one-GPU pilot. The supervising process reserves wall time before launch."""

import json
import os
from pathlib import Path
from time import perf_counter
import subprocess
import sys

ROOT = Path("results/extended")


def write(file, obj):
    with file.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def supervise(*, confirmation=False):
    from data import ADJUDICATION, BLIND, LABELS, PILOT_MANIFEST, digest, verify_sources, MANIFEST

    verify_sources()
    root = Path("results/confirm") if confirmation else ROOT
    root.mkdir(parents=True, exist_ok=True)
    # An interrupted supervisor leaves its reservation in place. Fail closed on restart.
    attempts = sorted(root.glob("attempt-*"))
    used = sum(json.loads((d / "budget.json").read_text())["seconds"] for d in attempts)
    prior = []
    if confirmation:
        prior = sorted(ROOT.glob("attempt-*/budget.json"))
        if ROOT / "attempt-01/budget.json" not in prior:
            raise RuntimeError("Missing extended-pilot budget")
        used += sum(json.loads(b.read_text())["seconds"] for b in prior)
    if any((d / "freeze.json").exists() for d in attempts):
        raise RuntimeError("Test already unlocked. Do not rerun held-out selection.")
    remaining = int(10 * 3600 - 50 - used)
    if remaining < 60:
        raise TimeoutError("No GPU allocation left for a run")
    out = root / f"attempt-{len(attempts) + 1:02d}"
    out.mkdir()
    budget = out / "budget.json"
    write(budget, dict(seconds=remaining, reserved=True))
    files = [
        *sorted(Path(".").glob("*.py")),
        MANIFEST,
        PILOT_MANIFEST,
        BLIND,
        ADJUDICATION,
        *LABELS,
        Path("extended.md"),
        Path("sources.sha256"),
        Path("uv.lock"),
        Path("protocol.md"),
        Path("pyproject.toml"),
    ]
    if confirmation:
        files.extend(
            [
                Path("confirmation.md"),
                *sorted(Path("data/confirm").glob("*")),
                *prior,
                ROOT / "attempt-01/weights.json",
                ROOT / "attempt-01/freeze.json",
            ]
        )
    write(
        out / "inputs.json",
        dict(
            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            hashes={str(file): digest(file) for file in files},
            remaining=remaining,
        ),
    )
    start = perf_counter()
    status = "timeout"
    try:
        process = subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                f"import run; run.experiment(confirmation={confirmation!r})",
            ],
            timeout=remaining,
            env=dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                HF_HOME=str(Path(".cache/hf").resolve()),
                OUTPUT=str(out),
                DEADLINE=str(start + remaining - 20),
            ),
        )
        status = process.returncode
    finally:
        elapsed = perf_counter() - start
        write(out / "spent.json", dict(seconds=elapsed, cumulative=used + elapsed, status=status))
        (out / "spent.json").replace(budget)
    if status != 0:
        raise RuntimeError(f"Incomplete run ({status}) in {out}")


def experiment(*, confirmation=False):
    import platform
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import checks
    import pilot
    from data import MANIFEST, SEED, CAL_PER_TASK, TEST_PER_TASK, build, digest, windows
    from quant import make_variant

    if confirmation:
        import confirm
        import confirm_data
    out = Path(os.environ["OUTPUT"])
    deadline = float(os.environ["DEADLINE"])
    inputs = json.loads((out / "inputs.json").read_text())
    manifest = json.loads((confirm_data.DATA if confirmation else MANIFEST).read_text())
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    if manifest != (confirm_data.build if confirmation else build)(tokenizer):
        raise ValueError("Manifest or tokenizer drift")
    problems = manifest["problems"]
    debug = [p for p in problems if p["split"] == "debug"]
    cal = [p for p in problems if p["split"] == "cal"]
    if confirmation:
        debug = [confirm.debug_prompt(p, tokenizer) for p in debug]
        if len(debug) != 8 or any(
            sum(p["task"] == task for p in cal) != n for task, n in confirm_data.CAL.items()
        ):
            raise ValueError("Incomplete confirmation inputs")
    elif len(debug) != 4 or any(
        sum(p["task"] == task for p in cal) != CAL_PER_TASK for task in pilot.TASKS
    ):
        raise ValueError("Incomplete development split")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 required")
    env = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(),
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        free_total=torch.cuda.mem_get_info(),
        compile=False,
        offloaded=False,
        kv_bytes=0,
    )
    write(out / "device.json", env)
    times = {}

    def stamp(key):
        nonlocal previous
        torch.cuda.synchronize()
        now = perf_counter()
        times[key] = now - previous
        previous = now
        print(
            key, round(times[key], 2), "seconds", round(deadline - now), "seconds left", flush=True
        )

    previous = perf_counter()
    with torch.inference_mode():
        write(out / "kernels.json", checks.kernel_checks())
        stamp("kernel_checks")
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
            raise ValueError("Wrong checkpoint")
        stamp("load")
        models = {"bf16": model}
        write(out / "parity-bf16.json", checks.parity(model, debug))
        stamp("reference_parity")
        moments, masses = checks.collect(model, windows(tokenizer, manifest, "train"))
        write(out / "loop_masses.json", masses)
        stamp("moments")
        variants = [("loop", moments)] if confirmation else [("rtn", None), ("loop", moments)]
        for name, weights in variants:
            models[name] = make_variant(model, weights).eval()
            stamp("pack_" + name)
            write(out / f"parity-{name}.json", checks.parity(models[name], debug))
            stamp("parity_" + name)
        weights = checks.audit_weights(models)
        if confirmation:
            original = json.loads((ROOT / "attempt-01/weights.json").read_text())
            if any(v != original[k] for k, v in weights.items()):
                raise ValueError("Confirmation weights differ from reference")
        write(out / "weights.json", weights)
        diagnostic = checks.traces(
            models, windows(tokenizer, manifest, "validation"), out / "logits.pt"
        )
        write(out / "prefixes.json", diagnostic)
        print("fixed-prefix NLL", checks.mean_nll(diagnostic))
        stamp("weight_audit_and_diagnostics")
        # Exercise both short and long prompts before measuring any comparison.
        forced = [("fixed", 4), ("native", 2.0), ("margin", 1e9), ("scaled", 1e9)]
        probes = {task: {key: forced for key in models} for task in pilot.TASKS}
        for m in models.values():
            for p in (debug[0], debug[-1]):
                for rule, v in forced:
                    pilot.generate(m, tokenizer, p["prompt"], rule, v)
        stamp("warmup")
        overhead = pilot.measure(
            models, tokenizer, debug, probes, 3, out / "overhead.jsonl", deadline
        )
        if not all(set(r["depths"]) == {4} for r in overhead):
            raise ValueError("Controller failed forced-four")
        stamp("overhead")
        if confirmation:
            return confirm.evaluate(
                models, tokenizer, problems, out, inputs, deadline, stamp, times
            )
        grid = pilot.candidates(models, tokenizer, cal)
        stamp("grid")
        calibration = pilot.measure(
            models, tokenizer, cal, grid, 2, out / "calibration.jsonl", deadline
        )
        frozen, selection = pilot.calibrate(calibration, grid)
        write(out / "selection.json", selection)
        stamp("calibration")
        test_plans = pilot.test_policies(frozen)
        # Only calibration observations enter the time estimate.
        estimate = sum(
            TEST_PER_TASK
            * 3
            * len(set(plans))
            * max(
                r["ms"] / max(1, len(r["depths"]))
                for r in calibration
                if r["variant"] == v and r["task"] == task
            )
            * 8
            / 1000
            for task, variants in test_plans.items()
            for v, plans in variants.items()
        )
        if estimate > deadline - perf_counter():
            raise TimeoutError(f"Projected {estimate:.0f}s exceeds remaining budget")
        if any(digest(f) != expected for f, expected in inputs["hashes"].items()):
            raise ValueError("Configuration changed before freeze")
        write(
            out / "freeze.json",
            dict(
                policies=frozen,
                inputs=digest(out / "inputs.json"),
                calibration=digest(out / "calibration.jsonl"),
                weights=digest(out / "weights.json"),
                n_per_task=TEST_PER_TASK,
                repeats=3,
                seed=SEED,
                estimate_s=estimate,
            ),
        )
        test = [p for p in problems if p["split"] == "test"]
        if any(sum(p["task"] == task for p in test) != TEST_PER_TASK for task in pilot.TASKS):
            raise ValueError("Missing test problems")
        torch.cuda.synchronize()
        setup_peak = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        rows = pilot.measure(models, tokenizer, test, test_plans, 3, out / "test.jsonl", deadline)
        stamp("test")
        write(
            out / "runtime.json",
            dict(
                seconds=times,
                setup_peak=setup_peak,
                test_peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                resident=torch.cuda.memory_allocated(),
                rows=len(rows),
            ),
        )


if __name__ == "__main__":
    supervise()
