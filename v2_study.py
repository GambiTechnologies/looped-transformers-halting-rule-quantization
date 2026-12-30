"""V2 one-GPU feasibility runner. The host supervisor owns the wall-clock cap."""

from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import platform
from random import Random
import sys
from time import monotonic

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import arc2_checks
import arc_policy
import arc_study
import checks
import data
from arc2_budget import read
from run import write

DEBUG = Path(".cache/arc2/debug.jsonl")
DEBUG_SHA256 = "8e5d8b3983c185163f72c04b4ef6caa3c15b6d00f1d0f15af4fc5cf0c53e7b0b"
SOURCE_LIST = Path("v2.sha256")
VARIANTS = ("bf16", "rtn", "loop", "gptq")
NATIVE = [2.0, 0.0008544921875, 0.0020599365234375]


def check_layout(model, layers):
    """Validate the model shape before any activation collection or packing."""
    if type(layers) is not int or layers not in (24, 48):
        raise ValueError("layers must be 24 or 48")
    if getattr(getattr(model, "config", None), "total_ut_steps", None) != 4:
        raise ValueError("config.total_ut_steps must be 4")
    blocks = getattr(getattr(model, "model", None), "layers", None)
    if blocks is None or len(blocks) != layers:
        raise ValueError("Unexpected layer count")
    for i, block in enumerate(blocks):
        if sum(isinstance(m, torch.nn.Linear) for m in block.modules()) != 7:
            raise ValueError(f"Layer {i} must contain exactly seven Linear modules")
    return model


def debug_rows(path=DEBUG):
    path = Path(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DEBUG_SHA256:
        raise ValueError("ARC2 debug source digest mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 12 or any(not isinstance(r, dict) for r in rows):
        raise ValueError("Expected twelve ARC2 debug rows")
    result = [{"id": row["id"], "prompt": row["prompt"]} for row in rows]
    if len({row["id"] for row in result}) != 12 or any(not row["prompt"] for row in result):
        raise ValueError("Invalid ARC2 debug rows")
    return result


def verify_v2_sources():
    for line in SOURCE_LIST.read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        if data.digest(filename) != expected:
            raise ValueError(f"V2 source mismatch: {filename}")


def _samples(tok):
    manifest = json.loads(data.MANIFEST.read_text())
    samples = [list(row)[:128] for row in data.windows(tok, manifest, "train")]
    samples = [row for row in samples if len(row) == 128][:8]
    if len(samples) != 8:
        raise ValueError("Expected eight 128-token WikiText calibration samples")
    return samples


def _audit_v2_weights(model, variant, layers):
    """Audit the 48-layer state with the frozen v1 hash format."""
    h = hashlib.sha256()
    packed, nbytes = 0, 0
    for name, tensor in model.state_dict().items():
        if not tensor.is_cuda:
            raise ValueError(f"Nonresident {name}")
        nbytes += tensor.nbytes
        if name.startswith("model.layers.") and tensor.dtype == torch.int32 and tensor.ndim == 4:
            packed += 1
            h.update(name.encode())
            h.update(tensor.cpu().numpy().tobytes())
        elif variant != "bf16" and tensor.ndim == 3 and tensor.shape[-1] == 2:
            h.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    expected = 0 if variant == "bf16" else 7 * layers
    if packed != expected:
        raise ValueError(f"Packed module count {packed}")
    return dict(bytes=nbytes, packed=packed, packed_hash=h.hexdigest() if packed else None)


def _parity_v2(model, prompts):
    """Compare fixed depths 1–4 against HF logits on every debug prefix."""
    from engine import predict

    report = []
    for prompt in prompts:
        ids = torch.tensor([prompt["ids"]], device="cuda")
        sequence = []
        worst = 0.0
        counts = Counter()
        for _ in range(3):
            ref = None
            for depth in range(1, 5):
                ref = model(
                    input_ids=ids,
                    use_cache=False,
                    logits_to_keep=1,
                    return_dict=True,
                    output_attentions=False,
                    output_hidden_states=False,
                    exit_at_step=depth - 1,
                ).logits[0, 0]

                def count(module, args, output):
                    calls["n"] += 1

                calls = {"n": 0}
                handles = [layer.register_forward_hook(count) for layer in model.model.layers]
                try:
                    logits, actual_depth = predict(model, ids, "fixed", depth)
                finally:
                    for handle in handles:
                        handle.remove()
                if calls["n"] != 48 * depth or actual_depth != depth:
                    raise ValueError("Loop count differs from actual calls")
                counts[f"fixed_{depth}"] += 1
                error = (logits.float() - ref.float()).abs().max().item()
                if not error <= 0.001 or logits.argmax().item() != ref.argmax().item():
                    raise ValueError(f"Reference mismatch {depth=} {error=}")
                worst = max(error, worst)
            idx = ref.argmax().item()
            sequence.append(idx)
            if idx == model.config.eos_token_id:
                break
            ids = torch.cat([ids, ref.argmax().reshape(1, 1)], 1)
        report.append(
            {"id": prompt["id"], "max_error": worst, "checked": dict(counts), "greedy": sequence}
        )
    return report


def _run_arm(out, source, layers, variant, tok, problems, tokens, samples, archived):
    print(f"Starting {layers}-layer {variant} arm", flush=True)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    model = (
        AutoModelForCausalLM.from_pretrained(
            source,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="eager",
            use_safetensors=True,
        )
        .eval()
        .to("cuda")
    )
    check_layout(model, layers)
    torch.cuda.synchronize()
    loaded = monotonic()
    conversion = {}
    if variant != "bf16":
        from v2_gptq import quantize

        conversion = quantize(model, variant, samples)
        if not isinstance(conversion, dict):
            raise ValueError("Quantizer stats must be JSON-compatible mapping")
    torch.cuda.synchronize()
    converted = monotonic()
    load_conversion_peak_allocated = torch.cuda.max_memory_allocated()
    load_conversion_peak_reserved = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    key = f"{layers}-{variant}"
    arm_dir = out / key
    arm_dir.mkdir()
    if layers == 24:
        weights = checks.audit_weights({variant: model})[variant]
    else:
        weights = _audit_v2_weights(model, variant, layers)
    if layers == 24 and variant in ("bf16", "loop", "rtn") and weights != archived[variant]:
        raise ValueError(f"Archived 24-layer {variant} weight identity mismatch")
    write(arm_dir / "weights.json", weights)

    prompts = [dict(p, ids=tok.encode(p["prompt"], add_special_tokens=False)) for p in problems]
    parity = checks.parity(model, prompts) if layers == 24 else _parity_v2(model, prompts)
    write(arm_dir / "parity.json", parity)
    early = arc2_checks.early_checks(
        {variant: model}, torch.tensor([prompts[0]["ids"]], device="cuda")
    )
    write(arm_dir / "early.json", early)

    # Replay the frozen native source and fixed-depth plans for every debug row.
    plans = {
        "fixed3": [variant, "fixed", 3],
        "fixed4": [variant, "fixed", 4],
        "native": [variant, "native", NATIVE],
    }
    trace_started = monotonic()
    traces = {}
    for problem in problems:
        traces[problem["id"]] = arc_study.trace(model, tok, tokens, problem, variant)
    torch.cuda.synchronize()
    trace_s = monotonic() - trace_started
    warmup_started = monotonic()
    for problem in problems:
        for label, plan in plans.items():
            obs, _ = arc_study.request({variant: model}, tok, tokens, problem, plan)
            if obs != arc_policy.replay(traces[problem["id"]], plan):
                raise ValueError(f"Trace/live mismatch for {problem['id']} {label}")
    torch.cuda.synchronize()
    warmup_s = monotonic() - warmup_started

    # Time three seeded interleaved repetitions after the replay checks warmed each policy.
    rng = Random(f"v2-{layers}")
    timings = []
    for repeat in range(3):
        order = [(p, name) for p in problems for name in plans]
        rng.shuffle(order)
        for problem, name in order:
            plan = plans[name]
            obs, ms = arc_study.request({variant: model}, tok, tokens, problem, plan)
            if obs != arc_policy.replay(traces[problem["id"]], plan):
                raise ValueError(f"Timed replay mismatch for {problem['id']} {name}")
            timings.append(
                dict(
                    repeat=repeat,
                    id=problem["id"],
                    arm=name,
                    depth=obs[0],
                    choice=obs[1],
                    top=obs[2],
                    ms=ms,
                )
            )
    write(arm_dir / "trace.json", traces)
    write(arm_dir / "timings.json", timings)
    info = dict(
        layers=layers,
        variant=variant,
        source=source,
        setup_s=converted - started,
        load_s=loaded - started,
        conversion_s=converted - loaded,
        warmup_s=warmup_s,
        synchronized_trace_s=trace_s,
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        steady_peak_allocated=torch.cuda.max_memory_allocated(),
        steady_peak_reserved=torch.cuda.max_memory_reserved(),
        load_conversion_peak_allocated=load_conversion_peak_allocated,
        load_conversion_peak_reserved=load_conversion_peak_reserved,
        conversion=conversion,
    )
    write(arm_dir / "runtime.json", info)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Finished {layers}-layer {variant} arm", flush=True)


@torch.inference_mode()
def main(outdir):
    out = Path(outdir)
    if not out.is_dir() or any(out.iterdir()):
        raise ValueError("OUTDIR must be an existing empty directory")
    data.verify_sources()
    verify_v2_sources()
    problems = debug_rows()
    torch.manual_seed(data.SEED)
    old_num_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
        samples = _samples(tok)
        tokens = torch.tensor(read(Path("data/arc2_audit.json"))["choice_ids"], device="cuda")
        write(out / "kernels.json", checks.kernel_checks())
        archived = read(Path("results/transfer/diagnostic/runtime.json"))["weights"]
        if not {"bf16", "loop", "rtn"}.issubset(archived):
            raise ValueError("Archived 24-layer weight identities are incomplete")
        for layers, source in ((24, ".cache/ouro"), (48, ".cache/ouro26")):
            for variant in VARIANTS:
                _run_arm(out, source, layers, variant, tok, problems, tokens, samples, archived)
    finally:
        torch.set_num_threads(old_num_threads)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python v2_study.py OUTDIR")
    main(sys.argv[1])
