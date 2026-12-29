"""One isolated BF16 arm. Launch as a fresh process before importing CUDA."""

import argparse
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

from data import SEED
from domains import ARMS, CODE_LIMIT, LIMIT, MODELS, encode, panel, windows
from domain_report import OUT, fingerprint, schedule, output_hash
from residency import MANIFEST, model_dir, verify_model, gpu_state
from run import write


def load(root, arm):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    key = "ouro" if arm.startswith("ouro") else arm
    if key not in MODELS:
        raise ValueError("Unknown checkpoint")
    spec = json.loads(MANIFEST.read_bytes())["models"][key]
    path = model_dir(root, key)
    verify_model(path, spec)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one BF16 GPU")
    start = perf_counter()
    opts = dict(local_files_only=True, trust_remote_code=key == "ouro")
    tok = AutoTokenizer.from_pretrained(path, **opts)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            use_safetensors=True,
            **opts,
        )
        .eval()
        .cuda()
    )
    torch.cuda.synchronize()
    if (
        any(not p.is_cuda or p.dtype != torch.bfloat16 for p in model.parameters())
        or any(not b.is_cuda for b in model.buffers())
        or model.config._attn_implementation != "eager"
    ):
        raise ValueError("Model placement or precision changed")
    info = dict(
        arm=arm,
        model=key,
        revision=spec["revision"],
        load_s=perf_counter() - start,
        parameters=sum(p.numel() for p in model.parameters()),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        deterministic=torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled(),
        cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],
    )
    return model, tok, info


def check_depth(model, tok, depth):
    """Compare actual truncated recurrence against the same pinned full-model readout."""
    import torch

    m = model.model
    if m.total_ut_steps != 4 or len(m.layers) != 24:
        raise ValueError("Ouro architecture changed")
    args = dict(use_cache=False, exit_at_step=depth - 1)
    checks = []
    for prompt, n in [
        ("A rectangle has sides 5 and 6. Its area is", 1),
        ("A short test of candidate scoring across multiple tokens.", 4),
    ]:
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        m.total_ut_steps = 4
        ref = model(ids, logits_to_keep=n, **args).logits
        m.total_ut_steps = depth
        executed = []
        hooks = [
            layer.register_forward_hook(lambda layer, inputs, out: executed.append(layer))
            for layer in m.layers
        ]
        try:
            got = model(ids, logits_to_keep=n, **args).logits
        finally:
            for hook in hooks:
                hook.remove()
        error = (ref.float() - got.float()).abs().max().item()
        if (
            executed != list(m.layers) * depth
            or not error <= 0.001
            or not torch.equal(ref.argmax(-1), got.argmax(-1))
        ):
            raise ValueError("Wrong depth or readout")
        checks.append(dict(positions=n, calls=len(executed), max_error=error))
    return checks


def infer(model, tok, task, q, opts):
    """Score one question, or one full document with bounded context."""
    import torch

    ids, choices = encode(tok, task, q)
    calls = positions = 0

    def logits(seq, n):
        nonlocal calls, positions
        if not 1 <= n <= len(seq) <= LIMIT:
            raise ValueError("Context or projection outside protocol")
        result = model(
            torch.tensor([seq], device="cuda"), use_cache=False, logits_to_keep=n, **opts
        )
        if result.past_key_values is not None or result.logits.shape[:2] != (1, n):
            raise ValueError("Unexpected cache or projection")
        calls += 1
        positions += len(seq)
        return result.logits[0].float()

    def logprob(context, target):
        scores = logits(context + target[:-1], len(target))
        expected = torch.tensor(target, device="cuda")
        lp = -torch.nn.functional.cross_entropy(scores, expected, reduction="sum").item()
        if not math.isfinite(lp):
            raise ValueError("Nonfinite log probability")
        return lp

    if task == "text":
        first = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        if first is None or tok.decode(ids, clean_up_tokenization_spaces=False) != q["prompt"]:
            raise ValueError("Text encoding isn't reversible")
        bits = 0.0
        for past, target in windows(ids):
            bits -= logprob(past or [first], target) / math.log(2)
        return dict(outcome=bits, tokens=len(ids), calls=calls, positions=positions)
    if task == "code":
        eos = model.generation_config.eos_token_id
        stop_ids = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
        output = []
        line = ""
        stop = "limit"
        for _ in range(CODE_LIMIT):
            scores = logits(ids + output, 1)
            if not torch.isfinite(scores).all().item():
                raise ValueError("Nonfinite code logits")
            token = scores.argmax().item()
            output.append(token)
            if token in stop_ids:
                stop = "eos"
                break
            line, sep, _ = tok.decode(output, clean_up_tokenization_spaces=False).partition("\n")
            if sep:
                stop = "newline"
                break
        return dict(
            outcome=output_hash(line),
            tokens=len(output),
            calls=calls,
            positions=positions,
            stop=stop,
            output=output,
        )
    # A single vocabulary projection suffices for single-token candidates.
    if all(len(c) == 1 for c in choices):
        scores = logits(ids, 1)[0].log_softmax(-1)
        values = scores[[c[0] for c in choices]].tolist()
    else:
        values = [logprob(ids, c) for c in choices]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Invalid choice scores")
    if task == "commonsense":
        values = [v / len(c) for v, c in zip(values, q["choices"], strict=True)]
    return dict(
        outcome=max(range(len(values)), key=values.__getitem__),
        tokens=len(ids),
        calls=calls,
        positions=positions,
        scores=values,
    )


def run(root, arm, split):
    folder = OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{arm}.json"
    if output.exists():
        raise FileExistsError(output)
    fingerprints = fingerprint(split)
    counts = None
    if split == "test":
        from domain_report import verify_admission

        counts = verify_admission(root)
    questions = panel(root, split, counts)
    if not questions:
        raise ValueError("No admitted tasks")
    model, tok, info = load(root, arm)
    import torch

    opts = {}
    with torch.inference_mode():
        if info["model"] == "ouro":
            depth = int(arm[-1])
            info["checks"] = check_depth(model, tok, depth)
            opts["exit_at_step"] = depth - 1
        torch.cuda.empty_cache()
        warm = dict(
            prompt="Question: A box has 17 rows of 4 pencils. How many pencils?\nAnswer:",
            choices=["68", "36", "78", "45"],
        )
        for _ in range(2):
            infer(model, tok, "math", warm, opts)
        torch.cuda.synchronize()
        info.update(
            inputs=fingerprints,
            resident=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            states=[gpu_state()],
            tasks={},
        )
        task_order = list(questions)
        random.Random(SEED + ARMS.index(arm)).shuffle(task_order)
        for task in task_order:
            torch.cuda.reset_peak_memory_stats()
            record = dict(passes=[])
            for sequence in schedule(questions[task]):
                measurements = []
                for i in sequence:
                    torch.cuda.synchronize()
                    start = perf_counter()
                    observation = infer(model, tok, task, questions[task][i], opts)
                    torch.cuda.synchronize()
                    elapsed = perf_counter() - start
                    measurements.append(dict(id=i, ms=elapsed * 1000, **observation))
                record["passes"].append(measurements)
            record.update(
                peak=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            )
            info["states"].append(gpu_state())
            info["tasks"][task] = record
            print(arm, task, len(questions[task]), "complete", flush=True)
    if fingerprint(split) != fingerprints:
        raise ValueError("Study changed during measurement")
    write(output, info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("split", choices=["dev", "test"])
    a = cli.parse_args()
    run(a.root, a.arm, a.split)
