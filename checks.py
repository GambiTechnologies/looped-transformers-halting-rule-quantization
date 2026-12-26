"""Untimed diagnostics and validation gates."""

from collections import Counter
from hashlib import sha256
from statistics import mean

import torch

from engine import predict
from quant import codes, pack


def kernel_checks():
    reports = []
    # Every (input, output) geometry used in the shared decoder.
    for k, n in [(2048, 2048), (2048, 5632), (5632, 2048)]:
        w = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
        q, meta = codes(w)
        packed = pack(q)
        if packed.dtype != torch.int32 or packed.shape != (n // 8, k // 128, 32, 4):
            raise ValueError("Unexpected packed format")
        scale, offset = meta.float().transpose(0, 1).unbind(-1)
        dense = (q.float().view(n, -1, 128) - 8) * scale[..., None] + offset[..., None]
        dense = dense.reshape(n, k).bfloat16()
        x = torch.randn(32, k, device="cuda", dtype=torch.bfloat16)
        x[:8].zero_()
        x[range(8), [0, 1, 14, 15, 127, 128, k - 2, k - 1]] = 1
        y = torch._weight_int4pack_mm(x, packed, 128, meta).float()
        ref = torch.nn.functional.linear(x, dense).float()
        err = y - ref
        hot = err[:8].abs().max().item()
        rel = (err[8:].norm() / ref[8:].norm()).item()
        if not (rel < 0.02 and hot <= 0.001):
            raise ValueError(f"INT4 oracle failed {k=} {n=} {hot=} {rel=}")
        reports.append(dict(k=k, n=n, max_basis_error=hot, relative_l2=rel))
    return reports


def parity(model, prompts):
    # Check explicit fixed indices, the actual native decision and every generated prefix.
    report = []
    for p in prompts:
        ids = torch.tensor([p["ids"]], device="cuda")
        sequence = []
        worst = 0
        counts = Counter()
        for t in range(3):
            for rule, value in (
                [("fixed", 1), ("fixed", 2), ("fixed", 3), ("native", 0.5)] if t == 0 else []
            ) + [("fixed", 4)]:
                kwargs = (
                    {"exit_at_step": value - 1} if rule == "fixed" else {"exit_threshold": value}
                )
                ref = model(
                    input_ids=ids,
                    use_cache=False,
                    logits_to_keep=1,
                    return_dict=True,
                    output_attentions=False,
                    output_hidden_states=False,
                    **kwargs,
                ).logits[0, 0]

                def count(module, args, output):
                    counts["calls"] += 1

                handles = [layer.register_forward_hook(count) for layer in model.model.layers]
                counts["calls"] = 0
                try:
                    logits, d = predict(model, ids, rule, value)
                finally:
                    for h in handles:
                        h.remove()
                if counts["calls"] != 24 * d or (rule == "fixed" and d != value):
                    raise ValueError("Loop count differs from actual calls")
                counts[f"{rule}_{d}"] += 1
                error = (logits.float() - ref.float()).abs().max().item()
                if not error <= 0.001 or logits.argmax().item() != ref.argmax().item():
                    raise ValueError(f"Reference mismatch {rule=} {value=} {error=}")
                worst = max(error, worst)
            idx = ref.argmax().item()
            sequence.append(idx)
            if idx == model.config.eos_token_id:
                break
            ids = torch.cat([ids, ref.argmax().reshape(1, 1)], 1)
        counts.pop("calls")
        report.append(
            {"id": p["id"], "max_error": worst, "checked": dict(counts), "greedy": sequence}
        )
    return report


def collect(model, samples):
    """One FP32 channel vector per physical projection and recurrence."""
    moments, counts = {}, Counter()

    def hook(name):
        def capture(module, args):
            slot = counts[name] % 4
            x = args[0].reshape(-1, module.in_features).float()
            moments[name][slot].add_(x.square().sum(0))
            counts[name] += 1

        return capture

    handles = []
    for name, module in model.named_modules():
        if name.startswith("model.layers.") and isinstance(module, torch.nn.Linear):
            moments[name] = torch.zeros(4, module.in_features, device="cuda")
            handles.append(module.register_forward_pre_hook(hook(name)))
    try:
        for tokens in samples:
            predict(model, torch.tensor([tokens], device="cuda"), "fixed", 4)
    finally:
        for h in handles:
            h.remove()
    if len(counts) != 168 or set(counts.values()) != {32}:
        raise ValueError("Calibration coverage")
    masses = {name: v.sum(1).tolist() for name, v in moments.items()}
    if not all(0 < x < float("inf") for values in masses.values() for x in values):
        raise ValueError("Invalid activation moment")
    return {k: v.mean(0) / 1024 for k, v in moments.items()}, masses


def audit_weights(models):
    result = {}
    for key, model in models.items():
        h = sha256()
        packed, nbytes = 0, 0
        for name, tensor in model.state_dict().items():
            if not tensor.is_cuda:
                raise ValueError(f"Nonresident {name}")
            nbytes += tensor.nbytes
            if (
                name.startswith("model.layers.")
                and tensor.dtype == torch.int32
                and tensor.ndim == 4
            ):
                packed += 1
                h.update(name.encode())
                h.update(tensor.cpu().numpy().tobytes())
            elif key != "bf16" and tensor.ndim == 3 and tensor.shape[-1] == 2:
                h.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        if packed != (0 if key == "bf16" else 168):
            raise ValueError(f"Packed module count {packed}")
        result[key] = dict(
            bytes=nbytes, packed=packed, packed_hash=h.hexdigest() if packed else None
        )
    return result


def traces(models, samples, path):
    # Save full distributions locally. The durable JSON has the actual signals and target losses.
    rows, logits = [], {}
    for i, tokens in enumerate(samples):
        for variant, model in models.items():
            trace = []
            predict(model, torch.tensor([tokens[:-1]], device="cuda"), "fixed", 4, trace=trace)
            if len(trace) != 4:
                raise ValueError("Incomplete trajectory")
            for d, step in enumerate(trace, 1):
                scores = step.pop("logits").float()
                key = f"{i}-{variant}-{d}"
                logits[key] = scores.cpu()
                rows.append(
                    dict(
                        prefix=i,
                        variant=variant,
                        depth=d,
                        top=scores.argmax().item(),
                        target=tokens[-1],
                        nll=-scores.log_softmax(0)[tokens[-1]].item(),
                        **step,
                    )
                )
    torch.save(logits, path)
    return rows


def mean_nll(rows):
    return {
        key: mean(r["nll"] for r in rows if r["variant"] == key and r["depth"] == 4)
        for key in sorted({r["variant"] for r in rows})
    }
