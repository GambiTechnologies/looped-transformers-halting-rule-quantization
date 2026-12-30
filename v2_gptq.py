"""GPTQ conversion helpers for the recurrent model's packed W4 layers."""

from collections import Counter
from time import perf_counter

import torch
from torch import nn
import torch.nn.functional as F

from quant import PackedLinear, codes as rtn_codes, pack as pack_codes

_GROUP = 128
_ROW_CHUNK = 256


class _GPTQPackedLinear(PackedLinear):
    """Pack precomputed GPTQ codes using the v1 packed layer layout."""

    def __init__(self, linear, quantized):
        nn.Module.__init__(self)
        if not isinstance(linear, nn.Linear):
            raise ValueError("linear must be an nn.Linear")
        if not isinstance(quantized, tuple) or len(quantized) != 2:
            raise ValueError("quantized must contain codes and metadata")
        q, metadata = quantized
        n, k = linear.weight.shape
        if n <= 0 or k <= 0 or k % _GROUP:
            raise ValueError("linear weight must have positive dimensions and K divisible by 128")
        if not isinstance(q, torch.Tensor) or q.shape != (n, k) or q.dtype != torch.uint8:
            raise ValueError("codes must be a uint8 tensor matching the linear weight")
        if q.device.type != "cuda":
            raise ValueError("packing requires a CUDA tensor")
        if not isinstance(metadata, torch.Tensor) or metadata.shape != (k // _GROUP, n, 2):
            raise ValueError("metadata must have shape [K/128, N, 2]")
        if metadata.device != q.device or metadata.dtype != torch.bfloat16:
            raise ValueError("metadata must be BF16 on the codes device")
        if torch.any(q > 15):
            raise ValueError("codes must be in the range 0..15")

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        packed = [pack_codes(q[start : start + _ROW_CHUNK]) for start in range(0, n, _ROW_CHUNK)]
        self.register_buffer("weight", torch.cat(packed, dim=0))
        self.register_buffer("scales_and_zeros", metadata.contiguous())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach())


def _parameters(w):
    lo = torch.minimum(w.amin(dim=-1), torch.zeros_like(w[..., 0]))
    hi = torch.maximum(w.amax(dim=-1), torch.zeros_like(w[..., 0]))
    both_zero = (lo == 0) & (hi == 0)
    lo = torch.where(both_zero, -torch.ones_like(lo), lo)
    hi = torch.where(both_zero, torch.ones_like(hi), hi)
    scale = (hi - lo) / 15.0
    zero = torch.round(-lo / scale).clamp(0, 15)
    zero = torch.where(both_zero, torch.full_like(zero, 8), zero)
    return scale, zero


def gptq_codes(weight, gram):
    """Return asymmetric GPTQ uint4 codes and BF16 [groups, rows, 2] metadata."""
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("weight must be a 2D tensor")
    n, k = weight.shape
    if n <= 0 or k <= 0 or k % _GROUP:
        raise ValueError("weight K must be a positive multiple of 128")
    if not isinstance(gram, torch.Tensor) or gram.shape != (k, k):
        raise ValueError("gram must have shape [K, K]")
    if gram.device != weight.device:
        raise ValueError("weight and gram must be on the same device")
    if not weight.is_floating_point() or gram.dtype != torch.float32:
        raise ValueError("weight must be floating point and gram must be FP32")
    if not bool(torch.isfinite(weight).all()) or not bool(torch.isfinite(gram).all()):
        raise ValueError("weight and gram must contain only finite values")

    w = weight.detach().to(torch.float32).clone()
    h = gram.detach().to(torch.float32).clone()
    h = (h + h.T) * 0.5
    dead = torch.diag(h) == 0
    h.diagonal().copy_(torch.where(dead, torch.ones_like(h.diagonal()), h.diagonal()))
    w[:, dead] = 0
    damp = 0.01 * h.diagonal().mean()
    h.diagonal().add_(damp)
    try:
        chol = torch.linalg.cholesky(h)
        hinv = torch.cholesky_inverse(chol)
        upper = torch.linalg.cholesky(hinv, upper=True)
    except RuntimeError as exc:
        raise ValueError("gram must yield a positive definite damped inverse") from exc

    q = torch.empty((n, k), dtype=torch.uint8, device=weight.device)
    metadata = []
    for start in range(0, k, _GROUP):
        stop = start + _GROUP
        block = w[:, start:stop].clone()
        scale, zero = _parameters(block)
        metadata.append(torch.stack((scale, (8.0 - zero) * scale), dim=-1).to(torch.bfloat16))
        factor = upper[start:stop, start:stop]
        trailing = upper[start:stop, stop:]
        errors = torch.empty((n, _GROUP), dtype=torch.float32, device=weight.device)
        for col in range(_GROUP):
            values = block[:, col]
            codes_col = torch.round(values / scale) + zero
            codes_col = codes_col.clamp(0, 15)
            q[:, start + col] = codes_col.to(torch.uint8)
            recon = scale * (codes_col - zero)
            err = (values - recon) / factor[col, col]
            errors[:, col] = err
            if col + 1 < _GROUP:
                block[:, col + 1 :].sub_(err[:, None] * factor[col, col + 1 :][None, :])
        if trailing.shape[1]:
            w[:, stop:].addmm_(errors, trailing, alpha=-1.0)
    metadata = torch.stack(metadata, dim=0)
    if not bool(torch.isfinite(metadata).all()):
        raise ValueError("GPTQ produced non-finite output")
    return q, metadata.contiguous()


def _validate_samples(samples):
    if not isinstance(samples, list) or len(samples) != 8:
        raise ValueError("samples must be a list of eight 128-token lists")
    for sample in samples:
        if not isinstance(sample, (list, tuple)) or len(sample) != 128:
            raise ValueError("each sample must contain exactly 128 tokens")


def _projections(model):
    return [
        (name, module)
        for name, module in model.named_modules()
        if name.startswith("model.layers.") and isinstance(module, nn.Linear)
    ]


def quantize(model, variant, samples):
    """Mutate a CUDA BF16 model into packed W4 form and report conversion checks."""
    if variant not in ("loop", "rtn", "gptq"):
        raise ValueError("variant must be 'loop', 'rtn', or 'gptq'")
    _validate_samples(samples)
    projections = _projections(model)
    if not projections:
        raise ValueError("model has no physical linear projections")
    if any(
        p.weight.device.type != "cuda" or p.weight.dtype != torch.bfloat16 for _, p in projections
    ):
        raise ValueError("model projections must be CUDA BF16")

    captured = {name: [] for name, _ in projections}
    loop_moments = (
        {
            name: torch.zeros((4, module.in_features), device="cuda", dtype=torch.float32)
            for name, module in projections
        }
        if variant == "loop"
        else {}
    )
    counts = Counter()
    handles = []
    for name, module in projections:

        def capture(mod, args, key=name):
            x = args[0].detach().reshape(-1, mod.in_features)
            if variant == "loop":
                slot = counts[key] % 4
                loop_moments[key][slot].add_(x.float().square().sum(0))
            captured[key].append(x.to(device="cpu", dtype=torch.bfloat16, copy=True))
            counts[key] += 1

        handles.append(module.register_forward_pre_hook(capture))
    try:
        from engine import predict

        with torch.inference_mode():
            for tokens in samples:
                ids = torch.tensor([tokens], device="cuda", dtype=torch.long)
                predict(model, ids, "fixed", 4)
    finally:
        for handle in handles:
            handle.remove()
    for name, module in projections:
        visits = captured[name]
        if counts[name] != 32 or len(visits) != 32:
            raise ValueError(f"{name}: expected 32 calibration visits")
        if any(x.shape != (128, module.in_features) for x in visits):
            raise ValueError(f"{name}: calibration activation shape mismatch")

    if variant == "loop":
        loop_moments = {name: sums.mean(0) / 1024.0 for name, sums in loop_moments.items()}

    model.cpu()
    model.eval()
    start_all = perf_counter()
    first_layer_s = None
    max_relative = 0.0
    max_error = 0.0
    checked = 0
    layer_projection_count = sum(name.startswith("model.layers.0.") for name, _ in projections)
    first_layer_done = 0
    for name, linear in projections:
        linear.cuda()
        weight = linear.weight.detach().to(torch.float32)
        timing_layer = name.startswith("model.layers.0.")
        if timing_layer:
            torch.cuda.synchronize()
        before = perf_counter()
        if variant == "gptq":
            gram = torch.zeros(
                (linear.in_features, linear.in_features), device="cuda", dtype=torch.float32
            )
            for x in captured[name]:
                xb = x.to(device="cuda", dtype=torch.float32)
                gram.addmm_(xb.T, xb)
            q, meta = gptq_codes(weight, gram)
        else:
            moment = loop_moments[name].to("cuda") if variant == "loop" else None
            q, meta = rtn_codes(weight, moment)
        packed_linear = _GPTQPackedLinear(linear, quantized=(q, meta))
        if timing_layer:
            torch.cuda.synchronize()
        elapsed = perf_counter() - before
        if timing_layer:
            first_layer_s = elapsed if first_layer_s is None else first_layer_s + elapsed
            first_layer_done += 1
            if first_layer_done == layer_projection_count:
                estimate = first_layer_s / layer_projection_count * len(projections)
                if variant == "gptq":
                    print(
                        f"GPTQ first physical layer: {first_layer_s:.2f}s; projected checkpoint: {estimate:.1f}s",
                        flush=True,
                    )
                if variant == "gptq" and estimate > 1200:
                    raise TimeoutError(f"projected conversion time {estimate:.1f}s exceeds 1200s")

        packed_linear = packed_linear.to("cuda")
        with torch.inference_mode():
            xb = torch.cat(captured[name], dim=0).to("cuda")
            actual = packed_linear(xb).float().view(32, 128, linear.out_features)
            scales, offsets = meta.float().transpose(0, 1).unbind(-1)
            dense_weight = (q.float().view(linear.out_features, -1, _GROUP) - 8) * scales[
                ..., None
            ] + offsets[..., None]
            dense_weight = dense_weight.reshape(linear.out_features, linear.in_features).to(
                torch.bfloat16
            )
            ref = (
                F.linear(xb, dense_weight, packed_linear.bias)
                .float()
                .view(32, 128, linear.out_features)
            )
            delta = actual - ref
            numer = delta.double().square().sum(dim=(1, 2)).sqrt()
            denom = (
                ref.double()
                .square()
                .sum(dim=(1, 2))
                .sqrt()
                .clamp_min(torch.finfo(torch.float64).tiny)
            )
            relative = numer / denom
            rel = float(relative.max().cpu())
            absmax = float(delta.abs().max().cpu())
            if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(ref).all()):
                raise ValueError(f"{name}: packed output contains non-finite values")
            checked += 32
        if not (rel < 0.02 or rel == 0.0):
            raise ValueError(f"{name}: packed output relative L2 {rel:.6g} >= 0.02")
        max_relative = max(max_relative, rel)
        max_error = max(max_error, absmax)
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        setattr(parent, child_name, packed_linear)
        linear.to("cpu")
        del weight, q, meta, packed_linear
        del xb, actual, scales, offsets, dense_weight, ref, delta, numer, denom, relative
        del captured[name]
        if variant == "loop":
            del loop_moments[name], moment
        if variant == "gptq":
            del gram

    model.cuda()
    return {
        "variant": variant,
        "projections": len(projections),
        "activation_visits": sum(counts.values()),
        "oracle_count": checked,
        "oracle_max_error": max_error,
        "oracle_max_relative_l2": max_relative,
        "first_layer_s": first_layer_s,
        "conversion_s": perf_counter() - start_all,
    }
