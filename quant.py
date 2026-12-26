"""Groupwise W4 quantization and packed CUDA linear layers."""

import copy

import torch
from torch import nn

_GROUP = 128
_ROW_CHUNK = 256


def codes(weight, moment=None):
    """Quantize [N, K] into uint4 codes and BF16 kernel scale/offset pairs."""
    if weight.ndim != 2 or weight.shape[1] % _GROUP:
        raise ValueError("weight must be [N, K] with K divisible by 128")
    n, k = weight.shape
    if moment is not None and (moment.ndim != 1 or moment.numel() != k):
        raise ValueError("moment must have shape [K]")
    w = weight.float().reshape(n, -1, _GROUP)
    low, high = w.amin(-1), w.amax(-1)
    center, half = (low + high) * 0.5, (high - low) * 0.5
    weights = (
        None
        if moment is None
        else moment.to(device=w.device, dtype=torch.float32).reshape(1, -1, _GROUP)
    )
    best_error = None
    for factor in (1.0,) if moment is None else (1.0, 0.95, 0.90):
        lo, hi = center - half * factor, center + half * factor
        scale = ((hi - lo) / 15).to(torch.bfloat16)
        # A nonzero scale also handles constant groups without division by zero.
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        offset = (lo + 8 * scale.float()).to(torch.bfloat16)
        q = torch.round(
            (w - offset.float().unsqueeze(-1)) / scale.float().unsqueeze(-1) + 8
        ).clamp_(0, 15)
        recon = (q - 8) * scale.float().unsqueeze(-1) + offset.float().unsqueeze(-1)
        error = (w - recon).square()
        if weights is not None:
            error = error * weights
        error = error.sum(-1)
        if best_error is None:
            best_error, best_q, best_scale, best_offset = error, q, scale, offset
        else:
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            best_q = torch.where(better.unsqueeze(-1), q, best_q)
            best_scale = torch.where(better, scale, best_scale)
            best_offset = torch.where(better, offset, best_offset)
    meta = torch.stack((best_scale, best_offset), dim=-1).transpose(0, 1).contiguous()
    return best_q.to(torch.uint8).reshape(n, k), meta


def pack(q):
    """Pack even-index codes in the high nibble for the CUDA int4 kernel."""
    if q.ndim != 2 or q.dtype != torch.uint8 or q.shape[1] % 2:
        raise ValueError("q must be a uint8 [N, K] tensor with even K")
    if q.device.type != "cuda":
        raise ValueError("packing requires a CUDA tensor")
    if torch.any(q > 15):
        raise ValueError("codes must be in the range 0..15")
    pairs = (q[:, 0::2] << 4) | q[:, 1::2]
    return torch.ops.aten._convert_weight_to_int4pack(pairs.contiguous(), 8)


class PackedLinear(nn.Module):
    def __init__(self, linear, moment=None):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        packed, metadata = [], []
        with torch.no_grad():
            for start in range(0, self.out_features, _ROW_CHUNK):
                q, meta = codes(linear.weight[start : start + _ROW_CHUNK], moment)
                packed.append(pack(q))
                metadata.append(meta)
        self.register_buffer("weight", torch.cat(packed, dim=0))
        self.register_buffer("scales_and_zeros", torch.cat(metadata, dim=1).contiguous())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach())

    def forward(self, x):
        shape = x.shape[:-1]
        flat = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        out = torch.ops.aten._weight_int4pack_mm(flat, self.weight, _GROUP, self.scales_and_zeros)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*shape, self.out_features)


def make_variant(model, moments=None):
    """Clone module structure and replace layer linear projections with W4 layers."""

    def clone(module, name, in_layers=False):
        if in_layers and isinstance(module, nn.Linear):
            moment = None if moments is None else moments[name]
            return PackedLinear(module, moment)
        if not in_layers and name not in ("", "model", "model.layers"):
            return module
        result = copy.copy(module)
        result._parameters = module._parameters.copy()
        result._buffers = module._buffers.copy()
        result._modules = module._modules.copy()
        for child_name, child in module._modules.items():
            if child is not None:
                full_name = f"{name}.{child_name}" if name else child_name
                result._modules[child_name] = clone(
                    child, full_name, in_layers or full_name == "model.layers"
                )
        return result

    return clone(model, "")
