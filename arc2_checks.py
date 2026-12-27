"""Numerical checks on real Ouro activations and native threshold equality."""

import torch

import checks
from data import MANIFEST, windows
from engine import predict
from quant import codes, pack, PackedLinear
from arc2_budget import read


def real_activations(models, ids, tok):
    moments, _ = checks.collect(models["bf16"], windows(tok, read(MANIFEST), "train"))
    errors = {}

    def oracle(name):
        def check(module, args, output):
            linear = models["bf16"].get_submodule(name)
            n, k = linear.weight.shape
            q, meta = codes(linear.weight, moments[name])
            if not (
                torch.equal(pack(q), module.weight) and torch.equal(meta, module.scales_and_zeros)
            ):
                raise ValueError(f"Repacking failed: {name}")
            scale, offset = meta.float().transpose(0, 1).unbind(-1)
            dense = (q.float().view(n, -1, 128) - 8) * scale[..., None] + offset[..., None]
            reference = torch.nn.functional.linear(
                args[0], dense.reshape(n, k).bfloat16(), linear.bias
            )
            error = (reference.float() - output.float()).norm().item()
            norm = reference.float().norm().item()
            if not (error < 0.02 * norm or norm == error == 0):
                raise ValueError(f"Real activation oracle: {name} {error} {norm}")
            errors[name] = error / norm if norm else 0.0

        return check

    model = models["loop"]
    handles = [
        m.register_forward_hook(oracle(name))
        for name, m in model.named_modules()
        if isinstance(m, PackedLinear)
    ]
    try:
        predict(model, ids, "fixed", 1)
    finally:
        for handle in handles:
            handle.remove()
    if len(errors) != 168:
        raise ValueError("Incomplete projection checks")
    return errors


def early_checks(models, ids):
    result = []
    for v, model in models.items():
        steps = []
        predict(model, ids, "fixed", 4, trace=steps)
        for d in (2, 3):
            thresholds = [2.0] * 3
            thresholds[d - 1] = steps[d - 1]["native"]
            ref = model(
                input_ids=ids,
                use_cache=False,
                exit_at_step=d - 1,
                logits_to_keep=1,
                return_dict=True,
                output_attentions=False,
                output_hidden_states=False,
            ).logits[0, 0]
            executed = []
            handles = [
                layer.register_forward_hook(lambda module, args, out: executed.append(module))
                for layer in model.model.layers
            ]
            try:
                logits, depth = predict(model, ids, "native", thresholds)
            finally:
                for handle in handles:
                    handle.remove()
            error = (logits.float() - ref.float()).abs().max().item()
            if (
                depth != d
                or executed != list(model.model.layers) * d
                or not error <= 0.001
                or logits.argmax().item() != ref.argmax().item()
            ):
                raise ValueError("Early-exit reference mismatch")
            result.append(
                dict(variant=v, depth=d, calls=len(executed), thresholds=thresholds, error=error)
            )
    return result
