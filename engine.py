"""Cache-free recurrent inference for Ouro causal language models."""

import torch


def predict(model, ids, rule, value, trace=None):
    """Return the last-token logits and the number of completed loops."""
    if rule not in ("fixed", "native", "margin", "scaled"):
        raise ValueError(f"unknown stopping rule: {rule}")
    if rule == "fixed" and (not isinstance(value, int) or not 1 <= value <= 4):
        raise ValueError("fixed depth must be an integer from 1 to 4")

    from transformers.masking_utils import create_causal_mask

    m = model.model
    x = m.embed_tokens(ids)
    pos = torch.arange(ids.shape[1], device=ids.device)
    positions = pos.unsqueeze(0)
    mask = create_causal_mask(
        config=m.config,
        input_embeds=x,
        attention_mask=None,
        cache_position=pos,
        past_key_values=None,
        position_ids=positions,
    )
    rotary = m.rotary_emb(x, positions)
    survival = None
    pdfs = []
    for step in range(4):
        for layer in m.layers:
            x = layer(
                x,
                attention_mask=mask,
                position_ids=positions,
                past_key_value=None,
                use_cache=False,
                cache_position=pos,
                position_embeddings=rotary,
                current_ut=step,
            )
        x = m.norm(x)
        need_gate = rule == "native" or trace is not None
        if need_gate:
            gate = torch.sigmoid(m.early_exit_gate(x).squeeze(-1))
            if survival is None:
                survival = torch.ones_like(gate)
            pdfs.append(survival if step == 3 else gate * survival)
            survival = survival * (1.0 - gate)
            native = torch.stack(pdfs, dim=2).cumsum(dim=2)[0, -1, -1].item()
        exit_gate = False
        if rule == "native":
            exit_gate = step == 3 or native >= (
                value[step] if isinstance(value, (list, tuple)) else value
            )
        need_logits = (
            trace is not None
            or rule in ("margin", "scaled")
            or (rule == "fixed" and step + 1 == value)
            or exit_gate
        )
        if need_logits:
            logits = model.lm_head(x[:, -1:, :])[0, 0]
        if trace is not None or rule in ("margin", "scaled"):
            scores = logits.float()
            top = torch.topk(scores, 2).values
            margin = (top[0] - top[1]).item()
            if trace is not None or rule == "scaled":
                rms = (scores - scores.mean()).square().mean().sqrt().item()
                if not 0 < rms < float("inf"):
                    raise ValueError("Invalid logit dispersion")
                scaled = margin / rms
        if trace is not None:
            trace.append(
                {
                    "native": float(native),
                    "margin": float(margin),
                    "scaled": float(scaled),
                    "logits": logits,
                }
            )
        stop = (
            (rule == "fixed" and step + 1 == value)
            or exit_gate
            or (rule == "margin" and margin >= value)
            or (rule == "scaled" and scaled >= value)
        )
        if stop or step == 3:
            return logits, step + 1
