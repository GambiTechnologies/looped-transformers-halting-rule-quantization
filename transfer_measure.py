"""One authorized GPU stage. See transfer_study.py for budgets and input checks."""

from contextlib import contextmanager
from pathlib import Path
import sys
from time import monotonic

import torch
from transformers import AutoTokenizer

import arc_study as base
from arc_policy import replay
from arc2_checks import early_checks, real_activations
from arc2_replay import require, timing_panel, validate_traces
import checks
from data import SEED, verify_sources
from quant import make_variant
from run import write
from transfer_data import cloze, views
from transfer_study import OUT, arms, cpu, load, read


def span_scores(logits, ids, start):
    """Log probability of the candidate suffix, excluding all prefix targets."""
    require(
        logits.ndim == 2 and ids.ndim == 1 and len(logits) == len(ids) and 1 <= start < len(ids),
        "Invalid candidate span",
    )
    scores = logits[start - 1 : -1].float().log_softmax(-1)
    value = scores.gather(1, ids[start:, None]).sum().item()
    require(float("-inf") < value <= 0, "Nonfinite log probability")
    return value


def candidate(model, tok, prefix, choice, *, verify=False):
    """Use the released backbone's four readouts with the same teacher-forced targets."""
    target = tok.encode(" " + choice, add_special_tokens=False)
    seq = tok.encode(prefix + " " + choice, add_special_tokens=False)
    start = len(seq) - len(target)
    require(seq == tok.encode(prefix, add_special_tokens=False) + target, "Token boundary")
    ids = torch.tensor([seq], device="cuda")
    _, states, _ = model.model(input_ids=ids, use_cache=False)
    require(len(states) == 4, "Missing hidden states")
    scores, worst = [], 0
    for i, state in enumerate(states):
        logits = model.lm_head(state)[0]
        scores.append(span_scores(logits, ids[0], start))
        if verify:
            full = model(
                input_ids=ids, use_cache=False, exit_at_step=i, logits_to_keep=0, return_dict=True
            ).logits[0]
            delta = (full.float() - logits.float()).abs().max().item()
            require(delta <= 0.001 and torch.equal(full.argmax(1), logits.argmax(1)), "Span parity")
            worst = max(worst, delta)
    return dict(length=len(target), logp=scores), worst


@contextmanager
def rate(rates, kind, n):
    torch.cuda.synchronize()
    start, used = monotonic(), cpu()
    yield
    torch.cuda.synchronize()
    rates[kind] = dict(wall=(monotonic() - start) / n, cpu=(cpu() - used) / n)


def diagnose(out, items, models, tok, tokens, rates):
    count = len(items) * len(models)
    with rate(rates, "trace", 16 * count), (out / "views.jsonl").open("x") as stream:
        for i, (k, p) in enumerate(items.items()):
            for c, label, prompt in views(p["question"], p["choices"]):
                for v, m in models.items():
                    rec = base.trace(m, tok, tokens, dict(id=k, prompt=prompt), v)
                    base.frame(stream, dict(content=c, shift=label, **rec))
            if (i + 1) % 25 == 0:
                print("Crossed", i + 1, flush=True)
                stream.flush()
    with rate(rates, "span", 4 * count), (out / "candidates.jsonl").open("x") as stream:
        for k, p in items.items():
            for v, m in models.items():
                answers = [candidate(m, tok, cloze(p["question"]), a)[0] for a in p["choices"]]
                base.frame(stream, dict(id=k, variant=v, answers=answers))


def timed(out, items, models, tok, tokens, rates, panel):
    design = arms()
    times = []
    with rate(rates, "timed", 12 * len(items)), (out / "times.jsonl").open("x") as stream:
        for rep, k, arm in base.schedule(items, design, 3, "transfer"):
            rule = design[arm]
            obs, ms = base.request(models, tok, tokens, items[k], rule)
            require(obs == replay(panel[rule[0], k], rule), "Live mismatch")
            row = dict(repeat=rep, id=k, arm=arm, depth=obs[0], choice=obs[1], top=obs[2], ms=ms)
            times.append(row)
            base.frame(stream, row)
            if len(times) % 1000 == 0:
                print(len(times), "timed", flush=True)
                stream.flush()
    timing_panel(times, items, design, panel, "transfer", 3)


@torch.inference_mode()
def main(root, stage):
    out = OUT / stage
    require(
        (out / "inputs.json").is_file() and not (out / "budget.json").exists(), "Stage not open"
    )
    cpu()
    verify_sources()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    tokens = torch.tensor(base.arc_data.choice_ids(tok), device="cuda")
    debug = load(root, "debug")
    items = load(root, stage)
    initial = base.health()
    free, _ = torch.cuda.mem_get_info()
    require(free >= 5 * 2**30, "Insufficient free VRAM")
    models = base.prepare(out, tok, debug)
    probe = next(iter(debug.values()))
    ids = torch.tensor([tok.encode(probe["prompt"], add_special_tokens=False)], device="cuda")
    write(out / "oracle.json", real_activations(models, ids, tok))
    if stage != "test":
        models["rtn"] = make_variant(models["bf16"]).eval()
        write(
            out / "parity-rtn.json",
            checks.parity(models["rtn"], [dict(id=probe["id"], ids=ids[0].tolist())]),
        )
        require(
            checks.audit_weights(models) == read(Path("results/extended/attempt-01/weights.json")),
            "RTN drift",
        )
        write(
            out / "span.json",
            {
                v: candidate(m, tok, cloze(probe["question"]), "two test tokens", verify=True)[1]
                for v, m in models.items()
            },
        )
    write(out / "early.json", early_checks(models, ids))
    # Untimed first calls exercise the exact timed path and all output heads.
    before = monotonic()
    for p in list(debug.values())[::3]:
        for rule in arms().values():
            base.request(models, tok, tokens, p, rule)
        for v, m in models.items():
            base.trace(m, tok, tokens, p, v)
    warmup = monotonic() - before
    torch.cuda.reset_peak_memory_stats()
    rates = {}
    if stage != "test":
        diagnose(out, items, models, tok, tokens, rates)
    if stage != "diagnostic":
        standard = {v: models[v] for v in ("bf16", "loop")}
        with rate(rates, "test_trace", 2 * len(items)):
            panel = base.trace_panel(out, standard, tok, tokens, items, "standard")
            validate_traces(panel.values(), items)
        extra = rates.pop("test_trace")
        rates["trace"] = {k: max(t, rates.get("trace", {}).get(k, 0)) for k, t in extra.items()}
        timed(out, items, standard, tok, tokens, rates, panel)
    write(
        out / "runtime.json",
        dict(
            rates=rates,
            start_gpu=initial,
            end_gpu=base.health(),
            warmup_s=warmup,
            peak_bytes=torch.cuda.max_memory_allocated(),
            weights=checks.audit_weights(models),
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
