"""Runtime helpers for the frozen V2 ARC debug and replay workflow."""

from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import arc2_checks
import arc2_replay
import arc_data
import arc_policy
import arc_study
import checks
import data
import v2_study


_SOURCES = Path("results/v2/preflight-01")
_ARCHIVE = Path("results/transfer/diagnostic/runtime.json")
_SOURCE_BY_LAYERS = {24: ".cache/ouro", 48: ".cache/ouro26"}
_VARIANTS = frozenset(("bf16", "loop", "rtn", "gptq"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _plan(plan):
    _require(type(plan) in (list, tuple) and len(plan) == 3, "Malformed plan")
    variant, rule, value = plan
    _require(type(variant) is str and variant in _VARIANTS, "Unknown variant")
    _require(type(rule) is str, "Malformed rule")
    _require(rule in ("fixed", "native", "margin"), "Unknown rule")
    if rule == "fixed":
        _require(type(value) is int and 1 <= value <= 4, "Invalid fixed depth")
    else:
        _require(
            (type(value) in (int, float) and math.isfinite(value))
            or (
                type(value) is list
                and len(value) == 3
                and all(type(x) in (int, float) and math.isfinite(x) for x in value)
            ),
            "Invalid thresholds",
        )
    return [variant, rule, value]


def trace_map(rows, problems, variant):
    """Validate one V2 variant's complete trace panel and preserve every field."""
    _require(type(variant) is str and variant in _VARIANTS, "Unknown variant")
    _require(type(problems) is dict and type(rows) in (list, tuple), "Malformed panel")
    expected = set(problems)
    _require(all(type(key) is str for key in expected), "Problem IDs must be strings")
    selected = {}
    try:
        for row in rows:
            _require(type(row) is dict, "Malformed trace row")
            _require(row.get("variant") == variant, "Unexpected trace variant")
            key = row.get("id")
            _require(key in expected, "Unknown trace ID")
            _require(key not in selected, "Duplicate trace")
            selected[key] = row
        _require(set(selected) == expected, "Missing trace")

        # arc2_replay's validator owns the frozen score, token, KL and option checks.
        # Its ARC V1 variant set is two entries, so mirror each V2 row under those
        # labels solely for validation; return the untouched V2 rows below.
        checked = []
        for row in selected.values():
            checked.extend(dict(row, variant=label) for label in arc_policy.VARIANTS)
        arc2_replay.validate_traces(checked, problems)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed or invalid trace panel") from exc
    return {(variant, key): row for key, row in selected.items()}


def replay_times(rows, problems, plans, traces, name, repeats):
    """Validate exact scheduled timings and return arc_policy's summary."""
    _require(type(rows) in (list, tuple), "Malformed timing rows")
    _require(type(problems) is dict and type(plans) is dict, "Malformed replay inputs")
    _require(type(name) is str and type(repeats) is int and repeats > 0, "Invalid schedule")
    normalized = {arm: _plan(plan) for arm, plan in plans.items()}
    _require(bool(normalized), "Empty plans")
    _require(
        len(rows) == len(problems) * len(normalized) * repeats,
        "Timing row count mismatch",
    )
    try:
        arc2_replay.timing_panel(rows, problems, normalized, traces, name, repeats)
        return arc_policy.summarize(rows, problems, normalized, repeats)
    except (KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid timing summary") from exc


def resources():
    """Verify frozen sources, initialize deterministic host state and load resources."""
    data.verify_sources()
    v2_study.verify_v2_sources()
    torch.manual_seed(data.SEED)
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    choice_ids = json.loads(Path("data/arc2_audit.json").read_text())["choice_ids"]
    _require(arc_data.choice_ids(tok) == choice_ids, "Choice token IDs differ from ARC2 audit")
    tokens = torch.tensor(choice_ids, dtype=torch.int64, device="cuda")
    _require(tokens.numel() == 4 and tokens.is_cuda, "Invalid choice token IDs")
    samples = v2_study._samples(tok)
    return tok, tokens, samples


@contextmanager
def resident(layers, variant, tok, samples):
    """Load and verify one frozen arm, then release its GPU memory on exit."""
    _require(type(layers) is int and layers in _SOURCE_BY_LAYERS, "Unsupported layer count")
    _require(type(variant) is str and variant in _VARIANTS, "Unknown variant")
    source = _SOURCE_BY_LAYERS[layers]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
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
    v2_study.check_layout(model, layers)
    torch.cuda.synchronize()
    loaded = monotonic()
    conversion = {}
    if variant != "bf16":
        from v2_gptq import quantize

        conversion = quantize(model, variant, samples)
        _require(type(conversion) is dict, "Invalid conversion report")
    torch.cuda.synchronize()
    converted = monotonic()
    weights = (
        checks.audit_weights({variant: model})[variant]
        if layers == 24
        else v2_study._audit_v2_weights(model, variant, layers)
    )
    expected_path = _SOURCES / f"{layers}-{variant}" / "weights.json"
    expected_weights = json.loads(expected_path.read_text())
    _require(weights == expected_weights, "Preflight weight hash mismatch")
    if layers == 24 and variant in ("bf16", "loop", "rtn"):
        archived = json.loads(_ARCHIVE.read_text()).get("weights", {})
        _require(variant in archived and weights == archived[variant], "Archived weight mismatch")

    prompts = v2_study.debug_rows()
    prompt = prompts[0]
    parity_input = [dict(prompt, ids=tok.encode(prompt["prompt"], add_special_tokens=False))]
    parity = (
        checks.parity(model, parity_input)
        if layers == 24
        else v2_study._parity_v2(model, parity_input)
    )
    early = arc2_checks.early_checks(
        {variant: model}, torch.tensor([parity_input[0]["ids"]], device="cuda")
    )
    info = {
        "weights": weights,
        "load_s": float(loaded - started),
        "conversion_s": float(converted - loaded),
        "conversion": conversion,
        "parity": parity,
        "early": early,
    }
    try:
        yield model, info
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def warm(model, tok, tokens, variant, plans):
    """Warm each distinct request plan on the single pinned ARC debug prompt."""
    _require(
        type(variant) is str and variant in _VARIANTS and type(plans) is dict,
        "Malformed warmup inputs",
    )
    problem = v2_study.debug_rows()[0]
    trace = arc_study.trace(model, tok, tokens, problem, variant)
    unique = {}
    torch.cuda.synchronize()
    started = monotonic()
    for name, raw_plan in plans.items():
        _require(type(name) is str, "Malformed plan name")
        plan = _plan(raw_plan)
        _require(plan[0] == variant, "Warmup plan variant mismatch")
        key = json.dumps(plan, sort_keys=True, separators=(",", ":"))
        if key not in unique:
            obs, _ = arc_study.request({variant: model}, tok, tokens, problem, plan)
            _require(
                obs == arc_policy.replay(trace, plan),
                "Warmup trace/live discrepancy",
            )
            unique[key] = True
    torch.cuda.synchronize()
    return float(monotonic() - started)
