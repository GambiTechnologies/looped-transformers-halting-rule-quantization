"""Registered, key-free summaries of nested V2 trace views."""

from collections.abc import Mapping
from itertools import combinations
from math import isfinite
import re

import arc_policy
import v2_statistics
from v2_design import view_id


_CONFIG = re.compile(r"(24|48)-(bf16|rtn|loop|gptq)\Z")
_METHODS = ("rtn", "loop", "gptq")


def original(j, c, s):
    """Map a displayed letter index to its original answer-option index."""
    if any(type(x) is not int or not 0 <= x < 4 for x in (j, c, s)):
        raise ValueError("j, c and s must be integer indices from zero through three")
    return (j - s + c) % 4


def _thresholds(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must contain three native thresholds")
    if any(type(x) not in (int, float) or not isfinite(x) for x in value):
        raise ValueError(f"{label} thresholds must be finite numbers")
    return list(value)


def _row(row, variant, label):
    if not isinstance(row, Mapping) or row.get("variant") != variant:
        raise ValueError(f"Invalid trace variant for {label}")
    for field in ("choices", "top", "native"):
        values = row.get(field)
        if not isinstance(values, (list, tuple)) or len(values) != 4:
            raise ValueError(f"{label} {field} must be a four-element sequence")
    if any(type(x) is not int or not 0 <= x < 4 for x in row["choices"]):
        raise ValueError(f"{label} choices must be option indices")
    if any(type(x) is not int for x in row["top"]):
        raise ValueError(f"{label} top tokens must be integers")
    if any(type(x) not in (int, float) or not isfinite(x) for x in row["native"]):
        raise ValueError(f"{label} native scores must be finite")


def _panel(nested, traces):
    if not isinstance(nested, (list, tuple)) or not nested:
        raise ValueError("nested must be a nonempty sequence of IDs")
    if any(not isinstance(x, str) or not x for x in nested) or len(set(nested)) != len(nested):
        raise ValueError("nested IDs must be unique nonempty strings")
    if not isinstance(traces, Mapping) or not traces:
        raise ValueError("traces must be a nonempty configuration mapping")
    expected = {view_id(ident, c, s) for ident in nested for c in range(4) for s in range(4)}
    prepared = {}
    for key, keyed_rows in traces.items():
        match = _CONFIG.fullmatch(key) if isinstance(key, str) else None
        if not match or not isinstance(keyed_rows, Mapping):
            raise ValueError(f"Invalid trace configuration: {key!r}")
        variant = match.group(2)
        found = {}
        for pair, row in keyed_rows.items():
            if not isinstance(pair, tuple) or len(pair) != 2 or pair[0] != variant:
                raise ValueError(f"Invalid trace index in {key}")
            ident = pair[1]
            if ident not in expected:
                continue
            if ident in found:
                raise ValueError(f"Duplicate view {ident} in {key}")
            _row(row, variant, f"{key}/{ident}")
            found[ident] = row
        if set(found) != expected:
            missing = len(expected - set(found))
            raise ValueError(f"Incomplete nested views for {key}: {missing} missing")
        prepared[key] = found
    return prepared


def _policy(decision, field, config):
    if decision is None:
        return None
    if not isinstance(decision, Mapping):
        raise ValueError(f"Decision for {config} must be a mapping or null")
    value = decision.get(field)
    if value is None:
        return None
    return _thresholds(value, f"{config} {field}")


def _check_decisions(decisions, configs):
    if not isinstance(decisions, Mapping):
        raise ValueError("decisions must be a configuration mapping")
    for config in configs:
        if config not in decisions:
            raise ValueError(f"Missing decisions for {config}")
        decision = decisions[config]
        if decision is None:
            continue
        if not isinstance(decision, Mapping):
            raise ValueError(f"Decision for {config} must be a mapping or null")
        sources = decision.get("eligible_sources", {})
        if sources is not None:
            if not isinstance(sources, Mapping):
                raise ValueError(f"{config} eligible_sources must be a mapping")
            for name, cutoffs in sources.items():
                if not isinstance(name, str) or not name:
                    raise ValueError(f"Invalid eligible source name for {config}")
                if cutoffs is not None:
                    _thresholds(cutoffs, f"{config} eligible source {name}")


def _view_deltas(nested, prepared, ref_key, quant_key, cutoff):
    ref = prepared[ref_key]
    quant = prepared[quant_key]
    ref_scores, quant_scores = {}, {}
    for ident in sorted(nested):
        for c in range(4):
            for s in range(4):
                vid = view_id(ident, c, s)
                ref_scores[ident, c, s] = float(ref[vid]["native"][1])
                quant_scores[ident, c, s] = float(quant[vid]["native"][1])
    return v2_statistics.exit_deltas(ref_scores, quant_scores, cutoff)


def _shift_rates(nested, prepared, config, cutoff):
    rows = prepared[config]
    rates = []
    for s in range(4):
        exits = []
        for ident in nested:
            for c in range(4):
                row = rows[view_id(ident, c, s)]
                depth = arc_policy.replay(row, [row["variant"], "native", cutoff])[0]
                exits.append(depth == 2)
        rates.append(sum(exits) / len(exits))
    return rates


def _descriptive(nested, prepared, decisions, config):
    layers = int(_CONFIG.fullmatch(config).group(1))
    bf_key = f"{layers}-bf16"
    policy = _policy(decisions[config], "transfer", config)
    bf_policy = _policy(decisions.get(bf_key), "transfer", bf_key)
    if policy is None or bf_policy is None or config not in prepared or bf_key not in prepared:
        return None
    counts = []
    for s in range(4):
        depth_changed = answer_changed = total = 0
        for ident in nested:
            for c in range(4):
                vid = view_id(ident, c, s)
                qrow, brow = prepared[config][vid], prepared[bf_key][vid]
                qd, qchoice, _ = arc_policy.replay(qrow, [qrow["variant"], "native", policy])
                bd, bchoice, _ = arc_policy.replay(brow, [brow["variant"], "native", bf_policy])
                qidentity, bidentity = original(qchoice, c, s), original(bchoice, c, s)
                depth_changed += qd != bd
                answer_changed += qidentity != bidentity
                total += 1
        counts.append(
            dict(n=total, depth_changed=int(depth_changed), answer_changed=int(answer_changed))
        )
    return counts


def label_effects(nested, traces, decisions):
    """Calculate the registered label-order interaction and key-free secondary summaries."""
    prepared = _panel(nested, traces)
    _check_decisions(decisions, prepared)
    primary_key = "24-rtn"
    if primary_key not in prepared:
        raise ValueError("Primary 24-rtn traces are required")

    effects = {}
    vectors = {}
    sensitivity = {}
    for key in prepared:
        match = _CONFIG.fullmatch(key)
        if match.group(2) == "bf16":
            continue
        layers = match.group(1)
        bf_key = f"{layers}-bf16"
        cutoff = _policy(decisions.get(bf_key), "transfer", bf_key)
        if cutoff is None or bf_key not in prepared:
            continue
        vectors[key] = _view_deltas(nested, prepared, bf_key, key, cutoff[1])
        effects[key] = v2_statistics.interaction(vectors[key])
        bf_decision = decisions.get(bf_key)
        source_values = (
            (bf_decision.get("eligible_sources") or {}).items()
            if isinstance(bf_decision, Mapping)
            else ()
        )
        sens = {}
        for name, source in source_values:
            if source is not None:
                deltas = _view_deltas(nested, prepared, bf_key, key, source[1])
                sens[name] = v2_statistics.interaction(deltas)
        if sens:
            sensitivity[key] = sens

    if primary_key not in effects:
        raise ValueError("Primary 24-rtn comparison has no eligible BF16 transfer cutoff")

    paired = {}
    active = [
        f"{layers}-{method}"
        for layers in ("24", "48")
        for method in _METHODS
        if f"{layers}-{method}" in vectors
    ]
    for left, right in combinations(active, 2):
        left_layers, left_method = left.split("-")
        right_layers, right_method = right.split("-")
        same_checkpoint = left_layers == right_layers
        cross_checkpoint_same_method = left_layers != right_layers and left_method == right_method
        if not (same_checkpoint or cross_checkpoint_same_method):
            continue
        # Subtract whole-question vectors before bootstrapping to preserve pairing.
        combined = {
            ident: [a - b for a, b in zip(vectors[left][ident], vectors[right][ident], strict=True)]
            for ident in sorted(nested)
        }
        paired[f"{left} - {right}"] = v2_statistics.interaction(combined)

    exit_rates = {}
    descriptive = {}
    for key in prepared:
        policy = _policy(decisions.get(key), "transfer", key)
        if policy is None:
            continue
        exit_rates[key] = _shift_rates(nested, prepared, key, policy)
        if _CONFIG.fullmatch(key).group(2) != "bf16":
            summary = _descriptive(nested, prepared, decisions, key)
            if summary is not None:
                descriptive[key] = summary

    return dict(
        primary=effects[primary_key],
        effects=effects,
        paired=paired,
        sensitivity=sensitivity,
        exit_rates=exit_rates,
        descriptive=descriptive,
    )
