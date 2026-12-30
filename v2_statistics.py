"""Registered statistics for the V2 stopping and accuracy analyses."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import numpy as np


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _view_map(values: Mapping[Any, Any], name: str) -> dict[tuple[Any, int, int], float]:
    if not isinstance(values, Mapping):
        raise ValueError(f"{name} must be a mapping")
    result: dict[tuple[Any, int, int], float] = {}
    for key, value in values.items():
        if not isinstance(key, tuple) or len(key) != 3:
            raise ValueError(f"{name} keys must be (id, content_shift, label_shift)")
        ident, content, shift = key
        if isinstance(content, bool) or not isinstance(content, int) or content not in range(4):
            raise ValueError(f"{name} content shifts must be 0..3")
        if isinstance(shift, bool) or not isinstance(shift, int) or shift not in range(4):
            raise ValueError(f"{name} label shifts must be 0..3")
        try:
            hash(ident)
        except TypeError as exc:
            raise ValueError(f"{name} identifiers must be hashable") from exc
        result[key] = _finite_number(value, f"{name} value")
    return result


def exit_deltas(
    reference: Mapping[Any, Any], quant: Mapping[Any, Any], t2: float
) -> dict[Any, list[float]]:
    """Return per-question INT4-minus-BF16 loop-two exit deltas by label shift."""
    threshold = _finite_number(t2, "t2")
    ref = _view_map(reference, "reference")
    qnt = _view_map(quant, "quant")
    if ref.keys() != qnt.keys():
        raise ValueError("reference and quantized view keys must match")
    ids = {key[0] for key in ref}
    if not ids:
        raise ValueError("at least one identifier with all 16 views is required")
    expected = {
        (ident, content, shift) for ident in ids for content in range(4) for shift in range(4)
    }
    if set(ref) != expected:
        raise ValueError("each identifier must have all 16 content/label views")
    deltas: dict[Any, list[float]] = {}
    for ident in ids:
        by_shift = []
        for shift in range(4):
            differences = [
                float(qnt[(ident, content, shift)] >= threshold)
                - float(ref[(ident, content, shift)] >= threshold)
                for content in range(4)
            ]
            by_shift.append(sum(differences) / 4.0)
        deltas[ident] = by_shift
    return deltas


def interaction(deltas: Mapping[Any, Sequence[float]]) -> dict[str, Any]:
    """Bootstrap the registered A, rotated mean R, and interaction D."""
    if not isinstance(deltas, Mapping) or not deltas:
        raise ValueError("deltas must be a nonempty mapping")
    try:
        ids = sorted(deltas)
    except TypeError as exc:
        raise ValueError("identifiers must have a common sort order") from exc
    rows = []
    for ident in ids:
        row = deltas[ident]
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) != 4:
            raise ValueError("each delta must contain four label shifts")
        rows.append([_finite_number(value, "delta") for value in row])
    values = np.asarray(rows, dtype=np.float64)
    a = values[:, 0]
    r = values[:, 1:].mean(axis=1)
    d = a - r
    quantities = np.column_stack((a, r, d, values))
    rng = np.random.default_rng(23123)
    indices = rng.integers(0, len(ids), size=(10_000, len(ids)))
    draws = quantities[indices].mean(axis=1)
    intervals = np.quantile(draws, [0.025, 0.975], axis=0)

    def cell(column: int) -> dict[str, Any]:
        return {
            "mean": float(quantities[:, column].mean()),
            "ci": [float(intervals[0, column]), float(intervals[1, column])],
        }

    a_cell, r_cell, d_cell = cell(0), cell(1), cell(2)
    return {
        "A": a_cell,
        "R": r_cell,
        "D": d_cell,
        "by_shift": [cell(3 + shift) for shift in range(4)],
        "replicated": d_cell["ci"][0] > 0.0,
        "reversal": (d_cell["ci"][0] > 0.0 and a_cell["ci"][0] > 0.0 and r_cell["ci"][1] < 0.0),
    }


def transitions(obs: Mapping[Any, Any], ref: Mapping[Any, Any]) -> dict[str, Any]:
    """Count depth and answer changes and cross-tabulate reference/observed depth."""
    if not isinstance(obs, Mapping) or not isinstance(ref, Mapping):
        raise ValueError("obs and ref must be mappings")
    if obs.keys() != ref.keys():
        raise ValueError("obs and ref identifier sets must match")
    matrix = [[0 for _ in range(4)] for _ in range(4)]
    depth_changes = 0
    answer_changes = 0
    for ident in ref:
        old, new = ref[ident], obs[ident]
        if not isinstance(old, (tuple, list)) or len(old) != 3:
            raise ValueError(f"invalid reference observation for {ident!r}")
        if not isinstance(new, (tuple, list)) or len(new) != 3:
            raise ValueError(f"invalid observed observation for {ident!r}")
        old_depth, old_option, _ = old
        new_depth, new_option, _ = new
        for depth in (old_depth, new_depth):
            if isinstance(depth, bool) or not isinstance(depth, int) or depth not in range(1, 5):
                raise ValueError("depths must be integers from 1 to 4")
        for option in (old_option, new_option):
            if isinstance(option, bool) or not isinstance(option, int) or option not in range(4):
                raise ValueError("option indices must be integers from 0 to 3")
        depth_changes += old_depth != new_depth
        answer_changes += old_option != new_option
        matrix[old_depth - 1][new_depth - 1] += 1
    return {"depth_changes": depth_changes, "answer_changes": answer_changes, "matrix": matrix}


def verdict(effect: Mapping[str, Any], exact: Sequence[float] | None) -> dict[str, bool]:
    """Apply registered gain thresholds to the wider available interval envelope."""
    if not isinstance(effect, Mapping):
        raise ValueError("effect must be a mapping")
    matched = effect.get("matched") is True
    interval = effect.get("gain_ci")
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        raise ValueError("gain_ci must contain two bounds")
    bounds = [_finite_number(value, "gain_ci bound") for value in interval]
    if bounds[0] > bounds[1]:
        raise ValueError("gain_ci bounds must be ordered")
    if exact is not None:
        if not isinstance(exact, (list, tuple)) or len(exact) != 2:
            raise ValueError("exact interval must contain two bounds or be None")
        exact_bounds = [_finite_number(value, "exact interval bound") for value in exact]
        if exact_bounds[0] > exact_bounds[1]:
            raise ValueError("exact interval bounds must be ordered")
        bounds = [min(bounds[0], exact_bounds[0]), max(bounds[1], exact_bounds[1])]
    lower, upper = bounds
    return {
        "matched": matched,
        "advantage": matched and lower > 0.0,
        "large_gain": matched and lower > 0.02,
        "within_two": matched and lower > -0.02 and upper < 0.02,
    }
