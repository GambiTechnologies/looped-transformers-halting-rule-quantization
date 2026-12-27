"""Rotation diagnostics for the ARC2 post-freeze trace panels."""

from collections import defaultdict
from numbers import Integral
from random import Random

_VARIANTS = ("bf16", "loop")
_STRATA = ("Easy", "Challenge")
_DRAWS = 10_000


def _integer(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if low is not None and value < low or high is not None and value > high:
        raise ValueError(f"{name} is out of range")
    return value


def _quantile(values, probability):
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _metric_effect(rows, metric):
    """Per-question paired DID; each row maps variant/depth to rotation means."""
    effects = []
    for row in rows:
        bf = row["bf16"]
        loop = row["loop"]
        if metric == "accuracy":
            effects.append(
                (bf[2]["accuracy"] - loop[2]["accuracy"])
                - (bf[4]["accuracy"] - loop[4]["accuracy"])
            )
        else:
            effects.append(
                (loop[2]["b_rate"] - bf[2]["b_rate"]) - (loop[4]["b_rate"] - bf[4]["b_rate"])
            )
    return effects


def _bootstrap_lower(groups, metric):
    effects = {stratum: _metric_effect(rows, metric) for stratum, rows in groups.items()}
    total = sum(map(len, effects.values()))
    point = sum(sum(values) for values in effects.values()) / total
    rng = Random(23123)
    draws = []
    for _ in range(_DRAWS):
        sampled_sum = 0.0
        for values in effects.values():
            sampled_sum += sum(rng.choice(values) for _ in values)
        draws.append(sampled_sum / total)
    return point, _quantile(draws, 0.025)


def _cell_summary(cells):
    count = len(cells)
    result = {
        "n": count,
        "accuracy": _mean([cell["correct"] for cell in cells]),
        "b_rate": _mean([cell["choice"] == 1 for cell in cells]),
        "harms": _mean([cell["d4_correct"] and not cell["correct"] for cell in cells]),
        "benefits": _mean([not cell["d4_correct"] and cell["correct"] for cell in cells]),
        "regret": _mean([cell["d4_correct"] - cell["correct"] for cell in cells]),
        "greedy_valid": _mean([cell["greedy_valid"] for cell in cells]),
        "greedy_correct": _mean([cell["greedy_correct"] for cell in cells]),
    }
    return result


def diagnostics(val, panels, tokens):
    """Summarize four counterbalanced ARC2 trace panels.

    ``val`` maps question ids to records containing ``stratum`` and ``label``.
    ``panels[j]`` contains one trace per variant and id after j left rotations.
    """
    if not isinstance(val, dict) or not val:
        raise ValueError("val must be a nonempty dict")
    if not isinstance(panels, list) or len(panels) != 4:
        raise ValueError("panels must contain exactly four rotations")
    if not isinstance(tokens, (list, tuple)) or len(tokens) != 4:
        raise ValueError("tokens must contain four answer vocabulary ids")
    token_ids = [_integer(token, "token id", 0) for token in tokens]
    if len(set(token_ids)) != 4:
        raise ValueError("answer vocabulary ids must be distinct")
    expected = {(variant, ident) for variant in _VARIANTS for ident in val}
    metadata = {}
    grouped = {stratum: [] for stratum in _STRATA}
    for ident, problem in val.items():
        if not isinstance(problem, dict):
            raise ValueError(f"problem {ident!r} must be a dict")
        stratum = problem.get("stratum")
        if stratum not in _STRATA:
            raise ValueError(f"unknown stratum for {ident!r}")
        label = _integer(problem.get("label"), f"label for {ident!r}", 0, 3)
        metadata[ident] = (stratum, label)
    if {stratum for stratum, _ in metadata.values()} != set(_STRATA):
        raise ValueError("val must contain both Easy and Challenge questions")

    by_question = {ident: {variant: {} for variant in _VARIANTS} for ident in val}
    cells_by_order = defaultdict(list)
    cells_by_stratum = defaultdict(list)
    pooled_cells = []
    for order, panel in enumerate(panels):
        if not isinstance(panel, dict) or set(panel) != expected:
            raise ValueError(f"panel {order} does not have exact variant/id coverage")
        for key, trace in panel.items():
            variant, ident = key
            if not isinstance(trace, dict):
                raise ValueError(f"trace {key!r} must be a dict")
            if trace.get("id") != ident or trace.get("variant") != variant:
                raise ValueError(f"trace identity mismatch for {key!r}")
            choices, tops = trace.get("choices"), trace.get("top")
            if (
                not isinstance(choices, list)
                or not isinstance(tops, list)
                or len(choices) != 4
                or len(tops) != 4
            ):
                raise ValueError(f"trace {key!r} must contain four choices and tops")
            choices = [_integer(choice, "choice", 0, 3) for choice in choices]
            tops = [_integer(top, "top token", 0) for top in tops]
            stratum, label = metadata[ident]
            correct = [choice == (label - order) % 4 for choice in choices]
            greedy_correct = [top == token_ids[(label - order) % 4] for top in tops]
            for depth in range(4):
                cell = {
                    "choice": choices[depth],
                    "correct": correct[depth],
                    "d4_correct": correct[3],
                    "greedy_valid": tops[depth] in token_ids,
                    "greedy_correct": greedy_correct[depth],
                }
                record = (variant, depth + 1, cell)
                pooled_cells.append(record)
                cells_by_order[order].append(record)
                cells_by_stratum[stratum].append(record)
                # Rotation averages are stored as sums and normalized below.
                slot = by_question[ident][variant].setdefault(depth + 1, defaultdict(float))
                slot["accuracy"] += correct[depth] / 4
                slot["b_rate"] += (choices[depth] == 1) / 4

    for ident, variants in by_question.items():
        stratum, _ = metadata[ident]
        grouped[stratum].append(variants)

    effects = {}
    for name in ("accuracy", "b_excess"):
        estimate, lower = _bootstrap_lower(grouped, name)
        effects[name] = {"estimate": estimate, "lower": lower}

    def table(records, axis):
        output = []
        for variant in _VARIANTS:
            for depth in range(1, 5):
                cells = [cell for v, d, cell in records if v == variant and d == depth]
                output.append(
                    {axis: None, "variant": variant, "depth": depth, **_cell_summary(cells)}
                )
        return output

    tables = {"pooled": table(pooled_cells, "group")}
    tables["pooled"] = [dict(row, group="pooled") for row in tables["pooled"]]
    tables["stratum"] = []
    for stratum in _STRATA:
        tables["stratum"].extend(
            dict(row, stratum=stratum)
            for row in table([record for record in cells_by_stratum[stratum]], "group")
        )
    tables["order"] = []
    for order in range(4):
        tables["order"].extend(
            dict(row, order=order) for row in table(cells_by_order[order], "group")
        )

    subgroup_effects = {}
    for stratum, rows in grouped.items():
        subgroup_effects[stratum] = {
            name: _mean(_metric_effect(rows, name)) for name in ("accuracy", "b_excess")
        }
    return {
        "effects": effects,
        "replicated": all(effect["lower"] > 0 for effect in effects.values()),
        "subgroup_effects": subgroup_effects,
        "tables": tables,
    }
