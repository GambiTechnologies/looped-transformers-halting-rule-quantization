"""Crossed depth counterfactuals for accuracy and option changes."""

_DEPTHS = range(1, 5)


def _depth(value, name):
    if type(value) is not int or value not in _DEPTHS:
        raise ValueError(f"{name} must be an integer from 1 to 4")
    return value


def _options(value, name):
    if type(value) is not list or len(value) != 4:
        raise ValueError(f"{name} must be a four-element list")
    if any(type(option) is not int or option not in range(4) for option in value):
        raise ValueError(f"{name} options must be integers from 0 to 3")
    return value


def _comparison(candidate, reference, labels):
    wins = losses = both_correct = both_wrong = changed = ref_correct = 0
    for c, r, label in zip(candidate, reference, labels):
        c_ok, r_ok = c == label, r == label
        wins += c_ok and not r_ok
        losses += r_ok and not c_ok
        both_correct += c_ok and r_ok
        both_wrong += not c_ok and not r_ok
        changed += c != r
        ref_correct += r_ok
    n = len(labels)
    return {
        "wins": wins,
        "losses": losses,
        "gain": (wins - losses) / n,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "changed_options": changed,
        "conditional_harm": losses / ref_correct if ref_correct else None,
    }


def crossed(rows):
    """Summarize paired BF16 and loop predictions at crossed depths.

    ``b``, ``t``, and ``r`` are each row's BF16 gate, INT4 transfer, and
    INT4 refit depths, respectively. Comparison gains are accuracy fractions.
    Conditional harm is the fraction of reference-correct items made wrong.
    """
    ids = set()
    panel = []
    try:
        iterator = iter(rows)
    except TypeError as exc:
        raise ValueError("rows must be a nonempty iterable of dictionaries") from exc
    for row in iterator:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dictionary")
        if not {"id", "label", "bf16", "loop", "b", "t", "r"} <= row.keys():
            raise ValueError("each row must include id, label, bf16, loop, b, t, and r")
        problem_id, label = row["id"], row["label"]
        if not isinstance(problem_id, str) or not problem_id:
            raise ValueError("id must be a nonempty string")
        if problem_id in ids:
            raise ValueError("ids must be unique")
        ids.add(problem_id)
        if type(label) is not int or label not in range(4):
            raise ValueError("label must be an integer from 0 to 3")
        bf16 = _options(row["bf16"], "bf16")
        loop = _options(row["loop"], "loop")
        b, t, r = (_depth(row[key], key) for key in ("b", "t", "r"))
        panel.append((label, bf16, loop, b, t, r))
    if not panel:
        raise ValueError("rows must be nonempty")

    labels = [item[0] for item in panel]
    bf16 = [item[1] for item in panel]
    loop = [item[2] for item in panel]
    b = [item[3] - 1 for item in panel]
    t = [item[4] - 1 for item in panel]
    r = [item[5] - 1 for item in panel]
    q_b = [pred[depth] for pred, depth in zip(loop, b)]
    q_t = [pred[depth] for pred, depth in zip(loop, t)]
    q_r = [pred[depth] for pred, depth in zip(loop, r)]
    b_b = [pred[depth] for pred, depth in zip(bf16, b)]
    b_t = [pred[depth] for pred, depth in zip(bf16, t)]
    q_4 = [pred[3] for pred in loop]
    b_4 = [pred[3] for pred in bf16]

    pairs = {
        "gate_on_loop": (q_t, q_b),
        "gate_on_bf16": (b_t, b_b),
        "weight_at_b": (q_b, b_b),
        "weight_at_t": (q_t, b_t),
        "overall": (q_t, b_b),
        "refit": (q_r, q_t),
        "stopping": (q_t, q_4),
        "quantization": (q_4, b_4),
    }
    comparisons = {
        name: _comparison(candidate, reference, labels)
        for name, (candidate, reference) in pairs.items()
    }

    # Verify both exact count decompositions and the interaction identity.
    gains = {name: item["wins"] - item["losses"] for name, item in comparisons.items()}
    assert gains["overall"] == gains["gate_on_loop"] + gains["weight_at_b"]
    assert gains["overall"] == gains["weight_at_t"] + gains["gate_on_bf16"]
    assert gains["gate_on_loop"] - gains["gate_on_bf16"] == (
        gains["weight_at_t"] - gains["weight_at_b"]
    )

    recoverable = sum(
        q_t[i] != labels[i] and any(loop[i][depth] == labels[i] for depth in range(4))
        for i in range(len(labels))
    )
    result = {
        "n": len(panel),
        "depth_changed": sum(item[3] != item[4] for item in panel),
        "recoverable": recoverable,
        "interaction": (comparisons["gate_on_loop"]["gain"] - comparisons["gate_on_bf16"]["gain"]),
    }
    result.update(comparisons)
    return result
