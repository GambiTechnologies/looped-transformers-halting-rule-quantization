"""Exploratory CPU contrasts chosen after inference. No effect on admission or scoring."""

import argparse
import json
from pathlib import Path

from domain_report import value, compare, verify_admission, aggregate, OUT
from domains import ARMS, panel, rows


def diagnostics(root):
    counts = verify_admission(root)
    if aggregate(root, "test", counts) != json.loads((OUT / "test_summary.json").read_bytes()):
        raise ValueError("Held-out results did not replay")
    tasks = panel(root, "test", counts)
    data = {arm: json.loads((OUT / "test" / f"{arm}.json").read_bytes()) for arm in ARMS}
    details = {}
    for task, items in tasks.items():
        raw = rows(root, task)
        weights = [len(q["prompt"].encode()) if task == "text" else 1 for q in items.values()]
        vals = {}
        for arm in ARMS:
            first = data[arm]["tasks"][task]["passes"][0]
            byid = {r["id"]: r for r in first}
            vals[arm] = [value(task, items[i], byid[i]) for i in items]
        d = details[task] = dict(
            four_minus_three=compare(vals["ouro3"], vals["ouro4"], weights, task == "text")
        )
        if task in ("math", "text", "reading"):
            field = {"math": "type", "text": "source", "reading": "answer"}[task]
            groups = [str(raw[i][field]) for i in items]
            d["subgroups"] = {}
            for group in sorted(set(groups)):
                idx = [i for i, v in enumerate(groups) if v == group]
                denominator = sum(weights[i] for i in idx)
                d["subgroups"][group] = dict(
                    n=len(idx),
                    denominator=denominator,
                    score={a: sum(vals[a][i] for i in idx) / denominator for a in ARMS},
                )
    return details


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(diagnostics(cli.parse_args().root), indent=2, allow_nan=False))
