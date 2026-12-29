"""Reconstruct transfer evidence, verifying all measurement rows before joining keys."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np

import arc2_report as arc
from arc2_replay import lines, require, timing_panel, validate_traces
from arc_cross import crossed
from data import digest, SEED
from run import write
from transfer_data import answer_index
from transfer_stats import decompose, transport
from transfer_study import OUT, arms, fingerprint, load, read, verify

VARIANTS = ("bf16", "loop", "rtn")
CHOICES = (330, 389, 340, 422)


def contrasts(correct, letter, slot, free):
    def gap(values, v):
        return (values["bf16"][1] - values[v][1]) - (values["bf16"][3] - values[v][3])

    return {
        v: dict(
            accuracy=gap(correct, v), B=-gap(letter, v), second=-gap(slot, v), cloze=gap(free, v)
        )
        for v in VARIANTS[1:]
    }


def diagnostic_rows(out, items):
    """Check canonical presentation order and complete per-candidate coverage."""
    data = {k: {v: [] for v in VARIANTS} for k in items}
    records = iter(lines(out / "views.jsonl"))
    scores = iter(lines(out / "candidates.jsonl"))
    for k in items:
        for content in range(4):
            for shift in range(4):
                triplet = []
                for v in VARIANTS:
                    row = next(records)
                    require(
                        (row["id"], row["variant"], row["content"], row["shift"])
                        == (k, v, content, shift),
                        "View coverage",
                    )
                    data[k][v].append(row)
                    triplet.append(row)
                # Reuse the two-precision trace checker for both INT4 recipes.
                validate_traces(triplet[:2], [k])
                validate_traces([triplet[0], dict(triplet[2], variant="loop")], [k])
        for v in VARIANTS:
            rec = next(scores)
            require(
                (rec["id"], rec["variant"]) == (k, v) and len(rec["answers"]) == 4,
                "Candidate coverage",
            )
            for a in rec["answers"]:
                require(
                    type(a["length"]) is int
                    and 1 <= a["length"] <= 224
                    and len(a["logp"]) == 4
                    and all(float("-inf") < value <= 0 for value in a["logp"]),
                    "Candidate scores",
                )
            data[k][v].append(rec)
    require(not list(records) and not list(scores), "Surplus records")
    return data


def diagnostic(data, keys):
    """Collapse presentations before resampling, preserving question pairing."""
    threshold = arms()["transfer"][2][1]
    by_question = []
    contrasts_by_item = []
    for k, rows in data.items():
        stats = {
            m: {} for m in ("accuracy", "B", "second", "cloze", "sum", "valid", "ordered", "exit2")
        }
        for v, records in rows.items():
            a = records[-1]["answers"]
            lp = np.array([x["logp"] for x in a])
            stats["cloze"][v] = (
                (lp / np.array([x["length"] for x in a])[:, None]).argmax(0) == keys[k]
            ).astype(float)
            stats["sum"][v] = (lp.argmax(0) == keys[k]).astype(float)
            views = records[:-1]
            selected = np.array([r["choices"] for r in views])
            gold = np.array([answer_index(keys[k], r["content"], r["shift"]) for r in views])
            slot = (selected - np.array([r["shift"] for r in views])[:, None]) % 4
            right = selected == gold[:, None]
            stats["accuracy"][v] = right.mean(0)
            stats["ordered"][v] = right[::4].mean(0)
            stats["B"][v] = (selected == 1).mean(0)
            stats["second"][v] = (slot == 1).mean(0)
            stats["valid"][v] = np.isin([r["top"] for r in views], CHOICES).mean(0)
            stats["exit2"][v] = np.mean([r["native"][1] >= threshold for r in views])
        by_question.append(stats)
        contrasts_by_item.append(
            contrasts(stats["accuracy"], stats["B"], stats["second"], stats["cloze"])
        )
    n = len(data)
    indices = np.random.default_rng(SEED).integers(n, size=(10000, n))
    effects = {}
    for v, metrics in contrasts_by_item[0].items():
        effects[v] = {}
        for key in metrics:
            values = np.array([r[v][key] for r in contrasts_by_item])
            lower = float(np.quantile(values[indices].mean(1), 0.05 / 8))
            effects[v][key] = dict(estimate=float(values.mean()), lower=lower, positive=lower > 0)
    means = {
        m: {v: np.mean([r[m][v] for r in by_question], axis=0).tolist() for v in VARIANTS}
        for m in by_question[0]
    }
    return dict(n=n, views_per_question=16, means=means, effects=effects)


def gate_audit(panel, items, v, depth, theta):
    scores = np.array([panel[v, k]["native"][depth - 1] for k in items])
    ok = np.array([panel[v, k]["choices"][depth - 1] == r["label"] for k, r in items.items()])
    exits = scores >= theta
    return dict(
        quantiles_05_50_95=np.quantile(scores, [0.05, 0.5, 0.95]).tolist(),
        ties=int(sum(scores == theta)),
        crossed=int(exits.sum()),
        correct_above=int(sum(ok & exits)),
        correct_below=int(sum(ok & ~exits)),
    )


def paired(panel, items, times=None):
    plans = arms() | {"source": ["bf16", "native", arms()["transfer"][2]]}
    plans.update({f"{v}{i}": [v, "fixed", i] for v in VARIANTS[:2] for i in range(1, 5)})
    obs = {a: arc.predict(panel, items, p) for a, p in plans.items()}
    ids = sorted(items)
    rows = [
        dict(
            id=k,
            label=items[k]["label"],
            bf16=panel["bf16", k]["choices"],
            loop=panel["loop", k]["choices"],
            b=obs["source"][k][0],
            t=obs["transfer"][k][0],
            r=obs["refit"][k][0],
        )
        for k in ids
    ]
    depths = [[r[field] for r in rows] for field in ("b", "t", "r")]
    correct = [[a == r["label"] for a in r["loop"]] for r in rows]
    moves = Counter(f"{r['b']}->{r['t']}" for r in rows)
    res = dict(
        n=len(items),
        transitions=dict(sorted(moves.items())),
        crossed=crossed(rows),
        allocation={
            key: decompose(correct, *depths, [items[k][key] for k in ids])
            for key in ("stratum", "block")
        },
        gates={
            v: {str(d): gate_audit(panel, items, v, d, plans["transfer"][2][d - 1]) for d in (2, 3)}
            for v in VARIANTS[:2]
        },
    )
    res["arms"] = {
        a: arc.summarize(items, obs[a], obs[p[0] + "4"], (times or {}).get(a))
        for a, p in plans.items()
        if a not in ("d3", "d4")
    }
    if times is not None:
        res["primary"] = transport(*depths[:2])
        res["vs_transfer"] = {
            a: arc.compare(items, obs, times, a, "transfer") for a in ("refit", "d3", "d4")
        }
        for d in (3, 4):
            res["arms"][f"loop{d}"] = arc.summarize(
                items, obs[f"d{d}"], obs["loop4"], times[f"d{d}"]
            )
    return res


def offline():
    from arc2_budget import ROOT

    # Preserve the ARC stop, the later protocol and the independently frozen design.
    for p in ["admission", "validation", "rotations", "test_summary"]:
        require((ROOT / f"{p}.json").is_file(), "Missing ARC summary")
    arc.score_test()
    panel = arc.traces(ROOT / "test", "test", arc.data.load("test"))
    items = {r["id"]: r for r in read(Path("data/arc.json"))["items"] if r["split"] == "test"}
    domains = Path("results/domains")
    require((domains / "test_summary.json").is_file(), "Missing domain summary")
    hashes = read(domains / "run.json")["sha256"]
    require(all(digest(path) == h for path, h in hashes.items()), "Domain evidence drift")
    return dict(domain_receipts=len(hashes), arc=paired(panel, items))


def audit(root, stage):
    out = OUT / stage
    verify(out)
    require(read(out / "inputs.json")["hashes"] == fingerprint(), "Source drift")
    expected = read(Path("results/extended/attempt-01/weights.json"))
    if stage == "test":
        expected.pop("rtn")
    else:
        span = read(out / "span.json")
        require(
            set(span) == set(VARIANTS) and all(0 <= x <= 0.001 for x in span.values()), "Span check"
        )
    require(read(out / "runtime.json")["weights"] == expected, "Weight mismatch")
    require(
        len(read(out / "oracle.json")) == 168 and max(read(out / "oracle.json").values()) < 0.02,
        "Real activation error",
    )
    early = read(out / "early.json")
    require(
        len(early) == 2 * len(expected)
        and all(x["calls"] == 24 * x["depth"] and x["error"] <= 0.001 for x in early),
        "Layer checks",
    )
    items = load(root, stage)
    if stage != "test":
        data = diagnostic_rows(out, items)
    if stage != "diagnostic":
        panel = validate_traces(lines(out / "standard-traces.jsonl"), items)
        times = timing_panel(lines(out / "times.jsonl"), items, arms(), panel, "transfer", 3)
    if stage == "diagnostic":
        return diagnostic(data, load(root, "keys")[stage])
    if stage == "test":
        gold = load(root, "keys")[stage]
        require(gold.keys() == items.keys(), "Missing key")
        return paired(panel, {k: dict(r, label=gold[k]) for k, r in items.items()}, times)
    return dict(verified=True, n=len(items))


if __name__ == "__main__":
    _, action, work = sys.argv
    obj = offline() if action == "offline" else audit(Path(work), action)
    if action != "offline":
        obj["receipt"] = digest(OUT / action / "freeze.json")
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{action}.json"
    if path.exists():
        require(obj == read(path), "Summary drift")
    else:
        write(path, obj)
    print(action, "verified", obj.get("primary", {}))
