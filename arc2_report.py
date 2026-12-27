"""Offline reconstruction. The fit path does not read test keys or test prompts."""

from collections import Counter, defaultdict
from math import comb
from statistics import mean
import sys

import arc_policy as policy
import arc2_data as data
from arc_stats import estimate
from arc_cross import crossed
from arc2_diagnostics import diagnostics
from arc2_budget import ROOT, DEV, FIT, read, verify, DEV_SHA
from arc2_selection import select
from arc2_study import fingerprint
from arc2_replay import lines, timing_panel, validate_traces, require, design_for, test_panels
from data import digest, SEED
from run import write


def save(name, obj):
    path = ROOT / f"{name}.json"
    if path.exists():
        require(read(path) == obj, f"Changed summary {path}")
    else:
        write(path, obj)


def check_stage(folder):
    verify(folder)
    require(read(folder / "inputs.json")["hashes"] == fingerprint(), "Protocol drift")
    require(read(folder / "weights.json") == read(DEV / "weights.json"), "Weight drift")
    errors = read(folder / "oracle.json")
    require(len(errors) == 168 and all(0 <= e < 0.02 for e in errors.values()), "Packed error")
    early = read(folder / "early.json")
    require(
        len(early) == 4
        and {(r["variant"], r["depth"]) for r in early}
        == {(v, d) for v in policy.VARIANTS for d in (2, 3)}
        and all(r["calls"] == 24 * r["depth"] and 0 <= r["error"] <= 0.001 for r in early),
        "Gate mismatch",
    )
    for v in policy.VARIANTS:
        checks = read(folder / f"parity-{v}.json")
        require(checks == read(DEV / f"parity-{v}.json"), "Debug parity drift")
    return read(folder / "runtime.json")["calls"]


def traces(folder, name, items):
    return validate_traces(lines(folder / f"{name}-traces.jsonl"), items)


def summarize(items, obs, full, times=None):
    ids = sorted(items)
    n = len(ids)
    correct = [obs[k][1] == items[k]["label"] for k in ids]
    reference = [full[k][1] == items[k]["label"] for k in ids]
    harm = sum(b and not a for a, b in zip(correct, reference))
    benefit = sum(a and not b for a, b in zip(correct, reference))
    require(sum(reference) - sum(correct) == harm - benefit, "Regret identity")
    tokens = read(data.AUDIT)["choice_ids"]
    depths = [obs[k][0] for k in ids]
    return dict(
        n=n,
        correct=sum(correct),
        accuracy=sum(correct) / n,
        harmful=harm,
        beneficial=benefit,
        regret=(harm - benefit) / n,
        conditional_harm=harm / sum(reference) if any(reference) else None,
        greedy_valid=sum(obs[k][2] in tokens for k in ids),
        greedy_correct=sum(obs[k][2] == tokens[items[k]["label"]] for k in ids),
        changed_options=sum(obs[k][1] != full[k][1] for k in ids),
        depths=[depths.count(d) for d in range(1, 5)],
        mean_depth=mean(depths),
        ms=mean(times[k] for k in ids) if times is not None else None,
    )


def predict(panel, items, plan):
    return {k: policy.replay(panel[plan[0], k], plan) for k in items}


def groups(items):
    yield "all", items
    for s in ("Easy", "Challenge"):
        yield s, {k: p for k, p in items.items() if p["stratum"] == s}


def verify_fit():
    require(digest(DEV / "freeze.json") == DEV_SHA, "Original freeze changed")
    verify(DEV)
    calls = check_stage(FIT)
    cal, val = data.load("fit"), data.load("val")
    fit = traces(FIT, "fit", cal)
    validation = traces(FIT, "val", val)
    observed = {}

    def measure(v, plans):
        rows = lines(FIT / f"{v}-times.jsonl")
        times = timing_panel(rows, val, plans, validation, v, 2)
        full = predict(validation, val, [v, "fixed", 4])
        options = {a: predict(validation, val, plan) for a, plan in plans.items()}
        observed[v] = {
            s: {a: summarize(items, pred, full, times[a]) for a, pred in options.items()}
            for s, items in groups(val)
        }
        return rows

    decision = select(cal, val, fit, read(DEV / "costs.json"), measure)
    require(decision == read(FIT / "decision.json"), "Selection changed")
    require(
        calls == 8400 + 1200 * sum(len(r["plans"]) for r in decision["stages"].values()),
        "Fit calls",
    )
    require((FIT / "design.json").exists() == decision["go"], "Missing or unexpected design")
    if decision["go"]:
        require(
            design_for(data.load("schedule"), decision) == read(FIT / "design.json"),
            "Assignment drift",
        )
    panels = [validation] + [traces(FIT, f"order{j}", val) for j in (1, 2, 3)]
    diag = diagnostics(val, panels, read(data.AUDIT)["choice_ids"])
    save("validation", observed)
    save("rotations", diag)
    print("Validation", decision.get("reason", "admitted"), "diagnostics", diag["effects"])
    if decision["go"]:
        save("admission", dict(fit=digest(FIT / "freeze.json"), verified=True))
    else:
        require(
            not (ROOT / "test").exists() and not (ROOT / "admission.json").exists(),
            "Test after stop",
        )
    return decision


def upper(count, n):
    """One-sided Clopper-Pearson upper bound, alpha=.05/4. Used for sparse events."""
    if count == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(count + 1))
        if cdf > 0.0125:
            lo = p
        else:
            hi = p
    return hi


def sparse_interval(rows):
    groups = defaultdict(Counter)
    for r in rows:
        groups[r["stratum"]][int(r["a"]) - int(r["b"])] += 1
    return [
        sign * sum(g.total() * upper(g[sign], g.total()) for g in groups.values()) / len(rows)
        for sign in (-1, 1)
    ]


def conclusion(effect, exact):
    if not effect["matched"]:
        return "unmatched"
    lo, hi = effect["gain_ci"]
    if exact is not None:
        lo = min(lo, exact[0])
        hi = max(hi, exact[1])
    if lo > 0.02 and effect["ratio"] <= 1:
        return "useful improvement"
    if hi < -0.02:
        return "harm above two points"
    if hi < 0.02:
        return "within two points" if lo > -0.02 else "gain below two points"
    return "uncertain"


def compare(items, obs, times, a, b):
    rows = [
        dict(
            id=k,
            block=p["block"],
            stratum=p["stratum"],
            a=obs[a][k][1] == p["label"],
            b=obs[b][k][1] == p["label"],
            ms_a=times[a][k],
            ms_b=times[b][k],
        )
        for k, p in items.items()
    ]
    effect = estimate(rows, SEED)
    exact = sparse_interval(rows) if effect["wins"] + effect["losses"] < 20 else None
    return dict(**effect, sparse_interval=exact, interpretation=conclusion(effect, exact))


def score_test():
    folder = ROOT / "test"
    require(verify_fit()["go"] and check_stage(folder) == 42000, "No completed admitted test")
    design = read(FIT / "design.json")
    inputs = data.load("test")
    panel = traces(folder, "test", inputs)
    times = defaultdict(dict)
    for name, subset, plans in test_panels(inputs, design):
        measured = timing_panel(
            lines(folder / f"{name}-times.jsonl"), subset, plans, panel, name, 3
        )
        for a, v in measured.items():
            times[a].update(v)
    # The first join of predictions to historical test labels occurs here.
    gold = {p["id"]: p["label"] for p in read(data.arc.MANIFEST)["items"] if p["split"] == "test"}
    require(gold.keys() == inputs.keys(), "Key coverage")
    items = {k: dict(p, label=gold[k]) for k, p in inputs.items()}
    arms = design["primary"] | design["controls"]
    obs = {a: predict(panel, items, x) for a, x in arms.items()}
    if design["mix"] is not None:
        obs["mix"] = {k: obs[a][k] for k, a in design["mix"].items()}
        times["mix"] = {k: times[a][k] for k, a in design["mix"].items() if k in times[a]}
    secondary = {k: items[k] for k in times["d3"]}
    result = {"closest": design["closest"], "primary": {}, "secondary": {}}
    for group, subset in groups(items):
        cross = crossed(
            [
                dict(
                    id=k,
                    label=p["label"],
                    bf16=panel["bf16", k]["choices"],
                    loop=panel["loop", k]["choices"],
                    b=obs["bf16_native"][k][0],
                    t=obs["transfer"][k][0],
                    r=obs["refit"][k][0],
                )
                for k, p in subset.items()
            ]
        )
        effect = compare(subset, obs, times, "refit", "transfer")
        require(effect["gain"] == cross["refit"]["gain"], "Paired gain")
        result["primary"][group] = dict(contrast=effect, crossed=cross)
    for kind, problems in (("primary", items), ("secondary", secondary)):
        for group, subset in groups(problems):
            block = result[kind].setdefault(group, {})
            block["arms"] = {
                a: summarize(
                    subset,
                    pred,
                    obs["bf16_full" if a.startswith("bf16") else "d4"],
                    times[a] if len(times[a]) == len(items) or kind == "secondary" else None,
                )
                for a, pred in obs.items()
            }
            if kind == "secondary":
                block["vs_transfer"] = {
                    a: compare(subset, obs, times, a, "transfer") for a in obs if a != "transfer"
                }
    save("test_summary", result)
    print("Primary", result["primary"]["all"]["contrast"])


if __name__ == "__main__":
    {"fit": verify_fit, "test": score_test}[sys.argv[1]]()
