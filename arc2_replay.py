"""Coverage, timing and schedule checks for both collection and offline verification."""

from collections import defaultdict
from hashlib import sha256
from math import isfinite
from statistics import median
import json

import arc_policy as policy
from arc_study import schedule


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_traces(rows, problems):
    traces = {}
    expected = {(v, k) for v in policy.VARIANTS for k in problems}
    for r in rows:
        key = (r["variant"], r["id"])
        require(key in expected, "Repeated or unknown trace")
        expected.remove(key)
        require(
            all(
                len(r[name]) == 4
                for name in ("native", "margin", "kl", "top", "options", "choices")
            ),
            "Missing loop",
        )
        require(
            all(0 <= x <= 1.01 for x in r["native"])
            and all(isfinite(x) and x >= 0 for x in r["margin"]),
            "Score range",
        )
        require(
            all(type(t) is int and t >= 0 for t in r["top"])
            and r["kl"][0] is None
            and all(isfinite(x) for x in r["kl"][1:]),
            "Bad token or KL",
        )
        for scores, c in zip(r["options"], r["choices"]):
            require(
                len(scores) == 4
                and all(isfinite(x) for x in scores)
                and scores.index(max(scores)) == c,
                "Option mismatch",
            )
        traces[key] = r
    require(not expected, "Incomplete trace panel")
    return traces


def timing_panel(rows, problems, arms, traces, name, repeats):
    times = {arm: defaultdict(list) for arm in arms}
    order = schedule(problems, arms, repeats, name)
    for row, (rep, k, arm) in zip(rows, order, strict=True):
        require((row["repeat"], row["id"], row["arm"]) == (rep, k, arm), "Unexpected timing order")
        v = arms[arm][0]
        require(
            policy.replay(traces[v, k], arms[arm]) == (row["depth"], row["choice"], row["top"]),
            "Trace/live discrepancy",
        )
        ms = row["ms"]
        require(type(ms) in (float, int) and 0 < ms < float("inf"), "Invalid timing")
        times[arm][k].append(ms)
    return {a: {k: median(xs) for k, xs in panel.items()} for a, panel in times.items()}


def test_panels(problems, design):
    blocks = set(design["secondary_blocks"])
    panel = {k: p for k, p in problems.items() if p["block"] in blocks}
    rest = {k: p for k, p in problems.items() if k not in panel}
    require(len(panel) == 600 and len(rest) == 2400, "Secondary panel mismatch")
    yield "primary", rest, design["primary"]
    yield "secondary", panel, design["primary"] | design["controls"]


def design_for(problems, decision):
    design = policy.test_design(
        problems, decision["selected"], decision["stages"]["loop"]["metrics"]
    )
    hashes = {}
    for name, subset, arms in test_panels(problems, design):
        h = sha256()
        for entry in schedule(subset, arms, 3, name):
            h.update(json.dumps(entry).encode() + b"\n")
        hashes[name] = h.hexdigest()
    return dict(design, schedule=hashes)
