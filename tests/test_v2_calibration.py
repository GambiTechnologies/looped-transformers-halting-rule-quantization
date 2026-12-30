"""CPU-only contracts for the future V2 calibration and replay helpers."""

import copy
import random

import pytest


def metrics(ms, correct=(1, 1, 1, 1)):
    return {f"d{i}": {"ms": t, "correct": c} for i, (t, c) in enumerate(zip(ms, correct), 1)}


@pytest.mark.parametrize(
    "times,hits,target,fixed,mix",
    [
        ([97, 103, 80, 120], [4, 5, 99, 99], 100, 2, (1, 2, 0.5)),
        ([98, 102, 80, 120], [5, 5, 0, 0], 100, 1, (1, 2, 0.5)),
        ([70, 80, 120, 130], [9, 1, 2, 0], 100, 3, (2, 3, 0.5)),
        ([130, 110, 90, 70], [0, 1, 2, 0], 100, 3, (2, 3, 0.5)),
        ([80, 80, 120, 90], [0, 1, 2, 3], 100, 4, (2, 3, 0.5)),
        ([40, 60, 60, 70], [0, 1, 2, 0], 100, 4, None),
        ([70, 70, 40, 30], [1, 2, 0, 0], 100, 2, None),
    ],
)
def test_fixed_controls_selection_and_brackets(times, hits, target, fixed, mix):
    from v2_calibrate import fixed_controls

    result = fixed_controls(metrics(times, hits), target)
    assert result["fixed"] == fixed
    if mix is None:
        assert result["mix"] is None
    else:
        assert result["mix"]["low"] == mix[0]
        assert result["mix"]["high"] == mix[1]
        assert result["mix"]["fraction"] == pytest.approx(mix[2])


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_fixed_controls_invalid_ms(bad):
    from v2_calibrate import fixed_controls

    m = metrics([10, 20, 30, 40])
    m["d2"]["ms"] = bad
    with pytest.raises(ValueError):
        fixed_controls(m, 25)
    with pytest.raises(ValueError):
        fixed_controls(metrics([10, 20, 30, 40]), bad)


def test_fixed_controls_missing_depth():
    from v2_calibrate import fixed_controls

    m = metrics([10, 20, 30, 40])
    del m["d3"]
    with pytest.raises(ValueError):
        fixed_controls(m, 25)


@pytest.mark.parametrize("fraction", [0, 1, 2.5 / 900, 3.5 / 900, 0.42])
def test_mixture_permutation_and_even_rounding(fraction):
    from v2_calibrate import mixture

    ids = [f"id-{i:04}" for i in range(899, -1, -1)]
    shuffled = sorted(ids)
    random.Random("23123-v2-mix").shuffle(shuffled)
    deeper = set(shuffled[: round(900 * fraction)])
    assert mixture(ids, {"low": 2, "high": 3, "fraction": fraction}) == {
        k: 3 if k in deeper else 2 for k in ids
    }


@pytest.mark.parametrize("kind", ["short", "duplicate", "nonadjacent", "outside", "nan", "inf"])
def test_mixture_rejects_invalid_inputs(kind):
    from v2_calibrate import mixture

    ids = [str(i) for i in range(900)]
    mix = {"low": 2, "high": 3, "fraction": 0.5}
    if kind == "short":
        ids.pop()
    if kind == "duplicate":
        ids[-1] = ids[0]
    if kind == "nonadjacent":
        mix["high"] = 4
    if kind == "outside":
        mix["fraction"] = 1.01
    if kind == "nan":
        mix["fraction"] = float("nan")
    if kind == "inf":
        mix["fraction"] = float("inf")
    with pytest.raises(ValueError):
        mixture(ids, mix)


def cost_panel():
    dev = {str(i): {"tokens": i + 1} for i in range(8)}
    rows = [
        {"id": k, "arm": f"{kind}{d}", "ms": float(int(k) + d + (10 if kind == "fixed" else 0))}
        for k in dev
        for kind in ("gate", "fixed")
        for d in range(1, 5)
    ]
    return dev, rows


def test_costs_quartile_means_match_arc_policy():
    from v2_calibrate import costs
    from arc_policy import dev_costs

    dev, rows = cost_panel()
    legacy_rows = [dict(r, arm=f"{v}_{r['arm']}") for r in rows for v in ("bf16", "loop")]
    expected = dev_costs(dev, legacy_rows)
    result = costs(dev, rows, "loop")
    assert result["cuts"] == expected["cuts"]
    assert result["costs"] == {k: v for k, v in expected["costs"].items() if k.startswith("loop_")}


@pytest.mark.parametrize("kind", ["duplicate", "missing", "nan", "empty_bin"])
def test_costs_reject_invalid_panel(kind):
    from v2_calibrate import costs

    dev, rows = cost_panel()
    if kind == "duplicate":
        rows.append(dict(rows[0]))
    if kind == "missing":
        rows.pop()
    if kind == "nan":
        rows[0]["ms"] = float("nan")
    if kind == "empty_bin":
        for p in dev.values():
            p["tokens"] = 1
    with pytest.raises(ValueError):
        costs(dev, rows, "loop")


def trace_row(k):
    return dict(
        id=k,
        variant="loop",
        native=[0.1, 0.3, 0.7, 1.0],
        margin=[0.1, 0.2, 0.3, 0.4],
        kl=[None, 0.1, 0.2, 0.3],
        top=[10, 11, 12, 13],
        choices=[0, 1, 2, 3],
        options=[[1 if i == j else 0 for i in range(4)] for j in range(4)],
    )


def test_trace_map_preserves_complete_rows():
    from v2_runtime import trace_map

    problems = {"a": {"label": 0, "block": 0}, "b": {"label": 1, "block": 0}}
    rows = [trace_row(k) for k in problems]
    rows[0]["extra"] = "preserved"
    assert trace_map(rows, problems, "loop") == {("loop", r["id"]): r for r in rows}


@pytest.mark.parametrize(
    "kind", ["duplicate", "missing", "unknown", "variant", "options", "choice", "nan", "malformed"]
)
def test_trace_map_rejects_invalid_rows(kind):
    from v2_runtime import trace_map

    problems = {"a": {"label": 0, "block": 0}, "b": {"label": 1, "block": 0}}
    rows = [trace_row(k) for k in problems]
    if kind == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    if kind == "missing":
        rows.pop()
    if kind == "unknown":
        rows[0]["id"] = "unknown"
    if kind == "variant":
        rows[0]["variant"] = "other"
    if kind == "options":
        rows[0]["options"][0] = [1, 2]
    if kind == "choice":
        rows[0]["choices"][0] = 1
    if kind == "nan":
        rows[0]["margin"][0] = float("nan")
    if kind == "malformed":
        del rows[0]["kl"]
    with pytest.raises(ValueError):
        trace_map(rows, problems, "loop")


def timing_panel():
    from arc_study import schedule
    from arc_policy import replay

    problems = {"a": {"label": 0, "block": 0}, "b": {"label": 1, "block": 1}}
    plans = {"one": ["loop", "fixed", 1], "gate": ["loop", "native", [2, 0.2, 0.8]]}
    traces = {("loop", k): trace_row(k) for k in problems}
    rows = []
    for rep, k, arm in schedule(problems, plans, 2, "panel"):
        depth, choice, top = replay(traces["loop", k], plans[arm])
        rows.append(
            dict(id=k, arm=arm, repeat=rep, depth=depth, choice=choice, top=top, ms=1.0 + rep)
        )
    return problems, plans, traces, rows


def test_replay_times_matches_summary():
    from v2_runtime import replay_times
    from arc_policy import summarize

    problems, plans, traces, rows = timing_panel()
    assert replay_times(rows, problems, plans, traces, "panel", 2) == summarize(
        rows, problems, plans, 2
    )


@pytest.mark.parametrize(
    "kind", ["order", "missing", "extra", "depth", "choice", "top", "zero", "nan", "inf"]
)
def test_replay_times_rejects_invalid_measurements(kind):
    from v2_runtime import replay_times

    problems, plans, traces, rows = timing_panel()
    if kind == "order":
        rows[0], rows[1] = rows[1], rows[0]
    if kind == "missing":
        rows.pop()
    if kind == "extra":
        rows.append(dict(rows[-1]))
    if kind in ("depth", "choice", "top"):
        rows[0][kind] += 1
    if kind == "zero":
        rows[0]["ms"] = 0
    if kind == "nan":
        rows[0]["ms"] = float("nan")
    if kind == "inf":
        rows[0]["ms"] = float("inf")
    with pytest.raises(ValueError):
        replay_times(rows, problems, plans, traces, "panel", 2)
