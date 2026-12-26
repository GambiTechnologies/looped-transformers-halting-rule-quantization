import pytest

from confirm_report import panel, summarize_arm


def test_panel_requires_all_repeats_labels_and_fixed_depths():
    problems = {"a": dict(task="gsm", answer=2)}
    plans = {"gsm": {"bf16": [("fixed", 4)]}}
    row = dict(
        id="a",
        task="gsm",
        variant="bf16",
        rule="fixed",
        value=4,
        text="2",
        correct=True,
        ended=True,
        depths=[4, 4],
        ms=40,
    )
    rows = [dict(row, repeat=i) for i in range(3)]
    assert panel(rows, problems, plans, 3)["gsm", "bf16", "fixed", 4]["a"] == rows
    for bad in [
        dict(repeat=0),
        dict(depths=[3, 4]),
        dict(text="3"),
        dict(text="02"),
        dict(ms=0),
        dict(ms=True),
        dict(task="add"),
    ]:
        with pytest.raises(ValueError):
            panel(rows[:-1] + [dict(rows[-1], **bad)], problems, plans, 3)
    with pytest.raises(ValueError):
        panel(rows[:-1], problems, plans, 3)


def test_regret_signed_with_median_timings_and_published_sensitivity():
    def obs(correct, text):
        return [
            dict(ms=ms, text=text, ended=True, correct=correct, depths=[2]) for ms in (5, 6, 100)
        ]

    full = {"a": (True, 7), "b": (False, 8), "c": (True, 9)}
    groups = {"a": obs(False, "9"), "b": obs(True, "1"), "c": obs(False, "9")}
    problems = {k: dict(official=1 if k == "b" else 9) for k in groups}
    result = summarize_arm(groups, full, problems, {"a", "c"})
    assert result["regret"] == 1 / 3
    assert result["harmful"] == 2 and result["beneficial"] == 1
    assert result["ms"] == 6
    assert result["published_correct"] == 3 and result["undisputed_n"] == 1


def test_mixture_uses_assigned_generation_and_time():
    from confirm import RULES
    from confirm_report import task_results

    problems = {"a": {}, "b": {}}
    groups = {}
    chosen = {}
    for v in ("bf16", "loop"):
        chosen[v] = {"gsm": dict(budget=35, chosen=dict(fixed=3, native=1, margin=1))}
        for rule, d in [("fixed", i) for i in range(1, 5)] + [(r, 1) for r in RULES]:
            groups["gsm", v, rule, d] = {
                k: [dict(ms=d * 10, correct=k == "a" and d == 2, depths=[d], ended=True)]
                for k in problems
            }
    spec = dict(transfer=1, refit=1, common=1, nearest=2, mix={"a": 2, "b": 3})
    # The margin refit is close to both the transfer and the mixture, but the
    # mixture just misses the transfer target. Native keeps its threshold.
    for threshold, ms in [(1, 23.8), (2, 24.5)]:
        groups["gsm", "loop", "margin", threshold] = {
            k: [dict(ms=ms, correct=False, depths=[2], ended=True)] for k in problems
        }
    stats, pairs = task_results(
        "gsm",
        groups,
        chosen,
        {"gsm": dict(native=spec, margin=dict(spec, refit=2))},
        problems,
        set(),
    )
    mix = next(s for s in stats if s["arm"] == "native_mix")
    assert (mix["accuracy"], mix["ms"], mix["regret"]) == (0.5, 25, -0.5)
    assert pairs["loop/native_refit minus loop/native_transfer"]["gain"] == 0
    assert pairs["loop/native_refit minus loop/native_mix"]["losses"] == 1
    for rule, target in [("native", 10), ("margin", 23.8)]:
        for arm in ("transfer", "refit"):
            for comparator in ("mix", "nearest"):
                result = pairs[f"loop/{rule}_{arm} minus loop/{rule}_{comparator}"]
                assert result["target_ms"] == target
                assert result["within_5pct_of_reference"] == (
                    rule == "margin" and comparator == "mix"
                )
                assert result["matched"] is False


def test_pair_must_also_meet_transfer_target_and_mutual_tolerance():
    from confirm_report import matched

    assert matched(100, 105, 102)
    assert not matched(95, 100, 100)
    assert not matched(104, 106, 100)
    assert not matched(106, 104, 100)
