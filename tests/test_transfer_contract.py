"""Observable invariants of the independent transfer experiment."""

import pytest


def test_display_label_and_content_are_independent():
    from transfer_data import answer_index, views
    from arc_data import render

    choices = ["red", "green", "blue", "yellow"]
    cells = {(c, shift): text for c, shift, text in views("Which?", choices)}
    assert len(cells) == 16
    assert cells[0, 0] == render("Which?", choices)
    for gold in range(4):
        seen = set()
        for (c, shift), text in cells.items():
            pairs = [line.split(". ") for line in text.splitlines()[-5:-1]]
            assert [s for s, _ in pairs] == list("ABCD"[shift:] + "ABCD"[:shift])
            assert [a for _, a in pairs] == choices[c:] + choices[:c]
            slot = next(i for i, (_, a) in enumerate(pairs) if a == choices[gold])
            label = answer_index(gold, c, shift)
            assert pairs[slot][0] == "ABCD"[label]
            seen.add((slot, label))
        assert len(seen) == 16


def test_sample_floor_and_complete_blocks():
    from transfer_data import test_size

    with pytest.raises(ValueError):
        test_size(749)
    assert [test_size(n) for n in [750, 789, 900, 995]] == [750, 780, 900, 900]


def test_allocation_separates_histogram_from_question_association():
    from transfer_stats import allocation

    # In group a each question benefits only at the assigned depth. Both miss at the mean.
    correct = [[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
    group = ["a", "a", "b"]
    observed = allocation(correct, [2, 4, 3], group)
    assert observed["actual"] == 3
    assert observed["random"] == 2
    assert observed["adjacent"] == 1
    reversed_pair = allocation(correct, [4, 2, 3], group)
    assert reversed_pair["actual"] == 1
    assert reversed_pair["random"] == 2
    assert reversed_pair["adjacent"] == 1
    assert allocation(correct[:2], [2, 3], group[:2])["adjacent"] == 0.5
    for bad in ([1, 4, 3], [2, 3], [2, 3, 5]):
        with pytest.raises(ValueError):
            allocation(correct, bad, group)
    with pytest.raises(ValueError):
        allocation([[1, 0, 1, 2]], [4], ["a"])


def test_paired_transport_preserves_identical_decisions():
    from transfer_stats import transport

    decisions = [2, 3, 2, 4] * 20
    unchanged = transport(decisions, decisions)
    assert unchanged["drop"] == 0
    assert list(unchanged["ci"]) == [0, 0]
    assert not unchanged["passes"]
    improved = transport(decisions, [3] * len(decisions))
    assert improved["drop"] == 0.5 and improved["passes"]
    assert 0.1 < improved["ci"][0] < 0.5 < improved["ci"][1]
    assert not transport([3] * len(decisions), decisions)["passes"]
    for bad in ([], [2], [4, 1]):
        with pytest.raises(ValueError):
            transport(bad, [3, 2])
