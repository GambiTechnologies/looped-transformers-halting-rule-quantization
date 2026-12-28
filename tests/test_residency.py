import copy

import pytest

from residency import parse, select

APPROVED = "https://example.org/contest-2026"
SOURCES = {APPROVED: "2026-01-19"}


def _row(
    stable_id="p-1",
    level=1,
    source_url=APPROVED,
    source_year="2026",
    problem="What is 2 + 2?",
    answer="4",
):
    return {
        "stable_id": stable_id,
        "level": level,
        "source_url": source_url,
        "source_year": source_year,
        "problem": problem,
        "answer": answer,
    }


@pytest.mark.parametrize("stop", ["eos", "newline"])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0", 0),
        ("-0", 0),
        ("42", 42),
        ("  -007\t ", -7),
        ("+00000000000000000005", 5),
        ("12345678901234567890", 12345678901234567890),
    ],
)
def test_parse_valid(stop, text, expected):
    assert parse(text, stop) == expected


@pytest.mark.parametrize("text", ["0", "42", "  +007 "])
def test_parse_rejects_limit_even_when_valid(text):
    assert parse(text, "limit") is None


@pytest.mark.parametrize("stop", ["eos", "newline"])
@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "+",
        "-",
        "+ 1",
        "1" * 21,
        "3.0",
        "3.14",
        "42 because",
        "Answer: 42",
        "1,000",
        "1_000",
        "\u0661\u0662",
        "\uff11\uff12",
        "\u00b2",
    ],
)
def test_parse_rejects_invalid_text(stop, text):
    assert parse(text, stop) is None


def test_select_filters_sorts_and_preserves_rows():
    keep_b = _row(stable_id="b", level=2, problem="Problem B", answer="+05")
    keep_a = _row(stable_id="a", level=1, problem="Problem A", answer="-12")
    rows = [
        keep_b,
        _row(stable_id="skip-lvl", level=3, problem="Other level", answer="not-a-number"),
        _row(stable_id="skip-src", level=1, source_url=APPROVED + "/", problem="Trailing slash"),
        _row(
            stable_id="skip-http",
            level=2,
            source_url="http://example.org/contest-2026",
            problem="Wrong scheme",
        ),
        keep_a,
    ]
    expected = [copy.deepcopy(keep_a), copy.deepcopy(keep_b)]
    result = select(rows, SOURCES)
    assert result == expected


@pytest.mark.parametrize("bad_date", ["2026-01-18", "2026-01-17", "2026-13-01", "not-a-date", ""])
def test_select_rejects_bad_cutoff_dates(bad_date):
    with pytest.raises(ValueError):
        select([_row()], {APPROVED: bad_date})


@pytest.mark.parametrize("bad_year", [2026, "2025", "2027", ""])
def test_select_rejects_bad_source_year(bad_year):
    with pytest.raises(ValueError):
        select([_row(source_year=bad_year)], SOURCES)


def test_select_rejects_duplicates_in_selected_data():
    dup_id = [_row(stable_id="dup", problem="P1"), _row(stable_id="dup", problem="P2")]
    with pytest.raises(ValueError):
        select(dup_id, SOURCES)

    dup_prob = [_row(stable_id="a", problem="Same"), _row(stable_id="b", problem="Same")]
    with pytest.raises(ValueError):
        select(dup_prob, SOURCES)


@pytest.mark.parametrize("bad_answer", ["", "3.5", "1,000", "seven", "\u0664\u0662"])
def test_select_rejects_malformed_string_answers(bad_answer):
    with pytest.raises(ValueError):
        select([_row(answer=bad_answer)], SOURCES)


def test_select_rejects_empty_selection():
    with pytest.raises(ValueError):
        select([], SOURCES)

    only_skipped = [
        _row(stable_id="s1", level=3, problem="P1"),
        _row(stable_id="s2", source_url=APPROVED + "?x=1", problem="P2"),
    ]
    with pytest.raises(ValueError):
        select(only_skipped, SOURCES)


def test_repeat_is_a_check_not_a_second_answer():
    from residency import score

    row = dict(
        id="p-1", input_tokens=1, tokens=[2, 3], stop="newline", line="4", first_ms=1, total_ms=3
    )
    receipt = dict(eos=[0], passes=[[row], [dict(row, total_ms=5)]])
    result = score(receipt, [_row()])
    assert result["correct_ids"] == ["p-1"] and result["n"] == 1
    assert result["total_ms"] == 4
    assert result["total_ms_interval"] == [4, 4]
    receipt["passes"][1][0]["tokens"] = [1, 3]
    with pytest.raises(ValueError):
        score(receipt, [_row()])
    receipt["passes"] = [[row], []]
    with pytest.raises(ValueError):
        score(receipt, [_row()])


def test_unparseable_completion_is_counted_as_an_error():
    from residency import score

    row = dict(
        id="p-1",
        input_tokens=1,
        tokens=[2, 3],
        stop="newline",
        line="I think 4",
        first_ms=1,
        total_ms=3,
    )
    result = score(dict(eos=[0], passes=[[row], [row]]), [_row()])
    assert result["accuracy"] == 0 and result["invalid"] == 1 and result["n"] == 1


def test_bad_download_is_never_installed_and_can_retry(tmp_path, monkeypatch):
    import hashlib
    from unittest.mock import MagicMock
    from residency import fetch

    dest = tmp_path / "model"
    get = MagicMock()
    monkeypatch.setattr("requests.get", get)
    get.return_value.__enter__.return_value.iter_content.return_value = [b"model"]
    with pytest.raises(ValueError):
        fetch(dest, "https://example.org", "0" * 64)
    assert not list(tmp_path.iterdir())
    fetch(dest, "https://example.org", hashlib.sha256(b"model").hexdigest())
    assert dest.read_bytes() == b"model"


def test_report_rejects_relaxed_execution(tmp_path):
    import json
    from pathlib import Path
    import residency

    manifest = json.loads(residency.MANIFEST.read_bytes())
    receipt = dict(
        model="ouro",
        revision=manifest["models"]["ouro"]["revision"],
        manifest=residency.digest(residency.MANIFEST),
        runner=residency.digest(Path(residency.__file__)),
        deterministic=True,
        cublas_workspace=":4096:8",
        parameters=1,
        resident=2,
        reserved=2,
        peak=2,
        peak_reserved=2,
    )
    for change in (dict(deterministic=False), dict(cublas_workspace="")):
        (tmp_path / "ouro.json").write_text(json.dumps(receipt | change))
        with pytest.raises(ValueError, match="protocol discrepancy"):
            residency.report(tmp_path, manifest, [])
