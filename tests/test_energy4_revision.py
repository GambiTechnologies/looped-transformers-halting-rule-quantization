"""Black-box acceptance tests for revised schema-2 energy4_admission.assess."""

import json
from pathlib import Path

import pytest
from test_energy4_admission import _valid_record

from energy4_admission import assess

ARCHIVE = Path("results/energy4/s0/admission.json")


def _schema2_record(*, field_status=(0, 0)):
    rec = _valid_record()
    rec["schema"] = 2
    for window in rec["windows"]:
        for sample in window["samples"]:
            sample["field_ids"] = [186, 185]
            sample["query_status"] = 0
            sample["field_status"] = list(field_status)
            if list(field_status) == [0, 3]:
                sample["mean_mw"] = None
                sample["types"][1] = None
                sample["latency_us"][1] = None
                sample["nvml_us"][1] = None
    return rec


def test_legacy_record_remains_strict():
    assert assess(_valid_record()) == []
    legacy = _valid_record()
    legacy["windows"][0]["samples"][0]["mean_mw"] = None
    assert assess(legacy)


def test_archived_s0_receipt_still_rejected():
    receipt = json.loads(ARCHIVE.read_text())
    reasons = assess(receipt["record"])
    assert receipt["eligible"] is False
    assert reasons == receipt["failures"] and reasons


def test_schema2_both_fields_supported_is_eligible():
    assert assess(_schema2_record(field_status=[0, 0])) == []


def test_schema2_a100_field185_not_supported_is_eligible():
    assert assess(_schema2_record(field_status=[0, 3])) == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("mean_mw", 0),
        ("mean_mw", 249_000),
        ("types", [1, 1]),
        ("latency_us", [250, 0]),
        ("nvml_us", [1_700_000_000_000_000, 1_699_999_999_999_500]),
    ],
)
def test_schema2_status3_rejects_imputed_field185_values(key, value):
    rec = _schema2_record(field_status=[0, 3])
    rec["windows"][0]["samples"][0][key] = value
    assert assess(rec)


def test_schema2_status3_rejects_non_a100():
    rec = _schema2_record(field_status=[0, 3])
    rec["identity"]["gpu"] = "NVIDIA L40S"
    assert assess(rec)


@pytest.mark.parametrize("bad_schema", [1, 3, "2", True, None])
def test_unknown_or_malformed_schema_rejected(bad_schema):
    rec = _schema2_record(field_status=[0, 0])
    rec["schema"] = bad_schema
    assert assess(rec)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("field_ids"),
        lambda s: s.update(field_ids=[185, 186]),
        lambda s: s.update(field_ids=[186]),
        lambda s: s.pop("query_status"),
        lambda s: s.update(query_status=3),
        lambda s: s.update(query_status=1),
        lambda s: s.update(query_status=True),
        lambda s: s.pop("field_status"),
        lambda s: s.update(field_status=[0]),
        lambda s: s.update(field_status=[3, 0]),
        lambda s: s.update(field_status=[3, 3]),
        lambda s: s.update(field_status=[0, 1]),
        lambda s: s.update(field_status=[0, True]),
    ],
)
def test_schema2_malformed_or_nonzero_field_metadata_rejected(mutate):
    rec = _schema2_record(field_status=[0, 0])
    mutate(rec["windows"][0]["samples"][0])
    assert assess(rec)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("mean_mw", None),
        ("types", [1, None]),
        ("latency_us", [250, None]),
        ("nvml_us", [1_700_000_000_000_000, None]),
    ],
)
def test_schema2_status0_rejects_none_field185_values(key, value):
    rec = _schema2_record(field_status=[0, 0])
    rec["windows"][0]["samples"][0][key] = value
    assert assess(rec)


def test_schema2_inconsistent_availability_across_windows_rejected():
    rec = _schema2_record(field_status=[0, 0])
    for sample in rec["windows"][1]["samples"]:
        sample["field_status"] = [0, 3]
        sample["mean_mw"] = None
        sample["types"][1] = None
        sample["latency_us"][1] = None
        sample["nvml_us"][1] = None
    assert assess(rec)


def test_schema2_inconsistent_availability_within_window_rejected():
    rec = _schema2_record(field_status=[0, 3])
    s = rec["windows"][0]["samples"][1]
    s["field_status"] = [0, 0]
    s["mean_mw"] = 249_000
    s["types"][1] = 1
    s["latency_us"][1] = 250
    s["nvml_us"][1] = s["nvml_us"][0] - 500
    assert assess(rec)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: [
            s.update(nvml_us=[1_700_000_000_000_000, None]) for s in r["windows"][0]["samples"]
        ],
        lambda r: r["windows"][0]["samples"][1].update(mw=0),
        lambda r: r["windows"][0]["samples"][1].update(types=[0, None]),
        lambda r: r["windows"][0]["end"].__setitem__(1, r["windows"][0]["start"][1]),
        lambda r: r["windows"][0]["samples"][1].update(pids=[9999]),
        lambda r: r["windows"][0]["samples"][1].update(temp=85),
        lambda r: r["windows"][0]["samples"][1].update(limit=300_000),
        lambda r: r["windows"][0]["samples"][1].update(reasons=0x20),
        lambda r: r["cpu"].update(after_us=r["cpu"]["before_us"]),
    ],
)
def test_schema2_status3_still_enforces_power_energy_pid_health_cpu(mutate):
    rec = _schema2_record(field_status=[0, 3])
    mutate(rec)
    assert assess(rec)
