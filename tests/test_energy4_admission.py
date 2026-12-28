"""Black-box acceptance tests for energy4_admission.assess."""

import math

import pytest

from energy3_meter import Meter
from energy4_admission import AdmissionMeter, assess

PID = 4242
GIB = 1024**3
LIMIT_MW = 400_000


def _sample(t, nvml_us, *, pid=PID, mw=250_000, temp=55, limit=LIMIT_MW, reasons=0):
    return {
        "t": t,
        "read_s": 0.001,
        "mw": mw,
        "mean_mw": mw - 1_000,
        "nvml_us": [nvml_us, nvml_us - 500],
        "latency_us": [250, 250],
        "types": [1, 1],
        "util": 92,
        "temp": temp,
        "sm": 1410,
        "mem": 1593,
        "pstate": 0,
        "limit": limit,
        "reasons": reasons,
        "compute": [],
        "graphics": [],
        "pids": [pid],
    }


def _window(t0, energy_mj, us0):
    return {
        "start": [t0, energy_mj, t0 + 0.0005],
        "end": [t0 + 1.0, energy_mj + 250_000, t0 + 1.0005],
        "ticks": [],
        "samples": [
            _sample(t0 - 0.01, us0),
            _sample(t0 + 0.25, us0 + 250_000),
            _sample(t0 + 0.50, us0 + 250_000),  # repeat OK if advancing across window
            _sample(t0 + 1.01, us0 + 1_000_000),
        ],
    }


def _valid_record():
    return {
        "identity": {
            "gpu": "NVIDIA A100-SXM4-80GB",
            "driver": "550.144.03",
            "id_hash": "a" * 64,
            "limit_mw": LIMIT_MW,
        },
        "device_count": 1,
        "vram_bytes": 80 * GIB,
        "mig": [0, 0],
        "virtualization": 1,
        "cpu": {
            "before_us": 100_000,
            "after_us": 250_000,
            "quota": "400000 100000",
            "memory": "68719476736",
        },
        "clients_before": [],
        "pid": PID,
        "windows": [
            _window(1_000.0, 10_000_000, 1_700_000_000_000_000),
            _window(1_005.0, 11_000_000, 1_700_000_005_000_000),
        ],
    }


def test_valid_record_is_eligible():
    assert assess(_valid_record()) == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["identity"].update(gpu="NVIDIA L40S"),
        lambda r: r.update(device_count=2),
        lambda r: r.update(vram_bytes=77 * GIB),
        lambda r: r.update(mig=[1, 0]),
        lambda r: r.update(virtualization=2),
        lambda r: r.update(virtualization=0),
        lambda r: r["cpu"].update(after_us=r["cpu"]["before_us"]),
        lambda r: r["cpu"].update(quota=""),
        lambda r: r["cpu"].update(memory="   "),
        lambda r: r.update(clients_before=[999]),
    ],
)
def test_hardware_and_isolation_failures(mutate):
    rec = _valid_record()
    mutate(rec)
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["windows"].pop(),
        lambda r: r["windows"][0]["ticks"].append([1_000.5, 10_100_000, 1_000.501]),
        lambda r: r["windows"][0].update(samples=r["windows"][0]["samples"][:2]),
        lambda r: r["windows"][1]["start"].__setitem__(0, 1_000.5),
        lambda r: r["windows"][0]["end"].__setitem__(1, r["windows"][0]["start"][1]),
        lambda r: r["windows"][0]["samples"][2].update(t=r["windows"][0]["samples"][1]["t"]),
        lambda r: [s.update(nvml_us=[1_000_000, 1_000_000]) for s in r["windows"][0]["samples"]],
        lambda r: r["windows"][0]["samples"][0].update(nvml_us=[0, 0]),
    ],
)
def test_window_structure_and_energy_failures(mutate):
    rec = _valid_record()
    mutate(rec)
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["windows"][0]["samples"][1].update(pids=[]),
        lambda r: r["windows"][0]["samples"][1].update(pids=[9999]),
        lambda r: r["windows"][0]["samples"][1].update(pids=[PID, 9999]),
        lambda r: r["windows"][0]["samples"][1].update(compute=[9999]),
        lambda r: r["windows"][0]["samples"][1].update(graphics=[9999]),
    ],
)
def test_pid_and_client_visibility_failures(mutate):
    rec = _valid_record()
    mutate(rec)
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["windows"][0]["samples"][1].update(temp=85),
        lambda r: r["windows"][0]["samples"][1].update(limit=300_000),
        lambda r: r["windows"][0]["samples"][1].update(reasons=0x20),
    ],
)
def test_thermal_limit_and_throttle_failures(mutate):
    rec = _valid_record()
    mutate(rec)
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {},
        {"windows": "bad"},
        {"cpu": None, "identity": None},
    ],
)
def test_malformed_records_rejected_without_crash(bad):
    reasons = assess(bad)
    assert isinstance(reasons, list) and reasons


def test_missing_pids_key_rejected_without_crash():
    rec = _valid_record()
    del rec["windows"][0]["samples"][1]["pids"]
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


def test_errors_field_rejects_otherwise_valid_record():
    rec = _valid_record()
    rec["errors"] = ["client query failed"]
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


def test_max_cpu_quota_is_valid():
    rec = _valid_record()
    rec["cpu"]["quota"] = "max 100000"
    assert assess(rec) == []


def test_missing_cpu_quota_rejected():
    rec = _valid_record()
    del rec["cpu"]["quota"]
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["windows"][0]["samples"][1].update(mw=math.nan),
        lambda r: r["windows"][0]["samples"][1].pop("mw"),
        lambda r: r["windows"][0]["samples"][1].update(mw=0),
    ],
)
def test_invalid_power_readings_rejected(mutate):
    rec = _valid_record()
    mutate(rec)
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


def test_energy_reset_between_windows_rejected():
    rec = _valid_record()
    rec["windows"][1]["start"][1] = 5_000_000
    rec["windows"][1]["end"][1] = 5_250_000
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: [
            s.update(nvml_us=[1_700_000_000_000_000, s["nvml_us"][1]])
            for s in r["windows"][0]["samples"]
        ],
        lambda r: [
            s.update(nvml_us=[s["nvml_us"][0], 1_699_999_999_999_500])
            for s in r["windows"][0]["samples"]
        ],
        lambda r: [
            s.update(nvml_us=[1_700_000_000_123_456, s["nvml_us"][1] - 10_000])
            for s in r["windows"][0]["samples"]
        ],
    ],
)
def test_per_field_stale_nvml_timestamp_rejected(mutate):
    rec = _valid_record()
    mutate(rec)
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["windows"][0]["samples"][0].update(t=r["windows"][0]["start"][0] + 0.01),
        lambda r: r["windows"][0]["samples"][-1].update(t=r["windows"][0]["end"][0] - 0.01),
    ],
)
def test_samples_not_bracketing_counters_rejected(mutate):
    rec = _valid_record()
    mutate(rec)
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["windows"][0]["samples"][1].update(mw=-1),
        lambda r: r["windows"][0]["samples"][1].update(mw="bad"),
        lambda r: r["windows"][0]["samples"][1].update(temp=-1),
        lambda r: r["windows"][0]["samples"][1].update(read_s=-0.001),
        lambda r: r["windows"][0]["samples"][1].update(latency_us=[-1, 250]),
        lambda r: r["windows"][0]["samples"][1].update(nvml_us="bad"),
        lambda r: r["windows"][0]["start"].__setitem__(1, -100),
    ],
)
def test_malformed_and_negative_readings_rejected(mutate):
    rec = _valid_record()
    mutate(rec)
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["identity"].update(gpu="NVIDIA H100-SXM5-80GB"),
        lambda r: r["identity"].update(id_hash="short"),
        lambda r: r["identity"].update(id_hash="z" * 64),
        lambda r: r["identity"].pop("id_hash"),
        lambda r: r["identity"].update(driver=""),
        lambda r: r["identity"].update(limit_mw=0),
    ],
)
def test_invalid_device_identity_rejected(mutate):
    rec = _valid_record()
    mutate(rec)
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


def test_partial_window_preserved_when_workload_raises(monkeypatch):
    sample = _sample(1_000.0, 1_700_000_000_000_000)
    sample.pop("pids")
    counter = [1_000.0, 10_000_000, 1_000.0005]
    monkeypatch.setattr(Meter, "sample", lambda self: dict(sample))
    monkeypatch.setattr(Meter, "counter", lambda self: list(counter))
    monkeypatch.setattr(AdmissionMeter, "pids", lambda self, category: [PID])

    meter = object.__new__(AdmissionMeter)
    result = {"windows": []}

    def boom():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        meter.measure(result, boom)

    assert result["windows"] == []
    assert result["partial_window"] == {
        "samples": [{**sample, "pids": [PID]}],
        "counters": [counter],
    }


def test_partial_window_field_rejects_otherwise_valid_record():
    rec = _valid_record()
    rec["partial_window"] = {"samples": [], "counters": []}
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    "key",
    [
        "t",
        "read_s",
        "mw",
        "mean_mw",
        "nvml_us",
        "latency_us",
        "types",
        "util",
        "temp",
        "sm",
        "mem",
        "pstate",
        "limit",
        "reasons",
        "compute",
        "graphics",
        "pids",
    ],
)
def test_missing_sample_key_rejected(key):
    rec = _valid_record()
    del rec["windows"][0]["samples"][1][key]
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("types", "bad"),
        ("types", [True, 1]),
        ("sm", "bad"),
        ("sm", True),
        ("sm", 1410.5),
        ("mem", "bad"),
        ("mem", True),
        ("mem", 1593.5),
        ("util", "bad"),
        ("util", True),
        ("util", 92.5),
        ("pstate", "bad"),
        ("pstate", True),
        ("pstate", 0.5),
    ],
)
def test_invalid_sample_field_type_rejected(key, value):
    rec = _valid_record()
    rec["windows"][0]["samples"][1][key] = value
    reasons = assess(rec)
    assert isinstance(reasons, list) and reasons
