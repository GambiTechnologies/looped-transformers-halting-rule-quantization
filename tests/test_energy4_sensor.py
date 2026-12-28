"""CPU acceptance tests for the live A100Meter NVML sampling path."""

import ctypes as c

import pytest

from energy_meter import UINT
from energy4_admission import A100Meter, AdmissionMeter

PID = 4242
TS = 1_700_000_000_000_000
HEALTH = {
    "Temperature": 55,
    "ClockInfo": 1410,
    "PerformanceState": 0,
    "EnforcedPowerLimit": 400_000,
    "CurrentClocksEventReasons": 0,
}


class _FakeLib:
    def __init__(self, statuses, query_status=0):
        self.statuses = statuses
        self.query_status = query_status
        self.calls = 0

    def nvmlErrorString(self, status):
        return f"status-{status}".encode()

    def nvmlDeviceGetUtilizationRates(self, handle, util):
        arr = util._obj if hasattr(util, "_obj") else util
        arr[0], arr[1] = 92, 40
        return 0

    def nvmlDeviceGetFieldValues(self, handle, count, fields):
        self.calls += 1
        arr = fields._obj if hasattr(fields, "_obj") else fields
        assert handle.value == 1 and count == 2
        assert [arr[0].id, arr[1].id] == [186, 185]
        arr[0].status, arr[0].kind, arr[0].value = self.statuses[0], 1, 250_000
        arr[0].timestamp, arr[0].latency = TS, 250
        arr[1].status = self.statuses[1]
        if self.statuses[1] == 0:
            arr[1].kind, arr[1].value, arr[1].timestamp, arr[1].latency = 1, 249_000, TS - 500, 300
        else:
            # Junk values must not leak or be imputed when status != 0.
            arr[1].kind, arr[1].value, arr[1].timestamp, arr[1].latency = 99, 123_456, 999, 888
        return self.query_status


def _meter(monkeypatch, statuses, query_status=0):
    meter = object.__new__(A100Meter)
    meter.handle = c.c_void_p(1)
    meter.lib = _FakeLib(statuses, query_status)
    meter.pending = {"samples": [], "counters": []}
    monkeypatch.setattr(A100Meter, "get", lambda self, name, *args, kind=UINT: HEALTH[name])
    monkeypatch.setattr(A100Meter, "clients", lambda self, category: [])
    monkeypatch.setattr(A100Meter, "pids", lambda self, category: [PID])
    return meter


def test_sample_both_fields_supported(monkeypatch):
    assert issubclass(A100Meter, AdmissionMeter)
    meter = _meter(monkeypatch, [0, 0])
    s = meter.sample()
    assert (s["field_ids"], s["query_status"], s["field_status"]) == ([186, 185], 0, [0, 0])
    assert (s["mw"], s["mean_mw"], s["types"]) == (250_000, 249_000, [1, 1])
    assert (s["nvml_us"], s["latency_us"]) == ([TS, TS - 500], [250, 300])
    assert s["pids"] == [PID] and meter.pending["samples"] == [s] and meter.lib.calls == 1


def test_sample_unsupported_aux_preserves_186(monkeypatch):
    meter = _meter(monkeypatch, [0, 3])
    s = meter.sample()
    assert (s["field_ids"], s["query_status"], s["field_status"]) == ([186, 185], 0, [0, 3])
    assert s["mw"] == 250_000 and s["mean_mw"] is None
    assert (s["types"], s["nvml_us"], s["latency_us"]) == ([1, None], [TS, None], [250, None])
    assert s["pids"] == [PID] and meter.pending["samples"] == [s] and meter.lib.calls == 1


@pytest.mark.parametrize("query_status,statuses", [(3, [0, 0]), (0, [3, 0]), (0, [0, 2])])
def test_sample_rejects_bad_status_without_retry(monkeypatch, query_status, statuses):
    meter = _meter(monkeypatch, statuses, query_status)
    with pytest.raises(RuntimeError):
        meter.sample()
    assert meter.lib.calls == 1
