"""Compact CPU end-to-end tests for energy4_inference.replay."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
from test_energy4_polling import _cpu_end, _sample
from test_energy4_revision import _schema2_record
from test_energy4_setup import _setup_fixture

from arc_policy import replay as predict_exit
from arc2_replay import validate_traces
from energy3_meter import POWER_PERIOD
import energy4_inference as mod

DESIGN_PATH = Path(__file__).resolve().parent.parent / "results/arc2/fit/design.json"


def _fixture():
    report, data = _setup_fixture()
    data = deepcopy(data)
    report = deepcopy(report)
    design = json.loads(DESIGN_PATH.read_text())
    data["policies"] = mod.plans(design)
    report["inputs"] = mod.fingerprint(data)

    screen = _schema2_record(field_status=(0, 3))
    template = screen["windows"][0]["samples"][0]
    last = screen["windows"][-1]
    t_cur = last["end"][2] + 100.0
    mj_cur = last["end"][1] + 100_000
    us_cur = last["samples"][-1]["nvml_us"][0] + 100_000_000

    traces = validate_traces(report["traces"], data["debug"])
    ids = sorted(data["debug"])
    policies = data["policies"]

    def make_sample(t, us, mw, util):
        s = _sample(template, t, us, mw=mw)
        s["util"] = util
        return s

    events = [{"screen": screen}, report]
    for i, task in enumerate(mod.tasks()):
        arm = task["arm"]
        mode = mod.meter_mode(task["mode"])
        is_idle = arm.startswith("idle")
        duration = 30.1 if is_idle else 33.1
        mw = 40_000 if is_idle else 200_000
        util = 0 if is_idle else template["util"]
        delta_mj = int(round(duration * mw))

        start = [t_cur, mj_cur, t_cur + 0.0005]
        end = [t_cur + duration, mj_cur + delta_mj, t_cur + duration + 0.0005]
        b = (end[0] + end[2]) / 2

        samples = [make_sample(t_cur - 0.01, us_cur, mw, util)]
        period = POWER_PERIOD[mode]
        if period:
            k = 1
            while t_cur + k * period < b - 1e-6:
                dt = k * period
                samples.append(make_sample(t_cur + dt, us_cur + int(dt * 1_000_000), mw, util))
                k += 1
        samples.append(
            make_sample(t_cur + duration + 0.01, us_cur + int((duration + 0.02) * 1e6), mw, util)
        )

        if is_idle:
            count, obs, lead_s = 0, None, 45.0
        elif arm == "soak":
            count, obs, lead_s = 600, None, 0.0
        else:
            plan = policies[arm]
            obs = [[k, *predict_exit(traces[plan[0], k], plan), 10.0] for k in ids]
            count = len(obs)
            lead_s = 5.0 if (i - 2) % 4 == 0 else 0.0

        events.append(
            {
                "task": task,
                "raw": {"start": start, "end": end, "samples": samples, "ticks": []},
                "count": count,
                "obs": obs,
                "lead_s": lead_s,
            }
        )
        t_cur += 100.0
        mj_cur += delta_mj + 50_000
        us_cur += 100_000_000

    events.append(
        {
            "identity_end": deepcopy(screen["identity"]),
            "cpu_end": _cpu_end(screen["cpu"]["after_us"] + 500_000),
        }
    )
    return events, data


def test_replay_accepts_86_events_and_80_windows():
    events, data = _fixture()
    from energy4_polling import decode, encode

    assert len(events) == 86
    packets = [line for i, event in enumerate(events) for line in encode(i, event)]
    with pytest.raises(ValueError):
        decode(packets)
    events = decode(packets, count=86)
    assert not any(k in json.dumps(events) for k in ("api_key", "token", "secret", "password"))
    result = mod.replay(events, data)
    assert result["complete"] is True
    assert len(result["windows"]) == 83
    assert len(result["windows"][2:-1]) == 80
    assert result["passed"] is True
    assert result["failures"] == []


def test_replay_rejects_quartet_temperature_drift():
    events, data = _fixture()
    for s in events[5]["raw"]["samples"]:
        s["temp"] += 5
    with pytest.raises(ValueError, match="Quartet start temperatures"):
        mod.replay(events, data)


def test_replay_rejects_bad_cadence():
    events, data = _fixture()
    off_idx = next(i for i in range(4, 84) if events[i]["task"]["mode"] == "off1")
    extra = deepcopy(events[off_idx]["raw"]["samples"][0])
    extra["t"] += 15.0
    extra["nvml_us"][0] += 15_000_000
    events[off_idx]["raw"]["samples"].insert(1, extra)
    with pytest.raises(ValueError, match="Power sampling in off mode"):
        mod.replay(events, data)

    events2, data2 = _fixture()
    hz10_idx = next(i for i in range(4, 84) if events2[i]["task"]["mode"] == "hz10")
    samples = events2[hz10_idx]["raw"]["samples"]
    events2[hz10_idx]["raw"]["samples"] = [samples[0], *samples[1:-1:2], samples[-1]]
    with pytest.raises(ValueError, match="Power sampling rate"):
        mod.replay(events2, data2)


def test_replay_rejects_end_identity_and_cpu():
    events, data = _fixture()
    events[-1]["identity_end"]["gpu"] = "NVIDIA L40S"
    with pytest.raises(ValueError, match="Device changed"):
        mod.replay(events, data)

    events2, data2 = _fixture()
    events2[-1]["cpu_end"]["usage"] = events2[0]["screen"]["cpu"]["after_us"]
    with pytest.raises(ValueError, match="Missing CPU accounting"):
        mod.replay(events2, data2)
