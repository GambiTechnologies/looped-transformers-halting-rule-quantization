"""CPU black-box acceptance tests for energy4_polling."""

from copy import deepcopy

import pytest
from test_energy4_revision import _schema2_record

from energy3_plan import schedule
from energy4_admission import assess
from energy4_polling import decode, encode, replay


def _cpu_end(usage):
    return {
        "usage": usage,
        "quota": "400000 100000",
        "memory": "68719476736",
        "throttled_us": 0,
    }


def _sample(template, t, nvml_us, *, mw):
    sample = deepcopy(template)
    sample["t"] = t
    sample["mw"] = mw
    sample["nvml_us"] = [
        nvml_us,
        None if template["field_status"][1] == 3 else nvml_us - 500,
    ]
    sample["compute"] = []
    sample["graphics"] = []
    return sample


def _valid_events(*, field_status=(0, 3)):
    screen = _schema2_record(field_status=field_status)
    assert assess(screen) == []
    template = screen["windows"][0]["samples"][0]
    last_win = screen["windows"][-1]
    t_cursor = last_win["end"][2] + 100.0
    mj_cursor = last_win["end"][1] + 100_000
    us_cursor = last_win["samples"][-1]["nvml_us"][0] + 100_000_000

    duration = 30.1
    events = [{"screen": screen}]
    for i, task in enumerate(schedule("A")):
        arm, mode = task["arm"], task["mode"]
        mw = 60_000 if arm == "idle" else 250_000
        delta_mj = int(duration * mw)
        start = [t_cursor, mj_cursor, t_cursor + 0.0005]
        end = [t_cursor + duration, mj_cursor + delta_mj, t_cursor + duration + 0.0005]

        if mode == "off":
            samples = [
                _sample(template, t_cursor - 0.01, us_cursor, mw=mw),
                _sample(template, t_cursor + duration + 0.01, us_cursor + 30_120_000, mw=mw),
            ]
        else:
            samples = [_sample(template, t_cursor - 0.01, us_cursor, mw=mw)]
            for k in range(1, 151):
                dt = k * 0.2
                samples.append(
                    _sample(template, t_cursor + dt, us_cursor + int(dt * 1_000_000), mw=mw)
                )
            samples.append(
                _sample(template, t_cursor + duration + 0.01, us_cursor + 30_120_000, mw=mw)
            )

        ticks = []
        if mode in ("slow", "fast"):
            n_ticks = 30 if mode == "slow" else 900
            for j in range(1, n_ticks + 1):
                dt = duration * j / (n_ticks + 1)
                tick_t = t_cursor + dt
                tick_mj = mj_cursor + (delta_mj * j) // (n_ticks + 1)
                ticks.append([tick_t, tick_mj, tick_t + 0.0005])

        row = {
            "task": task,
            "raw": {"start": start, "end": end, "samples": samples, "ticks": ticks},
            "count": 0 if arm == "idle" else 80,
            "obs": None,
            "lead_s": 45.0 if i % 4 == 0 else 0.0,
        }
        events.append(row)
        t_cursor += 100.0
        mj_cursor += delta_mj + 50_000
        us_cursor += 100_000_000

    events.append(
        {
            "cpu_end": _cpu_end(screen["cpu"]["after_us"] + 500_000),
            "identity_end": deepcopy(screen["identity"]),
        }
    )
    return events


def _encode_all(events):
    lines = []
    for index, event in enumerate(events):
        parts = list(encode(index, event))
        assert parts
        for line in parts:
            assert line.startswith("E4 ")
            assert len(line) <= 3000
        lines.extend(parts)
    return lines


def test_encode_decode_roundtrip_and_non_e4_lines():
    events = _valid_events()
    lines = _encode_all(events)
    noisy = ["setup log line", *lines[:3], "", "heartbeat ok", *lines[3:], "done"]
    assert decode(noisy) == events


def test_decode_rejects_corrupt_malformed_missing_duplicate_reordered():
    events = _valid_events()
    lines = _encode_all(events)
    assert len(lines) >= 3

    # Corrupt payload character
    corrupt = list(lines)
    corrupt[0] = corrupt[0][:-2] + ("A" if corrupt[0][-2] != "A" else "B") + corrupt[0][-1]
    with pytest.raises(ValueError):
        decode(corrupt)

    # Malformed E4 line
    with pytest.raises(ValueError):
        decode(["E4 not-a-valid-packet"])

    # Missing piece
    with pytest.raises(ValueError):
        decode(lines[:-1])

    # Duplicate piece
    with pytest.raises(ValueError):
        decode([lines[0], *lines])

    # Reordered pieces
    reordered = [lines[1], lines[0], *lines[2:]]
    with pytest.raises(ValueError):
        decode(reordered)


@pytest.mark.parametrize("field_status", [(0, 0), (0, 3)])
def test_replay_accepts_valid_phase_a_events(field_status):
    events = _valid_events(field_status=field_status)
    decision = replay(events)
    assert decision["complete"] is True
    assert len(decision["windows"]) == 32
    assert set(decision["polling"]) == {"idle", "load"}
    for arm in ("idle", "load"):
        assert set(decision["polling"][arm]) == {"off", "hz5", "slow", "fast"}


def test_replay_rejects_missing_or_invalid_screen():
    events = _valid_events()

    with pytest.raises(ValueError):
        replay(events[1:])

    bad_screen = deepcopy(events)
    bad_screen[0]["screen"]["identity"]["gpu"] = "NVIDIA L40S"
    with pytest.raises(ValueError):
        replay(bad_screen)

    bad_schema = deepcopy(events)
    bad_schema[0]["screen"]["schema"] = 1
    with pytest.raises(ValueError):
        replay(bad_schema)


def test_replay_rejects_malformed_events_and_cpu_end():
    events = _valid_events()

    with pytest.raises(ValueError):
        replay([])

    with pytest.raises(ValueError):
        replay(events[:-1])

    stale_cpu = deepcopy(events)
    stale_cpu[-1]["cpu_end"]["usage"] = stale_cpu[0]["screen"]["cpu"]["after_us"]
    with pytest.raises(ValueError):
        replay(stale_cpu)

    missing_cpu_end = deepcopy(events)
    missing_cpu_end[-1] = {"not_cpu_end": True}
    with pytest.raises(ValueError):
        replay(missing_cpu_end)


def test_replay_rejects_bad_order_and_incomplete_log():
    events = _valid_events()

    swapped = list(events)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    with pytest.raises(ValueError):
        replay(swapped)

    truncated = events[:10] + [events[-1]]
    with pytest.raises(ValueError):
        replay(truncated)


def test_replay_rejects_bad_cadence():
    events = _valid_events()
    hz5_idx = next(i for i in range(1, 33) if events[i]["task"]["mode"] == "hz5")
    bad_tick = deepcopy(events)
    t0, mj0, _ = bad_tick[hz5_idx]["raw"]["start"]
    bad_tick[hz5_idx]["raw"]["ticks"] = [[t0 + 1.0, mj0 + 100, t0 + 1.0005]]
    with pytest.raises(ValueError):
        replay(bad_tick)

    off_idx = next(i for i in range(1, 33) if events[i]["task"]["mode"] == "off")
    bad_off = deepcopy(events)
    s0 = deepcopy(bad_off[off_idx]["raw"]["samples"][0])
    s0["t"] += 15.0
    s0["nvml_us"][0] += 15_000_000
    bad_off[off_idx]["raw"]["samples"].insert(1, s0)
    with pytest.raises(ValueError):
        replay(bad_off)


def test_replay_rejects_pid_isolation_violation():
    events = _valid_events()
    events[1]["raw"]["samples"][0]["pids"] = [9999]
    with pytest.raises(ValueError):
        replay(events)

    events_extra = _valid_events()
    pid = events_extra[0]["screen"]["pid"]
    events_extra[2]["raw"]["samples"][-1]["pids"] = [pid, 9999]
    with pytest.raises(ValueError):
        replay(events_extra)


def test_replay_rejects_field_status_mismatch():
    events = _valid_events(field_status=(0, 3))
    sample = events[1]["raw"]["samples"][0]
    sample["field_status"] = [0, 0]
    sample["mean_mw"] = sample["mw"] - 1_000
    sample["types"][1] = 1
    sample["latency_us"][1] = 250
    sample["nvml_us"][1] = sample["nvml_us"][0] - 500
    with pytest.raises(ValueError):
        replay(events)


def test_replay_rejects_missing_or_mismatched_identity_end():
    events = _valid_events()

    missing_id = deepcopy(events)
    del missing_id[-1]["identity_end"]
    with pytest.raises(ValueError):
        replay(missing_id)

    mismatched_id = deepcopy(events)
    mismatched_id[-1]["identity_end"]["gpu"] = "NVIDIA L40S"
    with pytest.raises(ValueError):
        replay(mismatched_id)
