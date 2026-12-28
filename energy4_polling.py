"""A100 synthetic polling crossover. Only replay imports the local analysis stack."""

import base64
import gzip
import json
from time import monotonic, sleep
import zlib

from energy3_meter import record
from energy3_plan import schedule
from energy4_admission import A100Meter, _cpu, _power_count, assess, collect, sample_health


def encode(index, event):
    """One gzip stream per event, split below the job log's line size."""
    raw = json.dumps(event, allow_nan=False, separators=(",", ":")).encode()
    data = base64.b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode()
    width = 2800
    parts = (len(data) + width - 1) // width
    for i in range(parts):
        yield f"E4 {index} {i} {parts} {data[i * width : (i + 1) * width]}"


def decode(lines, *, count=len(schedule("A")) + 2):
    events, chunks = [], []
    for line in lines:
        if not line.startswith("E4 "):
            continue
        _, number, part, total, text = line.split()
        if int(number) != len(events) or int(part) != len(chunks):
            raise ValueError("missing or reordered packet")
        if not chunks:
            expected = int(total)
        if int(total) != expected or expected < 1:
            raise ValueError("invalid packet count")
        chunks.append(text)
        if len(chunks) == expected:
            try:
                payload = "".join(chunks)
                packed = base64.b64decode(payload, validate=True)
                if base64.b64encode(packed).decode() != payload:
                    raise ValueError("noncanonical packet")
                events.append(json.loads(gzip.decompress(packed)))
            except (EOFError, OSError, zlib.error) as exc:
                raise ValueError("corrupt packet") from exc
            chunks.clear()
    if chunks or len(events) != count:
        raise ValueError("incomplete polling log")
    return events


def _screen(screen):
    if screen.get("schema") != 2 or assess(screen):
        raise ValueError("assignment failed A100 screening")
    return screen["windows"][-1]["samples"][-1]


def _check(row, screen, baseline, previous):
    raw = row["raw"]
    samples = raw["samples"]
    fields = _power_count(baseline)
    if len(samples) < 2 or any(_power_count(s) != fields for s in samples):
        raise ValueError("power field availability changed")
    issue = sample_health(samples, screen["pid"], baseline["limit"], fields)
    if issue:
        raise ValueError(issue)
    if raw["start"][0] <= previous[2] or raw["start"][1] < previous[1]:
        raise ValueError("counter reset or overlap")
    if raw["end"][1] <= raw["start"][1]:
        raise ValueError("nonpositive energy")
    return raw["end"]


def replay(events):
    """Use the original offline duration, rate, counter, scheduling and integration checks."""
    from energy3_audit import Audit

    try:
        if len(events) != len(schedule("A")) + 2:
            raise ValueError("incomplete run")
        screen = events[0]["screen"]
        baseline = _screen(screen)
        audit = Audit("A", baseline)
        previous = screen["windows"][-1]["end"]
        for row in events[1:-1]:
            previous = _check(row, screen, baseline, previous)
            audit.accept(row)
        if events[-1]["identity_end"] != screen["identity"]:
            raise ValueError("device changed during polling")
        end = events[-1]["cpu_end"]
        if type(end["usage"]) is not int or end["usage"] <= screen["cpu"]["after_us"]:
            raise ValueError("missing CPU accounting")
        return audit.decision()
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("malformed polling evidence") from exc


def _emit(index, event):
    for line in encode(index, event):
        print(line, flush=True)


def run():
    import torch

    screen = collect()
    _emit(0, {"screen": screen})
    baseline = _screen(screen)
    previous = screen["windows"][-1]["end"]
    torch.manual_seed(23123)
    a = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(a)

    def work(arm, seconds):
        if arm == "idle":
            sleep(seconds)
            return 0
        start = monotonic()
        count = 0
        while monotonic() - start < seconds:
            for _ in range(8):
                torch.mm(a, a, out=out)
            torch.cuda.synchronize()
            count += 8
        return count

    tasks = schedule("A")
    meter = A100Meter()
    try:
        if meter.identity() != screen["identity"]:
            raise ValueError("device changed")
        for i, task in enumerate(tasks):
            arm = task["arm"]
            lead = 0
            if i % 4 == 0:
                start = monotonic()
                work(arm, 45)
                lead = monotonic() - start
            torch.cuda.synchronize()
            meter.pending = {"samples": [], "counters": []}
            try:
                raw, count = record(meter, lambda: work(arm, 30.1), task["mode"])
            except Exception:
                _emit(i + 1, {"failed": task, "partial": meter.pending})
                raise
            row = dict(task=task, raw=raw, count=count, obs=None, lead_s=lead)
            _emit(i + 1, row)
            previous = _check(row, screen, baseline, previous)
        identity_end = meter.identity()
    finally:
        meter.close()
    _emit(len(tasks) + 1, {"cpu_end": _cpu(), "identity_end": identity_end})
    if identity_end != screen["identity"]:
        raise ValueError("device changed during polling")


if __name__ == "__main__":
    run()
