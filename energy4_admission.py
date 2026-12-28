"""Screen a single A100 assignment. No model, evaluation prompts or credentials."""

import ctypes as c
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
from time import monotonic

from energy_meter import Process, UINT
from energy3_meter import Meter, record


def _number(x, low=0, high=float("inf")):
    return type(x) in (int, float) and isfinite(x) and low <= x <= high


def _window(raw, pid, limit, previous):
    """Check repeatability prerequisites. Phase B alone tests measurement agreement."""
    start, end = raw["start"], raw["end"]
    for t, mj, after in (start, end):
        if not (_number(t) and _number(after, t) and type(mj) is int and mj >= 0):
            return "invalid counter bracket"
    if start[2] >= end[0] or start[1] >= end[1] or raw["ticks"] != []:
        return "invalid endpoint counter change"
    if previous and (previous[2] >= start[0] or previous[1] > start[1]):
        return "overlap or counter reset"

    samples = raw["samples"]
    if len(samples) < 3 or samples[0]["t"] > start[0] or samples[-1]["t"] < end[2]:
        return "missing boundary or interior samples"
    last = None
    for s in samples:
        if s["compute"] != [] or s["graphics"] != [] or s["pids"] != [pid]:
            return "cannot attribute GPU clients to caller"
        for key in ("mw", "mean_mw", "limit", "reasons", "temp", "util", "sm", "mem", "pstate"):
            if type(s[key]) is not int or s[key] < 0:
                return f"invalid {key} reading"
        if s["util"] > 100 or s["pstate"] > 15 or not s["sm"] or not s["mem"]:
            return "invalid utilization, performance state or clocks"
        if (
            not isinstance(s["types"], list)
            or len(s["types"]) != 2
            or any(type(kind) is not int or kind not in (1, 2, 3) for kind in s["types"])
        ):
            return "invalid power field types"
        if s["limit"] != limit or s["reasons"] & 0x60 or s["temp"] > 80:
            return "power limit change, thermal slowdown or invalid temperature"
        if not (_number(s["t"]) and _number(s["read_s"])) or (last and s["t"] <= last["t"]):
            return "invalid sample time"
        if not all(_number(s[k], 1, 1_999_999) for k in ("mw", "mean_mw")):
            return "invalid power"
        for key, minimum in (("nvml_us", 1), ("latency_us", 0)):
            if len(s[key]) != 2 or not all(type(x) is int and x >= minimum for x in s[key]):
                return "invalid field timing"
        if last and any(x < y for x, y in zip(s["nvml_us"], last["nvml_us"])):
            return "field time went backwards"
        last = s
    if any(x <= y for x, y in zip(last["nvml_us"], samples[0]["nvml_us"])):
        return "stale power field"
    return None


def assess(record: dict) -> list[str]:
    """Replay a JSON receipt on CPU. Any failure disqualifies the assignment."""
    failures = []
    try:
        if record.get("errors") or "partial_window" in record:
            failures.append("incomplete collection")
        if record.get("clients_before") != []:
            failures.append("prior clients or unavailable process list")
        if record.get("mig") != [0, 0]:
            failures.append("MIG enabled or unknown")
        if type(record.get("virtualization")) is not int or record["virtualization"] != 1:
            failures.append("PCI passthrough not established")

        cpu = record.get("cpu", {})
        if not (
            _number(cpu.get("before_us"))
            and _number(cpu.get("after_us"))
            and cpu["after_us"] > cpu["before_us"]
            and re.fullmatch(r"(max|[1-9]\d*) [1-9]\d*", cpu.get("quota", ""))
            and re.fullmatch(r"max|[1-9]\d*", cpu.get("memory", ""))
        ):
            failures.append("missing cgroup accounting")

        info = record.get("identity", {})
        if not (
            record.get("device_count") == 1
            and _number(record.get("vram_bytes"), 78 * 1024**3)
            and re.search(r"\bA100\b.*80GB", info.get("gpu", ""))
            and re.fullmatch(r"[0-9a-f]{64}", info.get("id_hash", ""))
            and info.get("driver")
            and _number(info.get("limit_mw"), 1)
        ):
            failures.append("unverified A100 80GB identity")
        pid = record["pid"]
        if type(pid) is not int or pid <= 0:
            failures.append("invalid PID")
        windows = record["windows"]
        if len(windows) != 2:
            failures.append("need two complete windows")
        previous = None
        for i, raw in enumerate(windows, 1):
            issue = _window(raw, pid, info["limit_mw"], previous)
            if issue:
                failures.append(f"window {i}: {issue}")
            previous = raw["end"]
    except (KeyError, AttributeError, TypeError, ValueError, IndexError, OverflowError):
        failures.append("malformed record")
    return failures


class AdmissionMeter(Meter):
    def pids(self, category):
        """The historical clients() deliberately excludes the caller."""
        count = UINT(128)
        rows = (Process * count.value)()
        query = getattr(self.lib, f"nvmlDeviceGet{category}RunningProcesses_v3")
        self.check(query(self.handle, c.byref(count), rows))
        return sorted(row.pid for row in rows[: count.value])

    def sample(self):
        sample = super().sample()
        self.pending["samples"].append(sample)
        sample["pids"] = self.pids("Compute")
        return sample

    def counter(self):
        point = super().counter()
        self.pending["counters"].append(point)
        return point

    def measure(self, result, workload):
        # Keep observations even if the sampling thread or CUDA raises mid-window.
        self.pending = result["partial_window"] = {"samples": [], "counters": []}
        raw, _ = record(self, workload, "hz5")
        result["windows"].append(raw)
        del result["partial_window"]

    def mig_mode(self):
        current, pending = UINT(), UINT()
        self.check(self.lib.nvmlDeviceGetMigMode(self.handle, c.byref(current), c.byref(pending)))
        return [current.value, pending.value]


def _cpu():
    path = next(
        x[3:] for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::")
    )
    if ".." in Path(path).parts:
        raise ValueError("cgroup path outside namespace")
    root = Path("/sys/fs/cgroup") / path.lstrip("/")
    stats = dict(line.split() for line in (root / "cpu.stat").read_text().splitlines())
    return dict(
        usage=int(stats["usage_usec"]),
        quota=(root / "cpu.max").read_text().strip(),
        memory=(root / "memory.max").read_text().strip(),
        throttled_us=int(stats.get("throttled_usec", 0)),
    )


def _load(meter, result):
    import torch

    result.update(torch=str(torch.__version__), cuda=torch.version.cuda)
    result["device_count"] = torch.cuda.device_count()
    result["identity"] = meter.identity()
    result["vram_bytes"] = torch.cuda.get_device_properties(0).total_memory
    if result["device_count"] != 1:
        return
    torch.manual_seed(23123)
    a = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    b, out = torch.randn_like(a), torch.empty_like(a)

    def multiply():
        for _ in range(8):
            torch.mm(a, b, out=out)
        torch.cuda.synchronize()

    def workload():
        deadline = monotonic() + 4
        while monotonic() < deadline:
            multiply()

    multiply()
    for _ in range(2):
        torch.cuda.synchronize()
        meter.measure(result, workload)


def collect():
    result = dict(pid=os.getpid(), windows=[], errors=[])

    def attempt(label, query):
        try:
            result[label] = query()
        except Exception as exc:
            result["errors"].append(f"{label}: {type(exc).__name__} {exc}")

    attempt("cpu", _cpu)
    try:
        meter = AdmissionMeter()
        try:
            attempt("clients_before", lambda: meter.pids("Compute") + meter.pids("Graphics"))
            attempt("mig", meter.mig_mode)
            attempt("virtualization", lambda: meter.get("VirtualizationMode"))
            if result.get("clients_before") == []:
                _load(meter, result)
        finally:
            meter.close()
    except Exception as exc:
        result["errors"].append(f"GPU: {type(exc).__name__} {exc}")
    if "cpu" in result:
        result["cpu"]["before_us"] = result["cpu"].pop("usage")
        attempt("cpu_end", _cpu)
        result["cpu"]["after_us"] = result.get("cpu_end", {}).get("usage")
    return result


if __name__ == "__main__":
    evidence = collect()
    failures = assess(evidence)
    print(
        json.dumps(dict(eligible=not failures, failures=failures, record=evidence), allow_nan=False)
    )
    sys.exit(2 if failures else 0)
