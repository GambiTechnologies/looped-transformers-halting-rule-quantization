"""Screen a single A100 assignment. No model, evaluation prompts or credentials."""

import ctypes as c
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
from time import monotonic

from energy_meter import Field, Process, UINT, U64
from energy3_meter import Meter, record


def _number(x, low=0, high=float("inf")):
    return type(x) in (int, float) and isfinite(x) and low <= x <= high


def _power_count(sample):
    """Number of usable power fields. Only the second field can be unsupported."""
    status = sample["field_status"]
    if (
        type(sample["query_status"]) is not int
        or sample["query_status"] != 0
        or sample["field_ids"] != [186, 185]
        or not all(type(x) is int for x in sample["field_ids"])
        or status not in ([0, 0], [0, 3])
        or not all(type(x) is int for x in status)
    ):
        raise ValueError("invalid NVML power query")
    return 1 if status[1] == 3 else 2


def _window(raw, pid, limit, previous, fields):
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
    return sample_health(samples, pid, limit, fields)


def sample_health(samples, pid, limit, fields):
    """Shared A100 client, field and health checks for a complete sample sequence."""
    last = None
    for s in samples:
        if s.get("errors"):
            return "incomplete GPU sample"
        if s["compute"] != [] or s["graphics"] != [] or s["pids"] != [pid]:
            return "cannot attribute GPU clients to caller"
        for key in ("limit", "reasons", "temp", "util", "sm", "mem", "pstate"):
            if type(s[key]) is not int or s[key] < 0:
                return f"invalid {key} reading"
        if s["util"] > 100 or s["pstate"] > 15 or not s["sm"] or not s["mem"]:
            return "invalid utilization, performance state or clocks"
        if s["limit"] != limit or s["reasons"] & 0x60 or s["temp"] > 80:
            return "power limit change, thermal slowdown or invalid temperature"
        if not (_number(s["t"]) and _number(s["read_s"])) or (last and s["t"] <= last["t"]):
            return "invalid sample time"
        values = [s["mw"], s["mean_mw"]]
        for pair in (values, s["types"], s["nvml_us"], s["latency_us"]):
            if not isinstance(pair, list) or len(pair) != 2:
                return "invalid power field shape"
            if fields == 1 and pair[1] is not None:
                return "unsupported average must be null"
            if any(type(x) is not int for x in pair[:fields]):
                return "missing or malformed power evidence"
        for i in range(fields):
            if not 0 < values[i] < 2_000_000 or s["types"][i] not in (1, 2, 3):
                return "invalid power"
            if s["nvml_us"][i] <= 0 or s["latency_us"][i] < 0:
                return "invalid field timing"
        if last and any(s["nvml_us"][i] < last["nvml_us"][i] for i in range(fields)):
            return "field time went backwards"
        last = s
    if any(last["nvml_us"][i] <= samples[0]["nvml_us"][i] for i in range(fields)):
        return "stale power field"
    return None


def assess(record: dict) -> list[str]:
    """Replay a JSON receipt on CPU. Any failure disqualifies the assignment."""
    failures = []
    try:
        if "schema" in record and (type(record["schema"]) is not int or record["schema"] != 2):
            return ["unknown schema"]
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
        fields = 2
        samples = [s for w in windows for s in w["samples"]]
        if "schema" in record and samples:
            fields = _power_count(samples[0])
            if any(_power_count(s) != fields for s in samples):
                failures.append("power field availability changed")
        elif any(k in s for s in samples for k in ("field_ids", "field_status", "query_status")):
            failures.append("field statuses without schema")
        previous = None
        for i, raw in enumerate(windows, 1):
            issue = _window(raw, pid, info["limit_mw"], previous, fields)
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


class A100Meter(AdmissionMeter):
    """Retain separate capability results, including partial observations on error."""

    def _power(self, sample):
        fields = (Field * 2)(Field(id=186), Field(id=185))
        start = monotonic()
        status = self.lib.nvmlDeviceGetFieldValues(self.handle, 2, fields)
        end = monotonic()
        sample.update(
            t=(start + end) / 2,
            read_s=end - start,
            query_status=status,
            field_ids=[f.id for f in fields],
            field_status=[f.status if status == 0 else None for f in fields],
        )
        for key, attr in (("types", "kind"), ("nvml_us", "timestamp"), ("latency_us", "latency")):
            sample[key] = [getattr(f, attr) if not (status or f.status) else None for f in fields]
        for key, f in zip(("mw", "mean_mw"), fields, strict=True):
            sample[key] = None
            if not (status or f.status):
                sample[key] = UINT(f.value).value if f.kind == 1 else f.value
        _power_count(sample)

    def _utilization(self):
        util = (UINT * 2)()
        self.check(self.lib.nvmlDeviceGetUtilizationRates(self.handle, util))
        return util[0]

    def sample(self):
        sample = {}
        self.pending["samples"].append(sample)
        errors = []
        try:
            self._power(sample)
        except Exception as exc:
            errors.append(f"power fields 186/185: {exc}")
        queries = {
            "util": self._utilization,
            "temp": lambda: self.get("Temperature", 0),
            "sm": lambda: self.get("ClockInfo", 1),
            "mem": lambda: self.get("ClockInfo", 2),
            "pstate": lambda: self.get("PerformanceState"),
            "limit": lambda: self.get("EnforcedPowerLimit"),
            "reasons": lambda: self.get("CurrentClocksEventReasons", kind=U64),
            "compute": lambda: self.clients("Compute"),
            "graphics": lambda: self.clients("Graphics"),
            "pids": lambda: self.pids("Compute"),
        }
        for key, query in queries.items():
            try:
                sample[key] = query()
            except Exception as exc:
                errors.append(f"{key}: {exc}")
        if errors:
            sample["errors"] = errors
            raise RuntimeError(", ".join(errors))
        return sample

    def counter(self):
        try:
            return super().counter()
        except Exception as exc:
            raise RuntimeError(f"TotalEnergyConsumption: {exc}") from exc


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
    result = dict(schema=2, pid=os.getpid(), windows=[], errors=[])

    def attempt(label, query):
        try:
            result[label] = query()
        except Exception as exc:
            result["errors"].append(f"{label}: {type(exc).__name__} {exc}")

    attempt("cpu", _cpu)
    try:
        meter = A100Meter()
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
