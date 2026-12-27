"""Small read-only adapter for NVIDIA's Linux NVML ABI (nvml.h), one GPU."""

import ctypes as c
from hashlib import sha256
from os import getpid
from threading import Event, Thread
from time import monotonic

UINT = c.c_uint
U64 = c.c_ulonglong


class Field(c.Structure):
    # nvmlFieldValue_t. The final union is eight bytes. Read only unsigned integer mW.
    _fields_ = [
        ("id", UINT),
        ("scope", UINT),
        ("timestamp", c.c_longlong),
        ("latency", c.c_longlong),
        ("kind", c.c_int),
        ("status", c.c_int),
        ("value", U64),
    ]


class Process(c.Structure):
    _fields_ = [("pid", UINT), ("bytes", U64), ("gpu", UINT), ("compute", UINT)]


class Meter:
    def __init__(self):
        self.lib = c.CDLL("libnvidia-ml.so.1")
        self.lib.nvmlErrorString.restype = c.c_char_p
        self.handle = c.c_void_p()
        self.check(self.lib.nvmlInit_v2())
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.handle)))

    def check(self, status):
        if status:
            raise RuntimeError(f"NVML {status}: {self.lib.nvmlErrorString(status)!r}")

    def close(self):
        self.check(self.lib.nvmlShutdown())

    def get(self, name, *args, kind=UINT):
        result = kind()
        self.check(getattr(self.lib, "nvmlDeviceGet" + name)(self.handle, *args, c.byref(result)))
        return result.value

    def identity(self):
        """Confirm CUDA device 0 names the same board by both UUID and PCI address."""
        import torch

        uuid = c.create_string_buffer(96)
        self.check(self.lib.nvmlDeviceGetUUID(self.handle, uuid, len(uuid)))
        cuda_id = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-").lower()
        bus = c.create_string_buffer(32)
        code = c.CDLL("libcudart.so.12").cudaDeviceGetPCIBusId(bus, len(bus), 0)
        match = c.c_void_p()
        if code or cuda_id != uuid.value.decode().removeprefix("GPU-").lower():
            raise RuntimeError("Unable to match CUDA and NVML UUID")
        self.check(self.lib.nvmlDeviceGetHandleByPciBusId_v2(bus, c.byref(match)))
        if match.value != self.handle.value:
            raise RuntimeError("PCI device mismatch")
        driver = c.create_string_buffer(80)
        self.check(self.lib.nvmlSystemGetDriverVersion(driver, len(driver)))
        return dict(
            gpu=torch.cuda.get_device_name(0),
            driver=driver.value.decode(),
            id_hash=sha256(uuid.value + bus.value).hexdigest(),
            limit_mw=self.get("EnforcedPowerLimit"),
        )

    def counter(self):
        before = monotonic()
        value = self.get("TotalEnergyConsumption", kind=U64)
        return [before, value, monotonic()]

    def clients(self, category):
        count = UINT(128)
        clients = (Process * count.value)()
        self.check(
            getattr(self.lib, "nvmlDeviceGet" + category + "RunningProcesses_v3")(
                self.handle, c.byref(count), clients
            )
        )
        return sorted(p.pid for p in clients[: count.value] if p.pid != getpid())

    def sample(self):
        util = (UINT * 2)()
        self.check(self.lib.nvmlDeviceGetUtilizationRates(self.handle, c.byref(util)))
        power = (Field * 2)(Field(id=186), Field(id=185))
        before = monotonic()
        self.check(self.lib.nvmlDeviceGetFieldValues(self.handle, 2, power))
        t = (before + monotonic()) / 2
        for f in power:
            self.check(f.status)
            if f.kind not in (1, 2, 3) or not 0 < f.value < 2_000_000:
                raise RuntimeError("Expected unsigned mW power fields")
        return dict(
            t=t,
            mw=power[0].value,
            mean_mw=power[1].value,
            util=util[0],
            temp=self.get("Temperature", 0),
            sm=self.get("ClockInfo", 1),
            mem=self.get("ClockInfo", 2),
            pstate=self.get("PerformanceState"),
            limit=self.get("EnforcedPowerLimit"),
            reasons=self.get("CurrentClocksEventReasons", kind=U64),
            compute=self.clients("Compute"),
            graphics=self.clients("Graphics"),
        )


def record(meter, work, *, period=0.2, ticks=False):
    """Bracket a synchronous workload. Keep IO and endpoint telemetry outside the counter delta."""
    samples = [meter.sample()]
    updates = []
    errors = []
    done = Event()

    def capture():
        try:
            due = monotonic() + period
            while not done.wait(0.01 if ticks else max(0.001, due - monotonic())):
                if ticks:
                    updates.append(meter.counter())
                if monotonic() >= due:
                    samples.append(meter.sample())
                    due = monotonic() + period
        except Exception as exc:
            errors.append(exc)

    thread = Thread(target=capture)
    if period:
        thread.start()
    try:
        start = meter.counter()
        result = work()
        end = meter.counter()
    finally:
        done.set()
        if period:
            thread.join()
    if errors:
        raise errors[0]
    samples.append(meter.sample())
    return dict(start=start, end=end, samples=samples, ticks=updates), result
