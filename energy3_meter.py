"""Separate the power-sampling timer from optional queries of the energy counter."""

from threading import Event, Thread
from time import monotonic

from energy_meter import Field, Meter as OriginalMeter, UINT, U64

POWER_PERIOD = {"off": 0.0, "hz5": 0.2, "hz10": 0.1, "slow": 0.2, "fast": 0.2}
COUNTER_DELAY = {"slow": 1.0, "fast": 0.01}


class Meter(OriginalMeter):
    def sample(self):
        """Preserve field types and NVML timestamps in addition to host brackets."""
        util = (UINT * 2)()
        self.check(self.lib.nvmlDeviceGetUtilizationRates(self.handle, util))
        fields = (Field * 2)(Field(id=186), Field(id=185))
        start = monotonic()
        self.check(self.lib.nvmlDeviceGetFieldValues(self.handle, 2, fields))
        end = monotonic()
        values = []
        for f, expected in zip(fields, (186, 185), strict=True):
            self.check(f.status)
            value = UINT(f.value).value if f.kind == 1 else f.value
            if f.id != expected or f.kind not in (1, 2, 3) or not 0 < value < 2000000:
                raise RuntimeError("Unexpected NVML power field")
            values.append(value)
        return dict(
            t=(start + end) / 2,
            read_s=end - start,
            mw=values[0],
            mean_mw=values[1],
            nvml_us=[f.timestamp for f in fields],
            latency_us=[f.latency for f in fields],
            types=[f.kind for f in fields],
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


def record(meter, work, mode):
    """Synchronize in the caller and workload. Endpoint health samples sit outside the delta."""
    period = POWER_PERIOD[mode]
    delay = COUNTER_DELAY.get(mode, float("inf"))
    samples = [meter.sample()]
    ticks = []
    done = Event()
    errors = []

    def capture():
        try:
            now = monotonic()
            power_due, counter_due = now + period, now + delay
            while not done.wait(max(0.0, min(power_due, counter_due) - monotonic())):
                if monotonic() >= counter_due:
                    ticks.append(meter.counter())
                    counter_due = monotonic() + delay
                if monotonic() >= power_due and not done.is_set():
                    samples.append(meter.sample())
                    power_due += period
                    if power_due <= monotonic():
                        power_due = monotonic() + period
        except Exception as exc:
            errors.append(exc)

    if period:
        worker = Thread(target=capture)
        worker.start()
    try:
        start = meter.counter()
        result = work()
        end = meter.counter()
    finally:
        done.set()
        if period:
            worker.join()
    if errors:
        raise errors[0]
    samples.append(meter.sample())
    return dict(start=start, end=end, samples=samples, ticks=ticks), result
