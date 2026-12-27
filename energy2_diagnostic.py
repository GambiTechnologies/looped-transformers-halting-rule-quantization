"""Independent CPU cross-check and figure for the stopped probe. No GPU calls or scoring."""

from hashlib import sha256
from itertools import pairwise
import json
from math import isclose
from pathlib import Path

ROOT = Path("results/energy2")
FREEZE = "bb65882f359208f566d620088845a6f52978c28b40887bf51797e9af4c71c9bf"


def midpoint(tick):
    return (tick[0] + tick[2]) / 2


def integrate(samples, start, end, field="mw"):
    """Clip each linear power segment to the counter interval, then accumulate joules."""
    curve = [(0.0, 0.0)]
    for a, b in pairwise(samples):
        left, right = max(a["t"], start), min(b["t"], end)
        if right <= left:
            continue
        fraction = ((left + right) / 2 - a["t"]) / (b["t"] - a["t"])
        watts = (a[field] + fraction * (b[field] - a[field])) / 1000
        curve.append((right - start, curve[-1][1] + watts * (right - left)))
    if samples[0]["t"] > start or samples[-1]["t"] < end or end <= start:
        raise ValueError("Power does not bracket the counter")
    return curve


def compare(raw, seconds=None):
    end = raw["end"]
    start = raw["start"]
    if seconds is not None:
        start = min(raw["ticks"], key=lambda x: abs(midpoint(x) - (midpoint(end) - seconds)))
    a, b = midpoint(start), midpoint(end)
    samples = raw["samples"]
    curve = integrate(samples, a, b)
    energy = (end[1] - start[1]) / 1000
    power = curve[-1][1]
    return dict(
        seconds=b - a,
        counter_j=energy,
        power_j=power,
        relative_gap=abs(power / energy - 1),
        counter_w=energy / (b - a),
        power_w=power / (b - a),
        smoothed_w=integrate(samples, a, b, "mean_mw")[-1][1] / (b - a),
    )


def plot(raw):
    start, end = raw["start"], raw["end"]
    a, b = midpoint(start), midpoint(end)
    counter = [
        (midpoint(t) - a, (t[1] - start[1]) / 1000)
        for t in [start, *raw["ticks"], end]
        if a <= midpoint(t) <= b
    ]
    power = integrate(raw["samples"], a, b)

    def x(t):
        return 86 + 610 * t / (b - a)

    def y(j):
        return 396 - j * 0.107

    def label(u, v, s, anchor="start", size=15, color="#334155", weight=400):
        return (
            f'<text x="{u}" y="{v}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
        )

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 972 466" role="img" '
        'aria-labelledby="title desc" font-family="DejaVu Sans, sans-serif">',
        '<title id="title">Two readings of the same GPU workload</title>',
        '<desc id="desc">During a 21-second matrix multiplication burst, integrated power '
        "reaches 2588 joules and the energy counter reaches 1104 joules.</desc>",
        '<rect width="972" height="466" fill="white"/>',
        label(24, 35, "GPU energy during the first load check", size=23, weight=700),
        label(24, 63, "Cumulative joules during a synthetic matrix multiplication workload"),
    ]
    for j in range(0, 2501, 500):
        svg.extend(
            [label(73, y(j) + 5, f"{j:,}", "end"), f'<path d="M86 {y(j)}H696" stroke="#d8e0e9"/>']
        )
    for t in range(0, 22, 3):
        svg.append(label(x(t), 420, t, "middle"))
    svg.append(label(391, 450, "Seconds from start of load", "middle"))
    for series, name, color, dash in [
        (power, "Integrated power", "#006b66", "none"),
        (counter, "Energy counter", "#a34509", "8 4"),
    ]:
        points = " ".join(f"{x(t):.2f},{y(j):.2f}" for t, j in series)
        v = y(series[-1][1])
        svg.extend(
            [
                f'<polyline points="{points}" stroke="{color}" stroke-width="3" '
                f'stroke-dasharray="{dash}" fill="none"/>',
                f'<circle cx="696" cy="{v}" r="5" fill="{color}"/>',
                label(718, v - 5, name, size=17, color=color, weight=700),
                label(718, v + 22, f"{series[-1][1]:,.0f} J", size=19, color=color),
            ]
        )
    return "\n".join([*svg, "</svg>", ""])


def diagnostic():
    folder = ROOT / "probe"
    freeze = (folder / "freeze.json").read_bytes()
    if sha256(freeze).hexdigest() != FREEZE:
        raise ValueError("Unexpected probe")
    for name, expected in json.loads(freeze).items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Artifact drift: " + name)
    idle, load = [
        json.loads(line)["raw"] for line in (folder / "windows.jsonl").read_text().splitlines()
    ]
    decision = json.loads((folder / "decision.json").read_text())
    results = {"idle-before": compare(idle), "transition-1": compare(load)}
    for name, r in results.items():
        registered = decision["windows"][name]
        if not (
            isclose(r["counter_j"], registered["j"])
            and isclose(r["power_j"], registered["integral"])
        ):
            raise ValueError("Energy reconstruction mismatch")
    results["last_15s"] = compare(load, 15)
    return results, plot(load)


if __name__ == "__main__":
    results, figure = diagnostic()
    print(json.dumps(results, indent=2))
    path = ROOT / "probe.svg"
    if path.exists():
        if path.read_text() != figure:
            raise ValueError("Figure drift")
    else:
        path.write_text(figure)
