"""Render the two method checks from verified decisions, with no GPU access."""

from pathlib import Path
import json

ROOT = Path("results/energy3")
LABELS = {
    "A": "BF16 · four loops",
    "B": "INT4 · four loops",
    "F": "BF16 · native",
    "H": "INT4 · native",
}
INK = "#142e43"
TEAL = "#006f72"
BLUE = "#3156a0"
RUST = "#a73613"


def figure(a, b):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 930 648" role="img" '
        'aria-labelledby="title desc" font-family="DejaVu Sans, sans-serif">',
        '<title id="title">Counter agreement and inference throughput on the RTX 3070</title>',
        '<desc id="desc">Fast polling reduced counter energy relative to sampled power in both states. '
        "Both BF16 policies failed a throughput check with endpoint reads.</desc>",
        '<rect width="930" height="648" fill="white"/>',
    ]

    def label(x, y, s, size=15, color=INK, anchor="start", weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
        )

    def line(x, y, x2, y2, color, width=1):
        svg.append(
            f'<path d="M{x:.2f} {y} L{x2:.2f} {y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    def mark(x, y, color, square):
        if square:
            svg.append(f'<rect x="{x - 5:.2f}" y="{y - 5}" width="10" height="10" fill="{color}"/>')
        else:
            svg.append(f'<circle cx="{x:.2f}" cy="{y}" r="5.5" fill="{color}"/>')

    def header(x, y, s, color, square):
        mark(x - 12, y - 5, color, square)
        label(x, y, s, color=color, weight=700)

    label(24, 34, "A    Frequent reads reduced the energy reported by the counter", 21, weight=700)
    label(24, 62, "Counter energy as a share of integrated power. At 100%, the readings agree.")
    label(24, 100, "Counter queries", weight=700)
    header(702, 100, "Idle", TEAL, False)
    header(814, 100, "Load", BLUE, True)
    for i in range(0, 101, 25):
        x = 225 + 4 * i
        label(x, 100, f"{i}%", 14, anchor="middle")
        line(x, 111, x, 268, "#c9d6de" if i < 100 else INK)
    for i, (mode, name) in enumerate(
        [("hz5", "Endpoints only"), ("slow", "1 s wait"), ("fast", "10 ms wait")]
    ):
        y = 136 + 52 * i
        label(24, y + 6, name)
        for j, (state, color) in enumerate([("idle", TEAL), ("load", BLUE)]):
            v = 100 * (1 - a["polling"][state][mode]["relative_deficit"])
            yy = y + 16 * j - 8
            line(225, yy, 225 + 4 * v, yy, color, 3)
            mark(225 + 4 * v, yy, color, j)
            label(762 + 115 * j, y + 6, f"{v:.2f}%", 16, color, "end")
    label(
        24,
        290,
        "Power sampled at 5 Hz throughout. The wait starts when each counter call returns.",
        14,
    )
    line(24, 311, 905, 311, "#c9d6de")
    label(24, 348, "B    Two throughput changes exceeded the 3% limit", 21, weight=700)
    label(
        24,
        376,
        "Requests per second relative to monitoring off. Shading marks the acceptance range.",
    )
    label(24, 413, "Inference policy", weight=700)
    header(702, 413, "5 Hz", TEAL, False)
    header(814, 413, "10 Hz", BLUE, True)
    svg.append('<rect x="305" y="424" width="240" height="186" fill="#e7f4ee"/>')
    for i in (-5, -3, 0, 3, 5):
        x = 425 + 40 * i
        label(x, 413, f"{i:+d}%" if i else "0%", 14, anchor="middle")
        line(x, 424, x, 610, INK if i == 0 else "#b5c5cb")
    for i, (arm, name) in enumerate(LABELS.items()):
        y = 447 + i * 46
        label(24, y + 5, name)
        modes = b["arms"][arm]["modes"]
        for j, (mode, color) in enumerate([("hz5", TEAL), ("hz10", BLUE)]):
            v = 100 * (modes[mode]["throughput"] / modes["off"]["throughput"] - 1)
            fail = abs(v) >= 3
            if fail:
                color = RUST
            mark(425 + 40 * v, y - 7 + 14 * j, color, j)
            label(762 + 115 * j, y + 5, f"{v:+.2f}%", 16, color, "end", 700 if fail else 400)
    label(
        24,
        633,
        "Both monitored modes used endpoint-only energy reads. Each value pools four blocks.",
        14,
    )
    return "\n".join([*svg, "</svg>", ""])


def render():
    return figure(*(json.loads((ROOT / p / "decision.json").read_text()) for p in "AB"))


if __name__ == "__main__":
    path = ROOT / "polling.svg"
    s = render()
    if not path.exists():
        path.write_text(s)
    elif path.read_text() != s:
        raise ValueError("Figure drift")
