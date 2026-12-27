"""Small-sample paired energy summaries."""

from math import fsum, isfinite, sqrt


_T = 2.447
_CORRECT_SCALE = 534 / 515


def _positive_finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def _ratio(rows):
    # Scale the two sums separately, avoiding overflow in otherwise valid totals.
    xs = [r["bf16"] for r in rows]
    ys = [r["loop"] for r in rows]
    x_scale, y_scale = max(xs), max(ys)
    return (y_scale / x_scale) * (fsum(y / y_scale for y in ys) / fsum(x / x_scale for x in xs))


def _ci(rows):
    # Rescale all observations together; the Fieller inequality is homogeneous.
    scale = max(max(r["bf16"], r["loop"]) for r in rows)
    x = [r["bf16"] / scale for r in rows]
    y = [r["loop"] / scale for r in rows]
    sx, sy = fsum(x), fsum(y)
    cx, cy = [], []
    for order in ("AB", "BA"):
        ids = [i for i, r in enumerate(rows) if r["order"] == order]
        mx = fsum(x[i] for i in ids) / len(ids)
        my = fsum(y[i] for i in ids) / len(ids)
        cx.extend(x[i] - mx for i in ids)
        cy.extend(y[i] - my for i in ids)

    k = 4 * _T * _T
    a = 3 * sx * sx - k * fsum(v * v for v in cx)
    b = -6 * sx * sy + 2 * k * fsum(u * v for u, v in zip(cx, cy))
    c = 3 * sy * sy - k * fsum(v * v for v in cy)
    tol = 1e-12 * max(abs(a), abs(b), abs(c), 1e-300)
    if a <= tol:
        return None
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    root = sqrt(max(0.0, disc))
    # Stable quadratic roots, including a point interval for exact proportionality.
    q = -0.5 * (b + (root if b >= 0 else -root))
    if q == 0:
        lo = hi = -b / (2 * a)
    else:
        lo, hi = sorted((q / a, c / q))
    if not (isfinite(lo) and isfinite(hi)):
        return None
    return [lo, hi]


def contrast(rows):
    """Summarize eight chronological paired energy measurements."""
    if not isinstance(rows, (list, tuple)) or len(rows) != 8:
        raise ValueError("rows must contain exactly eight observations")
    clean = []
    for row in rows:
        if not isinstance(row, dict) or not all(k in row for k in ("order", "bf16", "loop")):
            raise ValueError("each row needs order, bf16, and loop")
        if row["order"] not in ("AB", "BA"):
            raise ValueError("order must be 'AB' or 'BA'")
        clean.append(
            {
                "order": row["order"],
                "bf16": _positive_finite(row["bf16"], "bf16"),
                "loop": _positive_finite(row["loop"], "loop"),
            }
        )
    for half in (clean[:4], clean[4:]):
        if [sum(r["order"] == o for r in half) for o in ("AB", "BA")] != [2, 2]:
            raise ValueError("each chronological half needs two AB and two BA rows")

    ratio = _ratio(clean)
    ci = _ci(clean)
    halves = [_ratio(clean[i : i + 4]) for i in (0, 4)]
    orders = {o: _ratio([r for r in clean if r["order"] == o]) for o in ("AB", "BA")}
    loo = [_ratio(clean[:i] + clean[i + 1 :]) for i in range(8)]
    return {
        "ratio": ratio,
        "ci": ci,
        "per_correct": ratio * _CORRECT_SCALE,
        "per_correct_ci": None if ci is None else [v * _CORRECT_SCALE for v in ci],
        "halves": halves,
        "orders": orders,
        "loo": loo,
    }
