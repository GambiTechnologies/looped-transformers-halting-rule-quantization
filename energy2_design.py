"""Deterministic CPU-only workload scheduling and depth assignment."""

import hashlib
import math
import random


SEED = 23123


def _rng(*name):
    key = repr((SEED, *name)).encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def _permutation(panel, session, band, stage, block):
    ids = sorted(k for k, row in panel.items() if row["session"] == session and row["band"] == band)
    if len(ids) != 120:
        raise ValueError("each session and band must contain 120 IDs")
    _rng("ids", stage, session, band, block).shuffle(ids)
    return ids


def _window(stage, band, block, arm, ids, count, watch=True):
    return dict(
        name=f"{stage}-{band}-{block}-{arm}"
        + ("" if stage != "probe" else ("-on" if watch else "-off")),
        band=band,
        block=block,
        arm=arm,
        ids=ids * (count // len(ids)),
        watch=watch,
    )


def schedule(stage, panel, debug, slow=False):
    """Return measured windows in deterministic execution order."""
    out = []
    if stage == "probe":
        ids = sorted(debug)
        if len(ids) != 12 or len(set(ids)) != 12:
            raise ValueError("probe requires 12 distinct debug IDs")
        arms = ["A", "B", "F", "H"]
        _rng("probe", "order").shuffle(arms)
        # Opposite corners balance precision and policy simultaneously.
        on_first = {"A", "H"} if _rng("probe", "orientation").randrange(2) else {"B", "F"}
        for block, arm in enumerate(arms):
            for watch in (arm in on_first, arm not in on_first):
                out.append(_window(stage, "debug", block, arm, ids, 1008, watch))
        return out
    if stage == "cal":
        order = [(band, arm) for band in ("short", "long") for arm in ("D2", "D3", "B", "H")]
        _rng("cal", "order").shuffle(order)
        for block in range(2):
            perms = {band: _permutation(panel, 1, band, stage, block) for band in ("short", "long")}
            for band, arm in order if block == 0 else reversed(order):
                count = 960 if arm == "D2" else 720
                if slow and band == "short":
                    count = 1440 if arm == "D2" else 960 if arm in ("D3", "H") else count
                out.append(_window(stage, band, block, arm, perms[band], count))
        return out
    if stage not in ("session1", "session2"):
        raise ValueError(f"unknown stage: {stage}")
    session = int(stage[-1])
    first = ["short", "short", "long", "long"]
    _rng(stage, "band-order").shuffle(first)
    groups = ["AB", "HM", "F", "D3"]
    _rng(stage, "positions").shuffle(groups)
    # Opposite positions make H vs B balanced too, for the recovery contrast.
    opposite = (groups.index("AB") + 2) % 4
    h = groups.index("HM")
    groups[opposite], groups[h] = groups[h], groups[opposite]
    orientations = {}
    for band in ("short", "long"):
        for pair in ("AB", "HM"):
            flags = [False, False, True, True]
            _rng(stage, band, pair, "orientation").shuffle(flags)
            orientations[band, pair] = flags
    for block in range(4):
        for band in (first[block], "long" if first[block] == "short" else "short"):
            ids = _permutation(panel, session, band, stage, block)
            rotated = groups[block:] + groups[:block]
            for group in rotated:
                arms = list(group) if group in ("AB", "HM") else [group]
                if len(arms) == 2 and orientations[band, group][block]:
                    arms.reverse()
                for arm in arms:
                    count = 600
                    if slow:
                        count = (
                            960
                            if arm == "F" or (band == "short" and arm in ("H", "M", "D3"))
                            else 720
                        )
                    out.append(_window(stage, band, block, arm, ids, count))
    return out


def lottery(costs):
    """Return the adjacent-depth mixture matching H's mean cost, if resolved."""
    d2, d3, b, h = (costs[k] for k in ("D2", "D3", "B", "H"))
    if not all(math.isfinite(x) for x in (d2, d3, b, h)) or not (0 < d2 < d3 < b and d2 <= h <= b):
        return None
    if 0.98 * d3 <= h <= 1.02 * d3:
        return (3, 3, 0)
    if h < d3:
        return (2, 3, (h - d2) / (d3 - d2))
    return (3, 4, (h - d3) / (b - d3))


def assign(panel, lotteries):
    """Assign the nearest number of high-depth IDs within each stratum."""
    groups = {}
    for ident, row in panel.items():
        if lotteries.get(row["band"]) is not None:
            key = (row["session"], row["band"], row["source"], row["stratum"])
            groups.setdefault(key, []).append(ident)
    result = {}
    for key in sorted(groups):
        lo, hi, probability = lotteries[key[1]]
        if not 0 <= probability <= 1:
            raise ValueError("lottery probability must be between 0 and 1")
        ids = sorted(groups[key])
        _rng("assignment", *key).shuffle(ids)
        n_high = math.floor(len(ids) * probability + 0.5)
        result.update((ident, hi if i < n_high else lo) for i, ident in enumerate(ids))
    return result
