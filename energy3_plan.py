"""Seeded blocked crossovers for the two measurement phases."""

from random import Random


def _williams(symbols, rng):
    """Each of four symbols occupies each position and precedes every other once."""
    labels = rng.sample(symbols, 4)
    return [tuple(labels[(i + j) % 4] for j in (0, 1, 3, 2)) for i in rng.sample(range(4), 4)]


def schedule(phase):
    def rng(stream):
        return Random(f"23123-energy3-{phase}-{stream}")

    if phase == "A":
        arms = ("idle", "load")
        order = rng("arm-order").sample([arms, arms[::-1]] * 2, 4)
        orders = {a: _williams(("off", "hz5", "slow", "fast"), rng("modes-" + a)) for a in arms}
    elif phase == "B":
        arms = ("A", "B", "F", "H")
        order = _williams(arms, rng("arm-order"))
        # Reverse each triplet within each half to balance pairwise comparisons.
        # Rotate the missing middle position across arms.
        modes = rng("modes").sample(("off", "hz5", "hz10"), 3)
        orders = {a: [] for a in arms}
        labels = rng("rotation").sample(arms, 4)
        for half in range(2):
            direction = rng(f"direction-{half}").choice((1, -1))
            for i, a in enumerate(labels):
                j = (i + half) % 3
                triplet = (modes[j:] + modes[:j])[::direction]
                orders[a].extend([triplet, triplet[::-1]])
    else:
        raise ValueError(phase)
    return [
        dict(block=i, arm=a, mode=m)
        for i, group in enumerate(order)
        for a in group
        for m in orders[a][i]
    ]
