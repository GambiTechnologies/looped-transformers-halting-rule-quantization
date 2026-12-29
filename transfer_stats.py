"""Deterministic NumPy summaries for depth allocation and transfer."""

import numpy as np

_DRAWS = 10_000
_DEPTHS = (2, 3, 4)


def _depths(values, name):
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional depth vector") from exc
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional depth vector")
    if array.dtype.kind not in "iu" or np.any((array < 2) | (array > 4)):
        raise ValueError(f"{name} values must be integers from 2 through 4")
    return array.astype(np.int8, copy=False)


def _groups(labels, n):
    try:
        values = list(labels)
    except TypeError as exc:
        raise ValueError("strata must be a one-dimensional sequence") from exc
    if len(values) != n:
        raise ValueError("strata length must match the depth vectors")
    by_label = {}
    for index, label in enumerate(values):
        try:
            by_label.setdefault(label, []).append(index)
        except TypeError as exc:
            raise ValueError("strata labels must be hashable") from exc
    return [np.asarray(ix, dtype=np.intp) for ix in by_label.values()]


def _correctness(correct, n):
    try:
        values = np.asarray(correct)
    except (TypeError, ValueError) as exc:
        raise ValueError("correct must be an n by 4 binary matrix") from exc
    if (
        values.shape != (n, 4)
        or values.dtype.kind not in "biu"
        or np.any((values != 0) & (values != 1))
    ):
        raise ValueError("correct must be an n by 4 binary integer matrix")
    return values.astype(np.int8, copy=False)


def _policy_totals(correct, depth, groups):
    actual = random = adjacent = 0.0
    for ix in groups:
        c = correct[ix]
        d = depth[ix].astype(np.intp) - 1
        n = len(ix)
        actual += float(c[np.arange(n), d].sum())
        freq = np.bincount(d, minlength=4)[1:4] / n
        means = c[:, 1:4].mean(axis=0)
        random += float(n * np.dot(freq, means))
        mean_depth = float(depth[ix].mean())
        lo = int(np.floor(mean_depth))
        hi = int(np.ceil(mean_depth))
        if lo == hi:
            expected = float(c[:, lo - 1].mean())
        else:
            expected = (hi - mean_depth) * c[:, lo - 1].mean() + (mean_depth - lo) * c[
                :, hi - 1
            ].mean()
        adjacent += n * float(expected)
    return {"actual": actual, "random": random, "adjacent": adjacent}


def allocation(correct, depths, strata):
    """Return observed and reference hit totals for grouped depth assignments."""
    depth = _depths(depths, "depths")
    matrix = _correctness(correct, len(depth))
    groups = _groups(strata, len(depth))
    return _policy_totals(matrix, depth, groups)


def transport(source, transfer, seed=23123):
    """Bootstrap paired reduction in the frequency of depth two."""
    source = _depths(source, "source")
    transfer = _depths(transfer, "transfer")
    if len(source) != len(transfer):
        raise ValueError("source and transfer must have equal lengths")
    paired = (source == 2).astype(np.float64) - (transfer == 2).astype(np.float64)
    drop = float(paired.mean())
    rng = np.random.default_rng(seed)
    batch = max(1, min(_DRAWS, 1_000_000 // len(paired)))
    draws = np.empty(_DRAWS, dtype=np.float64)
    for start in range(0, _DRAWS, batch):
        stop = min(start + batch, _DRAWS)
        draws[start:stop] = paired[
            rng.integers(len(paired), size=(stop - start, len(paired)))
        ].mean(axis=1)
    ci = np.quantile(draws, [0.025, 0.975]).tolist()
    return {"drop": drop, "ci": [float(ci[0]), float(ci[1])], "passes": bool(ci[0] > 0.10)}


def decompose(correct, source, transfer, refit, strata, seed=23123):
    """Decompose paired policy hit changes and bootstrap within-stratum CIs."""
    depths = [
        _depths(values, name)
        for values, name in ((source, "source"), (transfer, "transfer"), (refit, "refit"))
    ]
    n = len(depths[0])
    if any(len(values) != n for values in depths[1:]):
        raise ValueError("all depth vectors must have equal lengths")
    matrix = _correctness(correct, n)
    groups = _groups(strata, n)
    names = ("source", "transfer", "refit")
    policies = {name: _policy_totals(matrix, depth, groups) for name, depth in zip(names, depths)}
    comparisons = (("transfer_minus_source", 1, 0), ("refit_minus_transfer", 2, 1))
    effects = {}
    rng = np.random.default_rng(seed)
    for label, new_i, old_i in comparisons:
        new_depth, old_depth = depths[new_i], depths[old_i]
        point = {
            "net_correct": policies[names[new_i]]["actual"] - policies[names[old_i]]["actual"],
            "change_random": policies[names[new_i]]["random"] - policies[names[old_i]]["random"],
            "change_adjacent": policies[names[new_i]]["adjacent"]
            - policies[names[old_i]]["adjacent"],
        }
        point["change_shape"] = point["change_random"] - point["change_adjacent"]
        point["residual_question_association"] = point["net_correct"] - point["change_random"]
        draws = np.zeros((_DRAWS, 5), dtype=np.float64)
        for ix in groups:
            size = len(ix)
            batch = max(1, min(_DRAWS, 1_000_000 // size))
            c = matrix[ix]
            old = old_depth[ix]
            new = new_depth[ix]
            for start in range(0, _DRAWS, batch):
                stop = min(start + batch, _DRAWS)
                sampled_ix = rng.integers(size, size=(stop - start, size))
                sampled_c = c[sampled_ix]
                sampled_old = old[sampled_ix]
                sampled_new = new[sampled_ix]
                rows = np.arange(stop - start)[:, None]
                cols = np.arange(size)[None, :]

                def refs(sampled_depth):
                    d = sampled_depth.astype(np.intp) - 1
                    selected = sampled_c[rows, cols, d]
                    means = np.stack([sampled_c[:, :, j].mean(axis=1) for j in (1, 2, 3)], axis=1)
                    freq = np.stack([(d == j).mean(axis=1) for j in (1, 2, 3)], axis=1)
                    random_total = size * np.sum(freq * means, axis=1)
                    mean_depth = sampled_depth.mean(axis=1)
                    lo = np.floor(mean_depth).astype(np.intp)
                    hi = np.ceil(mean_depth).astype(np.intp)
                    lo_mean = means[np.arange(stop - start), lo - 2]
                    hi_mean = means[np.arange(stop - start), hi - 2]
                    adjacent_mean = (hi - mean_depth) * lo_mean + (mean_depth - lo) * hi_mean
                    adjacent_mean = np.where(lo == hi, lo_mean, adjacent_mean)
                    adjacent_total = size * adjacent_mean
                    return selected.sum(axis=1), random_total, adjacent_total

                old_actual, old_random, old_adjacent = refs(sampled_old)
                new_actual, new_random, new_adjacent = refs(sampled_new)
                delta_random = new_random - old_random
                delta_adjacent = new_adjacent - old_adjacent
                delta_net = new_actual - old_actual
                draws[start:stop, 0] += delta_net
                draws[start:stop, 1] += delta_random
                draws[start:stop, 2] += delta_adjacent
                draws[start:stop, 3] += delta_random - delta_adjacent
                draws[start:stop, 4] += delta_net - delta_random
        keys = (
            "net_correct",
            "change_random",
            "change_adjacent",
            "change_shape",
            "residual_question_association",
        )
        effects[label] = {
            key: {
                "estimate": float(point[key]),
                "ci": [float(x) for x in np.quantile(draws[:, j], [0.025, 0.975])],
            }
            for j, key in enumerate(keys)
        }
    return {"policies": policies, "effects": effects}
