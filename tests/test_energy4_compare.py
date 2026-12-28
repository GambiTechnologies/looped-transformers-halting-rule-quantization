"""Compact CPU acceptance tests for energy4_compare."""

import copy
import hashlib

import pytest
import torch

import energy4_compare as mod
from energy4_diagnostic import encode_moments


def _sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def _vectors_fixture():
    shared = torch.tensor([1.0, 0.0, 2.5], dtype=torch.float32)
    other = torch.tensor([0.5, 3.0], dtype=torch.float32)
    h_shared, h_other = _sha256(shared), _sha256(other)
    encoded = encode_moments({"q": shared, "v": other})
    inventory = {
        "q": {"shape": [4, 3], "moment": h_shared},
        "k": {"shape": [4, 3], "moment": h_shared},
        "v": {"shape": [2, 2], "moment": h_other},
    }
    unique = {h_shared: encoded["q"], h_other: encoded["v"]}
    return inventory, unique, {"q": shared, "k": shared, "v": other}


def _audit():
    return {
        "bf16": {"bytes": 2869305346, "packed": 0, "packed_hash": None},
        "loop": {"bytes": 1058152450, "packed": 168, "packed_hash": "a" * 64},
    }


def test_vectors_shared_and_roundtrip():
    inventory, unique, expected = _vectors_fixture()
    actual = mod.vectors(inventory, unique)
    assert set(actual) == {"q", "k", "v"}
    for name, ref in expected.items():
        got = actual[name]
        assert got.device.type == "cpu" and got.dtype == torch.float32 and got.ndim == 1
        assert torch.equal(got, ref)


def test_vectors_rejects_missing_extra_and_tamper():
    inventory, unique, _ = _vectors_fixture()
    h_shared = inventory["q"]["moment"]
    h_other = inventory["v"]["moment"]
    extra_v = torch.tensor([4.0], dtype=torch.float32)
    tampered = encode_moments({"v": torch.tensor([0.5, 9.0], dtype=torch.float32)})["v"]
    bad_cases = [
        (inventory, {h_shared: unique[h_shared]}),  # missing unique vector
        (inventory, {**unique, _sha256(extra_v): encode_moments({"x": extra_v})["x"]}),  # extra
        (inventory, {h_shared: unique[h_shared], h_other: tampered}),  # hash mismatch
        (inventory, {h_shared: unique[h_shared], h_other: "!!!bad!!!"}),  # invalid base64
        ({}, unique),  # empty inventory / uncovered unique
    ]
    for inv, uniq in bad_cases:
        with pytest.raises(ValueError):
            mod.vectors(inv, uniq)
    bad_inv = copy.deepcopy(inventory)
    bad_inv["q"]["shape"] = [4, 2]
    with pytest.raises(ValueError):
        mod.vectors(bad_inv, unique)


def test_diff_fields_normal_and_same_count_diff_bytes():
    local, remote = _audit(), _audit()
    assert mod.diff_fields(local, remote) == []
    remote["bf16"]["bytes"] += 16
    remote["loop"]["bytes"] -= 8
    assert mod.diff_fields(local, remote) == ["bf16.bytes", "loop.bytes"]
    remote["loop"]["packed_hash"] = "b" * 64
    assert mod.diff_fields(local, remote) == ["bf16.bytes", "loop.bytes", "loop.packed_hash"]


def test_diff_fields_rejects_malformed_records():
    base = _audit()
    missing = copy.deepcopy(base)
    del missing["loop"]["packed_hash"]
    bad_records = [missing, {**copy.deepcopy(base), "extra": {}}]
    for path, val in (
        (("bf16", "extra"), 1),
        (("bf16", "packed"), 1),
        (("loop", "packed"), True),
        (("loop", "packed_hash"), "g" * 64),
        (("loop", "packed_hash"), "a" * 63),
    ):
        bad = copy.deepcopy(base)
        bad[path[0]][path[1]] = val
        bad_records.append(bad)
    for bad in bad_records:
        with pytest.raises(ValueError):
            mod.diff_fields(base, bad)
        with pytest.raises(ValueError):
            mod.diff_fields(bad, base)


def _totals_fixture():
    env = {"gpu": "RTX", "torch": "2.4", "cuda": "12.1", "transformers": "4.44", "python": "3.11"}

    def inv(tag):
        return {
            "q": {
                "shape": [2, 128],
                "source": "s",
                "moment": tag,
                "packed": tag,
                "scale": tag,
                "offset": "o",
            },
            "v": {
                "shape": [1, 128],
                "source": "s",
                "moment": "m",
                "packed": "p",
                "scale": "c",
                "offset": "o",
            },
        }

    local = {**env, "inventory": inv("a"), "observed": _audit()}
    remote = {"inventory": inv("b"), "observed": _audit()}
    record = {
        "environment": dict(env),
        "inventory": inv("b"),
        "observed": _audit(),
        "residual_fields": [],
        "residual_projections": {k: [] for k in ("source", "moment", "packed", "scale", "offset")},
        "counts": {
            "q": {
                "codes": 3,
                "weights": 256,
                "scale": 1,
                "offset": 0,
                "groups": 2,
                "moments": 4,
                "channels": 128,
            },
            "v": {
                "codes": 0,
                "weights": 128,
                "scale": 0,
                "offset": 0,
                "groups": 1,
                "moments": 0,
                "channels": 128,
            },
        },
    }
    return local, remote, record


def test_totals_valid_sums_counts():
    local, remote, record = _totals_fixture()
    expected = {
        "codes": 3,
        "weights": 384,
        "scale": 1,
        "offset": 0,
        "groups": 3,
        "moments": 4,
        "channels": 256,
    }
    assert mod.totals(local, remote, record) == expected


def test_totals_rejects_bad_residuals_keys_and_counts():
    local, remote, base = _totals_fixture()
    cases = [
        lambda rem, rec: rec.__setitem__("residual_fields", ["bf16.bytes"]),
        lambda rem, rec: rec["residual_projections"].__setitem__("packed", ["q"]),
        lambda rem, rec: rec["counts"].pop("v"),
        lambda rem, rec: rec["inventory"]["q"].__setitem__("source", "x"),
        lambda rem, rec: (
            rem["inventory"]["q"].__setitem__("moment", "c"),
            rec["residual_projections"].__setitem__("moment", ["q"]),
        ),
        lambda rem, rec: rec["counts"]["q"].__setitem__("weights", 255),
        lambda rem, rec: rec["counts"]["q"].__setitem__("groups", 3),
        lambda rem, rec: rec["counts"]["q"].__setitem__("channels", 64),
        lambda rem, rec: rec["counts"]["q"].__setitem__("codes", True),
        lambda rem, rec: rec["counts"]["q"].__setitem__("codes", 257),
        lambda rem, rec: rec["counts"]["q"].__setitem__("codes", 0),
        lambda rem, rec: rec["counts"]["q"].__setitem__("offset", 1),
        lambda rem, rec: rec["counts"]["v"].__setitem__("extra", 2),
        lambda rem, rec: rec["counts"]["v"].pop("scale"),
        lambda rem, rec: rec["counts"]["v"].__setitem__("groups", True),
    ]
    for mutate in cases:
        rem, rec = copy.deepcopy(remote), copy.deepcopy(base)
        mutate(rem, rec)
        with pytest.raises(ValueError):
            mod.totals(local, rem, rec)


def test_totals_rejects_environment_mismatch():
    local, remote, base = _totals_fixture()
    for env in (
        {**base["environment"], "gpu": "A100"},
        {k: v for k, v in base["environment"].items() if k != "python"},
        {**base["environment"], "extra": "x"},
    ):
        rec = copy.deepcopy(base)
        rec["environment"] = env
        with pytest.raises(ValueError):
            mod.totals(local, remote, rec)
