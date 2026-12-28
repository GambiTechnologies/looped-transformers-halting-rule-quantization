"""CPU acceptance tests for energy4_transfer.unpack and verify_frozen."""

import hashlib
import struct

import pytest
import torch

import energy4_transfer as et


def _pack(*vals: float) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _build(entries: list[tuple[str, list[int], bytes]]) -> tuple[bytes, dict]:
    unique = {}
    inventory = {}
    for name, shape, raw in entries:
        digest = _sha(raw)
        unique[digest] = raw
        inventory[name] = {"shape": shape, "moment": digest}
    blob = b"".join(unique[d] for d in sorted(unique))
    return blob, inventory


def _frozen() -> dict[str, str]:
    return {"vectors_sha256": "a" * 64, "tokens_sha256": "b" * 64, "inventory_sha256": "c" * 64}


def test_unpack_roundtrip_and_dedup():
    v1 = _pack(0.0, 2.5, 1.0)
    v2 = _pack(3.0, 4.0)
    blob, inv = _build([("a", [4, 3], v1), ("b", [5, 2], v2), ("c", [6, 3], v1)])
    out = et.unpack(blob, inv)
    assert set(out) == {"a", "b", "c"}
    for name, expected in [("a", [0.0, 2.5, 1.0]), ("b", [3.0, 4.0]), ("c", [0.0, 2.5, 1.0])]:
        t = out[name]
        assert isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.float32
        assert t.ndim == 1 and torch.equal(t, torch.tensor(expected, dtype=torch.float32))


def test_unpack_rejects_empty_and_length_errors():
    with pytest.raises(ValueError):
        et.unpack(b"", {})
    v = _pack(1.0, 2.0)
    blob, inv = _build([("a", [2, 2], v)])
    for bad in (b"", blob[:-1], blob[:-4], blob + _pack(1.0)):
        with pytest.raises(ValueError):
            et.unpack(bad, inv)
    with pytest.raises(ValueError):
        et.unpack(blob, {"a": {"shape": [2, 3], "moment": _sha(v)}})


def test_unpack_rejects_corrupt_missing_and_inconsistent_widths():
    v1, v2 = _pack(1.0, 2.0), _pack(3.0, 4.0)
    blob, inv = _build([("a", [2, 2], v1), ("b", [3, 2], v2)])
    corrupt = bytes([blob[0] ^ 0x01]) + blob[1:]
    with pytest.raises(ValueError):
        et.unpack(corrupt, inv)
    with pytest.raises(ValueError):
        et.unpack(v1, inv)
    with pytest.raises(ValueError):
        et.unpack(blob, {"a": {"shape": [2, 2], "moment": "0" * 64}})
    with pytest.raises(ValueError):
        et.unpack(
            v1,
            {
                "a": {"shape": [2, 2], "moment": _sha(v1)},
                "b": {"shape": [2, 3], "moment": _sha(v1)},
            },
        )


@pytest.mark.parametrize(
    "vals", [(0.0, 0.0), (1.0, -0.5), (1.0, float("nan")), (1.0, float("inf"))]
)
def test_unpack_rejects_invalid_values(vals):
    raw = _pack(*vals)
    blob, inv = _build([("a", [2, len(vals)], raw)])
    with pytest.raises(ValueError):
        et.unpack(blob, inv)


def test_verify_frozen_accepts_and_rejects():
    f = _frozen()
    et.verify_frozen({"frozen": dict(f), "oracle_frozen": dict(f)}, {"frozen": dict(f)})
    bad_cases = [
        ({"oracle_frozen": dict(f)}, {"frozen": dict(f)}),
        ({"frozen": dict(f)}, {"frozen": dict(f)}),
        ({"frozen": dict(f), "oracle_frozen": dict(f)}, {}),
        (
            {"frozen": dict(f), "oracle_frozen": dict(f)},
            {"frozen": {"vectors_sha256": f["vectors_sha256"]}},
        ),
        (
            {"frozen": {**f, "tokens_sha256": "0" * 64}, "oracle_frozen": dict(f)},
            {"frozen": dict(f)},
        ),
        (
            {"frozen": dict(f), "oracle_frozen": {**f, "inventory_sha256": "0" * 64}},
            {"frozen": dict(f)},
        ),
        ({"frozen": {**f, "extra": "x"}, "oracle_frozen": dict(f)}, {"frozen": dict(f)}),
    ]
    for report, data in bad_cases:
        with pytest.raises(ValueError):
            et.verify_frozen(report, data)
