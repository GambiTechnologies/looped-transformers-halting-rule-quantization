"""CPU tests for energy4_transfer.difference and recover."""

import hashlib
import struct

import pytest

import energy4_transfer as et


def _pack(*vals: float) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def test_roundtrip_exact():
    anchor = _pack(1.0, -2.5, 0.0, 3.25, 100.0, 1e-4)
    for target in (anchor, _pack(1.0, -2.5, 0.5, 3.5, 99.75, 2e-4)):
        corr = et.difference(target, anchor)
        assert isinstance(corr, bytes) and len(corr) > 0
        assert et.recover(anchor, corr, _sha(target)) == target


def test_difference_rejects_invalid_sizes_and_empty():
    for target, anchor in [
        (b"", b""),
        (b"", _pack(1.0)),
        (_pack(1.0), b""),
        (b"\x00\x01\x02", b"\x00\x01\x02"),
        (_pack(1.0, 2.0), _pack(1.0)),
        (_pack(1.0), _pack(1.0, 2.0)),
        (_pack(1.0), _pack(1.0) + b"\x00"),
    ]:
        with pytest.raises(ValueError):
            et.difference(target, anchor)


def test_recover_rejects_invalid_anchor_corrupt_and_wrong_digest():
    target = _pack(1.0, -2.0, 3.0, 4.0)
    anchor = _pack(1.0, -1.5, 3.25, 4.0)
    corr = et.difference(target, anchor)
    digest = _sha(target)
    mid = len(corr) // 2
    flipped_mid = corr[:mid] + bytes([corr[mid] ^ 0xFF]) + corr[mid + 1 :]
    for bad_anchor in (b"", b"\x00\x01", _pack(1.0), _pack(1.0, -1.5, 3.25, 4.0, 5.0)):
        with pytest.raises(ValueError):
            et.recover(bad_anchor, corr, digest)
    with pytest.raises(ValueError):
        et.recover(_pack(2.0, -1.5, 3.25, 4.0), corr, digest)
    for bad_corr in (
        b"",
        bytes([corr[0] ^ 0x01]) + corr[1:],
        flipped_mid,
        corr[:-1],
        corr + b"\x00",
    ):
        with pytest.raises(ValueError):
            et.recover(anchor, bad_corr, digest)
    for bad_digest in ("0" * 64, digest[:-1] + ("0" if digest[-1] != "0" else "1"), "", "not-hex"):
        with pytest.raises(ValueError):
            et.recover(anchor, corr, bad_digest)
