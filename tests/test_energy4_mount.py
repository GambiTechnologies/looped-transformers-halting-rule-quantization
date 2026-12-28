"""CPU-only tests for energy4_transfer.read_mounted and mounted command()."""

import base64
import hashlib
from io import BytesIO
import json
import tarfile

import pytest

import energy4_transfer as et

SIZE = 1_130_496
FROZEN_KEYS = {"vectors_sha256", "tokens_sha256", "inventory_sha256"}


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _is_hex64(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _archive_files() -> dict[str, bytes]:
    cmd = et.command()
    raw = base64.b64decode("".join(cmd[4:]))
    with tarfile.open(fileobj=BytesIO(raw)) as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def test_read_mounted_returns_valid_bytes(tmp_path):
    data = bytes([0xA5]) * SIZE
    path = tmp_path / "rtx.bin"
    path.write_bytes(data)
    assert et.read_mounted(path, _sha(data)) == data


def test_read_mounted_rejects_missing_and_symlink(tmp_path):
    data = b"\x01" * SIZE
    digest = _sha(data)
    missing = tmp_path / "missing.bin"
    with pytest.raises((OSError, ValueError)):
        et.read_mounted(missing, digest)

    real = tmp_path / "real.bin"
    real.write_bytes(data)
    link = tmp_path / "link.bin"
    link.symlink_to(real)
    with pytest.raises((OSError, ValueError)):
        et.read_mounted(link, digest)


@pytest.mark.parametrize("length", [SIZE - 1, SIZE + 1])
def test_read_mounted_rejects_bad_length(tmp_path, length):
    data = b"\x02" * length
    path = tmp_path / f"rtx_{length}.bin"
    path.write_bytes(data)
    with pytest.raises((OSError, ValueError)):
        et.read_mounted(path, _sha(data))


def test_read_mounted_rejects_wrong_hash(tmp_path):
    data = b"\x03" * SIZE
    path = tmp_path / "rtx.bin"
    path.write_bytes(data)
    digest = _sha(data)
    wrong = digest[:-1] + ("0" if digest[-1] != "0" else "1")
    with pytest.raises((OSError, ValueError)):
        et.read_mounted(path, wrong)


def test_command_archive_has_frozen_hashes_without_basis_or_payloads():
    files = _archive_files()
    assert "inputs.json" in files
    assert "inventory.json" in files
    assert "rtx.bin" not in files
    assert "correction.xz" not in files

    inputs = json.loads(files["inputs.json"])
    assert "basis" not in inputs
    frozen = inputs.get("frozen")
    assert isinstance(frozen, dict) and set(frozen) == FROZEN_KEYS
    assert all(_is_hex64(v) for v in frozen.values())

    inventory = json.loads(files["inventory.json"])
    assert isinstance(inventory, dict) and inventory


def test_command_archive_keeps_receipt_paths_unchanged():
    files = _archive_files()
    assert b'"frozen"' in files["arc_study.py"]
    assert b'"oracle_frozen"' in files["arc2_checks.py"]
    assert b'out / "oracle_frozen.json"' in files["energy4_inference.py"]
    assert b'Path("diagnostics") / f"{receipt}.json"' in files["energy4_transfer.py"]
