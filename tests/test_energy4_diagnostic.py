"""Compact CPU-only acceptance tests for energy4_diagnostic."""

import base64
import copy
import hashlib

import numpy as np
import pytest
import torch

import energy4_diagnostic as mod

FIELDS = ("moment", "source", "packed", "scale", "offset")


def _raw_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _b64_f32(values) -> str:
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def _inv_row(n: int, moment: torch.Tensor, tag: str) -> dict:
    return {
        "shape": [n, moment.numel()],
        "moment": _raw_sha256(moment),
        "source": f"{tag}s" * 32,
        "packed": f"{tag}p" * 32,
        "scale": f"{tag}c" * 32,
        "offset": f"{tag}o" * 32,
        "extra": 1,
    }


def _pair_fixture():
    m_a = torch.tensor([1.0, 0.0, 2.5], dtype=torch.float32)
    m_b = torch.tensor([0.25, 3.0], dtype=torch.float32)
    return {"z_proj": m_a, "a_proj": m_b}, {
        "z_proj": _inv_row(4, m_a, "a"),
        "a_proj": _inv_row(2, m_b, "b"),
    }


@pytest.mark.parametrize(
    "tensor",
    [
        torch.tensor([[1.0, -2.5], [3.25, 0.0]], dtype=torch.float32),
        torch.tensor([[1.0, -2.5], [3.25, 0.0]], dtype=torch.bfloat16),
        torch.tensor([[1, -2], [300, 0]], dtype=torch.int32),
    ],
)
def test_fingerprint_dtypes_and_noncontiguous(tensor):
    view = tensor.t()
    assert not view.is_contiguous()
    assert mod.fingerprint(tensor) == _raw_sha256(tensor)
    assert mod.fingerprint(view) == _raw_sha256(view) == mod.fingerprint(view.contiguous())


def test_encode_and_restore_roundtrip():
    moments, inventory = _pair_fixture()
    encoded = mod.encode_moments(moments)
    assert set(encoded) == set(moments)
    for name, payload in encoded.items():
        assert isinstance(payload, str) and payload.isascii()
        assert base64.b64decode(payload, validate=True) == (
            moments[name].numpy().astype("<f4", copy=False).tobytes()
        )
    restored = mod.restore_moments(encoded, inventory)
    assert set(restored) == set(moments)
    for name, tensor in restored.items():
        assert tensor.device.type == "cpu" and tensor.dtype == torch.float32 and tensor.ndim == 1
        assert torch.equal(tensor, moments[name])


def test_restore_rejects_malformed_inputs():
    moments, inventory = _pair_fixture()
    encoded = mod.encode_moments(moments)
    bad_cases = [
        ({k: v for k, v in encoded.items() if k != "a_proj"}, inventory),
        ({**encoded, "extra_proj": _b64_f32([1.0])}, inventory),
        ({**encoded, "a_proj": _b64_f32([1.0, 2.0])}, inventory),
        ({**encoded, "a_proj": _b64_f32([0.25])}, inventory),
        ({**encoded, "a_proj": _b64_f32([0.25, 3.0, 1.0])}, inventory),
        ({**encoded, "a_proj": encoded["a_proj"] + "\n"}, inventory),
        ({**encoded, "a_proj": "!!!not-base64!!!"}, inventory),
        ({**encoded, "a_proj": _b64_f32([0.25, float("nan")])}, inventory),
        ({**encoded, "a_proj": _b64_f32([0.25, float("inf")])}, inventory),
        ({**encoded, "a_proj": _b64_f32([0.25, -1.0])}, inventory),
        ({**encoded, "a_proj": _b64_f32([0.0, 0.0])}, inventory),
    ]
    for bad_enc, inv in bad_cases:
        with pytest.raises(ValueError):
            mod.restore_moments(bad_enc, inv)
    for bad_shape in ([2, 0], [2, -1], [2, 3]):
        inv = copy.deepcopy(inventory)
        inv["a_proj"]["shape"] = bad_shape
        with pytest.raises(ValueError):
            mod.restore_moments(encoded, inv)
    inv_bad_hash = copy.deepcopy(inventory)
    inv_bad_hash["a_proj"]["moment"] = "0" * 64
    with pytest.raises(ValueError):
        mod.restore_moments(encoded, inv_bad_hash)


def test_changed_sorting_and_empty_lists():
    _, left = _pair_fixture()
    right = copy.deepcopy(left)
    assert mod.changed(left, right) == {f: [] for f in FIELDS}
    for name in ("z_proj", "a_proj"):
        right[name]["packed"] = "f" * 64
    right["z_proj"]["moment"] = "e" * 64
    result = mod.changed(left, right)
    assert result == {
        "moment": ["z_proj"],
        "source": [],
        "packed": ["a_proj", "z_proj"],
        "scale": [],
        "offset": [],
    }


def test_changed_rejects_incongruent_inventory():
    _, left = _pair_fixture()
    missing_name = copy.deepcopy(left)
    missing_name.pop("a_proj")
    bad_shape = copy.deepcopy(left)
    bad_shape["a_proj"]["shape"] = [3, 2]
    missing_field = copy.deepcopy(left)
    missing_field["z_proj"].pop("offset")
    for bad in (missing_name, bad_shape, missing_field):
        with pytest.raises(ValueError):
            mod.changed(left, bad)
