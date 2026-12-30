"""CPU-only acceptance tests for the v2 transfer and quantization contracts."""

import random
from types import SimpleNamespace

import pytest
import torch
from torch import nn


def _pool(size=1100):
    return [
        {
            "id": f"train-{i}",
            "question": f"Question {i}",
            "choices": ["a", "b", "c", "d"],
            "gold": i % 4,
            "prompt": f"Prompt {i}",
            "tokens": i % 17,
        }
        for i in range(size)
    ]


def test_select_deterministic_nested_and_exclusions():
    from v2_data import select

    pool = _pool()
    excluded = {"train-1", "train-23", "train-999", "train-absent"}
    candidates = sorted((r for r in pool if r["id"] not in excluded), key=lambda r: r["id"])
    random.Random("23123-v2-sciq").shuffle(candidates)
    expected = sorted(candidates[:900], key=lambda r: (r["tokens"], r["id"]))
    chosen, nested = select(list(reversed(pool)), excluded)
    assert chosen == expected
    assert all(any(row is original for original in pool) for row in chosen)
    assert nested == {row["id"] for row in candidates[:400]}
    assert isinstance(nested, set) and len(nested) == 400
    assert select(pool, excluded) == (chosen, nested)
    assert not ({r["id"] for r in chosen} & excluded)


@pytest.mark.parametrize("case", ["duplicate", "non_train", "undersize"])
def test_select_rejects_invalid_pool(case):
    from v2_data import select

    pool = _pool(901)
    excluded = set()
    if case == "duplicate":
        pool.append(pool[0].copy())
    elif case == "non_train":
        pool[0]["id"] = "test-0"
    else:
        excluded = {"train-0", "train-1"}
    with pytest.raises(ValueError):
        select(pool, excluded)


def _reference_gptq(weight, gram):
    # Scalar updates deliberately traverse every later column, including later groups.
    w = weight.float().clone()
    h = gram.float().clone()
    dead = h.diag() == 0
    for j in range(h.shape[0]):
        if dead[j]:
            h[j, j] = 1
            w[:, j] = 0
    h.diagonal().add_(0.01 * h.diag().mean())
    upper = torch.linalg.cholesky(torch.linalg.inv(h), upper=True)
    n, k = w.shape
    codes = torch.empty((n, k), dtype=torch.uint8)
    meta = torch.empty((k // 128, n, 2), dtype=torch.bfloat16)
    for start in range(0, k, 128):
        for row in range(n):
            block = w[row, start : start + 128]
            lo = min(0.0, block.min().item())
            hi = max(0.0, block.max().item())
            if lo == hi == 0:
                lo, hi = -1.0, 1.0
            scale = (hi - lo) / 15
            zero = round(-lo / scale)
            meta[start // 128, row] = torch.tensor([scale, (8 - zero) * scale])
            for j in range(start, start + 128):
                value = w[row, j].item()
                code = max(0, min(15, round(value / scale) + zero))
                codes[row, j] = code
                error = (value - scale * (code - zero)) / upper[j, j].item()
                for col in range(j + 1, k):
                    w[row, col] -= error * upper[j, col].item()
    return codes, meta


def test_gptq_scalar_feedback_across_groups_and_inputs_unchanged():
    from v2_gptq import gptq_codes

    generator = torch.Generator().manual_seed(456)
    weight = torch.randn(2, 256, generator=generator) * 0.7
    # Dense SPD correlations produce both within-group and cross-group feedback.
    a = torch.randn(256, 256, generator=generator) / 16
    gram = a.T @ a + torch.eye(256) * 0.5
    before_w, before_g = weight.clone(), gram.clone()
    expected_codes, expected_meta = _reference_gptq(weight, gram)
    codes, meta = gptq_codes(weight, gram)
    assert codes.dtype == torch.uint8 and codes.shape == (2, 256)
    assert meta.dtype == torch.bfloat16 and meta.shape == (2, 2, 2)
    assert int(codes.max()) <= 15
    assert torch.equal(codes, expected_codes)
    assert torch.equal(meta, expected_meta)
    assert torch.equal(weight, before_w) and torch.equal(gram, before_g)


def test_gptq_zero_and_dead_columns():
    from v2_gptq import gptq_codes

    weight = torch.zeros(2, 128)
    weight[1, 7] = 9
    gram = torch.eye(128)
    gram[7, 7] = 0
    w_before, g_before = weight.clone(), gram.clone()
    codes, meta = gptq_codes(weight, gram)
    expected_codes, expected_meta = _reference_gptq(weight, gram)
    assert torch.equal(codes, expected_codes)
    assert torch.equal(meta, expected_meta)
    assert torch.equal(weight, w_before) and torch.equal(gram, g_before)


@pytest.mark.parametrize("case", ["weight_rank", "zero_k", "group", "gram_shape", "nan", "inf"])
def test_gptq_rejects_bad_inputs(case):
    from v2_gptq import gptq_codes

    weight, gram = torch.zeros(1, 128), torch.eye(128)
    if case == "weight_rank":
        weight = weight.squeeze(0)
    elif case == "zero_k":
        weight, gram = torch.empty(1, 0), torch.empty(0, 0)
    elif case == "group":
        weight, gram = torch.zeros(1, 127), torch.eye(127)
    elif case == "gram_shape":
        gram = torch.eye(127)
    elif case == "nan":
        weight[0, 0] = float("nan")
    else:
        gram[0, 0] = float("inf")
    with pytest.raises(ValueError):
        gptq_codes(weight, gram)


def _model(count, projections=7, steps=4):
    model = nn.Module()
    model.config = SimpleNamespace(total_ut_steps=steps)
    model.model = nn.Module()
    model.model.layers = nn.ModuleList(
        nn.Sequential(*(nn.Linear(1, 1) for _ in range(projections))) for _ in range(count)
    )
    return model


@pytest.mark.parametrize("layers", [24, 48])
def test_check_layout_accepts_valid_models(layers):
    from v2_study import check_layout

    check_layout(_model(layers), layers)


@pytest.mark.parametrize("case", ["steps", "count", "too_few", "too_many", "unsupported"])
def test_check_layout_rejects_invalid_models(case):
    from v2_study import check_layout

    model = _model(24)
    layers = 24
    if case == "steps":
        model.config.total_ut_steps = 3
    elif case == "count":
        model.model.layers = model.model.layers[:-1]
    elif case == "too_few":
        model.model.layers[3] = nn.Sequential(*(nn.Linear(1, 1) for _ in range(6)))
    elif case == "too_many":
        model.model.layers[3].append(nn.Linear(1, 1))
    else:
        layers = 23
    with pytest.raises(ValueError):
        check_layout(model, layers)


def test_debug_rows_rejects_invalid_whole_file_digest(tmp_path):
    from v2_study import debug_rows

    path = tmp_path / "debug.jsonl"
    path.write_text("".join(f'{{"id":"train-{i}","prompt":"p","extra":1}}\n' for i in range(12)))
    with pytest.raises(ValueError):
        debug_rows(path)
