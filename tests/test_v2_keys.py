"""Synthetic source and receipt checks for the V2 report."""


def _synthetic_exports(tmp_path, monkeypatch):
    import hashlib
    import json
    from random import Random

    import pyarrow as pa
    import pyarrow.parquet as pq

    import data
    import transfer_data
    from arc_data import normalize

    monkeypatch.chdir(tmp_path)
    raw = tmp_path / ".cache/v2/raw/train.parquet"
    raw.parent.mkdir(parents=True)
    rows = [
        dict(
            question="What color is a clear sky?",
            correct_answer="blue",
            distractor1="green",
            distractor2="orange",
            distractor3="purple",
            support="",
        ),
        dict(
            question="What freezes into ice?",
            correct_answer="water",
            distractor1="sand",
            distractor2="iron",
            distractor3="wood",
            support="",
        ),
    ]
    pq.write_table(pa.Table.from_pylist(rows), raw)
    pin_path = tmp_path / "data/transfer_sources.json"
    pin_path.parent.mkdir()
    pin = {
        "repo": "synthetic/sciq",
        "revision": "synthetic",
        "license": "test",
        "attribution": "synthetic",
        "rows": {"train": 2, "validation": 0, "test": 0},
        "sha256": {
            "train": hashlib.sha256(raw.read_bytes()).hexdigest(),
            "validation": "0" * 64,
            "test": "0" * 64,
        },
    }
    pin_path.write_text(json.dumps(pin))
    exports = {"canonical": [], "views": [], "keys": {}}
    items = []
    for i, row in enumerate(rows):
        ident = f"train-{i}"
        choices = [
            normalize(row[k])
            for k in ("correct_answer", "distractor1", "distractor2", "distractor3")
        ]
        answer = choices[0]
        Random(f"{data.SEED}-option-{ident}").shuffle(choices)
        exports["keys"][ident] = choices.index(answer)
        prompts = list(transfer_data.views(normalize(row["question"]), choices))
        block = "v2-0"

        def record(prompt):
            return dict(
                id=ident,
                block=block,
                tokens=len(prompt.encode()),
                sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                prompt=prompt,
            )

        canonical = record(prompts[0][2])
        exports["canonical"].append(canonical)
        items.append(
            {k: canonical[k] for k in ("id", "block", "tokens", "sha256")} | {"nested": i == 0}
        )
        if i == 0:
            for content_shift, label_shift, prompt in prompts:
                exports["views"].append(
                    record(prompt) | dict(content_shift=content_shift, label_shift=label_shift)
                )
    return exports, items, ["train-0"], pin_path


def test_verify_gold_accepts_synthetic_source(tmp_path, monkeypatch):
    import v2_report

    exports, items, nested, _ = _synthetic_exports(tmp_path, monkeypatch)
    v2_report._verify_gold(exports, items, nested)


def test_verify_gold_rejects_answer_drift(tmp_path, monkeypatch):
    import copy
    import hashlib

    import pytest
    import v2_report

    exports, items, nested, _ = _synthetic_exports(tmp_path, monkeypatch)
    v2_report._verify_gold(exports, items, nested)

    def change_prompt(record, prompt):
        record["prompt"] = prompt
        record["sha256"] = hashlib.sha256(prompt.encode()).hexdigest()

    bad_key = copy.deepcopy(exports)
    bad_key["keys"]["train-0"] = (bad_key["keys"]["train-0"] + 1) % 4
    bad_letter = copy.deepcopy(exports)
    view = bad_letter["views"][1]
    lines = view["prompt"].splitlines()
    lines[-5], lines[-4] = lines[-4][:1] + lines[-5][1:], lines[-5][:1] + lines[-4][1:]
    change_prompt(view, "\n".join(lines))
    bad_text = copy.deepcopy(exports)
    view = bad_text["views"][2]
    lines = view["prompt"].splitlines()
    lines[-5], lines[-4] = lines[-5][:3] + lines[-4][3:], lines[-4][:3] + lines[-5][3:]
    change_prompt(view, "\n".join(lines))
    bad_canonical = copy.deepcopy(exports)
    canonical = bad_canonical["canonical"][1]
    change_prompt(canonical, canonical["prompt"].replace("water", "mist"))
    bad_items = copy.deepcopy(items)
    bad_items[1]["sha256"] = canonical["sha256"]
    for changed, manifest in (
        (bad_key, items),
        (bad_letter, items),
        (bad_text, items),
        (bad_canonical, bad_items),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            v2_report._verify_gold(changed, manifest, nested)


def test_verify_gold_rejects_changed_source_pin(tmp_path, monkeypatch):
    import json

    import pytest
    import v2_report

    exports, items, nested, pin_path = _synthetic_exports(tmp_path, monkeypatch)
    v2_report._verify_gold(exports, items, nested)
    pin = json.loads(pin_path.read_text())
    pin["sha256"]["train"] = "0" * 64
    pin_path.write_text(json.dumps(pin))
    with pytest.raises((ValueError, RuntimeError)):
        v2_report._verify_gold(exports, items, nested)


def test_validate_receipts_requires_success_and_current_design(tmp_path, monkeypatch):
    import hashlib

    import pytest
    import v2_report

    monkeypatch.chdir(tmp_path)
    design = tmp_path / "results/v2/design.json"
    design.parent.mkdir(parents=True)
    design.write_text('{"synthetic": true}\n')
    root = tmp_path / "results/v2/run"
    root.mkdir()
    log = root.with_suffix(".log")
    receipt = root.with_suffix(".inputs.sha256")
    success = "Exit status: 0\nFinished with result: success\nstatus=0/SUCCESS\n"
    checksum = hashlib.sha256(design.read_bytes()).hexdigest()
    log.write_text(success)
    receipt.write_text(f"{checksum}  results/v2/design.json\n")
    v2_report._validate_receipts(root)
    for invalid in (
        "",
        "Exit status: 0\n",
        "Finished with result: success\n",
        "status=0/SUCCESS\n",
        success.replace("status=0/SUCCESS", "status=1/FAILURE"),
    ):
        log.write_text(invalid)
        with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
            v2_report._validate_receipts(root)
    log.write_text(success)
    receipt.write_text(f"{'0' * 64}  results/v2/design.json\n")
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        v2_report._validate_receipts(root)
    receipt.unlink()
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        v2_report._validate_receipts(root)
    receipt.write_text(f"{checksum}  results/v2/design.json\n")
    log.unlink()
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        v2_report._validate_receipts(root)
