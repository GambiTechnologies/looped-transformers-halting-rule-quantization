"""Transfer the frozen RTX statistics into a private copy of the B2 runner."""

import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

import torch

import energy4_bundle as bundle
from energy4_diagnostic import fingerprint, restore_moments, verify_local
from run import write

ROOT = Path("results/energy4/B3")
REFERENCE = Path("results/energy4/packing/rtx.json")
VECTORS = ROOT / "rtx.bin"


def unpack(blob, inventory):
    """One little-endian FP32 vector per distinct moment hash, in sorted hash order."""
    widths = {}
    for row in inventory.values():
        k = row["shape"][1]
        if type(k) is not int or k <= 0 or widths.setdefault(row["moment"], k) != k:
            raise ValueError("Inconsistent vector width")
    if not widths or len(blob) != 4 * sum(widths.values()):
        raise ValueError("Incorrect frozen file length")
    offset = 0
    unique = {}
    for key, width in sorted(widths.items()):
        end = offset + 4 * width
        unique[key] = base64.b64encode(blob[offset:end]).decode()
        offset = end
    return restore_moments({k: unique[v["moment"]] for k, v in inventory.items()}, inventory)


def signature(blob, inventory, tokens_sha256):
    return dict(
        vectors_sha256=sha256(blob).hexdigest(),
        tokens_sha256=tokens_sha256,
        inventory_sha256=sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest(),
    )


def verify_frozen(report, data):
    expected = data.get("frozen")
    if (
        not isinstance(expected, dict)
        or set(expected) != {"vectors_sha256", "tokens_sha256", "inventory_sha256"}
        or any(report.get(k) != expected for k in ("frozen", "oracle_frozen"))
    ):
        raise ValueError("Frozen calibration evidence is missing or changed")


def frozen(model, samples, receipt):
    """Used separately for packing and the real-activation oracle, never for timing."""
    data = json.loads(Path("inputs.json").read_text())
    inventory = json.loads(Path("inventory.json").read_text())
    blob = Path("rtx.bin").read_bytes()
    tokens = sha256(json.dumps(list(samples)).encode()).hexdigest()
    observed = signature(blob, inventory, tokens)
    if observed != data["frozen"]:
        raise ValueError("Calibration provenance mismatch")
    moments = unpack(blob, inventory)
    layers = {
        k: m
        for k, m in model.named_modules()
        if k.startswith("model.layers.") and isinstance(m, torch.nn.Linear)
    }
    if len(layers) != 168 or layers.keys() != moments.keys():
        raise ValueError("Unexpected projection coverage")
    for k, layer in layers.items():
        ref = inventory[k]
        if (
            layer.weight.dtype != torch.bfloat16
            or list(layer.weight.shape) != ref["shape"]
            or fingerprint(layer.weight) != ref["source"]
        ):
            raise ValueError(f"Source weight drift in {k}")
    write(Path("diagnostics") / f"{receipt}.json", observed)
    return {k: v.cuda() for k, v in moments.items()}


def inputs():
    data = bundle.inputs()
    prior = json.loads(REFERENCE.with_name("run.json").read_text())
    if sha256(REFERENCE.read_bytes()).hexdigest() != prior["sha256"][str(REFERENCE)]:
        raise ValueError("RTX record changed")
    rtx = json.loads(REFERENCE.read_text())
    verify_local(rtx)
    if rtx["sources"] != data["sources"]:
        raise ValueError("Different checkpoint or training source")
    blob = VECTORS.read_bytes()
    inventory = rtx["inventory"]
    unpack(blob, inventory)
    data["frozen"] = signature(blob, inventory, rtx["tokens_sha256"])
    return data


def archive():
    """Adapt only the verified B2 archive. Its original sources remain replayable."""
    original = bundle.archive()
    manifest = json.loads(Path("results/energy4/B2/run.json").read_text())
    if sha256(original).hexdigest() != manifest["archive_sha256"]:
        raise ValueError("B2 archive drift")
    with tarfile.open(fileobj=BytesIO(original)) as tar:
        files = {name: tar.extractfile(name).read() for name in tar.getnames()}
    files["inputs.json"] = json.dumps(inputs()).encode()
    files["inventory.json"] = json.dumps(json.loads(REFERENCE.read_text())["inventory"]).encode()
    files["rtx.bin"] = VECTORS.read_bytes()
    for path in ("energy4_transfer.py", "energy4_diagnostic.py"):
        files[path] = Path(path).read_bytes()

    def replace(path, old, new):
        if files[path].count(old.encode()) != 1:
            raise ValueError(f"Expected one calibration site in {path}")
        files[path] = files[path].replace(old.encode(), new.encode())

    for path, model, receipt in (
        ("arc_study.py", "model", "frozen"),
        ("arc2_checks.py", 'models["bf16"]', "oracle_frozen"),
    ):
        args = f'{model}, windows(tok, read(MANIFEST), "train")'
        replace(
            path,
            f"moments, _ = checks.collect({args})",
            f'from energy4_transfer import frozen\n    moments = frozen({args}, "{receipt}")',
        )
    # Preserve the audit even when the original equality gate raises.
    replace(
        "arc_study.py",
        "weights = checks.audit_weights(models)",
        'weights = checks.audit_weights(models)\n    write(out / "observed.json", weights)',
    )
    replace(
        "energy4_inference.py",
        "    def request(key, plan):",
        """    from energy4_transfer import verify_frozen
    report["oracle_frozen"] = json.loads((out / "oracle_frozen.json").read_text())
    verify_frozen(report,data)

    def request(key, plan):""",
    )
    return bundle._archive_bytes(files)


def replay(events):
    import energy4_inference

    data = inputs()
    verify_frozen(events[1], data)
    if events[1]["observed"] != events[1]["weights"]:
        raise ValueError("Pre-gate and post-gate weight records differ")
    return energy4_inference.replay(events, data)


def command():
    """Pass the private archive as separate arguments below Linux's single-string limit."""
    payload = base64.b64encode(archive()).decode("ascii")
    script = Path("energy4_transfer.sh").read_text()
    chunks = [payload[i : i + 96000] for i in range(0, len(payload), 96000)]
    return ["bash", "-c", script, "phase-b3", *chunks]
