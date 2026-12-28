"""Transfer the frozen RTX statistics into a private copy of the B2 runner."""

import base64
from hashlib import sha256
from io import BytesIO
import json
import gzip
import lzma
import os
from pathlib import Path
import tarfile

import numpy as np
import torch

import energy4_bundle as bundle
from energy4_diagnostic import fingerprint, restore_moments, verify_local
from run import write

ROOT = Path("results/energy4/B3")
REFERENCE = Path("results/energy4/packing/rtx.json")
VECTORS = ROOT / "rtx.bin"
MOUNTED = Path("/mnt/calibration/rtx.bin")
VECTOR_BYTES = 1_130_496


def read_mounted(path, expected):
    """Accept only the complete frozen file from the private read-only volume."""
    with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as stream:
        blob = stream.read(VECTOR_BYTES + 1)
    if len(blob) != VECTOR_BYTES or sha256(blob).hexdigest() != expected:
        raise ValueError("Mounted calibration differs from the frozen file")
    return blob


def difference(target, anchor):
    """Subtract raw 32-bit patterns modulo 2**32, then compress byte planes."""
    if not anchor or len(anchor) % 4 or len(target) != len(anchor):
        raise ValueError("Mismatched calibration buffer sizes")
    delta = np.frombuffer(target, "<u4") - np.frombuffer(anchor, "<u4")
    return lzma.compress(delta.astype("<u4", copy=False).view("u1").reshape(-1, 4).T.tobytes())


def recover(anchor, correction, expected):
    decoder = lzma.LZMADecompressor(memlimit=64 << 20)
    try:
        raw = decoder.decompress(correction, max_length=len(anchor) + 1)
    except lzma.LZMAError as exc:
        raise ValueError("Damaged correction") from exc
    if not (
        anchor
        and len(anchor) % 4 == 0
        and len(raw) == len(anchor)
        and decoder.eof
        and not decoder.unused_data
    ):
        raise ValueError("Invalid correction length")
    delta = np.frombuffer(raw, "u1").reshape(4, -1).T.copy().view("<u4").reshape(-1)
    result = (np.frombuffer(anchor, "<u4") + delta).astype("<u4", copy=False).tobytes()
    if sha256(result).hexdigest() != expected:
        raise ValueError("RTX vector digest mismatch")
    return result


def basis(inventory, moments):
    from energy4_diagnostic import raw

    if moments.keys() != inventory.keys():
        raise ValueError("Mismatched vector coverage")
    unique = {}
    for name, row in inventory.items():
        value = raw(moments[name])
        if unique.setdefault(row["moment"], value) != value:
            raise ValueError("Inconsistent shared calibration vector")
    return b"".join(unique[k] for k in sorted(unique))


def previous_basis(inventory):
    from energy4_compare import vectors
    from energy4_polling import decode

    path = REFERENCE.with_name("a100.log.json.gz")
    manifest = json.loads(REFERENCE.with_name("run.json").read_text())
    if sha256(path.read_bytes()).hexdigest() != manifest["sha256"][str(path)]:
        raise ValueError("A100 basis log changed")
    _, report, unique = decode(json.loads(gzip.decompress(path.read_bytes())), count=3)
    return basis(inventory, vectors(report["inventory"], unique))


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
    batches = list(samples)
    tokens = sha256(json.dumps(batches).encode()).hexdigest()
    if tokens != data["frozen"]["tokens_sha256"]:
        raise ValueError("Calibration token drift")
    blob = read_mounted(MOUNTED, data["frozen"]["vectors_sha256"])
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
    verify_frozen(report, data)

    def request(key, plan):""",
    )
    return lzma.compress(gzip.decompress(bundle._archive_bytes(files)))


def replay(events):
    import energy4_inference

    data = inputs()
    verify_frozen(events[1], data)
    if events[1]["observed"] != events[1]["weights"]:
        raise ValueError("Pre-gate and post-gate weight records differ")
    return energy4_inference.replay(events, data)


def command():
    """Only code, debug inputs and fingerprints travel in the command."""
    payload = base64.b64encode(archive()).decode("ascii")
    script = Path("energy4_transfer.sh").read_text()
    if len(payload) + len(script) > 96_000:
        raise ValueError("Oversized mounted validation command")
    return ["bash", "-c", script, "phase-b3", payload]
