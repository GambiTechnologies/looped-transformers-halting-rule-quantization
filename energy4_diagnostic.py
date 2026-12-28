"""Compare packing records using only the eight frozen WikiText training windows."""

import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import sleep

import torch

import checks
from data import MANIFEST, digest, windows
import energy4_bundle as bundle
from energy4_polling import A100Meter, _cpu, _emit, _screen, collect, encode
from quant import PackedLinear, make_variant

REFERENCE = Path("results/confirm/attempt-01/weights.json")
FIELDS = ("source", "moment", "packed", "scale", "offset")
CODE = (
    "checks.py",
    "data.py",
    "engine.py",
    "quant.py",
    "energy_meter.py",
    "energy3_meter.py",
    "energy3_plan.py",
    "energy4_admission.py",
    "energy4_polling.py",
    "energy4_bundle.py",
    "energy4_diagnostic.py",
)


def training():
    rows = [r for r in json.loads(MANIFEST.read_text())["wiki"] if r["part"] == "train"]
    if len(rows) != 8 or any(set(r) != {"row", "length", "part", "sha256"} for r in rows):
        raise ValueError("Unexpected calibration data")
    return {"wiki": rows}


def archive():
    """No debug prompts, evaluation records, model tensors, or local calibration outputs."""
    bundle._phase_a()
    sources = "".join(f"{h}  {p}\n" for p, h in bundle._source_hashes().items())
    return bundle._archive_bytes(
        {
            **{name: Path(name).read_bytes() for name in CODE},
            "sources.sha256": sources.encode(),
            str(REFERENCE): REFERENCE.read_bytes(),
            str(MANIFEST): json.dumps(training()).encode(),
        }
    )


def raw(tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def fingerprint(tensor):
    return sha256(raw(tensor)).hexdigest()


def encode_moments(moments):
    result = {}
    for name, v in moments.items():
        if v.dtype != torch.float32 or v.ndim != 1 or sys.byteorder != "little":
            raise ValueError("Expected little-endian FP32 channel statistics")
        result[name] = base64.b64encode(raw(v)).decode("ascii")
    return result


def restore_moments(encoded, inventory):
    if not isinstance(encoded, dict) or not encoded or encoded.keys() != inventory.keys():
        raise ValueError("Missing or unexpected channel statistics")
    result = {}
    for name, row in inventory.items():
        n, k = row["shape"]
        if (
            sys.byteorder != "little"
            or not isinstance(encoded[name], str)
            or any(type(i) is not int or i <= 0 for i in (n, k))
        ):
            raise ValueError("Invalid projection or encoding")
        buf = base64.b64decode(encoded[name], validate=True)
        if len(buf) != 4 * k or sha256(buf).hexdigest() != row["moment"]:
            raise ValueError(f"Corrupt moment vector for {name}")
        v = torch.frombuffer(bytearray(buf), dtype=torch.float32)
        if not torch.isfinite(v).all() or v.min() < 0 or v.max() <= 0:
            raise ValueError(f"Invalid activation statistics for {name}")
        result[name] = v
    return result


def changed(left, right):
    if left.keys() != right.keys() or not left:
        raise ValueError("Projection coverage changed")
    result = {key: [] for key in FIELDS}
    for name in sorted(left):
        a, b = left[name], right[name]
        if "shape" not in a or a["shape"] != b.get("shape"):
            raise ValueError("Projection shape changed")
        for key in FIELDS:
            if key not in a or key not in b:
                raise ValueError("Missing projection fingerprint")
            if a[key] != b[key]:
                result[key].append(name)
    return result


def pack_record(model, moments):
    """Retain the exact historical audit and identify its components independently."""
    packed = make_variant(model, moments).eval()
    audit = checks.audit_weights({"bf16": model, "loop": packed})
    inventory = {}
    for name, layer in packed.named_modules():
        if isinstance(layer, PackedLinear):
            source = model.get_submodule(name).weight
            scale, offset = layer.scales_and_zeros.unbind(-1)
            if (
                source.dtype != torch.bfloat16
                or scale.dtype != torch.bfloat16
                or layer.weight.dtype != torch.int32
            ):
                raise ValueError("Unexpected projection dtype")
            inventory[name] = dict(
                shape=list(source.shape),
                source=fingerprint(source),
                moment=fingerprint(moments[name]),
                packed=fingerprint(layer.weight),
                scale=fingerprint(scale),
                offset=fingerprint(offset),
            )
    if len(inventory) != 168 or inventory.keys() != moments.keys():
        raise ValueError("Projection coverage")
    return packed, dict(observed=audit, inventory=inventory)


def prepare(cloud=False):
    """Mirror the calibration and packing prefix of arc_study.prepare. No answer requests."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__
    from platform import python_version

    torch.manual_seed(23123)
    torch.set_num_threads(1)
    sources = bundle._source_hashes()
    if cloud:
        bundle.fetch(sources)
    elif any(digest(p) != h for p, h in sources.items()):
        raise ValueError("Local input digest mismatch")
    tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    kernels = checks.kernel_checks()
    model = (
        AutoModelForCausalLM.from_pretrained(
            ".cache/ouro",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="eager",
            use_safetensors=True,
        )
        .eval()
        .to("cuda")
    )
    if model.config.total_ut_steps != 4 or len(model.model.layers) != 24:
        raise ValueError("Unexpected checkpoint")
    tokens = list(windows(tok, training(), "train"))
    moments, masses = checks.collect(model, tokens)
    packed, report = pack_record(model, moments)
    report.update(
        expected=json.loads(REFERENCE.read_text()),
        masses=masses,
        kernels=kernels,
        tokens_sha256=sha256(json.dumps(tokens).encode()).hexdigest(),
        sources=sources,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        transformers=__version__,
        python=python_version(),
    )
    return model, packed, moments, report


def verify_local(report):
    if (
        report["expected"] != json.loads(REFERENCE.read_text())
        or report["observed"] != report["expected"]
    ):
        raise ValueError("Local baseline failed the frozen weight check")
    if report["masses"] != json.loads(REFERENCE.with_name("loop_masses.json").read_text()):
        raise ValueError("Local recurrence totals differ from confirmation")


def remote():
    screen = collect()
    _emit(0, {"screen": screen})
    _screen(screen)
    _, _, moments, report = prepare(cloud=True)
    meter = A100Meter()
    try:
        report.update(identity_end=meter.identity(), cpu_end=_cpu())
    finally:
        meter.close()
    _emit(1, report)
    if (
        report["identity_end"] != screen["identity"]
        or report["cpu_end"]["usage"] <= screen["cpu"]["after_us"]
    ):
        raise ValueError("Assignment changed or CPU accounting unavailable")
    # Identical Q/K/V inputs share a vector. Only send each distinct value once.
    vectors = {
        report["inventory"][name]["moment"]: value
        for name, value in encode_moments(moments).items()
    }
    for packet in encode(2, vectors):
        print(packet, flush=True)
        sleep(0.04)
    if report["observed"] != report["expected"]:
        raise ValueError("Packing drift")


if __name__ == "__main__":
    with torch.inference_mode():
        if sys.argv[1:] == ["local"]:
            *_, report = prepare()
            print(json.dumps(report, allow_nan=False), flush=True)
            verify_local(report)
        elif sys.argv[1:] == ["remote"]:
            remote()
        else:
            raise SystemExit("Specify local or remote")
