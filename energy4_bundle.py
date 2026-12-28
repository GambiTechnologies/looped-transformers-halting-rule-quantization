"""Small, hash-checked bundle for the isolated Energy 4 inference job."""

from hashlib import sha256
from io import BytesIO
import gzip
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile


ROOT = Path(".")
MANIFEST = ROOT / "sources.sha256"
A_DIR = ROOT / "results/energy4/A"
CHECKPOINT = (
    "https://huggingface.co/ByteDance/Ouro-1.4B/resolve/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/"
)
WIKI = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet"
MODEL_FILES = (
    ".cache/ouro/config.json",
    ".cache/ouro/configuration_ouro.py",
    ".cache/ouro/merges.txt",
    ".cache/ouro/model.safetensors",
    ".cache/ouro/modeling_ouro.py",
    ".cache/ouro/special_tokens_map.json",
    ".cache/ouro/tokenizer.json",
    ".cache/ouro/tokenizer_config.json",
    ".cache/ouro/vocab.json",
)
SOURCES = (*MODEL_FILES, ".cache/raw/train.parquet")
CODE = (
    "energy_meter.py",
    "energy3_meter.py",
    "energy4_admission.py",
    "energy3_plan.py",
    "energy4_polling.py",
    "energy4_validation.py",
    "energy3_stats.py",
    "energy4_inference.py",
    "energy4_bundle.py",
    "arc_study.py",
    "arc_data.py",
    "arc_policy.py",
    "arc_budget.py",
    "arc2_budget.py",
    "arc2_checks.py",
    "arc2_replay.py",
    "data.py",
    "run.py",
    "engine.py",
    "quant.py",
    "checks.py",
)


def _source_hashes():
    hashes = {}
    for line in MANIFEST.read_text().splitlines():
        digest, name = line.split()
        if name in SOURCES:
            if name in hashes or len(digest) != 64:
                raise ValueError("Invalid source manifest")
            hashes[name] = digest
    if tuple(name for name in SOURCES if name in hashes) != SOURCES:
        raise ValueError("Source manifest is incomplete")
    return {name: hashes[name] for name in SOURCES}


def inputs():
    """Return only the small local debug panel, token IDs, plans and source hashes."""
    import arc2_data

    debug = arc2_data.load("debug")
    panel = {ident: {"id": row["id"], "prompt": row["prompt"]} for ident, row in debug.items()}
    audit = json.loads(arc2_data.AUDIT.read_text())
    if len(panel) != 12 or audit["choice_ids"] != [330, 389, 340, 422]:
        raise ValueError("Unexpected prompt panel")
    design = json.loads((ROOT / "results/arc2/fit/design.json").read_text())
    from energy4_inference import plans

    return {
        "debug": panel,
        "tokens": list(audit["choice_ids"]),
        "policies": plans(design),
        "sources": _source_hashes(),
    }


def fetch(sources):
    """Download only the pinned files; stage and hash each file before replacing it."""
    expected = _source_hashes()
    if sources != expected:
        raise ValueError("Unapproved or changed source list")
    import requests

    with requests.Session() as session:
        session.trust_env = False
        for name, digest in expected.items():
            url = (
                WIKI
                if name == ".cache/raw/train.parquet"
                else CHECKPOINT + PurePosixPath(name).name
            )
            target = ROOT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            temp_path = None
            try:
                with session.get(
                    url, stream=True, timeout=(20, 180), allow_redirects=True
                ) as response:
                    response.raise_for_status()
                    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                        temp_path = Path(temp.name)
                        h = sha256()
                        for block in response.iter_content(1 << 20):
                            if block:
                                h.update(block)
                                temp.write(block)
                if h.hexdigest() != digest:
                    raise ValueError(f"Downloaded source hash mismatch: {name}")
                temp_path.replace(target)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)


def _phase_a():
    from energy4_polling import replay

    decision = json.loads((A_DIR / "decision.json").read_text())
    events = json.loads(gzip.decompress((A_DIR / "events.json.gz").read_bytes()))
    if replay(events) != decision or decision["complete"] is not True:
        raise ValueError("Unverified Phase A decision")


def _archive_bytes(files):
    raw = BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for arcname, data in sorted(files.items()):
            info = tarfile.TarInfo(arcname)
            info.size, info.mode = len(data), 0o644
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            tar.addfile(info, BytesIO(data))
    packed = BytesIO()
    with gzip.GzipFile(fileobj=packed, mode="wb", filename="", mtime=0, compresslevel=9) as stream:
        stream.write(raw.getvalue())
    return packed.getvalue()


def archive():
    """Build deterministic CLI payload after verifying local Phase A and source files."""
    _phase_a()
    data = inputs()
    sources = "".join(f"{sha}  {name}\n" for name, sha in data["sources"].items())
    entries = {
        "inputs.json": json.dumps(data, separators=(",", ":")).encode(),
        "sources.sha256": sources.encode(),
    }
    entries["results/confirm/attempt-01/weights.json"] = (
        ROOT / "results/confirm/attempt-01/weights.json"
    ).read_bytes()
    manifest = json.loads((ROOT / "data/extended.json").read_text())
    entries["data/extended.json"] = (
        json.dumps(
            {"wiki": [row for row in manifest["wiki"] if row["part"] == "train"]},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        + b"\n"
    )

    for name in CODE:
        path = ROOT / name
        if not path.is_file():
            raise ValueError(f"Missing allowlisted source: {name}")
        entries[name] = path.read_bytes()
    payload = _archive_bytes(entries)
    if len(payload) > 96000:
        raise ValueError("Oversized validation bundle")
    return payload
