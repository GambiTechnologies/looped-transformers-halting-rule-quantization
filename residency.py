"""Local base-model pilot. One fresh process per checkpoint, no KV cache."""

import argparse
from datetime import date
import json
from math import isfinite
import os
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
import subprocess
from time import perf_counter

from data import SEED, digest
from run import write

MANIFEST = Path("data/residency.json")
NAMES = ("ouro", "qwen", "granite", "falcon")
LIMIT = 16
PREFIX = """Give only the final integer answer to each question.

Question: A baker makes 9 trays of 8 rolls and sells 15 rolls. How many are left?
Answer: 57

Question: What integer x satisfies 3x + 7 = 100?
Answer: 31

Question: A square garden has perimeter 24 metres. What is its area in square metres?
Answer: 36

"""
WARMUP = "There are 17 full boxes with 4 pencils each. How many pencils are there?"


def parse(text, stop):
    if stop in ("newline", "eos") and re.fullmatch(r"[+-]?[0-9]{1,20}", text.strip()):
        return int(text)
    return None


def select(rows, sources):
    cutoff = date(2026, 1, 18)
    if any(date.fromisoformat(s) <= cutoff for s in sources.values()):
        raise ValueError("Source predates the cutoff")
    selected = [r for r in rows if r["level"] in (1, 2) and r["source_url"] in sources]
    if not selected:
        raise ValueError("Empty panel")
    for k in ("stable_id", "problem"):
        values = {r[k].strip() for r in selected}
        if "" in values or len(values) != len(selected):
            raise ValueError(f"Empty or duplicate {k}")
    for r in selected:
        if r["source_year"] != "2026" or parse(r["answer"], "eos") is None:
            raise ValueError("Invalid year or answer")
    return sorted(selected, key=lambda r: r["stable_id"])


def panel(root, spec):
    import pyarrow.parquet as pq

    source = root / "smallmath.parquet"
    if digest(source) != spec["sha256"]:
        raise ValueError("SmallMath file changed")
    dataset = pq.read_table(source).to_pylist()
    rows = select(dataset, spec["sources"])
    if len(dataset) != 600 or len(rows) != 37 or [r["stable_id"] for r in rows] != spec["ids"]:
        raise ValueError("Unexpected panel")
    return rows


def model_dir(root, key):
    return Path(".cache/ouro") if key == "ouro" else root / key


def verify_model(path, spec):
    for name, expected in spec["files"].items():
        if digest(path / name) != expected:
            raise ValueError(f"Changed file: {name}")
    if {p.name for p in path.iterdir() if p.is_file()} != set(spec["files"]):
        raise ValueError("Unexpected model file")


def fetch(path, url, expected):
    import requests

    if path.exists():
        if digest(path) != expected:
            raise ValueError(f"File changed: {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with requests.get(url, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        with NamedTemporaryFile(dir=path.parent) as f:
            for block in response.iter_content(1 << 20):
                f.write(block)
            f.flush()
            if digest(f.name) != expected:
                raise ValueError(f"Bad download: {path}")
            os.link(f.name, path)


def retrieve(root, manifest, data_only):
    spec = manifest["dataset"]
    fetch(root / "smallmath.parquet", spec["url"], spec["sha256"])
    panel(root, spec)
    if data_only:
        return
    for key, model in manifest["models"].items():
        base = f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/"
        for filename, checksum in model["files"].items():
            fetch(model_dir(root, key) / filename, base + filename, checksum)


def prompt(problem):
    return PREFIX + "Question: " + problem.strip() + "\nAnswer:"


def generate(model, tokenizer, problem, eos, options):
    import torch

    torch.cuda.synchronize()
    start = perf_counter()
    ids = tokenizer(prompt(problem), add_special_tokens=False, return_tensors="pt").input_ids.cuda()
    n = ids.shape[1]
    tokens = []
    line = ""
    stop = "limit"
    for pos in range(LIMIT):
        result = model(ids, use_cache=False, logits_to_keep=1, **options)
        if result.logits.shape[:2] != (1, 1) or result.past_key_values is not None:
            raise ValueError("Unexpected projection or cache")
        scores = result.logits[0, 0]
        if not torch.isfinite(scores).all().item():
            raise ValueError("Nonfinite output")
        token = scores.argmax().item()
        del scores
        del result
        if pos == 0:
            first = perf_counter()
        tokens.append(token)
        if token in eos:
            stop = "eos"
            break
        text = tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
        line, sep, _ = text.partition("\n")
        if sep:
            stop = "newline"
            break
        ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    return dict(
        input_tokens=n,
        tokens=tokens,
        line=line,
        stop=stop,
        first_ms=1000 * (first - start),
        total_ms=1000 * elapsed,
    )


def gpu_state():
    def query(flag):
        return (
            subprocess.check_output(
                ["nvidia-smi", flag, "--format=csv,noheader,nounits"], text=True
            )
            .strip()
            .splitlines()
        )

    temp, clock, free = map(
        int, query("--query-gpu=temperature.gpu,clocks.sm,memory.free")[0].split(",")
    )
    used = dict(map(int, line.split(",")) for line in query("--query-compute-apps=pid,used_memory"))
    return dict(temp_c=temp, clock_mhz=clock, free_mib=free, process_mib=used[os.getpid()])


def measure(key, path, spec, rows):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.use_deterministic_algorithms(True)
    verify_model(path, spec)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Require one BF16-capable GPU")
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    start = perf_counter()
    common = dict(local_files_only=True, trust_remote_code=key == "ouro")
    tok = AutoTokenizer.from_pretrained(path, **common)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            use_safetensors=True,
            **common,
        )
        .eval()
        .cuda()
    )
    torch.cuda.synchronize()
    load_s = perf_counter() - start
    if (
        any(p.dtype != torch.bfloat16 or not p.is_cuda for p in model.parameters())
        or any(not buf.is_cuda for buf in model.buffers())
        or model.config._attn_implementation != "eager"
    ):
        raise ValueError("Expected resident BF16 parameters and eager attention")
    if key == "ouro" and model.config.total_ut_steps != 4:
        raise ValueError("Ouro depth changed")
    opts = {"exit_at_step": 3} if key == "ouro" else {}
    eos = model.generation_config.eos_token_id
    eos = sorted(set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id})
    with torch.inference_mode():
        for _ in range(2):
            generate(model, tok, WARMUP, eos, opts)
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        states = [gpu_state()]
        torch.cuda.reset_peak_memory_stats()
        order = list(rows)
        random.Random(SEED).shuffle(order)
        passes = []
        for sequence in (order, reversed(order)):
            passes.append(
                [
                    dict(id=r["stable_id"], **generate(model, tok, r["problem"], eos, opts))
                    for r in sequence
                ]
            )
            states.append(gpu_state())
    return dict(
        model=key,
        revision=spec["revision"],
        manifest=digest(MANIFEST),
        runner=digest(Path(__file__)),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        deterministic=torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled(),
        cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        load_s=load_s,
        eos=eos,
        parameters=sum(p.numel() for p in model.parameters()),
        resident=resident,
        reserved=reserved,
        peak=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        states=states,
        passes=passes,
    )


def resamples(n):
    import numpy as np

    return np.random.default_rng(SEED).integers(0, n, size=(10000, n))


def score(receipt, rows):
    import numpy as np

    a, b = receipt["passes"]
    ids = [r["stable_id"] for r in rows]
    random.Random(SEED).shuffle(ids)
    if [r["id"] for r in a] != ids or [r["id"] for r in reversed(b)] != ids:
        raise ValueError("Incomplete or out-of-order measurements")
    for r in a + b:
        n = len(r["tokens"])
        if not (
            r["input_tokens"] > 0
            and 0 < n <= LIMIT
            and r["stop"] in {"eos", "newline", "limit"}
            and (r["stop"] != "limit" or n == LIMIT)
            and (r["stop"] == "eos") == (r["tokens"][-1] in receipt["eos"])
            and 0 < r["first_ms"] <= r["total_ms"]
            and isfinite(r["total_ms"])
        ):
            raise ValueError("Invalid timing or output")
    for x, y in zip(a, reversed(b), strict=True):
        if any(x[k] != y[k] for k in ("tokens", "line", "stop", "input_tokens")):
            raise ValueError("Nonrepeatable generation")
    parsed = {r["id"]: parse(r["line"], r["stop"]) for r in a}
    correct = [r["stable_id"] for r in rows if parsed[r["stable_id"]] == int(r["answer"])]

    timing = {}
    draws = resamples(len(rows))
    for field in ("first_ms", "total_ms"):
        paired = {x["id"]: (x[field] + y[field]) / 2 for x, y in zip(a, reversed(b), strict=True)}
        times = np.array([paired[r["stable_id"]] for r in rows])
        timing[field] = float(np.median(times))
        timing[field + "_interval"] = np.quantile(
            np.median(times[draws], axis=1), [0.025, 0.975]
        ).tolist()

    return dict(
        correct_ids=correct,
        n=len(rows),
        accuracy=len(correct) / len(rows),
        by_level={
            str(k): sum(r["stable_id"] in correct for r in rows if r["level"] == k) for k in (1, 2)
        },
        invalid=sum(p is None for p in parsed.values()),
        **timing,
        generated_tokens=sum(len(r["tokens"]) for r in a),
    )


def report(out, manifest, rows):
    result = {}
    for key in NAMES:
        r = json.loads((out / f"{key}.json").read_bytes())
        if not (
            r["model"] == key
            and r["revision"] == manifest["models"][key]["revision"]
            and r["manifest"] == digest(MANIFEST)
            and r["runner"] == digest(Path(__file__))
            and r["deterministic"] is True
            and r["cublas_workspace"] == ":4096:8"
            and 0 < 2 * r["parameters"] <= r["resident"] <= r["peak"] <= r["peak_reserved"]
            and r["resident"] <= r["reserved"] <= r["peak_reserved"]
        ):
            raise ValueError("Checkpoint, memory or protocol discrepancy")
        result[key] = dict(
            process_mib=r["states"][0]["process_mib"],
            resident=r["resident"],
            peak=r["peak"],
            **score(r, rows),
        )
    # Pair each checkpoint with Ouro on the same questions, never on repeated runs.
    import numpy as np

    draws = resamples(len(rows))
    baseline = set(result["ouro"]["correct_ids"])
    for key in NAMES[1:]:
        other = set(result[key]["correct_ids"])
        delta = np.array(
            [int(x["stable_id"] in other) - int(x["stable_id"] in baseline) for x in rows]
        )
        result[key]["vs_ouro"] = dict(
            gained=len(other - baseline),
            lost=len(baseline - other),
            delta=float(delta.mean()),
            interval=np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "data", "report", *NAMES))
    parser.add_argument("root", type=Path, help="local download directory")
    parser.add_argument("--out", type=Path, default=Path("results/residency"))
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_bytes())
    if args.action in ("fetch", "data"):
        retrieve(args.root, manifest, args.action == "data")
        return
    rows = panel(args.root, manifest["dataset"])
    if args.action == "report":
        print(json.dumps(report(args.out, manifest, rows), indent=2, allow_nan=False))
        return
    key = args.action
    args.out.mkdir(exist_ok=True, parents=True)
    output = args.out / f"{key}.json"
    if output.exists():
        raise FileExistsError(output)
    receipt = measure(key, model_dir(args.root, key), manifest["models"][key], rows)
    write(output, receipt)


if __name__ == "__main__":
    main()
