"""Frozen V2 holdout collection and offline audit."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic

import torch

import arc_policy
import arc_study
import v2_design
import v2_runtime


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    with path.open("xb") as stream:
        stream.write(data)
    return sha256(data).hexdigest()


def _read_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            raise ValueError("Blank row in JSONL file")
        rows.append(json.loads(line))
    return rows


def _frame(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def _view_problems(items):
    """Authenticate and load the frozen key-free prompt exports."""
    cache = Path(".cache/v2")
    manifest = json.loads(v2_design.PANEL.read_bytes())
    expected_hashes = manifest.get("exports", {}).get("sha256")
    if type(expected_hashes) is not dict:
        raise ValueError("Missing V2 export hashes")
    raw = {}
    for name in ("canonical", "views"):
        path = cache / f"{name}.json"
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected_hashes.get(name):
            raise ValueError("V2 prompt export byte digest mismatch")
        raw[name] = json.loads(data)
    canonical, views = raw["canonical"], raw["views"]
    if type(canonical) is not list or type(views) is not list:
        raise ValueError("Malformed V2 prompt exports")
    c_map = {
        row["id"]: row for row in canonical if type(row) is dict and type(row.get("id")) is str
    }
    v_map = {}
    for row in views:
        if type(row) is not dict:
            raise ValueError("Malformed view export")
        key = (row.get("id"), row.get("content_shift"), row.get("label_shift"))
        if key in v_map:
            raise ValueError("Duplicate view export")
        v_map[key] = row
    if len(c_map) != len(canonical) or set(c_map) != {item["id"] for item in items}:
        raise ValueError("Canonical export coverage mismatch")
    expected_nested = {item["id"] for item in items if item.get("nested") is True}
    if len(expected_nested) != 400 or len(views) != 6400:
        raise ValueError("Nested view coverage mismatch")
    if set(key[0] for key in v_map) != expected_nested:
        raise ValueError("Nested view coverage mismatch")
    for ident in expected_nested:
        canonical_row = c_map[ident]
        matching_view = v_map.get((ident, 0, 0))
        if type(matching_view) is not dict or matching_view.get("prompt") != canonical_row.get(
            "prompt"
        ):
            raise ValueError("Missing matching canonical view")
    problems = {}
    for item in items:
        ident = item["id"]
        for c in range(4):
            for s in range(4):
                if (c or s) and ident not in expected_nested:
                    continue
                row = c_map[ident] if c == s == 0 else v_map.get((ident, c, s))
                if type(row) is not dict or type(row.get("prompt")) is not str:
                    raise ValueError("Missing prompt view")
                prompt = row["prompt"]
                if sha256(prompt.encode()).hexdigest() != row.get("sha256"):
                    raise ValueError("Prompt export digest mismatch")
                if c == s == 0 and row.get("sha256") != item.get("sha256"):
                    raise ValueError("Canonical manifest digest mismatch")
                if c == s == 0 and row.get("tokens") != item.get("tokens"):
                    raise ValueError("Canonical token count mismatch")
                view_id = v2_design.view_id(ident, c, s)
                if view_id in problems:
                    raise ValueError("Duplicate synthetic view ID")
                problems[view_id] = {"id": view_id, "prompt": prompt, "block": item["block"]}
    if len(problems) != 6900:
        raise ValueError("Expected 6900 canonical and nested views")
    return problems


def _manifest_problems(items):
    problems = {}
    for item in items:
        ident = item["id"]
        for c in range(4):
            for s in range(4):
                if (c or s) and item.get("nested") is not True:
                    continue
                view = v2_design.view_id(ident, c, s)
                problems[view] = {"id": view, "block": item["block"]}
    if len(problems) != 6900:
        raise ValueError("Invalid manifest view coverage")
    return problems


def check_times(rows, key, arm, items, rep, traces):
    """Validate exact scheduled observations in their original order."""
    if type(rows) not in (list, tuple) or type(rep) is not int or rep not in range(3):
        raise ValueError("Malformed timing panel")
    expected = list(v2_design.requests(key, arm, items, rep))
    if len(rows) != len(expected):
        raise ValueError("Timing row count mismatch")
    for row, (ident, name, plan) in zip(rows, expected, strict=True):
        if type(row) is not dict:
            raise ValueError("Malformed timing row")
        for field in ("repeat", "depth", "choice", "top"):
            if type(row.get(field)) is not int:
                raise ValueError("Timing observation fields must be integers")
        if (row.get("id"), row.get("arm"), row.get("repeat")) != (ident, name, rep):
            raise ValueError("Timing schedule mismatch")
        ms = row.get("ms")
        if (
            isinstance(ms, bool)
            or not isinstance(ms, (int, float))
            or not math.isfinite(ms)
            or ms <= 0
        ):
            raise ValueError("Request time must be finite and positive")
        trace = traces.get((plan[0], ident))
        if trace is None:
            raise ValueError("Missing diagnostic trace")
        observed = (row.get("depth"), row.get("choice"), row.get("top"))
        if observed != arc_policy.replay(trace, plan):
            raise ValueError("Timing trace replay mismatch")
    return True


def _plans_for_key(key, arm):
    plans = arm.get("plans")
    if type(plans) is not dict or not plans:
        raise ValueError(f"Missing plans for {key}")
    return plans


def _key_session(root, key, session_no, design, problems, tok, tokens, samples):
    """Collect a single key while its sole variant is resident."""
    arm = design["arms"][key]
    plans = _plans_for_key(key, arm)
    variant = key.split("-")[1]
    if not plans or {plan[0] for plan in plans.values()} != {variant}:
        raise ValueError(f"Expected one variant for {key}")
    layers = int(key.split("-")[0])
    key_dir = root / key
    if session_no == 0:
        key_dir.mkdir()
        selected = problems
    else:
        selected = None
    setup_start = monotonic()
    with v2_runtime.resident(layers, variant, tok, samples) as (model, info):
        setup_s = monotonic() - setup_start
        if session_no == 0:
            trace_start = monotonic()
            trace_map = arc_study.trace_panel(
                key_dir, {variant: model}, tok, tokens, selected, "holdout"
            )
            trace_s = monotonic() - trace_start
            traces = v2_runtime.trace_map(list(trace_map.values()), selected, variant)
        else:
            trace_s = 0.0
            trace_rows = _read_rows(key_dir / "holdout-traces.jsonl")
            traces = v2_runtime.trace_map(trace_rows, problems, variant)

        warm_start = monotonic()
        warm_plans = dict(plans)
        for depth in sorted(set(arm.get("mix", {}).values())):
            warm_plans[f"mix-{depth}"] = [variant, "fixed", depth]
        v2_runtime.warm(model, tok, tokens, variant, warm_plans)
        warmup_s = monotonic() - warm_start

        timing_start = monotonic()
        rows = []
        timing_path = key_dir / f"repeat-{session_no}-times.jsonl"
        with timing_path.open("x") as stream:
            for ident, name, plan in v2_design.requests(key, arm, design["items"], session_no):
                obs, ms = arc_study.request({variant: model}, tok, tokens, problems[ident], plan)
                if obs != arc_policy.replay(traces[(variant, ident)], plan):
                    raise ValueError(f"Trace/live mismatch for {key} {ident} {name}")
                row = {
                    "repeat": session_no,
                    "id": ident,
                    "arm": name,
                    "depth": obs[0],
                    "choice": obs[1],
                    "top": obs[2],
                    "ms": ms,
                }
                _frame(stream, row)
                rows.append(row)
                if len(rows) % 1000 == 0:
                    stream.flush()
                    print(f"{key} session {session_no + 1}/3 requests {len(rows)}", flush=True)
        timing_s = monotonic() - timing_start
        check_times(rows, key, arm, design["items"], session_no, traces)
    return {
        "variant": variant,
        "repeat": session_no,
        "setup_s": setup_s,
        "trace_s": trace_s,
        "warmup_s": warmup_s,
        "timing_s": timing_s,
        "runtime": info,
    }


@torch.inference_mode()
def _collect(root):
    """Collect the frozen design, one key and one resident variant at a time."""
    design = v2_design.verify()
    items = design["items"]
    problems = _view_problems(items)
    root = Path(root)
    if not root.is_dir() or any(root.iterdir()):
        raise ValueError("collect requires an existing empty directory")
    tok, tokens, samples = v2_runtime.resources()
    started = monotonic()
    records = {"format": "v2-holdout-1", "sessions": design["sessions"], "keys": {}}
    for session_no, keys in enumerate(design["sessions"]):
        for key in keys:
            if key not in design["arms"]:
                raise ValueError("Session contains unavailable key")
            session = _key_session(root, key, session_no, design, problems, tok, tokens, samples)
            records["keys"].setdefault(key, []).append(session)
            _write(root / key / f"session-{session_no}.json", session)
            print(f"{key} session {session_no + 1}/3 complete", flush=True)
    records["elapsed_s"] = monotonic() - started
    v2_design.verify()
    for key in sorted(records["keys"]):
        key_dir = root / key
        records["keys"][key].append(
            {
                "files": {
                    path.name: sha256(path.read_bytes()).hexdigest()
                    for path in sorted(key_dir.iterdir())
                    if path.is_file()
                }
            }
        )
    _write(root / "complete.json", records)
    return records


def audit(root):
    """Validate a completed collection using frozen local files only."""
    design = v2_design.verify()
    root = Path(root)
    record = json.loads((root / "complete.json").read_text())
    items, arms = design["items"], design["arms"]
    problems = _manifest_problems(items)
    if record.get("format") != "v2-holdout-1" or record.get("sessions") != design["sessions"]:
        raise ValueError("Completion manifest design mismatch")
    elapsed = record.get("elapsed_s")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid completion duration")
    expected_keys = set(arms)
    if set(record.get("keys", {})) != expected_keys:
        raise ValueError("Incomplete key coverage")
    if {path.name for path in root.iterdir()} != expected_keys | {"complete.json"}:
        raise ValueError("Unexpected collection directory entry")
    traces_by_key, timings_by_key = {}, {}
    for key in sorted(expected_keys):
        key_dir = root / key
        entries = record["keys"][key]
        if len(entries) != 4 or type(entries[-1].get("files")) is not dict:
            raise ValueError("Malformed key manifest")
        variants = {plan[0] for plan in _plans_for_key(key, arms[key]).values()}
        if variants != {key.split("-")[1]}:
            raise ValueError("Key contains multiple variants")
        expected_files = (
            {"holdout-traces.jsonl"}
            | {f"session-{rep}.json" for rep in range(3)}
            | {f"repeat-{rep}-times.jsonl" for rep in range(3)}
        )
        digest_map = entries[-1]["files"]
        if set(digest_map) != expected_files or any(
            type(value) is not str for value in digest_map.values()
        ):
            raise ValueError("Incomplete output digest coverage")
        children = list(key_dir.iterdir())
        if (
            any(not path.is_file() for path in children)
            or {path.name for path in children} != expected_files
        ):
            raise ValueError("Unexpected output file")
        for filename, digest in digest_map.items():
            if sha256((key_dir / filename).read_bytes()).hexdigest() != digest:
                raise ValueError("Output checksum mismatch")
        layers = int(key.split("-")[0])
        variant = next(iter(variants))
        for rep in range(3):
            session = json.loads((key_dir / f"session-{rep}.json").read_text())
            if type(entries[rep]) is not dict or entries[rep] != session:
                raise ValueError("Runtime session manifest mismatch")
            if session.get("variant") != variant or session.get("repeat") != rep:
                raise ValueError("Runtime session identity mismatch")
            for field in ("setup_s", "trace_s", "warmup_s", "timing_s"):
                value = session.get(field)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid runtime duration")
            runtime = session.get("runtime")
            expected_weights = json.loads(
                (
                    Path("results/v2/preflight-01") / f"{layers}-{variant}" / "weights.json"
                ).read_text()
            )
            if type(runtime) is not dict or runtime.get("weights") != expected_weights:
                raise ValueError("Runtime weights differ from preflight")
            for field in ("load_s", "conversion_s"):
                value = runtime.get(field)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("Missing runtime setup detail")
            if not {"weights", "load_s", "conversion_s", "conversion", "parity", "early"}.issubset(
                runtime
            ):
                raise ValueError("Incomplete resident runtime information")
        traces = v2_runtime.trace_map(
            _read_rows(key_dir / "holdout-traces.jsonl"), problems, variant
        )
        if len(traces) != len(problems) or any(
            len(row.get("choices", [])) != 4 for row in traces.values()
        ):
            raise ValueError("Incomplete diagnostic trace coverage")
        timings = []
        for rep in range(3):
            rows = _read_rows(key_dir / f"repeat-{rep}-times.jsonl")
            check_times(rows, key, arms[key], items, rep, traces)
            timings.extend(rows)
        traces_by_key[key] = traces
        timings_by_key[key] = timings
    v2_design.verify()
    return design, traces_by_key, timings_by_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("collect", "audit"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.mode == "collect":
        result = _collect(args.directory)
        print("collection complete", len(result["keys"]), "keys", flush=True)
    else:
        design, traces, timings = audit(args.directory)
        print(
            "audit complete",
            len(traces),
            "keys",
            sum(map(len, timings.values())),
            "timings",
            flush=True,
        )


if __name__ == "__main__":
    main()
