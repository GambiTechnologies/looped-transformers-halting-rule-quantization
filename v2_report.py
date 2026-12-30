"""Fail-closed scoring and immutable reporting for the registered V2 holdout."""

from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from statistics import median

import arc2_report
import v2_effects
import v2_holdout
import v2_statistics
from arc_data import normalize
from data import SEED, digest


ARMS = ("full", "transfer", "refit", "fixed", "mix")
_MANIFEST = Path("data/v2_panel.json")
_EXPORTS = {
    "keys": Path(".cache/v2/keys.json"),
    "canonical": Path(".cache/v2/canonical.json"),
    "views": Path(".cache/v2/views.json"),
}
_SWITCHES = Path(".cache/v2/switches.json")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json(path):
    return json.loads(Path(path).read_text())


def _finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def canonical(items, timings):
    """Validate repeats and return per-key summaries and aggregate comparisons."""
    if not isinstance(items, dict) or not items:
        raise ValueError("items must be a nonempty id mapping")
    ids = set(items)
    if any(not isinstance(ident, str) or not ident for ident in ids):
        raise ValueError("invalid item IDs")
    if not isinstance(timings, dict):
        raise ValueError("timings must be a key mapping")
    summary, comparisons = {}, {}
    for key, rows in timings.items():
        if not isinstance(key, str) or not isinstance(rows, list):
            raise ValueError("invalid timing panel")
        seen = set()
        values = defaultdict(dict)
        for row in rows:
            if not isinstance(row, dict) or set(row) != {
                "repeat",
                "id",
                "arm",
                "depth",
                "choice",
                "top",
                "ms",
            }:
                raise ValueError("invalid timing row")
            repeat, ident, arm = row["repeat"], row["id"], row["arm"]
            if (
                type(repeat) is not int
                or repeat not in range(3)
                or not isinstance(ident, str)
                or ident not in ids
                or arm not in ARMS
                or type(row["depth"]) is not int
                or row["depth"] not in range(1, 5)
                or type(row["choice"]) is not int
                or row["choice"] not in range(4)
                or type(row["top"]) is not int
                or row["top"] < 0
                or not _finite_positive(row["ms"])
            ):
                raise ValueError("invalid timing observation")
            token = (repeat, ident, arm)
            if token in seen:
                raise ValueError("duplicate repeat, id and arm")
            seen.add(token)
            values[(ident, arm)][repeat] = row
        pairs = set(values)
        if not pairs or any(set(values[pair]) != {0, 1, 2} for pair in pairs):
            raise ValueError("missing timing repeat")
        for arm in {arm for _, arm in pairs}:
            if {ident for ident, candidate in pairs if candidate == arm} != ids:
                raise ValueError("wrong IDs for timing arm")
        for (ident, arm), reps in values.items():
            signatures = {(r["depth"], r["choice"], r["top"]) for r in reps.values()}
            if len(signatures) != 1:
                raise ValueError("inconsistent repeated observation")
        rows = sorted(rows, key=lambda r: (r["repeat"], r["id"], ARMS.index(r["arm"])))
        local_obs, local_times = _observations(rows), _median_times(rows)
        if "full" not in local_obs:
            raise ValueError(f"missing full reference for {key}")
        summary[key] = {
            arm: arc2_report.summarize(items, local_obs[arm], local_obs["full"], local_times[arm])
            for arm in local_obs
        }
        obs = {f"{key}/{arm}": value for arm, value in local_obs.items()}
        times = {f"{key}/{arm}": value for arm, value in local_times.items()}
        pairs = [(f"{key}/{arm}", f"{key}/full") for arm in local_obs if arm != "full"]
        if "refit" in local_obs and "transfer" in local_obs:
            pairs.append((f"{key}/refit", f"{key}/transfer"))
        for arm in ("transfer", "refit"):
            if arm in local_obs:
                pairs.extend(
                    (f"{key}/{arm}", f"{key}/{control}")
                    for control in ("fixed", "mix")
                    if control in local_obs
                )
        for a, b in pairs:
            name = f"{a} - {b}"
            comparisons[name] = _comparison(items, obs, times, a, b)

    for layers in ("24", "48"):
        bfkey = f"{layers}-bf16"
        if bfkey not in timings:
            continue
        for quant in ("rtn", "loop", "gptq"):
            intkey = f"{layers}-{quant}"
            if intkey not in timings:
                continue
            bfrows, introws = timings[bfkey], timings[intkey]
            bfobs, intobs = _observations(bfrows), _observations(introws)
            bftime, inttime = _median_times(bfrows), _median_times(introws)
            for arm, refarm, left, right in (
                ("full", "full", bfkey, intkey),
                ("transfer", "transfer", intkey, bfkey),
            ):
                if arm not in (bfobs if left == bfkey else intobs) or refarm not in (
                    intobs if right == intkey else bfobs
                ):
                    continue
                a, b = f"{left}/{arm}", f"{right}/{refarm}"
                obs[a] = (bfobs if left == bfkey else intobs)[arm]
                obs[b] = (intobs if right == intkey else bfobs)[refarm]
                times[a] = (bftime if left == bfkey else inttime)[arm]
                times[b] = (inttime if right == intkey else bftime)[refarm]
                comparisons[f"{a} - {b}"] = _comparison(items, obs, times, a, b)
    return {"summary": summary, "comparisons": comparisons}


def _median_times(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["arm"], row["id"])].append(row["ms"])
    return {
        arm: {ident: median(ms) for (a, ident), ms in grouped.items() if a == arm}
        for arm in ARMS
        if any(a == arm for a, _ in grouped)
    }


def _observations(rows):
    out = defaultdict(dict)
    for row in rows:
        if row["repeat"] == 0:
            out[row["arm"]][row["id"]] = (row["depth"], row["choice"], row["top"])
    return dict(out)


def _comparison(items, obs, times, arm, refarm):
    effect = arc2_report.compare(items, obs, times, arm, refarm)
    exact = effect.get("sparse_interval")
    effect.pop("interpretation", None)
    transitions = v2_statistics.transitions(obs[arm], obs[refarm])
    switches = individual_switches(items, obs, arm, refarm)
    effect.update(
        sparse_interval=exact,
        verdict=v2_statistics.verdict(effect, exact),
        transitions=transitions,
        depth_change_ids=[row["id"] for row in switches if row["depth_change"]],
        answer_change_ids=[row["id"] for row in switches if row["answer_change"]],
    )
    return effect


def individual_switches(items, obs, arm, refarm):
    """Offline per-ID switch flags; intentionally excludes correctness and outcomes."""
    if set(obs[arm]) != set(items) or set(obs[refarm]) != set(items):
        raise ValueError("switch observations must cover the item IDs exactly")
    return [
        {
            "id": ident,
            "depth_change": obs[arm][ident][0] != obs[refarm][ident][0],
            "answer_change": obs[arm][ident][1] != obs[refarm][ident][1],
        }
        for ident in sorted(items)
    ]


def _validate_receipts(root):
    root = Path(root)
    log = root.with_suffix(".log")
    receipt = root.with_suffix(".inputs.sha256")
    _require(log.is_file() and receipt.is_file(), "missing sibling collection receipts")
    log_text = log.read_text(errors="replace")
    _require(
        "Exit status: 0" in log_text
        and "Finished with result: success" in log_text
        and "status=0/SUCCESS" in log_text,
        "collection service did not finish successfully",
    )
    design_path = Path("results/v2/design.json")
    expected = digest(design_path)
    entries = receipt.read_text().splitlines()
    pinned = False
    for line in entries:
        fields = line.split()
        if len(fields) == 2 and fields[1].lstrip("*") in (str(design_path), "design.json"):
            pinned = fields[0] == expected
    _require(pinned, "design input hash missing or stale")


def _validate_exports():
    panel = _json(_MANIFEST)
    hashes = panel.get("exports", {}).get("sha256", {})
    if set(hashes) != set(_EXPORTS):
        raise ValueError("invalid pinned export hash set")
    exports = {name: _json(path) for name, path in _EXPORTS.items()}
    for name, path in _EXPORTS.items():
        if digest(path) != hashes[name]:
            raise ValueError(f"pinned export drift: {name}")
    manifest_items = panel.get("items")
    ids = [item.get("id") for item in manifest_items]
    if len(ids) != 900 or len(set(ids)) != 900:
        raise ValueError("invalid canonical manifest IDs")
    nested = [ident for ident, item in zip(ids, manifest_items, strict=True) if item.get("nested")]
    if len(nested) != 400:
        raise ValueError("invalid nested manifest IDs")
    canonical_rows = exports["canonical"]
    view_rows = exports["views"]
    keys = exports["keys"]
    _require([r.get("id") for r in canonical_rows] == ids, "canonical export IDs differ")
    _require(set(keys) == set(ids), "key coverage differs from manifest")
    _require(len(view_rows) == 6400, "shifted view count differs")
    _require(
        {(r.get("id"), r.get("content_shift"), r.get("label_shift")) for r in view_rows}
        == {(ident, c, s) for ident in nested for c in range(4) for s in range(4)},
        "shifted view IDs differ",
    )
    return panel, exports, manifest_items, nested


def _verify_gold(exports, manifest_items, nested):
    import pyarrow.parquet as pq
    import transfer_data
    from random import Random

    pin = _json("data/transfer_sources.json")
    source = Path(".cache/v2/raw/train.parquet")
    if not source.exists():
        source = Path("raw/train.parquet")
    if digest(source) != pin["sha256"]["train"]:
        raise ValueError("pinned train source drift")
    rows = pq.read_table(source, use_threads=False).to_pylist()
    _require(len(rows) == pin["rows"]["train"], "train source row count drift")
    keyed = exports["keys"]
    normalized_choices = {}
    item_by_id = {item["id"]: item for item in manifest_items}
    for ident in item_by_id:
        try:
            row = rows[int(ident.removeprefix("train-"))]
            original = [
                row[k] for k in ("correct_answer", "distractor1", "distractor2", "distractor3")
            ]
            if any(not isinstance(value, str) for value in original):
                raise ValueError
            choices = list(map(normalize, original))
            Random(f"{SEED}-option-{ident}").shuffle(choices)
            gold = keyed[ident]
            if type(gold) is not int or gold not in range(4):
                raise ValueError
            if choices[gold] != normalize(row["correct_answer"]):
                raise ValueError
            normalized_choices[ident] = choices
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid keyed answer against pinned train source") from exc
    _require(set(normalized_choices) == set(item_by_id), "gold ID coverage differs")
    view_map = {
        (r["id"], r["content_shift"], r["label_shift"]): r["prompt"] for r in exports["views"]
    }
    canonical_map = {r["id"]: r["prompt"] for r in exports["canonical"]}
    for ident in item_by_id:
        choices = normalized_choices[ident]
        question = normalize(rows[int(ident.removeprefix("train-"))]["question"])
        rendered = canonical_map[ident].splitlines()[-5:-1]
        expected = [f"{transfer_data.LETTERS[i]}. {choices[i]}" for i in range(4)]
        _require(rendered == expected, "canonical rendering drift")
        _require(question in canonical_map[ident], "canonical question drift")
        _require(
            rendered[keyed[ident]].endswith(choices[keyed[ident]]),
            "canonical keyed answer drift",
        )
    for ident in nested:
        choices = normalized_choices[ident]
        question = normalize(rows[int(ident.removeprefix("train-"))]["question"])
        for c in range(4):
            for s in range(4):
                rendered = view_map[ident, c, s].splitlines()[-5:-1]
                expected = [
                    f"{transfer_data.LETTERS[(i + s) % 4]}. {choices[(i + c) % 4]}"
                    for i in range(4)
                ]
                _require(rendered == expected, "shifted rendering drift")
                answer_index = transfer_data.answer_index(keyed[ident], c, s)
                answer_line = (answer_index - s) % 4
                _require(
                    v2_effects.original(answer_index, c, s) == keyed[ident]
                    and expected[answer_line].endswith(choices[keyed[ident]]),
                    "shifted keyed answer drift",
                )
                _require(question in view_map[ident, c, s], "shifted question drift")


def analyze(root):
    """Audit first, then validate receipts, score, and return key-free results."""
    root = Path(root)
    design, traces, timings = v2_holdout.audit(root)
    _validate_receipts(root)
    panel, exports, manifest_items, nested_ids = _validate_exports()
    _verify_gold(exports, manifest_items, nested_ids)
    items = design.get("items")
    _require(isinstance(items, list), "audited design lacks manifest items")
    labels = {ident: exports["keys"][ident] for ident in (item["id"] for item in manifest_items)}
    costs = _costs(root, sorted(design["arms"]))
    scoring_items = {
        item["id"]: {
            "block": item["block"],
            "label": labels[item["id"]],
            "stratum": "SciQ",
        }
        for item in items
    }
    aggregated = canonical(scoring_items, timings)
    effects = v2_effects.label_effects(
        nested_ids, traces, _json("results/v2/fit-01/decisions.json")
    )
    return {
        "summary": aggregated["summary"],
        "comparisons": aggregated["comparisons"],
        "private_switches": private_switches(scoring_items, timings, aggregated["comparisons"]),
        "label_effects": effects,
        "costs": costs,
        "design_sha256": digest(Path("results/v2/design.json")),
        "tree_sha256": _tree_digest(root),
        "manifest_sha256": digest(_MANIFEST),
        "exports_sha256": panel["exports"]["sha256"],
    }


def private_switches(items, timings, comparisons):
    """Per-ID correct-to-wrong and wrong-to-correct switches; local output only, never public."""
    observed = {key: _observations(rows) for key, rows in timings.items()}
    out = {}
    for name in comparisons:
        left, right = name.split(" - ")
        key_a, arm_a = left.rsplit("/", 1)
        key_b, arm_b = right.rsplit("/", 1)
        _require(
            arm_a in observed.get(key_a, {}) and arm_b in observed.get(key_b, {}),
            f"missing observations for {name}",
        )
        obs_a, obs_b = observed[key_a][arm_a], observed[key_b][arm_b]
        _require(
            set(obs_a) == set(items) and set(obs_b) == set(items),
            f"switch observations must cover the item IDs exactly: {name}",
        )
        right_a = {ident for ident in items if obs_a[ident][1] == items[ident]["label"]}
        right_b = {ident for ident in items if obs_b[ident][1] == items[ident]["label"]}
        beneficial = sorted(right_a - right_b)
        harmful = sorted(right_b - right_a)
        _require(
            len(beneficial) == comparisons[name]["wins"]
            and len(harmful) == comparisons[name]["losses"],
            f"switch counts disagree with comparison: {name}",
        )
        out[name] = {"harmful_ids": harmful, "beneficial_ids": beneficial}
    return out


def _costs(root, keys):
    """Return audited per-key session costs in session order, with no key material."""
    out = {}
    for key in keys:
        rows = []
        for rep in range(3):
            session = _json(Path(root) / key / f"session-{rep}.json")
            runtime = session["runtime"]
            rows.append(
                {
                    "setup_s": session["setup_s"],
                    "trace_s": session["trace_s"],
                    "warmup_s": session["warmup_s"],
                    "timing_s": session["timing_s"],
                    "load_s": runtime["load_s"],
                    "conversion_s": runtime["conversion_s"],
                }
            )
        out[key] = rows
    return out


_DERIVED = ("replicated", "reversal")


def _public(result):
    """Drop derived flags from secondary cells in a copy; primary and estimates stay unchanged."""
    labels = result["label_effects"]

    def strip(cell):
        return {name: value for name, value in cell.items() if name not in _DERIVED}

    effects = {
        key: cell if key == "24-rtn" else strip(cell) for key, cell in labels["effects"].items()
    }
    paired = {key: strip(cell) for key, cell in labels["paired"].items()}
    sensitivity = {
        key: {name: strip(cell) for name, cell in cells.items()}
        for key, cells in labels["sensitivity"].items()
    }
    base = {name: value for name, value in result.items() if name != "private_switches"}
    return base | {
        "label_effects": labels | {"effects": effects, "paired": paired, "sensitivity": sensitivity}
    }


def _tree_digest(root):
    h = sha256()
    for path in sorted(Path(root).rglob("*")):
        if path.is_file():
            h.update(path.relative_to(root).as_posix().encode() + b"\0")
            h.update(bytes.fromhex(digest(path)))
    return h.hexdigest()


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit("usage: python v2_report.py DIR OUTPUT.json")
    result = analyze(Path(args[0]))
    switches = _encode(result.pop("private_switches"))
    public = _encode(_public(result))
    _store(Path(args[1]), public)
    _store(_SWITCHES, switches)


def _encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode()


def _store(path, payload):
    """Create an immutable output once; identical replays pass, modified files fail."""
    if path.exists():
        _require(path.read_bytes() == payload, f"immutable output differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
