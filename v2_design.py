"""Freeze and verify the preregistered V2 held-out request design."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import arc_study
import v2_calibrate


PANEL = Path("data/v2_panel.json")
FIT = Path("results/v2/fit-01")
FREEZE = Path("results/v2/design.json")
_PANEL_SHA256 = "8033828e9a5026d35e9ce2164c957b7ed795a4083e6b75df67113704bbcabbaa"
_LAYERS = (24, 48)
_VARIANTS = ("bf16", "loop", "rtn", "gptq")
_REPEATS = 3


def _json_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _hash_inputs():
    """Hash fit receipts and all registered source and provenance dependencies."""
    if not FIT.is_dir():
        raise ValueError(f"Missing audited fit directory: {FIT}")
    paths = {p.as_posix(): p for p in FIT.rglob("*") if p.is_file()}
    for path in (FIT.with_name(FIT.name + ".inputs.sha256"), FIT.with_name(FIT.name + ".log")):
        if not path.is_file():
            raise ValueError(f"Missing fit receipt: {path}")
        paths[path.as_posix()] = path
    log = FIT.with_name(FIT.name + ".log").read_text(encoding="utf-8")
    if not all(
        marker in log
        for marker in ("Finished with result: success", "status=0/SUCCESS", "Exit status: 0")
    ):
        raise ValueError("Fit success receipt is incomplete")

    files = [
        "V2_REGISTRATION.md",
        "v2_protocol.md",
        "uv.lock",
        "data/v2_panel.json",
        "v2_fit.py",
        "v2_data.py",
        "v2_study.py",
        "v2_gptq.py",
        "v2_runtime.py",
        "v2_calibrate.py",
        "arc_study.py",
        "arc_budget.py",
        "arc_data.py",
        "arc2_data.py",
        "arc2_study.py",
        "arc2_policy.py",
        "arc2_selection.py",
        "arc2_replay.py",
        "arc2_checks.py",
        "arc_policy.py",
        "arc_stats.py",
        "arc_cross.py",
        "arc_protocol.md",
        "arc2_protocol.md",
        "engine.py",
        "checks.py",
        "quant.py",
        "run.py",
        "data.py",
        "arc.sha256",
        "sources.sha256",
        "v2.sha256",
        "data/arc.json",
        "data/arc2_audit.json",
        "data/extended.json",
        "data/manifest.json",
        "results/arc2/fit/decision.json",
        "arc2_report.py",
        "arc2_diagnostics.py",
        "arc2_budget.py",
        "pyproject.toml",
        "transfer_data.py",
        "data/transfer_sources.json",
        "results/transfer/diagnostic/runtime.json",
    ]
    for name in files:
        path = Path(name)
        if not path.is_file():
            raise ValueError(f"Missing design dependency: {path}")
        paths[path.as_posix()] = path
    for path in Path(".").glob("v2_*.py"):
        paths[path.as_posix()] = path
    for layer in _LAYERS:
        for variant in _VARIANTS:
            path = Path(f"results/v2/preflight-01/{layer}-{variant}/weights.json")
            if not path.is_file():
                raise ValueError(f"Missing frozen preflight weights: {path}")
            paths[path.as_posix()] = path
    panel_hash = _digest(PANEL)
    if panel_hash != _PANEL_SHA256:
        raise ValueError("V2 panel hash mismatch")
    return {name: _digest(path) for name, path in sorted(paths.items())}


def view_id(ident, c, s):
    """Return the canonical or shifted presentation identifier."""
    if not isinstance(ident, str) or not ident:
        raise ValueError("ident must be a nonempty string")
    if type(c) is not int or type(s) is not int or not 0 <= c <= 3 or not 0 <= s <= 3:
        raise ValueError("c and s must be integers from zero through three")
    return ident if c == 0 and s == 0 else f"{ident}/{c}/{s}"


def _validate_decision(key, decision):
    if not isinstance(decision, dict):
        raise ValueError(f"Invalid decision for {key}")
    if decision.get("go") is False:
        if (
            decision.get("reason") != "same-size BF16 transfer unavailable"
            or decision.get("transfer") is not None
        ):
            raise ValueError(f"Invalid skipped decision for {key}")
        return "skip"
    if "go" in decision and decision["go"] is not True:
        raise ValueError(f"Invalid audit status for {key}")
    if not {"transfer", "refit", "controls"}.issubset(decision):
        raise ValueError(f"Decision is missing calibrated fields for {key}")
    transfer = decision.get("transfer")
    if transfer is not None and not _valid_cutoffs(transfer):
        raise ValueError(f"Invalid transfer thresholds for {key}")
    refit = decision.get("refit")
    if refit is not None and not _valid_cutoffs(refit):
        raise ValueError(f"Invalid refit thresholds for {key}")
    controls = decision.get("controls")
    if controls is not None:
        if (
            not isinstance(controls, dict)
            or type(controls.get("fixed")) is not int
            or not 1 <= controls["fixed"] <= 4
        ):
            raise ValueError(f"Invalid fixed control for {key}")
        mix = controls.get("mix")
        if mix is not None and (
            not isinstance(mix, dict) or set(mix) != {"low", "high", "fraction"}
        ):
            raise ValueError(f"Invalid mixture control for {key}")
    return "ok"


def _valid_cutoffs(value):
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(type(x) in (int, float) and isfinite(x) for x in value)
    )


def _check_native_vectors(key, decision):
    """Require admitted cutoff vectors to be valid and to start at the native gate value 2.0."""
    vectors = [
        (name, decision[name]) for name in ("transfer", "refit") if decision.get(name) is not None
    ]
    sources = decision.get("eligible_sources") or {}
    if not isinstance(sources, dict):
        raise ValueError(f"Invalid eligible_sources mapping for {key}")
    vectors.extend((f"eligible_sources.{name}", value) for name, value in sources.items())
    for name, value in vectors:
        if not _valid_cutoffs(value) or value[0] != 2.0:
            raise ValueError(f"Invalid native cutoff vector {name} for {key}")


def arm_plan(key, decision, ids):
    """Build static arm plans and the optional question-independent mixture."""
    state = _validate_decision(key, decision)
    if state == "skip":
        return {"plans": {}, "mix": {}}
    plans = {"full": ["bf16" if key.endswith("-bf16") else key.split("-", 1)[1], "fixed", 4]}
    transfer = decision.get("transfer")
    if transfer is not None:
        variant = key.rsplit("-", 1)[1]
        plans["transfer"] = [variant, "native", transfer]
        controls = decision.get("controls")
        if controls is None:
            raise ValueError(f"Missing controls for transferred arm {key}")
        plans["fixed"] = [variant, "fixed", controls["fixed"]]
        if decision.get("refit") is not None:
            plans["refit"] = [variant, "native", decision["refit"]]
        mix = v2_calibrate.mixture(ids, controls["mix"]) if controls.get("mix") is not None else {}
    else:
        mix = {}
    return {"plans": plans, "mix": mix}


def requests(key, arm, items, rep):
    """Yield one repeat's exact scheduled requests as (id, arm name, plan)."""
    if type(rep) is not int or not 0 <= rep < _REPEATS:
        raise ValueError("rep must be 0, 1, or 2")
    problems = {item["id"]: item for item in items}
    if (
        len(problems) != len(items)
        or not isinstance(arm, dict)
        or not isinstance(arm.get("plans"), dict)
    ):
        raise ValueError("Invalid items or arm plans")
    plans = dict(arm["plans"])
    mix = arm.get("mix", {})
    if mix:
        plans["mix"] = None
    for scheduled_rep, ident, name in arc_study.schedule(
        problems, plans, _REPEATS, "v2-held-" + key
    ):
        if scheduled_rep != rep:
            continue
        plan = [key.split("-", 1)[1], "fixed", mix[ident]] if name == "mix" else arm["plans"][name]
        yield ident, name, plan


def sessions(keys):
    """Return the three registered cyclic left rotations of sorted keys."""
    ordered = sorted(keys)
    if not ordered:
        return [[], [], []]
    return [
        ordered[offset % len(ordered) :] + ordered[: offset % len(ordered)] for offset in (0, 3, 6)
    ]


def _schedule_hashes(arms, items):
    result = {}
    for key, arm in sorted(arms.items()):
        for rep in range(_REPEATS):
            stream = list(requests(key, arm, items, rep))
            result[f"{key}/{rep}"] = sha256(_json_bytes(stream)).hexdigest()
    return result


def build():
    """Rebuild a complete design from audited fit receipts and pinned inputs."""
    panel_raw = PANEL.read_bytes()
    if sha256(panel_raw).hexdigest() != _PANEL_SHA256:
        raise ValueError("V2 panel hash mismatch")
    manifest = json.loads(panel_raw)
    items = manifest.get("items")
    if not isinstance(items, list) or len(items) != 900 or len({x.get("id") for x in items}) != 900:
        raise ValueError("V2 panel must contain 900 unique items")
    decisions_path = FIT / "decisions.json"
    if not decisions_path.is_file():
        raise ValueError("Missing audited aggregate fit decisions")
    decisions = json.loads(decisions_path.read_text())
    expected = {f"{n}-{v}" for n in _LAYERS for v in _VARIANTS}
    if set(decisions) != expected:
        raise ValueError("Fit decision coverage is incomplete")
    import v2_study

    if decisions["24-bf16"].get("transfer") != list(v2_study.NATIVE):
        raise ValueError("24-bf16 transfer differs from the registered native thresholds")
    arms = {}
    for key in sorted(expected):
        decision = decisions[key]
        state = _validate_decision(key, decision)
        layer, variant = key.split("-", 1)
        if state == "skip":
            if variant == "bf16" or decisions[f"{layer}-bf16"].get("transfer") is not None:
                raise ValueError(f"Illegitimate skipped arm: {key}")
            continue
        _check_native_vectors(key, decision)
        if variant != "bf16" and decisions[f"{layer}-bf16"].get("transfer") is None:
            raise ValueError(f"Quantized arm admitted without same-size BF16 transfer: {key}")
        if variant == "bf16" and layer == "24" and decision.get("transfer") is None:
            raise ValueError(f"BF16 arm has no transfer policy: {key}")
        if variant != "bf16":
            bf_transfer = decisions[f"{layer}-bf16"]["transfer"]
            if decision["transfer"] != bf_transfer:
                raise ValueError(f"Transfer threshold differs from same-size BF16 source: {key}")
        arms[key] = arm_plan(key, decision, [item["id"] for item in items])
    hashes = _hash_inputs()
    return {
        "items": items,
        "arms": arms,
        "sessions": sessions(list(arms)),
        "schedule_sha256": _schedule_hashes(arms, items),
        "hashes": hashes,
    }


def verify():
    """Return the saved freeze only if it exactly matches current inputs."""
    if not FREEZE.is_file():
        raise ValueError(f"Missing frozen design: {FREEZE}")
    saved = json.loads(FREEZE.read_text())
    if saved != build():
        raise ValueError("Frozen V2 design differs from recomputed design")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    import v2_fit

    v2_fit.audit(FIT)
    design = build()
    encoded = json.dumps(design, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if FREEZE.exists():
        if json.loads(FREEZE.read_text()) != design:
            raise ValueError("Existing frozen design differs; refusing overwrite")
        return
    FREEZE.parent.mkdir(parents=True, exist_ok=True)
    with FREEZE.open("x", encoding="utf-8") as stream:
        stream.write(encoded)


if __name__ == "__main__":
    main()
