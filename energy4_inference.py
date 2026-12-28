"""Validate GPU telemetry on 12 historical debug prompts, with no answer keys."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean
from time import monotonic, sleep

from arc_policy import replay as predict_exit
from arc2_replay import validate_traces
from energy3_meter import record
from energy4_admission import A100Meter, collect, _cpu
from energy4_polling import _check, _emit, _screen
from energy4_validation import evaluate, schedule


def plans(design):
    c, p = design["controls"], design["primary"]
    arms = dict(A=c["bf16_full"], B=c["d4"], F=c["bf16_native"], T=p["transfer"], H=p["refit"])
    if (
        arms["A"] != ["bf16", "fixed", 4]
        or arms["B"] != ["loop", "fixed", 4]
        or arms["F"][2] != arms["T"][2]
    ):
        raise ValueError("Fixed depths or transfer changed")
    for name in "FTH":
        v, rule, thresholds = arms[name]
        if (
            v != ("bf16" if name == "F" else "loop")
            or rule != "native"
            or len(thresholds) != 3
            or not all(0 <= x <= 2 for x in thresholds)
        ):
            raise ValueError("Unexpected stopping policy")
    return arms


def tasks():
    def control(arm):
        return dict(block=-1, arm=arm, mode="hz5")

    return [control("idle-before"), control("soak"), *schedule(), control("idle-after")]


def validate_stream(row, traces, policies, ids):
    """Check every timed request against an untimed trace on this same board."""
    try:
        plan = policies[row["task"]["arm"]]
        obs = row["obs"]
        if (
            len(ids) != 12
            or not obs
            or len(obs) % 12
            or type(row["count"]) is not int
            or row["count"] != len(obs)
        ):
            raise ValueError("Incomplete debug cycle")
        for i, (key, depth, choice, top, ms) in enumerate(obs):
            if key != ids[i % 12] or (depth, choice, top) != predict_exit(
                traces[plan[0], key], plan
            ):
                raise ValueError("Depth, prediction or order drift")
            if type(ms) not in (int, float) or not isfinite(ms) or ms <= 0:
                raise ValueError("Invalid latency")
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Malformed observations") from exc


def fingerprint(data):
    return sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def verify_setup(report, data):
    if report["inputs"] != fingerprint(data):
        raise ValueError("Validation inputs changed")
    expected = json.loads(Path("results/confirm/attempt-01/weights.json").read_text())
    device = report["device"]
    if (
        report["weights"] != expected
        or device["cache"]
        or device["compile"]
        # audit_weights checks every tensor on CUDA. Both models share non-decoder weights.
        or not expected["bf16"]["bytes"] < device["resident"] <= device["peak"]
        or device["transformers"] != "4.54.1"
        or device["torch"].split("+")[0] != "2.11.0"
        or device["cuda"] != "12.8"
        or "A100" not in device["gpu"]
    ):
        raise ValueError("Packing, residency or runtime drift")
    kernels = report["kernels"]
    if [(r["k"], r["n"]) for r in kernels] != [(2048, 2048), (2048, 5632), (5632, 2048)] or not all(
        0 <= r["relative_l2"] < 0.02 and 0 <= r["max_basis_error"] <= 0.001 for r in kernels
    ):
        raise ValueError("Kernel oracle")
    if len(report["oracle"]) != 168 or not all(0 <= x < 0.02 for x in report["oracle"].values()):
        raise ValueError("Real activation oracle")
    early = report["early"]
    if [(r["variant"], r["depth"]) for r in early] != [
        (v, d) for v in ("bf16", "loop") for d in (2, 3)
    ] or not all(r["calls"] == 24 * r["depth"] and 0 <= r["error"] <= 0.001 for r in early):
        raise ValueError("Early parity")
    for variant in ("bf16", "loop"):
        rows = report["parity-" + variant]
        if [r["id"] for r in rows] != list(data["debug"]):
            raise ValueError("Parity coverage")
        for r in rows:
            checks = r["checked"]
            if not (
                0 <= r["max_error"] <= 0.001
                and 1 <= len(r["greedy"]) <= 3
                and all(checks[f"fixed_{d}"] == 1 for d in (1, 2, 3))
                and checks["fixed_4"] == len(r["greedy"])
                and sum(checks.get(f"native_{d}", 0) for d in range(1, 5)) == 1
            ):
                raise ValueError("Reference parity")
    return validate_traces(report["traces"], data["debug"])


def prepare(data, out):
    import torch
    from transformers import AutoTokenizer
    from arc2_checks import early_checks, real_activations
    import arc_study
    from energy4_bundle import fetch

    fetch(data["sources"])
    tok = AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True)
    debug = data["debug"]
    tokens = torch.tensor(data["tokens"], device="cuda")
    models = arc_study.prepare(out, tok, debug)
    prompt = next(iter(debug.values()))["prompt"]
    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device="cuda")
    report = {p.stem: json.loads(p.read_text()) for p in out.glob("*.json")}
    report.update(
        inputs=fingerprint(data),
        oracle=real_activations(models, ids, tok),
        early=early_checks(models, ids),
        traces=list(arc_study.trace_panel(out, models, tok, tokens, debug, "debug").values()),
    )

    def request(key, plan):
        return arc_study.request(models, tok, tokens, debug[key], plan)

    return request, report


def meter_mode(mode):
    return "off" if mode in ("off1", "off2") else mode


def measure_task(i, task, meter, request, policies, ids):
    import torch

    arm = task["arm"]
    lead = 0
    start = monotonic()
    if arm.startswith("idle"):
        sleep(45)
        lead = monotonic() - start
    elif i >= 2 and (i - 2) % 4 == 0:
        for key in ids * 10:
            request(key, policies[arm])
        lead = monotonic() - start
        if lead < 5:
            raise ValueError("Short lead")

    def work():
        if arm.startswith("idle"):
            sleep(30.1)
            return 0, None
        if arm == "soak":
            for j in range(600):
                request(ids[j // 2 % 12], policies["AB"[j % 2]])
            return 600, None
        obs = []
        start = monotonic()
        while monotonic() - start < 33:
            for k in ids:
                result, ms = request(k, policies[arm])
                obs.append([k, *result, ms])
        torch.cuda.synchronize()
        return len(obs), obs

    torch.cuda.synchronize()
    raw, (count, obs) = record(meter, work, meter_mode(task["mode"]))
    return dict(task=task, raw=raw, count=count, obs=obs, lead_s=lead)


def run():
    import torch

    data = json.loads(Path("inputs.json").read_text())
    screen = collect()
    _emit(0, {"screen": screen})
    baseline = _screen(screen)
    previous = screen["windows"][-1]["end"]
    torch.manual_seed(23123)
    torch.set_num_threads(1)
    out = Path("diagnostics")
    out.mkdir()
    try:
        request, report = prepare(data, out)
    except Exception as exc:
        _emit(
            1,
            dict(
                failed="setup",
                exception=type(exc).__name__,
                partial={p.stem: json.loads(p.read_text()) for p in out.glob("*.json")},
            ),
        )
        raise
    _emit(1, report)
    traces = verify_setup(report, data)
    ids = sorted(data["debug"])
    policies = data["policies"]
    meter = A100Meter()
    try:
        if meter.identity() != screen["identity"]:
            raise ValueError("Device changed")
        for i, task in enumerate(tasks()):
            meter.pending = {"samples": [], "counters": []}
            try:
                row = measure_task(i, task, meter, request, policies, ids)
            except Exception:
                _emit(i + 2, dict(failed=task, partial=meter.pending))
                raise
            _emit(i + 2, row)
            previous = _check(row, screen, baseline, previous)
            if task["arm"] in policies:
                validate_stream(row, traces, policies, ids)
        end = meter.identity()
    finally:
        meter.close()
    _emit(len(tasks()) + 2, dict(identity_end=end, cpu_end=_cpu()))
    if end != screen["identity"]:
        raise ValueError("Device changed")


def replay(events, data):
    """Reconstruct all windows before computing the five policy diagnostics."""
    from energy3_audit import cadence
    from energy_audit import check, idle, measure, thermal

    expected = tasks()
    check(len(events) == len(expected) + 3, "Incomplete validation")
    screen = events[0]["screen"]
    baseline = _screen(screen)
    previous = screen["windows"][-1]["end"]
    traces = verify_setup(events[1], data)
    ids = sorted(data["debug"])
    rows = []
    for i, task in enumerate(expected):
        row = events[i + 2]
        check(row["task"] == task, "Window sequence")
        previous = _check(row, screen, baseline, previous)
        arm, mode = task["arm"], meter_mode(task["mode"])
        raw = row["raw"]
        info = measure(raw, baseline, mode != "off")
        info.update(cadence(raw, mode), **task, count=row["count"])
        info.setdefault("integral", None)
        lead = row["lead_s"]
        check(isfinite(lead) and type(row["count"]) is int, "Invalid lead or count")
        if arm.startswith("idle"):
            idle(raw, info)
            check(lead >= 45 and row["count"] == 0 and row["obs"] is None, "Idle rest")
            if arm == "idle-after":
                check(abs(info["w"] - rows[0]["w"]) <= 5, "Idle drift")
        elif arm == "soak":
            check(row["count"] == 600 and row["obs"] is None and lead == 0, "Conditioning count")
            info["temps"] = thermal(raw)
        else:
            check(
                info["seconds"] >= 33 and info["w"] > rows[0]["w"] + 20,
                "Short or inactive inference",
            )
            position = (i - 2) % 4
            check(lead >= 5 if position == 0 else lead == 0, "Lead-in duration")
            temps = [r["temperature"] for r in rows[i - position :]] + [info["temperature"]]
            check(max(temps) - min(temps) <= 4, "Quartet start temperatures")
            validate_stream(row, traces, data["policies"], ids)
            info["request_ms"] = mean(o[-1] for o in row["obs"])
        rows.append(info)
    check(events[-1]["identity_end"] == screen["identity"], "Device changed")
    usage = events[-1]["cpu_end"]["usage"]
    check(type(usage) is int and usage > screen["cpu"]["after_us"], "Missing CPU accounting")
    return dict(complete=True, windows=rows, **evaluate(rows[2:-1]))


if __name__ == "__main__":
    import torch

    with torch.inference_mode():
        run()
