"""Recompute the paired report from immutable, completed request logs."""

import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

from analysis import summarize
from data import ADJUDICATION, CAL_PER_TASK, MANIFEST, PILOT_MANIFEST, TEST_PER_TASK, digest
from pilot import RULES, calibrate, score, test_policies


def report(out):
    def read(file):
        return json.loads((out / file).read_text())

    def rows(file):
        return [json.loads(line) for line in (out / file).read_text().splitlines()]

    freeze = read("freeze.json")
    for k, name in [
        ("inputs", "inputs.json"),
        ("calibration", "calibration.jsonl"),
        ("weights", "weights.json"),
    ]:
        if digest(out / name) != freeze[k]:
            raise ValueError(f"Hash mismatch {name}")
    original = freeze["n_per_task"] == 8
    manifest = PILOT_MANIFEST if original else MANIFEST
    if freeze["n_per_task"] != (8 if original else TEST_PER_TASK) or freeze["repeats"] != 3:
        raise ValueError("Unexpected evaluation design")
    if read("inputs.json")["hashes"][str(manifest)] != digest(manifest):
        raise ValueError("Manifest mismatch")
    problems = json.loads(manifest.read_text())["problems"]
    frozen = freeze["policies"]
    selected = read("selection.json")
    calibration = rows("calibration.jsonl")
    grid = {
        task: {
            v: [(r, opt["value"]) for r, opts in item["candidates"].items() for opt in opts]
            for v, item in variants.items()
        }
        for task, variants in selected.items()
    }
    if calibrate(calibration, grid, 4 if original else CAL_PER_TASK) != (frozen, selected):
        raise ValueError("Could not reproduce frozen selection")
    test = rows("test.jsonl")
    for split, results, policies, repeats in [
        ("cal", calibration, grid, 2),
        ("test", test, test_policies(frozen), 3),
    ]:
        gold = {p["id"]: p for p in problems if p["split"] == split}
        expected = {
            (p["task"], p["id"], v, r, x, i)
            for p in gold.values()
            for v, plans in policies[p["task"]].items()
            for r, x in plans
            for i in range(repeats)
        }
        for row in results:
            expected.remove(
                tuple(row[k] for k in ("task", "id", "variant", "rule", "value", "repeat"))
            )
            if (
                score(row["text"], row["ended"], gold[row["id"]]["answer"]) != row["correct"]
                or not 1 <= len(row["depths"]) <= 8
                or not row["ms"] > 0
                or not all(
                    1 <= d <= 4 and (row["rule"] != "fixed" or d == row["value"])
                    for d in row["depths"]
                )
            ):
                raise ValueError(row["id"])
        if expected:
            raise ValueError(f"{len(expected)} missing observations")
    stats = summarize(test, frozen)
    for s in stats:
        rule = s["arm"].split("_")[0]
        choice = frozen[s["task"]][s["variant"]]
        s["budget_ms"] = choice["budget"]
        s["within_budget"] = s["ms"] <= choice["budget"]
        s["within_own_budget"] = s["ms"] <= selected[s["task"]][s["variant"]]["own_budget"]
        s["harmful_rate"] = s["harmful"] / s["n"]
        s["beneficial_rate"] = s["beneficial"] / s["n"]
        s["value"] = (
            4
            if rule == "full"
            else frozen[s["task"]]["bf16"][rule]
            if s["arm"].endswith("transfer")
            else choice[rule]
        )
    with (out / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    if not original:
        if digest(ADJUDICATION) != read("inputs.json")["hashes"][str(ADJUDICATION)]:
            raise ValueError("Adjudication mismatch")
        # Same logged generations and thresholds, varying only the scoring key or inclusion.
        disputed = {line.split()[0] for line in ADJUDICATION.read_text().splitlines()}
        official = {p["id"]: p["official"] for p in problems if p["task"] == "gsm"}
        gsm = [r for r in test if r["task"] == "gsm"]
        published = [dict(r, correct=score(r["text"], r["ended"], official[r["id"]])) for r in gsm]
        undisputed = [r for r in gsm if r["id"] not in disputed]
        with (out / "sensitivity.csv").open("w") as f:
            fields = [
                "key",
                "variant",
                "arm",
                "n",
                "accuracy",
                "harmful",
                "beneficial",
                "regret",
                "refit_gain",
            ]
            writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            for key, sample in (("published", published), ("undisputed", undisputed)):
                for item in summarize(sample, frozen):
                    writer.writerow(dict(item, key=key))
    # Forced-four overhead is paired per debug problem including termination.
    probes = rows("overhead.jsonl")
    details = []
    for variant in frozen["gsm"]:
        for rule in RULES:
            deltas = []
            for p in problems:
                if p["split"] != "debug":
                    continue
                panel = [r for r in probes if r["id"] == p["id"] and r["variant"] == variant]
                if (
                    len(panel) != 12
                    or len({(r["text"], r["ended"], tuple(r["depths"])) for r in panel}) != 1
                ):
                    raise ValueError("Forced-controller baseline diverged")

                def cost(r):
                    return median(a["ms"] for a in panel if a["rule"] == r)

                deltas.append(cost(rule) - cost("fixed"))
            details.append(dict(variant=variant, rule=rule, mean_ms=mean(deltas), deltas_ms=deltas))
    (out / "overhead.json").write_text(json.dumps(details, indent=2) + "\n")
    print(
        len(calibration), "calibration requests,", len(test), "test requests,", len(stats), "arms"
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
