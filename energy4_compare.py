"""Offline device comparison and an optional RTX-only calibration substitution."""

import gzip
import json
from pathlib import Path
import re
import sys

import torch

from energy4_diagnostic import changed, pack_record, prepare, restore_moments, verify_local
from energy4_polling import _screen, decode
import quant

ROOT = Path("results/energy4/packing")
ENVIRONMENT = ("gpu", "torch", "cuda", "transformers", "python")


def vectors(inventory, unique):
    if not inventory or {r["moment"] for r in inventory.values()} != set(unique):
        raise ValueError("Calibration vector coverage")
    return restore_moments({k: unique[r["moment"]] for k, r in inventory.items()}, inventory)


def diff_fields(local, remote):
    for audit in (local, remote):
        if set(audit) != {"bf16", "loop"}:
            raise ValueError("Malformed audit")
        for variant, row in audit.items():
            if (
                set(row) != {"bytes", "packed", "packed_hash"}
                or type(row["bytes"]) is not int
                or row["bytes"] <= 0
                or type(row["packed"]) is not int
                or row["packed"] != (0 if variant == "bf16" else 168)
            ):
                raise ValueError("Malformed weight inventory")
            h = row["packed_hash"]
            if variant == "bf16":
                if h is not None:
                    raise ValueError("Unexpected BF16 digest")
            elif not isinstance(h, str) or not re.fullmatch("[a-f0-9]{64}", h):
                raise ValueError("Malformed packed digest")
    return sorted(
        f"{v}.{k}" for v, row in local.items() for k, x in row.items() if remote[v][k] != x
    )


def compare(local, events):
    verify_local(local)
    first, remote, unique = events
    screen = first["screen"]
    _screen(screen)
    if (
        remote["identity_end"] != screen["identity"]
        or remote["gpu"] != screen["identity"]["gpu"]
        or remote["cpu_end"]["usage"] <= screen["cpu"]["after_us"]
    ):
        raise ValueError("Assignment or CPU accounting")
    if any(
        remote[k] != local[k]
        for k in ("expected", "tokens_sha256", "sources", "torch", "cuda", "transformers")
    ):
        raise ValueError("Calibration inputs or runtime changed")
    for report in (local, remote):
        kernels = report["kernels"]
        if [(x["k"], x["n"]) for x in kernels] != [
            (2048, 2048),
            (2048, 5632),
            (5632, 2048),
        ] or not all(
            0 <= x["max_basis_error"] <= 0.001 and 0 <= x["relative_l2"] < 0.02 for x in kernels
        ):
            raise ValueError("Packed kernel failure")
        if (
            len(report["inventory"]) != 168
            or report["inventory"].keys() != report["masses"].keys()
            or any(
                len(v) != 4 or not all(0 < x < float("inf") for x in v)
                for v in report["masses"].values()
            )
        ):
            raise ValueError("Calibration coverage")
    delta = changed(local["inventory"], remote["inventory"])
    if delta["source"]:
        raise ValueError("BF16 projection inputs differ")
    moments = vectors(remote["inventory"], unique)
    summary = dict(
        fields=diff_fields(local["observed"], remote["observed"]),
        projections=delta,
        different_masses_by_loop=[
            sum(local["masses"][name][i] != remote["masses"][name][i] for name in moments)
            for i in range(4)
        ],
    )
    return summary, moments


def checked_codes(weight, layer, moment):
    """Recover logical codes in the same chunks. Verify every byte against the packed layer."""
    codes = []
    for start in range(0, weight.shape[0], quant._ROW_CHUNK):
        end = start + quant._ROW_CHUNK
        q, meta = quant.codes(weight[start:end], moment)
        if not (
            torch.equal(quant.pack(q), layer.weight[start // 8 : end // 8])
            and torch.equal(
                meta.view(torch.int16), layer.scales_and_zeros[:, start:end].view(torch.int16)
            )
        ):
            raise ValueError("Logical codes do not reconstruct the packed layer")
        codes.append(q)
    return torch.cat(codes)


def count_changes(model, left, right, local, substituted):
    rows = {}
    for name, moment in local.items():
        weight = model.get_submodule(name).weight
        a, b = left.get_submodule(name), right.get_submodule(name)
        x = checked_codes(weight, a, moment)
        y = checked_codes(weight, b, substituted[name])
        meta = a.scales_and_zeros.view(torch.int16) != b.scales_and_zeros.view(torch.int16)
        rows[name] = dict(
            codes=(x != y).sum().item(),
            weights=x.numel(),
            scale=meta[..., 0].sum().item(),
            offset=meta[..., 1].sum().item(),
            groups=meta[..., 0].numel(),
            moments=(moment != substituted[name]).sum().item(),
            channels=moment.numel(),
        )
    return rows


@torch.inference_mode()
def substitute(local, remote, moments):
    model, original, native, repeat = prepare()
    verify_local(repeat)
    if any(repeat[k] != local[k] for k in (*ENVIRONMENT, "inventory", "tokens_sha256", "sources")):
        raise ValueError("Local rerun changed")
    imported = {k: v.cuda() for k, v in moments.items()}
    swapped, record = pack_record(model, imported)
    record["environment"] = {k: repeat[k] for k in ENVIRONMENT}
    record["residual_fields"] = diff_fields(record["observed"], remote["observed"])
    record["residual_projections"] = changed(record["inventory"], remote["inventory"])
    record["counts"] = count_changes(model, original, swapped, native, imported)
    return record


def totals(local, remote, record):
    if record.get("environment") != {k: local[k] for k in ENVIRONMENT}:
        raise ValueError("RTX substitution environment changed")
    if (
        record["residual_fields"] != diff_fields(record["observed"], remote["observed"])
        or record["residual_projections"] != changed(record["inventory"], remote["inventory"])
        or record["counts"].keys() != local["inventory"].keys()
    ):
        raise ValueError("Substitution coverage")
    delta = changed(local["inventory"], record["inventory"])
    if delta["source"] or record["residual_projections"]["moment"]:
        raise ValueError("Substitution changed the wrong inputs")
    fields = ("codes", "weights", "scale", "offset", "groups", "moments", "channels")
    for k, row in record["counts"].items():
        if set(row) != set(fields) or not all(type(x) is int for x in row.values()):
            raise ValueError("Malformed projection counts")
        n, width = local["inventory"][k]["shape"]
        if (row["weights"], row["groups"], row["channels"]) != (n * width, n * width // 128, width):
            raise ValueError("Incorrect denominators")
        for field, key, den in (
            ("codes", "packed", "weights"),
            ("scale", "scale", "groups"),
            ("offset", "offset", "groups"),
            ("moments", "moment", "channels"),
        ):
            if not 0 <= row[field] <= row[den] or (row[field] > 0) != (k in delta[key]):
                raise ValueError("Counts disagree with fingerprints")
    return {k: sum(r[k] for r in record["counts"].values()) for k in fields}


def main():
    local = json.loads((ROOT / "rtx.json").read_text())
    lines = json.loads(gzip.decompress((ROOT / "a100.log.json.gz").read_bytes()))
    events = decode(lines, count=3)
    summary, moments = compare(local, events)
    remote = events[1]
    if remote != json.loads((ROOT / "a100.json").read_text()):
        raise ValueError("Archived A100 report differs from packets")
    if sys.argv[1:] == ["substitute"]:
        result = substitute(local, remote, moments)
        totals(local, remote, result)
        print(json.dumps(result, allow_nan=False, indent=2))
        return
    if sys.argv[1:]:
        raise SystemExit("Use no arguments for CPU replay or substitute for RTX rerun")
    result = json.loads((ROOT / "substitution.json").read_text())
    print(summary["fields"], {k: len(v) for k, v in summary["projections"].items()})
    print("Different recurrence totals", summary["different_masses_by_loop"])
    print("Residual fields", result["residual_fields"])
    print("Residual projections", {k: len(v) for k, v in result["residual_projections"].items()})
    print(totals(local, remote, result))


if __name__ == "__main__":
    main()
