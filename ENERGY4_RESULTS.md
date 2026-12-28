# A100 power and energy measurements

**The large polling discrepancy seen on the RTX 3070 did not recur on this A100.** During matrix multiplication, rapid counter queries gave a 0.03% gap between counter energy and integrated power. The [corrected language model job](#phase-b2-stopped-at-weight-verification) passed installation and stopped at the weight comparison before any timed requests. A [targeted diagnostic](#packing-diagnostic) reproduced the A100 packing result on the RTX 3070 by substituting the A100 calibration statistics. The effect of INT4 on A100 inference energy remains unknown. The 480 reserved ARC questions remain unused.

## First assignment

The [private job receipt](results/energy4/s0/run.json) identifies the exact code and image. The only uploaded files were the admission script and two meter modules. The job reported a single NVIDIA A100-SXM4-80GB, driver 595.112.13, CUDA 12.8, PyTorch 2.11.0 and a 400 W enforced limit. CUDA and NVML agreed on the device. GPU partitioning was disabled and the driver reported PCI passthrough. CPU accounting advanced.

The [record](results/energy4/s0/admission.json) shows no clients before initialization. It contains no usable sample under load, so process visibility and exclusive use remain unverified. The first attempt to observe GPU health returned NVML status 3, `Not Supported`. In [the recorder](energy3_meter.py), the initial health sample precedes the first counter call. Both arrays in the interrupted window are empty. **The energy counter itself was never tested.**

The script returned its rejection code 2. Hugging Face marked the job as an error and reported four scheduling seconds and four running seconds. The billing API attributed one minute, **$0.041667** in compute usage, to this job. That measures rental cost. It provides no estimate of electricity consumption.

## Why the check needs revision

We carried over a requirement for two power fields from the RTX 3070. [NVIDIA's field reference](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlFieldValueEnums.html) excludes GA100 from one-second average power (field 185). [NVIDIA identifies GA100 as the chip in A100](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/). The original [meter](energy3_meter.py) requires both fields to succeed. This makes the check incompatible with the documented A100 capabilities. The log lacks the failing function or field ID, so the exact source of this error is unresolved.

The [energy integral](energy_audit.py) uses instantaneous power (field 186). The [second screen](energy4_protocol.md#amendment-for-a-second-a100-assignment) records per-field status and allows a consistently unsupported field 185 on A100. It still requires instantaneous power, endpoint energy, observable clients and all the throughput and agreement checks.

## Second assignment

The [revised job](results/energy4/s0b/run.json) passed the amended screen. Both four-second windows completed. In [all 44 observations](results/energy4/s0b/admission.json) the power query itself succeeded. Instantaneous power (186) returned success and one-second average (185) returned status 3. No average was inferred. This directly confirms the incompatibility on the second device. The first assignment had a different device hash and its error remains unattributed.

| Check | First window | Second window |
|---|---:|---:|
| Cumulative counter change | 1,548.538 J | 1,600.482 J |
| Usable instantaneous power observations | 22 | 22 |
| Peak temperature | 52 °C | 54 °C |

The counter calls took 4.33–4.91 ms. These brief capability windows would exceed the subsequent 0.1% boundary-time criterion at four seconds. Keep them out of the energy comparison. The longer polling windows must pass that criterion on their own.

The [identity check](energy_meter.py) compared CUDA and NVML device identifiers and PCI handles before recording a device hash. The assignment showed a full A100-SXM4-80GB with GPU partitioning disabled and [passthrough mode](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlVirtualGpuEnums.html). [NVIDIA documents](https://docs.nvidia.com/vgpu/16.0/grid-vgpu-user-guide/index.html) that passthrough assigns the board to one virtual machine. [Hugging Face describes a Job as a virtual machine](https://huggingface.co/docs/huggingface_hub/concepts/sandbox). No clients were present at startup. Every observed compute process list contained only our PID, 63, and there were no graphics clients. This supports board attribution during the screen. Transient activity between observations could go undetected. Repeat the checks on each new assignment.

Scheduling took 220 seconds and execution took 12 seconds according to the Jobs API. Billing attributed one minute at $0.041667, bringing both screens to **$0.083334**.

## Phase A on the A100

**Frequent energy queries did not reproduce the [RTX 3070 discrepancy](ENERGY3_RESULTS.md).** The [A100 crossover](energy4_protocol.md#phase-a-on-the-cloud) completed all 32 windows on one board. The [run record](results/energy4/A/run.json) identifies the image and code. All 3,664 health samples showed the caller alone, the limit stayed at 400 W and peak temperature was 64 °C. The 24 billed minutes cost $1.000008. Together with the two screens that brings usage to $1.083342.

Each row combines four windows. Counter watts divide total counter joules by elapsed seconds. Sampled watts use the time integral of instantaneous power over those same seconds. The signed gap is 100 × (1 − counter joules / integrated joules). The last column shows the individual gaps in chronological block order. All modes query energy at the boundaries. Only slow and fast make extra energy queries inside each window.

| Work | Mode | Extra reads/s | Counter W | Sampled W | Gap | Block gaps (%) |
|---|---|---:|---:|---:|---:|---|
| Idle | Off | 0 | 82.63 | — | — | — |
| Idle | 5 Hz power | 0 | 82.76 | 82.82 | 0.07% | +0.223, −0.088, −0.104, +0.259 |
| Idle | Slow | 0.96 | 82.33 | 82.39 | 0.07% | −0.102, +0.224, +0.237, −0.075 |
| Idle | Fast | 66.28 | 82.52 | 82.60 | 0.09% | −0.064, +0.243, +0.248, −0.067 |
| Load | Off | 0 | 398.46 | — | — | — |
| Load | 5 Hz power | 0 | 398.79 | 398.93 | 0.04% | +0.078, −0.015, −0.024, +0.105 |
| Load | Slow | 0.96 | 398.42 | 398.90 | 0.12% | +0.085, +0.085, −0.082, +0.389 |
| Load | Fast | 63.99 | 398.95 | 399.07 | 0.03% | −0.101, +0.102, +0.177, −0.061 |

Under load, throughput was 1,761.41, 1,761.99, 1,758.30 and 1,761.00 matrix products/s respectively. Fast polling changed throughput by −0.056% relative to 5 Hz power alone. Mean observed compute clocks for those two modes were 1,266.17 and 1,266.59 MHz, with memory at 1,593 MHz throughout. Idle compute clocks stayed at 1,155 MHz.

The [raw observations](results/energy4/A/events.json.gz) and [reconstructed results](results/energy4/A/decision.json) support proceeding to the [inference check](energy4_protocol.md#phase-b-on-the-cloud). This comparison has four blocks on one device. The two signals may share hardware. Their agreement cannot establish absolute accuracy, isolate the cause of the earlier discrepancy or predict the energy cost of language model inference.

## Phase B setup failure

The [private job](results/energy4/B/run.json) ended with exit code 1. The [setup log](results/energy4/B/setup.json) reports `externally-managed-environment`. The [original command](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/blob/5a0e2337ed1b2cd7114f2e8837ce40e4dee4e567/energy4_protocol.md#phase-b-on-the-cloud) asked pip to install dependencies into the image's [externally managed Python](https://packaging.python.org/en/latest/specifications/externally-managed-environments/). The shell stopped before starting the inference script. No assignment screen, checkpoint download, weight packing, model inference or validation window occurred on this job. There are no observations with which to judge the five policies.

The Jobs API reported 67 seconds from creation to termination and no start or running duration. The billing API had no matching entry at the time recorded in the manifest. **An absent charge is unresolved.** Keep the $2.916690 reservation against the $25 ceiling in addition to $1.083342 in confirmed charges. The first attempt ended without an automatic retry.

The [approved second attempt](energy4_protocol.md#one-corrected-submission) uses an isolated installation. A local CPU preflight verified the six package versions and locations, the PyTorch build and the runner imports on the original archive. The original failure, data split, thresholds and admission criteria stay fixed.

## Phase B2 stopped at weight verification

**The corrected installation worked. The weight check then stopped the experiment before timed inference.** The [second setup log](results/energy4/B2/setup.json) confirms that the job imported the pinned dependencies. The [job record](results/energy4/B2/run.json) has the same experiment archive digest as the [first attempt](results/energy4/B/run.json). Only the surrounding launch procedure changed.

The new A100 passed the [assignment screen](results/energy4/B2/events.json). All 44 samples reported the caller alone, usable instantaneous power and an unsupported average field. Peak temperature was 52 °C. The three synthetic INT4 kernel checks passed. The largest relative L2 error was 0.002656 against a limit of 0.02, with zero basis error. These checks test matrix operations in isolation.

The job verified the public source hashes, loaded Ouro-1.4B, collected calibration statistics for all four loops and built the packed model. The [weight audit](checks.py#L125-L149) confirmed that both models were resident on the GPU and counted 168 packed projections. The [loader](arc_study.py#L80-L94) then raised `Packing drift` because the audit record differed from the [frozen reference](results/confirm/attempt-01/weights.json).

The record compares byte counts and a digest that covers packed values and quantization metadata. The loader saved the new record only on success, so **the differing field in B2 is unknown**. The saved evidence cannot distinguish a size change from a digest change or establish a hardware cause. The [previous RTX validation](results/energy3/B/weights.json) did match the frozen reference. The A100 failure tells us nothing about quantized model accuracy or relative energy use. Reference parity, the 80 timed windows and the reserved evaluation never ran.

The Jobs API reported five scheduling seconds and 53 running seconds. Billing attributed two minutes ($0.083334). The [ledger](results/energy4/B2/run.json) records $1.166676 in posted charges across the experiment. Keeping the entire $2.916690 first-attempt reservation leaves $20.916634 available under the $25 cap. The first attempt still had no billing entry when checked. The experiment stopped at this gate.

## Packing diagnostic

**Changing only the calibration statistics on the RTX 3070 reproduced the A100 packed model exactly.** This identifies a reproducible source of the mismatch. The earlier B2 job never saved its observed weight record, so we cannot retroactively verify which field differed in that run.

### What changed

The [RTX 3070 baseline](results/energy4/packing/rtx.json) matched the frozen weight audit and all 672 historical activation totals (168 projections × four loops). The [new A100 run](results/energy4/packing/a100.json) used the same verified public files and token sequences. All 168 original BF16 projection matrices matched byte for byte by SHA-256. Both models had the expected byte counts and the INT4 model contained 168 packed projections. Only `loop.packed_hash` differed in the aggregate audit.

The quantizer uses calibration statistics to decide how much of each group’s range to keep. In a group of 128 weights, [the implementation](quant.py#L12-L49) tries three clipping factors and chooses the one with the smallest weighted reconstruction error. The statistics determine how much weight to give each input channel. A small change can alter the winner for a group.

| Measurement | Different entries | Total | Share |
|---|---:|---:|---:|
| FP32 calibration statistics | 430,067 | 430,080 | 99.9970% |
| Four-bit codes | 133,385 | 1,233,125,376 | 0.0108% |
| BF16 scales | 7,220 | 9,633,792 | 0.0749% |
| BF16 offsets | 6,973 | 9,633,792 | 0.0724% |

Every projection had at least one difference in each of these four categories. The table counts exact changes, without measuring their magnitude. Several projections share the same input, so entries in the first row are correlated. The final three rows come from the verified reconstruction below. Changing a scale or offset can change a decoded weight even if its code stays the same. **The share of different codes cannot predict accuracy loss.**

For example, the first layer’s query projection had 2,047 differing calibration statistics out of 2,048. Only 133 of its 4,194,304 codes changed, along with eight scales and seven offsets.

### How we isolated the difference

1. The A100 emitted its [screen, fingerprints and channel statistics](results/energy4/packing/a100.log.json.gz) before the unchanged equality check rejected the pack. The job ended with `Packing drift`, as required on any mismatch. All three diagnostic events were complete.
2. As a control, we encoded and decoded the RTX statistics, then repacked locally. All codes, scales and offsets matched. For the substitution we reproduced the RTX baseline again and changed only the FP32 channel statistics to the A100 values.
3. The [substitution](results/energy4/packing/substitution.json) reproduced the A100 aggregate record and every individual packed, scale and offset fingerprint. The [comparison](energy4_compare.py) regenerated the logical four-bit codes in 256-row chunks, packed them again and verified them against each packed layer before counting differences.

The result shows that the calibration vectors alone suffice to reproduce this particular change. We did not isolate the upstream operation responsible. Both runs used PyTorch 2.11.0 with CUDA 12.8 and Transformers 4.54.1. GPU, driver and Python patch version varied. This was a single A100 assignment and the reverse substitution has not been tested. No inference timing, energy comparison, accuracy measurement or evaluation prompt was part of the diagnostic.

**Next test.** Freeze the original RTX calibration vectors, verify their fingerprints, and pack on the A100 using those vectors. Keep the historical digest and parity requirements. Test this direction before attempting inference validation.

The [receipt](results/energy4/packing/run.json) reports 82 running seconds, two billed minutes and $0.083334 for the diagnostic. The three local GPU processes used 67.39 wall seconds combined. Total posted charges were $1.250010. The first setup failure still lacked a billing entry. Holding its full $2.916690 reservation leaves **$20.833300** of the original $25.

## Frozen calibration preflight

**The RTX 3070 reproduced the reference model using the frozen statistics. The reverse test on an A100 remains open.** The [frozen file](results/energy4/B3/rtx.bin) contains 96 distinct vectors for 168 projections. Several projections see the same input. Each vector matched its earlier fingerprint. Both the quantizer and the independent activation check read those same values. The resulting INT4 weights matched the original packed digest.

On 12 debug prompts per precision, the [local preflight](results/energy4/B3/preflight.json) measured zero maximum error against each precision’s own reference. This checks implementation parity. It says nothing about the accuracy difference between BF16 and INT4. The separate packed-kernel check on real activations passed for all 168 projections, with maximum relative error 0.00723 against a 0.02 limit.

Hugging Face rejected the [direct request](results/energy4/B3/rejected-request.json) and the [smaller request](results/energy4/B3/rejected-delta.json) with HTTP 413. The command strings totaled 1,469,250 and 949,874 characters respectively. For the smaller request we sent the differences from the earlier A100 calibration. A [local rehearsal](results/energy4/B3/transport.json) used the archived A100 values to restore the RTX file byte for byte and repeated the same [parity results](results/energy4/B3/rehearsal.json). Neither request created a job. The two budget checks reserved capacity for the same single run. Neither incurred a new compute charge. No A100 inference windows or answers were collected.

## Replay on CPU

The first screen ran at revision `3d4ae0c`. The following check verifies the frozen files in local Git history and replays the original receipt through the current validator. It requires no GPU, network access or payment.

```bash
.venv/bin/python - <<'PY'
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from energy4_admission import assess

folder = Path("results/energy4/s0")
run = json.loads((folder / "run.json").read_text())
for path, digest in run["sha256"].items():
    data = (Path(path).read_bytes() if path.startswith("results/") else
            check_output(["git", "show", f"3d4ae0c8db9633a868dc6f722f6dc21267433dd7:{path}"]))
    assert sha256(data).hexdigest() == digest, path
receipt = json.loads((folder / "admission.json").read_text())
reasons = assess(receipt["record"])
assert reasons == receipt["failures"] and reasons and receipt["eligible"] is False
assert run["billing"]["totalCostMicroUsd"] == 41667
print("First screen", reasons)
folder = Path("results/energy4/s0b")
run = json.loads((folder / "run.json").read_text())
for path, digest in run["sha256"].items():
    data = (Path(path).read_bytes() if path.startswith("results/") else
            check_output(["git", "show", f"0311b82d899070eb6ea92e93af47a4c4d6087131:{path}"]))
    assert sha256(data).hexdigest() == digest, path
receipt = json.loads((folder / "admission.json").read_text())
assert assess(receipt["record"]) == receipt["failures"] == [] and receipt["eligible"] is True
assert run["billing"]["totalCostMicroUsd"] == 41667
print("Second screen passed")

import gzip
from energy4_polling import replay

folder = Path("results/energy4/A")
run = json.loads((folder / "run.json").read_text())
for path, digest in run["sha256"].items():
    data = (Path(path).read_bytes() if path.startswith("results/") else
            check_output(["git", "show", run["code_revision"] + ":" + path]))
    assert sha256(data).hexdigest() == digest, path
events = json.loads(gzip.decompress((folder / "events.json.gz").read_bytes()))
assert replay(events) == json.loads((folder / "decision.json").read_text())
assert run["billing"]["totalCostMicroUsd"] == 1000008
print("All 32 polling windows verified")

folder = Path("results/energy4/B")
run = json.loads((folder / "run.json").read_text())
for path, digest in run["sha256"].items():
    data = (Path(path).read_bytes() if path.startswith("results/") else
            check_output(["git", "show", run["code_revision"] + ":" + path]))
    assert sha256(data).hexdigest() == digest, path
setup = json.loads((folder / "setup.json").read_text())
assert run["job"]["status"]["stage"] == "ERROR" and run["job"]["retry"] == 0
assert setup["log"][0] == "error: externally-managed-environment"
assert not any(line.startswith("E4 ") for line in setup["log"])
assert setup["events"] == 0 and setup["complete"] is False
print("Phase B setup failure verified")

from energy4_polling import decode, _screen

folder = Path("results/energy4/B2")
run = json.loads((folder / "run.json").read_text())
for path, digest in run["sha256"].items():
    data = (Path(path).read_bytes() if path.startswith("results/") else
            check_output(["git", "show", run["code_revision"] + ":" + path]))
    assert sha256(data).hexdigest() == digest, path
setup = json.loads((folder / "setup.json").read_text())
assert run["job"]["status"]["stage"] == "ERROR" and run["job"]["retry"] == 0
assert run["archive_sha256"] == json.loads(Path("results/energy4/B/run.json").read_text())["archive_sha256"]
assert "CPU imports verified" in setup["log"] and setup["log"][-1] == "ValueError: Packing drift"
events = decode(setup["log"], count=2)
assert events == json.loads((folder / "events.json").read_text())
_screen(events[0]["screen"])
assert events[1]["failed"] == "setup" and set(events[1]["partial"]) == {"kernels"}
kernels = events[1]["partial"]["kernels"]
assert [(r["k"], r["n"]) for r in kernels] == [(2048, 2048), (2048, 5632), (5632, 2048)]
assert all(0 <= r["relative_l2"] < 0.02 and 0 <= r["max_basis_error"] <= 0.001 for r in kernels)
assert setup["inference_windows"] == 0 and setup["complete"] is False
ledger = run["ledger"]
assert run["billing"]["totalCostMicroUsd"] == ledger["posted_micro_usd"]["B2"] == 83334
assert sum(x for x in ledger["posted_micro_usd"].values() if x is not None) == 1166676
assert 25000000 - 1166676 - ledger["admission"]["prior_b_hold_micro_usd"] == 20916634
print("Phase B2 stopped before timing at the frozen weight check")

from energy4_compare import ROOT, compare, totals
run = json.loads((ROOT / "run.json").read_text())
for path, digest in run["sha256"].items():
    rev = run["analysis_revision"] if path == "energy4_compare.py" else run["code_revision"]
    data = (Path(path).read_bytes() if path.startswith("results/") else
            check_output(["git", "show", rev + ":" + path]))
    assert sha256(data).hexdigest() == digest, path
logs = json.loads(gzip.decompress((ROOT / "a100.log.json.gz").read_bytes()))
assert logs[-1] == "ValueError: Packing drift" and run["job"]["retry"] == 0
events = decode(logs, count=3)
local = json.loads((ROOT / "rtx.json").read_text())
remote = json.loads((ROOT / "a100.json").read_text())
swap = json.loads((ROOT / "substitution.json").read_text())
assert remote == events[1]
summary, moments = compare(local, events)
assert summary["fields"] == ["loop.packed_hash"] and len(moments) == 168
assert not summary["projections"]["source"]
assert all(len(summary["projections"][k]) == 168 for k in ("moment", "packed", "scale", "offset"))
assert swap["observed"] == remote["observed"] and swap["inventory"] == remote["inventory"]
counts = totals(local, remote, swap)
assert counts == dict(codes=133385, weights=1233125376, scale=7220, offset=6973,
                      groups=9633792, moments=430067, channels=430080)
assert run["billing"]["totalCostMicroUsd"] == 83334
assert run["ledger"]["remaining_after_hold_micro_usd"] == 20833300
print("Packing diagnostic and stored substitution verified", counts)
PY
```


This CPU check verifies the saved observations, fingerprints and totals. Regenerating the logical codes requires the original GPU environment and cached public sources. With the [local prerequisites](README.md) in place, run `OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B energy4_compare.py substitute` to print a fresh substitution record for comparison. The command does not submit a cloud job.

### Check the local calibration records

This verifies the archived values on CPU. It does not repeat GPU inference.

```bash
.venv/bin/python -B - <<'PY'
from hashlib import sha256
from pathlib import Path
import json
from energy4_inference import fingerprint
from energy4_transfer import ROOT, VECTORS, REFERENCE, inputs, previous_basis, verify_frozen

def read(name):
    return json.loads((ROOT / name).read_bytes())

data = inputs()
# The rejected package used the previous A100 run to compress the vectors.
inventory = json.loads(REFERENCE.read_bytes())["inventory"]
data["basis"] = sha256(previous_basis(inventory)).hexdigest()
# Restore the historical JSON order before checking its serialized fingerprint.
data["frozen"] = data.pop("frozen")
pre = read("preflight.json")
rehearsal = read("transport.json")
assert sha256(VECTORS.read_bytes()).hexdigest() == data["frozen"]["vectors_sha256"]
capture = read("rehearsal.json")
assert set(capture) == set(rehearsal["identical_to_preflight_fields"]) | {"device", "inputs", "basis"}
for k in rehearsal["identical_to_preflight_fields"]:
    assert capture[k] == pre[k], k
for k in ("device", "inputs", "basis"):
    assert capture[k] == rehearsal[k], k
assert capture["basis"] == data["basis"]
assert capture["inputs"] == fingerprint(data)
for report in (pre, rehearsal, capture):
    verify_frozen(report, data)
    assert report["device"]["gpu"] == "NVIDIA GeForce RTX 3070"
    assert report["observed"] == json.loads(Path("results/confirm/attempt-01/weights.json").read_text())
for variant in ("bf16", "loop"):
    checks = pre["parity-" + variant]
    assert len({row["id"] for row in checks}) == len(checks) == 12
    assert max(row["max_error"] for row in checks) == 0
assert len(pre["oracle"]) == 168 and max(pre["oracle"].values()) < 0.02
for name in ("rejected-request.json", "rejected-delta.json"):
    request = read(name)
    assert request["http_status"] == 413 and request["accepted"] is False
assert rehearsal["archive_sha256"] == read("rejected-delta.json")["archive_sha256"]
print("Local frozen calibration records verified")
PY
```
