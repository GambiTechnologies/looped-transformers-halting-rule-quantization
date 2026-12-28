# A100 power and energy measurements

**The large polling discrepancy seen on the RTX 3070 did not recur on this A100.** During matrix multiplication, rapid counter queries gave a 0.03% gap between counter energy and integrated power. The [corrected language model job](#phase-b2-stopped-at-weight-verification) passed installation and stopped at the weight comparison before any timed requests. The effect of INT4 on A100 inference energy remains unknown. The 480 reserved ARC questions remain unused.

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

The record compares byte counts and a digest that covers packed values and quantization metadata. The loader saved the new record only on success, so **the differing field is unknown**. The saved evidence cannot distinguish a size change from a digest change or establish a hardware cause. The [previous RTX validation](results/energy3/B/weights.json) did match the frozen reference. The A100 failure tells us nothing about quantized model accuracy or relative energy use. Reference parity, the 80 timed windows and the reserved evaluation never ran.

The Jobs API reported five scheduling seconds and 53 running seconds. Billing attributed two minutes ($0.083334). The [ledger](results/energy4/B2/run.json) records $1.166676 in posted charges across the experiment. Keeping the entire $2.916690 first-attempt reservation leaves $20.916634 available under the $25 cap. The first attempt still had no billing entry when checked. No further job was submitted.

For a future diagnostic, save the observed and expected records before comparing them. If the combined digest differs, compare the packed values and scale and offset metadata separately for each projection on both devices. Keep the equality check and stop before timing on any mismatch.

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
PY
```
