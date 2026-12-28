# A100 hardware screening

**The revised meter can read instantaneous power and cumulative energy on the tested A100.** Neither screening job ran a language model. Neither establishes an INT4 energy benefit. The 480 reserved ARC questions remain unused.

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
PY
```
