# A100 screening stopped before the first energy reading

**We cannot say whether INT4 saved energy on the A100.** The [preregistered hardware check](energy4_protocol.md#s0--admission-only) rejected the assignment before either model ran. All 480 reserved ARC questions remain unused. No thresholds were fitted, no answers were scored and no latency or energy comparison was made.

## What the job established

The [private job receipt](results/energy4/s0/run.json) identifies the exact code and image. The only uploaded files were the admission script and two meter modules. The job reported a single NVIDIA A100-SXM4-80GB, driver 595.112.13, CUDA 12.8, PyTorch 2.11.0 and a 400 W enforced limit. CUDA and NVML agreed on the device. GPU partitioning was disabled and the driver reported PCI passthrough. CPU accounting advanced.

The [record](results/energy4/s0/admission.json) shows no clients before initialization. It contains no usable sample under load, so process visibility and exclusive use remain unverified. The first attempt to observe GPU health returned NVML status 3, `Not Supported`. In [the recorder](energy3_meter.py), the initial health sample precedes the first counter call. Both arrays in the interrupted window are empty. **The energy counter itself was never tested.**

The script returned its rejection code 2. Hugging Face marked the job as an error and reported four scheduling seconds and four running seconds. The billing API attributed one minute, **$0.041667** in compute usage, to this job. That measures rental cost. It provides no estimate of electricity consumption.

## Why the check needs revision

We carried over a requirement for two power fields from the RTX 3070. [NVIDIA's field reference](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlFieldValueEnums.html) excludes GA100 from one-second average power (field 185). [NVIDIA identifies GA100 as the chip in A100](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/). The original [meter](energy3_meter.py) requires both fields to succeed. This makes the check incompatible with the documented A100 capabilities. The log lacks the failing function or field ID, so the exact source of this error is unresolved.

The [energy integral](energy_audit.py) uses instantaneous power (field 186). The [second screen](energy4_protocol.md#amendment-for-a-second-a100-assignment) records per-field status and allows a consistently unsupported field 185 on A100. It still requires instantaneous power, endpoint energy, observable clients and all the throughput and agreement checks.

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
print(reasons)
PY
```
