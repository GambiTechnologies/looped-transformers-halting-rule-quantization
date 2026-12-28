# Can we measure quantization on an isolated cloud GPU?

This prospective extension starts with one Hugging Face Jobs A100. The [RTX 3070 study](ENERGY3_RESULTS.md) found that frequent energy queries changed the counter. Endpoint queries agreed with integrated power, but two throughput checks failed. That result stands. Here we first test whether the cloud environment can support a defensible comparison. **Stop at the first failed stage.** Save the rejection and its cost. No automatic retries, substitute metrics or opening answer keys on failure.

## Spending and data boundaries

The total ceiling is **$25**. Recheck [rates and billing](https://huggingface.co/docs/hub/jobs-pricing) before admission. Starting and Running minutes, setup, downloads, conditioning, failures and shutdown count. At the quoted $2.50 per hour the A100 core allows 545 minutes (about $22.71). Reserve 15 for screening, 35 for the polling crossover, 70 for 1.4B validation, 2 × 65 for its two evaluation sessions, 60 for 2.6B calibration and parity, 75 for validation and 2 × 80 for evaluation. These are ceilings, not measured runtimes.

Use one job at a time, a provider timeout inside each envelope and an independent elapsed-time cancellation check. Reconcile each job before the next reservation, rounding up at the live per-minute rate. Stop on uncertain status or insufficient funds. No added storage except the [temporary B3 mount](#private-calibration-mount). No ports or billing changes. A new assignment requires fresh identity and health checks. Prioritize complete 1.4B sessions. Defer larger models if validation or complete sessions cannot fit. After the core, only measured savings can admit a full 250-minute L4 1.4B replication ($3.34 rounded up). Next priority is 25 minutes of A100 Huginn feasibility. No A10G run.

## S0 · Admission only

Use the private user namespace. Send only [the screening program](energy4_admission.py) and the two existing [NVML](energy_meter.py) [adapters](energy3_meter.py). Supply no tokens, other secrets, model weights, evaluation data or answer keys. Reject an unexpected Hub token variable without logging it. Use the Linux x86-64 PyTorch 2.11.0 CUDA 12.8 cuDNN 9 runtime image pinned to `pytorch/pytorch@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be`. Do not rely on user systemd in a container.

1. Check one full 80 GB A100 with matching CUDA and NVIDIA Management Library (NVML) identity, Multi-Instance GPU (MIG) disabled, direct device passthrough, visible process accounting and advancing container CPU usage. Require no prior GPU clients and positive identification of our own CUDA process under load. A missing or mismatched process ID means visibility is unresolved.
2. Warm up and synchronize a small synthetic matrix workload. Collect two short windows with endpoint energy reads and 5 Hz power samples. Record cumulative millijoules, power fields 186 and 185, timestamps, temperatures, clocks, limits and client lists. Require usable advancing readings, stable power limits, temperature at most 80 °C and no thermal slowdown. Retain partial observations on failure.
3. Reconstruct the decision offline. A technical pass is necessary. Independently check board assignment and isolation as well. An isolated VM or an empty client list alone cannot establish exclusive board use. These windows establish capabilities only. They cannot verify physical energy accuracy or a quantization effect.

### Amendment for a second A100 assignment

The first screen stopped before its initial sample. Preserve [that rejection](results/energy4/s0/admission.json) and its $0.041667 charge. The approved amendment allows **one** new private screen within the original $25, on the same image, with the same time limits and no automatic retry. Save a separate receipt in `results/energy4/s0b/`. Check the combined charge before any later reservation.

[NVIDIA excludes GA100](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlFieldValueEnums.html) from the one-second average power reading. The only change in eligibility concerns that auxiliary measurement. The [energy calculation](energy_audit.py) continues to integrate instantaneous power. Never substitute one reading for another.

* Schema 2 records the power query status and both field IDs and statuses in order, instantaneous (186) then average (185). Require query success and a valid instantaneous reading every time.
* On a verified A100, accept field 185 returning `NVML_ERROR_NOT_SUPPORTED` (3) only when it does so consistently. In that case its power, field type, timestamp and latency must be null. Otherwise require the original two valid fields. Reject every other error, missing status or change in availability.
* Retain both synchronized four-second workloads with 5 Hz monitoring and two endpoint-only energy reads per window. Keep every client, identity, health, time, accounting and CPU replay check. Missing or mismatched process IDs still disqualify the assignment. Keep partial diagnostics on failure. Neither an absent auxiliary field nor a successful admission establishes energy accuracy.

This amendment applies prospectively. The [original protocol and code](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/3d4ae0c8db9633a868dc6f722f6dc21267433dd7) remain the reference for the first screen. The polling and inference gates below are unchanged.

### Reproducing admission

The following command incurs charges. Use only with a fresh budget, reviewed clean sources and a private Jobs namespace. Verify the account, live price and image digest first. The archive contains exactly three files. The container prints a compressed receipt in bounded lines to its private log. Exit 2 signals rejection. Inspect the receipt even when the job fails.

```bash
set -euo pipefail
image=pytorch/pytorch@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be
payload=$(tar --owner=0 --group=0 --numeric-owner --mtime=@0 -czf - \
  energy_meter.py energy3_meter.py energy4_admission.py | base64 -w0)
.venv/bin/hf jobs run --detach --flavor a100-large --timeout 10m "$image" \
  bash -c 'set -euo pipefail
    test -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}${HUGGINGFACE_HUB_TOKEN:-}"
    echo "$1" | base64 -d | tar -xzf -
    python -B -u energy4_admission.py | gzip -n | base64 | sed "s/^/S0 /"' s0 "$payload"
```

Record the job identifier privately and inspect status until terminal. Cancel at 12 minutes elapsed including startup, leaving three minutes for settlement. Recover only the `S0 ` line payloads in order, remove the prefix, base64-decode, decompress and parse as JSON. Check the recorded decision against `assess(record)` on CPU. Missing receipts, errors, ambiguous charges or any failed check stop admission. Do not resubmit.

## Phase A on the cloud

Require the [second screening receipt](results/energy4/s0b/admission.json), the billing record and an independent check of isolation before submission. A new Job repeats the entire schema 2 screen in its own process. Require the same CPU, process, passthrough, CUDA and NVML checks on the new assignment. A different physical A100 is acceptable across jobs. Within the job the board and power limit must remain fixed.

Use the original [Phase A schedule](energy3_plan.py) and [polling modes](energy3_protocol.md#phase-a-polling-experiment). Run 32 synchronized windows of 30.1 seconds, with 45 seconds of conditioning before each four-window group. The loaded workload multiplies 4096-square BF16 matrices, synchronizing every eight products. Use seed 23123. Keep idle and loaded results separate. Emit each window after its final observation. Stop on a failed screen or observed health, client, field or counter integrity failure. Apply the full cadence, timing and sequence audit offline before proceeding. A difference between power and counter energy is an outcome in this phase.

The following private command incurs charges. Reserve 35 minutes, set a 30-minute provider timeout and cancel independently at 33 minutes including startup. Allow at most 30 minutes in the unbilled scheduling queue. Log and reconcile the job separately. No automatic retry.

```bash
set -euo pipefail
image=pytorch/pytorch@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be
payload=$(tar --owner=0 --group=0 --numeric-owner --mtime=@0 -czf - \
  energy_meter.py energy3_meter.py energy4_admission.py energy3_plan.py energy4_polling.py | base64 -w0)
.venv/bin/hf jobs run --detach --flavor a100-large --timeout 30m "$image" \
  bash -c 'set -euo pipefail
    test -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}${HUGGINGFACE_HUB_TOKEN:-}"
    echo "$1" | base64 -d | tar -xzf -
    python -B -u energy4_polling.py' phase-a "$payload"
```

The [runner](energy4_polling.py) emits numbered gzip packets in the private log. Download the lines in order. Run `decode(lines)` and `replay(events)` in the pinned local environment. Reject an incomplete or corrupt stream. Use the original [audit](energy3_audit.py) for the window sequence, counter boundaries, cadence and [integration](energy_audit.py). Require the CPU usage counter to advance. Archive the screen, raw events, charges and reconstructed decision. Admission alone cannot justify an inference comparison.

## Phase B on the cloud

The [validation runner](energy4_inference.py) requires a successful [Phase A replay](energy4_polling.py). The [packager](energy4_bundle.py) checks that replay, reads the verified local ARC debug panel and strips all labels. The job receives twelve prompts, four token IDs, the [five frozen policies](results/arc2/fit/design.json), eight training-window references, the expected packed digest, source hashes and allowlisted Python files. No model weights, keys or evaluation prompts are sent from the workstation. The job downloads the public [Ouro-1.4B checkpoint](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) and [training parquet](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). Hash verification precedes any model code execution.

Repeat the admission screen. Use [the historical loader](arc_study.py) to require both models on CUDA, identical packed weights and reference parity on this board. Require matching greedy tokens, maximum absolute logit difference ≤0.001, the correct number of layer calls, kernel checks and [real activation checks](arc2_checks.py) on all 168 packed projections. Stop on mismatch. Keep the historical order for parity and sorted IDs for measurement. Check predictions and depth against the new four-loop traces.

Use [the blocked schedule](energy4_validation.py) with seed 23123. Each policy occupies four distinct positions across four blocks. Within policy, each mode occupies each position once and precedes each other mode once. The two off windows use endpoint checks only. Pool their counts, time and counter joules within each block. Compare both monitored throughputs against the pooled rate. Report both individual sensitivities and off2/off1 minus one. Use the original B/A and H/F ratio checks. Keep the 600 alternating conditioning requests, 120 same-policy lead requests per quartet and the existing idle, temperature and time limits. Finish every 12-request cycle. Never replace a short or otherwise invalid window.

A planning calculation at 120 ms per request allows 2,640 seconds for measurement, up to 115.2 extra seconds for finishing cycles, 360 seconds for leads and conditioning, 150.2 seconds for idle and rest and 420 seconds for setup and other overhead. That totals 3,685.4 seconds inside a 65-minute provider timeout. Actual time varies. Reserve 70 minutes, cancel independently by minute 68 including startup, allow at most 30 minutes in the unbilled queue and reconcile charges before another job.

### One corrected submission

The [first command](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/blob/5a0e2337ed1b2cd7114f2e8837ce40e4dee4e567/energy4_protocol.md#phase-b-on-the-cloud) failed during installation. Keep [its receipt](results/energy4/B/run.json) unchanged. The approved correction allows one new job (B2) inside the original ceiling. Compare the billing period with all completed jobs, reconcile the reported minutes and cost with the itemized entries, and keep the full B reservation against the ceiling if its terminal error still has no posted item. Never count an absent charge as a saving.

Use [pip's target directory](https://pip.pypa.io/en/stable/cli/pip_install/#cmdoption-t) inside the private working directory. Load Linux wheels at the [locked versions](uv.lock) while keeping PyTorch from the image. Run the import check first on CPU locally against the identical extracted archive, then inside the job before screening. Keep the original archive digest, image, panels, policies, thresholds, timers and measurement criteria. Archive the new outcome separately, including failures. No further retry.

The following command incurs charges. It requires a private namespace and a separate budget and cancellation supervisor. Use the same immutable image as Phase A.

```bash
set -euo pipefail
image=pytorch/pytorch@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be
payload=$(.venv/bin/python -B -c 'import base64, energy4_bundle as b; print(base64.b64encode(b.archive()).decode())')
.venv/bin/hf jobs run --detach --flavor a100-large --timeout 65m "$image" \
  bash -c 'set -euo pipefail
    test -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}${HUGGINGFACE_HUB_TOKEN:-}"
    mkdir -m700 validation
    cd validation
    echo "$1" | base64 -d | tar -xzf -
    export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
    python -m pip --isolated install --target "$PWD/deps" --only-binary=:all: \
      --no-input --no-cache-dir --disable-pip-version-check -q \
      transformers==4.54.1 numpy==2.3.5 pyarrow==21.0.0 huggingface-hub==0.36.2 \
      tokenizers==0.21.4 safetensors==0.8.0 certifi==2026.11.20 charset-normalizer==3.5.3 \
      filelock==4.7.0 fsspec==2026.9.0 hf-xet==1.8.2 idna==3.22 packaging==26.4 \
      pyyaml==6.0.5 regex==2026.12.25 requests==2.34.2 tqdm==4.70.2 \
      typing-extensions==4.16.0 urllib3==2.8.1
    export PYTHONPATH="$PWD/deps${PYTHONPATH:+:$PYTHONPATH}"
    python -B - <<"PY"
from importlib import import_module
from pathlib import Path

for name, version in {
    "transformers": "4.54.1", "numpy": "2.3.5", "pyarrow": "21.0.0",
    "huggingface_hub": "0.36.2", "tokenizers": "0.21.4", "safetensors": "0.8.0",
}.items():
    module = import_module(name)
    if module.__version__ != version or not Path(module.__file__).resolve().is_relative_to(Path.cwd() / "deps"):
        raise RuntimeError(f"Unexpected dependency {name}")
import torch
import energy4_inference, arc2_checks, arc_study
if torch.__version__ != "2.11.0+cu128" or torch.version.cuda != "12.8" or torch.cuda.is_initialized():
    raise RuntimeError("Unexpected PyTorch build or premature CUDA initialization")
print("CPU imports verified")
PY
    python -B -u energy4_inference.py' phase-b2 "$payload"
```

Require 86 complete events, including a new assignment screen, setup, 83 windows and a closing identity and CPU record. Reconstruct the result with `energy4_inference.replay(events, energy4_bundle.inputs())`. A rejected or incomplete run never authorizes evaluation.

## Targeted packing diagnostic

The [B2 rejection](ENERGY4_RESULTS.md#phase-b2-stopped-at-weight-verification) did not identify the mismatched field. This approved follow-up stops at packing, even on a match. Its only model inputs are the same eight public training windows used for weight calibration. No ARC prompts, labels or evaluation data enter the archive. No prediction timing or energy comparison is permitted here.

1. Reproduce the [confirmation audit](results/confirm/attempt-01/weights.json) and [four recurrence totals per projection](results/confirm/attempt-01/loop_masses.json) on the RTX 3070. Require exact equality before submitting a cloud job. Use the same checkpoint, tokenizer, 24 layers, four loops, eager cache-free BF16 calibration and group-128 INT4 packing. SHA-256 covers each public source file and the token sequences.
2. Reserve 15 minutes for one private A100 job with the B2 image, isolated install, a 12-minute timeout and independent cancellation by minute 14 including startup. Allow 30 minutes of unbilled queue time. Verify the rate, reconcile the previous jobs and count the unposted B reservation in full. At $0.041667 per minute the diagnostic reserves $0.625005. No automatic retry.
3. Repeat the assignment screen. Save the expected and observed records and the separate fingerprints for each BF16 source matrix, FP32 calibration vector, packed tensor, BF16 scale and BF16 offset before applying the same equality check. Keep all 168 projections. Return each distinct calibration vector once as little-endian FP32 bytes from the public training data. Record the closing identity and CPU usage. A mismatch still exits with an error.
4. Compare the two inventories only after checking the screen, identity, source files, token sequences, dimensions, coverage and vector hashes. If the models differ, hold the RTX weights and quantizer fixed and replace only the calibration vectors with the A100 values. Check the reconstructed codes and metadata against the actual packed tensors. Report the number of altered values by projection, distinguish the local substitution from direct device observations, and check whether it gives the complete A100 audit. This cannot identify a particular numerical kernel as the cause.

Run `OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B energy4_diagnostic.py local` for the RTX calibration. The following private command incurs charges and requires an independent supervisor. Keep the earlier B2 command and receipts unchanged.

```bash
set -euo pipefail
image=pytorch/pytorch@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be
payload=$(.venv/bin/python -B -c 'import base64, energy4_diagnostic as b; print(base64.b64encode(b.archive()).decode())')
.venv/bin/hf jobs run --detach --flavor a100-large --timeout 12m "$image" \
  bash -c 'set -euo pipefail
    test -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}${HUGGINGFACE_HUB_TOKEN:-}"
    mkdir -m700 validation
    cd validation
    echo "$1" | base64 -d | tar -xzf -
    export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
    python -m pip --isolated install --target "$PWD/deps" --only-binary=:all: \
      --no-input --no-cache-dir --disable-pip-version-check -q \
      transformers==4.54.1 numpy==2.3.5 pyarrow==21.0.0 huggingface-hub==0.36.2 \
      tokenizers==0.21.4 safetensors==0.8.0 certifi==2026.11.20 charset-normalizer==3.5.3 \
      filelock==4.7.0 fsspec==2026.9.0 hf-xet==1.8.2 idna==3.22 packaging==26.4 \
      pyyaml==6.0.5 regex==2026.12.25 requests==2.34.2 tqdm==4.70.2 \
      typing-extensions==4.16.0 urllib3==2.8.1
    export PYTHONPATH="$PWD/deps${PYTHONPATH:+:$PYTHONPATH}"
    python -B - <<"PY"
from importlib import import_module
from pathlib import Path

for name, version in {
    "transformers": "4.54.1", "numpy": "2.3.5", "pyarrow": "21.0.0",
    "huggingface_hub": "0.36.2", "tokenizers": "0.21.4", "safetensors": "0.8.0",
}.items():
    module = import_module(name)
    if module.__version__ != version or not Path(module.__file__).resolve().is_relative_to(Path.cwd() / "deps"):
        raise RuntimeError(f"Unexpected dependency {name}")
import torch
import energy4_diagnostic
if torch.__version__ != "2.11.0+cu128" or torch.version.cuda != "12.8" or torch.cuda.is_initialized():
    raise RuntimeError("Unexpected PyTorch build or premature CUDA initialization")
print("CPU imports verified")
PY
    python -B -u energy4_diagnostic.py remote' packing-diagnostic "$payload"
```

## Phase B3 with frozen RTX calibration

After the [packing diagnostic](ENERGY4_RESULTS.md#packing-diagnostic), reverse the substitution. Use the historical RTX 3070 statistics on one A100. Verify **the original** packed digest and byte counts before any parity or timing requests. This tests a model calibrated once and then deployed. Keep the prior failures and their costs.

* Recreate the original eight-window calibration with `energy4_diagnostic.prepare()` under inference mode on the RTX 3070. Require the complete audit, all recurrence totals and every projection fingerprint to match [the archived record](results/energy4/packing/rtx.json). Concatenate the 96 distinct FP32 vectors as little-endian bytes in ascending SHA-256 order. The [frozen file](results/energy4/B3/rtx.bin) covers 168 projections because several share inputs.
* [The packager](energy4_transfer.py) verifies the original B2 archive before adapting the private copy. Both the model packer and the independent activation check load the frozen vectors. Check the actual tokens, each BF16 source projection, every vector and the mapping from names to digests in each path. Write the observed weight record before applying the unchanged equality check. Require both calibration receipts before timing. No model weights, answer keys or evaluation questions go into the job. The only prompts are the 12 label-free debug problems.
* Preflight the [launch script](energy4_transfer.sh), dependency imports and packing on the RTX 3070. Use the same image and isolated dependencies as B2 for one private A100 job. Send the compressed code and fingerprints through the Jobs API. Use the private mount below for the file. Require fresh hardware admission, the full B2 reference, kernel and activation checks and exactly the original 80-window validation. Keep the same monitoring criteria, order, thresholds, warmup, time limits and stop rules. The initial setup failure retains its full reservation if still unposted.
* Reserve 70 minutes ($2.916690 at the checked rate), set a 65-minute provider timeout and independently cancel by 68 minutes including startup. Allow at most 30 minutes of unbilled queueing. Do not resubmit a failed job. Reconcile billing and replay the complete evidence offline before considering any masked evaluation.

### Lossless delivery of the statistics

Hugging Face [rejected the direct request](results/energy4/B3/rejected-request.json) with HTTP 413 before creating a job. For the same one-job reservation, transmit a compressed difference against the [archived A100 calibration](results/energy4/packing/a100.log.json.gz). Interpret each FP32 value as its 32-bit pattern. Subtract those unsigned integers modulo 2³², group the bytes by position and compress with LZMA. No rounding or truncation occurs.

The job recalculates the A100 calibration solely to unpack the file. Require the exact earlier A100 vector hash before adding the differences back. Check the complete RTX file digest and each vector against the independent RTX inventory before packing. The activation check uses the restored RTX file too. A different A100 calibration stops setup. The A100 statistics never replace the frozen values in either check.

### Private calibration mount

The [compressed difference](results/energy4/B3/rejected-delta.json) also exceeded the request size limit. Both attempts stopped before creating a job. Their [historical code](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/05a87aa57284227821c362716f8b3b14e803b74c) remains available for audit. The approved replacement uses one temporary private [Hugging Face bucket](https://huggingface.co/docs/hub/storage-buckets) and one [read-only volume](https://huggingface.co/docs/huggingface_hub/guides/jobs#mount-a-volume). It needs no new A100 calibration. Keep the same one-job reservation, time limits, assignment screen, packing, reference and energy checks.

1. Run `energy4_transfer.command()` in the locked project environment. Serialize its list as JSON for the submission client. Check the archive digest against the [local rehearsal](results/energy4/B3m/preflight.json). Only the host submission client uses `huggingface_hub==2.8.0`. The model process retains version 0.36.2.
2. Verify the [included storage allowance](https://huggingface.co/docs/hub/storage-limits) against total account usage and the additional 1,130,496 bytes. Create a new private bucket with a random name in the job owner's namespace. Check ownership, privacy, anonymous denial and emptiness. Upload only [rtx.bin](results/energy4/B3/rtx.bin), list the single object, download and compare it byte for byte. No credentials, answer keys or model files travel in the command or bucket.
3. Recheck billing and the rate. The following excerpt **incurs charges** and assumes the independent cancellation supervisor is active. It uses the verified command, bucket ID and owner. Inspect the actual job for the same limits, mount, empty secrets and environment, disabled SSH and no exposed ports. Stop on any mismatch.

```python
from huggingface_hub import HfApi, Volume

mount = Volume(type="bucket", source=bucket_id, mount_path="/mnt/calibration", read_only=True)
job = HfApi().run_job(
    image="pytorch/pytorch@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be",
    namespace=owner,
    command=verified_command,
    volumes=[mount],
    flavor="a100-large",
    timeout="65m",
    scheduling_timeout="30m",
    attempts=1,
)
```

4. The [launcher](energy4_transfer.sh) verifies the file before model download. Both reads in the [model setup](energy4_transfer.py) independently reject a symlink, wrong length, wrong digest or changed vector mapping. Recheck the original weight record. No live calibration fallback is allowed.
5. Remove only this new bucket on exit, including failure. Check the object list before deletion and verify absence afterwards. Reconcile any billed minutes and retain the full hold on missing charges.

Reconstruct the private log with `energy4_polling.decode(lines, count=86)`. Use `energy4_transfer.replay(events)` to check the two calibration receipts, pre- and post-gate audits, and the same inference and energy criteria as before.

## Conditional follow-up

The following stages require passing receipts. Freeze the stage-specific implementation, environment, predictions used for runtime estimates and analysis settings before the corresponding evaluation. Keep old study artifacts immutable.

* **Polling.** Repeat [Phase A](energy3_protocol.md) with four balanced blocks of idle and synthetic load under the original four polling modes. Require completeness and integrity. Document both replication and failure to replicate the counter discrepancy.
* **Inference validation.** For each Ouro checkpoint keep BF16 and packed group-128 INT4 resident, with BF16 activations, embeddings, normalizations, gate and output head. Preserve the [ARC inference boundary](energy2_protocol.md), one prompt, no cache, eager computation, one constrained answer. Check reference parity, quantization coverage and replay before timing. Freeze separate weight calibration, stopping calibration and debug sets. For 2.6B resolve the [model card](https://huggingface.co/ByteDance/Ouro-2.6B#model-details) and [configuration](https://huggingface.co/ByteDance/Ouro-2.6B/blob/main/config.json) layer discrepancy against pinned tensors before packing.
* **Five policies.** Compare BF16 and INT4 at four loops, BF16 native halting, INT4 with the same model's BF16 thresholds, and INT4 with thresholds refitted at deployed precision. No weight retraining. Validate each in four randomized blocks with two independent counter-only windows, 5 Hz and 10 Hz. This means 80 windows per model, at least 33 seconds each. Balance order, synchronize and include tokenization, projections, halting, logging in memory and decoding. Separate setup and warmup.
* **Measurement gates.** Apply the [existing checks](energy3_protocol.md#phase-b-validation-under-inference), with pooled counter-only throughput as baseline. Report the separate off/off difference and both individual sensitivities. Require ≤5% disagreement per monitored window, <2% change in joules/request across frequencies, <3% absolute throughput change per monitored arm and frequency, and all existing ratio stability and health checks. Rejection ends measurement. Never select a favorable frequency after the fact.
* **Masked evaluation.** Preserve the [480 reserved questions](data/energy2.json), with two disjoint sessions each containing 120 short and 120 long prompts. Use four paired blocks per band per session, 40 windows per session. Fix equal whole-panel passes across policies from disjoint pilot timings with 30% forecast headroom, at least 33 seconds per window. Never truncate. Freeze both sessions and all admitted comparisons before joining keys locally. Count each question once per policy for accuracy.
* **Inference.** Primary outcome is short-prompt 1.4B fixed-four INT4/BF16 gross GPU joules per request from integrated 5 Hz instantaneous power. Use the [paired order- and session-aware interval and sensitivity checks](energy2_protocol.md#inference-after-successful-collection), including counter-only sensitivity. Require the full 98.75% interval below one and consistent direction for a saving. Report longer prompts, scaling and stopping contrasts as exploratory. Show absolute accuracy, fixed-four quantization loss, harmful and beneficial exits, their difference (within-precision regret), paired question uncertainty, latency, memory and joules per correct answer charging all errors. Leave the latter undefined at zero successes. Repeated windows add no new questions.

Keep results device-specific. GPU telemetry excludes host, cooling and electricity conversion losses. Rental price depends on time and instance type. No claim about wall energy, general autoregressive generation or a matched-energy recovery. [Huginn](https://huggingface.co/tomg-group-umd/huginn-0125) would use only seeded BF16 fixed recurrence for feasibility. Its width of 5,280 does not divide evenly into the existing groups of 128.
