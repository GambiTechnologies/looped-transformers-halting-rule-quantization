# V2 execution and verification

[Findings](V2_RESULTS.md) · [Measurements](V2_TABLES.md) · [Execution register](V2_REGISTRATION.md) · [Frozen policies](V2_FREEZE.md)

## What ran

One local GeForce RTX 3070 ran both ByteDance Ouro checkpoints with BF16, plain INT4, clipped INT4 and the shared-weight GPTQ adaptation. The [protocol](v2_protocol.md#models-and-calibration) identifies model and tokenizer revisions. The [preflight](V2_PREFLIGHT.md) verified the numerical implementation. The [calibration run](results/v2/fit-01.log) used ARC. The [SciQ collection](results/v2/test-02) used the policies, assignments, code and analysis published at [0aaa009](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/0aaa009d100f02f0e1ea47cc8605360ca74f755d) before collection.

On 30–31 December 2026 the three [service launches](results/v2/launches.json) incurred the following charges. We round each service up to whole seconds. GPU wall time includes setup and teardown. CPU time reports the services’ cgroups.

| Stage | GPU wall seconds | CPU seconds | Disposition |
| --- | ---: | ---: | --- |
| ARC calibration | 11,094 | 11,105 | Verified by replay |
| First SciQ launch | 16 | 10 | Stopped during loading |
| Complete SciQ collection | 15,760 | 15,747 | Verified by replay |
| Total | 26,870 | 26,862 | 7.46 GPU-hours and 7.46 CPU core-hours |

The allocation was 12 GPU-hours and 14 CPU core-hours. The earlier feasibility check used its own allocation. CPU time outside these services, including tests and independent verification, was not metered as a single total. The two scored analyses together consumed about 36 CPU seconds, the two calibration replays about 16, and a separate numerical reconstruction about four. No paid resources were used.

### Two operational interruptions

1. Another Python job occupied over 3 GiB of GPU memory during the [first startup](results/v2/test-01.log). We terminated our process during loading. The directory contained no traces or timings. We retained the [input checksums](results/v2/test-01.inputs.sha256) and charged the attempt. After the other job ended and five consecutive checks showed clear capacity, we manually admitted a new service with the same design and a reduced 32,030-second limit. Every analyzed request came from this fresh service.
2. The outer waiting shell exited with status 143 during collection. The GPU service kept running. A read-only observer held a reference to the unit through the systemd D-Bus interface and recorded the [active](results/v2/test-02.active.txt) and [final properties](results/v2/test-02.finish.txt). Both show the same invocation ID and start time as the original service. The final state was inactive, the result was successful and the main process exited normally with status zero. Monotonic start to inactivity took 15,759.283 seconds. GNU time independently recorded 4 h 22 min 39 s and exit status zero. The [log](results/v2/test-02.log) replaces the local project path with `$PWD` and labels its final lines as translations of the recorded systemd fields. The waiting shell did not produce those lines. No inference restarted, and the frozen scoring code stayed unchanged.

The [GPU monitor](results/v2/test-02.vram.txt) sampled 263 times at roughly one-minute intervals. Columns give UTC time, GPU memory attributed to the service in MiB and memory attributed to other Python jobs or other listed processes using at least 500 MiB each. The last column was zero at every sample. Brief or smaller workloads could go undetected. Other desktop activity and clock variation remain possible on this single machine.

### What elapsed time includes

Across 24 resident sessions, setup took 672.0 seconds including 24.6 seconds of model loading and 578.9 seconds of quantizer calibration and conversion. Warmups took 11.5 seconds, full-depth diagnostics 6,233.1 seconds and the timing loops 8,818.1 seconds. The remaining service time includes verification, reading traces and teardown. The [session records](results/v2/test-02/complete.json) include each setting’s weight hashes and setup checks. We did not time compilation as a separate stage. The runner used eager execution.

The [tables](V2_TABLES.md) report synchronized, individual requests from tokenization through the output projection, halting decisions, letter choice and decoding. They exclude setup, untimed traces, warmups and logging. The four-bit measurements use packed weights, the same BF16 activations and a single resident setting. Different weight settings run in separate sessions. Cross-setting time ratios are descriptive. This experiment measures neither energy nor monetary cost.

## Verification and replay

The key-free collection process had Linux Landlock read restrictions on the SciQ exports. Before scoring we checked the [input hashes](results/v2/test-02.inputs.sha256), successful exit, 56 output file digests, all 55,200 full traces, 24 ordered schedules and all 102,600 timed responses. Every timed response agreed with its trace on depth, constrained choice and unrestricted top token. Only then did the offline scorer join the key and verify the correct answer text for 900 canonical and 6,400 rotated records, including the 400 shared originals.

An independent calculation reproduced accuracy and mean latency for all 38 policies, all 76 paired comparisons, depth matrices, switch IDs, paired bootstrap intervals, exact McNemar values and all 20 sparse bounds. It also reconstructed the label-order interaction and each secondary contrast from the trace files. A second invocation of the scorer reproduced both outputs byte for byte.

With the [pinned environment](README.md#reproduction), run the public audit from the repository root. It needs no GPU, private keys or model weights.

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B v2_holdout.py audit results/v2/test-02
sha256sum results/v2/report.json
```

For a full replay, prepare the [local data and models](v2_protocol.md#reproducing-the-preparation-and-debug-run). The input manifests include local ARC exports. The [freeze checks](V2_FREEZE.md#how-to-verify-the-freeze) reconstruct the calibration. Run the following in the same environment, with the private SciQ source and exports available only to offline scoring.

```bash
sha256sum -c results/v2/test-02.inputs.sha256
.venv/bin/python -B v2_report.py results/v2/test-02 results/v2/report.json
```

The [public report](results/v2/report.json) has SHA-256 `1cbe57043572c74d01b7729dc6f575a1d799f36d7c8f5ba188a99d5127fe9dc5`. The scorer checks identical outputs or creates missing files. Treat a nonzero exit as a failure even if one file exists. The local file `.cache/v2/switches.json` contains per-question correctness changes. Keep it private with the answer key and source text.
