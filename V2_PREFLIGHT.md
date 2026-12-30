# V2 feasibility on one RTX 3070

This run checks the implementation and estimates cost. It uses 12 previously exposed ARC debug prompts. The [registered study](v2_protocol.md) reserves 900 SciQ questions for subsequent evaluation. No model saw those prompts in this run. The results below cannot establish whether the label-order effect replicates or whether refitting helps.

## Holdout audit

Starting from 11,679 training rows in [SciQ](data/transfer_sources.json), the screen excluded 159 duplicates, 36 rows with repeated choices and four with order references. Removing the ten prior debug IDs left 11,470 eligible rows. The [frozen manifest](data/v2_panel.json) lists the 900 new IDs and the 400 selected for counterbalancing. All 900 are disjoint from the 1,210 IDs in the V1 SciQ panel. The new sample is independent of the earlier evaluation by question ID. Its exposure during pretraining is unknown.

For the 400 nested questions, moving the four answer texts and four labels independently gives 6,400 presentations. The unrotated presentation already appears in the canonical panel, leaving 6,900 distinct prompts in all. We independently checked all 7,300 key mappings, including the repeated presentations, against the pinned correct-answer text. The local key file and question exports remain separate from the public manifest and from GPU debugging.

## What the checks measure

The [runner](v2_study.py) loads one variant, completes its checks and frees it before loading the next. It calibrates against eight WikiText training windows, with four visits to each shared projection per window. It compares each deployed implementation with released inference **at the same precision**. The projection check compares the packed CUDA kernel to a dense multiplication with the same dequantized weights. Neither check tests whether the four-bit weights preserve accuracy.

Each timed request includes tokenization, transfer to the device, all executed layers, output projection, stopping decisions, choice and unrestricted token selection, decoding and synchronization. We warmed each policy and shuffled three repetitions across 12 prompts and three policies per model and precision. We averaged each prompt's median latency. We used the 1.4B gate thresholds as a placeholder on 2.6B solely to exercise native stopping. The larger model still needs its own calibration.

The timing rows below are for estimating cost. Weight settings ran sequentially in a fixed order. Prompt lengths, GPU clocks and the final policy mix may differ during evaluation. Calibration, loading and conversion are excluded from request latency. State size counts parameters and persistent buffers. Peak allocation also includes working tensors and depends on the inference and verification path.

## Measured results

**All eight configurations completed on the local 8 GiB RTX 3070.** Each variant remained fully resident during timing. INT4 reduced the state by 63.1% on 1.4B and 67.9% on 2.6B. On these short prompts all six packed variants took longer at four loops than their corresponding BF16 reference. These timings do not establish an energy difference or a general speed comparison.

| Model and weights | State MiB | Peak after setup MiB | Setup s | Fixed 3 ms | Fixed 4 ms | Debug gate ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1.4B BF16](results/v2/preflight-01/24-bf16) | 2,736 | 2,752 | 0.8 | 56.9 | 75.9 | 50.1 |
| [1.4B plain INT4](results/v2/preflight-01/24-rtn) | 1,009 | 1,060 | 8.6 | 65.2 | 86.2 | 58.5 |
| [1.4B clipped INT4](results/v2/preflight-01/24-loop) | 1,009 | 1,060 | 7.0 | 65.5 | 86.4 | 66.3 |
| [1.4B GPTQ](results/v2/preflight-01/24-gptq) | 1,009 | 1,064 | 54.0 | 66.1 | 86.8 | 64.9 |
| [2.6B BF16](results/v2/preflight-01/48-bf16) | 5,089 | 5,105 | 4.7 | 111.0 | 146.7 | 110.7 |
| [2.6B plain INT4](results/v2/preflight-01/48-rtn) | 1,634 | 1,721 | 14.7 | 127.9 | 168.3 | 119.2 |
| [2.6B clipped INT4](results/v2/preflight-01/48-loop) | 1,634 | 1,721 | 14.0 | 127.9 | 169.1 | 138.4 |
| [2.6B GPTQ](results/v2/preflight-01/48-gptq) | 1,634 | 1,730 | 106.7 | 127.5 | 168.2 | 139.0 |

Peak after setup is the maximum allocated by PyTorch from weight auditing through timing. It excludes the temporary full-precision model needed for conversion. Peak allocation during setup reached 5,119 MiB. The [service log](results/v2/preflight-01/service.log) records 556.65 seconds of elapsed time (0.155 GPU-hours charged conservatively), 556.30 CPU seconds and 21.2 GiB maximum process RSS. The service recorded 6.5 MiB peak swap. One service ran all eight configurations sequentially. No model parameters were offloaded during timed inference. No paid compute was used.

### Numerical checks and replay

- The maximum absolute logit difference was zero across 858 reference comparisons and 16 additional forced gate exits. The latter checked equality at the loop-two and loop-three cutoffs.
- Every one of 48,384 projection visits checked against a dense reconstruction passed. The largest relative L2 error was 0.00106 against the 0.02 limit. V1 state sizes and both archived packed hashes matched.
- Replaying all 864 timed requests reproduced depth, constrained answer and unrestricted top token. There were 96 model–question pairs, with the same 12 questions repeated across eight settings.
- The [recorded inputs](results/v2/preflight-01/inputs.sha256), [kernel checks](results/v2/preflight-01/kernels.json) and per-setting files support audit. The GPU stage used the hash-pinned local `.cache/arc2/debug.jsonl` export. The [ARC audit](data/arc2_audit.json) records its checksum and answer-token IDs.

Run these checks on CPU in the [pinned environment](README.md#reproduction) from the repository root. The [receipt tests](tests/test_v2_validation.py) use the public traces and timing rows. The original model weights are unnecessary for these checks.

```bash
sha256sum -c results/v2/preflight-01/inputs.sha256
sha256sum -c results/v2/preflight-01/outputs.sha256
.venv/bin/python -m pytest -q tests/test_v2*.py
```

## Estimate for a separate confirmatory run

A planning scenario gives **9.2 GPU-hours** before contingency. The estimate uses the observed trace time per question and the mean of the three policy latencies for each configuration. It assumes as many as seven gate finalists, four fixed depths and an additional transfer policy on INT4 during validation.

| Component | Assumed workload | Estimated GPU-hours |
| --- | --- | ---: |
| Full-depth SciQ traces | 6,900 prompts × 8 | 1.94 |
| ARC fit and validation traces | 2,400 prompts × 8 | 0.67 |
| ARC validation timing | 600 questions × 2 repeats × (2 × 11 + 6 × 12 policies) | 3.25 |
| SciQ timing | 900 questions × 3 repeats × (2 × 4 + 6 × 5 policies) | 2.97 |
| Setup and warmup | Five sessions per configuration | 0.33 |

The estimate can move in either direction. V1 policy reuse may reduce work. Extra verification, different stopping depths and longer prompts can increase it. Median prompt length was 53 tokens on debug, 65 on ARC validation and 48 on canonical SciQ. The preflight occupied about one CPU core during GPU work. A planning allowance of 12 local GPU-hours and 14 CPU core-hours includes headroom for verification and CPU-only analysis. This is a proposal. Final admission depends on a frozen schedule, measured costs and separately approved limits.

No thresholds were selected for 2.6B, no accuracy estimates were made on the holdout, and no V2 paper was released. The main scientific question remains open.
