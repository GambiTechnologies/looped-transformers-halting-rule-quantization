# Accuracy and GPU memory on 37 recent math questions

We ran four publicly released base models one at a time on the same 8 GiB RTX 3070. All weights used BF16, a 16-bit floating-point format. We held the prompt and grading rule fixed and gave each model the same 37 chances to answer. Ouro used all four loops on every token. No model used early exit, low-bit weights or a cache of earlier computation.

**Ouro answered 4 of 37 correctly and occupied 3,190 MiB after warmup.** Qwen used 200 MiB more and finished a typical answer about 3.2 times as fast. Falcon-H1 got two more answers right than Ouro and used 1,456 MiB more after warmup. Granite occupied the least memory and scored zero. With so few correct answers, the pilot gives us a useful memory measurement but little evidence for ranking architectures by accuracy.

![Correct answers and GPU process memory after warmup. Granite 0 at 2826 MiB, Ouro 4 at 3190, Qwen 1 at 3390 and Falcon-H1 6 at 4646.](results/residency/performance.svg)

| Base model and raw results | Architecture | Parameters | Correct | Level 1 / 20 | Level 2 / 17 | Invalid / 37 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Granite 3.0 1B A400M](results/residency/granite.json) | Mixture of experts | 1.335B | 0/37 (0%) | 0 | 0 | 10 |
| [Ouro 1.4B](results/residency/ouro.json) | Looped transformer | 1.435B | 4/37 (10.8%) | 2 | 2 | 0 |
| [Qwen2.5 1.5B](results/residency/qwen.json) | Dense transformer | 1.544B | 1/37 (2.7%) | 1 | 0 | 0 |
| [Falcon-H1 1.5B](results/residency/falcon.json) | Attention and state space | 1.555B | 6/37 (16.2%) | 5 | 1 | 6 |

The parameter counts include all stored experts. Reusing Ouro's weights for four loops adds computation without storing four copies. Qwen has about 109 million more parameters than Ouro. At two bytes each that alone corresponds to about 208 MiB, close to their observed 200 MiB gap. We cannot attribute the gap to looping.

## GPU memory during inference

All figures are in MiB. The first two columns show how much memory the process occupied according to `nvidia-smi`. The last three show memory tracked by PyTorch. Its allocator can hold memory in reserve for later requests, even when no tensor is using it.

| Model | Process after warmup | Process after pass 1 and pass 2 | Live after warmup | Peak live during passes | Peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Granite | 2,826 | 2,828 | 2,578 | 2,596 | 2,608 |
| Ouro | 3,190 | 3,196 | 2,768 | 2,782 | 2,976 |
| Qwen | 3,390 | 3,414 | 2,978 | 2,990 | 3,194 |
| Falcon-H1 | 4,646 | 6,184 | 2,998 | 5,403 | 5,964 |

**The warmup snapshot can understate the memory needed during use.** Falcon-H1's process grew by 1,538 MiB by the end of the first pass. Its peak live tensor allocation was about 2,405 MiB above its warmup level. Qwen and Falcon-H1 had similar amounts of live memory after warmup but very different peaks. Process snapshots include CUDA overhead and can miss brief spikes. Neither measure tells us the minimum board size for serving.

## How long did a request take?

The medians below include tokenization and device transfer. The first-token clock ends when the host receives the first token ID. Complete requests include every model call and vocabulary projection, finite-output checks, greedy token selection, text decoding, stopping and synchronization. Loading is separate. Tokens count one pass over 37 questions, including terminators. Tokenizers and output lengths differ.

| Model | Load (s) | First token (ms) | Complete request (ms) | Tokens |
| --- | ---: | ---: | ---: | ---: |
| Granite | 4.48 | 105.0 [104.0, 106.4] | 426.3 [418.6, 520.1] | 175 |
| Ouro | 1.40 | 128.6 [127.9, 129.3] | 514.8 [509.5, 524.2] | 150 |
| Qwen | 2.00 | 40.7 [40.5, 41.0] | 161.8 [160.3, 166.4] | 153 |
| Falcon-H1 | 1.62 | 660.2 [659.4, 660.6] | 2,641.4 [2,637.3, 2,642.4] | 188 |

Falcon-H1 used the PyTorch fallback because the optimized state-space kernels were unavailable. The four models ran sequentially in fresh processes with eager attention and no compilation. Every step recomputed the prefix. These times describe this software stack on short requests, with batch size one. Cached decoding, optimized kernels or longer inputs could change the comparison.

## How much evidence separates the models?

The same questions appear in each row. A gain means the other model got a question right that Ouro missed. A loss means Ouro alone was right in that pair. Each question changes accuracy by 2.7 percentage points.

| Compared with Ouro | Gains | Losses | Difference in percentage points [95% interval] |
| --- | ---: | ---: | ---: |
| Granite | 0 | 4 | −10.8 [−21.6, −2.7] |
| Qwen | 1 | 4 | −8.1 [−18.9, +2.7] |
| Falcon-H1 | 4 | 2 | +5.4 [−8.1, +18.9] |

We averaged two timings per question before taking the median. Brackets in both tables show the central 95% of estimates from 10,000 paired resamples of 37 questions. These are descriptive intervals for this question mix. The repeats add no new questions. Resampling cannot create a Granite win when none occurred, so its interval is especially fragile. The intervals also omit variation across contests as groups, training histories, implementations and machines.

## What the scores measure

We selected the 37 level 1 and 2 questions from eight [dated sources](residency_protocol.md#frozen-inputs) in [MathArena SmallMath](https://matharena.ai/smallmath/). Both the benchmark and the selected contests came after all four model releases. This reduces one route for training leakage. Older variants of a question can still exist. The sample favors easy problems and a few contests. We exclude these items and equivalent questions from future confirmation. Access to Llama 3.2 1B was denied, so it has no result here.

Each model saw three fixed arithmetic examples and had up to 16 tokens to return an integer on the first line. No explanation or tool use was requested. We counted malformed and truncated answers as errors. A model that explains a correct answer on the same line can lose the point. This measures both mathematical accuracy and the ability to follow the requested format. It is a direct-answer adaptation of SmallMath and cannot be compared with leaderboard scores.

The published integer was the scoring key. As a separate check, we solved the questions from the problem text before comparing that list of answers to the key. All 37 agreed. We also decoded each saved token sequence again, checked the stopping point, and recomputed the grades and median times from the two passes. No label or question changed.

## Why we ran twice

We [froze the panel and scoring](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/1e4d4e5c07aaf2fcc82d8340dc6d5ea81b3c7e1b) before inference. We rejected the [entire first run](results/residency/rejected/run.json) because [Granite](results/residency/rejected/granite.json) gave different answers on four questions when we reversed the order. One change flipped a correct answer to incorrect. The other models repeated their outputs. We retained all four records.

We then [required deterministic execution](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/103ff24b2fe5cfa40be55fba4be66fef1d97b811) across all four models and repeated the full comparison once. The [correction](residency_protocol.md#repeatability-correction) can change memory and latency. The tables use only this second run. This verifies repeatability within two passes on one machine. It does not identify the cause of Granite's first failure or establish reproducibility on other hardware.

The rejected attempt took 534 seconds and the deterministic run took 529 seconds. Together they used **17 minutes 43 seconds** of local wall time including file checks and model loading, within the one-GPU-hour limit. All 148 pairs of generated token sequences in the second run matched exactly. No paid computing resources were used.

## What to test next

First find a direct-answer format or task on separate development data that avoids scores near zero across the models. Then freeze it and compare on a larger unused panel from later contests. Measure memory at several fixed prefix lengths and include optimized kernels before drawing conclusions about deployment. These four points provide no evidence about quantization or energy savings.

## Verify the pilot

The [protocol](residency_protocol.md#reproduction) gives the full GPU procedure. Use a fresh command-line process for each model. The runner sets the cuBLAS workspace before importing PyTorch. Calling it from a notebook that has already initialized CUDA could leave a different workspace in effect. The [manifest](data/residency.json) pins model files, tokenizers, question IDs and sources. The [run record](results/residency/run.json) has the hardware, runtime, dates, source revision and file checksums. The [summary](results/residency/summary.json) contains the exact IDs scored correct and unrounded estimates.

To reproduce the summary from saved outputs on CPU, use the [project environment](README.md#reproduction) and point `WORK` at a local directory for the data.

```bash
set -euo pipefail
.venv/bin/python -B residency.py data "$WORK"
.venv/bin/python -B residency.py report "$WORK" | cmp - results/residency/summary.json
```
