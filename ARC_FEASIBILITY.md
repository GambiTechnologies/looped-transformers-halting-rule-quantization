# ARC feasibility audit

**The original study stopped at its accuracy ceiling.** Both full-depth models had to score between 45% and 90% on the 150 development questions. BF16 scored 142/150 (94.7%). INT4 scored 134/150 (89.3%). The separate requirement that INT4 change its choice on at least 5% of questions between loops two and four passed with 83/150 (55.3%). The [decision](results/arc/dev/decision.json) records `go=false`. This run did not fit a halting rule or evaluate held-out questions.

The [protocol](arc_protocol.md) and [input manifest](data/arc.json) were committed at `747fbd5`. The screen was recorded at `cf87525`. Results below describe feasibility data and cannot establish an effect of recalibration.

## Accuracy by loop

Each entry counts correct choices among the same questions, using the highest-scoring option token after the indicated number of passes. The model always saw the original question and all four options. The answer key was used for scoring only.

| Weights | ARC subset | Questions | 1 loop | 2 loops | 3 loops | 4 loops |
|---|---|---:|---:|---:|---:|---:|
| BF16 | Easy | 100 | 56 | 93 | 97 | 99 |
| BF16 | Challenge | 50 | 25 | 36 | 45 | 43 |
| INT4 | Easy | 100 | 29 | 45 | 91 | 96 |
| INT4 | Challenge | 50 | 14 | 18 | 32 | 38 |

The largest observed precision gap occurred after two loops, with 129 correct in BF16 versus 63 in INT4. By four loops the gap was eight answers. Quantization at four loops lost 11 previously correct answers and recovered three. Within INT4, using two loops instead of four lost 73 and recovered two. These are forced depths. Adaptive thresholds can send different questions to different depths.

## Checks and limits

* The [original prompts](results/arc/dev/dev-traces.jsonl) and [rotated options](results/arc/dev/rotated-traces.jsonl) each yielded 300 traces. After mapping rotated letters back to their original positions, BF16 changed 12 choices and INT4 changed 17. Rotated scores were 142 and 130. Unrestricted greedy outputs on the original prompts were valid option tokens 145 and 148 times, respectively.
* We reconstructed the prompts from the pinned ARC files and checked all 150 keys by original option label and position. BF16 scored 115/122 on training items and 27/28 on validation items. Neither the split comparison nor the rotation check can rule out familiarity with the benchmark during pretraining.
* Both precisions matched reference predictions on the 12 debug problems, with zero maximum absolute logit error. All 2,400 live forced-depth requests matched the stored traces on exit depth, choice and top token. Each request was timed once to estimate depth costs. Individual cost cells are noisy. The [latency logs](results/arc/dev/dev-times.jsonl) are unsuitable for a matched-latency claim.
* All [frozen artifacts](results/arc/dev/freeze.json) refer to one RTX 3070. The [scope accounting](results/arc/dev/budget.json) charged 250.20 seconds of wall time against the GPU cap and 249.71 CPU seconds, including setup. The 3,000 test questions remained reserved at this decision.
