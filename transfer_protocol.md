# Do the same cutoffs send different questions to deeper loops?

This is an independent **dataset** check of the [ARC finding](ARC2_RESULTS.md) in one released Ouro-1.4B checkpoint. A loop applies the same 24 layers once more. When the model's cumulative stopping probability reaches a cutoff, the program can skip the rest. A new question can change the stopping probability, as can rounding the weights to lower precision.

## What stays fixed

Freeze code, inputs, eligibility, analysis, thresholds and resource rules before any SciQ model evaluation. Use the [original ARC design](results/arc2/fit/design.json) unchanged, including the INT4 rule previously recalibrated **on ARC**. SciQ measures how both fitted rules travel. It cannot estimate the effect of fitting a new rule on SciQ.

| Rule | Model weights | Minimum loop | Loop 2 cutoff | Loop 3 cutoff | Forced exit |
| --- | --- | ---: | ---: | ---: | ---: |
| Source | BF16 | 2 | 0.0008544921875 | 0.0020599365234375 | 4 |
| Transfer | INT4 | 2 | 0.0008544921875 | 0.0020599365234375 | 4 |
| ARC refit | INT4 | 2 | 0.000028014183044433594 | 0.00506591796875 | 4 |

Use the [pinned model and tokenizer](sources.sha256), BF16 activations, batch one, eager attention, no key/value cache, zero-shot ARC template, and no weight training. Quantize 168 shared projections in groups of 128. Keep norms, embedding, output head and learned gate at BF16. The main INT4 recipe selects a clipping range using input second moments from all four passes on the same eight WikiText calibration windows as ARC. The sensitivity check uses plain round-to-nearest (RTN) with the same groups and kernel. This changes the clipping rule only. Require all three [archived packed and resident identities](results/extended/attempt-01/weights.json).

## Input separation

Use [SciQ](https://huggingface.co/datasets/allenai/sciq/blob/2c94ad3e1aafab77146f384e23536f97a4849815/README.md) by Johannes Welbl, Nelson F. Liu and Matt Gardner, under [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/), for noncommercial research. Publish identifiers, checksums, transformations and scores. Keep source text and question-level keys local. SciQ predates Ouro and may overlap pretraining. It provides a different source of four-option science questions with a compatible answer format. Do not claim contamination-free evaluation.

- Verify [source hashes](data/transfer_sources.json) and original split sizes. Remove support passages. Exclude invalid or duplicated options, references to option order, incompatible token boundaries, overlength prompts (224 tokens), duplicate questions and near matches within or across splits and against all six ARC files. The near-match cutoff is 0.90 Jaccard similarity between sets of normalized word trigrams. Do not use historical energy reservations or the unused domain panels.
- Seed 23123. Shuffle options separately from sampling and timing. Retain 10 training questions for correctness and cost checks, 300 separate validation questions for the diagnostic and up to 900 test questions in complete ten-question length blocks. Stop below 750 eligible test questions. No supplementation, performance screen, label-based exclusions or threshold search.
- Check remapped keys against source text. Keep labels out of measurement files. Freeze ID lists and local export hashes before development. Join keys to predictions only after successful collection and validation. These are public data with procedural separation. Labels are source annotations.

## Primary test

For each question compute the indicator of stopping at two loops under BF16 source minus that under INT4 transfer. Report the average difference, paired changes in both directions and a 95% paired percentile interval. Declare replication of a **material reduction** only when the lower bound exceeds 10 percentage points. The threshold is deliberately well below the observed ARC change of 37.83 points. The worst-case nominal half-width for a difference in [−1,1] is 6.54 points at 900 questions and 7.16 at 750. A failure will limit the original finding to ARC.

Score each question by the largest logit among the four single space-prefixed answer letters. Break exact ties in ABCD order. Record the unrestricted vocabulary winner separately. Collect four-depth traces at both precisions. Verify live stopping and choices against replay for every timed request. Include absolute accuracy at every fixed depth, quantization loss at four, same-precision full-depth harms and benefits, accuracy regret, crossed readouts and transitions.

Time INT4 transfer, ARC refit and fixed depths three and four with warmups and three interleaved repeats. Randomize order by block and reverse arm order on alternate questions. Time synchronized tokenization through scoring and decoding, including projections, the gate and stopping. Keep models resident. Exclude setup, traces and validation from latency and charge them to the budget. Use the mean of per-question medians, with paired block intervals for ratios. Compare ARC refit to transfer only at matched time if the entire ratio interval is in [0.95,1.05]. Require the paired accuracy interval strictly within ±2 percentage points for a bounded similarity statement and the [ARC sparse-event safeguard](arc2_protocol.md) below 20 correctness changes. A small point estimate alone is inconclusive.

## Diagnostic on validation only

For each question, independently rotate answer texts and the four displayed labels through four cyclic orders each. Every text appears with every label in every slot. Score by letter, then map back to the displayed slot and content. Report unrestricted first-token validity too. The nonstandard label orders may themselves affect performance.

Separately omit all options and letters. For each candidate, append a leading space and the answer text, then score every target token conditional on the question and earlier target tokens. Rank by mean token log probability, with summed log probability as sensitivity. Break ties in the original shuffled candidate order. This changes the input as well as the scoring, so it tests dependence on the evaluation format. It does not isolate an internal error mechanism.

For each INT4 recipe, compute four contrasts at two loops minus four loops. Use BF16 minus INT4 for lettered accuracy and letterless accuracy, and INT4 minus BF16 for B selection and second-slot selection. Average the 16 lettered presentations **within question**. Use one-sided lower percentile bounds at 0.05/8 for the eight positive directional contrasts as a family. Report each regardless of sign. A positive B contrast alone does not prove no slot effect. Treat the summed-score comparison and individual depths as descriptive. A format-specific pattern limits interpretation to that interface. RTN is a sensitivity check, not independent confirmation across quantizer families.

## Exploratory decomposition and historical audit

Replay the frozen ARC selection, counterbalancing, timings and test scores, and check the earlier BF16 panel separately. Use the same INT4 predictions for each of three depth assignments (BF16 source, transferred and ARC refit). Within each ARC difficulty stratum, compute three correct counts for each assignment.

1. Count actual predictions at the selected depth.
2. Compute expected hits if depths were assigned randomly with the same frequencies. Multiply each fixed-depth accuracy by the number assigned there and sum.
3. Compute expected hits with a random mix of the two adjacent depths bracketing the mean, preserving that mean.

Take differences between assignments. Change in (3) measures the mean-depth contribution under this reference. Change in (2) minus change in (3) measures the additional contribution of the histogram shape. The remaining change in (1) measures association with specific questions. These depend on the reference distribution. They support neither causal nor latency claims. Repeat within ten-question length blocks as a sensitivity check. Use a single stratum on SciQ. Audit gate distributions, ties, switches and error rates. Keep all selections fixed.

Use 10,000 seeded paired bootstrap draws for each analysis. Resample questions within strata for accuracy and allocation, keeping all views together. Resample entire timing blocks within strata for time. Intervals condition on one model, these fitted cutoffs and these evaluation conditions. No unplanned analyses count as confirmatory.

## Resources and stop conditions

One local RTX 3070. Maximum 9,000 GPU-wall seconds and 14,400 CPU core-seconds, including failed attempts. No purchases. Before the main work, check free memory, packed hashes, CUDA kernels, real projection activations, reference logits and greedy tokens, layer execution and multi-token readouts. Require at most 0.001 maximum absolute logit error at matching projection shapes and relative L2 below 0.02 or exact zero in projection checks. Warm up before measuring. Forecast each remaining request type using the larger of 1.3 times measured cost and 220 ms wall or 120 ms CPU. Budget 300 seconds setup per remaining stage. Preserve partial receipts and stop on changed inputs, coverage or parity failures, nonfinite outputs, live discrepancies, or insufficient budget. No automatic retry. A negative scientific result never vetoes reporting.
