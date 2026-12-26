# Q1.23 extended evaluation

Follow the [pilot protocol](protocol.md) with these predeclared changes. Keep the original data and results read-only and use the same pinned runtime, GPU, weights, WikiText calibration windows, prefix diagnostics, projection cadence, stopping rules, threshold grid, timing repetitions, accuracy tolerance, latency budget definition and paired estimates. Local computation for this extension and follow-ups is capped at 36,000 GPU-seconds, counting supervised process wall time including setup. Use no paid compute.

## Sampling and verification

Reserve two debugging, 75 stopping-calibration and 150 held-out problems per task. Use the original 12 + 23 and abbreviated Natalia demonstrations. For GSM8K, prepend "Give only the integer answer." on a separate line. Use the original pinned JSONL files, excluding training indices 0–6 and test 0–7 and all duplicate normalized questions, ignoring case. Shuffle candidate indices per official split with Python 3.12 Random seeded by q123-expanded-{part}-23123. Take the first eligible 77 training questions and 150 test questions in that order, rejecting prompts over 160 tokens. First two training questions are for debugging. No answer-based filtering or substitution. Check question-only solutions against the official final labels and adjudicate any disagreement independently before inference. The [blinded questions](data/gsm-blind.jsonl) exclude the published solutions.

Generate three- and four-digit additions in near-equal strata by digit length and presence of at least one carry. Use independent seeds per split, exclude the pilot operands in either order and verify each sum by column arithmetic. Keep the eight-token limit and strict integer scoring. Preserve malformed and unfinished outputs as failures. Compare within this run as task and prompt difficulty differ from the pilot.

## Decision and reporting

Select fixed depths and thresholds from calibration only, including real generated trajectories, measured times and BF16-derived 20th, 50th and 80th percentiles of each signal. Freeze before the test. Record failed feasibility criteria even if a diagnostic candidate is used. Report same-precision full-depth paired outcomes, full-depth quantization loss, paired refit gains, end-to-end timings and uncertainty separately per task. Only compare as matched when the average request times are within 5% of the reference. Repetitions do not increase the number of independent problems.

## Adjudication before inference

The [training](data/gsm-train.tsv) and [two](data/gsm-a.tsv) [test](data/gsm-b.tsv) solution files record question-only integer answers and short checks. Ten disagreements are preserved in [adjudication.tsv](data/adjudication.tsv) with ID, published integer, blind integer, scoring integer and reason. For ambiguous wording, use the intended benchmark interpretation where defensible. Two test answers differ from the published labels. For test 1309 correct the sum, and for 1042 round the exact $3.50 to $4 for the integer format. These decisions were recorded before running the checkpoint. Report sensitivity to the unmodified published key and to excluding all eight disputed test questions, preserving the frozen policies. The primary sample includes every selected question.

Use seeds 23223, 23224 and 23225 for addition debugging, calibration and testing. Preserve the supervised attempt ledger under results/extended. The bound for scheduling uses the slowest observed calibration time per token per task and variant, at most eight tokens per request and all distinct scheduled policies. A timeout preserves partial logs.
