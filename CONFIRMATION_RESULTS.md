# Does recalibrating the gate improve accuracy at similar latency?

**No improvement was observed.** On 400 fresh GSM8K questions, the INT4 model answered 51 correctly with the original BF16 gate threshold and 50 with the recalibrated one. Recalibration fixed one answer and broke two. Mean latency increased by 17.6 ms (2.6%), within the prespecified 5% matching tolerance.

The primary accuracy difference was **−0.25 percentage points** (paired 95% bootstrap interval −1.25 to +0.50, exact two-sided McNemar p = 1.00). The latency difference interval was +14.5 to +20.7 ms. Only three correctness reversals inform the accuracy comparison. The data do not establish equivalence, and the bootstrap has little information about rare reversals.

[Protocol](confirmation.md) · [Frozen choices](results/confirm/attempt-01/freeze.json) · [Calibration](results/confirm/attempt-01/selection.json) · [Generations](results/confirm/attempt-01/test.jsonl) · [All arms](results/confirm/attempt-01/summary.csv) · [Paired comparisons](results/confirm/attempt-01/contrasts.json)

## GSM8K

The same 400 questions were scored for each policy. Latency is the mean of three-run medians per problem, from tokenization to completion. A harmful exit loses a correct full-depth answer at that precision. A beneficial exit fixes a wrong one. Regret in percentage points equals 100 times the difference in those counts divided by 400. Positive regret means fewer correct answers.

| Weights and policy | Correct | Accuracy | ms | Harmful / beneficial | Regret |
|---|---:|---:|---:|---:|---:|
| BF16 full, 4 loops | 59 | 14.75% | 555.8 | 0 / 0 | 0 |
| BF16 selected fixed, 3 loops | 57 | 14.25% | 423.5 | 6 / 4 | 0.50 |
| BF16 native gate | 57 | 14.25% | 361.6 | 7 / 5 | 0.50 |
| BF16 margin | 56 | 14.00% | 422.9 | 3 / 0 | 0.75 |
| INT4 full, 4 loops | 52 | 13.00% | 962.9 | 0 / 0 | 0 |
| INT4 selected fixed, 1 loop¹ | 17 | 4.25% | 266.8 | 42 / 7 | 8.75 |
| INT4 fixed, 3 loops | 49 | 12.25% | 726.6 | 9 / 6 | 0.75 |
| INT4 native transfer | 51 | 12.75% | 667.2 | 6 / 5 | 0.25 |
| INT4 native matched refit | 50 | 12.50% | 684.8 | 6 / 4 | 0.50 |
| INT4 margin transfer and matched refit | 52 | 13.00% | 749.8 | 0 / 0 | 0 |
| INT4 native shared-budget refit¹ | 35 | 8.75% | 435.6 | 25 / 8 | 4.25 |
| INT4 margin shared-budget refit¹ | 33 | 8.25% | 384.0 | 23 / 4 | 4.75 |

¹ Diagnostic fallbacks. No INT4 candidate met both the 447.8 ms shared calibration limit and the five-point accuracy requirement on this task. The limit is 105% of BF16 depth-three calibration time. All three marked policies failed that calibration screen, even though both shared-budget gate and margin refits had test regret below five points. The BF16 threshold is its own refit.

**Quantization and stopping had different costs.** At four loops, switching from BF16 to INT4 lost 17 correct answers and recovered ten. Net quantization loss was 1.75 points (95% interval −0.75 to +4.25). Transferring the native gate then cost another 0.25 points relative to INT4 full depth. The margin rule preserved every INT4 correctness outcome. Both transferred policies took longer than BF16 full depth on this workload.

**The choice of target mattered.** At similar INT4 latency the native threshold moved from 0.19678 to 0.22844. It gained one correct answer in 100 calibration questions. On test, 120 of 400 depth sequences and 17 output strings changed. The margin threshold stayed at 2.375. Under the tighter shared budget the native and margin thresholds fell to 0.00570 and 0.375. Those policies saved 232 and 366 ms versus transfer, respectively, at accuracy costs of 4.00 and 4.75 points. They missed the calibration accuracy screen by four points each.

**Fixed controls.** Fixed depth three was too slow to match native transfer. A frozen assignment of 81 requests to depth two and 319 to depth three scored 45/400 at 680.4 ms. Native transfer gained 1.50 points against it (eight wins and two losses, exact p = 0.109). The matched refit gained 1.25 points (95% interval −0.50 to +3.00). For the margin rule, the assignment rounded to depth three for every request. Transfer gained 0.75 points over that matched single depth (−1.25 to +2.75). These comparisons use measured requests and one prespecified assignment.

## What made INT4 slower?

On 100 identical calibration prefixes using the earlier prompt and threshold, one native next-token decision took 47.56 ms in BF16 and 79.11 ms in INT4. Of the 31.55 ms increase, **26.99 ms came from execution at the same depth**, 4.48 ms from changed depth at INT4 costs and 0.08 ms from the residual including controller overhead and noise. Fourteen prefixes changed exit depth. This [diagnostic](results/confirm/attempt-01/diagnostics.json) holds the input fixed and does not explain later autoregressive divergence. In actual test generation with the new prompt and thresholds, BF16 and INT4 first-token exits differed on 149/400 questions for native transfer and 47/400 for margin transfer.

## Addition replication

The 160 fresh three- and four-digit sums were balanced by length and carry. Both matched refits retained the transferred thresholds. Identical measurements are reused. The shared limit was 389.1 ms. Both precisions selected two loops as the best fixed depth under this constraint.

| Weights and policy | Correct | Accuracy | ms | Harmful / beneficial |
|---|---:|---:|---:|---:|
| BF16 full | 153 | 95.63% | 488.0 | 0 / 0 |
| BF16 selected fixed | 149 | 93.13% | 260.9 | 5 / 1 |
| BF16 native | 152 | 95.00% | 216.3 | 2 / 1 |
| BF16 margin | 153 | 95.63% | 202.4 | 0 / 0 |
| INT4 full | 152 | 95.00% | 482.8 | 0 / 0 |
| INT4 selected fixed | 146 | 91.25% | 257.6 | 6 / 0 |
| INT4 native transfer and matched refit | 148 | 92.50% | 240.8 | 4 / 0 |
| INT4 margin transfer and matched refit | 150 | 93.75% | 222.6 | 2 / 0 |
| INT4 native shared-budget refit | 147 | 91.88% | 228.2 | 5 / 0 |
| INT4 margin shared-budget refit | 150 | 93.75% | 209.9 | 2 / 0 |

Full-depth quantization loss was 0.63 points (−1.88 to +3.75). Native and margin transfer added 2.50 and 1.25 points of regret. The matched randomized controls scored 131 and 127, respectively. They assigned 37 and 62 problems to the weak one-loop model, which scored 96/160 overall. This helps explain their low scores. The stronger two-loop comparator was outside the matching tolerance for both rules.

## Checks and limits

* The [three-example prompt](data/confirm/prompts.json) won the separate training screen with 14/40 versus 7/40 for the prior prompt and 13/40 for the compact prompt. Full BF16 then scored 17/100 on calibration and 59/400 on test. There is no held-out comparison of prompts. Changes in sampling and prompt length limit comparisons with the [extended pilot](EXTENDED_RESULTS.md).
* The [blind checks](data/confirm/adjudication.tsv) led to three corrected test answers. Scoring against the published key left the primary counts at 51 and 50. Excluding all 15 disputed test questions yielded 50 and 49 out of 385. The primary policies each completed 398/400. Unfinished and malformed answers count as failures. Test labels and exclusions played no part in choosing thresholds.
* Both variants matched explicit reference logits exactly on eight debug prompts, within the 0.001 tolerance. All 168 packed projections reproduced the earlier digest. [Setup](results/confirm/attempt-01/runtime.json) took 0.78 s for loading, 1.03 s for moment collection, 2.23 s for packing and 11.05 s for warmup. Both variants stayed resident, with 3.31 GiB peak test allocation. No compilation, offload or KV cache. Synchronized timing includes projections and halting decisions.
* The offline audit reproduced selection from 11,520 calibration requests, checked 21,360 test requests and verified deterministic repeated generations. The [summary](results/confirm/attempt-01/summary.csv) includes rates, regret intervals, p50 and p95, completion and mean loops. The 10,000 paired bootstrap resamples condition on the prompt, calibration and fixed assignments. All comparisons beyond the primary one are secondary without a multiplicity adjustment.
* The [confirmation](results/confirm/attempt-01/budget.json) used 15,970.59 seconds including setup. With the [extended pilot](results/extended/attempt-01/budget.json), that is 25,889.83 seconds or **7.19 of 10 authorized GPU-hours**. The separate initial pilot ran under its original cap. No paid resources were used.

**Recommendation.** Report this as a bounded negative result for recalibration on one checkpoint, with a separate finding about kernel costs. A broad deployment or novelty claim would require stronger evidence. In particular, baseline GSM8K accuracy is low, and the observed cost of packed INT4 depends on the hardware, prompt length and cache policy. Prior work is summarized in the [README](README.md).
