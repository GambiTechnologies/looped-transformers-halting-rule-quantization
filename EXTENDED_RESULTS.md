# Do halting rules survive quantization?

**The answer depended on the task.** On addition, both INT4 recipes reused the BF16 thresholds successfully within the time limit. On GSM8K, transferring either rule kept accuracy within one correct answer of that INT4 model at full depth, but exceeded the shared latency limit. Recalibration reduced latency. Only the refitted margin rule met that limit among the two primary INT4 rules, and it lost correct answers.

This is a cache-free, batch-one measurement on Ouro-1.4B and one RTX 3070. Each task contributed 75 fresh calibration problems and 150 held-out problems. The [protocol](extended.md), [manifest](data/extended.json), [freeze](results/extended/attempt-01/freeze.json) and [raw generations](results/extended/attempt-01/test.jsonl) record the design. Changes to prompts and difficulty limit comparisons with the [first pilot](RESULTS.md).

## What changed on GSM8K

Each cell shows **correct out of 150 · milliseconds per request**. Latency is the average of three-run medians across problems. A transfer uses the BF16 threshold unchanged. A refit uses the threshold selected on that variant's calibration data. RTN means rounding to nearest. All-loop uses input-channel second moments from four passes to select INT4 clipping.

| Weights | Full depth | Selected fixed | Native transfer | Native refit | Margin transfer | Margin refit |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 19 · 421 | 20 · 319 | 21 · 270 | Same | 18 · 269 | Same |
| INT4 RTN | 15 · 668 | 5 · 189 | 14 · 475 | 13 · 331 | 16 · 438 | 7 · 257 |
| INT4 all-loop | 19 · 678 | 7 · 189 | 18 · 467 | 21 · 323 | 18 · 458 | 12 · 272 |

* **Quantization loss at four loops** was 2.67 percentage points for RTN (paired 95% interval −2.00 to 7.33) and 0.00 for all-loop (−4.67 to 4.67). The BF16 score was only 12.7%. Strict, short numeric answers and low baseline accuracy limit what these comparisons establish.
* **Transferred decisions changed.** At the first generated token, where the prompt is identical, the native exit depth differed from BF16 on 39 RTN and 35 all-loop problems. The raw margin exit differed on 31 and 34. Later predictions can follow different generated prefixes.
* **Recalibration traded accuracy for time in some arms.** The native threshold moved from 0.1748 to 0.00711 and the raw margin from 1.5 to 0.375 for both INT4 variants. Native refits saved about 144 ms but missed the 301.1 ms limit. Margin refits saved about 182–186 ms and met it. None of these changed policies were within 5% of their transfer latency or selected fixed baseline, so they cannot establish an accuracy gain at matched latency.
* **Calibration failures matter.** On GSM8K the fallback rule was invoked for RTN native, all-loop margin, all-loop fixed and both scaled-margin refits. No tested choice in those groups met both the calibration latency limit and the five-point accuracy tolerance. These are diagnostic results. The RTN margin passed calibration but its test regret exceeded five points. The all-loop native refit passed calibration but missed the test time limit. The calibration-selected fixed depths were three for BF16 and one for both INT4 variants.
* **The budget is common across precisions.** It is the measured BF16 depth-three calibration latency plus 5%. All four transferred primary INT4 policies would fit their more permissive, precision-specific depth-three limits of roughly 484 and 495 ms. The full [selection record](results/extended/attempt-01/selection.json) retains both comparisons.

### Paired changes on GSM8K

Harmful and beneficial counts compare to the same-precision four-loop answers. Divide by 150 for rates. Regret is harmful minus beneficial divided by 150. Refit gain compares the refit to transfer directly. All differences below are percentage points.

| INT4 recipe and rule | Transfer harmful / beneficial | Refit harmful / beneficial | Regret transfer → refit | Refit gain and paired 95% interval |
|---|---:|---:|---:|---:|
| RTN native | 4 / 3 | 6 / 4 | 0.67 → 1.33 | −0.67 [−3.33, 1.33] |
| All-loop native | 2 / 1 | 3 / 5 | 0.67 → −1.33 | +2.00 [−1.33, 5.33] |
| RTN margin | 0 / 1 | 9 / 1 | −0.67 → 5.33 | −6.00 [−10.67, −2.00] |
| All-loop margin | 1 / 0 | 9 / 2 | 0.67 → 4.67 | −4.00 [−8.00, 0.00] |

The all-loop native refit recovered five answers and lost two relative to transfer. Its 14.0% accuracy versus 12.0% under transfer is an exploratory improvement with substantial uncertainty. The scale-normalized margin control also lost accuracy after refitting, dropping from 16 to 5 correct for RTN and 18 to 12 for all-loop. Correcting a uniform logit scale alone did not resolve the trade-off.

## Addition

The 386.7 ms budget admitted all adaptive policies. Every refit selected its transferred threshold, so identical measurements are reused. Fixed depth three was selected at all precisions.

| Weights | Full depth | Selected fixed | Native | Margin | Scaled margin |
|---|---:|---:|---:|---:|---:|
| BF16 | 147 · 478 | 148 · 367 | 146 · 209 | 147 · 313 | 147 · 307 |
| INT4 RTN | 142 · 470 | 142 · 360 | 141 · 240 | 142 · 347 | 142 · 348 |
| INT4 all-loop | 145 · 469 | 145 · 361 | 145 · 228 | 145 · 339 | 145 · 332 |

Full-depth quantization loss was 3.33 points for RTN and 1.33 for all-loop. Raw margin had zero paired correctness flips at all precisions. Only RTN margin and its scale control matched the selected fixed baseline within 5% latency, with the same accuracy. Native stopping had 2 harmful and 1 beneficial exit in BF16, 3 and 2 for RTN, and 3 and 3 for all-loop. Equal aggregate accuracy can hide individual reversals. The all-loop native policy averaged 1.79 loops and was 37% faster than the three-loop comparator while matching its 145 correct answers. This single task remained near ceiling.

## Verification and limits

The supervised run used [9,919 seconds](results/extended/attempt-01/budget.json), about 2.76 of the 10 approved GPU-hours, with no paid compute. All models were resident. Test peak allocation was 3.93 GiB, including shared tensors. Loading took 0.81 s, moment collection 0.96 s, RTN packing 0.92 s, all-loop packing 2.10 s and warmup 9.98 s. No compilation or offload was used. The zero-error parity checks, packed CUDA checks, fixed-prefix diagnostics and [runtime](results/extended/attempt-01/runtime.json) are recorded with the run. Prefix signals and packed weight hashes reproduced the first pilot. [Forced-four overhead](results/extended/attempt-01/overhead.json) was noisy on four debug problems, including some negative differences. End-to-end timings already include controller costs.

There were 11,700 calibration requests and 16,200 test requests. Repeats agreed on generation and are used only to estimate time. Addition completion was 100%. GSM8K completion ranged from 148 to 150 out of 150. Malformed and incomplete outputs counted as wrong. Two corrected test labels made no difference to the number correct in any arm. Excluding all eight disputed questions also left every numerator unchanged, with 142 remaining problems. See the [sensitivity check](results/extended/attempt-01/sensitivity.csv).

The [48-arm summary](results/extended/attempt-01/summary.csv) gives absolute accuracy, completion, per-token mean depth, p50 and p95 request latency, joint outcomes, feasibility against both test budgets and 10,000-draw paired problem intervals. Intervals condition on the calibrated choices, omit calibration uncertainty and have no multiple-comparison adjustment. No result establishes general threshold equivalence, a cached-serving speedup, or improvement at equal cost on GSM8K.

**Practical decision.** Check transferred rules against a common time budget with actual generated answers. The native rule is promising on addition. For GSM8K, none of the primary INT4 choices demonstrated both a reliable accuracy gain and matching latency. A future comparison would need fresh data and more calibration points near the target time.
