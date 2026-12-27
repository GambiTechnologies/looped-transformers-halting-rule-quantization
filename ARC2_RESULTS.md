# Same thresholds, different stopping depths

**Recalibrating the stopping rule bought two additional correct answers on 3,000 held-out science questions.** At comparable response time, the estimated accuracy difference was +0.07 percentage points (95% interval −0.27 to +0.43). This rules out the prespecified two-point gain for this fitted pair under the study assumptions. It also bounds losses of that size.

The more striking observation was what happened **without** recalibration. On the same questions, the BF16 gate stopped after two loops 1,162 times. With the same numeric cutoffs and INT4 weights, it stopped there just 27 times. This matters because the quantized model frequently chose B regardless of the correct answer at two loops. Many of those errors disappeared with more loops.

[Protocol](arc2_protocol.md) · [Selection and admission](results/arc2/fit/decision.json) · [Test estimates](results/arc2/test_summary.json) · [Reproduction](README.md#arc-successor)

## Held-out comparison

BF16 stores weights using 16-bit floating-point values. Our INT4 model packs the seven linear projections of every transformer layer into 4-bit weights, keeping the embeddings, output head, gate and normalization in BF16. Neither model was retrained.

Ouro-1.4B repeats the same 24 layers up to four times before predicting a token. On each question we scored the four answer letters. **Transfer** applies the two BF16 gate cutoffs unchanged to the quantized model. **Refit** adjusts just these cutoffs using calibration data from that same quantized model. Both use identical INT4 weights, BF16 activations, prompts and decoding.

| Test questions | Transferred correct | Refit correct | Recovered / lost | Gain in percentage points (95% interval) | Transfer / refit ms |
|---|---:|---:|---:|---:|---:|
| All 3,000 | 2,451 (81.70%) | 2,453 (81.77%) | 16 / 14 | +0.07 [−0.27, +0.43] | 82.48 / 82.18 |
| Easy, 2,000 | 1,715 (85.75%) | 1,715 (85.75%) | 10 / 10 | 0.00 [−0.45, +0.45] | 78.98 / 78.64 |
| Challenge, 1,000 | 736 (73.60%) | 738 (73.80%) | 6 / 4 | +0.20 [−0.40, +0.80] | 89.48 / 89.26 |

Refit changed 170 exit depths, 35 answers and 30 correctness outcomes. Five changes replaced a wrong option with another wrong option. The exact two-sided McNemar p-value was 0.856. Our bound comes from the paired interval. The p-value alone cannot establish similarity. Challenge had only ten correctness reversals. Its conservative exact check gave [−1.12, +1.42] points, also within ±2.

The refit/transfer latency ratio was **0.9963** (95% interval 0.9934–0.9992), inside the prespecified 0.95–1.05 range. This was a difference of about 0.30 ms per request. The accuracy and latency intervals use 10,000 paired bootstrap draws within each stratum, resampling questions for accuracy and ten-question timing blocks for latency. The primary comparison uses all 3,000 items. The strata and controls are descriptive.

## Separating lower precision from stopping early

For each policy, a harmful exit loses a question its own four-loop model got right. A beneficial exit recovers a question it got wrong. Regret is harmful minus beneficial divided by 3,000. An exit can help because the last pass sometimes changes a correct answer to a wrong one.

| Policy | Correct | Accuracy | Mean loops | Harmful / beneficial | Regret |
|---|---:|---:|---:|---:|---:|
| BF16 full | 2,705 | 90.17% | 4.000 | 0 / 0 | 0 |
| BF16 source gate | 2,689 | 89.63% | 2.762 | 49 / 33 | 0.53 pp |
| INT4 full | 2,606 | 86.87% | 4.000 | 0 / 0 | 0 |
| INT4 transfer | 2,451 | 81.70% | 3.082 | 215 / 60 | 5.17 pp |
| INT4 refit | 2,453 | 81.77% | 3.065 | 208 / 55 | 5.10 pp |

Going from four-loop BF16 to four-loop INT4 lost 172 answers and recovered 73, a net **3.30 points of quantization loss**. Applying the transferred rule to INT4 cost another **5.17 points**. For 306 questions that transfer got wrong, INT4 had the correct answer at some depth from one through four. Picking that depth with the answer key would be an oracle. It is an upper bound on opportunity.

### What if the quantized model stopped on the same questions at the same depths?

Every pass sees the same single-token prediction problem. We can read each model at the depth chosen by either gate using the [recorded option logits](results/arc2/test/test-traces.jsonl).

| Readout weights | Stop at each question’s BF16 depth | Stop at its transferred INT4 depth |
|---|---:|---:|
| BF16 | 2,689 (89.63%) | 2,679 (89.30%) |
| INT4 | 2,023 (67.43%) | 2,451 (81.70%) |

The gates chose different depths on 1,645 questions. Holding the BF16 depths fixed while changing weights costs 666 correct answers. Allowing the INT4 gate to choose its own depths at the **same thresholds** recovers a net 428 (494 wins, 66 losses). In the reverse order, changing depths first costs BF16 ten answers and then changing weights costs 228. Both paths give the same total loss of 238. The depth change helps INT4 by 14.27 points and hurts BF16 by 0.33 points, an interaction of **14.60 points**.

This explains why copying numeric cutoffs and copying the actual exit decisions have very different consequences here. It is a descriptive comparison of predictions on identical inputs. The INT4-selected depths also use more loops on average. These crossed readouts have no matched-time interpretation, and their arithmetic cannot isolate a causal mechanism.

## Why the second loop matters

The [earlier feasibility study](ARC_FEASIBILITY.md) ended when full-precision accuracy exceeded its ceiling. Its 150 development questions also revealed an unusual preference for B after two INT4 loops. We kept that stop in force and [registered a separate study](arc2_protocol.md) at `638edcd`. We used the same checkpoint, recipe, prompt and benchmark splits. We specified both contrasts before collecting any more predictions.

On 600 fresh validation questions, we moved each answer through all four positions. Every question has B as the correct answer exactly once. We read the scores of A through D on the same prompt at each depth. These are forced depths, so every question contributes at every loop.

![On the rotation diagnostic the two-loop INT4 choice of B reaches 79.6% and accuracy falls to 41.3%. Both precision gaps shrink by loop four.](results/arc2/depth.svg)

| Prespecified contrast | At two loops | At four loops | Difference | Simultaneous lower bound |
|---|---:|---:|---:|---:|
| Accuracy gap, BF16 minus INT4 | 43.96 pp | 4.54 pp | **39.42 pp** | 36.58 pp |
| B selection, INT4 minus BF16 | 50.08 pp | 2.88 pp | **47.21 pp** | 44.79 pp |

Both lower bounds exceed zero. Each question contributes one four-order average. We resampled the 600 questions within Easy and Challenge 10,000 times, keeping the four orders, depths and precisions paired. The one-sided 97.5% lower bounds give joint 95% coverage by Bonferroni under the bootstrap assumptions. Differences use unrounded rates. The accuracy contrast was 42.50 points on Easy and 33.25 on Challenge. The corresponding B contrasts were 47.38 and 46.88 points.

On the held-out questions in their original order, INT4 chose B 2,346 times at two loops (78.2%) and 820 times at four (27.3%). This additional descriptive check uses the test traces.

On the counterbalanced validation questions at two loops, INT4 selected B on 1,911 of 2,400 presentations and BF16 on 709. Across individual orders the INT4 rate ranged from 78.5% to 80.3%. INT4's unrestricted top token was a valid choice on only 84.7% of presentations at that depth. The four-option score therefore describes constrained choice. [Full diagnostic tables](results/arc2/rotations.json) include greedy validity and accuracy, losses, recoveries and breakdowns by order and stratum.

## How the two rules were chosen

The native gate estimates how much probability has accumulated for stopping by a given loop. We disabled exit at one and forced exit at four. We searched 2,601 pairs of cutoffs per precision on 1,800 fit items. To cover different uses of the second loop we retained one fit winner per eligible range of two-loop exit rates. The [selection log](results/arc2/fit/decision.json) includes all measured finalists and the older coupled-grid sensitivity. The coupled INT4 slopes each scored 1,475/1,800 in offline fitting. The eventually selected INT4 pair scored 1,478/1,800 there. These counts guided selection.

On the original orders of the 600 validation questions, five BF16 finalists met the measured target. Two scored 541/600. Proximity to 70% of full latency broke the tie. Three distinct INT4 finalists met the 97–100% transfer-time window. We took the most accurate, even though the procedure allowed a loss. The conservative policy that keeps transfer on ties or losses selected the same refit.

| Validation policy | Loop 2 cutoff | Loop 3 cutoff | Exits at 2 / 3 / 4 | Correct | Mean ms |
|---|---:|---:|---:|---:|---:|
| BF16 source | 0.00085449 | 0.00205994 | 222 / 310 / 68 | 541 | 59.70 |
| INT4 transfer | unchanged | unchanged | 5 / 532 / 63 | 497 | 83.46 |
| INT4 refit | 0.00002801 | 0.00506592 | 19 / 509 / 72 | 498 | 83.31 |

The transferred gate already sent 595 of 600 questions past the vulnerable second loop. Recalibration changed 23 exit depths and three answers on validation. In 2,000 paired validation-block resamples, the same BF16 rule won 41.8% of the time. Holding that source fixed, the same INT4 refit won 66.9% and no distinct candidate qualified 8.25% of the time. Test intervals condition on the chosen pair and omit this selection uncertainty. [Validation outcomes](results/arc2/validation.json) and [exact cutoffs and schedule](results/arc2/fit/design.json) were frozen at `8724035` before test inference.

## Measured controls

The 600 held-out control questions are a prescheduled subset of the 3,000, separate from the 600 validation questions. Each row below uses the same test subset. We timed 12 arms together. For readability, duplicate scalar and margin policies share rows.

| Policy | Correct / 600 | Mean ms |
|---|---:|---:|
| BF16, native source | 538 | 58.10 |
| BF16, fixed four | 534 | 80.62 |
| INT4, fixed one | 188 | 29.51 |
| INT4, fixed two | 284 | 53.88 |
| INT4, fixed three | 477 | 78.30 |
| INT4, fixed four | 515 | 102.67 |
| INT4, assigned mix of three and four | 481 | 81.93 |
| INT4, transfer | 490 | 81.63 |
| INT4, refit | 492 | 81.60 |
| INT4, scalar transfer / selected | 487 | 81.20 / 81.20 |
| INT4, margin transfer / selected | 515 | 98.29 / 98.30 |

Three loops came closest to the transferred rule on validation. No fixed depth was within 3%. On test the fixed-three latency ratio interval [0.945, 0.974] extended below the matching window. The seeded mixture met the time criterion [0.986, 1.021]. Its accuracy difference versus transfer was −1.50 points [−3.17, +0.17]. Mixture timing uses each assigned fixed request. The scalar and margin selectors both retained transfer on validation. Their identical policies give repeat timings only. The margin rule preserved all four-loop INT4 answers but took 20.4% longer than native transfer on this panel.

**There was no INT4 speed advantage over BF16 on this device.** Even four fixed INT4 loops took longer than four BF16 loops. These are batch-one eager kernels on an RTX 3070. Smaller weight storage alone does not guarantee lower latency.

## Is quantization cheaper here?

**It saves weight storage. At the same price per GPU-hour, it cost more time per correct answer on this machine.** The [600-question control panel](results/arc2/test_summary.json) lets us separate the precision comparison at four loops from the comparison where each model chooses its own depth.

| Model and policy | Mean loops | Correct / 600 | ms per request | Estimated ms per correct answer |
|---|---:|---:|---:|---:|
| BF16 fixed four | 4.000 | 534 | 80.62 | 90.58 |
| INT4 fixed four | 4.000 | 515 | 102.67 | 119.62 |
| BF16 native | 2.772 | 538 | 58.10 | 64.80 |
| INT4 transfer | 3.078 | 490 | 81.63 | 99.95 |
| INT4 refit | 3.075 | 492 | 81.60 | 99.51 |

Estimated time per correct answer counts the work spent on wrong answers too. We multiply mean request time by 600 and divide by the number correct. At fixed depth INT4 took **27.4% longer per request and 32.1% longer per correct answer**. With the native thresholds, INT4 transfer took 54.3% longer per correct answer than BF16. This latter comparison includes differences in the number of loops. These are estimates from the original per-question medians, conditional on this panel, batch size one and this kernel implementation.

The [model-state audit](results/arc2/test/weights.json) counted 2.869 GB of BF16 parameters and buffers versus 1.058 GB for INT4, a **63.1% reduction** including quantization metadata. Smaller models may fit a less expensive GPU. We cannot infer the cheapest viable device or maximum batch size here. Both models shared some modules and ran together. The [joint allocation](results/arc2/test/device.json) was 3.537 GB and peaked at 3.573 GB during setup. These figures cannot establish standalone peak memory savings. Calibration and packing took 3.35 seconds together, outside request latency.

**Energy break-even.** Energy equals mean power multiplied by time. If sustained times retain the four-loop ratios above, INT4 would need to draw over **21.5% less average GPU power per request**, or **24.3% less for a saving per correct answer**. The original [start and end wattages](results/arc2/test/runtime.json) cover a mixed run. They cannot estimate either model’s energy.

**Pricing.** At an hourly GPU rate of *h*, estimated occupied GPU time costs *h* × milliseconds / 3.6 per million requests. For one million correct answers substitute milliseconds per correct answer. At an electricity tariff of *p* per kWh, GPU electricity costs *p* × joules / 3.6 per million units using the matching energy denominator. These are separate scenarios. A rental may include electricity. Real costs also depend on idle time, batching, host power and billing terms. No price, tariff or invoice was assumed.

### What the energy probe established

**The initial energy study stopped before comparing the models.** After eight seconds of rest, we recorded 151 instantaneous power samples over 30.10 seconds of idle time with both models resident. Their standard deviation was **7.27 W**. The [preregistered limit](energy_protocol.md) was 5 W. The [decision](results/energy/probe/decision.json) prevented admission to the 9,600-request energy comparison. This stop leaves all earlier timing and accuracy results intact.

Reported GPU utilization was zero throughout. About 9.64 seconds into the idle interval, the recorded memory clock fell from 6,801 to 810 MHz. Mean instantaneous power was 48.75 W over seconds 0–8 and 33.06 W over seconds 12–30. These intervals were selected afterward to describe the transition. We used **all** readings to decide whether the probe passed. The clock change is consistent with the GPU entering a lower-power state after warmup. It cannot establish the cause of the change on a shared desktop.

The counter recorded **1,136.02 J during idle** (37.74 W). Integrating sampled power gave 1,153.83 J, a 1.57% difference. This agreement at idle says nothing about consistency under inference load. No per-model energy or electricity saving can be estimated from these readings. The run used [81.42 GPU-wall seconds and 42.99 CPU core-seconds](results/energy/probe/budget.json), including setup. [Raw readings](results/energy/probe/windows.jsonl) and [artifact hashes](results/energy/probe/freeze.json) are retained.

## Audit and limitations

- [Pinned inputs](README.md#provenance-and-design) and the [ARC audit](data/arc2_audit.json) reproduce 5,562 source questions and their key positions. We found no cross-split question pairs at word-trigram Jaccard ≥0.90. The one text heuristic flag, `Mercury_7014123`, refers to “Both a change of state…” in an answer. It does not refer to option A. This audit checks source fidelity. It cannot validate every science fact, exclude paraphrases or rule out pretraining exposure.
- We collected the [fit](results/arc2/fit/freeze.json) and [test](results/arc2/test/freeze.json) stages once each. Test scheduling and inference used exports without answer keys. The historical public manifest includes keys. The scoring procedure joined them to test predictions after collection. This was procedural isolation.
- Both models were resident. We used the same cache-free, one-token prompt and timed synchronized tokenization through decoding, including projections and decisions. For each question we took the median of three interleaved test requests, then averaged across questions. All 26,400 validation and 36,000 test requests agreed with their traces. [Primary](results/arc2/test/primary-times.jsonl) and [control-panel](results/arc2/test/secondary-times.jsonl) logs contain every repeat.
- Debug parity and native threshold equality at loops two and three had zero maximum absolute logit error. The maximum [relative L2 error](results/arc2/test/oracle.json) on real first-loop activations across 168 projections was 0.00724 or less. The [test setup](results/arc2/test/device.json) took 31.54 seconds including 0.89 for loading, 1.19 for calibration and 2.16 for packing. Additional activation checks and [warmup](results/arc2/test/runtime.json) were outside timed requests. There was no compilation or offloading.
- Supervised charges including [the original screen](results/arc/dev/budget.json), [fit](results/arc2/fit/budget.json) and [test](results/arc2/test/budget.json) were 1.82 GPU-wall hours and 1.83 CPU core-hours. The 12,000-second CPU reserve for offline checks and contingencies is separate. These are scope measurements, excluding offline work.
- The evidence covers one model, one groupwise weight recipe, one template, one ARC mix and one device. Rotating options balances correct positions while keeping B in slot two. It cannot distinguish letter preference from position preference. These results do not establish what happens during free-form generation or with a different cache, quantizer or latency target.

[LoopQ Appendix C.3](https://arxiv.org/html/2605.16343v2#A3.SS3) already evaluates a threshold sweep on quantized Ouro. [Zheng and colleagues](https://arxiv.org/abs/2309.03882) document option preference in multiple-choice evaluation. The contribution here is the paired measurement of threshold transfer, changed stopping depths and the depth-specific precision gap. Priority remains provisional. A direct next check would vary letter identities independently of position on a new sample and test an independent quantization recipe before attributing the effect to INT4 generally.
