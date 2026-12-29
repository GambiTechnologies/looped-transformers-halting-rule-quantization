# Do the same stopping rules survive quantization?

**The stopping decisions changed dramatically on a second science dataset.** On 900 held-out SciQ questions, Ouro-1.4B stopped at loop two on 376 questions at higher precision and only 16 after its weights were compressed. We used identical cutoffs in both cases. The reduction was **40.0 percentage points** (paired 95% interval 36.9 to 43.2), exceeding the [prespecified 10-point threshold](transfer_protocol.md#primary-test).

An even simpler strategy gave the same answers. **Always running three loops matched all 900 choices of the transferred rule** and took slightly less time. A second set of cutoffs previously recalibrated on the quantized model gained four correct answers at similar latency. This result applies to these two fitted rules. We trained neither the model nor the rules on SciQ.

The rounding method mattered. On separate diagnostic questions, the big shift in stopping depth became much smaller when we used plain rounding. A strong preference for the letter B at loop two also disappeared in the point estimates. Neither effect should be attributed to all four-bit models.

[Protocol](transfer_protocol.md) · [Frozen inputs](data/transfer_panel.json) · [Held-out estimates](results/transfer/test.json) · [Validation diagnostics](results/transfer/diagnostic.json) · [Reproduction](README.md#sciq-replication)

## What was tested?

Ouro repeats the same stack of 24 layers up to four times before answering. A learned gate produces a probability of stopping. The controller compares the cumulative probability with one cutoff at loop two and another at loop three. It always stops by loop four.

We took two sets of cutoffs fitted on the [earlier ARC science benchmark](ARC2_RESULTS.md). **Transfer** means applying the higher-precision cutoffs to the four-bit model. **ARC refit** uses cutoffs adjusted for that same four-bit model, still on ARC. Both were frozen before the new data were evaluated. The main four-bit recipe chooses how much of each weight group's range to retain using statistics from all four loops. The comparison recipe keeps the full range and rounds each weight to the nearest available value.

### Held-out results

Accuracy uses the best-scoring answer letter on the same 900 questions. Harmful exits lose a question that the same precision got right at four loops. Beneficial exits recover one it got wrong. Regret equals the difference in these counts divided by 900. Each row uses its own full-depth reference.

| Policy | Correct | Accuracy | Harmful / beneficial | Regret (points) | Mean request time |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16, four loops | 822 | 91.33% | 0 / 0 | 0 | — |
| BF16, original cutoffs | 817 | 90.78% | 17 / 12 | 0.56 | — |
| INT4, four loops | 793 | 88.11% | 0 / 0 | 0 | 75.00 ms |
| INT4, three loops | 770 | 85.56% | 43 / 20 | 2.56 | 57.37 ms |
| INT4, transfer | 770 | 85.56% | 43 / 20 | 2.56 | 57.69 ms |
| INT4, ARC refit | 774 | 86.00% | 41 / 22 | 2.11 | 56.20 ms |

At full depth, quantization cost **3.22 points**. Stopping early under transfer cost another **2.56 points**. Compared with transfer, the ARC refit changed 77 depths and six answers, gaining five and losing one. Its accuracy gain was +0.44 points (paired bootstrap interval 0.00 to +1.00). With only six reversals, the required conservative exact check gave **−0.71 to +1.41 points**. Both intervals lie inside the prespecified ±2-point band. The data allow a modest benefit or harm.

The refit took 97.42% of transfer time (95% interval 96.93% to 97.88%), inside the 95–105% matching window. The fixed-three ratio was 99.45% (99.20% to 99.73%). Each time is the mean of 900 per-question medians from three interleaved repeats, including tokenization, projections, stopping, decoding and synchronization. BF16 supplied untimed traces. No claim about speed versus BF16 follows from this experiment.

### Where did the decisions move?

| Exit depths on the same questions | INT4 transfer at two | At three | At four |
| --- | ---: | ---: | ---: |
| BF16 stopped at two | 14 | 362 | 0 |
| BF16 stopped at three | 2 | 491 | 0 |
| BF16 stopped at four | 0 | 31 | 0 |

The gate changed depth on 395 of 900 questions. All 16 questions with two-loop INT4 exits were already correct there. The other 884 stopped at three. The ARC refit stopped at two on 92 questions, at three on 807 and at four on one. At forced depth two, BF16 got 802 right and INT4 got 574. At depth three the counts were 816 and 770. The precision gap therefore depends strongly on which loop we read.

Keeping the INT4 answer scores fixed and replaying the original BF16 depths gave 713 correct answers. Letting INT4 choose its own depths at the same cutoffs raised that to 770. Under the [random assignment analysis](#what-does-assigning-extra-work-accomplish), the changed depth distribution by itself predicted +77.6 correct answers. The change in how depths aligned with specific questions accounted for **−20.6** (descriptive 95% interval −33.9 to −6.9). Within length blocks the estimate was −18.5. On ARC the corresponding estimate was positive and imprecise. The two datasets agree that changing the depth distribution mattered. They do not establish a consistent advantage from choosing the right depth for each question.

For ARC refit versus transfer on SciQ, changing the distribution contributed −16.5 expected answers, while the alignment term contributed +20.5, for a net gain of four. This cancellation resembles the ARC pattern below. Neither replay comparison has a measured time interpretation.

## Does the model choose a letter or a position?

We rotated the four answer texts and the four displayed letters independently. That puts each correct answer in each position with each letter. Every result below uses the same 300 validation questions, separate from the test. The 16 presentations per question give 4,800 prompts, with each letter and position correct 25% of the time.

**At loop two the main INT4 model often picked B even when B moved.** It chose B on 2,471 prompts but selected the second slot on only 1,079. The bias depended on how the weights were rounded. Plain rounding used the same packed kernel, activation precision and group size. It chose B on 1,241 prompts.

| Loop-two measure | BF16 | INT4 with calibrated clipping | INT4 with plain rounding |
| --- | ---: | ---: | ---: |
| Would stop under the original cutoff | 48.29% | 0.33% | 43.90% |
| Chose B | 26.06% | 51.48% | 25.85% |
| Chose the second position | 25.92% | 22.48% | 25.81% |
| Correct letter across all orders | 87.29% | 56.63% | 78.06% |
| Correct with labels kept in A–D order | 91.00% | 64.17% | 84.83% |
| Unrestricted top token was a valid letter | 99.94% | 97.65% | 100.00% |
| Correct when ranking answer texts without letters | 53.67% | 55.33% | 57.00% |

To check how the scoring format matters, we also removed the options from the prompt and measured the probability of each answer text. We ranked answers by their average log probability per token. This changes both what the model sees and how we score it. The large lettered gap was absent in this comparison. The result does not tell us how well the model would generate unaided scientific answers.

### What changed by loop four?

The prespecified contrasts compare the precision gap at two loops with that at four. A positive accuracy contrast means quantization cost more accuracy at two. A positive selection contrast means it increased the tendency to choose that letter or slot more at two. Each cell gives the estimate in percentage points followed by its one-sided simultaneous lower bound in parentheses.

| Contrast | Calibrated clipping | Plain rounding |
| --- | ---: | ---: |
| Lettered accuracy | +25.73 (+22.93) | +2.85 (+0.76) |
| B selection | +25.81 (+23.29) | +0.06 (−1.42) |
| Second-slot selection | −4.46 (−6.00) | −1.40 (−2.96) |
| Letterless accuracy | −2.00 (−7.33) | −4.67 (−10.67) |

We resampled whole questions 10,000 times and used a Bonferroni adjustment for the eight directional checks. The lettered accuracy contrast cleared zero with both recipes. Only the calibrated recipe cleared zero for B selection. Neither recipe cleared zero for second-slot selection or letterless accuracy. This leaves uncertainty about smaller effects. Ranking by summed log probability instead of the average also showed no large two-loop loss for the main INT4 recipe (53.00% BF16 and 53.67% INT4).

At four loops the main INT4 model scored 83.17% across letter orders against 81.73% with plain rounding. At two loops the ranking reversed by more than 21 points. The second recipe was tested only on these diagnostics. It shares the quantization implementation and does not establish what other methods or checkpoints would do. See [all validation scores and bounds](results/transfer/diagnostic.json).

## Retrospective audit of the original ARC results

On the [original 3,000 ARC questions](ARC2_RESULTS.md), the lower-precision model answered 428 more questions correctly when it chose its own exit depths than when it had to use the original model's depths. Both comparisons used the same INT4 answer scores. **Most of that difference can be reproduced by changing the fraction of questions that get each depth.** The evidence for choosing *which* questions get more work is much weaker.

### How often did the model stop?

On every question, we can look up what the INT4 model would answer after two, three or four loops. The question and prefix stay the same. We can therefore compare three ways of choosing an exit using [recorded answers](results/arc2/test/test-traces.jsonl). This is a retrospective analysis without new model inference.

| Rule used to assign depths | Two loops | Three loops | Four loops | INT4 correct |
| --- | ---: | ---: | ---: | ---: |
| BF16 model's actual decisions | 1,162 | 1,390 | 448 | 2,023 |
| Same cutoffs on the INT4 model | 27 | 2,700 | 273 | 2,451 |
| INT4 cutoffs recalibrated on ARC | 138 | 2,530 | 332 | 2,453 |

At two loops the median cumulative stopping probability fell about 61-fold, from 0.000236 to 0.00000387. The unchanged cutoff was 0.000854. Eight BF16 scores tied it exactly and no INT4 score did. Of 1,162 questions that stopped after two BF16 passes, 1,136 continued under INT4. Only one question moved the other way into a two-loop exit. At forced depth two, INT4 answered 1,301 questions correctly. At depth three, it answered 2,389 correctly.

### What does assigning extra work accomplish?

Imagine shuffling the selected depths among questions of the same difficulty. This preserves the number of questions assigned to each depth but breaks the link to the particular question. We calculated the exact expected score under this shuffle. We also considered the simplest random assignment with the same average depth, mixing the two adjacent whole depths. The [protocol](transfer_protocol.md#exploratory-decomposition-and-historical-audit) defines how the contributions add up.

| Change in INT4 correct answers | BF16 decisions → transfer | Transfer → ARC refit |
| --- | ---: | ---: |
| Change in mean depth under the adjacent-depth reference | +280.4 | −3.7 |
| Additional change from the shape of the depth distribution | +122.9 | −32.6 |
| Change in how depths align with individual questions | +24.6 | +38.3 |
| **Observed total** | **+428** | **+2** |

The expected change from the depth distribution alone was +403.4 answers (descriptive 95% interval +373.5 to +433.3). The remaining +24.6 had an interval of −7.7 to +57.3. Shuffling only within ten-question length blocks reduced that point estimate to +7.3. The reference population matters.

The tiny refit gain also hides two changes in opposite directions. The refit's depth distribution cost an estimated 36.3 answers under random assignment, while alignment with individual questions improved by 38.3. The net gain was two (descriptive interval −9 to +13). These are expected counts, so the components can be fractional. Only the actual policies have measured times. This accounting cannot determine why the gate changed or what a randomly assigned policy would cost.

[Full offline estimates](results/transfer/offline.json) include 10,000 paired bootstrap draws summarized as percentile intervals, conditional on the fitted rules. We treat the ten-question analysis as a sensitivity check because nonlinear estimates from very small groups can have biased resampling intervals. We chose this analysis after seeing ARC outcomes.

## How we verified the original results

The CPU audit used the clean [merged project](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/9a7d7584d5ca5365e3f1cbf3f768f113bc601d22). Each archived decision or summary matched the file at the corresponding commit byte for byte. Git records the order of the work. It does not establish independent blinding.

| Archive | What the audit checked |
| --- | --- |
| ARC | The [failed screen](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/cf87525) preceded the [new protocol](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/638edcd). The [fitted design](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/8724035) preceded [test reporting](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/b5b222b). We reproduced all 5,562 question records, 1,800 extra rotations, policy selection, request order and paired estimates. |
| BF16 domains | [Protocol](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/5ddc8ad), [development decision](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/5528a28), [test](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/1f9d7a1). All 26 hashes in the run record matched. We reproduced admission, held-out summaries and subgroup diagnostics from the source data and saved predictions. The interrupted run stayed excluded. |

The BF16 panel is a separate comparison. It had no INT4 condition. Its reading scores depend partly on the share of yes answers, math included near-ceiling items, code generation had a length cap and text loss depended on the document mix. The primary comparison of four versus one loop and exploratory comparison with three remain [separate](DOMAINS_RESULTS.md). We did not combine their scores with science questions.

## Scope and verification

- We [froze the protocol](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/7a829d4ee7caf13643ec597442514962caacb55b) and [recorded the diagnostic](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/7d27ab1c7c476eacb4974f1855269620a83ea149) before [publishing the held-out measurements](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/856be9ec2899d935a1398bacebdf30dc94e44f3f). We used 10 training questions for debugging, 300 validation questions for diagnostics and 900 test questions from 984 eligible. Eligibility was set before inference. No test prediction was excluded.
- The independent source check verified every selected question's answer mapping against the public key. It does not adjudicate the underlying science. SciQ predates the model, so training exposure is unknown. Evaluation used the question and choices without the supporting passage. The test scores a single answer letter and does not evaluate generated explanations.
- On a local 8 GiB RTX 3070, all three variants reproduced the original packed or BF16 weight identities. The numerical probes had zero maximum absolute logit error, including the multi-token check. Forced early exits executed 48 and 72 layer calls. We checked [all 10,800 timed requests](results/transfer/test/times.jsonl) against [1,800 traces](results/transfer/test/standard-traces.jsonl) and separately reconstructed the diagnostic scores from the stored logits and candidate likelihoods.
- The [first memory check](results/transfer/preflight-vram/stop.json) stopped before loading any model. We waited until the other workload cleared and ran the unchanged study. The [debug](results/transfer/debug/budget.json), [diagnostic](results/transfer/diagnostic/budget.json) and [test](results/transfer/test/budget.json) stages used 2,627.15 supervised wall seconds and 2,633.52 CPU core-seconds. We charged the full 30-second guard to each budget, including the failed preflight, and the full 3,600-second offline reserve to CPU. The conservative total was 2,657.15 wall seconds and 6,263.52 CPU core-seconds, or **0.74 GPU-wall hours and 1.74 CPU hours** against local caps of 2.5 and 4 hours. No paid compute was used.
- The scope is one checkpoint, two related INT4 recipes, one device, batch one and no key/value cache. The experiment provides no energy estimate. It does not test a new SciQ calibration, a second architecture, or cached generation.
