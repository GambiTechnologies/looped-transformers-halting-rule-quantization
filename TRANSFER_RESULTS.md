# What changed when the same stopping rule ran at four bits?

On the [original 3,000 ARC questions](ARC2_RESULTS.md), the lower-precision model answered 428 more questions correctly when it chose its own exit depths than when it had to use the original model's depths. Both runs used the same INT4 answer scores. **Most of that difference can be reproduced by changing the fraction of questions that get each depth.** The evidence for choosing *which* questions get more work is much weaker.

## How often did the model stop?

On every question, we can look up what the INT4 model would answer after two, three or four loops. The question and prefix stay the same. We can therefore compare three ways of choosing an exit using [recorded answers](results/arc2/test/test-traces.jsonl). This is a retrospective analysis without new model inference.

| Rule used to assign depths | Two loops | Three loops | Four loops | INT4 correct |
| --- | ---: | ---: | ---: | ---: |
| BF16 model's actual decisions | 1,162 | 1,390 | 448 | 2,023 |
| Same cutoffs on the INT4 model | 27 | 2,700 | 273 | 2,451 |
| INT4 cutoffs recalibrated on ARC | 138 | 2,530 | 332 | 2,453 |

At two loops the median cumulative stopping probability fell about 61-fold, from 0.000236 to 0.00000387. The unchanged cutoff was 0.000854. Eight BF16 scores tied it exactly and no INT4 score did. Of 1,162 questions that stopped after two BF16 passes, 1,136 continued under INT4. Only one question moved the other way into a two-loop exit. At forced depth two, INT4 answered 1,301 questions correctly. At depth three, it answered 2,389 correctly.

## What does assigning extra work accomplish?

Imagine shuffling the selected depths among questions of the same difficulty. This preserves the number of questions assigned to each depth but breaks the link to the particular question. We calculated the exact expected score under this shuffle. We also considered the simplest random assignment with the same average depth, mixing the two adjacent whole depths. The [protocol](transfer_protocol.md#exploratory-decomposition-and-historical-audit) defines how the contributions add up.

| Change in INT4 correct answers | BF16 decisions → transfer | Transfer → ARC refit |
| --- | ---: | ---: |
| Change in mean depth under the adjacent-depth reference | +280.4 | −3.7 |
| Additional change from the shape of the depth distribution | +122.9 | −32.6 |
| Change in how depths align with individual questions | +24.6 | +38.3 |
| **Observed total** | **+428** | **+2** |

The expected change from the depth distribution alone was +403.4 answers (descriptive 95% interval +373.5 to +433.3). The remaining +24.6 had an interval of −7.7 to +57.3. Shuffling only within ten-question length blocks reduced that point estimate to +7.3. The reference population matters.

The tiny refit gain also hides two changes in opposite directions. The refit's depth distribution cost an estimated 36.3 answers under random assignment, while alignment with individual questions improved by 38.3. The net gain was two. These are expected counts, so the components can be fractional. Only the actual policies have measured times. This accounting cannot determine why the gate changed or what a randomly assigned policy would cost.

[Full offline estimates](results/transfer/offline.json) include 10,000 paired bootstrap draws summarized as percentile intervals, conditional on the fitted rules. We treat the ten-question analysis as a sensitivity check because nonlinear estimates from very small groups can have biased resampling intervals. We chose this analysis after seeing ARC outcomes.

## How we verified the original results

The CPU audit used the clean [merged project](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/9a7d7584d5ca5365e3f1cbf3f768f113bc601d22). Each archived decision or summary matched the file at the corresponding commit byte for byte. Git records the order of the work. It does not establish independent blinding.

| Archive | What the audit checked |
| --- | --- |
| ARC | The [failed screen](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/cf87525) preceded the [new protocol](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/638edcd). The [fitted design](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/8724035) preceded [test reporting](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/b5b222b). We reproduced all 5,562 question records, 1,800 extra rotations, policy selection, request order and paired estimates. |
| BF16 domains | [Protocol](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/5ddc8ad), [development decision](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/5528a28), [test](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/1f9d7a1). All 26 hashes in the run record matched. We reproduced admission, held-out summaries and subgroup diagnostics from the source data and saved predictions. The interrupted run stayed excluded. |

The BF16 panel is a separate comparison. It had no INT4 condition. Its reading scores depend partly on the share of yes answers, math included near-ceiling items, code generation had a length cap and text loss depended on the document mix. The primary comparison of four versus one loop and exploratory comparison with three remain [separate](DOMAINS_RESULTS.md). We did not combine their scores with science questions.
