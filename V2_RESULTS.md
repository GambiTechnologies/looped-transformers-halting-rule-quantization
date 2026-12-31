# When the answer labels change, so can the decision to stop

[All measurements](V2_TABLES.md) · [Run evidence and replay](V2_AUDIT.md) · [Machine-readable report](results/v2/report.json)

**On Ouro-1.4B, plain four-bit rounding made the model stop earlier or later depending on the order of the answer labels.** Averaging over the four orders hid most of the effect. The overall change in two-loop exits was just −1.59 percentage points. For individual label orders it ranged from −25.50 to +22.25 points.

The same reversal did not appear on Ouro-2.6B. Neither checkpoint showed an accuracy gain from recalibrating the rule in any comparison that met the latency requirement.

## What replicated

Ouro can make up to four passes through the same transformer layers before choosing an answer. After pass two or three, a learned gate can stop computation if its score reaches a threshold. We kept the 16-bit thresholds fixed and changed how the model weights were stored. We then asked whether the four-bit model became more or less likely to stop at pass two when the letters next to the answers changed.

An [exploratory analysis](v2_protocol.md#what-led-to-the-question) of 300 earlier SciQ questions found a 32.97-point difference between ABCD and the average of the other three cyclic orders. We [registered this comparison](v2_protocol.md#primary-test-and-decision-rule) for plain INT4 on Ouro-1.4B. The [policy freeze](V2_FREEZE.md) preceded any new SciQ inference.

For each of 400 fresh questions we independently rotated the four answer texts and the four letters, giving 16 presentations. We averaged over text orders first. Each rate below describes the same questions under the same stopping rule.

| Letters shown from top to bottom | BF16 exits at two | Plain INT4 exits at two | Change in percentage points [95% interval] |
| --- | ---: | ---: | ---: |
| ABCD | 48.19% | 70.44% | +22.25 [17.88, 26.81] |
| BCDA | 23.31% | 41.63% | +18.31 [14.69, 22.06] |
| CDAB | 57.56% | 36.13% | −21.44 [−25.19, −17.38] |
| DABC | 61.44% | 35.94% | −25.50 [−29.38, −21.50] |

The pooled change for the three rotations was **−9.54 points** [−12.75, −6.17]. Subtracting it from the ABCD change gives **+31.79 points** [28.04, 35.54]. The interaction cleared zero, and both component intervals were on opposite sides of zero. That meets the registered reversal criterion. The intervals use 10,000 paired resamples of whole questions. BCDA moved in the same direction as ABCD, so the result cannot be explained simply by grouping alphabetical and nonalphabetical orders.

All five eligible BF16 threshold pairs gave opposite signed point estimates on 1.4B. Four also passed all three interval checks. At the remaining pair, the pooled interval crossed zero. The interactions ranged from 19.27 to 34.75 points.

## How far does it generalize?

On **Ouro-2.6B**, plain rounding increased two-loop exits by 20.56 points under ABCD and by 7.98 points under the pooled rotations. The interaction was +12.58 points [9.46, 15.73], with both changes positive for all six eligible source policies. The paired difference between checkpoints was +19.21 points [14.31, 24.06] in favor of a larger interaction on 1.4B. The checkpoints have different cutoffs. The selected 2.6B source gate can stop only after two or four passes, so these data cannot isolate the effect of parameter count.

The quantizer mattered too. The interaction for clipped INT4 was +1.60 points [−1.40, 4.67] on 1.4B and +23.52 [20.60, 26.38] on 2.6B. For our [shared-weight adaptation of GPTQ](v2_protocol.md#models-and-calibration) it was −8.60 [−11.79, −5.42] and +18.65 [15.21, 22.10], respectively. Both methods reduced two-loop exits under ABCD and under the pooled rotations at both sizes. A large interaction can coexist with a change in the same direction. [All shift estimates and paired differences](V2_TABLES.md#change-in-two-loop-exits) are descriptive beyond the single primary test.

## How much do these decisions change the answer?

We used the original presentation of 900 SciQ questions, including those 400, for accuracy and latency. Each model chose one letter. The following counts compare INT4 and BF16 with the same numerical gate thresholds within each size. An answer change can switch between two wrong choices.

| INT4 setting | Depth changed | Answer changed | Correct at four loops | Correct with transferred gate | Correct after refit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.4B plain | 365 | 121 | 766 | 762 | 761 |
| 1.4B clipped | 427 | 102 | 789 | 764 | 755 |
| 1.4B GPTQ | 325 | 81 | 787 | 787 | 787 |
| 2.6B plain | 246 | 41 | 834 | 834 | 834 |
| 2.6B clipped | 149 | 35 | 829 | 831 | 823 |
| 2.6B GPTQ | 309 | 44 | 831 | 830 | 829 |

For example, on 1.4B the four-loop BF16 model answered 811 correctly. Plain INT4 at the same depth lost 45 correct answers, or 5.00 points. Early stopping cost a further four answers, or 0.44 points. It turned 36 correct answers into errors and fixed 32 errors. That distinction matters even when accuracy stays flat. On 1.4B GPTQ, stopping hurt 22 answers and helped 22. The [full table](V2_TABLES.md#accuracy-and-elapsed-time) separates quantization loss from stopping regret for each policy.

## Does refitting or adapting depth help at the same latency?

We fit thresholds on ARC and transferred them to SciQ without tuning on the test questions. A latency match requires the entire 95% interval for the time ratio to lie between 0.95 and 1.05.

**Refitting.** Five of six refits matched transfer latency. Their accuracy differences ranged from −1.00 to 0.00 points. For three of the five, the intervals excluded changes of two points in either direction. The rest were inconclusive at that margin. The 2.6B clipped refit missed the latency criterion. On 2.6B GPTQ, refitting changed 196 exit depths but only three answers. The [paired results](V2_TABLES.md#refitting-versus-transfer) use conservative exact bounds alongside the bootstrap when fewer than 20 questions switch correctness.

**Fixed-depth comparisons.** We compared each adaptive policy with a single fixed depth and a preassigned mix of two neighboring depths. Only six of the 28 comparisons matched latency. One showed a positive lower bound. The transferred clipped INT4 gate on 2.6B scored 831/900 at 107.62 ms versus 818/900 at 109.25 ms for three fixed loops. It won 23 questions and lost 10, a gain of **1.44 points** [0.22, 2.67]. Its time ratio was 0.985 [0.965, 1.005]. The same gate’s comparison with the mix missed the latency criterion. No matched comparison established a gain above two points.

This single favorable result is a lead for replication. The [secondary comparisons](V2_TABLES.md#matched-time-tests) have no adjustment for multiple testing. Intervals condition on the frozen policies, and [ARC selection was sometimes unstable](V2_FREEZE.md#what-qualified-on-arc). Most comparisons did not match latency, so the study cannot settle the general value of adaptive computation.

## Limits

These were previously unused questions in this study, sampled from the SciQ training split. Exposure during pretraining is unknown. We varied four cyclic label orders in one prompt template. The result does not identify a mechanism inside the model. The timings measure a single constrained answer token, batch one, on one RTX 3070. They do not establish costs for free-form generation, batching or energy use. See the [audit and reproduction notes](V2_AUDIT.md) for resource accounting and the two operational interruptions.
