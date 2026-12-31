# V2 measurements by model and policy

[Main findings](V2_RESULTS.md) · [Machine-readable results](results/v2/report.json) · [Controls and calibration](V2_FREEZE.md)

## Exit rates by label order

Each entry is the percentage of presentations that stop after two loops under the BF16 rule for that checkpoint. Each column averages four answer-text orders on each of 400 questions. The denominators are 1,600 presentations per column. The independent observations are the 400 questions.

| Model and weights | ABCD % | BCDA % | CDAB % | DABC % |
| --- | --- | ---: | ---: | ---: |
| 1.4B BF16 | 48.19 | 23.31 | 57.56 | 61.44 |
| 1.4B plain INT4 | 70.44 | 41.63 | 36.13 | 35.94 |
| 1.4B clipped INT4 | 2.38 | 0.00 | 0.06 | 0.00 |
| 1.4B GPTQ | 19.81 | 18.94 | 39.94 | 24.13 |
| 2.6B BF16 | 58.38 | 40.31 | 68.81 | 66.88 |
| 2.6B plain INT4 | 78.94 | 58.31 | 69.69 | 71.94 |
| 2.6B clipped INT4 | 55.56 | 27.94 | 36.19 | 32.88 |
| 2.6B GPTQ | 29.50 | 4.06 | 11.88 | 17.50 |

## Change in two-loop exits

Each entry compares INT4 to BF16 at the same thresholds and gives the difference in percentage points with its paired 95% interval. The last column subtracts the mean of the three rotated effects from the ABCD effect. The plain INT4 interaction on 1.4B was the sole primary comparison.

| Model and weights | ABCD | BCDA | CDAB | DABC | Pooled rotations | Interaction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.4B plain INT4 | 22.25 [17.88, 26.81] | 18.31 [14.69, 22.06] | −21.44 [−25.19, −17.38] | −25.50 [−29.38, −21.50] | −9.54 [−12.75, −6.17] | 31.79 [28.04, 35.54] |
| 1.4B clipped INT4 | −45.81 [−49.88, −41.69] | −23.31 [−26.25, −20.44] | −57.50 [−61.19, −53.75] | −61.44 [−65.38, −57.44] | −47.42 [−50.58, −44.21] | 1.60 [−1.40, 4.67] |
| 1.4B GPTQ | −28.38 [−32.00, −24.81] | −4.38 [−7.19, −1.56] | −17.63 [−21.06, −14.12] | −37.31 [−40.75, −33.88] | −19.77 [−22.35, −17.25] | −8.60 [−11.79, −5.42] |
| 2.6B plain INT4 | 20.56 [17.56, 23.63] | 18.00 [14.81, 21.38] | 0.88 [−2.44, 4.31] | 5.06 [2.06, 8.06] | 7.98 [5.46, 10.54] | 12.58 [9.46, 15.73] |
| 2.6B clipped INT4 | −2.81 [−5.31, −0.38] | −12.38 [−15.06, −9.69] | −32.63 [−35.69, −29.50] | −34.00 [−37.19, −30.69] | −26.33 [−28.69, −23.96] | 23.52 [20.60, 26.38] |
| 2.6B GPTQ | −28.88 [−32.19, −25.50] | −36.25 [−39.69, −32.69] | −56.94 [−60.50, −53.31] | −49.38 [−52.81, −45.88] | −47.52 [−50.31, −44.60] | 18.65 [15.21, 22.10] |

## Paired differences between interactions

Subtract the second interaction from the first on each question before resampling. The checkpoint comparison uses each model’s own source thresholds.

| First | Second | Difference in points | 95% interval |
| --- | --- | ---: | ---: |
| 1.4B plain INT4 | 1.4B clipped INT4 | 30.19 | [27.15, 33.10] |
| 1.4B plain INT4 | 1.4B GPTQ | 40.40 | [36.73, 43.96] |
| 1.4B plain INT4 | 2.6B plain INT4 | 19.21 | [14.31, 24.06] |
| 1.4B clipped INT4 | 1.4B GPTQ | 10.21 | [7.65, 12.83] |
| 1.4B clipped INT4 | 2.6B clipped INT4 | −21.92 | [−26.19, −17.62] |
| 1.4B GPTQ | 2.6B GPTQ | −27.25 | [−31.92, −22.52] |
| 2.6B plain INT4 | 2.6B clipped INT4 | −10.94 | [−14.37, −7.40] |
| 2.6B plain INT4 | 2.6B GPTQ | −6.06 | [−9.96, −2.19] |
| 2.6B clipped INT4 | 2.6B GPTQ | 4.88 | [1.25, 8.52] |

## Accuracy and elapsed time

All policies answer the same 900 questions in their original presentation. Times average the median of three complete, single-request measurements per question. **Full** always takes four loops. **Gate** uses the source BF16 thresholds, transferred unchanged to each INT4 model. **Refit** uses ARC thresholds chosen on that quantizer. **Fixed** uses a single ARC-selected depth. **Mix** uses the frozen question-independent assignment. The last three columns compare each policy with full depth at the same precision. Harm and benefit are counts. Regret is (harm − benefit) / 900 in percentage points.

| Model and weights | Policy | Correct | Accuracy % | ms | Mean loops | Harm | Benefit | Regret |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.4B BF16 | Full | 811 | 90.11 | 73.81 | 4.00 | 0 | 0 | 0.00 |
| 1.4B BF16 | Gate | 802 | 89.11 | 49.73 | 2.59 | 19 | 10 | 1.00 |
| 1.4B BF16 | Fixed | 808 | 89.78 | 56.43 | 3.00 | 16 | 13 | 0.33 |
| 1.4B BF16 | Mix | 805 | 89.44 | 52.47 | 2.77 | 21 | 15 | 0.67 |
| 1.4B plain INT4 | Full | 766 | 85.11 | 74.00 | 4.00 | 0 | 0 | 0.00 |
| 1.4B plain INT4 | Gate | 762 | 84.67 | 44.77 | 2.29 | 36 | 32 | 0.44 |
| 1.4B plain INT4 | Refit | 761 | 84.56 | 44.43 | 2.28 | 37 | 32 | 0.56 |
| 1.4B plain INT4 | Fixed | 731 | 81.22 | 39.18 | 2.00 | 78 | 43 | 3.89 |
| 1.4B plain INT4 | Mix | 744 | 82.67 | 47.59 | 2.48 | 54 | 32 | 2.44 |
| 1.4B clipped INT4 | Full | 789 | 87.67 | 74.20 | 4.00 | 0 | 0 | 0.00 |
| 1.4B clipped INT4 | Gate | 764 | 84.89 | 56.91 | 2.98 | 43 | 18 | 2.78 |
| 1.4B clipped INT4 | Refit | 755 | 83.89 | 55.14 | 2.88 | 54 | 20 | 3.78 |
| 1.4B clipped INT4 | Fixed | 764 | 84.89 | 56.75 | 3.00 | 43 | 18 | 2.78 |
| 1.4B clipped INT4 | Mix | 772 | 85.78 | 59.35 | 3.15 | 35 | 18 | 1.89 |
| 1.4B GPTQ | Full | 787 | 87.44 | 73.76 | 4.00 | 0 | 0 | 0.00 |
| 1.4B GPTQ | Gate | 787 | 87.44 | 54.24 | 2.84 | 22 | 22 | 0.00 |
| 1.4B GPTQ | Refit | 787 | 87.44 | 53.82 | 2.82 | 22 | 22 | 0.00 |
| 1.4B GPTQ | Fixed | 783 | 87.00 | 56.43 | 3.00 | 22 | 18 | 0.44 |
| 1.4B GPTQ | Mix | 782 | 86.89 | 57.91 | 3.09 | 22 | 17 | 0.56 |
| 2.6B BF16 | Full | 838 | 93.11 | 143.57 | 4.00 | 0 | 0 | 0.00 |
| 2.6B BF16 | Gate | 839 | 93.22 | 104.14 | 2.85 | 3 | 4 | −0.11 |
| 2.6B BF16 | Fixed | 828 | 92.00 | 108.72 | 3.00 | 20 | 10 | 1.11 |
| 2.6B BF16 | Mix | 826 | 91.78 | 100.07 | 2.75 | 26 | 14 | 1.33 |
| 2.6B plain INT4 | Full | 834 | 92.67 | 144.10 | 4.00 | 0 | 0 | 0.00 |
| 2.6B plain INT4 | Gate | 834 | 92.67 | 90.59 | 2.45 | 12 | 12 | 0.00 |
| 2.6B plain INT4 | Refit | 834 | 92.67 | 91.17 | 2.47 | 15 | 15 | 0.00 |
| 2.6B plain INT4 | Fixed | 828 | 92.00 | 109.15 | 3.00 | 18 | 12 | 0.67 |
| 2.6B plain INT4 | Mix | 822 | 91.33 | 95.11 | 2.60 | 28 | 16 | 1.33 |
| 2.6B clipped INT4 | Full | 829 | 92.11 | 144.18 | 4.00 | 0 | 0 | 0.00 |
| 2.6B clipped INT4 | Gate | 831 | 92.33 | 107.62 | 2.94 | 2 | 4 | −0.22 |
| 2.6B clipped INT4 | Refit | 823 | 91.44 | 103.66 | 2.82 | 16 | 10 | 0.67 |
| 2.6B clipped INT4 | Fixed | 818 | 90.89 | 109.25 | 3.00 | 21 | 10 | 1.22 |
| 2.6B clipped INT4 | Mix | 815 | 90.56 | 103.40 | 2.83 | 22 | 8 | 1.56 |
| 2.6B GPTQ | Full | 831 | 92.33 | 143.83 | 4.00 | 0 | 0 | 0.00 |
| 2.6B GPTQ | Gate | 830 | 92.22 | 125.72 | 3.46 | 1 | 0 | 0.11 |
| 2.6B GPTQ | Refit | 829 | 92.11 | 126.42 | 3.48 | 3 | 1 | 0.22 |
| 2.6B GPTQ | Fixed | 812 | 90.22 | 108.95 | 3.00 | 29 | 10 | 2.11 |
| 2.6B GPTQ | Mix | 819 | 91.00 | 117.70 | 3.25 | 20 | 8 | 1.33 |

## Accuracy loss from weight quantization alone

Both sides run four loops. Positive loss means BF16 answered more questions correctly. Wins and losses refer to BF16. Intervals are paired bootstrap intervals.

| Model and weights | Loss in points | 95% interval | Wins | Losses | Changed answers | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.4B plain INT4 | 5.00 | [3.00, 7.00] | 66 | 21 | 92 | 0.00000141 |
| 1.4B clipped INT4 | 2.44 | [0.78, 4.11] | 41 | 19 | 66 | 0.00622 |
| 1.4B GPTQ | 2.67 | [1.00, 4.33] | 43 | 19 | 68 | 0.00316 |
| 2.6B plain INT4 | 0.44 | [−0.67, 1.56] | 16 | 12 | 31 | 0.572 |
| 2.6B clipped INT4 | 1.00 | [−0.22, 2.22] | 19 | 10 | 32 | 0.136 |
| 2.6B GPTQ | 0.78 | [−0.56, 2.22] | 24 | 17 | 44 | 0.349 |

## Matched-time tests

Accuracy gain is first minus second in percentage points. The latency ratio divides the first time by the second. A match requires the whole 95% ratio interval in [0.95, 1.05]. The gain interval below includes the wider of the bootstrap and conservative exact bounds on each side when fewer than 20 questions switch correctness. The raw bootstrap and separate sparse bounds are in the [JSON](results/v2/report.json). The match flag uses unrounded values. A match alone says nothing about accuracy. These secondary comparisons have no correction for multiple testing.

### Refitting versus transfer

| Model and weights | First − second | Wins / losses | Gain [95%] | Latency ratio [95%] | Match | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.4B plain INT4 | Refit − Gate | 1 / 2 | −0.11 [−0.90, 0.71] | 0.9926 [0.9888, 0.9960] | Yes | 1.00 |
| 1.4B clipped INT4 | Refit − Gate | 2 / 11 | −1.00 [−2.33, 0.90] | 0.9690 [0.9631, 0.9749] | Yes | 0.0225 |
| 1.4B GPTQ | Refit − Gate | 0 / 0 | 0.00 [−0.49, 0.49] | 0.9923 [0.9889, 0.9954] | Yes | 1.00 |
| 2.6B plain INT4 | Refit − Gate | 9 / 9 | 0.00 [−2.03, 2.03] | 1.0064 [0.9918, 1.0214] | Yes | 1.00 |
| 2.6B clipped INT4 | Refit − Gate | 9 / 17 | −0.89 [−2.00, 0.22] | 0.9632 [0.9476, 0.9796] | No | 0.169 |
| 2.6B GPTQ | Refit − Gate | 1 / 2 | −0.11 [−0.90, 0.71] | 1.0056 [0.9946, 1.0166] | Yes | 1.00 |

### Adaptive versus fixed or mixed depth

| Model and weights | First − second | Wins / losses | Gain [95%] | Latency ratio [95%] | Match | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.4B BF16 | Gate − Fixed | 3 / 9 | −0.67 [−2.03, 1.08] | 0.8813 [0.8712, 0.8913] | No | 0.146 |
| 1.4B BF16 | Gate − Mix | 6 / 9 | −0.33 [−2.03, 1.57] | 0.9477 [0.9333, 0.9623] | No | 0.607 |
| 1.4B plain INT4 | Gate − Fixed | 54 / 23 | 3.44 [1.56, 5.33] | 1.1427 [1.1290, 1.1570] | No | 0.000539 |
| 1.4B plain INT4 | Gate − Mix | 42 / 24 | 2.00 [0.22, 3.78] | 0.9407 [0.9251, 0.9557] | No | 0.0356 |
| 1.4B plain INT4 | Refit − Fixed | 52 / 22 | 3.33 [1.44, 5.22] | 1.1342 [1.1201, 1.1487] | No | 0.000643 |
| 1.4B plain INT4 | Refit − Mix | 42 / 25 | 1.89 [0.11, 3.67] | 0.9336 [0.9178, 0.9492] | No | 0.0498 |
| 1.4B clipped INT4 | Gate − Fixed | 1 / 1 | 0.00 [−0.71, 0.71] | 1.0027 [0.9989, 1.0062] | Yes | 1.00 |
| 1.4B clipped INT4 | Gate − Mix | 1 / 9 | −0.89 [−2.03, 0.71] | 0.9588 [0.9524, 0.9652] | Yes | 0.0215 |
| 1.4B clipped INT4 | Refit − Fixed | 3 / 12 | −1.00 [−2.47, 1.08] | 0.9716 [0.9644, 0.9788] | Yes | 0.0352 |
| 1.4B clipped INT4 | Refit − Mix | 3 / 20 | −1.89 [−3.00, −0.89] | 0.9291 [0.9205, 0.9376] | No | 0.000488 |
| 1.4B GPTQ | Gate − Fixed | 7 / 3 | 0.44 [−1.08, 1.73] | 0.9612 [0.9528, 0.9695] | Yes | 0.344 |
| 1.4B GPTQ | Gate − Mix | 8 / 3 | 0.56 [−1.08, 1.88] | 0.9365 [0.9277, 0.9454] | No | 0.227 |
| 1.4B GPTQ | Refit − Fixed | 7 / 3 | 0.44 [−1.08, 1.73] | 0.9538 [0.9455, 0.9618] | No | 0.344 |
| 1.4B GPTQ | Refit − Mix | 8 / 3 | 0.56 [−1.08, 1.88] | 0.9293 [0.9203, 0.9381] | No | 0.227 |
| 2.6B BF16 | Gate − Fixed | 21 / 10 | 1.22 [0.00, 2.44] | 0.9578 [0.9369, 0.9795] | No | 0.0708 |
| 2.6B BF16 | Gate − Mix | 26 / 13 | 1.44 [0.11, 2.78] | 1.0407 [1.0152, 1.0673] | No | 0.0533 |
| 2.6B plain INT4 | Gate − Fixed | 24 / 18 | 0.67 [−0.67, 2.11] | 0.8299 [0.8134, 0.8472] | No | 0.441 |
| 2.6B plain INT4 | Gate − Mix | 29 / 17 | 1.33 [−0.11, 2.78] | 0.9524 [0.9299, 0.9755] | No | 0.104 |
| 2.6B plain INT4 | Refit − Fixed | 16 / 10 | 0.67 [−0.44, 1.78] | 0.8352 [0.8205, 0.8506] | No | 0.327 |
| 2.6B plain INT4 | Refit − Mix | 24 / 12 | 1.33 [0.11, 2.67] | 0.9586 [0.9376, 0.9804] | No | 0.0652 |
| 2.6B clipped INT4 | Gate − Fixed | 23 / 10 | 1.44 [0.22, 2.67] | 0.9851 [0.9652, 1.0049] | Yes | 0.0351 |
| 2.6B clipped INT4 | Gate − Mix | 24 / 8 | 1.78 [0.56, 3.00] | 1.0408 [1.0190, 1.0628] | No | 0.00700 |
| 2.6B clipped INT4 | Refit − Fixed | 6 / 1 | 0.56 [−0.71, 1.57] | 0.9489 [0.9386, 0.9592] | No | 0.125 |
| 2.6B clipped INT4 | Refit − Mix | 13 / 5 | 0.89 [−1.41, 2.62] | 1.0025 [0.9886, 1.0165] | Yes | 0.0963 |
| 2.6B GPTQ | Gate − Fixed | 29 / 11 | 2.00 [0.67, 3.34] | 1.1539 [1.1366, 1.1712] | No | 0.00643 |
| 2.6B GPTQ | Gate − Mix | 20 / 9 | 1.22 [0.11, 2.44] | 1.0681 [1.0513, 1.0853] | No | 0.0614 |
| 2.6B GPTQ | Refit − Fixed | 27 / 10 | 1.89 [0.56, 3.22] | 1.1604 [1.1434, 1.1773] | No | 0.00763 |
| 2.6B GPTQ | Refit − Mix | 19 / 9 | 1.11 [0.00, 2.33] | 1.0741 [1.0569, 1.0915] | No | 0.0872 |

## Reading a transition matrix

For each comparison in the [report](results/v2/report.json), the second policy defines the rows of `transitions.matrix` and the first defines the columns. Both axes run from one to four loops. Each matrix sums to 900. The corresponding question IDs are listed under `depth_change_ids` and `answer_change_ids`. The local correctness-switch file stays separate so public predictions cannot be used to reconstruct those answer labels.
