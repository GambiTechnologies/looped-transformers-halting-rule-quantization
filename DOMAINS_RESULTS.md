# What did extra loops buy on one RTX 3070?

**Repeating Ouro's layers improved accuracy with almost no change in resident GPU memory.** From one loop to four, accuracy improved by 8.1 to 19.7 percentage points across four held-out tasks. Text prediction improved too. GPU process memory after warmup went from 3,182 to 3,184 MiB. The price was time. Median requests took 3.3 to 3.8 times as long.

**Most of the accuracy gain was already present at three loops.** The fourth loop raised median latency another 31–42% across the five tasks. Its accuracy changes ranged from −1.1 to +2.1 points, with all four paired intervals including zero. The extra loop still improved text prediction. This makes three loops a candidate for further testing when latency matters. We have not established an optimal depth or equivalence between three and four loops.

![Quality versus GPU process memory after warmup. Ouro moves nearly vertically from one to four loops on all five tasks. Granite uses the least memory and Falcon-H1 the most.](results/domains/quality.svg)

## What we measured

Each configuration saw the same 284 held-out items per task. The numbers after Ouro give the actual number of passes through its 24 layers. The other three base models ran at full depth. All used 16-bit floating-point weights (BF16), one request at a time, without caching or early stopping.

We [fixed the protocol](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/5ddc8adaa917a35e3b8c63c876fc6331ed02b6a8) before development and [committed the task selection](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/5528a28f95363d6133eda91e3d9a00ff55d2df30) before opening the final panel. Five of six tasks passed [development](#development-screen). Selection can favor tasks that work well for these models. The scores below cover 1,420 different items and 9,940 model–item pairs. Repeated timings add no independent examples.

### Held-out scores

The first four columns give accuracy with correct counts in parentheses. Reading asks for yes or no. Arithmetic and commonsense rank candidate answers. Code requires the model to write the exact output of a function. Text measures the prediction cost of ordinary writing in **bits per UTF-8 byte**. Lower is better on text. A score of 0.83 means the model assigns the text enough probability to describe it in about 0.83 bits per byte on average.

| Model | Arithmetic | Reading | Commonsense | Code output | Text |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ouro 1 | 86.3% (245) | 63.0% (179) | 51.4% (146) | 17.3% (49) | 1.4679 |
| Ouro 2 | 89.8% (255) | 74.6% (212) | 69.0% (196) | 23.9% (68) | 0.9752 |
| Ouro 3 | 94.4% (268) | 77.8% (221) | 72.2% (205) | 29.6% (84) | 0.8406 |
| Ouro 4 | 94.4% (268) | 79.9% (227) | 71.1% (202) | 29.9% (85) | 0.8288 |
| Qwen | 80.3% (228) | 72.9% (207) | 66.2% (188) | 23.9% (68) | 0.8302 |
| Granite | 79.2% (225) | 57.0% (162) | 62.3% (177) | 16.5% (47) | 0.8537 |
| Falcon-H1 | 89.1% (253) | 78.9% (224) | 63.7% (181) | 24.3% (69) | 0.8549 |

The arithmetic and text files were released in 2026, after the checkpoints. The other three held-out benchmarks are older and may overlap training data. Even a recent arithmetic file can repeat familiar sums or templates. The cohorts address different tasks, so comparing them cannot isolate the effects of training exposure. No combined score is computed.

### Paired changes within Ouro

The primary comparison is four loops minus one. The comparison of four with three is exploratory. The changes are percentage points for accuracy and bits per byte for text. Gains count questions corrected by deeper inference. Losses count previously correct answers that became wrong.

| Task | 4 vs 1 [95% interval] | Gains / losses | 4 vs 3 [95% interval] | Gains / losses |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic | +8.1 [+4.6, +12.0] | 28 / 5 | 0.0 [−1.4, +1.4] | 2 / 2 |
| Reading | +16.9 [+9.9, +23.9] | 78 / 30 | +2.1 [−0.7, +4.9] | 12 / 6 |
| Commonsense | +19.7 [+14.4, +25.4] | 65 / 9 | −1.1 [−3.2, +1.1] | 3 / 6 |
| Code output | +12.7 [+7.7, +17.6] | 47 / 11 | +0.4 [−2.1, +2.8] | 7 / 6 |
| Text | −0.6391 [−0.6623, −0.6184] | — | −0.0118 [−0.0129, −0.0108] | — |

The brackets show descriptive 95% percentile intervals from 10,000 paired resamples of questions or whole documents. Each text resample divides total bits by total bytes. There is no adjustment for multiple comparisons. These intervals omit shared-template dependence, hardware variation and differences between model families. In particular, equal math scores at depths three and four conceal four changed outcomes.

### What changed by task?

These [additional checks](results/domains/exploratory.json) were chosen after seeing the results.

- **Arithmetic.** On 93 word problems, one loop got 64 right and four loops got 78. At four loops Ouro also got all 100 additions and 90 of 91 multiplications right. Such high scores leave little room to detect improvements. The [earlier SmallMath pilot](RESIDENCY_RESULTS.md) asked for unaided integers on harder competition problems. Its scores are not directly comparable.
- **Reading.** Always replying yes would score 180/284, one more than Ouro at one loop. Four loops increased correct yes answers from 94 to 163 out of 180, while correct no answers fell from 85 to 64 out of 104. Depth changed the tendency to answer yes. The aggregate gain alone cannot show how much passage comprehension improved.
- **Commonsense.** The second pass added 50 correct answers on net. Most of the gain arrived by that point. The [Ouro authors](https://arxiv.org/pdf/2510.25741#page=15) also reported a large early gain on HellaSwag. Their ten-shot evaluation differs from this zero-shot comparison.
- **Code.** Ouro hit the 16-token cap on 76 examples at one loop and 50 at four. All such stops count as errors. The score reflects how often the model can produce a short, correctly formatted answer. We never ran the programs.
- **Text.** Qwen used fewer bits per byte than four-loop Ouro on the 195 arXiv abstracts (0.8345 vs 0.8472). On 89 Wikipedia articles the order reversed (0.8272 vs 0.8159). The Wikipedia articles account for 393,614 of 669,300 bytes. The pooled difference depends on that mix.

## Comparing checkpoints

Four-loop Ouro used 204 MiB less warm process memory than Qwen and scored higher on all four accuracy tasks. Each median request took about 2.8 to 3.5 times as long. Their overall text prediction costs were close. Granite used the least memory. Falcon-H1 approached Ouro's reading score but ran with the PyTorch fallback because optimized state-space kernels were unavailable.

The table shows **other model minus four-loop Ouro** in the same units and paired intervals as above. Positive favors the other model on accuracy. Negative favors the other model on text.

| Task | Qwen vs Ouro 4 | Granite vs Ouro 4 | Falcon-H1 vs Ouro 4 |
| --- | ---: | ---: | ---: |
| Arithmetic | −14.1 [−18.3, −9.9] | −15.1 [−19.7, −10.6] | −5.3 [−8.5, −2.1] |
| Reading | −7.0 [−13.0, −1.1] | −22.9 [−30.3, −15.1] | −1.1 [−6.3, +4.2] |
| Commonsense | −4.9 [−8.5, −1.4] | −8.8 [−13.0, −4.6] | −7.4 [−11.6, −3.5] |
| Code output | −6.0 [−10.6, −1.4] | −13.4 [−18.3, −8.1] | −5.6 [−10.2, −0.7] |
| Text | +0.0014 [−0.0023, +0.0049] | +0.0248 [+0.0199, +0.0295] | +0.0261 [+0.0219, +0.0308] |

The comparison within Ouro holds weights and training fixed. The comparison between checkpoints also changes parameter count, training, vocabulary and software. For example, Qwen stores about 109 million more parameters than Ouro. At two bytes each this corresponds to about 208 MiB, close to the observed warm memory gap. We cannot attribute that gap to recurrence.

### GPU memory

All memory figures are MiB. Process snapshots come from `nvidia-smi` after two warmups and between tasks. Live memory and reservations come from PyTorch. Live memory tracks tensors, while the allocator can keep additional memory in reserve. The process also includes the CUDA context. Peaks exclude initial loading and warmups.

| Model | Parameters | Process after warmup | Largest process snapshot | Live after warmup | Peak live | Peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro 1 | 1.435B | 3,182 | 3,364 | 2,768 | 2,864 | 3,142 |
| Ouro 2 | 1.435B | 3,182 | 3,366 | 2,768 | 2,864 | 3,144 |
| Ouro 3 | 1.435B | 3,182 | 3,316 | 2,768 | 2,864 | 3,094 |
| Ouro 4 | 1.435B | 3,184 | 3,368 | 2,768 | 2,864 | 3,146 |
| Qwen | 1.544B | 3,388 | 4,074 | 2,978 | 3,275 | 3,852 |
| Granite | 1.335B | 2,806 | 3,014 | 2,578 | 2,674 | 2,792 |
| Falcon-H1 | 1.555B | 4,640 | 6,186 | 2,998 | 5,405 | 5,964 |

The largest process snapshot can miss transient allocations. Falcon-H1's warmup snapshot understates what it occupied later by 1,546 MiB. None of these numbers establishes the smallest usable GPU, long-context memory cost or energy efficiency. Caching could change the ranking because each recurrent pass may require its own stored keys and values.

### Latency and throughput

Each cell gives **median / 95th percentile milliseconds per request**. A request scores every candidate, generates one code output or processes a complete document. Times include tokenization, transfers, inference, the output projection, scoring or decoding, and synchronization. The CPU report averages repeat timings for the ten repeated items in each task before summarizing. Varying task order and process order helps with drift, but these are sequential measurements on one system.

| Model | Arithmetic | Reading | Commonsense | Code output | Text |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ouro 1 | 130 / 136 | 35 / 38 | 130 / 139 | 260 / 525 | 75 / 324 |
| Ouro 2 | 234 / 244 | 60 / 69 | 234 / 246 | 417 / 940 | 135 / 583 |
| Ouro 3 | 342 / 360 | 88 / 100 | 347 / 369 | 605 / 1,406 | 200 / 843 |
| Ouro 4 | 451 / 478 | 118 / 131 | 490 / 519 | 858 / 1,987 | 262 / 1,101 |
| Qwen | 163 / 171 | 41 / 45 | 166 / 176 | 246 / 668 | 95 / 353 |
| Granite | 389 / 416 | 104 / 110 | 415 / 434 | 697 / 1,612 | 211 / 946 |
| Falcon-H1 | 1,293 / 1,297 | 643 / 651 | 1,328 / 2,261 | 2,728 / 5,455 | 1,315 / 5,212 |

**Serial requests per second** use total requests divided by the sum of per-item mean times. Compare within a column. Multiple-choice requests, generated tokens and sliding-window documents involve different amounts of work.

| Model | Arithmetic | Reading | Commonsense | Code output | Text |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ouro 1 | 7.65 | 28.55 | 7.59 | 3.33 | 9.09 |
| Ouro 2 | 4.25 | 15.99 | 4.24 | 1.99 | 5.06 |
| Ouro 3 | 2.91 | 10.97 | 2.85 | 1.37 | 3.50 |
| Ouro 4 | 2.20 | 8.32 | 2.03 | 0.97 | 2.68 |
| Qwen | 6.10 | 23.84 | 5.97 | 3.04 | 7.62 |
| Granite | 2.54 | 9.53 | 2.40 | 1.21 | 3.04 |
| Falcon-H1 | 0.77 | 2.01 | 0.67 | 0.32 | 0.56 |

The [unrounded report](results/domains/test_summary.json) also gives processed positions per second, document bytes per second and per-process wall times. Loading, validation, warmups, writing and process overhead are separate from request latency and included in the budget.

## Development screen

Each model saw 50 development items per domain. The following percentages are exploratory. Each depth uses the same 50 items. Only the four full models determined task eligibility. [The frozen rules](domains_protocol.md#validation-and-admission) required three of those four to clear the task floor, with no full model above 90% on an accuracy task. Text required valid positive loss.

| Domain | Ouro 1 | Ouro 2 | Ouro 3 | Ouro 4 | Qwen | Granite | Falcon-H1 | Held out and run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 80.0% | 92.0% | 92.0% | 90.0% | 74.0% | 80.0% | 84.0% | 284 |
| Deduction | 16.0% | 16.0% | 14.0% | 26.0% | 24.0% | 14.0% | 50.0% | 0 |
| Reading | 60.0% | 74.0% | 78.0% | 76.0% | 70.0% | 52.0% | 78.0% | 284 |
| Commonsense | 50.0% | 70.0% | 70.0% | 70.0% | 68.0% | 66.0% | 68.0% | 284 |
| Code output | 16.0% | 22.0% | 22.0% | 18.0% | 20.0% | 16.0% | 16.0% | 284 |
| Text | 1.4708 | 0.9849 | 0.8551 | 0.8428 | 0.8474 | 0.8718 | 0.8742 | 284 |

For the six-way logic task, only Falcon-H1 exceeded chance plus ten percentage points. The other three full models scored 26%, 24% and 14%. All 220 eligible held-out logic questions remain unused. The other tasks had 300 reserved examples each. The [development timing rule](results/domains/admission.json) selected 284 per task to allow for startup and variation within the two-hour final budget. Nothing was excluded after final scoring.

## Execution and verification

- One local GeForce RTX 3070 with 8 GiB, driver 595.112.07, Python 3.12.14, PyTorch 2.11.0+cu128 and Transformers 4.54.1. The [model pins](data/residency.json), [source pins](data/six_sources.json), [split IDs](data/six_panel.json) and [checksums](results/domains/run.json) identify the inputs and outputs.
- The [first development attempt](results/domains/interrupted/interruption.json) received SIGTERM during Granite. The cause is unknown. We preserved and excluded that run. A supervised restart of all seven configurations reproduced every non-timing output in the five completed receipts. The restart took 22 minutes 39 seconds. Counting a conservative 15 minutes for the interruption keeps development under one hour.
- Final inference took 87 minutes 19 seconds. Total local wall time charged to the two phases was at most 2 hours 5 minutes, including the interrupted attempt. No paid compute was used.
- Layer hooks counted 24, 48, 72 and 96 calls on the two reference probes. Maximum absolute logit difference was zero. All 420 development and 350 final repeat checks matched. We separately decoded all 1,988 held-out code predictions from token IDs, checked text coverage and recomputed scores and median times. These checks verify the recorded predictions against the keys. They do not validate every natural-language label independently.

Follow the [protocol](domains_protocol.md#interpretation-and-reproduction) to reproduce the GPU runs or replay the saved scores on CPU. After fetching the data, check the exploratory comparisons with `.venv/bin/python -B domain_diagnostics.py "$WORK" | cmp - results/domains/exploratory.json`. The [architecture guide](ARCHITECTURE.md#comparing-loop-depths-across-six-domains) traces a request. This study measured BF16 only. Whether the same depth effects survive quantization is still open.
