# Do halting rules survive quantization?

**The native gate kept the same answers correct as full depth on this sample, but missed the GSM8K time budget after quantization.** The margin rule lost one GSM8K answer at each precision, including BF16. There was no additional margin-rule regret attributable to quantization here. Refitting selected the same thresholds throughout. This run therefore gives no evidence about the benefit of switching to a different threshold.

## Held-out generation

Each cell gives **correct answers out of eight · milliseconds per request**. Times average the eight per-problem medians over three synchronized repetitions. The fixed comparator was chosen on calibration. Transfer and refit share a measurement wherever their policies coincide.

| Task and weights | Four loops | Selected fixed | Native gate | Logit margin | Scaled margin |
|---|---:|---:|---:|---:|---:|
| GSM8K BF16 | 2 · 416 | 2 · 219 | 2 · 197 | 1 · 184 | 1 · 179 |
| GSM8K INT4 RTN | 1 · 639 | 0 · 178 | 1 · 317 | 0 · 281 | 1 · 256 |
| GSM8K INT4 all-loop | 2 · 639 | 0 · 177 | 2 · 315 | 1 · 274 | 1 · 242 |
| Addition BF16 | 8 · 394 | 8 · 116 | 8 · 172 | 8 · 154 | 8 · 158 |
| Addition INT4 RTN | 7 · 389 | 8 · 118 | 7 · 222 | 7 · 180 | 7 · 169 |
| Addition INT4 all-loop | 7 · 389 | 7 · 116 | 7 · 216 | 7 · 172 | 7 · 157 |

RTN rounds to nearest. All-loop INT4 uses channel moments from all four BF16 passes to select group clipping. The selected fixed depth was two for BF16 GSM8K and one everywhere else. Completion by newline or EOS was 7/8 on GSM8K and 8/8 on addition in every arm. All unfinished or malformed responses counted as wrong.

* **Quantization alone.** Relative to BF16 at depth four, RTN lost 12.5 percentage points on each task. All-loop clipping lost 12.5 points on addition and zero points on GSM8K. The one-answer difference on GSM8K is too small to rank quantizers. Both INT4 models missed the same three-digit sum, 213 + 383. They produced 600 instead of 596.
* **Early stopping alone.** On both tasks the native gate had 0/8 harmful and 0/8 beneficial exits at each precision. Raw margin had 1/8 harmful and 0/8 beneficial on GSM8K, hence 12.5 points of regret, and neither on addition. For the RTN scaled-margin control on GSM8K, one harmful exit and one beneficial exit canceled. The selected single loop on RTN addition fixed one four-loop error. These counts use all eight problems and compare with the same weights at depth four.
* **Timing.** The common limits, including slack, were 298.95 ms for GSM8K and 328.08 ms for addition. Native INT4 passed calibration but exceeded the GSM8K limit by 17.82 ms for RTN and 15.68 ms for all-loop clipping on test. Both met their own depth-three budgets. No adaptive arm landed within 5% of its selected fixed comparator. Equal-cost superiority remains unresolved. On addition one loop was faster and at least as accurate in every variant. Full-depth INT4 was slower on GSM8K and close to BF16 on addition.
* **Exit decisions.** On the identical starting addition prompts, the native first-token exit changed versus BF16 on 4/8 RTN and 1/8 all-loop requests. Mean depth over all generated tokens rose from 1.58 to 2.13 and 2.05 respectively. The corresponding GSM8K means were 1.74, 1.90 and 1.87. Identical thresholds can produce different compute costs.

See the [48-row summary](results/attempt-01/summary.csv) for all absolute accuracies, completion, depths, p50/p95, joint outcomes, paired intervals, and budget flags. The [raw test log](results/attempt-01/test.jsonl) contains 720 requests for 16 distinct problems. Repetition measures timing variability and never increases the accuracy denominator.

## Why the refit did not move

Each task had four stopping-calibration problems. The three BF16-derived candidate thresholds were evaluated by generating answers again at each precision. For the two primary rules all three candidates tied in accuracy within each task and variant. On addition they scored 4/4. On GSM8K they scored 1/4 in BF16 and 0/4 for each INT4 recipe. Speed broke the ties among eligible choices. All fits picked the same operating points.

| Task | Native CDF | Margin | Margin divided by centered logit RMS |
|---|---:|---:|---:|
| GSM8K | 0.016577 | 0.7000 | 0.337438 |
| Addition | 0.198242 | 3.1625 | 1.492346 |

The [selection record](results/attempt-01/selection.json) and [frozen settings](results/attempt-01/freeze.json) preserve the full precision thresholds, latency limits and hashes. The shared search grid and sparse labels limit what a refit could discover. A zero paired gain follows mechanically when the same policy is reused.

## Validation and measurement

On a single RTX 3070, the supervised process ran for **465 seconds (0.129 GPU-hours charged)** including setup. All three variants were resident together. Peak PyTorch allocation was 3.96 GiB during setup and 3.93 GiB during test, with 4.03 GiB reserved at test peak. These figures include shared tensors and exclude other processes and driver allocations. Loading took 0.90 s, moment collection 1.00 s, packing 0.95 s for RTN and 2.13 s for all-loop, and warmup 9.26 s. There was no compilation, cache, offload or paid compute.

* Reference checks on four debug prompts at depths 1–4 and the native gate had zero maximum absolute logit error against the pinned implementation at each precision. The tolerance was 0.001. The first three greedy full-depth tokens agreed. Forward hooks counted 24 layer calls per loop. See [BF16](results/attempt-01/parity-bf16.json), [RTN](results/attempt-01/parity-rtn.json) and [all-loop](results/attempt-01/parity-loop.json).
* All [168 projections per INT4 variant](results/attempt-01/weights.json) used packed weights. [CUDA kernel checks](results/attempt-01/kernels.json) covered the three matrix geometries. Basis-vector error was zero and the largest relative L2 error was under 0.00019.
* Timing includes tokenization, transfers, first and later full-prefix recomputation, projections, decisions, synchronization, decoding and termination. Forced-four controls on four debug problems added 1.8–4.2 ms for the native gate and 9.1–12.8 ms for raw margin on average across the respective variants. These [overhead estimates](results/attempt-01/overhead.json) are noisy. Full timing and budget accounting appear in [runtime](results/attempt-01/runtime.json) and [budget](results/attempt-01/budget.json).
* On eight separate 64-token [WikiText prefixes](results/attempt-01/prefixes.json), mean four-loop next-token negative log likelihood in nats was 2.034 BF16, 2.555 RTN and 2.614 all-loop. Compared with BF16 the final top token changed 4/8 times for RTN and 2/8 for all-loop. These teacher-forced observations do not score the generated answers.

## Interpretation

The paired problem bootstrap used 10,000 draws. The 95% interval for GSM8K raw-margin regret was 0 to 37.5 points in each variant. A zero-event bootstrap interval collapses on eight observations. Even under an independent equal-risk binomial model, zero harmful exits in eight leaves a one-sided 95% upper bound of 31.2%. The convenience sample, near-ceiling addition scores, weak direct-answer GSM8K scores and eight-token cap prevent an equivalence claim. Reported p95 values use only 24 timings per arm.

For a follow-up, prioritize a fresh calibration set with problems that separate candidate depths, then evaluate on untouched problems. Keep the latency gate and inspect individual paired flips even when net regret is zero. Cached serving would require a separate study of missing KV states. See [protocol](protocol.md) and [reproduction and prior work](README.md).
