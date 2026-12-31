# How the halting experiment works

The main experiment runs Ouro on one local GPU and measures how quickly it answers arithmetic or multiple-choice science questions. The model can repeat the same computation up to four times before choosing each new token. A **halting rule** decides when to stop repeating. We ask whether changing the precision of the weights changes that decision, and whether adjusting the threshold helps at a similar response time. A [separate pilot](#gpu-memory-across-four-base-models) compares Ouro at full depth with three other models. A [six-domain follow-up](#comparing-loop-depths-across-six-domains) measures the cost and benefit of each depth with 16-bit weights.

The [README](README.md) covers setup and source revisions. The [V2 preprint](paper/halting-v2.pdf) is the primary paper, with [editable Typst source](paper/halting-v2.typ). It integrates the V1 evidence described below with the label-order study covered in the V2 sections. The [V1 paper](paper/halting.pdf) and its [source](paper/halting.typ) remain at their original paths. The [pilot](protocol.md), [extension](extended.md) and [confirmation](confirmation.md) protocols describe the implemented choices for each run. This is a batch experiment. It has no prediction API, online training, or external inference service.

In the [confirmation](CONFIRMATION_RESULTS.md), full-depth accuracy was 14.75% in BF16 and 13.00% in INT4 on 400 GSM8K questions. The INT4 native gate scored 12.75% with the original threshold and 12.50% with a matched refit. On 160 additions, both thresholds were identical and scored 92.50%.

## V2 paper and evidence flow

The [V2 protocol](v2_protocol.md) specifies which change in stopping behavior counts as a reversal. The [frozen policies](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/0aaa009d100f02f0e1ea47cc8605360ca74f755d) precede the [archived measurements](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/24898deb70ba5ce14d8b090ebdf06922fca7f5ca).

```text
Registration and hardware checks -> policies fitted on ARC and frozen
  -> SciQ traces and timings (results/v2/test-02)
  -> audit without answers -> offline scoring with the answer key
  -> results/v2/report.json -> V2_TABLES.md
  -> manually transcribed estimates in paper/halting-v2.typ
  -> compiled paper/halting-v2.pdf
```

Typst draws the figure from values in the manuscript. When revising it, check each estimate and interval against the [measurement tables](V2_TABLES.md) and [scored report](results/v2/report.json).

For example, Ouro-1.4B stopped after two loops on 48.19% of ABCD presentations in BF16 and 70.44% in plain INT4, a change of +22.25 points with a 95% interval of 17.88 to 26.81. The pooled change over the three rotated orders was −9.54 points (−12.75 to −6.17), giving an interaction of +31.79 points (28.04 to 35.54). The intervals use 10,000 paired resamples of the 400 whole questions.

The [public audit](V2_AUDIT.md) checks the frozen design, file digests, traces and timings offline. It requires the pinned environment and runs on CPU without model weights or answers. Recomputing accuracy requires a separate scoring step with the answer key.

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B v2_holdout.py audit results/v2/test-02
sha256sum results/v2/report.json
```

Stop if the report digest differs from the one recorded in [V2_AUDIT.md](V2_AUDIT.md). The [freeze checks](V2_FREEZE.md#how-to-verify-the-freeze) reconstruct the ARC calibration. To rebuild the PDF, use the pinned compiler command in the [README reproduction section](README.md#reproduction).

## V2 data and hardware checks

V2 asks whether changing the letters next to the same answers changes the effect of weight compression on a model's decision to stop. A gate gives a probability of stopping after each pass. A threshold turns that probability into a decision. The [registration](v2_protocol.md) separates measurements on old debug questions from the study of 900 fresh questions.

```text
CPU preparation
  Pinned SciQ and ARC files + previous SciQ IDs
     -> v2_data.verified_train -> v2_data.select
     -> public data/v2_panel.json (IDs, blocks, hashes and nested membership)
     -> private .cache/v2/ (canonical prompts, rotated prompts, separate keys)
                          [no path to the feasibility runner]
GPU feasibility
  Verified checkpoint + eight WikiText windows -> BF16 or v2_gptq.quantize
  ARC debug export -> v2_study.debug_rows -> 12 prompts without labels
     -> v2_study.py -> engine.predict and checkpoint parity
     -> resident timed requests -> replay check -> per-variant JSON receipts
```

For example, `Mercury_7008435` is a 40-token ARC debug prompt. The runner hashes `.cache/arc2/debug.jsonl` before reading the 12 rows and passes only IDs and prompts to inference. The [ARC audit](data/arc2_audit.json) records the expected digest and provides the four answer-token IDs. A fixed three-loop request runs 72 layer calls on 1.4B or 144 on 2.6B. The selected option and unrestricted top token must agree with loop three of the full trace. [The measurement code](arc_study.py) includes tokenization and decoding. The runner stores these results and elapsed milliseconds in `timings.json`. Mismatched observations or weight hashes abort the run.

Both [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) and [ByteDance/Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B/tree/1ed04250da1a9936042725d302e81c8fa2ab5abd) are local base language models. They share tokenizer and model code. The larger model doubles the number of layers per pass. It needs about 5 GiB for BF16 weights alone. The runner loads one variant at a time on the 8 GiB RTX 3070. During conversion it stores calibration activations in host memory and processes one projection at a time. All weights remain on the GPU for timed requests. The [V2 packed layer](v2_gptq.py) stores GPTQ's integer codes without re-quantizing them. It rounds the scale and offset to BF16 and uses the [existing kernel](quant.py). [V2 checks](v2_study.py) record numerical agreement, conversion time, memory peaks and kernel behavior. The same provisional thresholds on both models exercise the code path. [All eight configurations passed the debug checks](V2_PREFLIGHT.md) on the RTX 3070. The [SciQ measurements](V2_TABLES.md) give full-depth BF16 accuracy of 90.11% for 1.4B and 93.11% for 2.6B. The [label-order reversal](V2_RESULTS.md) appeared on the smaller model. Transfer to other model families remains unknown.

The [V1 release](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/v1) verifies the bytes of its source files during replay. V2 uses the same checked inference and packing functions and keeps new selection, coverage checks and conversion code in separate files. This preserves the original digests. The V2 training-row screen must also agree with the archived eligible count and the frozen panel.

## V2 calibration

The [execution register](V2_REGISTRATION.md) separates three jobs. Development prompts estimate the cost of one through four passes. Fit prompts narrow the threshold search. Validation prompts decide among those candidates at measured latency. All three come from ARC. No SciQ input is needed for these jobs.

```text
Pinned ARC sources -> arc_data.build and arc2_data.load
                     -> development, fit and validation prompts
Pinned Ouro variant -> v2_runtime.resident -> v2_fit.py collect
                     -> trace JSONL and interleaved request JSONL
V1 decisions or new grid -> v2_calibrate.run_arm -> decisions.json
Saved traces and timings -> v2_fit.py audit -> recomputed decisions
```

For instance, a new plain INT4 policy on Ouro-1.4B starts with its BF16 cutoffs. A second-loop cumulative score of 0.001 exceeds the first active cutoff of 0.0008544921875. The live request must match the stored second-loop choice and top token. Validation uses the median time of two repeats per prompt. A new threshold pair must change at least one answer and take 97–100% of the transferred policy's validation time. A missing candidate leaves that comparison unavailable. A successful audit requires every receipt to replay in the assigned order and produce the same decision.

The [runtime](v2_runtime.py) verifies the local model and packed weights against the [preflight](V2_PREFLIGHT.md). [Calibration](v2_calibrate.py) reuses the [ARC grid](arc2_policy.py) and [selection procedure](arc2_selection.py). [The runner](v2_fit.py) writes one directory per checkpoint and weight setting. Fixed-depth and mixed-depth comparisons depend only on validation latency, validation accuracy and a seeded assignment. Historical 1.4B cutoffs remain fixed even if the new timings differ.

## V2 holdout

The [registration](V2_REGISTRATION.md) specifies a test on 900 fresh questions from the SciQ training split. We vary the presentation for a subset of 400. Whether either model encountered these questions during pretraining is unknown. The policies must be frozen before any inference on this panel.

```text
Frozen ARC decisions + pinned panel and prompt exports
        -> v2_design.py verifies inputs, policies and scheduled requests
        -> v2_holdout.py runs one resident model and weight setting per key
             -> 900 canonical full-depth traces
             -> 15 shifted presentations for each of 400 nested questions
             -> three interleaved timing repeats, rotating key order
        -> v2_holdout.py audit checks hashes, coverage, trace parity and timings
        -> v2_report.py verifies receipts and keyed answers, then scores
             -> v2_effects.py and v2_statistics.py registered summaries
```

Imagine the original choices are A red, B blue, C green and D gold. Moving the answer texts one place to the left and the letters two places to the left gives C blue, D green, A gold and B red. An answer of C now means blue. Number letters from zero and call the chosen letter index `j`. With text shift `c` and label shift `s`, the original choice is `(j − s + c) mod 4`. Here it is `(2 − 2 + 1) mod 4 = 1`, the original B. Each of the 400 questions appears in all 16 combinations. The other 500 appear just once.

The design builder derives arms from audited ARC decisions. Full depth is the reference. When available, a quantized arm gets transferred same-size BF16 thresholds and its validation-selected fixed-depth control. A refitted native gate and a question-independent neighboring-depth mixture are optional and appear only when calibration supplies eligible decisions. All eight model settings qualified in the [frozen design](V2_FREEZE.md). SciQ cannot select thresholds or replace missing arms.

The [collector](v2_holdout.py) sees prompts without the answer key. It keeps one model setting resident at a time. It times the 900 original presentations three times, interleaving policies within each setting and rotating the order of settings between passes. [Offline replay](v2_design.py) checks the schedule. Each timed depth, choice and unrestricted top token must agree with its full trace. The audit checks file digests, session records and coverage. Only then does the [report](v2_report.py) validate the service receipts and check the keyed answers against the source text in all presentations.

The [primary test](v2_effects.py) compares how much plain INT4 changes two-loop exits on Ouro-1.4B under ABCD versus the mean change for the other three label orders. We average over text shifts first. Replication requires the lower 95% paired bootstrap bound for that difference to exceed zero. A reversal also requires a positive interval for ABCD and a negative interval for the pooled rotations. For a [matched-time comparison](v2_statistics.py), the entire 95% latency-ratio interval must lie within 0.95–1.05. The lower accuracy-gain bound must exceed zero for an advantage and two percentage points for a large gain.

The public report lists the question IDs where depth or answer changed. Publishing the direction of a correctness switch alongside an individual prediction could reveal the key. The scoring command therefore saves those IDs separately in the local file `.cache/v2/switches.json`. For each comparison, both lists must agree with the public counts of wins and losses.

The registered fresh allocation is 43,200 GPU wall seconds and 50,400 CPU core-seconds, including setup, failures and teardown. Keep at least 3,000 CPU seconds for preparation, verification and analysis. The first ARC calibration service is capped at 18,600 seconds. Before holdout admission, subtract actual charges and reforecast from calibration measurements. Stop if the remaining allocation cannot cover the complete run. The workload is 6,900 distinct prompts per admitted weight setting, plus three timed repeats, on one RTX 3070. This single-token, cache-free measurement does not establish free-form generation, batched throughput, energy use, or generalization beyond the sampled questions and model family. Repeated views and timings do not increase the 400-question primary sample.

## Science questions with a one-token answer

The [ARC protocol](arc_protocol.md) uses the same pinned Ouro model, tokenizer and INT4 weights as the arithmetic confirmation. One prompt has four options. We score the four possible answer tokens after each pass. This isolates the effect of choosing a depth on the same input, without earlier generated tokens changing the question.

```text
AI2 ARC Parquet -> arc_data.py -> data/arc.json (IDs, keys and prompt hashes)
                                        |
arc_budget.py -> arc_study.py <---------+
   scope limits      |  checks.py + quant.py + engine.py
                     v
             depth traces and timed requests -> results/arc/<stage>/
                     |
                stage decision -> halt or admit next stage
```

For example, `Mercury_SC_401340` has key index 2 (C). On this 37-token development prompt the INT4 [trace](results/arc/dev/dev-traces.jsonl) records choices D, C, C, C. A fixed two-loop request therefore returns C. The timed path checks its choice, depth and unconstrained top token against that trace. A discrepancy stops the run.

The [budget supervisor](arc_budget.py) reserves independent GPU wall and CPU core seconds. It monitors the process tree in an isolated Linux cgroup. A failed admission, inconsistent hashes or an existing stage directory prevents a new stage. The original [feasibility screen](ARC_FEASIBILITY.md) stopped at the upper accuracy limit. [Policy selection](arc_policy.py), [crossed predictions](arc_cross.py) and [paired estimates](arc_stats.py) implement the planned follow-up comparisons. Estimates for a single constrained choice cannot establish multi-token serving performance.

## Arithmetic data flow and responsibilities

```text
Pinned model, tokenizer, code           GSM8K questions + checked keys
and WikiText windows                     + seeded sums and column checks
           |                                             |
           v                                             v
   checks.py + quant.py                     data.py + confirm_data.py
   parity, kernel, weights                  versioned JSON manifests
           |                                             |
           +-------------------+-------------------------+
                               v
             run.py supervises one offline GPU process
                  engine.py predicts the next token
                  pilot.py generates, scores and times
                               |
                               v
             confirm.py selects on development splits
             inputs + selection + hashes -> freeze.json
                               |
                               v
                interleaved requests -> test.jsonl
                               |
                               v
             confirm_report.py + paired.py + analysis.py
             validated CSV tables and JSON comparisons
                               |
                               v
                     research findings for readers
```

* **Inputs.** [Source hashes](sources.sha256) cover downloaded model assets, GSM8K JSON lines and WikiText Parquet files. Transformers loads pinned Python model code locally after verification. The tokenizer maps prompt text to token IDs. [Manifest construction](confirm_data.py) reproduces the question sample, verifies the tab-separated blind solutions and [adjudications](data/confirm/adjudication.tsv), and rejects conflicting IDs, keys and reused items. Addition is checked twice. Training windows from WikiText calibrate quantization. Separate validation windows measure next-token behavior on identical prefixes.
* **Execution.** [The supervisor](run.py) reserves the remaining GPU time, launches an offline child, and charges elapsed wall time including setup and failures. The confirmation uses the extension's budget record, frozen gate for a diagnostic, and packed-weight digest. [Checks](checks.py) compare logits, token choices and layer calls to the model's own readouts. The [quantizer](quant.py) builds an INT4 copy in memory. All timed variants stay on the GPU. A kernel error, input change, parity failure or insufficient budget stops the run. An interrupted reservation counts against future attempts.
* **Selection.** [The confirmation runner](confirm.py) separates debugging, prompt selection, threshold calibration and final evaluation. It saves the chosen prompt, thresholds, assignments for the randomized fixed-depth baseline and hashes before final generation. Policies that fail the accuracy or time screen remain diagnostic. A frozen attempt blocks a new selection on the same test set.
* **Analysis.** [The offline report](confirm_report.py) recomputes selection, scores every output and verifies complete, stable repetitions. The three timings per test problem estimate latency. The problem remains the statistical unit. [Paired comparisons](paired.py) use the same sampled problems for both arms. Outputs under `results/confirm/attempt-01/` include `summary.csv`, `contrasts.json` and `diagnostics.json`. The earlier runs use [report.py](report.py) and their own frozen records. The reports fail on malformed or incomplete measurements. An invalid model answer counts as wrong.

### One request

The [manifest](data/confirm/manifest.json) contains `add-confirm-debug-0`. Its prompt is two lines, `12 + 23 = 35` then `142 + 333 =`. Column arithmetic gives 475 without a carry. In the INT4 forced-depth check the [generator](pilot.py) called [predict](engine.py) five times at depth four, including the terminating step. It returned `" 475"` and marked the output complete. The scorer stripped whitespace and compared the integer with 475. The JSON line in `overhead.jsonl` records `correct=true`, the five depths, the policy and elapsed milliseconds. This debug observation contributes to overhead checks only.

## Model and decisions

**ByteDance/Ouro-1.4B base** uses the [same revision](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) for weights, tokenizer, configuration and code at `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`. It fits the RTX 3070 with its quantized copy and exposes a learned exit score and intermediate token predictions. The pinned [environment](pyproject.toml) includes PyTorch, Transformers, PyArrow and NumPy. The local runner records actual hardware and software in `device.json`.

* **Precision.** BF16 is a 16-bit floating-point format. INT4 uses packed four-bit integers for the 168 shared attention and feed-forward projections. Groups of 128 weights share scaling metadata. Activations, embeddings, norms, the exit gate and the vocabulary projection retain the reference precision. The extension compared simple rounding with clipping weighted by input statistics from all four passes. The confirmation retains the latter to isolate threshold effects within the available compute. The [300-problem study](EXTENDED_RESULTS.md) found 19/150 GSM8K answers correct at full depth for both BF16 and this INT4 version, versus 15/150 for simple rounding.
* **Halting.** Each pass runs 24 shared layers. The native gate accumulates the probability of exiting. The margin rule reads the gap between the two largest token scores. Both check after each pass and stop by pass four. Fixed depth runs only the requested passes. The original implementation can compute all passes before selecting a readout, so the instrumented path returns as soon as the chosen pass finishes.
* **Cache and timing.** Each greedy prediction recomputes the entire prefix. This avoids missing attention keys and values after an early exit. It makes long prompts expensive and limits conclusions about cached serving. Synchronized time covers tokenization through decoding, including projections and decisions. Setup, controller overhead and single-token probes are reported separately.
* **Comparison.** Full-depth BF16 minus full-depth INT4 measures quantization loss. Full depth minus early stopping at the same precision measures stopping regret. The confirmation separately tests a shared time limit and recalibration near the deployed transfer time. A fixed-depth lottery assigns requests in advance to two neighboring depths when a single depth cannot closely match cost. Identical policies reuse measurements.

### Label checks and monitoring

Preparation used OpenAI Codex workers to solve the [question-only sample](data/confirm/questions.jsonl) once. The recorded model IDs were `gpt-6.2-sol` (batches 1, 5, 8), `gpt-6.1-terra` (2, 4, 7) and `gpt-6-luna-codex` (3, 6). Exact hosted weight revisions are unknown. Their integer answers and rationales are in `data/confirm/check-*.tsv`. There were 18 disagreements with the published answers across 544 questions. Ambiguity and shared training data can cause correlated errors. The report also scores the published key and excludes disputed items in a sensitivity check. Reproduction uses these saved records and needs no hosted calls.

Each run records source fingerprints, device details, packed weights' digest, reference parity, coverage and termination. These are offline checks. There is no live deployment or production monitoring. The short numeric format, potential benchmark overlap and single GPU limit generalization. Changes to the checkpoint, kernels, cache policy or workload would need a fresh validation and calibration study.

## Separate ARC successor

The [successor protocol](arc2_protocol.md) adds two independently chosen stopping thresholds and a counterbalanced check of answer position. It keeps the same model, precision, data, cache policy and scoring. Its own supervisor includes the original charges. It verifies the original negative decision before any new run.

```text
Pinned ARC files -> arc2_data.py -> local stage inputs + data/arc2_audit.json
                                             |
arc2_budget.py -> arc2_study.py <------------+
                       |    arc2_checks.py checks resident inference
                       v
             original-order fit and validation traces
                       |    arc2_policy.py + arc2_selection.py
                       v
               frozen decision and schedule -> results/arc2/fit/
                       |                       + three rotated traces
                       |                       -> arc2_diagnostics.py
                only if admitted
                       v
             key-free test requests -> results/arc2/test/
                       |
             arc2_report.py + public keys -> results/arc2/test_summary.json
```

For example, validation item `Mercury_7014123` has key D. The audit flagged “Both a change” in option C as a possible reference to a letter. A manual check confirmed the phrase describes the science. One left rotation moves its correct option to C. The verifier checks the source text and key in both orders. The original order contributes to validation. The average over all four orders contributes to the diagnostic. A rotation cannot change the selected policy. [Replay checks](arc2_replay.py) enforce exact agreement between live predictions and traces. If either precision misses its validation target or INT4 has no distinct choice within budget, the supervisor keeps the test closed.

[Offline reconstruction](arc2_report.py) checks source and stage hashes, replays the timing order and recalculates selection from the logs. It writes the validation summaries and rotation contrasts regardless of selection. Only a successful selection produces a receipt tied to the frozen fit directory. The test supervisor requires that receipt. The scoring path joins historical test keys after test collection, replays all controls and uses [paired estimates](arc_stats.py) and [crossed predictions](arc_cross.py) to separate the precision and early-exit effects. The receipt guards against accidental reuse. Anyone with repository access can read the public benchmark keys.

The [successor results](ARC2_RESULTS.md) cover 3,000 held-out ARC questions. At four loops BF16 scored 90.17% and INT4 scored 86.87%. With the BF16 cutoffs, INT4 scored 81.70% at 82.48 ms. The distinct INT4 refit scored 81.77% at 82.18 ms. Both met the relative timing criterion. These numbers describe one checkpoint and the batch-one RTX 3070 setup.

## Testing frozen ARC thresholds on SciQ

The [SciQ protocol](transfer_protocol.md) asks whether rounding weights changes which questions get a third pass. It reuses the ARC checkpoint, code, calibration windows and two **already fitted** cutoff pairs. No SciQ score selects a policy. The original numerics and receipts stay unchanged.

```text
SciQ Parquet + ARC exclusions -> transfer_data.py -> source checks and panel IDs
                                               |-> private prompts       |-> local keys
ARC design + pinned weights ---------------------------|                        |
                                                       v                        |
                              transfer_study.py budgets and verifies stages     |
                                                       |                        |
                              transfer_measure.py runs debug, diagnostic, test  |
                                                       |                        |
                                     results/transfer/ frozen measurements       |
                                                       v                        v
ARC receipts -> offline allocation audit        transfer_report.py joins verified data
                               |                       |
                               +-> transfer_stats.py <-+
                                             |
                                    summaries and intervals
```

For example, if the first of four answers is correct, moving the contents left by one puts it fourth. Shifting the labels left by two displays C, D, A, B. Choosing B is now correct even though it appears last. Each validation question produces 16 presentations but contributes just one independent observation. Scoring the answer text with no labels provides a separate check on the evaluation format.

GPU work uses the same single-device, cache-free inference path. The second INT4 variant uses plain rounding with the original packed kernel. Comparing it with the recurrence-aware recipe tests sensitivity to the clipping rule. The controller times four INT4 policies on new test prompts. Traces supply the other depth readings. Offline checks reject altered inputs, missing measurements, invalid scores and disagreements between live requests and stored depth decisions. An interrupted run retains its partial files and charge. These are one-time research runs without a deployed service or continuous monitoring.

On the [900-question test](TRANSFER_RESULTS.md), BF16 stopped at two loops 376 times and INT4 stopped there 16 times at the same cutoffs. The transferred policy and fixed three-loop baseline produced identical choices. The ARC refit improved the score from 770 to 774. Plain rounding was limited to the separate 300-question diagnostic, where it showed a smaller change in early exits. The evidence covers this one checkpoint and these answer formats.

## GPU energy measurement

The [energy protocol](energy_protocol.md) reuses the ARC successor's checkpoint, packed weights and synchronized four-loop requests. The question is how much energy the GPU reports while processing a fixed workload. The two variants share a device with desktop applications. This setup cannot identify whole-machine or per-process energy, or the minimum memory for a standalone deployment.

```text
Frozen ARC inputs and debug traces        GPU energy counter and power fields
               |                                      |
energy_budget.py -> energy_study.py <----------- energy_meter.py
     CPU and wall limits  |      energy_design.py schedules paired requests
                          v
             results/energy/{probe,panel}/windows.jsonl
                          |
          energy_audit.py checks sensor and replay gates
                          |
      energy_report.py verifies frozen logs -> probe admission or stop
                          |
             energy_stats.py -> paired panel estimates
```

For example, a counter increase of 6,000,000 millijoules over 600 requests would be 6,000 joules, or 10 J/request. If 500 were correct the same window would cost 12 J/correct. These example readings are illustrative. Monitoring first runs on debug questions. Only a verified pass allows access to the prescheduled control panel. A failed check leaves the raw measurements and reason for stopping. All logs remain separate from the original accuracy and timing results.

The [initial probe](ARC2_RESULTS.md#what-the-energy-probe-established) recorded idle power variability of 7.27 W against a maximum standard deviation of 5 W. The verifier reproduced the negative decision. No panel receipt or per-model energy estimate was issued.

## From an ARC question to GPU energy

The [second energy study](energy2_protocol.md) asks whether four-bit weights can save energy for short or long prompts and whether the gate can choose which questions deserve more work. It reuses the same frozen ByteDance/Ouro-1.4B base checkpoint, tokenizer, PyTorch 2.11.0+cu128 and Transformers 4.54.1 on the RTX 3070. No additional model or hosted inference is involved. Both weight formats stay resident. The original failed study remains separate.

```text
Pinned ARC files + history -> energy2_data.py -> schedule metadata, masked prompts, separate keys
                                      |
                        energy2_design.py -> blocks and assigned depths
                                      |
energy2_budget.py -> energy2_study.py + energy_meter.py -> results/energy2/<stage>/
    caps and             |                                  traces, windows, charges
    watchdog             v                                              |
                 energy2_audit.py <-------------------------------------+
                          |
                 energy2_verify.py -> stop or admission for the next stage
                          |
                 observed stop -> energy2_diagnostic.py -> results/energy2/probe.svg
```

For example, the [manifest](data/energy2.json) assigns `Mercury_7114083` to session one. During calibration the runner reads its masked prompt and traces all four loops once per precision. A gate exit at three would run 72 layers. During evaluation each measured choice has to match the corresponding trace before scoring. A control assigns fixed depths from calibration costs without consulting the correct answers. The second session repeats the comparison on different questions. This checks whether one panel drove the result.

The GPU counter includes desktop activity. For illustration, a 6,000 J window with 600 requests and 500 correct answers costs 10 J per request and 12 J per correct answer. The second denominator charges the cost of wrong answers. A failed sensor or replay check blocks later stages, so the study can end without either estimate. The 45-second passive rest addresses the earlier clock transition while preserving the idle stability requirement.

The [observed stop](ENERGY2_RESULTS.md) came during the first synthetic load. The counter and integrated power disagreed by 134.31% against a limit of 5%. No new ARC question entered inference. The standalone diagnostic reconstructs the disagreement and checks the plot from the archived log. The paired inference routines in [energy2_stats.py](energy2_stats.py) have CPU fixtures. Scoring, key joining and plotting a model frontier remain conditional on a future valid study.

## Checking the energy measurement method

The [polling study](energy3_protocol.md) tests whether querying a GPU's energy counter more often changes its reported total. Phase A uses a steady synthetic load and idle periods. Phase B uses only the 12 archived debug prompts on the same resident ByteDance/Ouro-1.4B models, revision and software above. It reuses the four-loop and native gate paths. Neither phase scores an answer.

```text
energy3_plan.py -> blocked orders -> energy3_budget.py -> energy3_study.py
                       scoped watchdog and charges              |
                               energy3_meter.py + GPU <---------+
                                       |
                    results/energy3/{A,B}/windows.jsonl
                                       |
                     energy3_audit.py -> energy3_verify.py
                       |                     |
                energy3_stats.py       A receipt or stop
                       |
                B method decision
```

For example, a 5 Hz window has two cumulative energy reads plus approximately five observations of power per second. If a 30-second interval averages 100 W, its integral is 3,000 J. A counter difference of 2,900 J would give a 3.45% discrepancy. The verifier rebuilds measurements from the raw timestamps and checks the GPU, clients, frozen inputs and exact model replay. Phase B also asks whether doubling power sampling changes the result and whether the monitor slows inference. An inconsistency can reject the method. Agreement cannot prove physical accuracy without independent calibration.

In the [completed study](ENERGY3_RESULTS.md), frequent polling reduced the counter reading under both idle and loaded conditions. Switching to endpoint reads brought the two energy estimates within 2.57% in all monitored inference windows. The verifier rejected the method because two BF16 throughput changes exceeded 3% in absolute value. [The figure generator](energy3_figure.py) reads both decisions and reproduces [the plot](results/energy3/polling.svg) without touching the GPU. There is no path from this diagnostic to scoring the reserved questions.

## Checking a rented GPU before using the model

The [cloud protocol](energy4_protocol.md) first asks whether the rented GPU exposes enough information to attribute energy to our workload. This initial check uses no language model. It multiplies matrices for a few seconds. The A100 runs in a private Hugging Face Job with a pinned PyTorch image. Only the [admission script](energy4_admission.py) and the two historical meter modules travel with the job. The CLI uses local authentication. The command passes no secrets, prompts or answer keys to the container.

```text
Local operator      Private A100 Job                          Local operator
three files  -----> energy4_admission.py                     bounded job timer
                    |                                         |
                    +-- CPU usage from Linux cgroups          +-- cancel on deadline
                    +-- CUDA identity and matrix work
                    +-- energy3_meter.py timer -> A100Meter -> NVML
                    |
                    +-- JSON receipt -> private job log ----> assess(record) on CPU
                                                              |
                                                 reject or inspect isolation
```

A Linux cgroup tracks resource use by processes together. NVIDIA's Management Library (NVML) reports board energy, power, health and visible clients. The older meter filters out the current process. Here a second query preserves its unfiltered process list so we can check whether our own process is visible. For example, if the script has process ID 42 and sees an empty list during computation, the receipt fails even when energy readings look reasonable. A container can hide or translate IDs. That failure leaves isolation unresolved.

The script returns a JSON object with the raw record, an eligibility flag and reasons. It keeps observations from interrupted measurement windows where available. A rejection exits with status 2. Missing records also stop the study. A successful hardware check still requires independent review of isolation before the polling experiment.

The [revised screen](energy4_protocol.md#amendment-for-a-second-a100-assignment) records the two power readings separately. For example, status codes `[0, 3]` mean instantaneous power succeeded and the GPU does not support a one-second average. The latter is stored as null. An unsupported instantaneous reading still fails. The earlier receipt format continues to require both fields.

The [first A100 receipt](results/energy4/s0/admission.json) failed during initial GPU sampling. The [second receipt](results/energy4/s0b/admission.json) passed with instantaneous power available in all 44 observations. Each run manifest identifies the source, image and charge. The [report and CPU replay](ENERGY4_RESULTS.md) cover both outcomes. Neither screen used Ouro or Huginn.

For the [cloud polling crossover](energy4_protocol.md#phase-a-on-the-cloud), the job also receives the [schedule](energy3_plan.py) and [runner](energy4_polling.py). It repeats the screen, then alternates idle and synthetic work. For example, the fast mode asks for another energy reading after a 10 ms wait while the power timer targets 5 Hz. Each completed window goes to the private log in numbered, compressed pieces. A local decoder verifies the sequence before the original audit reconstructs the timing and energy comparisons. Missing pieces or failed integrity checks block inference. GPU power and energy can disagree without invalidating the collection itself.

The [A100 crossover passed](ENERGY4_RESULTS.md#phase-a-on-the-a100). For the next stage, [the packager](energy4_bundle.py) replays that result before assembling model code, public file hashes, label-free debug inputs and the existing 1.4B thresholds. The [inference job](energy4_inference.py) fetches the public files and verifies each digest before loading the checkpoint. It repeats the screen, checks resident weights and compares each implementation to the reference on that GPU.

For example, policy T applies the BF16 gate thresholds to INT4. For each debug prompt the job records its ID, exit depth, constrained option, top vocabulary token and elapsed milliseconds. The decoder compares those values with the untimed trace, checking time separately. The [analysis](energy4_validation.py) pools two counter-only windows within each block and policy, then compares 5 Hz and 10 Hz monitoring with that baseline. Incomplete logs, parity failures or a failed measurement criterion keep the 480 evaluation questions sealed.

The [first Phase B attempt](ENERGY4_RESULTS.md#phase-b-setup-failure) reached the dependency installation step and stopped before starting this runner. The original launcher assumed a writable system Python environment. The [corrected launcher](energy4_protocol.md#one-corrected-submission) installs wheels in a fresh directory inside the job. A CPU process verifies package locations and versions and checks that the runner loads without initializing CUDA. Failure stops the shell before the measurement process starts. The earlier job and its receipt stay separate.

In the [second attempt](ENERGY4_RESULTS.md#phase-b2-stopped-at-weight-verification), the installation and GPU screen passed. The [loader](arc_study.py) compares GPU tensor byte counts, packed projection counts and a digest of the packed values and associated scale and offset data with a frozen reference. The new record differed. The loader writes the weight record only after a match, so the [two recorded events](results/energy4/B2/events.json) contain the screen and the successful kernel checks, without the differing weight record. The shell returned an error before parity checks or timing. The separate diagnostic below saves both weight records before comparing them.

### Diagnosing a different packed model

The [packing diagnostic](energy4_protocol.md#targeted-packing-diagnostic) ends before parity or inference timing. It uses the same Ouro-1.4B checkpoint, BF16 activations and four-loop calibration over eight public WikiText training windows. [The runner](energy4_diagnostic.py) first checks that the local RTX 3070 reproduces the frozen confirmation audit and the activation totals for each recurrence. The private job receives code, hashes, training window references and the historical audit. It downloads the public sources and verifies the hashes before loading model code. It sends back an assignment screen, the observed and expected records, and the calibration vectors. The original equality gate still rejects any mismatch.

For example, the query projection in layer 0 takes 2,048 input channels. Each channel has a statistic computed from the squared activations. The quantizer uses those values to weight reconstruction errors when choosing how to encode each group of 128 weights. A different statistic can change the chosen scale, offset and four-bit codes. [The comparison](energy4_compare.py) checks the reference inputs before comparing each component. It then holds the RTX weights and quantizer fixed, changes the calibration vectors, and verifies the reconstructed tensors. The [verified substitution](ENERGY4_RESULTS.md#packing-diagnostic) reproduced all 168 packed projections and their scale and offset fingerprints. The upstream cause of the calibration differences remains open. The [run manifest](results/energy4/packing/run.json) pins the local and remote sources, analysis code, raw log, device records, substitution and spending.

### Deploying one calibrated model

[Phase B3](energy4_protocol.md#phase-b3-with-frozen-rtx-calibration) reverses the diagnostic. The [transfer code](energy4_transfer.py) verifies the old B2 package and adapts only its private copy. The original source files stay available for earlier replays. The [RTX vectors](results/energy4/B3/rtx.bin) are stored once per unique hash. A projection name selects a vector through the frozen inventory. The loader checks the source matrix, vector length and content and the sequence of calibration tokens. Both packing and the independent real-activation test must attest to the same inputs.

For the first query projection, the A100 must receive the same 2,048 calibration values as the RTX. Before measurement, the loader saves the observed weight record, compares it with the original reference and verifies model behavior on the 12 debug prompts. A failed check stops the job. The local replay verifies both receipts before evaluating monitoring effects. No change is made to the inference policies or the energy estimator.

Both [command formats](ENERGY4_RESULTS.md#frozen-calibration-preflight) exceeded the provider's request size limit before job creation. The [approved transport](energy4_protocol.md#private-calibration-mount) puts only the 1,130,496-byte file in a temporary private Hugging Face bucket. The host verifies a download and mounts it read-only. The command carries code, debug inputs and fingerprints. The container receives no account credentials. The launcher verifies the file before model download, then the quantizer and activation check verify it independently. This eliminates a dependency on repeating A100 calibration. It introduces temporary storage, so the host verifies the included allowance first and removes the bucket after the job.

```text
RTX 3070 frozen vectors → private bucket → read-only /mnt/calibration/rtx.bin
                                                      ↓
Pinned code + fingerprints → loader → weight audit and activation checks
                                                      ↓
                            private log ← eligible debug measurement windows
                                  ↓
                         local replay and billing check
```

The [A100 deployment](ENERGY4_RESULTS.md#frozen-rtx-calibration-on-the-a100) matched the original packed weights, passed all 168 activation checks and completed 80 timed windows. The host verified the temporary bucket was gone. The [CPU replay](ENERGY4_RESULTS.md#reproduce-the-a100-rejection) rejected a group with a 6 °C spread in starting temperatures against the preset 4 °C limit. The cloud job can finish successfully while the experiment fails validation. The [decision](results/energy4/B3m/decision.json) records that failure separately from the [provider receipt](results/energy4/B3m/run.json). The [diagnostics](results/energy4/B3m/diagnostics.json) retain all 20 groups and compare monitoring modes only. The 480 held-out questions remain sealed.

## GPU memory across four base models

How much memory does each model occupy while ready to answer a short question? The [local pilot](residency_protocol.md) uses one fresh process per checkpoint so that the previous model's memory reservations disappear. All weights stay on the GPU in BF16, a 16-bit floating-point format. ByteDance Ouro repeats the same layers four times. Alibaba Qwen uses a conventional stack of layers. IBM Granite routes each token to selected experts but keeps all experts in memory. TII Falcon-H1 combines attention with layers that track a running state.

**Data flow for the local comparison**

```text
Pinned SmallMath file → date, level and ID checks → 37 questions ──┐
                                                                 ↓
Verified model files → local model and tokenizer → two warmups → two timed passes
                                                                 ↓
PyTorch and nvidia-smi → GPU memory measurements ───────────→ per-model JSON
                                                                 ↓
Official integers → CPU grading and paired comparisons ─────→ summary.json
```

The [manifest](data/residency.json) identifies the exact checkpoints, tokenizers, source dates and file hashes. [The runner](residency.py) uses Transformers and the pinned Ouro implementation. It sends only the question and three fixed examples to the model. For example, the unscored warmup asks about 17 boxes of four pencils. A continuation of ` 068` followed by a newline would parse as 68. On a measured question the runner saves the token IDs, first line, stopping reason and times for each pass. The CPU grader checks the repeated output, looks up the official answer by ID and counts the question once. A malformed answer counts as wrong. A file mismatch, missing question or inconsistent repeat invalidates the run.

Each model recomputes the prefix for every token. This removes the need to match different cache implementations and limits the comparison to short uncached requests. The [results](RESIDENCY_RESULTS.md) give the measured memory, accuracy and latency for each checkpoint and explain the impact of Falcon's fallback implementation. The [receipts](results/residency) record memory, temperature and clock snapshots before and after the passes. No hosted inference or online monitoring is involved.

## Comparing loop depths across six domains

The [successor study](domains_protocol.md) asks what a second, third or fourth pass buys in quality and time while Ouro's weights stay resident. The previous pilot used the last pass for every prediction. Here we limit the number of passes before calling the model. The other checkpoints provide comparison points at their native depths. All inference runs locally in BF16 without a cache.

**Inputs, measurement and decisions**

```text
Six verified public files → grouped rows → fixed development and test IDs
                                                  │
  Four model pins → seven separate processes ← development IDs
                              ↓
             Per-question scores, memory and times
                              ↓
          CPU validation → development decision
                              ├─ below threshold → preserve unused IDs
                              └─ eligible → held-out runs → paired report
```

1. [Data preparation](domains.py) reads [pinned Parquet and JSONL files](data/six_sources.json), validates hashes and recreates [the panel](data/six_panel.json). The same row IDs go to all seven configurations. Questions sharing a source or duplicate key are sampled once. The length check uses each tokenizer. Long documents use overlapping windows, with each token scored once.
2. [The supervisor](domain_study.py) starts a fresh process per configuration and enforces one deadline for the phase. The [measurement process](domain_measure.py) verifies [model and tokenizer files](data/residency.json). It uses the pinned ByteDance Ouro-1.4B at one through four loops, Qwen2.5-1.5B, IBM Granite 3.0 1B A400M and TII Falcon-H1-1.5B-Base. Selecting an early readout alone would still run all four loops. We check that each depth executes the intended layers and gives the same logits as the reference readout within tolerance.
3. For example, the synthetic warmup asks about 17 rows of four pencils. We score each candidate as a continuation. If the model assigns the highest summed log probability to 68, its prediction is index zero in that list. The warmup contributes no score. For a measured math problem the runner stores the prediction, all four scores, token and call counts and elapsed time. The grader compares the index with the key. Other tasks predict a conclusion, a yes/no answer, a story ending or a literal program output. The runner never executes benchmark programs. For continuous text the grader divides the total bits needed to predict the text by its byte count.
4. [CPU replay](domain_report.py) checks the inputs, order, repeat measurements and timing evidence before computing paired differences. An invalid measurement stops publication of a score. A low development score can leave a task out of final evaluation. The frozen decision is checked again before each test process. GPU process snapshots come from `nvidia-smi` between tasks. PyTorch records allocation peaks. Neither represents an exact board-wide peak in production.

The [results and limitations](DOMAINS_RESULTS.md) distinguish development from held-out measurements and list the hardware, software and scoring differences. [Raw receipts](results/domains) support offline checks without a hosted evaluator. There is no online service or continuous monitoring.
