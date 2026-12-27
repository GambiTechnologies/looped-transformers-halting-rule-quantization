# When does packing weights save energy?

## Decision before measurement

On one RTX 3070, does INT4 reduce GPU joules per single-letter ARC answer at four loops? The primary population is short prompts. Test long prompts separately. A second question asks whether Ouro's native gate spends an energy budget more effectively than a fixed-depth lottery. Only a demonstrated saving and accuracy loss make recovery of that loss meaningful.

This is a new experiment after the [original negative probe](ARC2_RESULTS.md#what-the-energy-probe-established). Historical latency suggested greater potential on short prompts. Approximate short and long power ratios for break-even are 1.009 and 0.576 respectively. Those calculations require new measurements. No hardware changes, new training, kernel substitutions, cached decoding, synthetic length interventions or paid compute.

Use the [pinned ARC successor](arc2_protocol.md) at revision `b1ebbe8`. Keep the tokenizer, prompt, output boundary, resident eager implementation and [energy instrumentation](energy_protocol.md) fixed. ByteDance/Ouro-1.4B at `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` processes one prompt at a time. INT4 means group-128 W4A16 on 168 projections with the original recurrence-aware calibration. Keep BF16 activations, embeddings, norms, gate and output head. No KV cache or missing positions. Read the highest logit among the four answer letters at the selected loop. Report the unrestricted winner for replay. This endpoint cannot establish a saving for free generation or other deployment stacks.

## Sampling and masking

Run [the exporter](energy2_data.py) on pinned ARC Parquet files. Reproduce the old manifest, eligibility filters, four distinct answers, at most 224 tokens and the token IDs 330, 389, 340, 422 after the answer prefix. Check the key against the original option text and position. Exclude all 5,562 earlier items by ID, normalized question and prompt digest. Remove both new sides of a word-trigram Jaccard match ≥0.90 among candidates and remove matches to history. Use separate named streams from seed 23123. Draw without replacement before any outcomes. Stop if any quota fails.

Each session has 120 short (≤49 tokens) and 120 long (≥80) items. Within each band use 60 development Easy, 30 development Challenge, 20 test Easy and 10 test Challenge. Development combines training and validation. Do not use middle lengths. Panels are disjoint. The [manifest](data/energy2.json) records source, difficulty, length and prompt hashes. Separate local exports hold prompts and keys. Only join after both sessions and all checks freeze. This is procedural masking on public questions. Source errors, topic differences, pretraining exposure and selection on historical timings limit generalization. Session and panel effects are confounded. Length is observational.

## Frozen paths

| Arm | Computation |
|---|---|
| A and B | BF16 and INT4 at four loops |
| F | BF16 with the historical BF16 native thresholds |
| D2 and D3 | INT4 at two loops (calibration only) and three loops |
| H | INT4 with the historical refitted native thresholds |
| M | INT4 with a fixed depth assigned independently of the model's answer and stopping decision |

Use the [frozen thresholds](results/arc2/fit/design.json) verbatim. Compare cumulative gate mass with the threshold using ≥ at loops two and three. Suppress exits at one and force a choice by four. Collect a four-loop trace for both precisions once per new item outside the energy windows, during calibration for session one and during session two for its own panel. No calibration of weights or thresholds on these questions.

1. Probe using the 12 existing debug prompts alone. Check monitoring overhead in adjacent pairs of 1,008 calls in A on/off, H on/off, F off/on and B off/on order.
2. Calibrate costs on panel one without keys. Run two reversed blocks of D2, D3, B and H in both bands. Use aggregate joules divided by completed requests. Require D2 < D3 < B and H bracketed. If H is within 2% of D3, assign M to D3. Otherwise choose the two adjacent bracketing fixed depths with high-depth probability (H − low)/(high − low) in cost units. Round high counts to nearest, ties up, separately by panel, band, source and difficulty. Shuffle IDs within each cell. Freeze the assignment before evaluation, measure it live even for pure D3 and never rematch. Unresolved calibration skips only M in that band. Report the expected lottery accuracy from traces as a sensitivity.
3. Evaluate session one and then session two. Each has four complete blocks of both bands and all available arms. Balance short-first twice each way, A/B and H/M adjacent with both orders twice per band per session. Rotate positions with the two pairs opposite, also balancing B/H order. Shuffle questions per band and block. Use the same permutation across arms and repeat complete passes.

[Schedule digests](data/energy2_schedules.json) cover both branches before the probe. Use the longer branch only for a worst loaded counter gap above 0.30 s. The ordinary calibration counts are 960 for D2 and 720 otherwise. The longer schedule raises short D2 to 1,440 and short D3 and H to 960. Evaluation uses 600 per window or 720 on the longer schedule, raised there to 960 for F and for short H, M and D3.

## Instrument validation and stop rule

Preserve the [original gates](energy_protocol.md#instrument-validation-before-panel-access), with the following scheduled changes. Rest passively for 45 seconds before **each** 30.1-second idle observation and before each 21-second transition burst. The old eight seconds allowed a clock transition inside the first idle measurement. Do not alter desktop clients or clocks. Run 24 debug traces, 600 alternating debug conditioning requests and 120 same-arm debug calls immediately before each stream. M uses its first 120 assigned depths on the cyclic debug IDs. Keep load, calibration, setup, traces and conditioning outside the measured streams and inside the resource account.

Check the GPU identity, driver, enforced power limit, allowed clients, parity against historical debug outputs (logit tolerance 0.001), packed digest, layer counts and all 168 real-activation checks (relative error <0.02). Require exact replay of option, depth and unrestricted winner. Keep idle utilization ≤5%, idle SD ≤5 W, idle drift ≤5 W, temperature ≤80°C and paired evaluation start temperatures within 4°C for adjacent A/B and H/M. Require the final two conditioning temperature means within 2°C. No new client or thermal slowdown. Require loaded power >20 W above idle, counter gap ≤0.5 s, onset lag ≤2.5 s, lead duration ≥2× lag and settled power agreement within 5%. Every request stream lasts ≥max(30 s, 100× gap). Bound monitor perturbation at 3% duration and 5% energy. Require the time-weighted instantaneous power integral within 5% of counter energy during monitored streams and transitions. These related sensors cannot detect all systematic bias.

Use the synchronized gross NVML energy counter difference in joules for complete streams including tokenization, output projection, halting, decoding, synchronization, pacing and in-memory observations. This includes background graphics and excludes host and mains energy. Save raw brackets, telemetry and observations. The first failed gate stops collection. Keep the failed window, audit and charges. No retry, waiver, window deletion or threshold revision. Scientific rejection returns exit 2 from the offline verifier and issues no admission. An execution error leaves the stage unusable. A failed probe supports only an instrumentation audit.

## Inference after successful collection

Use eight paired blocks per band for energy and 240 unique paired questions per band for accuracy. Repeated requests provide no new independent questions. Allocate the 0.05 familywise error budget equally to two two-sided fixed-four comparisons and two one-sided ordered allocation/recovery families. The analysis is conditional on this hardware, code and workload.

* Estimate short and long R = total B joules / total A joules (equal counts) and report long R / short R descriptively. Invert paired contrasts B − rA on J/request. Center within session by order, pool with four residual degrees of freedom and use the grand mean and standard error with eight pairs. Assume independent approximately normal contrasts and common within-cell variance. Use t = 4.314656 for 98.75% intervals and 3.495406 for one-sided 98.75% limits. Require the complete two-sided interval below one for saving, below 0.95 for material saving, above one for higher consumption. Require direction consistent by session, order, leaving out each block, integrated power and subtraction of mean bracket idle watts × duration. Treat contradictions and unbounded intervals as unresolved.
* First test H vs M in each band independently of fixed-four savings. Require both one-sided energy limits and sensitivity ratios inside [0.95, 1.05] and a positive paired accuracy lower bound. Report the stricter energy upper limit ≤1 separately. A 5% match permits additional spending. Next require fixed-four saving, positive A − B accuracy lower bound, H/B energy upper limit ≤1 and positive H − B accuracy lower bound to claim recovery. Practically complete recovery additionally requires the H − A lower bound above −0.02. Require directional replication across sessions. Report components even if earlier tests block a claim.
* Use 10,000 seeded paired question resamples within session, source and difficulty. Report absolute accuracy, discordances, exact two-sided McNemar, one-sided lower limits and descriptive intervals. With fewer than five wins or losses also require a conservative lower bound from simultaneous Bernoulli tail bounds on win and loss rates (Chernoff inversion with half the one-sided alpha each). Accuracy assumptions include independent questions. At 4–10% discordance the approximate detectable gain at 80% power is 4–6.3 percentage points. Smaller changes can remain unresolved.
* Report total gross joules per completed request and per correct completion, including energy spent on mistakes. Leave J/correct undefined for no successes. Provide fixed-panel limits and a paired block/question resampling sensitivity. Report latency, mean power × time, exit histograms and crossed-depth replay. Plot the empirical accuracy versus J/request frontier with uncertainty and J/correct contours. Avoid attributing the entire effect to the gate or extrapolating to other hardware.

## Budget and reproduction

Charge the original 81.42 GPU-wall and 42.99 CPU seconds. Reserve 3,600 CPU seconds for offline preparation, checks and analysis including the earlier offline allowance. Earlier supervised ARC runs belong to the earlier account. No paid resources. Use one fresh systemd scope per stage and a process-group watchdog with 20/30 s settlement margins. Stage reservations are single use. Do not proceed with any unsettled reservation.

| Stage | Calls ordinary / longer | Wall / CPU caps in seconds | Setup and rests in forecast |
|---|---:|---:|---:|
| probe | 9,648 / 9,648 | 2,600 / 2,800 | 420 |
| cal | 15,504 / 17,424 | 4,400 / 4,650 | 350 |
| session1 | 35,184 / 45,744 | 10,700 / 11,200 | 350 |
| session2 | 35,664 / 46,224 | 10,700 / 11,200 | 350 |

Use the larger of 220 ms or 1.3× the maximum historical and observed active wall time per call, plus allowances. Bound CPU by the greater of 105% of the wall forecast or the corresponding CPU calculation with a 120 ms floor. Maximum charges including reserves are 28,481.42 GPU-wall and 33,492.99 CPU seconds within the respective 36,000-second caps.

Follow [local setup](README.md#reproduction) and reconstruct the original audit. The following commands rebuild masked inputs and check schedules. Run GPU commands only on a fresh, authorized study path with no existing stage directories. Preserve archived results. Verify existing stages on CPU using just the last command with the desired stage name. Each transition requires offline reconstruction and a matching receipt.

```sh
.venv/bin/python energy_report.py probe
.venv/bin/python energy2_data.py
.venv/bin/python energy2_audit.py
.venv/bin/python -m pytest -q
# STAGE takes probe, cal, session1, session2 in order, conditional on admission
systemd-run --user --scope --quiet .venv/bin/python -u energy2_budget.py "$STAGE"
.venv/bin/python energy2_verify.py "$STAGE"
```
