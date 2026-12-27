# Does querying the counter change the reported energy?

## Question and scope

The [second probe](ENERGY2_RESULTS.md) combined an idle period with two energy queries and a synthetic load with 1,400 extra queries. That comparison changed both workload and sampling. The counter gave 57.32% less energy than integrated power on the loaded window. Using the counter as denominator gives the registered 134.31% discrepancy. Preserve both earlier studies and their decisions.

[Dauner et al.](https://hotcarbon.org/assets/2026/paper-46.pdf) observed sampling-dependent counter deficits on other consumer GPUs. Frequent identical values alone do not explain a biased end minus start difference. Our hypothesis is that the query pattern affects the reported total on this RTX 3070. The alternative includes a discrepancy that persists with only endpoint reads, sensor lag or workload-dependent error. This study validates a measurement method. It cannot calibrate absolute energy against a physical reference, isolate one process from the desktop, or measure mains electricity.

## Before collecting either phase

Freeze this protocol, both [schedules](energy3_plan.py), recorded inputs and analysis code before Phase A. Use the same board, driver, power limit and client rules as before. Leave clocks and other applications alone. Seed all streams with 23123 and distinct names. Store the Git revision and hashes in each single-use phase directory. No training, tuning, model comparison on new data or access to the 480 reserved questions for inference or scoring.

Bracket a synchronous workload with two NVML cumulative energy reads. Use their host monotonic midpoints and divide the millijoule difference by 1,000. Log query widths and all intermediate observations including repeats. All modes take endpoint health samples immediately outside the counter brackets. The off mode takes no interior observations, so it can miss transient health events. Monitored windows also record client IDs, temperature, utilization, clocks, limit, event reasons and power fields 186 (instantaneous) and 185 (one-second mean). Preserve the [NVML timestamps, types and latency](https://docs.nvidia.com/deploy/nvml-api/latest/api/structnvmlFieldValue__t.html). Time-weight instantaneous watts with linear interpolation and trapezoids clipped to the counter midpoints. Never substitute the smoothed field, rescale the counter, or infer independent calibration from agreement.

Reconstruct the exact registered order and achieved rates. Require power sample counts per second within 10% of target, gaps ≤1 s while monitored and ordered positive windows with counter boundary widths below 0.1% of duration. Check counter monotonicity and absence of unintended queries. Reject any new observed GPU client, change in limit, thermal slowdown or temperature above 80°C. Preserve failed readings and charges. No dropping or repeating failed windows. An integrity failure stops the run. Scientific comparisons use the complete blocked observations, so a treatment's own disagreement is recorded.

## Phase A. Polling experiment

Four blocks each have one idle and one loaded group. Balance which comes first twice each way. Precondition for 45 seconds at the group's workload. Run four consecutive 30.1-second windows in randomized Williams order so every mode occupies every position and precedes every other mode once per state. Use the same 4096-square BF16 matrix multiplication as the earlier probe, synchronizing every eight operations. Log completed matrix products. Do not load Ouro in this phase.

| Mode | Interior power target | Interior counter calls |
|---|---:|---|
| off | none | none |
| hz5 | 5 Hz | none |
| slow | 5 Hz | wait 1 s after each call |
| fast | 5 Hz | wait 10 ms after each call |

The power timer runs on a separate deadline within the sampling thread. Calls take time. Report actual rates and repeated values. Require 0.8–1.1 reads/s for slow and 20–105 for fast. Compare total counter joules / total elapsed time in all four modes. For monitored modes compare the analogous integrated watts and signed deficit 1 − counter joules / integrated joules. Show each block and compare fast with hz5 while checking throughput, power and idle response. Report heterogeneity, clock changes and the descriptive nature of four replicates. A difference that tracks counter queries with little movement in sampled watts and work rate supports a read-frequency effect. It cannot identify a firmware mechanism or which sensor is accurate.

[Offline verification](energy3_verify.py) must reconstruct a complete Phase A before Phase B. Only completeness and integrity govern this transition. Phase B independently tests the prespecified endpoint-only method under real inference even if the hypothesis about fast polling fails.

## Phase B. Validation under inference

Use the [frozen Ouro implementation](energy2_protocol.md#frozen-paths), original 12 debug prompts and original native thresholds. Keep both precisions resident, batch one, eager, no KV cache, synchronized tokenization through letter decoding. A and B are BF16 and INT4 fixed four, F and H their respective historical native policies. Check the old packed digest, kernel and logit checks, executed layers and 168 activation errors below 0.02. Collect 24 debug traces. Every measured depth, restricted choice and unrestricted winner must exactly match replay.

Use 30.1-second idle brackets, each after 45 seconds of rest, utilization ≤5%, instantaneous SD ≤5 W and counter power drift ≤5 W. Condition with 600 alternating fixed-four debug calls and require the final two 15-second temperature means within 2°C. Each block contains all four arms in balanced randomized order. For each arm run 120 same-arm lead requests taking at least five seconds, then three consecutive windows with only endpoint counter calls. Use off, hz5 and hz10 (10 Hz power). Balance each mode pair both ways within each chronological half by reversal. Four repetitions cannot make three positions exactly uniform per arm. Rotate mode positions across arms. Require starting temperatures within 4°C inside each triplet. Require load above initial idle by >20 W. Run at least 33 seconds and always finish the current 12-prompt cycle. Include all completed requests, synchronization and in-memory logging. Exclude disk writes, setup, warmup and conditioning from measurement. Charge them to the budget.

The [method passes](energy3_stats.py) only if **all** of the following hold.

1. Every monitored inference window agrees within 5% using |integral / counter − 1|.
2. Per arm, the absolute relative change in integrated joules per request from 5 Hz to 10 Hz is strictly below 2%. Use total joules divided by total requests at each frequency.
3. For each arm, monitored throughput at each frequency differs from off by strictly less than 3%, using aggregate requests divided by aggregate seconds.
4. For fixed-four B/A and native H/F, the sample coefficient of variation of four block ratios of 5 Hz joules per request is ≤5%. Both chronological half ratios, the 10 Hz ratio and the off counter ratio must each be within 5% of the full 5 Hz ratio.

These are engineering repeatability checks. Four time blocks and twelve repeated prompts cannot establish generalization or a benefit to INT4. Report every failure. A scientific rejection returns exit 2 during reconstruction. There is no Phase C authorization or automatic continuation.

## Resource accounting and reproduction

Count prior supervised usage of 264.35 GPU-wall and 113.31 CPU core-seconds and the existing 3,600 CPU-second offline reserve against the 36,000-second ceilings. The fresh scope caps are 1,800/1,800 s for A and 3,000/3,300 s for B (GPU wall/CPU). Retain 20/30 seconds for termination. A schedules 1,323.2 s before setup and overhead. For B, 48 windows at 33 s plus at most one extra cycle each, 1,920 leads, 600 conditioning calls and 24 traces at an illustrative 220 ms per call, 150.2 s for idle and rest and 120 s for setup give roughly 2,541 s. Actual calls can vary. The watchdog takes precedence. No paid resources.

After [setup](README.md#reproduction), verify each archived phase on CPU with its verification command. On a separately authorized fresh run execute in order and stop on rejection. The supervisor refuses existing phase directories.

```sh
systemd-run --user --scope --quiet .venv/bin/python -u energy3_budget.py A
.venv/bin/python energy3_verify.py A
systemd-run --user --scope --quiet .venv/bin/python -u energy3_budget.py B
.venv/bin/python energy3_verify.py B
```
