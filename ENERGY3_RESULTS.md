# Querying the GPU energy counter changed its readings

**Frequent reads reproduced the earlier energy discrepancy.** When we read the RTX 3070 energy counter only at the start and end of a steady load, it implied 124.76 W. Integrating power samples gave 124.76 W too. When we queried the counter repeatedly with a 10 ms wait, it implied **53.01 W** for essentially the same work rate. Sampled power averaged **124.96 W**.

**The proposed measurement method still failed validation on Ouro.** Every monitored inference window passed the energy agreement check. Two BF16 throughput changes exceeded the preset 3% limit. We stopped after validation. The 480 reserved questions remain unused, so this study leaves the accuracy–energy trade-off open.

![With fast polling, the counter reported 11.91% of integrated power at idle and 42.42% under load. During inference two BF16 throughput changes fell outside the three percent band.](results/energy3/polling.svg)

## Phase A. Isolating the effect of polling

The [previous study](ENERGY2_RESULTS.md) changed workload and counter polling together. During the synthetic load, the counter reported 57.32% less energy than the integral of sampled power. The earlier report expresses the same difference as 134.31% using the smaller counter value as the denominator.

We [registered the crossover](energy3_protocol.md) before collecting either phase. Across four randomized blocks we switched the counter query pattern while repeating the same idle and loaded conditions. The load repeatedly multiplied two 4,096-square BF16 matrices using the same input. Each condition had four 30.1-second windows. We waited 45 seconds at idle or ran the workload for 45 seconds before each group. The three monitored modes all targeted five power observations per second. In the other mode we took only the boundary readings and health checks.

| State | Interior counter reads | Actual reads/s | Counter W | Integrated W | Counter deficit | Matrix products/s |
|---|---|---:|---:|---:|---:|---:|
| Idle | None, monitor off | 0 | 32.11 | — | — | — |
| Idle | None | 0 | 32.12 | 32.17 | 0.15% | — |
| Idle | 1 s wait | 0.99 | 30.70 | 32.03 | 4.16% | — |
| Idle | 10 ms wait | 76.89 | 3.91 | 32.85 | **88.09%** | — |
| Load | None, monitor off | 0 | 124.84 | — | — | 257.18 |
| Load | None | 0 | 124.76 | 124.76 | <0.01% in magnitude | 257.28 |
| Load | 1 s wait | 0.96 | 123.15 | 124.54 | 1.11% | 257.10 |
| Load | 10 ms wait | 66.15 | 53.01 | 124.96 | **57.58%** | 257.22 |

Watts here are total joules divided by total measured seconds. Counter deficit is one minus counter joules divided by integrated joules. A positive number means a lower reading from the counter. The wait begins when a counter query returns. Query duration and other observations explain why the effective rates differ from the requested ones. The controls with monitoring off have no interior power samples.

### Does one window drive the finding?

| Counter deficit by block | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Load, endpoints | −0.28% | +0.27% | −0.18% | +0.18% |
| Load, 1 s wait | 1.21% | 0.85% | 1.21% | 1.18% |
| Load, 10 ms wait | 57.85% | 58.71% | 56.80% | 56.96% |
| Idle, 10 ms wait | 88.18% | 86.86% | 88.87% | 88.44% |

All four loaded blocks reproduced the large deficit. Aggregate work rates across the four modes differed by less than 0.1%. The larger idle deficit rules out applying one empirical multiplier to both states. The controlled intervention implicates the query pattern on this machine. It cannot locate a fault in hardware, firmware or the driver.

[Dauner et al. at HotCarbon 2026](https://hotcarbon.org/assets/2026/paper-46.pdf) reported a related polling effect on other consumer GPUs. Our result extends the observation to this RTX 3070 and driver combination. Both signals come from the same device. Agreement at endpoints cannot establish either signal's physical accuracy.

[Phase A observations](results/energy3/A/windows.jsonl) · [Summaries and individual windows](results/energy3/A/decision.json) · [Offline receipt](results/energy3/A-verified.json)

## Phase B. Testing the method on actual inference

We ran **21,168 measured requests on 12 debug prompts**. Each prompt asks the model to choose one letter. The 48 inference windows cover four blocks, four policies and three monitoring settings. Every measured choice, loop count and unrestricted token winner matched the corresponding [debug trace](results/energy3/B/debug-traces.jsonl). Repeated prompts provide timing observations, with no new independent evidence of accuracy.

Both [Ouro-1.4B variants](results/energy3/B/weights.json) stayed resident. The original BF16 and packed INT4 variants used either four loops or their respective historical native thresholds. Each window ran for at least 33 seconds and ended after a whole pass through the 12 prompts. In all settings we read the cumulative counter only at the boundaries. The monitored settings sampled instantaneous power at 5 or 10 Hz. The primary estimate integrates the 5 Hz samples.

| Policy | Requests across modes | Worst energy disagreement | Change in J/request at 10 vs 5 Hz | Throughput at 5 Hz vs off | Throughput at 10 Hz vs off |
|---|---:|---:|---:|---:|---:|
| BF16 four loops | 4,800 | 2.56% | +1.53% | +1.44% | **+3.09%** |
| INT4 four loops | 4,116 | 0.60% | −0.16% | +0.88% | +0.93% |
| BF16 native | 7,008 | 1.23% | −0.90% | **−3.86%** | −1.86% |
| INT4 native | 5,244 | 1.18% | +0.96% | −1.05% | −1.83% |

We required at most 5% absolute disagreement relative to counter energy in every monitored inference window and less than 2% change in aggregate joules per request when doubling sample frequency. Both checks passed.

The [throughput rule](energy3_protocol.md#phase-b-validation-under-inference) requires an absolute change below 3% for **each** monitored setting versus off. We computed throughput as total completions divided by total time within a policy and mode. BF16 fixed-four throughput rose from 11.80 to 12.16 requests/s at 10 Hz. BF16 native fell from 17.89 to 17.20 at 5 Hz. The positive change also counts as a failure. Both settings exceeded the limit in three of four blocks individually. The design cannot separate all monitoring effects from ordinary variation in host scheduling or background activity.

### Energy estimates for diagnosing stability

These measurements describe the repeated debug workload. They do not establish a deployment cost, savings per correct answer or a validated estimate for the reserved panels.

| Policy | Counter only, J/request | Integrated at 5 Hz, J/request | Integrated at 10 Hz, J/request |
|---|---:|---:|---:|
| BF16 four loops | 7.485 | 7.372 | 7.485 |
| INT4 four loops | 12.564 | 12.553 | 12.533 |
| BF16 native | 4.907 | 5.015 | 4.969 |
| INT4 native | 9.558 | 9.502 | 9.593 |

At 5 Hz, the INT4/BF16 ratio was 1.703 for fixed four loops and 1.895 with the respective native gates. The sample coefficients of variation across four block ratios were 1.84% and 1.83%. All half-run, 10 Hz and counter-only ratios were within 5% of their corresponding 5 Hz ratios. This stability check passed. The native comparison also includes differences in stopping depth.

**Overall decision — failed.** No condition was dropped, no threshold was relaxed and no new run replaced the failed result. A useful next validation would compare repeated identical unmonitored streams against randomized monitored pairs to estimate ordinary throughput variation. That requires a new protocol.

[Phase B observations](results/energy3/B/windows.jsonl) · [All checks and block ratios](results/energy3/B/decision.json) · [Setup times](results/energy3/B/device.json)

## Scope and reproduction

These are gross GPU readings from one shared desktop [RTX 3070 on driver 595.112.07](results/energy3/B/identity.json). Background graphics contribute. CPU, RAM and mains losses are outside the measurement. The off setting can miss activity between endpoints. Four blocks and one session per phase provide limited information about longer-term drift. No external meter was used.

| Phase | GPU-wall seconds used / cap | CPU core-seconds used / cap |
|---|---:|---:|
| [A](results/energy3/A/budget.json) | 1,327.32 / 1,800 | 736.12 / 1,800 |
| [B](results/energy3/B/budget.json) | 2,001.76 / 3,000 | 1,858.73 / 3,300 |
| Both phases | 3,329.08 / 4,800 | 2,594.85 / 5,100 |

Including both earlier probes, the supervised energy studies used 3,593.43 GPU-wall and 2,708.16 CPU core-seconds. A separate 3,600 CPU-second allowance covers offline work. No paid compute was used.

Follow the [environment setup](README.md#reproduction). These commands check [A](results/energy3/A/freeze.json) and [B](results/energy3/B/freeze.json) on CPU without running inference. The A command exits 0. The B command replays both phases, reports the two throughput failures and exits **2**. This expected scientific rejection is separate from the successful execution recorded by the supervisor. The figure command checks the plot against the saved summaries.

```sh
.venv/bin/python energy3_verify.py A
.venv/bin/python energy3_verify.py B
.venv/bin/python energy3_figure.py
```
