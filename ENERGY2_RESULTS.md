# GPU energy audit on the RTX 3070

**We cannot tell whether quantization saved energy.** The GPU passed the new idle check. During a 21-second synthetic workload, two ways of measuring GPU energy disagreed by **134.31%**. The [protocol](energy2_protocol.md#instrument-validation-and-stop-rule) allowed 5%. We stopped before measuring either model's energy per answer.

The [earlier inference study](ARC2_RESULTS.md#is-quantization-cheaper-here) still supports two separate findings. Packing weights reduced model-state size by 63.1%. On the 600-question control panel, four-loop INT4 took 32.1% more time per correct answer than BF16. Neither measurement establishes a change in electricity use.

## What failed

We used the cumulative GPU energy counter and independently calculated the area under the sampled power curve over the same time interval. Both signals come from the same device. The discrepancy is the absolute difference divided by counter energy.

| Window | Duration | Counter | Integrated power | Discrepancy |
|---|---:|---:|---:|---:|
| Resident idle | 30.10 s | 997.26 J | 998.25 J | 0.10% |
| First matrix multiplication burst | 21.01 s | 1,104.44 J | 2,587.81 J | 134.31% |

![The two energy traces diverge throughout the load check. Integrated power reaches 2,588 J while the counter reaches 1,104 J.](results/energy2/probe.svg)

In the [first study](ARC2_RESULTS.md#what-the-energy-probe-established) idle power varied by 7.27 W after eight seconds of rest. We registered a 45-second rest for this follow-up. The standard deviation over all 151 new idle samples was 0.11 W, below the same 5 W limit. The memory clock stayed at 810 MHz during that window. This single comparison cannot isolate the effect of the longer rest.

Under load the counter updated with a maximum gap of 0.107 s and the response lag was 0.643 s. Counter power over the final five and fifteen seconds agreed within 0.95%. Even so, the two energy estimates diverged. **A stable counter can still fail the consistency check.**

As a diagnostic after the stop, we compared both signals over the final 15.003 s, starting at the counter reading nearest 15 seconds before the end. The counter implied **52.52 W** while integrated instantaneous power implied **125.53 W**. The time-weighted one-second average power field gave 125.49 W there. The discrepancy therefore persisted well after the initial rise. The two power readings are related. We have no independent meter to establish which reading was accurate or identify a driver, sensor or software cause.

## What ran

The [registered code](results/energy2/probe/inputs.json) ran once on a desktop RTX 3070 with [driver 595.112.07 and a 250 W power limit](results/energy2/probe/identity.json). Both Ouro-1.4B variants were resident. The [packed digest](results/energy2/probe/weights.json) matched the earlier experiment. Maximum debug logit error was zero for [BF16](results/energy2/probe/parity-bf16.json) and [INT4](results/energy2/probe/parity-loop.json). The largest [relative activation error](results/energy2/probe/oracle.json) across 168 projections was 0.00723. We collected [24 debug traces](results/energy2/probe/debug-traces.jsonl) outside measurement, then the idle window and one synthetic burst.

The [negative decision](results/energy2/probe/decision.json) barred the second burst, conditioning, monitor comparisons, cost calibration and both evaluation sessions. The [480 reserved ARC questions](data/energy2.json) received no model predictions. No answer keys were joined to predictions. The planned comparisons by prompt length, gate allocation, accuracy recovery, joules per answer and joules per correct answer remain **unresolved**.

[This probe](results/energy2/probe/budget.json) used 182.93 GPU-wall seconds and 70.32 CPU core-seconds. Including the [earlier failed probe](results/energy/probe/budget.json), supervised usage was 264.35 GPU-wall seconds and 113.31 CPU core-seconds. The separate 3,600 CPU-second offline reserve covers preparation and verification. The supervisor's zero exit status records orderly execution. The scientific decision is `go: false`.

## Reproduce the decision

After [environment setup](README.md#reproduction), run these CPU commands on the archived results. The verifier checks the [artifact hashes](results/energy2/probe/freeze.json), reconstructs the planned windows, replays the [raw readings](results/energy2/probe/windows.jsonl) and exits **2** with `Stopped probe transition-1 Inconsistent sustained power`. The second command independently integrates the readings with the Python standard library and checks the figure.

```sh
.venv/bin/python energy2_verify.py probe
.venv/bin/python energy2_diagnostic.py
```

The [meter](energy_meter.py) reads [NVML cumulative millijoules](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) and [instantaneous and averaged power fields](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlFieldValueEnums.html). For the main comparison we integrated instantaneous milliwatts converted to watts, clipping to the midpoints of the two counter calls. NVIDIA distinguishes [instantaneous board power and the one-second average](https://docs.nvidia.com/deploy/nvidia-smi/index.html). We used the average field only for the diagnostic.

**Next step.** Validate the measurement chain against an independent meter under steady load before another model comparison. A wall meter would answer a whole-system question. A GPU-only claim would need an appropriate board-level reference. Either approach would require a new protocol. We made no correction to the counter, changed no acceptance criteria and ran no retry.
