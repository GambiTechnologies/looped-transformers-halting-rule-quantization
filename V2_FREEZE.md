# V2 policies frozen before SciQ inference

**30 December 2026.** All eight model and weight settings qualified on ARC. We froze [the exact policies, question assignments and schedule digests](results/v2/design.json) before measuring any new SciQ prediction. This record implements the [protocol](v2_protocol.md) and [execution register](V2_REGISTRATION.md). It contains calibration results only.

## What the model will do

The models choose one of four answer letters. After two passes a learned gate decides whether to stop. If the score is below the first active threshold, the model makes another pass and checks the next threshold. The fourth pass always ends the request. A threshold of 2 disables an exit because the score is a probability.

Each checkpoint supplies its own BF16 rule. The [1.4B rule](results/v2/fit-01/24-bf16/decision.json) retains the original cutoffs of 0.0008544921875 and 0.0020599365234375. The [2.6B rule](results/v2/fit-01/48-bf16/decision.json) uses 0.0001239776611328125 and 2, so it can stop at two or four. We transfer both numbers unchanged within each size. A separate refit uses ARC data at the deployed precision. We changed no model weights to fit these rules.

## What qualified on ARC

The [calibration run](results/v2/fit-01) used code from [557c8aa](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/557c8aa3502653283dc24eb82fccc89b2d7a97ac). All 87,600 timed requests agreed with their diagnostic traces. Offline replay of the 16,500 traces and the timing rows reproduced [all decisions](results/v2/fit-01/decisions.json). The [service log](results/v2/fit-01.log) and [input checksums](results/v2/fit-01.inputs.sha256) accompany the run.

The table shows milliseconds per question on 600 ARC validation questions. Each row has a single fixed-depth control and a preassigned mix of neighboring depths. The final column gives the number of the 900 SciQ questions assigned to the deeper depth. The assignment uses the same seeded permutation across settings. Which comparisons actually match in elapsed time remains a question for the held-out panel.

| Model | Weights | Source or transfer ms | Refit ms | Fixed depth | Fixed ms | Mix depths | Deeper count |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 1.4B | BF16 | 56.31 | — | 3 | 60.43 | 2 and 3 | 695 |
| 1.4B | Plain INT4 | 62.31 | 61.85 | 2 | 51.31 | 2 and 3 | 434 |
| 1.4B | Clipped INT4 | 76.16 | 75.81 | 3 | 72.86 | 3 and 4 | 133 |
| 1.4B | GPTQ | 75.57 | 74.91 | 3 | 73.63 | 3 and 4 | 78 |
| 2.6B | BF16 | 104.84 | — | 3 | 113.80 | 2 and 3 | 676 |
| 2.6B | Plain INT4 | 118.61 | 117.84 | 3 | 136.14 | 2 and 3 | 538 |
| 2.6B | Clipped INT4 | 128.69 | 127.32 | 3 | 135.92 | 2 and 3 | 750 |
| 2.6B | GPTQ | 146.87 | 146.56 | 3 | 136.01 | 3 and 4 | 225 |

Selection varied across the 2,000 validation block resamples. The selected 1.4B BF16 source won 836 times, plain INT4 1,750, clipped INT4 1,338 and GPTQ 1,543. The corresponding 2.6B counts were 1,467, 1,145, 875 and 696. No 2.6B GPTQ refit qualified in 759 resamples. The [original decisions](results/arc2/fit/decision.json) supply the 1.4B BF16 and clipped selections and their stability estimates. The new validation measurements for those two policies select only the controls. Stability counts condition on the fit finalists and, for INT4, the selected source. Test intervals will condition on these frozen choices.

## Schedule and admission

The [design builder](v2_design.py) checks 111 input hashes. The SHA-256 digest of the design is `385ffeb011e6f0a16248c268df6c8e7fdc67a5d0bca84722abe162c676c2421a`. Its 24 session digests cover the ordered requests generated from the committed schedules. The [collector](v2_holdout.py) rotates the sorted variant order by zero, three and six places over three passes. It collects 55,200 full-depth traces separately and runs 102,600 timed requests across 38 policies. Only the original presentation is timed. The [analysis implementation](v2_report.py) and its [paired contrasts](v2_effects.py) were merged at [db62395](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/db62395f444acc12fc7f8b3a16cc10971c994454).

Calibration used 11,093.419 seconds of GPU wall time and 11,104.796 CPU seconds. We charge 11,094 and 11,105 seconds respectively. Host memory peaked at 22.7 GiB with 1.5 GiB peak swap. All model weights stayed on the RTX 3070 during timing. These figures describe the local system. They cannot establish a hardware-independent speedup.

At the observed ARC rates, the projected test costs are 7,460 seconds for traces, 756 for three setups and warmups per variant and 10,744 for requests. This totals approximately 5.27 hours. Charging each request at its setting's fixed-four time and adding 15% to the whole estimate gives 6.98 hours. Neither estimate is a hard bound. The remaining 32,106 GPU seconds permit a service limit of 32,046 seconds and 60 seconds for shutdown. A 108% CPU quota leaves more than 3,000 of the 50,400 CPU seconds for work outside the two services.

## How to verify the freeze

Use the [pinned environment and source exports](v2_protocol.md#reproducing-the-preparation-and-debug-run). The first two commands need the local ARC files. The design check alone needs no model downloads or private SciQ data.

```bash
sha256sum -c results/v2/fit-01.inputs.sha256
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B v2_fit.py audit results/v2/fit-01
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B -c 'import v2_design as v; print(len(v.verify()["schedule_sha256"]))'
```

To reproduce the collection on an independently authorized machine, create an empty output directory and run `v2_holdout.py collect DIR` in the same supervised environment as [ARC calibration](V2_REGISTRATION.md#replaying-the-arc-stage), with a freshly calculated time limit. Keep the combined service output in `DIR.log` and the checksums in `DIR.inputs.sha256`, including `sha256sum results/v2/design.json`. The local Linux launch uses Landlock read restrictions through `setpriv`. Within the SciQ export directory the process can read only `canonical.json` and `views.json`. A prelaunch check verified access to 6,900 prompts and denied opening the key and raw training file.

Require a successful service exit, unchanged inputs and a successful CPU run of `v2_holdout.py audit DIR` before scoring. Run `v2_report.py DIR OUTPUT.json` offline with the private SciQ exports restored to the scoring process. Preserve any failed run. The public summary and local `.cache/v2/switches.json` are separate immutable files. Check both destinations before scoring and accept outputs only after the command exits successfully.
