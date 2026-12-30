# V2 confirmatory execution register

**30 December 2026, before new calibration or holdout predictions.** This is the public execution addendum to the [V2 protocol](v2_protocol.md) at [4eb680d](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/4eb680da54f8619b20149688ebb12b1fe5a88bf8). The original stays byte-identical so the [preflight receipts](V2_PREFLIGHT.md) remain verifiable. No change to the primary contrast, hypotheses, dataset, eligibility thresholds, sample size, inferential units or stopping rules is planned.

## What will count as evidence

The primary test is the change in the effect of plain INT4 on two-loop exits between ABCD and the average of BCDA, CDAB and DABC on 400 new questions with Ouro-1.4B. Average over all four answer-text shifts first. A positive lower 95% bound for that interaction supports replication. Calling it a reversal additionally requires opposite signed intervals for ABCD and the pooled rotations. Always display all four shifts. The larger checkpoint, other quantizers, differences between them and the other eligible source thresholds are secondary. Report uncertainty even if the primary test fails. See the [registered calculations](v2_protocol.md#primary-test-and-decision-rule).

The 900-question accuracy and timing panel includes those 400 questions. It is a separate endpoint on the same sample. Use the registered matched-time requirement for every superiority or equivalence statement. No selection or replacement using SciQ results. Accuracy comparisons condition on the selected ARC policies.

## ARC calibration

1. Verify both model pins, all projection hashes against [preflight](results/v2/preflight-01), V1 source fingerprints and the ARC exports. Rebuild the 150 development prompts using the original [ARC sampler](arc_data.py) and original order. Use exactly 1,800 fit and 600 validation prompts with the existing length blocks. No SciQ prompt or label enters calibration.
2. Preserve [V1's fitted BF16 thresholds, eligible alternatives, clipped refit and validation reselections](results/arc2/fit/decision.json) on 1.4B. Measure their validation policies and depths one to four again to choose the new fixed controls on this machine. Keep the V1 thresholds regardless of the new timings.
3. For the other six configurations, measure each forced gate exit and each fixed depth once per development prompt to estimate costs by length quartile. Apply [the registered ARC grid](arc2_policy.py) on fit traces. Use two interleaved live validation repeats for the finalists and controls. Apply [the original selection algorithm](arc2_selection.py), including a distinct INT4 choice vector, the BF16 window of 65–75% of fixed-four latency, the INT4 window of 97–100% of transfer latency and 2,000 paired block reselections. Stability estimates condition on the fit finalists and, for INT4, the chosen source.
4. Select a fixed depth by the registered 3% rule. Where adjacent validation times bracket the source or transfer, compute the deeper probability as (target − shallower time) / (deeper time − shallower time). Skip equal-time pairs. Use the first bracketing pair in depth order even if timings decrease with depth. Shuffle the 900 sorted canonical IDs with Python Random("23123-v2-mix") and assign the first rounded count to the deeper loop. Reuse this permutation for all arms. A single fixed policy and the assigned mixture are separate baselines. When no pair brackets the target, report the mixture unavailable.
5. Check exact observation order and replay the entire calibration from saved traces and timings before freezing decisions. Preserve missing policies explicitly. Never widen a latency window or change thresholds by looking at held-out prompts. If no 2.6B source qualifies, its dependent transfer comparisons are unavailable.

## Second freeze and collection

Before any new SciQ inference, publish the fitted policies, assignments, exact schedule or its deterministic generator and digests, immutable panel and export hashes, model and code identities and the analysis implementation. Keep the [900 IDs and 400 nested memberships](data/v2_panel.json). Restrict the GPU process to key-free prompt exports for the held-out panel. Load the answer key for scoring only after collection and verification succeed.

For every available configuration, collect 900 full-depth canonical traces and 15 additional presentations for each nested question. Reuse the canonical trace as presentation (0,0). Keep full-depth diagnostics outside the timed requests. Conduct three timing passes, rotating the resident variant order. Each request is cache-free with one constrained answer. Save raw timings, exit depth, choice and top token. Require the complete schedule and agreement with the corresponding diagnostic trace. Do not infer cross-precision speedups from a gate's loop count.

## Resource and failure rules

The fresh allocation is 43,200 seconds of local GPU wall time and 50,400 CPU core-seconds. The completed feasibility study has its own budget. No rented resources. Use fresh Linux services with cgroup CPU accounting, a wall timeout and a 108% CPU quota, single-thread BLAS and tokenizer parallelism disabled. GPU accounting includes setup, failed attempts and teardown. Round each service duration up to seconds. Reserve at least 30 seconds for shutdown. Limit the first ARC calibration service to 18,600 seconds. Before holdout admission subtract all actual charges, reforecast from calibration measurements and use a service timeout within the residual allocation. No automatic retries or partial-panel inference. Keep at least 3,000 CPU seconds outside the GPU services for preparation, verification and analysis. Stop if the residual budget is insufficient. An incomplete service cannot be scored.

Preserve all receipts and document any deviations. No preprint revision or new release follows automatically.

### Replaying the ARC stage

Start with the [V2 prerequisites](v2_protocol.md#reproducing-the-preparation-and-debug-run), including the local ARC exports and model pins. Use a new output directory. The example assumes a fresh budget. It records service accounting separately so a killed process cannot make a partial run look complete.

```bash
set -eu
out=.cache/v2/calibration
mkdir "$out"
systemd-run --user --wait --pipe --working-directory="$PWD" \
  -p RuntimeMaxSec=18600 -p TimeoutStopSec=5 -p CPUQuota=108% \
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=TOKENIZERS_PARALLELISM=false --setenv=HF_HUB_OFFLINE=1 --setenv=HF_HOME="$PWD/.cache/hf" \
  /usr/bin/time -v "$PWD/.venv/bin/python" -B -u v2_fit.py collect "$out" > "$out.log" 2>&1
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B v2_fit.py audit "$out"
```

The offline audit needs the pinned tokenizer and ARC files. Use the archived run directory as its final argument to audit saved results. Keep each output directory and its corresponding service log together.
