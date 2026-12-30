# Does the order of answer labels change how quantization affects stopping?

This is the V2 registration for a fresh, paired SciQ experiment. The first stage covers data preparation and hardware checks on old ARC debug questions only. The confirmatory run requires a separate compute decision, a public revision of this protocol and a second freeze of fitted policies before any new SciQ inference. Preserve the [original paper](paper/halting.pdf) and [V1 archive](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/v1). Date and explain any amendment before new measurements. After seeing holdout predictions, label deviations exploratory.

## What led to the question

In the [archived validation traces](results/transfer/diagnostic/views.jsonl), 300 SciQ questions each appeared 16 ways. At the [frozen ARC cutoffs](results/arc2/fit/design.json), plain INT4 rounding changed two-loop exits relative to BF16 by +20.33 percentage points for ABCD, +15.17 for BCDA, −24.67 for CDAB and −28.42 for DABC. The average across all orders was −4.40 points. These numbers describe stopping decisions, independent of whether the selected answer was correct.

The difference between ABCD and the mean of the other three changes was +32.97 points (paired 95% bootstrap interval +28.53 to +37.42). This contrast emerged **after** examining V1. One rotated order moved in the same direction as ABCD. The claim concerns these four rotations in this exact prompt. It does not identify a general preference for alphabetical labels or a mechanism inside the model.

## Primary test and decision rule

Use the same ByteDance Ouro-1.4B checkpoint, weights and cutoffs as V1 for the replication. In the nested 400 questions, write E(q,c,s,w) for the indicator of exiting at loop two with weights w. Content shift c rotates the answer texts left by 0 to 3 places. Label shift s independently rotates the displayed letters left by 0 to 3 places. Keep the question, instruction and final answer prefix fixed.

1. For each question and each label shift, average E(plain INT4) minus E(BF16) over the four content shifts. Call this difference d(q,s).
2. Compute A(q) = d(q,0), R(q) = mean of d(q,1), d(q,2), d(q,3), and D(q) = A(q) − R(q). Report their means in percentage points and all four shift-specific means.
3. Use NumPy default_rng(23123), 10,000 paired draws of 400 whole questions with replacement in sorted ID order. Keep every view and variant together. Report two-sided percentile 95% intervals. The single primary interaction replicates if the lower bound for mean D exceeds zero. Call it a **reversal** only if, in addition, the lower bound for A exceeds zero and the upper bound for R is below zero. All three conditions are necessary for that joint claim.
4. Repeat the same contrast on 2.6B with its own ARC BF16 cutoffs. Evaluate clipped INT4 and GPTQ at both sizes, the four shifts separately, changes between models or quantizers, and sensitivity to every eligible BF16 finalist as secondary estimates. Use paired differences for comparisons. These intervals are descriptive. Do not select the largest as a new primary result.

The exploratory standard deviation of D(q) was about 0.394, suggesting a 95% half-width near 3.9 points with 400 independent questions if the variability persists. The larger accuracy panel can still be inconclusive about a two-point gain. Neither 6,400 views nor repeated timings increase the number of independent questions.

## Samples and isolation

- **Quantizer calibration** uses the [eight WikiText training windows](data/extended.json) of 128 tokens each. Debug uses the [12 existing ARC debug prompts](data/arc2_audit.json). No weight optimization or fitting on SciQ.
- **Stopping calibration** uses 1,800 ARC fit and 600 validation questions, with the [ARC split and eligibility rules](arc2_protocol.md). Preserve the 1.4B BF16 cutoffs and clipped refit. Use the same ARC procedure for new policies. V1 ARC and SciQ outcomes are historical evidence only.
- **Fresh holdout** uses the pinned [SciQ source](data/transfer_sources.json), by Johannes Welbl, Nelson F. Liu and Matt Gardner (2017), [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). Exclude all [previously selected SciQ IDs](data/transfer_panel.json). Recheck source hashes, option validity, label and token boundaries and the V1 duplicate screen across all SciQ splits and ARC, including within train. Reject pairs at word-trigram Jaccard ≥0.90. Drop support passages. Keep the V1 option shuffle and prompt. These are held-out training rows for this study. They are neither the official SciQ test split nor guaranteed absent from pretraining.
- Sort eligible train IDs lexically and shuffle once with Python Random("23123-v2-sciq"). Use the first 900 for the canonical presentation and nest the first 400 for the full 4 × 4 design. Use one canonical trace per question, reusing it for shift (0,0). That gives 6,900 distinct prompts per weight setting. Block the canonical sample by length then ID in tens. No substitutions after freezing.
- Publish [IDs and hashes](data/v2_panel.json). Keep text and keys local and separate. Fit, time and validate traces without test keys. Check row counts, uniqueness, per-view identity and hashes before joining keys offline. Convert answer letter index j to original option (j − s + c) modulo four. Independently verify the keyed answer against the source text. Missing, duplicated, changed or inconsistent records invalidate the affected collection. Preserve failed attempts. No unplanned sampling to improve results.

## Models and calibration

Pin weights, configuration, tokenizer and code together for [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) and [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B/tree/1ed04250da1a9936042725d302e81c8fa2ab5abd). Check [V1](sources.sha256) and [additional hashes](v2.sha256). Configurations and tensor names give 24 and 48 physical layers respectively, each traversed four times. The models share tokenizer and implementation bytes. In each layer compress the same seven attention and feed-forward projections. Keep BF16 activations, input embeddings, norms, learned gate and vocabulary head. Preserve the released internal FP32 arithmetic.

Use BF16, plain round-to-nearest (RTN), the [V1 loop-weighted clipping recipe](quant.py) and an adaptation of [GPTQ](https://arxiv.org/abs/2210.17323) to shared weights. All W4 arms use groups of 128 input channels, the same packed kernel and BF16 metadata. Collect BF16 inputs at each of 32 visits per projection across the eight windows. Clipping chooses the best channel-moment weighted reconstruction among range factors 1, 0.95 and 0.90. Plain RTN uses the full range.

GPTQ pools XᵀX over all visits to a physical projection, with one solve per shared weight. Use FP32, no activation reordering, 1% mean-diagonal damping after dead-channel handling, 128-column blocks, asymmetric group parameters including zero and sequential error feedback within and across blocks. Store the resulting codes directly with BF16 scales and offsets. Compare against an independent scalar recurrence in the [tests](tests/test_v2.py). Unlike a sequential re-run of each partly quantized network, calibration uses the original BF16 trajectory throughout. This is an adaptation of the [reference algorithm](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py). Its outputs need not match a packaged GPTQ backend.

GPTQ computes codes and error feedback with FP32 group parameters. Packing rounds the scale and offset to BF16 once, after error propagation. The kernel can therefore reconstruct slightly different weights from those used to propagate the error. The RTN arms round metadata before choosing codes. This difference is part of the deployed recipes. Comparing them cannot isolate Hessian feedback alone. The scalar test checks GPTQ arithmetic, while the dense oracle checks the representation used at inference. Neither establishes that the quantizers have identical rounding error.

## Future policy freeze and comparisons

Batch one, one constrained answer token, greedy space-prefixed A–D in letter order with first maximum winning ties, unrestricted top token logged separately. No KV cache or padding. Use eager attention. The learned gate accumulates halting probability. Disable the first exit, compare with ≥ after loops two and three, force four. The 1.4B source cutoffs are 0.0008544921875 and 0.0020599365234375. Use the [V1 ARC grid and tie rules](arc2_policy.py) independently at 2.6B. Transfer numerical thresholds within checkpoint only. Fit distinct INT4 cutoffs on ARC at 97–100% of validation transfer latency. If no eligible source or refit exists, mark the corresponding comparison unavailable. Do not relax eligibility or choose a substitute on SciQ.

For each checkpoint and precision measure fixed four, the validation-selected fixed depth, and the source or transferred native gate. Add the ARC refit for each INT4 method when eligible. Select among depths one to four by validation accuracy within 3% of transfer time, then latency distance and shallower depth. If none qualify, use closest latency, then highest accuracy, then shallower depth. When adjacent measured fixed depths bracket transfer, also freeze a question-independent mixture. Choose the first bracketing pair in increasing depth, interpolate the deeper fraction linearly in mean validation time, round 900 times this fraction to the nearest integer (ties to even) and assign that many deeper requests using a single permutation of sorted IDs seeded with Random("23123-v2-mix"). No extrapolation or test-time matching. Report both controls, including when one wins.

Freeze policy values, mixture assignments, panel, timings schedule, code, dependency versions, packed hashes and analysis before collecting holdout traces. Warm each arm and interleave three timed repeats in randomized ten-question blocks, reversing arm order on alternate questions as in [ARC](arc_study.py). Rotate variant session order across repeats. Keep a single variant resident. Synchronize from tokenization through projections, gate decisions and decoded answer. Report loading, calibration, packing, warmup and full-depth diagnostic trace cost separately. Require exact replay of live depth, choice and top token. This measures single-token requests on one GPU. It does not measure free-form generation, throughput under batching or energy.

Report absolute accuracy, depth transitions, option identity changes, and switches from correct to wrong and vice versa per question. Separate full-depth quantization loss (BF16 minus INT4 at four) from same-precision stopping regret (four minus policy). Verify regret equals harmful minus beneficial rate on the same denominator. Also report refit minus transfer and adaptive minus fixed accuracy. Use [V1 paired inference](arc2_protocol.md) on the 900 canonical questions, with one SciQ stratum, 10,000 question draws and block draws for timing, seed 23123. Report paired wins/losses, exact McNemar and conservative exact bounds below 20 reversals. Average per-question median latency over three repeats. Require the whole 95% latency-ratio interval inside [0.95,1.05] for matched-time statements. Require the lower gain bound above zero for an advantage, above two points for a practically large gain, and the entire interval within ±2 points to exclude a practically large difference. Treat unmatched and uncertain outcomes explicitly. Repeat ARC selection over 2,000 validation block resamples as a stability diagnostic. Test intervals condition on the frozen policies.

## Feasibility gate

Run on the local RTX 3070 only, at most 3,600 wall seconds including loading, calibration, verification and failed GPU attempts. No paid resources. Verify all eight model/weight combinations, 168 or 336 compressed projections where applicable, the archived 1.4B weight identities and packed-versus-dense output relative L2 below 0.02 (or exact zero). Require fixed-depth and early-exit reference parity, maximum absolute logit error ≤0.001, identical top tokens and the expected physical layer calls. Use the 1.4B source thresholds on both models **only for debug timing**. Stop on invalid coverage, numerical disagreement, insufficient memory or time. Report measured cost and a range for subsequent work. No holdout inference or manuscript change follows automatically.

## Reproducing the preparation and debug run

Use the [pinned environment and 1.4B downloads](README.md#reproduction), the [ARC source downloads](README.md#arc-feasibility) and the committed manifests. Run only the SciQ download loop in [the V1 instructions](README.md#sciq-replication) with `WORK=.cache/v2`. The V1 study commands require the V1 checkout. From the V2 root, verify the additional model files before executing any model code.

```bash
set -eu
mkdir -p .cache/ouro26
rev=1ed04250da1a9936042725d302e81c8fa2ab5abd
for f in config.json configuration_ouro.py modeling_ouro.py tokenizer.json special_tokens_map.json tokenizer_config.json merges.txt vocab.json model.safetensors; do
  curl -fsSL --retry 3 "https://huggingface.co/ByteDance/Ouro-2.6B/resolve/$rev/$f" -o ".cache/ouro26/$f"
done
sha256sum -c sources.sha256
sha256sum -c arc.sha256
sha256sum -c v2.sha256
.venv/bin/python -B arc2_data.py
.venv/bin/python -B v2_data.py
.venv/bin/python -m pytest -q
```

The next command runs only the debug check. Choose an empty output location and reserve wall time including any previous attempts. The example uses a single Linux user service with a 60-second safety margin on a fresh one-hour allocation. It records peak host memory through GNU time. GPTQ also stops if the first layer projects to more than 1,200 seconds of conversion for that checkpoint. The service enforces the overall limit. A timeout can leave partial files. Preserve them and count the time spent. Require exit status zero and all eight complete sets of receipts before interpreting the run.

```bash
set -eu
out=.cache/v2/preflight
mkdir "$out"
systemd-run --user --wait --pipe --working-directory="$PWD" \
  -p RuntimeMaxSec=3540 -p TimeoutStopSec=5 \
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=TOKENIZERS_PARALLELISM=false --setenv=HF_HUB_OFFLINE=1 --setenv=HF_HOME="$PWD/.cache/hf" \
  /usr/bin/time -v "$PWD/.venv/bin/python" -B -u v2_study.py "$out"
```
