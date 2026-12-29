# Six-domain BF16 study

## Question and scope

Does repeating Ouro's layers help on different tasks, and how much GPU memory and request time does that take? The primary contrast compares four loops with one on the **same checkpoint and questions**. Two and three loops describe intermediate behavior. Qwen, Granite and Falcon-H1 provide descriptive comparisons. Training, size, tokenization, kernel support and even the number of active parameters differ. Seven points cannot identify an architecture effect.

This study follows the [37-item pilot](RESIDENCY_RESULTS.md). It reuses the four [model and tokenizer pins](data/residency.json), the local 8 GiB RTX 3070 and the [locked packages](uv.lock). No quantization, adaptive halting, training, caching, model offload, network inference, or changes to the GPU stack. Each batch has one example. All weights are BF16. Falcon-H1 uses the installed PyTorch fallback. These measurements do not describe optimized serving.

## Frozen tasks

[Source revisions and SHA-256 checksums](data/six_sources.json) identify the raw public files. [The panel](data/six_panel.json) records zero-based row offsets into each file. Use the official answer keys. Independently recompute all included Udgam labels with integer arithmetic. For other tasks check the schema and answer range. Human labels and the published code targets may contain errors. No execution of dataset code. Retain results and identifiers here, with original inputs obtained from their respective authors.

| Domain | Source and release cohort | Prediction rule |
| --- | --- | --- |
| Mathematics | [Udgam Probes](https://huggingface.co/datasets/udgamlabs/udgam-probes), 2026 | Addition, multiplication and word problems only. Rank four candidate strings by summed log probability. Exclude the [known conversion errors](https://github.com/udgamlabs/udgam-evals#where-it-falls-short). |
| Deduction | [LogicSkills](https://github.com/brianrabern/LogicSkills), 2026 | English validity only. Append an answer cue to the released input and select the highest probability digit from 1 through 6. |
| Reading | [BoolQ](https://github.com/google-research-datasets/boolean-questions), 2019 | Validation passage, question and answer cue. Compare the probability of yes and no. Report the majority baseline. |
| Commonsense | [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag), 2019 | Validation context and four possible endings. Divide the summed log probability by the number of characters in the supplied ending, excluding the added space. |
| Code | [CRUXEval-O](https://github.com/facebookresearch/cruxeval), 2024 | Append an assertion with the supplied call to the source. Greedily predict the right-hand side. Compare the first line literally after trimming outer whitespace. Stop at newline, EOS or 16 tokens. A length stop counts as wrong. |
| Language modeling | [Fresh Text](https://huggingface.co/datasets/udgamlabs/fresh-text-2026-10), October 2026 | Sum negative base-two token log probabilities over the whole document and divide the aggregate by total UTF-8 bytes. Lower is better. |

The 2026 releases postdate the four model releases and the January 18, 2026 Ouro configuration correction. This reduces exposure risk for the exact files. Simple arithmetic, templates and earlier versions of text can still overlap training. The older benchmarks may have been seen. Report the cohorts separately without combining scores or attributing a difference to publication date. These zero-shot adaptations are specific to the study. In particular, [Ouro Table 10](https://arxiv.org/pdf/2510.25741#page=15) reports ten-shot HellaSwag results.

The [data layer](domains.py) shuffles with seed 23123 and a task name. Take at most one item for each arithmetic operation and operand group, logic prompt, reading passage, HellaSwag source, exact program or document. Also deduplicate exact prompts. Exclude inputs that could exceed 256 tokens on any of the four pinned tokenizers, allowing 16 output tokens for code. Take 50 examples per task for development, then up to 300 disjoint rows in the fixed order for possible final testing. No template search or weight tuning. Use a start token where defined. Encode candidate suffixes separately with a leading space except for logic, whose prompt ends with a space. For text, use the start token or EOS to predict the first token, then advance by windows with 32 tokens of prior context, scoring each target once. Require exact text round-trip. Context in bytes can vary across tokenizers.

## Validation and admission

The [supervisor](domain_study.py) gives development one local wall hour and testing two, including model loads, file checks, warmups and reporting. Use a fresh interpreter per arm. Respect the fixed combined cap even on failure. Preserve failed receipts and stop on timeouts, incomplete coverage, nonfinite values, changed inputs, failed parity or nonrepeatable results. No extra retry budget.

The [runner](domain_measure.py) uses strict deterministic algorithms, the cuBLAS workspace setting `:4096:8`, eager attention and disabled caches. For each Ouro depth *d*, bound the actual recurrent loop to *d* and read step *d*−1. On two synthetic inputs require the same ordered 24 × *d* layer calls as the intended truncated path. Match the full-run readout at one and four projected positions within 0.001 maximum logit error with identical argmax. Run two unscored synthetic warmups. Shuffle questions identically for all arms. Vary task order by arm and reverse process order between phases. Repeat the first ten questions per task in reverse order and require identical outcomes, counts and recorded scores. These checks sample repeatability. They cannot guarantee it for every question.

Apply the following **screen on the 50 development examples only**. At least three of the four full models must beat the specified floor, and none may exceed 90% accuracy. For four- and six-choice tasks the floor is uniform chance plus ten percentage points. For reading use the higher of 60% and the majority frequency. For exact code output use 15%. For text require finite positive bits per byte for all four. These are feasibility rules, not significance tests. Report every development result, including failures. Leave the held-out portion of a failed task unused.

The [CPU report](domain_report.py) fixes eligible tasks and counts in `admission.json` before final inference. Use the largest common limit from 300 down to 50, bounded by availability. Estimate request time from development means over all arms including ten additional repeats per task. Allow 25% extra and reserve the larger of 900 seconds and 125% of measured non-request overhead. If even 50 do not fit, stop. Recompute this decision from the development receipts before each test arm. Never revise it on test evidence.

## Interpretation and reproduction

Each request includes tokenization, transfers, projections, scoring or generation and synchronization. Average repeated timings within question before computing median and p95 latency and serial requests per second. Process wall time also includes imports, startup, verification, warmups and measurement overhead. Record process memory after warmup and after each task with `nvidia-smi`. Reset peak statistics before each task and record PyTorch live and reserved peaks separately. A process snapshot can miss transient peaks. A cached reservation may carry over from a previous task.

Use one vote per question for accuracy. Resample paired questions or documents 10,000 times with seed 23123 and report descriptive 95% percentile intervals on differences. Resample the numerator and denominator together for bits per byte. Show gains and losses for accuracy. Repeats and overlapping text windows never add observations. Intervals exclude variability between templates, hardware and training runs. There is no adjustment for multiple comparisons, so avoid significance claims.

From the [project environment](README.md#reproduction), set `WORK` to a local directory with room for the pinned inputs. The GPU commands need a fresh checkout of the protocol with no study outputs. Use an isolated copy to preserve any existing results. Inspect development before starting the test.

```bash
set -euo pipefail
export HF_HOME="$WORK/hf" TOKENIZERS_PARALLELISM=false
.venv/bin/python -B residency.py fetch "$WORK"
.venv/bin/python -B domains.py fetch "$WORK"
.venv/bin/python -B domains.py verify "$WORK"
.venv/bin/python -B domain_study.py "$WORK" dev
.venv/bin/python -B domain_study.py "$WORK" test
```

To replay the saved scores and decision on CPU, run `.venv/bin/python -B domains.py fetch "$WORK"` then `.venv/bin/python -B domain_report.py verify "$WORK"`. This checks the stored choice rankings, code answer hashes, losses and repeats. Raw logits are not stored. Recomputing them requires GPU inference.
