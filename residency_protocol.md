# Local BF16 memory pilot

How much GPU memory does each unquantized base checkpoint use for the same short-answer workload? Compare exact answers and complete request time alongside memory. This is a feasibility check. The training data, tokenizers, parameter counts and kernel implementations differ. No architecture effect, quantization effect, energy comparison or deployment limit can be inferred from four points.

## Frozen inputs

The [manifest](data/residency.json) pins the model, tokenizer and data revisions and the exact files used. Run only the four accessible base checkpoints. The current account could not download [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B). No model substitution, instruction tuning, offloading, task-specific fitting or paid resources.

| Checkpoint | Architecture | Public release |
| --- | --- | --- |
| [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) | Looped transformer, four passes | [October 29, 2025](https://ouro-llm.github.io/) |
| [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) | Dense transformer | [September 19, 2024](https://qwenlm.github.io/blog/qwen2.5/) |
| [Granite 3.0 1B A400M](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base) | Mixture of experts | [October 21, 2024](https://newsroom.ibm.com/2024-10-21-ibm-introduces-granite-3-0-high-performing-ai-models-built-for-business) |
| [Falcon-H1-1.5B-Base](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Base) | Attention and state-space layers | [May 21, 2025](https://www.tii.ae/news/middle-easts-leading-ai-powerhouse-tii-launches-two-new-ai-models-falcon-arabic-first-arabic) |

Use **January 18, 2026** as a conservative cutoff, the date of the [Ouro configuration correction](https://huggingface.co/ByteDance/Ouro-1.4B/commit/574fa66cb8bf5abdc979642d01cf2b79b16bfab1). The weights predate it. [SmallMath](https://matharena.ai/smallmath/) was published November 24, 2026. Use the [December 10 revision](https://huggingface.co/datasets/MathArena/smallmath/tree/bac2249b870933b3719bb3cc8b947458afbfe0d9) of the 600-item dataset. Credit Jasper Dekoninck, Kári Rögnvaldsson, Tim Gehrunger and Martin Vechev. The dataset card specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Retrieve it from the authors for research. No question text or answer key is bundled.

Use all 37 distinct level 1 and 2 questions from the 16 listed source documents. These English-language competitions have organizer records after the cutoff. Dates use the start of the relevant event or round. They do not establish the day a problem was first written.

| Source | 2026 date | Items |
| --- | --- | ---: |
| [University of Houston](https://mathcontest.uh.edu/Exams2026/index.html) | January 31 | 7 |
| [Waterloo Cayley](https://cemc.uwaterloo.ca/sites/default/files/documents/2026/2026CayleyContest.html) | February 25 | 1 |
| [Alabama statewide written round](https://www.una.edu/math/mathcontest/officialrules2026updated.pdf) | February 28 | 8 |
| [Waterloo Euclid](https://cemc.uwaterloo.ca/sites/default/files/documents/2026/2026EuclidContest.html) | March 31 | 1 |
| [Waterloo Hypatia](https://cemc.uwaterloo.ca/sites/default/files/documents/2026/2026HypatiaContest.html) | April 1 | 1 |
| [Canadian Team Mathematics Contest](https://cemc.uwaterloo.ca/sites/default/files/documents/2025/TENTATIVE%20CONTEST%20DATES%202025-26%20EF%20NASA.pdf) | April 8 | 7 |
| [Berkeley mini Math Tournament](https://berkeley.mt/events/bmmt-2026/) | April 12 | 5 |
| [Mu Alpha Theta National Convention](https://mualphatheta.org/national-convention) | June 28 | 7 |

Use the same deliberately easy, nonrandom pilot panel for every model. Level 1 has 20 questions and level 2 has 17. The authors rephrased problems and screened for overlap with public training data. Earlier variants and private training overlap cannot be ruled out. Some models helped calibrate difficulty. Treat these IDs and equivalent questions as spent for future confirmatory tests. The dataset calls its only split `train`. No examples from it are used for training, development or warmup.

## Procedure and rejection rules

* Use the [pinned environment](uv.lock), one RTX 3070, one fresh process per model, batch size one. Use native forward methods in evaluation and inference mode, BF16 weights, eager attention, no KV cache, no compilation. Ouro uses the project's original verified code with `exit_at_step=3` (fourth pass). Use all layers of the other models. The installed Falcon implementation uses its PyTorch fallback without optional Mamba kernels.
* [The runner](residency.py) fixes three handcrafted arithmetic demonstrations, the same literal question template and no chat template or added special tokens. Greedily decode one token at a time from the full prefix. Stop at the first newline, end-of-sequence token or 16 tokens. Select only the final position for the vocabulary projection. Each timed request includes tokenization, device transfer, model calls, a finite-logit check, token selection, text decoding, stopping decisions and synchronization. First-token time ends when the first token ID reaches the host.
* Accept a single signed or unsigned ASCII integer on the first line, allowing surrounding whitespace and leading zeros. A token-limit stop, empty line, explanation on that line or malformed answer counts as wrong. Compare the integer against the official key exactly. This direct-answer adaptation differs from the MathArena leaderboard protocol. Report correct counts by level, the full denominator, parse failures and which items differ. No selection using observed scores.
* Use two untimed warmups on a separate synthetic question. Shuffle by seed 23123, then reverse that order for a second pass. Require exact token repeats and count each question once. For each latency metric, take the mean of the two observations for each question, then the median across questions. Use the same 10,000 bootstrap resamples of questions across models (seed 23123) for descriptive 95% percentile intervals on median latencies and accuracy differences versus Ouro. They describe question mix within this panel, excluding variation between machines or model families. Two passes cannot establish stable service latency.
* Record the process's resident GPU memory reported by `nvidia-smi` after warmup and between passes. Record PyTorch's live allocation after warmup and the maximum live allocation over both passes, including weights and working tensors. Reset peaks after warmup. Keep allocator reservations separate. PyTorch excludes CUDA context and some external allocations. Process snapshots include more overhead but can miss transient peaks. Neither is total board use. The first process snapshot is the primary residency measure. Exclude model loading from request times.
* Verify the exact data and file hashes before use. Reject mismatched inputs, missing measurements, offloaded weights, nonfinite logits and changed outputs on repeat. No dropping problems. Retain a record of any failed attempts. End the original pilot within one hour of local GPU use.

## Repeatability correction

The [first run](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/commit/1e4d4e5c07aaf2fcc82d8340dc6d5ea81b3c7e1b) failed the exact repeat check. Granite changed four answers between passes. Its [expert combination](https://github.com/huggingface/transformers/blob/v4.54.1/src/transformers/models/granitemoe/modeling_granitemoe.py#L364) uses CUDA `index_add`, a [potentially nondeterministic operation](https://docs.pytorch.org/docs/2.11/generated/torch.use_deterministic_algorithms.html). This is a possible explanation. We did not isolate the cause.

Preserve the first attempt and repeat the entire panel once for **all four models** under strict PyTorch deterministic algorithms with [cuBLAS workspace](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility) set to `:4096:8` before loading PyTorch. These settings can affect both memory use and timing. Compare only runs made under the same settings. Keep all inputs, scoring, rejection rules and the combined one-hour cap unchanged. If this attempt also fails, report the failure and stop.

## Reproduction

From the project root with the [environment installed](README.md#reproduction), use a fresh local directory with room for 15 GB of public files. The first command below downloads data and checkpoints. The four measurement processes use local files. Set `WORK` to that directory and choose a fresh output directory. Keep the original receipts intact.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$WORK/hf"
.venv/bin/python -B residency.py fetch "$WORK"
export HF_HUB_OFFLINE=1
for model in ouro qwen granite falcon; do
    .venv/bin/python -B residency.py "$model" "$WORK" --out "$WORK/run"
done
.venv/bin/python -B residency.py report "$WORK" --out "$WORK/run"
```

To check the saved pilot on CPU, download only SmallMath with `.venv/bin/python -B residency.py data "$WORK"` and run `.venv/bin/python -B residency.py report "$WORK"`. This verifies coverage, repeatability and grading of the saved answers. It does not re-run model inference.
