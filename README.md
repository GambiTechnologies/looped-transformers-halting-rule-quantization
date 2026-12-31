# Do halting rules survive quantization?

[**V2 preprint — How Weight Quantization Changes Adaptive Computation in Looped Language Models**](paper/halting-v2.pdf) · [Editable Typst source](paper/halting-v2.typ)

**Preprint — Not peer reviewed**

**[V2 results](V2_RESULTS.md) · [All measurements](V2_TABLES.md) · [Run evidence and replay](V2_AUDIT.md)**

On 400 fresh science questions, changing the letters beside the answers reversed how plain four-bit rounding affected Ouro-1.4B’s decision to stop after two passes. With ABCD, the model stopped early 22.25 percentage points more often than at 16 bits. Averaged over three other letter orders, it stopped early 9.54 points less often. The difference was **31.79 points** (95% interval 28.04–35.54). On Ouro-2.6B both changes were positive. In a timing study on 900 questions including those 400, five of six recalibrated policies matched the original rule’s latency. None of those five showed an accuracy gain.

The [V2 protocol](v2_protocol.md) and [execution register](V2_REGISTRATION.md) define the test. The [hardware checks](V2_PREFLIGHT.md) and [policy freeze](V2_FREEZE.md) preceded evaluation. The evidence is pinned at [revision `24898de`](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/24898deb70ba5ce14d8b090ebdf06922fca7f5ca) with the policies frozen at [`0aaa009`](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/0aaa009d100f02f0e1ea47cc8605360ca74f755d). The [architecture guide](ARCHITECTURE.md#v2-paper-and-evidence-flow) traces the evidence from registration to the paper and explains how to reconstruct [calibration](ARCHITECTURE.md#v2-calibration) and [audit the holdout](ARCHITECTURE.md#v2-holdout).

## V1 preprint and experiments

The [V1 preprint](paper/halting.pdf) and its [editable source](paper/halting.typ) remain at their original paths, pinned at [tag `v1`](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/v1). The results below are the [V1 experiments](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/d98729600bc1150f74935c527136b2c186810a95), archived at revision `d987296`. The V2 preprint above integrates this historical evidence with the follow-up report.

A language model writes its answer one **token** at a time. A token can be a word, a digit or even a space. A **looped transformer** can repeat part of its computation several times before choosing each token. More passes take time. Can the model tell when it has done enough work?

Research question 1.23 asks what happens to that decision when we **quantize** the model, storing many of its learned numbers (its **weights**) with fewer bits. Can we reuse the original stopping rule? Would adjusting it for the quantized model give better answers in the same amount of time?

**On 3,000 held-out science questions, recalibrating the rule changed little at similar latency.** The quantized model got 2,451 right with the original thresholds and 2,453 after recalibration. The 95% interval for the gain was −0.27 to +0.43 percentage points. The same thresholds still led to very different behavior. The original model stopped after two passes on 1,162 questions. The quantized model stopped there on just 27.

[Read the science results](ARC2_RESULTS.md) · [See the experiment design](arc2_protocol.md) · [Architecture and data flow](ARCHITECTURE.md) · [Reproduction](#reproduction)

**The change in stopping decisions repeated on a second dataset.** On [900 SciQ questions](TRANSFER_RESULTS.md), the original model stopped at two loops 376 times. With the same cutoffs, the four-bit model did so just 16 times. Always running three loops gave exactly the same 900 answer choices as the transferred rule. The cutoffs recalibrated on ARC gained four correct answers on SciQ at similar latency. We kept both rules frozen.

**The rounding method mattered.** On [300 separate questions](TRANSFER_RESULTS.md#does-the-model-choose-a-letter-or-a-position), we moved the answer letters and texts independently. At loop two our main four-bit recipe picked B 51.5% of the time. Plain rounding picked B 25.9% of the time. The [replication protocol](transfer_protocol.md) explains how we also tested answer texts without letters.

**What do extra loops buy at 16 bits?** In a [six-domain follow-up](DOMAINS_RESULTS.md), four loops improved accuracy over one loop by 8.1 to 19.7 percentage points on four held-out tasks. Text prediction improved too. Ouro occupied 3,182 MiB of GPU memory after warmup at one loop and 3,184 MiB at four. Median requests took 3.3 to 3.8 times as long. Three loops captured most of the accuracy gain. The [protocol](domains_protocol.md) explains why the sixth task, deduction, stayed in development.

**Does quantization cost less?** On our RTX 3070, packing the model reduced its state size by 63.1%. At four loops it took 32.1% more GPU time per correct answer. [The hardware comparison](ARC2_RESULTS.md#is-quantization-cheaper-here) covers memory and time. We [traced a large energy discrepancy to frequent counter queries](ENERGY3_RESULTS.md). Two throughput checks still failed, so electricity savings remain unknown.

**How does Ouro compare with other models at 16 bits?** We ran [four base models on the same 37 recent math questions](RESIDENCY_RESULTS.md). Ouro got 4 right and occupied 3,190 MiB of GPU memory after warmup. Falcon-H1 got 6 right and occupied 4,646 MiB, rising to 6,184 MiB after the first pass. Qwen was fastest and Granite used the least memory. The scores were too low to establish which architecture gives better accuracy for the memory it uses.

**Earlier arithmetic study.** On 400 math word problems, the quantized model got 52 right using every pass, 51 with its original stopping rule and 50 after we adjusted the rule. With the adjusted rule, answers took 2.6% longer. We saw no accuracy benefit at similar response times.

[Arithmetic results](CONFIRMATION_RESULTS.md) · [Arithmetic protocol](confirmation.md)

For science questions we used the AI2 Reasoning Challenge (ARC). The [first screen](ARC_FEASIBILITY.md) asked the model to choose one letter per question. It stopped because the original model got 142 of 150 questions right, above the planned 90% ceiling. The screen cannot answer whether recalibration helps.

We then [registered a separate study](arc2_protocol.md) with 600 fresh validation questions. When we rotated each question’s correct answer through all four positions, the quantized model chose B 79.6% of the time after two loops and 27.9% after four. The final test used separate questions.

![Correct answers and B selections for both models after each loop on 600 validation questions in four orders](results/arc2/depth.svg)

## What happens inside a loop?

In a typical transformer, each prediction goes through a fixed sequence of layers. Each layer takes a numerical representation of the text so far and updates it. The model we used, ByteDance's Ouro-1.4B, can feed the result of its 24 layers back through those same layers. One trip through the stack is a **loop**. Ouro can run up to four loops per token, reusing the same weights each time.

After each loop, a **halting rule** decides whether to take another pass or choose the highest-scoring token. We call the number of passes taken the **exit depth**. The model must stop by loop four. Halting ends work on **one token**. The decision starts over for the next token.

### One answer, five decisions

Here is an [actual addition problem](data/confirm/manifest.json#L5688-L5695) from the test set. The first line shows the model the desired answer format.

```text
12 + 23 = 35
243 + 587 =
```

Both versions generated a space followed by `830` and finished. The table shows how many loops each prediction took. **BF16** is the original 16-bit weight format. **INT4** is the version with most layer weights stored as 4-bit integers. The **gate** is Ouro's built-in stopping rule.

| Policy | Space | `8` | `3` | `0` | End of answer | Total loops |
|---|---:|---:|---:|---:|---:|---:|
| BF16, original gate threshold | 1 | 1 | 2 | 2 | 2 | 8 |
| INT4, same gate threshold | 1 | 2 | 3 | 2 | 2 | 10 |
| INT4, always use four loops | 4 | 4 | 4 | 4 | 4 | 20 |

The INT4 gate cut the loop count from 20 to 10 on this problem. That alone doesn't tell us whether the answer took half as long. Each check costs time, and later tokens have more text to process. You can find all three runs under `add-confirm-test-69` in the [request log](results/confirm/attempt-01/test.jsonl).

## How does the model decide to stop?

We tested two rules. Each compares a score with a cutoff called a **threshold**. The model exits as soon as the score reaches the threshold. If the score stays below it, the model uses all four loops.

| Rule | What the model checks after each loop |
|---|---|
| Native gate | Ouro has a small learned component that estimates when to exit. We track the cumulative probability of exiting by the current loop. A high score means the gate favors stopping, even if the answer is wrong. |
| Margin | The model scores all possible next tokens. We subtract the runner-up's score from the top score. A large gap means the model strongly prefers one token. Computing these scores at every loop takes time. |

Consider the moment just after the model wrote `8`. Both versions processed the prompt and the answer so far with a gate threshold of about 0.0783. The BF16 gate reached that cutoff on loop two, so the model emitted its highest-scoring token, `3`. The INT4 gate stayed below the cutoff for two loops. After a third pass, it reached the cutoff and the model chose the same digit.

Why might that happen? Quantization rounds groups of weights to a smaller set of possible values. We compressed the attention and feed-forward layers while keeping the gate, the final token scoring layer and the values passed between layers at their original precision. The gate can still receive different inputs because the compressed layers produce slightly different numbers. Reusing those layers can carry the differences into later loops. A small change near the threshold can trigger an extra pass or an earlier exit.

## How we tested transfer on arithmetic

**Calibration** means trying several thresholds on practice problems and choosing one using measured accuracy and time. The model's learned weights stay fixed during this search. We calibrated each rule separately for word problems and addition.

1. **Choose the original threshold.** On BF16, we chose the most accurate threshold that took at most 5% longer than always running three loops.
2. **Transfer it.** Apply that exact threshold to INT4 and measure how long answers take.
3. **Recalibrate it.** Try thresholds on INT4. For the main comparison, select the most accurate one within 3% of the transfer time on calibration problems. Keep the original threshold in a tie.
4. **Freeze and test.** Lock the prompt, thresholds and fixed-depth comparisons before evaluating fresh problems. We considered transfer and recalibration matched in cost only if their average times were within 5% of each other on the test set. This prevents a rule from getting credit for accuracy simply by spending much longer.

We used separate data for each decision. WikiText passages guided weight rounding across all four loops. Forty training questions helped select the prompt. Then 100 word problems and 60 sums served as threshold practice. The final test contained **400 fresh GSM8K word problems and 160 fresh additions**. We independently checked the answer keys. The model had eight tokens to return a complete integer answer. Unfinished and malformed answers counted as wrong.

## What changed on the word problems?

Each row answers the same 400 questions. **Latency** is the time to produce a whole answer, including the work of checking whether to stop.

| Weights and policy | Correct | Accuracy | Latency per answer |
|---|---:|---:|---:|
| BF16, always four loops | 59 | 14.75% | 556 ms |
| BF16, original gate | 57 | 14.25% | 362 ms |
| INT4, always four loops | 52 | 13.00% | 963 ms |
| INT4, transferred gate | 51 | 12.75% | 667 ms |
| INT4, recalibrated gate at similar latency | 50 | 12.50% | 685 ms |
| INT4, transferred margin | 52 | 13.00% | 750 ms |

Three comparisons separate the effects.

* **What did quantization cost?** Holding depth at four loops, accuracy fell from 59 to 52 correct, a loss of 1.75 percentage points.
* **What did stopping early cost?** Within INT4, the transferred gate spoiled six answers that were correct at full depth and fixed five that were wrong. Those are **harmful** and **beneficial** exits. The net loss, called **regret**, was one answer out of 400, or 0.25 percentage points. The transferred margin preserved every full-depth correctness outcome.
* **Did recalibration help?** Compared with transfer, recalibrating the gate fixed one answer and spoiled two. The estimated change was −0.25 percentage points, with a paired 95% interval from −1.25 to +0.50. Only three answers changed correctness, so a small benefit or harm remains plausible.

The same threshold can preserve accuracy while changing how much work the model does. The transferred gate chose a different first-token depth from BF16 on **149 of 400 questions**. On the separate addition test, recalibration at similar latency kept the original thresholds for both rules. INT4 got 152/160 correct at full depth, 148 with the gate and 150 with the margin.

## Why fewer loops or fewer bits may still take longer

On this RTX 3070, the INT4 gate saved about 296 ms per word problem compared with INT4 at full depth. It still took longer than BF16 at full depth. To investigate, we timed just the next token for 100 identical inputs with the earlier prompt and threshold. Of the 31.5 ms extra time for INT4, about 27.0 ms came from executing the same number of loops and 4.5 ms from changes in the exit decision.

We timed one request at a time, warmed up both models, mixed the order of policies and repeated each test three times. The table averages each problem's median time. We recomputed the entire text so far for each prediction. This avoids needing to reconstruct attention data skipped by an earlier exit, but makes long prompts expensive. A server that caches this data may see different timings.

These findings cover one model, one GPU and a short-answer format. Full-depth accuracy on the word problems was low. The [full report](CONFIRMATION_RESULTS.md) also compares fixed loop counts and a tighter time limit shared by both precisions. The [16-problem pilot](RESULTS.md) and [300-problem extension](EXTENDED_RESULTS.md) explain how we arrived at this test. Prompts and problem difficulty changed between runs, so we report them separately.

## Reproduction

To rebuild the V2 paper alone, run the following command from the project root. The Python package `typst` 0.15.2 bundles the Typst 0.15.1 compiler. The source includes the figure and tables. The PDF links to the archived experiments at [`24898de`](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/24898deb70ba5ce14d8b090ebdf06922fca7f5ca), with the frozen policies at [`0aaa009`](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/0aaa009d100f02f0e1ea47cc8605360ca74f755d).

```bash
uv run --no-project --with typst==0.15.2 python -c 'import typst; typst.compile("paper/halting-v2.typ", output="paper/halting-v2.pdf", ignore_system_fonts=True, timestamp=0)'
```

The V1 paper stays at its original paths, pinned at [tag `v1`](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/v1), and links to the archived V1 experiments at [`d987296`](https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization/tree/d98729600bc1150f74935c527136b2c186810a95). Rebuild it with the same pinned compiler.

```bash
uv run --no-project --with typst==0.15.2 python -c 'import typst; typst.compile("paper/halting.typ", output="paper/halting.pdf", ignore_system_fonts=True, timestamp=0)'
```

Use Linux, Python 3.12, uv, and a CUDA GPU with BF16 and PyTorch packed INT4 support. From a fresh checkout, install the pinned packages, download the exact inputs, and verify all checksums before loading the model's custom Python code.

```bash
uv sync --frozen
set -e
mkdir -p .cache/ouro .cache/raw
for f in config.json configuration_ouro.py modeling_ouro.py tokenizer.json special_tokens_map.json tokenizer_config.json merges.txt vocab.json model.safetensors; do
  curl -fsSL --retry 3 "https://huggingface.co/ByteDance/Ouro-1.4B/resolve/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/$f" -o ".cache/ouro/$f"
done
for f in train test; do
  curl -fsSL --retry 3 "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/$f.jsonl" -o ".cache/raw/$f.jsonl"
done
for f in train validation; do
  curl -fsSL --retry 3 "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/$f-00000-of-00001.parquet" -o ".cache/raw/$f.parquet"
done
sha256sum --check sources.sha256
.venv/bin/python data.py
.venv/bin/python -m pytest -q
```

Run `.venv/bin/python run.py` only in a fresh experiment checkout with no previous results and its own authorized budget. One supervising process charges the whole child wall time, including setup and failed attempts. This extended runner reserves a safety margin against the 36,000-second allocation and rejects another attempt once thresholds have been frozen. Use `.venv/bin/python report.py results/extended/attempt-01` for the extension or `.venv/bin/python report.py results/attempt-01` for the pilot to recheck scoring, reproduce selection and regenerate summaries offline without GPU work. Raw fixed-prefix logits are stored locally in the attempt folder and excluded from Git. Prefix signals, target losses and request-level logs are versioned.

### Confirmation

With the locked dependencies installed, recheck the completed confirmation offline from the project root. This reads the committed logs and regenerates the summary, paired comparisons and diagnostics without model downloads or GPU work.

```bash
.venv/bin/python confirm_report.py results/confirm/attempt-01
```

The confirmation uses the earlier extension's weights digest, threshold, manifest and budget records. Its inference revision is `1d95bd7`. With the pinned inputs available, `.venv/bin/python confirm_data.py` regenerates the confirmation manifest. The GPU entry point is `.venv/bin/python confirm.py`. It requires the extended run and an unused confirmation test set. Preserve completed attempts.

### ARC feasibility

The [ARC manifest](data/arc.json) uses question IDs and answer keys from the [AI2 Reasoning Challenge](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md) by [Clark et al.](https://arxiv.org/abs/1803.05457), distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We selected four-option questions, mapped the keys to zero-based positions and assigned study splits. The manifest omits the question and option text.

The [ARC protocol](arc_protocol.md) fixes the splits and decision criteria. To reconstruct the manifest after installing the pinned dependencies and downloading the model and WikiText inputs above, run the following commands from the project root.

```bash
set -eu
mkdir -p .cache/arc
for subset in Easy Challenge; do
  for split in train validation test; do
    curl -fsSL --retry 3 "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-$subset/$split-00000-of-00001.parquet" -o ".cache/arc/$subset-$split.parquet"
  done
done
sha256sum --check arc.sha256
.venv/bin/python arc_data.py
```

The original GPU command was `systemd-run --user --scope --quiet .venv/bin/python -u arc_budget.py dev` on Linux with cgroup v2. It requires a fresh output directory and its own authorized compute allocation. Preserve the completed stage and its recorded decision. The arithmetic confirmation's offline report verifies the historical inference code using Git commit `1d95bd7` in a checkout with full history.

### ARC successor

The [successor protocol](arc2_protocol.md) was frozen at `638edcd`. With the pinned inputs above, rebuild the local prompt files and verify the committed logs under `results/arc2/fit/` and `results/arc2/test/` on CPU. The verifier checks existing summaries for exact equality after JSON parsing.

```bash
.venv/bin/python arc2_data.py
.venv/bin/python arc2_report.py fit
.venv/bin/python arc2_report.py test
```

The collection command was `systemd-run --user --scope --quiet .venv/bin/python -u arc2_budget.py fit`. Each stage is single-use. After validation qualified and the verifier produced a receipt, we used the same command with `test` to collect held-out requests. Keep the original feasibility artifacts and all completed successor stages in place.

### SciQ replication

Start with the model, calibration data and six ARC files above. Use a private local directory for `WORK`. The [SciQ data card](https://huggingface.co/datasets/allenai/sciq/blob/2c94ad3e1aafab77146f384e23536f97a4849815/README.md) credits Welbl, Liu and Gardner. The source uses [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). The [protocol](transfer_protocol.md) describes the transformations for this noncommercial study.

```bash
set -eu
mkdir -p "$WORK/raw"
for split in train validation test; do
  curl -fsSL --retry 3 "https://huggingface.co/datasets/allenai/sciq/resolve/2c94ad3e1aafab77146f384e23536f97a4849815/data/$split-00000-of-00001.parquet" -o "$WORK/raw/$split.parquet"
done
.venv/bin/python -B transfer_study.py prepare "$WORK"
.venv/bin/python -B transfer_report.py offline "$WORK"
```

To replay completed measurements on CPU, use `.venv/bin/python -B transfer_report.py STAGE "$WORK"` for each completed stage, in order from `debug` to `diagnostic` to `test`. The offline analysis also needs the earlier ARC exports. [The architecture guide](ARCHITECTURE.md#testing-frozen-arc-thresholds-on-sciq) traces the source and key separation.

Fresh GPU collection requires an isolated copy of the protocol revision without the new stage directories, separate compute authorization and one Linux user service per stage. Run the following command for a single stage, starting with `STAGE=debug`. Verify that stage with the CPU replay command before launching the next one. An incomplete stage blocks progression.

```bash
systemd-run --user --wait --working-directory="$PWD" --unit="sciq-$STAGE" \
  -p RuntimeMaxSec=9000 --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=MKL_NUM_THREADS=1 --setenv=HF_HUB_OFFLINE=1 \
  "$PWD/.venv/bin/python" -Bu transfer_study.py "$STAGE" "$WORK"
```

### Energy and hardware costs

The [hardware comparison](ARC2_RESULTS.md#is-quantization-cheaper-here) uses the historical 600-question controls. The [initial GPU energy probe](ARC2_RESULTS.md#what-the-energy-probe-established) stopped when idle power varied beyond the preset limit. Energy savings remain unknown from that run. With the local inputs rebuilt above, verify the saved decision on CPU using the following command.

```bash
.venv/bin/python energy_report.py probe
```

The [energy protocol](energy_protocol.md) defines the gates. The original command was `systemd-run --user --scope --quiet .venv/bin/python -u energy_budget.py probe`. Keep that single-use directory intact. No comparison was admitted.

The [second probe](ENERGY2_RESULTS.md) stopped when the GPU counter and sampled power disagreed under load. Our [polling study](energy3_protocol.md) reproduced the discrepancy in all four blocks. With only start and end queries, both readings agreed within 0.3% in each loaded block. The [validation report](ENERGY3_RESULTS.md) explains why the method still failed on real inference and how to check the archived results on CPU. All 480 reserved questions remain unused.

The [second A100 screen](ENERGY4_RESULTS.md#second-assignment) passed. The GPU returned instantaneous power and cumulative energy. It reported the one-second average as unsupported in every sample. Both screens used matrix multiplication only. The [32-window A100 study](ENERGY4_RESULTS.md#phase-a-on-the-a100) found a 0.03% gap under load with fast counter queries, compared with 57.6% on the RTX 3070. The [corrected inference job](ENERGY4_RESULTS.md#phase-b2-stopped-at-weight-verification) passed all three INT4 kernel checks. Its weight record differed from the frozen reference, so we stopped before timing. In a [separate diagnostic](ENERGY4_RESULTS.md#packing-diagnostic), giving the RTX 3070 the A100 calibration statistics reproduced the A100 packed model exactly. Only 0.0108% of the four-bit codes changed, along with some group scales and offsets. The effect on accuracy and inference energy remains unknown. The [cloud protocol](energy4_protocol.md) and [architecture](ARCHITECTURE.md#checking-a-rented-gpu-before-using-the-model) explain the checks needed before comparing models.

**Does INT4 save energy?** We still cannot tell. With [frozen RTX calibration](ENERGY4_RESULTS.md#frozen-rtx-calibration-on-the-a100), the A100 reproduced the original packed weights and matched each precision’s reference outputs on 12 debug prompts. It completed 80 measurement windows. One group started at temperatures spanning 6 °C, above the preset 4 °C limit. We rejected the run and left all 480 reserved questions untouched. The [report](ENERGY4_RESULTS.md#measurement-diagnostics-only) explains why closely agreeing energy sensors alone were insufficient.

## Provenance and design

The [first pilot's protocol](protocol.md) records the initial design. The pilot is preserved on branch `q1-23-pilot` at `1c700ca`. The extended runner uses [fresh samples and adjudicated labels](extended.md) from the same pinned sources. Commit `fce2162` contains the extended inputs and runner before the new measurements.

* [Ouro-1.4B base](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) supplies weights, tokenizer and code under Apache 2.0. The four-loop shared core, native gate and intermediate states are accessible on this checkpoint. The adapter returns immediately upon crossing. The original implementation gathers after all four loops. Full-depth comparisons explicitly request index three. Stock eager attention is shared across arms.
* [GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) uses MIT-licensed public data. In the original pilot, training rows 0, 1–2 and 3–6 supply the abbreviated demonstration, debugging and calibration respectively. Test rows 0–7 are the original held-out convenience sample. Whitespace is normalized. Independent arithmetic in data.py checks each label before scoring. The short direct-answer format and possible pretraining overlap limit generalization. Addition uses separate seeds and rejects reversed duplicates.
* [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) derives from Wikipedia under CC BY-SA. The manifest records shuffled row IDs and hashes for training windows and held-out validation prefixes. Only the latter's next token is scored. This diagnostic is separate from autoregressive problem solving.
* PyTorch's [CUDA kernel](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/int4mm.cu) takes packed 4-bit codes and BF16 scales and offsets. The seven projections per block are q, k, v, o, gate, up and down. All output embeddings, the input embedding, the native halting gate and normalization parameters retain BF16. Internal FP32 normalization is preserved. The second recipe weights squared reconstruction error by input-channel second moments pooled over loops. No model parameters are trained. This is a small approximation inspired by [Li](https://arxiv.org/abs/2609.30820), distinct from full GPTQ and [LoopQuant](https://github.com/Kishon-zzx/LoopQuant).
* [Popescu et al.](https://arxiv.org/abs/2607.20519) evaluate gate and confidence readouts. [QuEE](https://arxiv.org/abs/2406.14404) combines precision and exiting for classifiers. [LoopQ Appendix C.3](https://arxiv.org/html/2605.16343v2#A3.SS3) sweeps quantized Ouro thresholds. [ASH](https://github.com/itsflownium/ash/tree/a4b3d992ffa02b8cbebafd472c24fd91e3710ed1) supports calibration and GPTQ export. [Compressed puzzle models](https://arxiv.org/html/2609.39277v1#A8) already compare frozen and tuned stopping thresholds. This pilot examines paired transfer and recalibration on actual language-model outputs under a measured budget. Priority remains uncertain.
