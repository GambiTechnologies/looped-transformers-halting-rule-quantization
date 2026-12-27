# Do halting rules survive quantization?

[Architecture and data flow](ARCHITECTURE.md) · [560-problem confirmation](CONFIRMATION_RESULTS.md) · [Confirmation protocol](confirmation.md) · [300-problem extension](EXTENDED_RESULTS.md) · [Extended protocol](extended.md) · [16-problem pilot](RESULTS.md)

On 400 fresh GSM8K questions, the transferred native gate scored 51/400 on INT4 and the matched recalibration scored 50/400 at 2.6% higher latency. Full depth scored 59/400 in BF16 and 52/400 in INT4. Recalibration showed no accuracy benefit at similar cost. The separate addition replication used 160 fresh sums.

This directory implements research question 1.23. See [protocol](protocol.md) for the preregistered choices. Results are local to cache-free greedy inference on one consumer GPU. The inference adapter uses no KV state, so every later token pays for recomputing all its prefix positions to the requested depth.

## Reproduction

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

## Provenance and design

The first pilot is preserved on local branch `q1-23-pilot` at `1c700ca`. The extended runner uses [fresh samples and adjudicated labels](extended.md) from the same pinned sources. Commit `fce2162` contains the extended inputs and runner before the new measurements.

* [Ouro-1.4B base](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) supplies weights, tokenizer and code under Apache 2.0. The four-loop shared core, native gate and intermediate states are accessible on this checkpoint. The adapter returns immediately upon crossing. The original implementation gathers after all four loops. Full-depth comparisons explicitly request index three. Stock eager attention is shared across arms.
* [GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) uses MIT-licensed public data. In the original pilot, training rows 0, 1–2 and 3–6 supply the abbreviated demonstration, debugging and calibration respectively. Test rows 0–7 are the original held-out convenience sample. Whitespace is normalized. Independent arithmetic in data.py checks each label before scoring. The short direct-answer format and possible pretraining overlap limit generalization. Addition uses separate seeds and rejects reversed duplicates.
* [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) derives from Wikipedia under CC BY-SA. The manifest records shuffled row IDs and hashes for training windows and held-out validation prefixes. Only the latter's next token is scored. This diagnostic is separate from autoregressive problem solving.
* PyTorch's [CUDA kernel](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/int4mm.cu) takes packed 4-bit codes and BF16 scales and offsets. The seven projections per block are q, k, v, o, gate, up and down. All output embeddings, the input embedding, the native halting gate and normalization parameters retain BF16. Internal FP32 normalization is preserved. The second recipe weights squared reconstruction error by input-channel second moments pooled over loops. No model parameters are trained. This is a small approximation inspired by [Li](https://arxiv.org/abs/2609.30820), distinct from full GPTQ and [LoopQuant](https://github.com/Kishon-zzx/LoopQuant).
* [Popescu et al.](https://arxiv.org/abs/2607.20519) evaluate gate and confidence readouts. [QuEE](https://arxiv.org/abs/2406.14404) combines precision and exiting for classifiers. [LoopQ Appendix C.3](https://arxiv.org/html/2605.16343v2#A3.SS3) sweeps quantized Ouro thresholds. [ASH](https://github.com/itsflownium/ash/tree/a4b3d992ffa02b8cbebafd472c24fd91e3710ed1) supports calibration and GPTQ export. [Compressed puzzle models](https://arxiv.org/html/2609.39277v1#A8) already compare frozen and tuned stopping thresholds. This pilot examines paired transfer and recalibration on actual language-model outputs under a measured budget. Priority remains uncertain.
