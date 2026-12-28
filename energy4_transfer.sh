#!/usr/bin/env bash
set -euo pipefail
test -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}${HUGGINGFACE_HUB_TOKEN:-}"
mkdir -m700 validation
cd validation
test "$#" -eq 1
printf "%s" "$1" | base64 -d | python -c 'import sys, tarfile
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|xz") as archive:
    archive.extractall(filter="data")'
set --
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m pip --isolated install --target "$PWD/deps" --only-binary=:all: \
  --no-input --no-cache-dir --disable-pip-version-check -q \
  transformers==4.54.1 numpy==2.3.5 pyarrow==21.0.0 huggingface-hub==0.36.2 \
  tokenizers==0.21.4 safetensors==0.8.0 certifi==2026.11.20 charset-normalizer==3.5.3 \
  filelock==4.7.0 fsspec==2026.9.0 hf-xet==1.8.2 idna==3.22 packaging==26.4 \
  pyyaml==6.0.5 regex==2026.12.25 requests==2.34.2 tqdm==4.70.2 \
  typing-extensions==4.16.0 urllib3==2.8.1
export PYTHONPATH="$PWD/deps${PYTHONPATH:+:$PYTHONPATH}"
python -B - <<"PY"
from importlib import import_module
from pathlib import Path

for name, version in {
    "transformers": "4.54.1", "numpy": "2.3.5", "pyarrow": "21.0.0",
    "huggingface_hub": "0.36.2", "tokenizers": "0.21.4", "safetensors": "0.8.0",
}.items():
    module = import_module(name)
    if module.__version__ != version or not Path(module.__file__).resolve().is_relative_to(Path.cwd() / "deps"):
        raise RuntimeError(f"Unexpected dependency {name}")
import torch
import json
import energy4_inference, arc2_checks, arc_study, energy4_transfer
frozen = json.loads(Path("inputs.json").read_bytes())["frozen"]
energy4_transfer.read_mounted(energy4_transfer.MOUNTED, frozen["vectors_sha256"])
if torch.__version__ != "2.11.0+cu128" or torch.version.cuda != "12.8" or torch.cuda.is_initialized():
    raise RuntimeError("Unexpected PyTorch build or premature CUDA initialization")
print("CPU imports verified")
PY
python -B -u energy4_inference.py
