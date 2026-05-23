"""
preflight.py
============
Verifies that all datasets and models are downloadable BEFORE the matrix runs.
Catches HF Hub / network / disk-space problems in 2 minutes instead of 6 hours.

Run once before launching run_electra.py / run_roberta.py:
    python preflight.py
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import sys
import shutil
from pathlib import Path
import torch
from nli_common import (
    setup_logging, setup_determinism,
    load_snli_splits, load_mnli_splits, load_hans_validation, load_anli_train,
    autodetect_gpu_profile,
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODELS = ["google/electra-small-discriminator", "FacebookAI/roberta-base"]
DATASETS = [
    ("snli",  load_snli_splits,    ["train", "validation", "test"]),
    ("mnli",  load_mnli_splits,    ["train", "validation"]),
    ("hans",  load_hans_validation, None),
    ("anli",  load_anli_train,     None),
]


def main():
    ROOT = Path(__file__).resolve().parent
    setup_logging(ROOT / "logs" / "preflight.log")
    setup_determinism(42)

    print("=" * 70)
    print("PRE-FLIGHT CHECK")
    print("=" * 70)

    # GPU
    if torch.cuda.is_available():
        prof = autodetect_gpu_profile("base")
        print(f"[gpu]  {prof['gpu_name']} | {prof['mem_gb']:.1f} GB | "
              f"bf16={prof['bf16']} fp16={prof['fp16']}")
    else:
        print("[gpu]  NONE — script will run on CPU (very slow)")

    # Disk
    du = shutil.disk_usage(ROOT)
    print(f"[disk] {du.free / 1e9:.1f} GB free at {ROOT}")

    # Models
    for ckpt in MODELS:
        print(f"[model] {ckpt} ... ", end="", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(ckpt)
            mdl = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=3)
            n_params = sum(p.numel() for p in mdl.parameters())
            print(f"OK ({n_params/1e6:.1f}M params)")
            del tok, mdl
        except Exception as e:
            print(f"FAIL: {e}")
            sys.exit(2)

    # Datasets
    for name, loader, splits in DATASETS:
        print(f"[data]  {name} ... ", end="", flush=True)
        try:
            ds = loader()
            if isinstance(ds, dict):
                shape = {k: len(v) for k, v in ds.items()}
            else:
                shape = {"<single>": len(ds)}
            print(f"OK {shape}")
        except Exception as e:
            print(f"FAIL: {e}")
            sys.exit(3)

    # Required Python packages
    required = ["torch", "transformers", "datasets", "sklearn", "scipy",
                "pandas", "openpyxl", "numpy"]
    print(f"[deps] checking {len(required)} packages ... ", end="", flush=True)
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"FAIL: missing {missing}")
        sys.exit(4)
    print("OK")

    print("=" * 70)
    print("PRE-FLIGHT PASSED — safe to launch run_electra.py / run_roberta.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
