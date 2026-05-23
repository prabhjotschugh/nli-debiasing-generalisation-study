"""
run_electra.py
==============
Full ELECTRA-small experiment matrix on SNLI and MNLI.
11 methods including new Confidence Penalty.
Resumable via ledger + HF Trainer checkpoints.

Single GPU:
    python run_electra.py
DDP on N GPUs:
    torchrun --nproc_per_node=N run_electra.py
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "warning")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from pathlib import Path
import gc
import torch

from nli_common import (
    Ledger, run_experiment, setup_determinism, setup_logging,
    standard_method_matrix, load_snli_splits, load_mnli_splits,
    autodetect_gpu_profile, is_main_process, world_size,
)

ROOT        = Path(__file__).resolve().parent
RESULTS     = ROOT / "results"
OUTPUTS     = ROOT / "outputs"
LOGS        = ROOT / "logs"
CSV_PATH    = RESULTS / "master_results.csv"
LEDGER_PATH = RESULTS / "ledger_electra.json"

MODEL_CKPT  = "google/electra-small-discriminator"
MODEL_SHORT = "electra"

CONTRASTIVE_N  = 150_000
AGGRESSIVE_PCT = 0.30
SEED = 42


def main():
    setup_logging(LOGS / "electra.log")
    setup_determinism(SEED)

    profile = autodetect_gpu_profile(model_size="small")
    if is_main_process():
        print(f"[gpu] {profile['gpu_name']} ({profile['mem_gb']:.1f} GB) "
              f"| bs={profile['bs']} bs_dual={profile['bs_dual']} "
              f"| bf16={profile['bf16']} fp16={profile['fp16']} "
              f"| world_size={world_size()}")

    ledger = Ledger(LEDGER_PATH)
    snli   = load_snli_splits()
    mnli   = load_mnli_splits()

    snli_specs = standard_method_matrix(
        MODEL_CKPT, MODEL_SHORT, "snli",
        n_train_estimate=len(snli["train"]),
        output_root=OUTPUTS,
        per_device_bs=profile["bs"],
        per_device_bs_dual=profile["bs_dual"],
        contrastive_n=CONTRASTIVE_N, aggressive_pct=AGGRESSIVE_PCT,
        fp16=profile["fp16"], bf16=profile["bf16"], seed=SEED,
    )
    mnli_specs = standard_method_matrix(
        MODEL_CKPT, MODEL_SHORT, "mnli",
        n_train_estimate=len(mnli["train"]),
        output_root=OUTPUTS,
        per_device_bs=profile["bs"],
        per_device_bs_dual=profile["bs_dual"],
        contrastive_n=CONTRASTIVE_N, aggressive_pct=AGGRESSIVE_PCT,
        fp16=profile["fp16"], bf16=profile["bf16"], seed=SEED,
    )

    bias_cache = {}
    device     = "cuda" if torch.cuda.is_available() else "cpu"

    for spec in snli_specs:
        run_experiment(spec, snli["train"], OUTPUTS, CSV_PATH, ledger, bias_cache, device=device)

    bias_cache.clear(); gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    for spec in mnli_specs:
        run_experiment(spec, mnli["train"], OUTPUTS, CSV_PATH, ledger, bias_cache, device=device)

    if is_main_process():
        print(f"\n=== ELECTRA matrix complete. CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()
